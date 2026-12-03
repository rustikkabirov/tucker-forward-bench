"""Forward-only PyTorch benchmark for the 180M QK model. No repository imports.

On a CUDA allocation:
    python bench_tucker_linear.py --layer qk --tokens 1 1024 32768
    python bench_tucker_linear.py --layer all --tokens 32768 --record-grad
Tiny CPU algebra check only:
    python bench_tucker_linear.py --check
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.functional import linear


# Output axes first, as in the proposed function. See qk-polar-180m allocation.json.
LAYERS = {
    "qk": ((32, 64, 32, 32), (30, 64, 24, 28)),
    "v_o": ((32, 32, 32, 32), (26, 32, 25, 31)),
    "gate_up": ((44, 64, 32, 32), (34, 46, 27, 30)),
    "down": ((32, 32, 44, 64), (27, 30, 34, 46)),
}


def tucker_linear(x: Tensor, u1: Tensor, u2: Tensor, u3: Tensor, u4: Tensor,
                  core_weight: Tensor, bias: Tensor | None = None) -> Tensor:
    batch_shape = x.shape[:-1]
    n1, r1 = u1.shape
    n2, r2 = u2.shape
    n3, r3 = u3.shape
    n4, r4 = u4.shape
    x = x.reshape(-1, n3, n4)
    if n3 * r4 * (n4 + r3) <= r3 * n4 * (n3 + r4):
        z = u3.mT @ (x @ u4)
    else:
        z = (u3.mT @ x) @ u4
    h = linear(z.reshape(-1, r3 * r4), core_weight).reshape(-1, r1, r2)
    if n1 * r2 * (r1 + n2) <= r1 * n2 * (r2 + n1):
        y = (u1 @ h) @ u2.mT
    else:
        y = u1 @ (h @ u2.mT)
    y = y.reshape(*batch_shape, n1 * n2)
    return y if bias is None else y + bias


def materialize_weight(u1, u2, u3, u4, core_weight):
    """Same four einsums, in the same order, as project TuckerLinear.materialize_weight."""
    core = core_weight.reshape(u1.size(1), u2.size(1), u3.size(1), u4.size(1))
    w = torch.einsum("cdab,ia->cdib", core, u3)
    w = torch.einsum("cdib,jb->cdij", w, u4)
    w = torch.einsum("cdij,pc->pdij", w, u1)
    w = torch.einsum("pdij,qd->pqij", w, u2)
    return w.reshape(u1.size(0) * u2.size(0), u3.size(0) * u4.size(0))


def make_weights(modes, ranks, device, dtype, grad=False):
    factors = []
    for mode, rank in zip(modes, ranks):
        factor = torch.randn(mode, rank, device=device, dtype=dtype) / math.sqrt(mode)
        factors.append(factor.requires_grad_(grad))
    rows, cols = math.prod(ranks[:2]), math.prod(ranks[2:])
    core = torch.randn(rows, cols, device=device, dtype=dtype) / math.sqrt(cols)
    return (*factors, core.requires_grad_(grad))


def check_cpu():
    # Rectangular axes, all four contraction-order combinations, noncontiguous
    # inputs, batch axes, and optional bias. Kronecker is an independent oracle.
    torch.manual_seed(20261203)
    torch.set_num_threads(1)
    for rin in ((2, 4), (5, 1)):
        for rout in ((2, 5), (3, 1)):
            weights = make_weights((3, 5, 5, 4), (*rout, *rin), "cpu", torch.float64)
            a, b, c, d, g = weights
            expected_w = torch.kron(a, b) @ g @ torch.kron(c, d).mT
            torch.testing.assert_close(materialize_weight(*weights), expected_w)
            for shape in ((20,), (2, 3, 20)):
                x = torch.randn(*shape, 2, dtype=torch.float64)[..., 0]
                for bias in (None, torch.randn(15, dtype=torch.float64)):
                    y = tucker_linear(x, *weights, bias)
                    torch.testing.assert_close(y, linear(x, expected_w, bias), atol=1e-12, rtol=1e-12)
    print("FP64 CPU check passed (factorized, materialized and Kronecker).")


def benchmark_case(args, layer, tokens):
    modes, ranks = LAYERS[layer]
    weights = make_weights(modes, ranks, "cuda", torch.float32, args.record_grad)
    x = torch.randn(tokens, math.prod(modes[2:]), device="cuda", requires_grad=args.record_grad)

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.dtype == "bf16")

    with torch.no_grad(), amp():
        frozen_w = materialize_weight(*weights).detach()
    frozen_w.requires_grad_(args.record_grad)
    paths = {
        "current": lambda t: linear(t, materialize_weight(*weights)),
        "factorized": lambda t: tucker_linear(t, *weights),
        "cached_dense": lambda t: linear(t, frozen_w),
    }

    with torch.no_grad():
        probe = x[:min(tokens, 32)]
        reference = linear(probe, materialize_weight(*weights))
        parity = {}
        limit = 0.04 if args.dtype == "bf16" else 0.0001
        for name, op in paths.items():
            with amp():
                actual = op(probe)
            error = float((actual.float() - reference).norm() / reference.norm())
            if not math.isfinite(error) or error > limit:
                raise ValueError(f"{name} relative L2 error {error:.6g} exceeds {limit}")
            parity[name] = error

    def forward(op):
        # A fresh autocast context per call, as for independent microbatches.
        with amp():
            return op(x)

    samples = {name: [] for name in paths}
    names = list(paths)
    with torch.set_grad_enabled(args.record_grad):
        for op in paths.values():
            for _ in range(args.warmup):
                forward(op)
        torch.cuda.synchronize()
        for group in range(args.repeats):
            shift = group % len(names)
            for name in names[shift:] + names[:shift]:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iters):
                    forward(paths[name])
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) / args.iters)
    ms = {name: statistics.median(values) for name, values in samples.items()}
    return dict(layer=layer, tokens=tokens, modes=modes, ranks=ranks, ms=ms,
                factorized_speedup=ms["current"] / ms["factorized"], relative_l2=parity, samples_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Run the tiny CPU FP64 correctness check and exit.")
    parser.add_argument("--layer", choices=["all", *LAYERS], default="qk")
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 1024, 32768])
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--record-grad", action="store_true", help="Record a training forward graph. Never run backward.")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--json", type=Path, help="Optional output containing timings and parity per case.")
    args = parser.parse_args()
    if args.check:
        check_cpu()
        return
    if min(*args.tokens, args.iters, args.warmup, args.repeats) < 1:
        parser.error("tokens, iters, warmup and repeats must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for timing. Use --check for the CPU correctness check.")
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("This GPU does not support BF16. Select --dtype fp32.")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  dtype=args.dtype, record_grad=args.record_grad, seed=args.seed, iters=args.iters,
                  repeats=args.repeats, warmup=args.warmup, cases=[])
    print(f"{result['gpu']} | {args.dtype} | record_grad={args.record_grad} | median milliseconds per forward")
    print("layer       tokens     current  factorized  cached_dense  current/factorized")
    for layer in (LAYERS if args.layer == "all" else (args.layer,)):
        for tokens in args.tokens:
            row = benchmark_case(args, layer, tokens)
            result["cases"].append(row)
            ms = row["ms"]
            print(f"{layer:8} {tokens:9} {ms['current']:11.4f} {ms['factorized']:11.4f}"
                  f" {ms['cached_dense']:13.4f} {row['factorized_speedup']:11.3f}x", flush=True)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
