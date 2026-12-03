"""Dense 257M projection timings paired with the original 180M Tucker benchmark."""
import argparse
import json
import math
import os
import platform
import random
import socket
import statistics

import torch
from torch.nn import Linear

from bench_tucker_linear import LAYERS, benchmark_case, check_cpu


def token_grid():
    coarse = [1, 1024, 1536, *range(2048, 11265, 512), 12288, 14336, 16384, 24576, 32768]
    fine = [*range(5632, 7297, 64), *range(9600, 10881, 64),
            6143, 6145, 6783, 6785, 9983, 9985, 10239, 10241]
    wide = [512, *range(1792, 11265, 192), 4096, 5632, 6144, 6656, 7168, 9728, 10240, 10752]
    return sorted(set(coarse + fine + wide))


def dense_modules(layer, device):
    # The reference model applies Q and K separately. V/O and gate/up denote
    # one invocation of either same-shaped projection, as in the Tucker case.
    shapes = {"qk": [(1024, 1024), (1024, 1024)], "v_o": [(1024, 1024)],
              "gate_up": [(1024, 2816)], "down": [(2816, 1024)]}
    return [Linear(i, o, bias=False, device=device, dtype=torch.float32) for i, o in shapes[layer]]


def measure_dense(args, layer, tokens):
    modules = dense_modules(layer, "cuda")
    x = torch.randn(tokens, modules[0].in_features, device="cuda", dtype=torch.float32)
    first = modules[0]
    if len(modules) == 2:
        second = modules[1]
        def op():
            return first(x), second(x)
    else:
        def op():
            return first(x)

    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return op()

    with torch.no_grad():
        probe = x[:32]
        ref = [module(probe) for module in modules]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = [module(probe) for module in modules]
        error = max(float((y.float()-z).norm()/z.norm()) for y,z in zip(actual,ref))
        if not math.isfinite(error) or error > 0.04:
            raise ValueError(f"{layer}/{tokens}: dense relative L2 = {error}")
        for _ in range(args.warmup):
            forward()
        torch.cuda.synchronize()
        samples = []
        for _ in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                forward()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end)/args.iters)
    return samples, error


def record(args, layer, t, sweep, dense_first):
    if dense_first:
        dense, err = measure_dense(args, layer, t)
    original = benchmark_case(args, layer, t)
    if not dense_first:
        dense, err = measure_dense(args, layer, t)
    samples = dict(original["samples_ms"], dense257=dense)
    # Integer ns keep all group measurements in a short log line; CUDA
    # events have lower resolution. Ratios are computed from the medians.
    ns = {key:[round(v*1e6) for v in group] for key,group in samples.items()}
    row = dict(layer=layer,t=t,sweep=sweep,ns=ns,
               l2=dict(original["relative_l2"],dense257=err))
    print("CASE "+json.dumps(row,separators=(",",":"),allow_nan=False),flush=True)
    return statistics.median(ns["current"])/statistics.median(ns["factorized"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--order", type=int, default=1)
    args = parser.parse_args()
    args.repeats, args.iters, args.warmup = 9, 10, 5
    args.record_grad, args.dtype = False, "bf16"
    if args.check:
        check_cpu()
        for layer,(modes,_) in LAYERS.items():
            mods=dense_modules(layer,"cpu")
            x=torch.zeros(2,math.prod(modes[2:]))
            assert sum(mod(x).size(-1) for mod in mods)==math.prod(modes[:2])
        print("Dense reference shapes verified.")
        return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=random.Random(args.seed+args.order)
    grid=token_grid()
    meta=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
              python=platform.python_version(),hostname=socket.gethostname(),threads=torch.get_num_threads(),
              cpu_affinity=len(os.sched_getaffinity(0)),seed=args.seed,order=args.order,
              iters=args.iters,warmup=args.warmup,repeats=args.repeats,grid=grid)
    print("META "+json.dumps(meta,separators=(",",":")),flush=True)
    count=0
    for layer in LAYERS:
        scores={}
        order=grid.copy()
        rng.shuffle(order)
        for i,t in enumerate(order):
            scores[t]=record(args,layer,t,1,i%2==0)
            count+=1
        wins=[i for i,t in enumerate(grid) if scores[t]>1]
        if wins and wins[-1]+1 < len(grid):
            i=wins[-1]
            lower,upper=grid[i],grid[i+1]
            # Test the local neighbourhood again on this allocation. Include
            # aligned sizes and directly adjacent unaligned shapes.
            start=max(1,lower-128)
            stop=min(grid[-1],upper+128)
            fine=set(range(((start+31)//32)*32,stop+1,32))
            fine.update([lower,upper,max(1,lower-1),lower+1,max(1,upper-1),upper+1])
            pts=sorted(fine)
            rng.shuffle(pts)
            for i,t in enumerate(pts):
                record(args,layer,t,2,i%2==1)
                count+=1
    print(f"DONE {count}",flush=True)

if __name__=="__main__":
    main()
