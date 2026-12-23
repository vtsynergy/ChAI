#!/usr/bin/env python3
# PyTorch host-dispatch parallelism microbenchmark, twin of
# benchmarks/chai/bench_dispatch.chpl. N workers each issue a long stream of ops.
# Reports aggregate dispatch throughput (ops/s) in three modes:
#   serial  : one worker at a time (reference)
#   threads : N Python threads, front-end dispatch serializes on the GIL
#   mp      : N spawned processes, host parallelism but one CUDA context each
#
# Op=add_inplace : a.add_(b, alpha), no allocation, dispatch only.
# Op=matmul      : a @ b, allocates each iteration (dispatch + allocator).
#
# Run: python bench_dispatch.py --mode threads --nworkers 8 --op add_inplace \
#          --dim 256 --ops 20000
import argparse, os, sys, time, threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def worker(wid, cfg, dev_str, barrier, out):
    import torch
    torch.set_num_threads(1)
    dev = torch.device(dev_str)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    dim, ops, op = cfg["dim"], cfg["ops"], cfg["op"]
    a = torch.randn(dim, dim, device=dev)
    b = torch.randn(dim, dim, device=dev)

    def do(n):
        if op == "matmul":
            for _ in range(n):
                c = a @ b            # allocates an output each iter
        else:
            for _ in range(n):
                a.add_(b, alpha=1e-4)  # in-place, no allocation

    do(cfg["warmup"]); _sync()
    if barrier is not None:
        barrier.wait()
    t0 = time.time()
    do(ops)
    _sync()
    t1 = time.time()
    out[wid] = dict(wall_start=t0, wall_end=t1, ops=ops)


def run(mode, N, cfg, dev):
    if mode == "serial":
        out = [None] * N
        for i in range(N):
            worker(i, cfg, dev, None, out)
        return out
    if mode == "threads":
        out = [None] * N
        bar = threading.Barrier(N)
        ts = [threading.Thread(target=worker, args=(i, cfg, dev, bar, out)) for i in range(N)]
        for t in ts: t.start()
        for t in ts: t.join()
        return out
    if mode == "mp":
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
        mgr = mp.Manager(); shared = mgr.list([None] * N); bar = mgr.Barrier(N)
        ps = [mp.Process(target=worker, args=(i, cfg, dev, bar, shared)) for i in range(N)]
        for p in ps: p.start()
        for p in ps: p.join()
        return list(shared)
    raise ValueError(mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["serial", "threads", "mp"], required=True)
    p.add_argument("--nworkers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--op", choices=["add_inplace", "matmul"], default="add_inplace")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--ops", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=200)
    a = p.parse_args()
    cfg = dict(dim=a.dim, ops=a.ops, op=a.op, warmup=a.warmup)
    res = [r for r in run(a.mode, a.nworkers, cfg, a.device) if r is not None]
    window = max(r["wall_end"] for r in res) - min(r["wall_start"] for r in res)
    total_ops = sum(r["ops"] for r in res)
    print(f"=== PyTorch HOST-DISPATCH microbench === mode={a.mode} N={a.nworkers} "
          f"op={a.op} dim={a.dim} ops={a.ops} device={a.device}")
    print(f"RESULT mode={a.mode} N={a.nworkers} op={a.op} dim={a.dim}")
    print(f"AGG      ops_s={total_ops/window:.2f} window_ms={window*1e3:.2f}")
    print(f"=== DONE mode={a.mode} N={a.nworkers} ===")
