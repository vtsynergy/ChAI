#!/usr/bin/env python3
import argparse, os, sys, time, statistics, threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build(cfg, dev):
    import torch
    from models import GPT
    torch.set_num_threads(1)
    model = GPT(cfg["vocab"], cfg["emb_dim"], cfg["n_head"], cfg["num_layers"],
                cfg["dim_ff"], max_len=cfg["max_len"], dropout_p=0.0).to(dev)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    B, L, V = cfg["batch"], cfg["seq"], cfg["vocab"]
    x = torch.arange(B * L, device=dev).reshape(B, L) % V
    target = torch.arange(B * L, device=dev) % V
    return torch, model, opt, x, target


def run_worker(wid, cfg, dev_str, barrier, out):
    import torch
    dev = torch.device(dev_str)
    torch, model, opt, x, target = build(cfg, dev)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    V = cfg["vocab"]

    def train_iter():
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, V), target)
        loss.backward()
        opt.step()

    def fwd_iter():
        with torch.no_grad():
            model(x)

    step_iter = fwd_iter if cfg.get("task") == "forward" else train_iter
    if cfg.get("task") == "forward":
        model.eval()

    for _ in range(cfg["warmup"]):
        step_iter()
    _sync()

    if barrier is not None:
        barrier.wait()
    t0 = time.time()
    step_t = []
    for _ in range(cfg["iters"]):
        _sync(); c0 = time.perf_counter()
        step_iter()
        _sync(); c1 = time.perf_counter()
        step_t.append((c1 - c0) * 1e6)
    _sync()
    t1 = time.time()

    s_mean = statistics.mean(step_t)
    out[wid] = dict(s_mean_us=s_mean,
                    steps_per_s=1e6 / s_mean,
                    wall_start=t0, wall_end=t1)


def run(mode, N, cfg, dev_str):
    if mode == "serial":
        out = [None] * N
        for i in range(N):
            run_worker(i, cfg, dev_str, None, out)
        return out
    if mode == "threads":
        out = [None] * N
        bar = threading.Barrier(N)
        ths = [threading.Thread(target=run_worker, args=(i, cfg, dev_str, bar, out))
               for i in range(N)]
        for t in ths: t.start()
        for t in ths: t.join()
        return out
    if mode == "mp":
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
        mgr = mp.Manager()
        shared = mgr.list([None] * N)
        bar = mgr.Barrier(N)
        ps = [mp.Process(target=run_worker, args=(i, cfg, dev_str, bar, shared))
              for i in range(N)]
        for p in ps: p.start()
        for p in ps: p.join()
        return list(shared)
    raise ValueError(mode)


def report(mode, N, cfg, results):
    results = [r for r in results if r is not None]
    if len(results) != N:
        print(f"[WARN] only {len(results)}/{N} workers returned results")
    total_steps = len(results) * cfg["iters"]
    window = max(r["wall_end"] for r in results) - min(r["wall_start"] for r in results)
    units = cfg["batch"] * cfg["seq"]
    agg_steps = total_steps / window
    agg_tok = total_steps * units / window
    print(f"\n per-model timed-loop steps/s ({mode})")
    for i, r in enumerate(results):
        print(f"  model {i}: step={r['s_mean_us']:.1f} us  {r['steps_per_s']:.2f} steps/s")
    print(f"\nRESULT mode={mode} N={N} dModel={cfg['emb_dim']} layers={cfg['num_layers']}")
    print(f"AGG      agg_steps_s={agg_steps:.2f} agg_tok_s={agg_tok:.0f} "
          f"window_ms={window*1e3:.2f} mean_per_model_steps_s={agg_steps/len(results):.2f}")
    if mode in ("serial", "threads"):
        try:
            import torch
            am = torch.cuda.max_memory_allocated() // (1024 * 1024)
            rm = torch.cuda.max_memory_reserved() // (1024 * 1024)
            print(f"TORCHMEM mode={mode} N={N} alloc_mb={am} reserved_mb={rm}")
        except Exception as e:
            print(f"[torchmem skipped: {e}]")
    print(f"DONE mode={mode} N={N}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["serial", "threads", "mp"], required=True)
    p.add_argument("--nmodels", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--emb-dim", type=int, default=512)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=2048)
    p.add_argument("--vocab", type=int, default=512)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--task", choices=["train", "forward"], default="train")
    a = p.parse_args()
    cfg = dict(batch=a.batch, seq=a.seq, emb_dim=a.emb_dim, n_head=a.n_head,
               num_layers=a.num_layers, dim_ff=a.dim_ff, vocab=a.vocab,
               max_len=a.max_len, iters=a.iters, warmup=a.warmup, task=a.task)
    print(f"PyTorch Parallel GPT baseline: mode={a.mode} N={a.nmodels} "
          f"device={a.device} B={a.batch} L={a.seq} dModel={a.emb_dim} "
          f"nHead={a.n_head} layers={a.num_layers} ff={a.dim_ff} vocab={a.vocab} "
          f"warmup={a.warmup} timed={a.iters}")
    report(a.mode, a.nmodels, cfg, run(a.mode, a.nmodels, cfg, a.device))
