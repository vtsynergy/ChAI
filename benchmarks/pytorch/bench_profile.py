#!/usr/bin/env python3
# PyTorch per-phase front-end profiling, twin of benchmarks/chai/bench_profile.chpl
# (same phases and timing):
#
#   zero_grad | forward(+reshape) | loss | backward | optimizer.step
#
# Loop A times the host cost of each phase with no sync inside the step (enqueue and
# dispatch plus host-side autograd and optimizer work), with one cuda.synchronize()
# per iteration. Loop B times the full sync-fenced step, which gives the front-end
# fraction host_sum/full_step. torch.profiler then breaks down PyTorch's own host
# side (aten dispatch, autograd, Python).
#
# GPT config matches benchmarks/profile/profile_gpt.sh.
# Run: python bench_profile.py --adam fused --emb-dim 512 --num-layers 4
import argparse, os, sys, time, statistics

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build(cfg, dev):
    import torch
    from models import GPT
    torch.set_num_threads(1)
    model = GPT(cfg["vocab"], cfg["emb_dim"], cfg["n_head"], cfg["num_layers"],
                cfg["dim_ff"], max_len=cfg["max_len"], dropout_p=0.0).to(dev)
    model.train()
    fused = (cfg["adam"] == "fused" and dev.type == "cuda")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, fused=fused)
    B, L, V = cfg["batch"], cfg["seq"], cfg["vocab"]
    x = torch.arange(B * L, device=dev).reshape(B, L) % V
    target = torch.arange(B * L, device=dev) % V
    return torch, model, opt, x, target


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--adam", choices=["pertensor", "fused"], default="pertensor")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--emb-dim", type=int, default=512)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=2048)
    p.add_argument("--vocab", type=int, default=512)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    cfg = vars(a).copy()

    import torch
    dev = torch.device(a.device)
    torch, model, opt, x, target = build(cfg, dev)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    V = a.vocab
    nparams = sum(p.numel() for p in model.parameters())
    print(f"=== PyTorch PER-PHASE front-end profile === tag={a.tag}")
    print(f"device={a.device} B={a.batch} L={a.seq} dModel={a.emb_dim} nHead={a.n_head} "
          f"layers={a.num_layers} ff={a.dim_ff} vocab={a.vocab} adam={a.adam} params={nparams}")

    # Warmup
    for _ in range(a.warmup):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        flat = logits.float().reshape(-1, V)
        loss = torch.nn.functional.cross_entropy(flat, target)
        loss.backward()
        opt.step()
    _sync()

    # Loop A: per-phase host dispatch time (no sync inside the step)
    zT, fT, lT, bT, oT = [], [], [], [], []
    for _ in range(a.iters):
        t = time.perf_counter(); opt.zero_grad(set_to_none=True); zT.append((time.perf_counter()-t)*1e6)
        t = time.perf_counter(); logits = model(x); flat = logits.float().reshape(-1, V); fT.append((time.perf_counter()-t)*1e6)
        t = time.perf_counter(); loss = torch.nn.functional.cross_entropy(flat, target); lT.append((time.perf_counter()-t)*1e6)
        t = time.perf_counter(); loss.backward(); bT.append((time.perf_counter()-t)*1e6)
        t = time.perf_counter(); opt.step(); oT.append((time.perf_counter()-t)*1e6)
        _sync()   # drain before next iter

    # Loop B: full end-to-end step (sync-fenced)
    stepT = []
    for _ in range(a.iters):
        _sync(); t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, V), target)
        loss.backward(); opt.step()
        _sync(); stepT.append((time.perf_counter()-t)*1e6)

    def ms(v): return statistics.mean(v)
    def p50(v): return statistics.median(v)
    zm, fm, lm, bm, om, sm = ms(zT), ms(fT), ms(lT), ms(bT), ms(oT), ms(stepT)
    host_sum = zm + fm + lm + bm + om
    print("\n--- per-phase HOST-dispatch time (us, mean / p50) ---")
    print(f"  zero_grad   {zm:.2f} / {p50(zT):.2f}")
    print(f"  forward     {fm:.2f} / {p50(fT):.2f}")
    print(f"  loss        {lm:.2f} / {p50(lT):.2f}")
    print(f"  backward    {bm:.2f} / {p50(bT):.2f}")
    print(f"  optim.step  {om:.2f} / {p50(oT):.2f}")
    print(f"  HOST TOTAL  {host_sum:.2f}")
    print(f"  full step   {sm:.2f} / {p50(stepT):.2f}  (sync-fenced end-to-end)")
    print(f"  front-end fraction = HOST_TOTAL/full_step = {host_sum/sm:.3f}")
    print(f"\nPHASE tag={a.tag} front=pytorch adam={a.adam} dModel={a.emb_dim} layers={a.num_layers} "
          f"zero_grad={zm:.2f} forward={fm:.2f} loss={lm:.2f} backward={bm:.2f} optim={om:.2f} "
          f"host_total={host_sum:.2f} full_step={sm:.2f} frontend_frac={host_sum/sm:.3f}")

    # torch.profiler: host-side operator and autograd breakdown
    try:
        from torch.profiler import profile, ProfilerActivity
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])
        with profile(activities=acts) as prof:
            for _ in range(10):
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, V), target)
                loss.backward(); opt.step()
            _sync()
        print("\n########## torch.profiler: host CPU self-time top-15 ##########")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
    except Exception as e:
        print(f"[torch.profiler skipped: {e}]")
    print(f"=== DONE tag={a.tag} ===")


if __name__ == "__main__":
    main()
