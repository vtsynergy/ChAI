#!/usr/bin/env python3
import re
import sys


def curve(path):
    out = []
    for line in open(path):
        m = re.search(r"step\s+(\d+)\s+loss\s+([0-9.eE+-nan]+)", line)
        if m:
            out.append(float(m.group(2)))
    return out


def main():
    chai = curve(sys.argv[1])
    pt = curve(sys.argv[2])
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    n = min(len(chai), len(pt))
    if n == 0:
        print("FAIL: no loss lines parsed")
        sys.exit(1)
    print(f"{'step':>4} {'ChAI':>14} {'PyTorch':>14} {'abs_diff':>12}")
    max_abs = 0.0
    for i in range(n):
        d = abs(chai[i] - pt[i])
        max_abs = max(max_abs, d)
        if i < 5 or i == n - 1:
            print(f"{i+1:>4} {chai[i]:>14.6f} {pt[i]:>14.6f} {d:>12.2e}")
    rel = max_abs / (abs(pt[0]) + 1e-9)
    print(f"\nmax abs loss diff over {n} steps = {max_abs:.3e}  (rel to initial = {rel:.3e})")
    ok = max_abs < tol
    print("PARITY PASS" if ok else f"PARITY FAIL (tol={tol:.1e})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
