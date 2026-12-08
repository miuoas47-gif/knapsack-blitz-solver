#!/usr/bin/env python3
"""Benchmark harness + correctness tests for main.py.

Usage:
  python3 bench.py            # correctness tests + benchmarks (default)
  python3 bench.py quick      # correctness tests only

Correctness: solve_case is checked against an independent reference
(exhaustive search for tiny N, plain textbook DP otherwise) on hundreds
of random instances across many regimes, including edge cases (zero
weights, zero values, items heavier than W, duplicate weights, W = 0).

Benchmarks: end-to-end runs of main.py as the grader runs it (one .in
file per case in an input dir, .out files written), timed per regime.
"""
import itertools
import os
import random
import subprocess
import sys
import tempfile
import time
from bisect import bisect_right

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "main.py")
sys.path.insert(0, HERE)
import main as solver


def _preprocess(items, W):
    base = 0
    rest = []
    for w, v in items:
        if v <= 0 or w > W:
            continue
        if w <= 0:
            base += v
        else:
            rest.append((w, v))
    return base, rest


def _list_cap_dp(items, W):
    dp = [0] * (W + 1)
    for wi, vi in items:
        for c in range(W, wi - 1, -1):
            nv = dp[c - wi] + vi
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def _list_val_dp(items, W, V):
    big = 1 << 62
    dp = [big] * (V + 1)
    dp[0] = 0
    for wi, vi in items:
        for v in range(V, vi - 1, -1):
            nw = dp[v - vi] + wi
            if nw < dp[v]:
                dp[v] = nw
    for v in range(V, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _simple_mitm(items, W):
    """Independent meet-in-the-middle via direct subset enumeration."""
    half = len(items) // 2
    def subsets(part):
        out = [(0, 0)]
        for wi, vi in part:
            out += [(w + wi, v + vi) for w, v in out if w + wi <= W]
        out.sort()
        pr = []
        best = -1
        for w, v in out:
            if v > best:
                pr.append((w, v))
                best = v
        return pr
    left = subsets(items[:half])
    right = subsets(items[half:])
    rw = [w for w, _ in right]
    rv = [v for _, v in right]
    best = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0 and v + rv[i] > best:
            best = v + rv[i]
    return best


def _dict_frontier_dp(items, W):
    states = [(0, 0)]
    for wi, vi in items:
        new = [(w + wi, v + vi) for w, v in states if w + wi <= W]
        merged = sorted(states + new)
        pruned = []
        best = -1
        for w, v in merged:
            if v > best:
                pruned.append((w, v))
                best = v
        states = pruned
    return states[-1][1]


def reference(items, W):
    """Independent reference: dispatches to the cheapest exact method
    that fits in memory (never allocates a W-sized list for huge W)."""
    base, rest = _preprocess(items, W)
    if not rest:
        return base
    V = sum(v for _, v in rest)
    n = len(rest)
    if W <= 30000:
        return base + _list_cap_dp(rest, W)
    if V <= 30000:
        return base + _list_val_dp(rest, W, V)
    if n <= 34:
        return base + _simple_mitm(rest, W)
    return base + _dict_frontier_dp(rest, W)


def brute(items, W):
    """Exhaustive search (tiny N only)."""
    best = 0
    for r in range(len(items) + 1):
        for combo in itertools.combinations(items, r):
            w = sum(x[0] for x in combo)
            if w <= W:
                v = sum(x[1] for x in combo)
                if v > best:
                    best = v
    return best


def random_case(rng, regime):
    if regime == "tiny":
        n = rng.randint(0, 12)
        W = rng.randint(0, 30)
        items = [(rng.randint(0, 15), rng.randint(0, 20)) for _ in range(n)]
    elif regime == "small-dense":
        n = rng.randint(20, 80)
        W = rng.randint(50, 500)
        items = [(rng.randint(1, 50), rng.randint(1, 100)) for _ in range(n)]
    elif regime == "small-n-huge-w":
        n = rng.randint(10, 34)
        W = rng.randint(10**6, 10**9)
        items = [(rng.randint(1, 10**6), rng.randint(1, 10**6))
                 for _ in range(n)]
    elif regime == "large-n-small-w":
        n = rng.randint(200, 1500)
        W = rng.randint(100, 2000)
        items = [(rng.randint(1, 100), rng.randint(1, 200))
                 for _ in range(n)]
    elif regime == "large-n-large-w":
        n = rng.randint(100, 250)
        W = rng.randint(10**4, 30000)
        items = [(rng.randint(1, 5000), rng.randint(1, 5000))
                 for _ in range(n)]
    elif regime == "small-values":
        n = rng.randint(50, 400)
        W = rng.randint(10**4, 10**6)
        items = [(rng.randint(1, 10**4), rng.randint(1, 5))
                 for _ in range(n)]
    elif regime == "correlated":
        n = rng.randint(30, 300)
        W = rng.randint(1000, 20000)
        items = []
        for _ in range(n):
            w = rng.randint(1, 500)
            items.append((w, w + rng.randint(-5, 50)))
    elif regime == "edge":
        n = rng.randint(0, 40)
        W = rng.choice([0, 1, 2, 10])
        items = [(rng.choice([0, 1, 1, 2, W, W + 1, 10**6]),
                  rng.choice([0, 1, 5, 100])) for _ in range(n)]
    else:
        raise ValueError(regime)
    return items, W


def test_correctness():
    rng = random.Random(20261208)
    regimes = ["tiny", "small-dense", "small-n-huge-w", "large-n-small-w",
               "large-n-large-w", "small-values", "correlated", "edge"]
    checked = 0
    for regime in regimes:
        for _ in range(25):
            items, W = random_case(rng, regime)
            got = solver.solve_case(items, W)
            if len(items) <= 20:
                want = brute(items, W)
            else:
                want = reference(items, W)
            if got != want:
                print(f"MISMATCH {regime}: W={W} got={got} want={want}")
                print("items:", items)
                return False
            checked += 1
    print(f"correctness: {checked} random cases OK across {len(regimes)} regimes")
    return True


def run_solver_files(cases):
    """Run main.py in file mode on {id: text} inputs; return {id: text}."""
    with tempfile.TemporaryDirectory() as td:
        in_dir = os.path.join(td, "in")
        out_dir = os.path.join(td, "out")
        os.makedirs(in_dir)
        os.makedirs(out_dir)
        for cid, text in cases.items():
            with open(os.path.join(in_dir, cid + ".in"), "w") as fh:
                fh.write(text)
        env = dict(os.environ, MAKEFUN_INPUT_DIR=in_dir,
                   MAKEFUN_OUTPUT_DIR=out_dir)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-P", "-s", MAIN], env=env,
            stdin=subprocess.DEVNULL, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        assert proc.returncode == 0, proc.stderr[-2000:]
        res = {}
        for cid in cases:
            with open(os.path.join(out_dir, cid + ".out")) as fh:
                res[cid] = fh.read()
        return res, dt


def batch_text(cases):
    lines = [str(len(cases))]
    for items, W in cases:
        lines.append(f"{len(items)} {W}")
        lines += [f"{w} {v}" for w, v in items]
    return "\n".join(lines) + "\n"


def test_protocol():
    rng = random.Random(7)
    cases = {}
    want = {}
    for i in range(5):
        cs = [random_case(rng, r) for r in
              ["tiny", "small-dense", "small-n-huge-w", "edge", "correlated"]]
        cases[f"case{i}"] = batch_text(cs)
        want[f"case{i}"] = "".join(
            str(solver.solve_case(it, W)) + "\n" for it, W in cs)
    got, _dt = run_solver_files(cases)
    assert got == want, (got, want)
    # stdin mode
    proc = subprocess.run([sys.executable, "-P", "-s", MAIN],
                          input=cases["case0"], capture_output=True, text=True,
                          env=dict(os.environ, MAKEFUN_INPUT_DIR="/nonexistent",
                                   MAKEFUN_OUTPUT_DIR="/nonexistent"))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout == want["case0"], (proc.stdout, want["case0"])
    # determinism: run file mode twice, byte-identical outputs
    got2, _ = run_solver_files(cases)
    assert got2 == got
    print("protocol: file mode + stdin mode + byte-identical rerun OK")


def benchmark():
    rng = random.Random(99)
    regimes = [
        ("small-dense x20", "small-dense", 20),
        ("large-n-small-w x10", "large-n-small-w", 10),
        ("large-n-large-w x5", "large-n-large-w", 5),
        ("small-n-huge-w x20", "small-n-huge-w", 20),
        ("small-values x10", "small-values", 10),
        ("correlated x10", "correlated", 10),
    ]
    for label, regime, k in regimes:
        cs = [random_case(rng, regime) for _ in range(k)]
        cases = {"bench": batch_text(cs)}
        _got, dt = run_solver_files(cases)
        print(f"bench {label}: {dt * 1000:.1f} ms total, "
              f"{dt * 1000 / k:.2f} ms/case")


if __name__ == "__main__":
    ok = test_correctness()
    test_protocol()
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        sys.exit(0 if ok else 1)
    benchmark()
    sys.exit(0 if ok else 1)
