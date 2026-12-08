#!/usr/bin/env python3
"""0/1 knapsack solver -- exact, fast, standard library only.

Protocol (make.fun program/v1 pack):
  * The grader runs `python3 -P -s main.py` with one `<id>.in` file per case
    in MAKEFUN_INPUT_DIR (/input) and an empty MAKEFUN_OUTPUT_DIR (/output).
    For every `<id>.in` we write `<id>.out` there, one line per case.
  * Each input file holds a batch: first integer T, then per case a line
    with N and W, then N lines of weight and value. Each output line holds
    the maximum achievable total value within capacity W (exact optimum).
  * If standard input carries data instead (local runs, pipes), we solve
    that batch and print the answers; this also covers a grader that pipes
    the case in. Answers are printed to stdout in file mode too.

Method, chosen per case by estimated cost (all methods are exact):
  * meet-in-the-middle for small N,
  * capacity DP (list-comprehension vectorised inner step) for small W,
  * value DP (min weight per value) for small total value,
  * Pareto-frontier DP otherwise, with a short probe first (if the
    frontier stays small over the first items it beats either dense DP,
    otherwise the dense DP is used) and an adaptive switch to capacity
    or value DP if the frontier ever grows too large.

Pre-processing (all exact): zero/negative-weight positive-value items are
always taken; non-positive-value items are dropped; items heavier than W
are dropped; if the remaining items all fit, their total value is the
answer. (No dominance pruning: for 0/1 knapsack a "dominated" item can
still belong to the optimum together with its dominator.)

Deterministic: no randomness, no dict-order dependence, no wall clock.
"""

import os
import sys
from bisect import bisect_right

# Cost model, in rough element operations of the inner step. A list
# comprehension step costs ~70 ns per element on the grading hardware
# class, so 3M operations is ~0.2 s; the preferred paths stay under it.
_PREFERRED_OPS = 3_000_000
_MAX_OPS = 12_000_000
_MITM_MAX_N = 34
_FRONTIER_SWITCH = 60_000


def _cap_dp(items, W):
    """Max value with capacity at most W; items are (weight, value)."""
    dp = [0] * (W + 1)
    for wi, vi in items:
        if wi > W:
            continue
        shifted = [x + vi for x in dp[:W + 1 - wi]]
        seg = dp[wi:]
        dp[wi:] = [a if a >= b else b for a, b in zip(seg, shifted)]
    return dp[W]


def _val_dp(items, W, V):
    """DP over total value: dp[v] = min weight achieving value v."""
    big = 1 << 62
    dp = [big] * (V + 1)
    dp[0] = 0
    for wi, vi in items:
        shifted = [x + wi for x in dp[:V + 1 - vi]]
        seg = dp[vi:]
        dp[vi:] = [a if a <= b else b for a, b in zip(seg, shifted)]
    for v in range(V, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _pareto_subsets(items, W):
    """All Pareto-optimal (weight, value) subset sums of items.

    Subsets are built by doubling; a dominated subset can never lead to
    an optimal completion, so the list is pruned to its Pareto frontier
    whenever it grows large (the threshold rises when pruning barely
    shrinks it, so adversarial inputs do not pay a sort every step).
    """
    sums = [(0, 0)]
    threshold = 2048
    for wi, vi in items:
        sums += [(w + wi, v + vi) for w, v in sums if w + wi <= W]
        if len(sums) > threshold:
            sums.sort()
            pruned = []
            best = -1
            for w, v in sums:
                if v > best:
                    pruned.append((w, v))
                    best = v
            if len(pruned) > threshold // 2:
                threshold = len(pruned) * 4
            sums = pruned
    sums.sort()
    out = []
    best = -1
    for w, v in sums:
        if v > best:
            out.append((w, v))
            best = v
    return out


def _mitm(items, W):
    """Meet-in-the-middle: split, enumerate, prune, binary search."""
    half = len(items) // 2
    left = _pareto_subsets(items[:half], W)
    right = _pareto_subsets(items[half:], W)
    rw = [w for w, _v in right]
    rv = [v for _w, v in right]
    best = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > best:
                best = tot
    return best


def _frontier_step(frontier, wi, vi, W):
    """One item of the Pareto-frontier DP; frontier stays sorted by
    weight with strictly increasing value."""
    new = [(w + wi, v + vi) for w, v in frontier if w + wi <= W]
    if not new:
        return frontier
    merged = frontier + new
    merged.sort()
    pruned = []
    best = -1
    for w, v in merged:
        if v > best:
            pruned.append((w, v))
            best = v
    return pruned


def _frontier_probe(items, W, k=32, abort_at=4000):
    """Run the frontier DP over the first k items. Returns the frontier,
    or None if it grows past abort_at (frontier is the wrong tool here)."""
    frontier = [(0, 0)]
    for wi, vi in items[:k]:
        frontier = _frontier_step(frontier, wi, vi, W)
        if len(frontier) > abort_at:
            return None
    return frontier


def _frontier_dp(items, W, init=None, start=0):
    """Sparse Pareto-frontier DP; switches to a dense DP if it explodes.
    init/start let a probe's frontier be resumed instead of restarted."""
    frontier = [(0, 0)] if init is None else init
    switch_at = _FRONTIER_SWITCH
    idx = start
    n = len(items)
    while idx < n:
        wi, vi = items[idx]
        idx += 1
        frontier = _frontier_step(frontier, wi, vi, W)
        if len(frontier) <= switch_at:
            continue
        # Frontier too large: try to finish with a dense DP over the
        # remaining items. If neither fits, raise the bar and carry on.
        rest = items[idx:]
        if W <= 300_000:
            dp = [0] * (W + 1)
            for w, v in frontier:
                if v > dp[w]:
                    dp[w] = v
            for c in range(1, W + 1):
                if dp[c] < dp[c - 1]:
                    dp[c] = dp[c - 1]
            for wi2, vi2 in rest:
                if wi2 > W:
                    continue
                shifted = [x + vi2 for x in dp[:W + 1 - wi2]]
                seg = dp[wi2:]
                dp[wi2:] = [a if a >= b else b
                            for a, b in zip(seg, shifted)]
            return dp[W]
        v_total = frontier[-1][1] + sum(v for _w, v in rest)
        if v_total <= 300_000:
            big = 1 << 62
            dp = [big] * (v_total + 1)
            for w, v in frontier:
                if w < dp[v]:
                    dp[v] = w
            for wi2, vi2 in rest:
                shifted = [x + wi2 for x in dp[:v_total + 1 - vi2]]
                seg = dp[vi2:]
                dp[vi2:] = [a if a <= b else b
                            for a, b in zip(seg, shifted)]
            for v in range(v_total, -1, -1):
                if dp[v] <= W:
                    return v
            return 0
        switch_at = len(frontier) * 4
    return frontier[-1][1]


def solve_case(raw_items, W):
    """Exact optimum for one case. raw_items: iterable of (weight, value)."""
    base = 0
    items = []
    for w, v in raw_items:
        if v <= 0:
            continue  # never helps; a non-positive value is never taken
        if w <= 0:
            base += v  # always taken: frees capacity and adds value
            continue
        if w > W:
            continue  # can never fit
        items.append((w, v))
    if not items:
        return base
    # NOTE: no dominance pruning here. Dropping an item just because a
    # lighter, more valuable item exists is WRONG for 0/1 knapsack: the
    # optimal solution can contain both (e.g. W=6, items (2,14) and
    # (4,1): the optimum 15 uses both, yet (2,14) "dominates" (4,1)).
    # Dominance only gives a precedence constraint, not a removal.
    total_w = sum(w for w, _v in items)
    total_v = sum(v for _w, v in items)
    if total_w <= W:
        return base + total_v
    n = len(items)
    cap_cost = n * (W + 1)
    val_cost = n * (total_v + 1)
    if n <= _MITM_MAX_N:
        mitm_cost = 1 << (n // 2 + 1)
        if mitm_cost <= cap_cost and mitm_cost <= val_cost:
            return base + _mitm(items, W)
    if cap_cost <= val_cost and cap_cost <= _PREFERRED_OPS:
        return base + _cap_dp(items, W)
    if val_cost < cap_cost and val_cost <= _PREFERRED_OPS:
        return base + _val_dp(items, W, total_v)
    if n <= _MITM_MAX_N:
        return base + _mitm(items, W)
    # Both dense DPs look expensive: probe the frontier DP on the first
    # items. If it stays small, it will beat either dense DP; if it
    # explodes, fall through to the dense choice below.
    probe = _frontier_probe(items, W)
    if probe is not None:
        return base + _frontier_dp(items, W, init=probe,
                                   start=min(n, 32))
    if cap_cost <= _MAX_OPS:
        return base + _cap_dp(items, W)
    if val_cost <= _MAX_OPS:
        return base + _val_dp(items, W, total_v)
    return base + _frontier_dp(items, W)


def solve_batch(data):
    """Parse one batch (T cases) from ints and return answer lines."""
    it = iter(data)
    try:
        t = next(it)
    except StopIteration:
        return []
    out = []
    for _ in range(t):
        try:
            n = next(it)
            w = next(it)
        except StopIteration:
            break
        items = []
        for _i in range(n):
            try:
                wi = next(it)
                vi = next(it)
            except StopIteration:
                break
            items.append((wi, vi))
        out.append(str(solve_case(items, w)))
    return out


def _read_ints_from_stdin():
    """Batch ints from stdin, or None when stdin carries nothing (the
    grader closes it: a closed descriptor must not fail the run)."""
    try:
        if sys.stdin is None or sys.stdin.isatty():
            return None
        raw = sys.stdin.buffer.read()
    except (OSError, ValueError):
        return None
    if not raw.strip():
        return None
    return list(map(int, raw.split()))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    answers_all = []

    in_files = []
    try:
        names = sorted(os.listdir(in_dir))
        in_files = [nm for nm in names if nm.endswith(".in")]
    except OSError:
        in_files = []

    if in_files:
        for nm in in_files:
            with open(os.path.join(in_dir, nm), "rb") as fh:
                data = list(map(int, fh.read().split()))
            lines = solve_batch(data)
            answers_all.extend(lines)
            out_name = nm[:-3] + ".out"
            out_path = os.path.join(out_dir, out_name)
            text = "".join(line + "\n" for line in lines)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text)
            try:
                os.chmod(out_path, 0o644)
            except OSError:
                pass

    stdin_data = _read_ints_from_stdin()
    if stdin_data is not None:
        lines = solve_batch(stdin_data)
        answers_all.extend(lines)

    if answers_all:
        sys.stdout.write("\n".join(answers_all) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
