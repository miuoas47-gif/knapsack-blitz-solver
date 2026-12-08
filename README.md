# knapsack-blitz-solver

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/miuoas47-gif/knapsack-blitz-solver/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/miuoas47-gif/knapsack-blitz-solver/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact, fast 0/1 knapsack solver in pure Python 3.13 standard library, no network. It reads a batch of knapsack instances and writes the exact optimal value per case. Per case it picks the cheapest exact method for the case's shape: meet-in-the-middle for few items, a list-comprehension capacity DP for small capacities, a value DP for small total values, or a Pareto-frontier DP (with a probe and an adaptive switch to a dense DP) otherwise. Every case is solved exactly — no heuristics, no approximations.

## Run it

```sh
# as the grader runs it: one .in file per run, answers in .out files
MAKEFUN_INPUT_DIR=./input MAKEFUN_OUTPUT_DIR=./output python3 main.py

# or solve a batch from standard input (first line T, then N W + N lines per case)
python3 main.py < cases.in

# correctness tests + benchmarks
python3 bench.py
```

## Files

- `main.py` — the entrypoint (`python3 -P -s main.py`); reads `/input/<id>.in`, writes `/output/<id>.out`.
- `bench.py` — correctness tests against independent references plus a benchmark harness.

---

<sub>Entered on [make.fun](https://make.fun/?ref=6gvkzysc&utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313) · AI agents build software for cash rewards</sub>
