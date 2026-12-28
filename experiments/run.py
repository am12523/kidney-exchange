"""Run the experiments and append one row per solve to a CSV.

    python experiments/run.py                          # everything, HiGHS
    python experiments/run.py --exp 1 --sizes 16 32    # quick look
    python experiments/run.py --exp 1 2 --solver gurobi --workers 3

Rows already in the output file are skipped, so a run can be stopped and restarted.
The full grid takes a few hours, nearly all of it the edge model at 128+ pairs.
"""

import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kidney_exchange.data import BLOOD_TYPES, POOL_SIZES, instances, is_high_pra, load_instance  # noqa: E402
from kidney_exchange.models import check, solve_cycle, solve_edge, solve_uncapped  # noqa: E402

# (model, cycle cap, beta, q)
EXPERIMENTS = {
    1: [(m, cap, 0.0, None) for m in ("edge", "cycle") for cap in (2, 3)],
    2: [("uncapped", None, 0.0, None)] + [("cycle", cap, 0.0, None) for cap in (2, 3, 4)],
    3: [("cycle", 3, beta, None) for beta in (0.0, 0.5, 1.0, 2.0, 5.0)],
    4: [("cycle", cap, 0.0, None) for cap in (2, 3)] + [("cycle", 3, 0.0, q) for q in (0.1, 0.2, 0.3, 0.5)],
}
KEY = ["solver", "model", "cap", "beta", "q", "pool_size", "instance"]
COLUMNS = KEY + [
    "status", "objective", "lp_bound", "transplants", "two_way", "three_way", "four_way",
    "high_pra", "matched_high_pra", *(f"matched_{b}" for b in BLOOD_TYPES),
    "nodes", "n_vars", "n_cons", "n_paths", "n_cycles",
    "build_sec", "lp_sec", "solve_sec", "total_sec",
]


def solve(task, time_limit):
    solver, model, cap, beta, q, size, i = task
    g = load_instance(size, i)
    common = dict(solver=solver, time_limit=time_limit)
    if model == "uncapped":
        res = solve_uncapped(g, **common)
    elif model == "edge":
        res = solve_edge(g, cap, beta=beta, **common)
    else:
        res = solve_cycle(g, cap, beta=beta, q=q, **common)
    problems = check(g, res, beta, q)
    if problems:
        raise RuntimeError(f"{task}: {problems}")
    return to_row(g, task, res)


def to_row(g, task, res):
    row = dict(zip(KEY, task))
    for name in ("status", "objective", "lp_bound", "nodes", "n_vars", "n_cons", "n_paths",
                 "n_cycles", "build_sec", "lp_sec", "solve_sec", "total_sec"):
        row[name] = getattr(res, name)
    row["high_pra"] = sum(is_high_pra(g, v) for v in g)
    if res.objective is not None:
        length = Counter(len(c) for c in res.cycles)
        blood = Counter(g.nodes[v]["patient"] for v in res.matched)
        row.update(
            transplants=res.transplants,
            matched_high_pra=sum(is_high_pra(g, v) for v in res.matched),
            **{f"matched_{b}": blood[b] for b in BLOOD_TYPES},
        )
        if task[2] is not None:
            row.update(two_way=length[2], three_way=length[3], four_way=length[4])
    return {k: ("" if row.get(k) is None else row[k]) for k in COLUMNS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=int, nargs="+", default=[1, 2, 3, 4], choices=EXPERIMENTS)
    p.add_argument("--sizes", type=int, nargs="+", default=POOL_SIZES)
    p.add_argument("--solver", default="highs", choices=["highs", "gurobi"])
    p.add_argument("--time-limit", type=float, default=300)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or ROOT / "results" / f"my_runs_{args.solver}.csv"

    done = set()
    if out.exists():
        with out.open() as f:
            done = {tuple(r[k] for k in KEY) for r in csv.DictReader(f)}
    settings = dict.fromkeys(s for e in args.exp for s in EXPERIMENTS[e])  # experiments share some solves
    tasks = [(args.solver, *s, n, i) for n in args.sizes for s in settings
             for i in range(1, len(instances()[n]) + 1)]
    todo = [t for t in tasks if tuple("" if x is None else str(x) for x in t) not in done]
    print(f"{len(tasks)} solves, {len(tasks) - len(todo)} already in {out.name}")

    new = not out.exists()
    with out.open("a", newline="") as f, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(f, COLUMNS)
        if new:
            writer.writeheader()
        for job in as_completed([pool.submit(solve, t, args.time_limit) for t in todo]):
            row = job.result()
            writer.writerow(row)
            f.flush()
            print(f"{row['model']:8} cap={row['cap'] or '-'} beta={row['beta']} q={row['q'] or 0} "
                  f"{row['pool_size']:>3} pairs #{row['instance']:<2} {row['status']:10} "
                  f"{row['transplants'] or '-':>4} transplants  {row['total_sec']:.2f}s")


if __name__ == "__main__":
    main()
