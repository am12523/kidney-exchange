"""Turn the per-solve CSVs into the tables quoted in the README and report.

Experiments 1 and 2 use the Gurobi runs, 3 and 4 the HiGHS runs.
"""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
ID = ["pool_size", "instance"]


def load(solver):
    return pd.read_csv(RESULTS / f"runs_{solver}.csv")


def formulations(runs):
    """Experiment 1: edge vs cycle model, caps 2 and 3."""
    d = runs[runs.model.isin(["edge", "cycle"]) & runs.cap.isin([2, 3])].copy()
    d["cap"] = d.cap.astype(int)
    solved = d.status == "optimal"
    d["gap"] = (100 * (d.lp_bound - d.objective) / d.objective).where(solved & (d.objective > 0))
    d["seconds"] = d.total_sec.where(solved)
    out = d.groupby(["cap", "pool_size", "model"]).agg(
        pools=("instance", "size"), solved=("status", lambda s: (s == "optimal").sum()),
        median_sec=("seconds", "median"), max_sec=("seconds", "max"), mean_lp_gap_pct=("gap", "mean"))
    return out.round({"median_sec": 4, "max_sec": 4, "mean_lp_gap_pct": 2})


def agreement(runs):
    """Pools where both models were solved to optimality, and how many disagree."""
    d = runs[(runs.status == "optimal") & runs.cap.isin([2, 3])]
    wide = d.pivot_table(index=["cap", *ID], columns="model", values="objective").dropna()
    return len(wide), int(((wide.edge - wide.cycle).abs() > 1e-6).sum())


def cycle_cap(runs):
    """Experiment 2: mean transplants per pool under each cap.

    When cap 3 already matches the uncapped optimum, cap 4 must be the same number,
    so it is filled in even where the 4-cycle model was too big to solve.
    """
    d = runs[(runs.status == "optimal") & runs.model.isin(["uncapped", "cycle"])].copy()
    d["plan"] = d.cap.map({2: "cap2", 3: "cap3", 4: "cap4"}).fillna("uncapped")
    wide = d.pivot(index=ID, columns="plan", values="transplants")
    wide["cap4"] = wide.cap4.fillna(wide.cap3.where(wide.cap3 == wide.uncapped))
    g = wide.groupby("pool_size")
    out = g[["cap2", "cap3", "uncapped"]].mean()
    out.insert(2, "cap4_low", wide.cap4.fillna(wide.cap3).groupby("pool_size").mean())
    out.insert(3, "cap4_high", wide.cap4.fillna(wide.uncapped).groupby("pool_size").mean())
    out["cap3_is_uncapped"] = (wide.cap3 == wide.uncapped).groupby("pool_size").sum()
    out["pools"] = g.size()
    return out.round(2)


def blood_types(runs):
    """Experiment 2: share of patients matched by blood type, 512-pair pools."""
    from collections import Counter
    import sys
    sys.path.insert(0, str(RESULTS.parent))
    from kidney_exchange.data import BLOOD_TYPES, load_instance

    d = runs[(runs.pool_size == 512) & (runs.status == "optimal") & runs.model.isin(["uncapped", "cycle"])]
    patients = Counter()
    for i in d.instance.unique():
        patients.update(nx_type for _, nx_type in load_instance(512, int(i)).nodes(data="patient"))
    matched = d.groupby(d.cap.fillna(0).astype(int))[[f"matched_{b}" for b in BLOOD_TYPES]].sum()
    matched.columns = BLOOD_TYPES
    matched.index = ["uncapped" if c == 0 else f"cap{c}" for c in matched.index]
    return (100 * matched / pd.Series(patients)[list(BLOOD_TYPES)]).round(2)


def priority(runs):
    """Experiment 3: bonus beta for matching highly sensitized patients, cap 3."""
    d = runs[(runs.model == "cycle") & (runs.cap == 3) & runs.q.isna() & (runs.pool_size <= 256)].copy()
    d["others"] = d.pool_size - d.high_pra
    d["matched_others"] = d.transplants - d.matched_high_pra
    s = d.groupby(["pool_size", "beta"]).agg(
        mean_transplants=("transplants", "mean"), matched_high=("matched_high_pra", "sum"), high=("high_pra", "sum"),
        matched_others=("matched_others", "sum"), others=("others", "sum"))
    s["high_pct"] = 100 * s.matched_high / s.high
    s["others_pct"] = 100 * s.matched_others / s.others
    return s.round(2)


def failure_risk(runs):
    """Experiment 4: expected completed transplants when donations can fall through."""
    d = runs[(runs.model == "cycle") & (runs.beta == 0) & (runs.pool_size <= 256)]
    expected = lambda r, q: 2 * r.two_way * (1 - q) ** 2 + 3 * r.three_way * (1 - q) ** 3
    base = {cap: d[(d.cap == cap) & d.q.isna()].set_index(ID) for cap in (2, 3)}
    rows = []
    for q in sorted(d.q.dropna().unique()):
        aware = d[(d.cap == 3) & (d.q == q)].set_index(ID)
        rows.append(pd.DataFrame({
            "q": q, "cap2_plan": expected(base[2], q), "cap3_plan": expected(base[3], q),
            "risk_aware_plan": expected(aware, q), "planned": aware.transplants,
            "share_two_way": 100 * aware.two_way / (aware.two_way + aware.three_way)}))
    s = pd.concat(rows).groupby(["pool_size", "q"]).mean()
    s["gain_over_cap3_pct"] = 100 * (s.risk_aware_plan / s.cap3_plan - 1)
    return s.round(3)


def main():
    gurobi, highs = load("gurobi"), load("highs")
    both, differ = agreement(gurobi)
    print(f"Edge and cycle models both solved {both} pool/cap cases; {differ} disagree\n")
    tables = {
        "formulations": formulations(gurobi), "cycle_cap": cycle_cap(gurobi), "blood_types": blood_types(gurobi),
        "priority": priority(highs), "failure_risk": failure_risk(highs),
    }
    for name, table in tables.items():
        table.to_csv(RESULTS / f"{name}.csv")
        print(f"{name}\n{table.to_string()}\n")


if __name__ == "__main__":
    main()
