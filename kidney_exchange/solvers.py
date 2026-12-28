"""Solve  max c'x  s.t.  lo <= Ax <= hi,  0 <= x <= 1  with HiGHS or Gurobi.

One thread, zero MIP gap and a fixed seed in both, so runs can be compared.
"""

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    status: str
    objective: float | None
    x: np.ndarray | None
    nodes: int
    seconds: float


def solve_highs(c, A, lo, hi, integer, time_limit=300, seed=0):
    import highspy

    start = time.perf_counter()
    m, n = A.shape
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.sense_ = highspy.ObjSense.kMaximize
    lp.col_cost_ = np.asarray(c, dtype=float)
    lp.col_lower_, lp.col_upper_ = np.zeros(n), np.ones(n)
    lp.row_lower_, lp.row_upper_ = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * n

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", int(seed))
    h.setOptionValue("time_limit", max(float(time_limit), 1e-3))
    if integer:
        h.setOptionValue("mip_rel_gap", 0.0)
    else:
        h.setOptionValue("solver", "simplex")  # returns a vertex, which solve_uncapped needs
    h.passModel(lp)
    h.run()

    status = {
        highspy.HighsModelStatus.kOptimal: "optimal",
        highspy.HighsModelStatus.kTimeLimit: "time_limit",
    }.get(h.getModelStatus(), "error")
    info = h.getInfo()
    found = info.primal_solution_status == 2  # 2 = feasible
    return Solution(
        status,
        float(info.objective_function_value) if found else None,
        np.asarray(h.getSolution().col_value) if found else None,
        int(info.mip_node_count) if integer else 0,
        time.perf_counter() - start,
    )


def solve_gurobi(c, A, lo, hi, integer, time_limit=300, seed=0):
    """Needs a licence for anything over 2,000 variables or constraints
    (academic licences are free)."""
    import gurobipy as gp
    from gurobipy import GRB

    start = time.perf_counter()
    A = A.tocsr()
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    with gp.Env(params={"OutputFlag": 0, "Threads": 1, "Seed": int(seed), "MIPGap": 0.0}) as env:
        with gp.Model(env=env) as m:
            x = m.addMVar(A.shape[1], ub=1.0, vtype=GRB.BINARY if integer else GRB.CONTINUOUS)
            m.setObjective(np.asarray(c, dtype=float) @ x, GRB.MAXIMIZE)
            equal = lo == hi
            if equal.any():
                m.addConstr(A[equal] @ x == hi[equal])
            m.addConstr(A[~equal] @ x <= hi[~equal])
            m.Params.TimeLimit = max(float(time_limit), 0.0)
            if not integer:
                m.Params.Method = 1  # dual simplex, for the same reason as above
            m.optimize()
            status = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit"}.get(m.Status, "error")
            found = m.SolCount > 0
            return Solution(
                status,
                float(m.ObjVal) if found else None,
                x.X.copy() if found else None,
                int(m.NodeCount),
                time.perf_counter() - start,
            )


SOLVERS = {"highs": solve_highs, "gurobi": solve_gurobi}
