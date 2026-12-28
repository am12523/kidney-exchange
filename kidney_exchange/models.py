"""The three exchange models.

solve_uncapped  assignment LP with no limit on cycle length (upper bound)
solve_edge      one binary per arc, one constraint per path that is too long
solve_cycle     one binary per short cycle, one packing constraint per pair

Each builds a sparse 0/1 program and hands it to HiGHS or Gurobi (see solvers.py).
"""

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix

from .data import is_high_pra
from .solvers import SOLVERS

# Stop before running out of memory. Hitting one of these is recorded as a result:
# it says the formulation is too big for the pool.
MAX_PATHS = 2_000_000
MAX_CYCLES = 1_000_000


class TooBig(Exception):
    pass


class OutOfTime(Exception):
    pass


@dataclass
class Result:
    model: str
    cap: int | None
    status: str = "error"  # optimal, time_limit, too_big, error
    objective: float | None = None
    lp_bound: float | None = None
    cycles: list = field(default_factory=list)
    nodes: int | None = None  # branch and bound nodes
    n_vars: int | None = None
    n_cons: int | None = None
    n_paths: int | None = None
    n_cycles: int | None = None
    build_sec: float | None = None
    lp_sec: float | None = None
    solve_sec: float | None = None
    total_sec: float | None = None

    @property
    def matched(self):
        return sorted(v for c in self.cycles for v in c)

    @property
    def transplants(self):
        return sum(len(c) for c in self.cycles)

    def expected_transplants(self, q):
        """Expected completions if each donation falls through with probability q
        and one failure cancels the whole cycle."""
        return sum(len(c) * (1 - q) ** len(c) for c in self.cycles)


# ---- building blocks ----

def cycle_arcs(g):
    """Arcs that can be part of a cycle: both ends in the same strongly connected
    component. Dropping the rest shrinks the models without changing the optimum."""
    comp = {v: k for k, nodes in enumerate(nx.strongly_connected_components(g)) for v in nodes}
    return sorted((u, v) for u, v in g.edges if u != v and comp[u] == comp[v])


def enumerate_paths(arcs, length, deadline=np.inf, limit=None):
    """Every simple path with `length` arcs, as rows of arc indices."""
    limit = MAX_PATHS if limit is None else limit
    out = {}
    for k, (u, v) in enumerate(arcs):
        out.setdefault(u, []).append((v, k))
    paths, path, seen = [], [], set()

    def extend(u):
        for v, k in out.get(u, ()):
            if v in seen:
                continue
            path.append(k)
            if len(path) == length:
                paths.append(tuple(path))
                if len(paths) > limit:
                    raise TooBig(f"more than {limit:,} path constraints")
                if len(paths) % 20_000 == 0 and time.perf_counter() > deadline:
                    raise OutOfTime
            else:
                seen.add(v)
                extend(v)
                seen.discard(v)
            path.pop()

    for s in out:
        seen = {s}
        extend(s)
    return np.array(paths, dtype=np.int32).reshape(-1, length)


def enumerate_cycles(g, cap, deadline=np.inf, limit=None):
    """Every simple cycle with 2 to `cap` pairs, written from its smallest pair id.

    Starting from the smallest id stops the same cycle showing up once per rotation.
    A cycle and its reverse are different exchanges, so both are kept.
    """
    limit = MAX_CYCLES if limit is None else limit
    cycles = []
    for comp in nx.strongly_connected_components(g):
        if len(comp) < 2:
            continue
        out = {u: sorted(v for v in g.successors(u) if v in comp and v != u) for u in comp}
        for s in sorted(comp):
            if time.perf_counter() > deadline:
                raise OutOfTime
            closes = {u for u in g.predecessors(s) if u in comp and u != s}
            path, seen = [s], {s}

            def extend(u):
                if u in closes and len(path) > 1:
                    cycles.append(tuple(path))
                    if len(cycles) > limit:
                        raise TooBig(f"more than {limit:,} cycles")
                if len(path) == cap:
                    return
                last = len(path) == cap - 1
                for v in out[u]:
                    if v > s and v not in seen and (not last or v in closes):
                        path.append(v)
                        seen.add(v)
                        extend(v)
                        seen.discard(v)
                        path.pop()

            extend(s)
    return cycles


def cycle_weights(g, cycles, beta=0.0, q=None):
    """Objective weight of each cycle.

    beta: extra credit for matching a highly sensitized patient (0 = count transplants)
    q:    chance that any one donation falls through (None = assume none do)
    """
    w = {v: 1 + beta * is_high_pra(g, v) for v in g}
    return np.array([sum(w[v] for v in c) * (1 if q is None else (1 - q) ** len(c)) for c in cycles])


def arcs_to_cycles(arcs):
    """Follow each donor to the next patient until the chain closes."""
    nxt = dict(arcs)
    cycles = []
    while nxt:
        start = min(nxt)
        cycle, v = [start], nxt.pop(start)
        while v != start:
            cycle.append(v)
            v = nxt.pop(v)
        cycles.append(tuple(cycle))
    return cycles


# ---- models ----

def _edge_rows(arcs):
    """Two rows per pair: gives as much as it gets, and gives at most once."""
    nodes = sorted({v for a in arcs for v in a})
    pos = {v: k for k, v in enumerate(nodes)}
    k = np.arange(len(arcs))
    u = np.array([pos[a] for a, _ in arcs])
    v = np.array([pos[b] for _, b in arcs])
    n = len(nodes)
    rows = np.concatenate([u, v, n + u])
    cols = np.concatenate([k, k, k])
    vals = np.concatenate([np.ones(len(k)), -np.ones(len(k)), np.ones(len(k))])
    lo = np.r_[np.zeros(n), np.full(n, -np.inf)]
    hi = np.r_[np.zeros(n), np.ones(n)]
    return rows, cols, vals, lo, hi


def solve_uncapped(g, solver="highs", time_limit=300, seed=0):
    """Assignment LP. The matrix is totally unimodular, so a simplex solution is
    already 0/1 and no integer variables are needed."""
    start = time.perf_counter()
    res = Result("uncapped", None)
    arcs = cycle_arcs(g)
    if not arcs:
        return _empty(res, start)
    rows, cols, vals, lo, hi = _edge_rows(arcs)
    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), len(arcs))).tocsc()
    res.n_vars, res.n_cons = A.shape[1], A.shape[0]
    res.build_sec = time.perf_counter() - start

    sol = SOLVERS[solver](np.ones(len(arcs)), A, lo, hi, integer=False,
                          time_limit=time_limit - res.build_sec, seed=seed)
    res.status, res.lp_sec, res.nodes = sol.status, sol.seconds, 0
    if sol.status == "optimal":
        assert np.allclose(sol.x, sol.x.round(), atol=1e-6), "LP optimum should be integral"
        res.objective = res.lp_bound = sol.objective
        res.cycles = arcs_to_cycles(a for a, x in zip(arcs, sol.x) if x > 0.5)
    res.total_sec = time.perf_counter() - start
    return res


def solve_edge(g, cap, solver="highs", beta=0.0, time_limit=300, seed=0):
    """Edge formulation: for every path of `cap` arcs through cap + 1 different
    pairs, at most cap - 1 of its arcs can be used. That rules out exactly the
    cycles longer than `cap`."""
    start = time.perf_counter()
    res = Result("edge", cap)
    arcs = cycle_arcs(g)
    if not arcs:
        return _empty(res, start)
    try:
        paths = enumerate_paths(arcs, cap, deadline=start + time_limit)
    except (TooBig, OutOfTime) as stop:
        return _stopped(res, stop, start)

    rows, cols, vals, lo, hi = _edge_rows(arcs)
    n_base = len(lo)
    rows = np.concatenate([rows, n_base + np.repeat(np.arange(len(paths)), cap)])
    cols = np.concatenate([cols, paths.ravel()])
    vals = np.concatenate([vals, np.ones(paths.size)])
    lo = np.r_[lo, np.full(len(paths), -np.inf)]
    hi = np.r_[hi, np.full(len(paths), cap - 1.0)]
    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), len(arcs))).tocsc()
    c = np.array([1 + beta * is_high_pra(g, v) for _, v in arcs], dtype=float)

    res.n_paths = len(paths)
    x = _lp_then_ip(res, c, A, lo, hi, solver, start, time_limit, seed)
    if x is not None:
        res.cycles = arcs_to_cycles(a for a, on in zip(arcs, x) if on)
    return res


def solve_cycle(g, cap, solver="highs", beta=0.0, q=None, time_limit=300, seed=0):
    """Cycle formulation: list every cycle of up to `cap` pairs and pick a
    heaviest set in which no pair appears twice."""
    start = time.perf_counter()
    res = Result("cycle", cap)
    try:
        cycles = enumerate_cycles(g, cap, deadline=start + time_limit)
    except (TooBig, OutOfTime) as stop:
        return _stopped(res, stop, start)
    res.n_cycles = len(cycles)
    if not cycles:
        return _empty(res, start)

    pos = {v: k for k, v in enumerate(g)}
    rows = np.array([pos[v] for c in cycles for v in c])
    cols = np.repeat(np.arange(len(cycles)), [len(c) for c in cycles])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(g), len(cycles))).tocsc()
    x = _lp_then_ip(res, cycle_weights(g, cycles, beta, q), A, np.full(len(g), -np.inf),
                    np.ones(len(g)), solver, start, time_limit, seed)
    if x is not None:
        res.cycles = [c for c, on in zip(cycles, x) if on]
    return res


def _lp_then_ip(res, c, A, lo, hi, solver, start, time_limit, seed):
    """Solve the relaxation for its bound, then the 0/1 model, on one time budget."""
    left = lambda: time_limit - (time.perf_counter() - start)
    res.n_vars, res.n_cons = A.shape[1], A.shape[0]
    res.build_sec = time.perf_counter() - start

    lp = SOLVERS[solver](c, A, lo, hi, integer=False, time_limit=left(), seed=seed)
    res.lp_sec = lp.seconds
    if lp.status == "optimal":
        res.lp_bound = lp.objective

    ip = SOLVERS[solver](c, A, lo, hi, integer=True, time_limit=left(), seed=seed)
    res.status, res.nodes, res.solve_sec = ip.status, ip.nodes, ip.seconds
    res.objective = ip.objective
    res.total_sec = time.perf_counter() - start
    return None if ip.x is None else ip.x > 0.5


def _empty(res, start):
    res.status, res.objective, res.lp_bound, res.nodes = "optimal", 0.0, 0.0, 0
    res.total_sec = time.perf_counter() - start
    return res


def _stopped(res, stop, start):
    res.status = "too_big" if isinstance(stop, TooBig) else "time_limit"
    res.total_sec = time.perf_counter() - start
    return res


def check(g, res, beta=0.0, q=None):
    """Re-check a solution without trusting the solver. Returns a list of problems."""
    if res.objective is None:
        return []
    problems, used = [], set()
    for c in res.cycles:
        if res.cap and len(c) > res.cap:
            problems.append(f"{c} is longer than {res.cap}")
        if used & set(c):
            problems.append(f"{c} reuses a pair")
        used |= set(c)
        problems += [f"no arc {u} -> {v}" for u, v in zip(c, c[1:] + c[:1]) if not g.has_edge(u, v)]
    value = float(cycle_weights(g, res.cycles, beta, q).sum())
    if abs(value - res.objective) > 1e-6 * max(1, value):
        problems.append(f"objective {res.objective} but the cycles add up to {value}")
    if res.lp_bound is not None and res.lp_bound < res.objective - 1e-6:
        problems.append(f"LP bound {res.lp_bound} is below the optimum {res.objective}")
    return problems
