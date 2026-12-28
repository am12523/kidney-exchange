import itertools
import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import kidney_exchange.models as models  # noqa: E402
from kidney_exchange.models import (  # noqa: E402
    check, cycle_arcs, enumerate_cycles, enumerate_paths, solve_cycle, solve_edge, solve_uncapped,
)
from model_size import count_cycles, count_paths  # noqa: E402

try:
    import gurobipy  # noqa: F401
    SOLVERS = ["highs", "gurobi"]
except ImportError:
    SOLVERS = ["highs"]


def pool(n, arcs, high=()):
    g = nx.DiGraph()
    g.add_nodes_from((v, {"pra": 0.9 if v in high else 0.05}) for v in range(1, n + 1))
    g.add_edges_from(arcs)
    return g


def ring(*nodes):
    return list(zip(nodes, nodes[1:] + nodes[:1]))


def random_pool(n, density, seed):
    rng = random.Random(seed)
    arcs = [(u, v) for u, v in itertools.permutations(range(1, n + 1), 2) if rng.random() < density]
    return pool(n, arcs, high=[v for v in range(1, n + 1) if rng.random() < 0.2])


def best_by_brute_force(g, cap, beta=0.0):
    """Best set of disjoint cycles, trying every combination."""
    cycles = [c for c in nx.simple_cycles(g, length_bound=cap) if len(c) > 1]
    weight = [sum(1 + beta * (g.nodes[v]["pra"] >= 0.8) for v in c) for c in cycles]

    def best(k, used):
        if k == len(cycles):
            return 0
        skip = best(k + 1, used)
        if used & set(cycles[k]):
            return skip
        return max(skip, weight[k] + best(k + 1, used | set(cycles[k])))

    return best(0, frozenset())


@pytest.mark.parametrize("solver", SOLVERS)
def test_cap_decides_which_cycles_are_allowed(solver):
    g = pool(7, ring(1, 2) + ring(3, 4, 5) + [(6, 7)])
    assert solve_uncapped(g, solver).transplants == 5
    for solve in (solve_edge, solve_cycle):
        assert solve(g, 2, solver).cycles == [(1, 2)]
        assert solve(g, 3, solver).cycles == [(1, 2), (3, 4, 5)]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("cap", [2, 3, 4])
def test_models_match_brute_force(seed, cap, solver):
    g = random_pool(8, 0.3, seed)
    beta = seed % 2
    target = best_by_brute_force(g, cap, beta)
    edge, cycle = solve_edge(g, cap, solver, beta=beta), solve_cycle(g, cap, solver, beta=beta)
    for r in (edge, cycle):
        assert r.status == "optimal"
        assert r.objective == pytest.approx(target)
        assert check(g, r, beta) == []
    assert cycle.lp_bound <= edge.lp_bound + 1e-6
    assert solve_uncapped(g, solver).transplants >= cycle.transplants


def test_cycle_lp_can_be_fractional():
    # Three pairs that can all swap: half of each swap gives 3, a real plan gives 2.
    r = solve_cycle(pool(3, list(itertools.permutations([1, 2, 3], 2))), 2)
    assert r.lp_bound == pytest.approx(3) and r.objective == 2


def test_priority_and_failure_risk_change_the_plan():
    g = pool(4, ring(1, 2) + ring(2, 3, 4), high=[1])
    assert solve_cycle(g, 3).cycles == [(2, 3, 4)]
    assert solve_cycle(g, 3, beta=2).cycles == [(1, 2)]
    risky = solve_cycle(g, 3, q=0.5)  # swap: 2 * 0.25, triangle: 3 * 0.125
    assert risky.cycles == [(1, 2)] and risky.objective == pytest.approx(0.5)
    assert risky.expected_transplants(0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(5))
def test_enumeration_and_closed_form_counts(seed):
    g = random_pool(9, 0.4, seed)
    exact, arcs = count_cycles(g), cycle_arcs(g)
    for cap in (2, 3, 4):
        found = enumerate_cycles(g, cap)
        assert len(found) == len(set(found)) == sum(exact[k] for k in range(2, cap + 1))
        assert all(c[0] == min(c) for c in found)
    for length in (2, 3):
        paths = enumerate_paths(arcs, length)
        assert len(paths) == count_paths(g)[length]
        assert len(np.unique(paths, axis=0)) == len(paths)


def test_size_and_time_limits_are_reported(monkeypatch):
    g = random_pool(9, 0.5, 1)
    assert solve_cycle(g, 3, time_limit=0).status == "time_limit"
    monkeypatch.setattr(models, "MAX_CYCLES", 3)
    monkeypatch.setattr(models, "MAX_PATHS", 3)
    assert solve_cycle(g, 3).status == solve_edge(g, 3).status == "too_big"


def test_pool_with_no_exchange():
    g = pool(3, [(1, 2), (2, 3)])
    for r in (solve_uncapped(g), solve_edge(g, 3), solve_cycle(g, 3)):
        assert (r.status, r.objective, r.cycles) == ("optimal", 0, [])


def test_check_catches_bad_solutions():
    g = pool(5, ring(1, 2, 3) + ring(4, 5))
    r = solve_cycle(g, 3)
    assert check(g, r) == []
    r.cycles = [(1, 3, 2)]  # wrong way round, and one swap missing
    assert len(check(g, r)) == 4
