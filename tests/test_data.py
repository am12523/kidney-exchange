import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kidney_exchange import instances, load_instance, solve_cycle, solve_uncapped  # noqa: E402
from kidney_exchange.data import BLOOD_TYPES, parse  # noqa: E402

WMD = "# NUMBER EDGES: 2\n1,2,1.0\n2,1,1.0\n"
DAT = "Pair,Patient,Donor,Wife-P?,%Pra,Out-Deg,Altruist\n1,O,A,0,0.05,1,0\n2,A,O,0,0.9,1,0\n"


def test_catalog():
    assert {n: len(f) for n, f in instances().items()} == {16: 10, 32: 9, 64: 8, 128: 8, 256: 10, 512: 10}


@pytest.mark.parametrize("n", [16, 64, 256])
def test_load_instance(n):
    g = load_instance(n, 1)
    assert sorted(g) == list(range(1, n + 1))
    assert not any(g.has_edge(v, v) for v in g)
    assert {t for _, t in g.nodes(data="patient")} <= set(BLOOD_TYPES)


def test_parse_rejects_mismatched_files():
    assert parse(WMD, DAT).number_of_edges() == 2
    with pytest.raises(ValueError, match="header says"):
        parse(WMD.replace("2,1,1.0\n", ""), DAT)
    with pytest.raises(ValueError, match="out-degree"):
        parse(WMD, DAT.replace("0.9,1", "0.9,2"))


def test_unknown_instance():
    with pytest.raises(ValueError):
        load_instance(32, 10)


def test_recorded_results_still_hold():
    """Re-solve the small pools and compare with the saved Gurobi runs."""
    runs = pd.read_csv(ROOT / "results" / "runs_gurobi.csv")
    saved = runs[runs.pool_size <= 32].set_index(["model", "cap", "pool_size", "instance"]).transplants
    uncapped = runs[(runs.pool_size <= 32) & (runs.model == "uncapped")].set_index(["pool_size", "instance"]).transplants
    for n in (16, 32):
        for i in range(1, len(instances()[n]) + 1):
            g = load_instance(n, i)
            assert solve_uncapped(g).transplants == uncapped[n, i]
            for cap in (2, 3):
                assert solve_cycle(g, cap).transplants == saved["cycle", cap, n, i]
