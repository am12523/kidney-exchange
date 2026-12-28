"""Exact size of each model on each pool, including the ones too big to build.

Path and cycle counts come from powers of the adjacency matrix, so nothing has to
be enumerated. tests/test_models.py checks them against the enumerators.
"""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kidney_exchange.data import instances, load_instance  # noqa: E402
from kidney_exchange.models import cycle_arcs  # noqa: E402


def count_paths(g):
    """Simple paths with 2 and 3 arcs, over the arcs the edge model keeps."""
    A = nx.to_numpy_array(nx.DiGraph(cycle_arcs(g)), weight=None, dtype=np.int64)
    if not A.size:
        return {2: 0, 3: 0}
    out, into = A.sum(axis=1), A.sum(axis=0)
    swaps = (A * A.T).sum(axis=1)  # 2-way swaps through each pair
    A3 = A @ A @ A
    # all walks, minus the ones that come back to a pair they already visited
    two = into @ out - swaps.sum()
    three = A3.sum() - swaps @ out - swaps @ into - np.trace(A3) + swaps.sum()
    return {2: int(two), 3: int(three)}


def count_cycles(g):
    """Simple cycles with exactly 2, 3 and 4 pairs."""
    A = nx.to_numpy_array(g, weight=None, dtype=np.int64)
    B = A @ A
    swaps = np.diag(B)
    return {
        2: int(swaps.sum()) // 2,
        3: int((B * A.T).sum()) // 3,
        4: int((B * B.T).sum() - 2 * (swaps @ swaps) + swaps.sum()) // 4,
    }


def main():
    rows = []
    for n, files in instances().items():
        for i in range(1, len(files) + 1):
            g = load_instance(n, i)
            paths, cycles = count_paths(g), count_cycles(g)
            for cap in (2, 3, 4):
                rows.append(dict(pool_size=n, instance=i, cap=cap, arcs=g.number_of_edges(),
                                 edge_paths=paths.get(cap), cycles=sum(cycles[k] for k in range(2, cap + 1))))
    df = pd.DataFrame(rows)
    df["edge_paths"] = df.edge_paths.astype("Int64")
    df.to_csv(ROOT / "results" / "model_sizes.csv", index=False)
    print(df.groupby(["cap", "pool_size"])[["edge_paths", "cycles"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
