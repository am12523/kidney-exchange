"""Pre-solve a few pools for the browser demo and write docs/pools.js."""

import json
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS.parent))

from kidney_exchange import load_instance, solve_cycle, solve_uncapped  # noqa: E402
from kidney_exchange.data import is_high_pra  # noqa: E402

POOLS = [(16, 9), (16, 3), (16, 7), (32, 1), (32, 4), (32, 7), (64, 1), (64, 3), (64, 5)]
BETAS = (0.5, 1, 2, 5)
QS = (0.1, 0.2, 0.3, 0.5)

out = []
for n, i in POOLS:
    g = load_instance(n, i)
    plans = {"none": solve_uncapped(g).cycles}
    for cap in (2, 3, 4):
        plans[f"{cap}"] = solve_cycle(g, cap).cycles
        plans.update({f"{cap}b{b}": solve_cycle(g, cap, beta=b).cycles for b in BETAS})
        plans.update({f"{cap}q{q}": solve_cycle(g, cap, q=q).cycles for q in QS})
    out.append({
        "name": f"{n} pairs, pool {i}", "n": n,
        "patient": [g.nodes[v]["patient"] for v in sorted(g)],
        "donor": [g.nodes[v]["donor"] for v in sorted(g)],
        "hard": [int(is_high_pra(g, v)) for v in sorted(g)],
        "arcs": [list(a) for a in g.edges],
        "plans": plans,
    })
    print(out[-1]["name"], {k: sum(map(len, plans[k])) for k in ("2", "3", "4", "none")})

(DOCS / "pools.js").write_text("const POOLS = " + json.dumps(out, separators=(",", ":")) + ";\n")
