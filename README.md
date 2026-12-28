# Kidney exchange optimization

Integer programs that decide which patient-donor pairs should swap kidneys, tested on 55 pools of up to 512 pairs.

**[Try the live demo](https://am12523.github.io/kidney-exchange/)** &nbsp;|&nbsp; [Watch the presentation](https://drive.google.com/file/d/1nA-mcuX0_oPneJitYjBXhY72RBPYAn_n/view) &nbsp;|&nbsp; [Read the report (PDF)](report/kidney_exchange_report.pdf)

[![Demo: changing the cycle cap on a 64-pair pool](figures/demo.gif)](https://am12523.github.io/kidney-exchange/)

If your donor isn't compatible with you, you can trade with another pair in the same position. Sometimes the trade only works as a loop of three or more pairs. Every surgery in a loop has to happen or none of them do, so exchange programs cap how long a loop can be. We wanted to know how many transplants that cap costs, and which way of writing the problem can still be solved when the pool gets big.

## What we found

- Capping cycles at three costs almost nothing. In the 512-pair pools, allowing only 2-way swaps loses **22 transplants per pool** on average compared with no cap. Adding 3-way cycles gets back all but 0.1 of them.
- How you write the problem down matters a lot. With a cap of three, the usual edge model needs a constraint for every path that is too long, about **888 million** of them at 512 pairs. The cycle model needs about 513,000 variables for the same pools and solves them to proven optimality in **6 seconds**. The two agreed on the optimum in all 71 cases where both finished.
- Many different plans tie for the most transplants, so you can choose among them. In the 256-pair pools, a small bonus for hard-to-match patients raised their match rate from **76% to 95%** with no transplants lost. Other patients paid for it, going from 61% to 57%.
- If each donation has a 20% chance of falling through, planning for that gives **12% more completed transplants** than the maximum-size plan in the 256-pair pools. It schedules nearly as many surgeries but uses far more 2-way swaps.

![Solve time by model, and transplants lost by cap](figures/results.png)

## The two models

Pairs are nodes, and an arc *i → j* means donor *i* can give to patient *j*.

The **edge model** has one binary variable per arc. Each pair gives exactly as much as it gets, and for every path *P* of *L* arcs through *L* + 1 different pairs, one arc has to be left out:

```math
\max \sum_{(i,j)} x_{ij} \quad \text{s.t.} \quad \sum_j x_{ij} = \sum_j x_{ji} \le 1 \ \ \forall i, \qquad \sum_{(i,j) \in P} x_{ij} \le L - 1 \ \ \forall P
```

The **cycle model** lists every cycle of up to *L* pairs first, then picks a set that doesn't overlap:

```math
\max \sum_c w_c z_c \quad \text{s.t.} \quad \sum_{c \ni i} z_c \le 1 \ \ \forall i, \qquad z_c \in \lbrace 0, 1 \rbrace
```

Setting $w_c = |c|$ counts transplants. Changing the weights is all it takes to favor hard-to-match patients ($w_c = |c| + \beta h_c$, with $h_c$ of them in the cycle) or to plan for donors dropping out ($w_c = |c|(1-q)^{|c|}$). The LP relaxation of the cycle model was already exact in all 55 pools at a cap of three, so branch and bound had almost nothing to do.

## Running it

```bash
git clone https://github.com/am12523/kidney-exchange.git
cd kidney-exchange
pip install -r requirements.txt
```

```python
from kidney_exchange import load_instance, solve_cycle

g = load_instance(64, 3)      # third 64-pair pool
plan = solve_cycle(g, cap=3)
plan.transplants              # 34
plan.cycles[:2]               # which pairs trade with each other
```

The default solver is HiGHS, which is free and installs with pip. Pass `solver="gurobi"` if you have a licence.

```bash
python experiments/run.py --exp 1 2 --sizes 16 32 64   # re-run part of the grid
python experiments/summarize.py                        # rebuild every table in results/
python -m pytest
```

| | |
|---|---|
| `kidney_exchange/` | data loader, the three models, HiGHS and Gurobi backends |
| `experiments/` | experiment runner, tables, figures, exact model-size counts |
| `results/` | one row per solve (1,020 of them) and the summary tables |
| `docs/` | the demo page |
| `tests/` | models checked against brute force on small random pools |

Timings are from Gurobi 13 on an M5 MacBook Air, one thread, with a 300-second limit per solve. The priority and drop-out experiments used HiGHS. The code was reorganized after the course ended, so build times will differ a little if you re-run it, but the optimal values don't.

## Limits

The pools are synthetic and each one is a single snapshot, so nothing here says how long people would wait. We left out chains started by altruistic donors because PrefLib withdrew those files. Drop-outs are treated as independent and equally likely, which real ones aren't.

## About

Group project for INDENG 240 (Optimization Analytics) at UC Berkeley, Fall 2026. The demo page was added afterwards.

Data: [PrefLib 00036](https://preflib.github.io/PrefLib-Jekyll/dataset/00036), from Dickerson, Procaccia and Sandholm, *Optimizing Kidney Exchange with Transplant Chains: Theory and Reality*, AAMAS 2012.
