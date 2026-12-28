"""Load the PrefLib kidney pools as directed graphs.

A node is one incompatible patient-donor pair. An arc u -> v means the donor in
pair u can give to the patient in pair v.
"""

import csv
import io
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import networkx as nx

ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "preflib_00036.zip"
POOL_SIZES = (16, 32, 64, 128, 256, 512)
BLOOD_TYPES = ("O", "A", "B", "AB")

# PrefLib stores PRA (how likely a patient is to reject a random donor) at three
# levels: about 5%, 45% and 90%. Anything at or above 80% is the top level.
HIGH_PRA = 0.80


@lru_cache(maxsize=None)
def instances():
    """{pool size: [PrefLib file numbers]}, in file order.

    PrefLib is missing five of the 60 no-altruist pools (one at 32 pairs, two each
    at 64 and 128), so some sizes have fewer than ten.
    """
    found = {n: [] for n in POOL_SIZES}
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".wmd"):
                head = z.open(name).read(400).decode()
                size = int(re.search(r"Kidney Matching - (\d+) with 0", head).group(1))
                found[size].append(int(name[6:14]))
    return found


def load_instance(pool_size, instance_id):
    """Graph for the instance_id-th pool (from 1) of the given size."""
    files = instances()[pool_size]
    if not 1 <= instance_id <= len(files):
        raise ValueError(f"{pool_size}-pair pools are numbered 1 to {len(files)}, got {instance_id}")
    number = files[instance_id - 1]
    with zipfile.ZipFile(ARCHIVE) as z:
        wmd = z.read(f"00036-{number:08d}.wmd").decode()
        dat = z.read(f"00036-{number:08d}.dat").decode()
    g = parse(wmd, dat)
    g.graph.update(pool_size=pool_size, instance_id=instance_id, preflib_file=number)
    return g


def parse(wmd, dat):
    """Build a graph from the text of a .wmd (arcs) and .dat (pair attributes) file."""
    g = nx.DiGraph()
    for row in csv.DictReader(io.StringIO(dat), skipinitialspace=True):
        g.add_node(
            int(row["Pair"]),
            patient=row["Patient"].strip(),
            donor=row["Donor"].strip(),
            pra=float(row["%Pra"]),
            out_degree=int(row["Out-Deg"]),
        )
    n_arcs = None
    for line in wmd.splitlines():
        if line.startswith("# NUMBER EDGES"):
            n_arcs = int(line.split(":")[1])
        elif line.strip() and not line.startswith("#"):
            u, v, _ = line.split(",")
            g.add_edge(int(u), int(v))

    # The .dat file repeats each out-degree, so use it to check the parse.
    if g.number_of_edges() != n_arcs:
        raise ValueError(f"read {g.number_of_edges()} arcs, header says {n_arcs}")
    wrong = [v for v, d in g.nodes(data=True) if g.out_degree(v) != d["out_degree"]]
    if wrong:
        raise ValueError(f"out-degree does not match the .dat file for pairs {wrong}")
    return g


def is_high_pra(g, v):
    return g.nodes[v]["pra"] >= HIGH_PRA
