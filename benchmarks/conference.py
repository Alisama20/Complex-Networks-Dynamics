"""Repeat a published simulation of an epidemic with the real contacts of a conference.

J. Stehle et al., BMC Medicine 9, 87 (2011), measured who was face to face with whom, and simulated
an infection. The table is their Table 1, for the networks HET (the real time of each pair) and
HOM (the same mean time for all the pairs that met), and the two days again and again.

The paper does not say at what time the epidemic begins. Here it is at midnight. The public data
have 403 people, and the paper has 405.
"""

import sys
from pathlib import Path

import numpy as np
import torch

import netdyn as nd

FILE = Path(__file__).parents[1] / "examples" / "conference.csv"
OPEN = np.array([9.03, 8.19]) / 24  # first contact of each day
HOURS = np.array([12.52, 8.59]) / 24  # from the first contact to the last one
RUNS = 5000
SECONDS = 86400
# Infection, onset, recovery, and for each network the published results: runs without a second
# infection, with 1 to 10, with 11 to 40 and with more (in %), and the mean of the last ones.
CASES = [
    (3e-4, 1, 1 / 2, {"HET": (46.4, 17.7, 0.8, 35.2, 210), "HOM": (41.7, 11.7, 0.2, 46.3, 285)}),
    (1.5e-4, 0.5, 0.25, {"HET": (44.4, 16.4, 0.6, 38.6, 216), "HOM": (38.7, 13.2, 0.1, 48.1, 288)}),
]


def calendar(kind):
    """Make the two days, with their nights."""
    day, one, two, seconds = np.loadtxt(FILE, delimiter=",", dtype=int).T
    size, parts = two.max() + 1, []
    for number in (0, 1):
        some = day == number + 1
        matrix = np.zeros((size, size))
        matrix[one[some], two[some]] = seconds[some] if kind == "HET" else seconds[some].mean()
        matrix = (matrix + matrix.T) / HOURS[number]
        parts += [(None, OPEN[number]), (matrix, HOURS[number])]
        parts += [(None, 1 - OPEN[number] - HOURS[number])]
    return nd.Calendar(parts)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    for infection, onset, recovery, published in CASES:
        for kind, known in published.items():
            days = calendar(kind)
            first = torch.zeros(RUNS, days.size)
            people = torch.randint(days.size, (RUNS,), generator=torch.Generator().manual_seed(1))
            first[torch.arange(RUNS), people] = 1
            run = nd.simulate(
                nd.SEIR(infection, onset, recovery),
                days,
                [30 / recovery],
                start={"infected": first},
                runs=RUNS,
                seed=1,
                device=device,
            )
            count = (~run["susceptible"][0]).sum(-1).double() - 1
            large = count > 40
            groups = (count == 0, (count > 0) & (count <= 10), (count > 10) & ~large, large)
            found = [100 * float(group.double().mean()) for group in groups]
            found.append(float(count[large].mean()))
            print(f"{kind}, infection {infection:g}")
            print("  netdyn   ", " ".join(f"{value:6.1f}" for value in found))
            print("  published", " ".join(f"{value:6.1f}" for value in known), flush=True)


if __name__ == "__main__":
    main()
