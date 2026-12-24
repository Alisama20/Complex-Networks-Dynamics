"""The lines that a power grid cannot lose."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

import netdyn as nd

IMAGES = Path(__file__).parent.parent / "docs" / "images"
SAFE, DANGER = "#9db7d5", "#d1495b"


def make_grid(size=40, seed=8):
    """Return a grid in which each town has a line to its closest ones, and its power."""
    generator = np.random.default_rng(seed)
    places = generator.random((size, 2))
    away = np.linalg.norm(places[:, None] - places[None], axis=-1)
    grid = nx.minimum_spanning_tree(nx.from_numpy_array(away))
    for node in range(size):
        grid.add_edges_from((node, int(other)) for other in away[node].argsort()[1:3])
    for one, two in grid.edges:
        grid[one][two]["weight"] = 1.0
    power = np.full(size, -1.0)
    power[generator.choice(size, size // 4, replace=False)] = 3.0
    return grid, places, power


def fail(model, grid, line, start, times):
    """Return the simulation of a grid after it loses a line."""
    broken = grid.copy()
    broken.remove_edge(*line)
    return nd.simulate(model, broken, times, start=start, tolerance=1e-4)


def main():
    grid, places, power = make_grid()
    model = nd.PowerGrid(power, damping=0.1, coupling=4.5)
    normal = nd.equilibrium(model, grid)
    print("the grid works:", normal.stable)
    needed = [
        line
        for line in grid.edges
        # In a blackout some machines turn faster and others stop.
        if fail(model, grid, line, normal.state, [0, 100]).last["frequency"].std() > 0.5
    ]
    print(f"{len(needed)} of {grid.number_of_edges()} lines are necessary")

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.6), layout="constrained", width_ratios=[1, 1.2]
    )
    for lines, color, width, name in (
        ([line for line in grid.edges if line not in needed], SAFE, 1.5, "it can fail"),
        (needed, DANGER, 3, "without it there is a blackout"),
    ):
        ends = [places[list(line)] for line in lines]
        left.add_collection(LineCollection(ends, colors=color, linewidths=width, label=name))
    for sign, marker, name in ((1, "s", "generator"), (-1, "o", "consumer")):
        chosen = places[np.sign(power) == sign]
        left.scatter(*chosen.T, marker=marker, s=45, color="0.2", zorder=3, label=name)
    left.set(xticks=[], yticks=[], aspect="equal")
    left.axis("off")
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2)

    run = fail(model, grid, needed[0], normal.state, 30)
    after = run["frequency"]
    right.plot([-5, 0], [[0] * len(power)] * 2, color=SAFE, lw=1)
    right.plot(run.time, after, color=SAFE, lw=1)
    lost = after[-1].abs() > 1
    right.plot(run.time, after[:, lost], color=DANGER, lw=1.5)
    right.axvline(0, color="0.5", ls="--", lw=1)
    right.annotate("a red line fails", (0, 0.97), (6, 0), xycoords=("data", "axes fraction"),
                   textcoords="offset points", va="top", color="0.35")  # fmt: skip
    right.set(xlabel="time", ylabel="difference of frequency")
    right.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "blackout.png", dpi=100)


if __name__ == "__main__":
    main()
