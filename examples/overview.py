"""Four networks and what happens in them."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

import netdyn as nd

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUE, RED, GREY = "#2a78d6", "#d1495b", "0.8"


def draw(axis, graph, places, colors, sizes=30, **options):
    """Draw the nodes over the links."""
    ends = [(places[one], places[two]) for one, two in graph.edges]
    axis.add_collection(LineCollection(ends, colors=GREY, linewidths=0.5, zorder=1))
    points = np.array([places[node] for node in graph])
    axis.scatter(*points.T, c=colors, s=sizes, zorder=2, edgecolors="white", lw=0.4, **options)
    axis.set(xticks=[], yticks=[], aspect="equal")
    axis.axis("off")


def epidemic(axis):
    people = nx.barabasi_albert_graph(250, 2, seed=4)
    run = nd.simulate(nd.Epidemic(infection=0.4), people, [0, 12], start=0.02, seed=3)
    infected = run["state"][-1].numpy()
    places = nx.spring_layout(people, seed=2, iterations=200)
    sizes = [8 + 5 * people.degree(node) for node in people]
    draw(axis, people, places, np.where(infected, RED, BLUE), sizes)
    axis.set_title(f"An infection: {infected.mean():.0%} of the people have it")


def oscillators(axis):
    network = nx.random_geometric_graph(250, 0.12, seed=2)
    frequency = np.random.default_rng(1).normal(0, 0.3, 250)
    run = nd.simulate(nd.Kuramoto(frequency, coupling=0.4), network, [0, 30], seed=2)
    phase = run["phase"][-1].numpy() % (2 * np.pi)
    places = nx.get_node_attributes(network, "pos")
    draw(axis, network, places, phase, 40, cmap="twilight", vmin=0, vmax=2 * np.pi)
    axis.set_title("Clocks that pull their neighbours: the color is the hour")


def neurons(axis):
    size = 300
    ring = nx.circulant_graph(size, [1, 2])
    start = np.full(size, -1.2)
    start[145:155] = 2
    run = nd.simulate(nd.FitzHughNagumo(0.0, coupling=0.4), ring, 150, start={"v": start})
    axis.imshow(
        run["v"].T, aspect="auto", origin="lower", extent=(0, 150, 0, size), cmap="magma",
        vmin=-2, vmax=2,
    )  # fmt: skip
    axis.set(xlabel="time", ylabel="neuron", title="A signal between neurons in a ring")


def memory(axis):
    side = 24
    x, y = np.meshgrid(np.linspace(-1, 1, side), np.linspace(1, -1, side))
    heart = (x**2 + (1.2 * y - 0.8 * np.sqrt(np.abs(x))) ** 2 < 0.7).ravel()
    others = np.random.default_rng(1).random((20, side**2)) < 0.5
    damaged = np.where(np.random.default_rng(2).random(side**2) < 0.3, ~heart, heart)
    run = nd.simulate(
        nd.Hopfield(), nd.memory([heart, *others]), [0, 0.7, 5], start=damaged, seed=1
    )
    pictures = [state.reshape(side, side).numpy() for state in run["state"]]
    gap = np.full((side, 3), np.nan)
    joined = np.hstack([pictures[0], gap, pictures[1], gap, pictures[2]])
    axis.imshow(joined, cmap="Blues", vmin=0, vmax=1.2, interpolation="nearest")
    axis.axis("off")
    axis.set_title("A memory that repairs a picture")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for axis, picture in zip(axes.flat, (epidemic, oscillators, neurons, memory), strict=True):
        picture(axis)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "overview.png", dpi=100)


if __name__ == "__main__":
    main()
