"""An epidemic in a network with some very connected people, and in one without them."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import netdyn as nd

IMAGES = Path(__file__).parent.parent / "docs" / "images"


def main():
    size, rates = 10_000, np.linspace(0.02, 0.4, 20)
    networks = {
        "some people have hundreds of contacts": nx.barabasi_albert_graph(size, 3, seed=1),
        "everybody has six contacts": nx.random_regular_graph(6, size, seed=1),
    }
    fig, axis = plt.subplots(figsize=(6.4, 4), layout="constrained")
    for (name, network), color in zip(networks.items(), ("#d1495b", "#2a78d6"), strict=True):
        network = nd.Network(network)
        infected = [
            nd.simulate(nd.Epidemic(rate), network, np.arange(40, 61, 4), start=0.3, seed=1)
            ["state"].double().mean()
            for rate in rates
        ]  # fmt: skip
        axis.plot(rates, infected, "o-", color=color, ms=5, lw=1.5, label=name)
    axis.axvline(0.2026, color="0.5", ls="--", lw=1)
    axis.text(0.197, 0.4, "known threshold\nfor six contacts", color="0.35", ha="right")
    axis.set(xlabel="infection rate of a contact", ylabel="fraction of infected people")
    axis.set(xlim=(0, None), ylim=(0, 0.68))
    axis.legend(frameon=False, loc="upper left")
    axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "epidemic.png", dpi=130)


if __name__ == "__main__":
    main()
