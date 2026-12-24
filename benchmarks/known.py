"""Compare with exact results and with published simulations.

Run ``python benchmarks/known.py``, or give the names of some rows. All of them take about four
minutes in a laptop.
"""

import sys
import time

import networkx as nx
import numpy as np
import torch
from scipy.optimize import brentq, fsolve
from scipy.special import roots_hermitenorm

import netdyn as nd


def oscillators():
    """Kuramoto model with the double of the critical coupling."""
    size, coupling = 1000, 2.0
    # Lorentzian distribution of the frequencies, with a width of 1/2 and critical coupling 1.
    frequency = 0.5 * np.tan(np.pi * ((np.arange(size) + 0.5) / size - 0.5))
    everybody = (np.ones((size, size)) - np.eye(size)) / size
    times = np.linspace(40, 80, 41)
    run = nd.simulate(nd.Kuramoto(frequency, coupling), everybody, times, seed=1, tolerance=1e-4)
    found = nd.order_parameter(run["phase"])
    return float(found.mean()), float(found.std()), np.sqrt(1 - 1 / coupling)


def squid():
    """Smallest current with which the neuron of the squid cannot rest, in uA/cm2."""
    alone = np.zeros((1, 1))

    def growth(current):
        return float(nd.equilibrium(nd.HodgkinHuxley(current), alone).eigenvalues[0].real)

    return brentq(growth, 9, 11, xtol=1e-6), 0, 9.78


def ecosystem():
    """Largest strength of the interactions between 1000 species."""
    size, connected = 1000, 0.1
    found = []
    for seed in range(4):
        generator = np.random.default_rng(seed)
        links = generator.normal(size=(size, size)) * (generator.random((size, size)) < connected)
        np.fill_diagonal(links, 0)

        def growth(strength, links=links):
            # With this growth all the populations are one in the equilibrium.
            model = nd.LotkaVolterra(1 - strength * links.sum(1))
            state = nd.equilibrium(model, strength * links, start=1.0)
            return float(state.eigenvalues[0].real)

        found.append(brentq(growth, 0.05, 0.2, xtol=1e-4))
    return np.mean(found), np.std(found) / 2, 1 / np.sqrt(size * connected)


def square_lattice():
    """Infection rate at which an epidemic begins to survive in a square lattice."""
    side, known = 256, 1.64874 / 4
    lattice = nd.Network(nx.grid_2d_graph(side, side, periodic=True))
    times = np.geomspace(20, 100, 9)
    rates = known * np.array([0.99, 1, 1.01])
    found = []
    for seed in range(4):
        slopes = []
        for rate in rates:
            run = nd.simulate(nd.Epidemic(rate), lattice, times, start=1, runs=2, seed=seed)
            infected = run["state"].double().mean((1, 2)).numpy()
            slopes.append(np.polyfit(np.log(times), np.log(infected), 1)[0])
        # At the threshold the number of infected people falls as a power of the time, -0.4526.
        found.append(np.interp(-0.4526, slopes, rates))
    return np.mean(found), np.std(found) / 2, known


def random_network():
    """Infection rate at which an epidemic begins to survive if everybody has six neighbours."""
    rates = np.array([0.21, 0.22, 0.23, 0.24, 0.25])
    found = []
    for seed in range(4):
        network = nd.Network(nx.random_regular_graph(6, 20_000, seed=seed))
        infected = [
            nd.simulate(nd.Epidemic(rate), network, np.arange(60, 160, 2), start=0.3, seed=seed)
            for rate in rates
        ]
        curve = np.polyfit(rates, [float(run["state"].double().mean()) for run in infected], 2)
        found.append(np.roots(curve).real.min())
    return np.mean(found), np.std(found) / 2, 0.2026


def immunity():
    """Fraction of people without the infection at the end, with four random contacts for each."""
    infection, first = 0.8, 0.05
    found = []
    for seed in range(4):
        network = nd.Network(nx.random_regular_graph(4, 50_000, seed=seed))
        start = {"infected": first}
        run = nd.simulate(
            nd.SIR(infection), network, [20], start=start, runs=20, step=0.05, seed=seed
        )
        found += run["susceptible"][0].double().mean(-1).tolist()
    # Probability that a contact never brings the infection.
    pass_on = infection / (1 + infection)
    safe = brentq(lambda x: 1 - pass_on + pass_on * (1 - first) * x**3 - x, 0, 0.99)
    return np.mean(found), np.std(found) / len(found) ** 0.5, (1 - first) * safe**4


def opinions():
    """Fraction of the links between different opinions if everybody has four neighbours."""
    size, degree = 20_000, 4
    found = []
    for seed in range(4):
        network = nd.Network(nx.random_regular_graph(degree, size, seed=seed))
        run = nd.simulate(nd.Voter(), network, np.arange(50, 150, 5), start=0.5, runs=5, seed=seed)
        # The fraction of the opinion one moves away from one half, so it needs this correction.
        share = run["state"].double().mean(-1)
        divided = nd.disagreement(run["state"], network) / (4 * share * (1 - share))
        found.append(float(divided.mean()))
    return np.mean(found), np.std(found) / 2, (degree - 2) / (2 * (degree - 1))


def memory():
    """Similarity between a pattern and what the network remembers, with 50 patterns."""
    size, patterns, temperature = 1000, 50, 0.4
    points, weights = roots_hermitenorm(80)
    weights = weights / weights.sum()

    def theory(values):
        overlap, order = values
        noise = patterns / size * order / (1 - (1 - order) / temperature) ** 2
        field = np.tanh((overlap + np.sqrt(noise) * points) / temperature)
        return overlap - weights @ field, order - weights @ field**2

    known = fsolve(theory, (0.95, 0.95))[0]
    learned = torch.rand((patterns, size), generator=torch.Generator().manual_seed(1)) < 0.5
    run = nd.simulate(
        nd.Hopfield(temperature),
        nd.memory(learned),
        np.arange(10, 40),
        start=learned,
        runs=patterns,
        step=1,
        seed=1,
    )
    found = nd.overlap(run["state"], learned).mean(0)
    return float(found.mean()), float(found.std() / patterns**0.5), known


ROWS = {
    "oscillators": (oscillators, "Kuramoto, 1975"),
    "squid": (squid, "Guckenheimer and Oliva, SIAM J. Applied Dynamical Systems 1, 105 (2002)"),
    "ecosystem": (ecosystem, "May, Nature 238, 413 (1972)"),
    "square lattice": (
        square_lattice,
        "Vojta, Farquhar and Mast, Physical Review E 79, 011111 (2009)",
    ),
    "random network": (random_network, "Mata and Ferreira, Europhysics Letters 103, 48003 (2013)"),
    "immunity": (immunity, "Miller, Slim and Volz, J. Royal Society Interface 9, 890 (2012)"),
    "opinions": (opinions, "Vazquez and Eguiluz, New Journal of Physics 10, 063011 (2008)"),
    "memory": (
        memory,
        "Amit, Gutfreund and Sompolinsky, Physical Review Letters 55, 1530 (1985)",
    ),
}


def main(names):
    for name in names or ROWS:
        function, source = ROWS[name]
        start = time.perf_counter()
        found, error, known = function()
        print(
            f"{name:16s} {found:9.4f} +- {error:.4f}   known {known:9.4f}"
            f"   {100 * (found / known - 1):+.2f} %"
            f"   {time.perf_counter() - start:.0f} s   {source}",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
