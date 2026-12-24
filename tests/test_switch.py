import itertools
import math

import networkx as nx
import numpy as np
import pytest
import torch
from scipy.linalg import expm

from netdyn import (
    Epidemic,
    Hopfield,
    Languages,
    Switch,
    Voter,
    disagreement,
    memory,
    overlap,
    simulate,
)
from netdyn.network import Network
from netdyn.simulate import _blocks, _chance, _schedule

# A small network with a triangle, a tail, different degrees and one node alone.
GRAPH = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
GRAPH.add_node(4)
SIZE = 5
STATES = torch.tensor(list(itertools.product([0, 1], repeat=SIZE)))
MODELS = [
    Voter(),
    Languages(prestige=0.6, volatility=1.3),
    Epidemic(infection=0.8, recovery=0.7),
    Hopfield(temperature=1.5),
    Epidemic(infection=[0.1, 0.4, 0.8, 1.6, 3.2]),
]


def generator(model, network):
    """Return the exact matrix of the rates between all the states."""
    states = STATES.double()
    total = states @ network.matrix.T
    up, down = (
        torch.as_tensor(rate, dtype=torch.float64).expand_as(total)
        for rate in model.to(None, torch.float64).rates(total, network.strength)
    )
    matrix = np.zeros((len(STATES), len(STATES)))
    for k, state in enumerate(STATES):
        for node in range(SIZE):
            other = k ^ (1 << (SIZE - 1 - node))
            matrix[k, other] = down[k, node] if state[node] else up[k, node]
    return matrix - np.diag(matrix.sum(1))


def transitions(model, network, steps, step):
    """Return the probabilities between all the states that the simulation has, without noise."""
    product = np.eye(len(STATES))
    for block, duration in _schedule(_blocks(model, network), steps, step):
        chance = _chance(block, STATES.T.float(), duration).double()
        matrix = np.ones((len(STATES), len(STATES)))
        for node in range(SIZE):
            if node in block.nodes:
                one = chance[:, block.nodes.tolist().index(node)].numpy()[:, None]
                matrix *= np.where(STATES[:, node] == 1, one, 1 - one)
            else:
                matrix *= np.equal.outer(STATES[:, node].numpy(), STATES[:, node].numpy())
        product = product @ matrix
    return product


@pytest.mark.parametrize("model", MODELS)
def test_probabilities_are_the_exact_ones(model):
    network = Network(GRAPH)
    start = 0b10110
    run = simulate(model, network, [0, 2], start=STATES[start], runs=100_000, seed=3)
    assert run["state"].dtype == torch.bool
    assert torch.equal(run["state"][0, 0].long(), STATES[start])
    code = (run["state"][-1] * 2 ** torch.arange(SIZE - 1, -1, -1)).sum(-1)
    found = torch.bincount(code, minlength=len(STATES)).double() / len(code)
    exact = expm(2 * generator(model, network))[start]
    # Five standard deviations, and the error of the step.
    noise = 5 * np.sqrt(exact / len(code)) + 5 / len(code)
    assert (np.abs(found.numpy() - exact) < noise + 1e-3).all()


@pytest.mark.parametrize("model", MODELS[:4])
def test_the_error_falls_with_the_square_of_the_step(model):
    network = Network(GRAPH)
    exact = expm(2 * generator(model, network))
    errors = [
        np.abs(transitions(model, network, steps, 2 / steps) - exact).max() for steps in (5, 10, 20)
    ]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.15)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.1)
    assert errors[2] < 1e-3


@pytest.mark.parametrize("step", [0.1, 1, 100])
def test_the_equilibrium_of_spins_is_exact(step):
    # The probabilities of Boltzmann do not change, for any step.
    links = np.triu(np.random.default_rng(1).normal(size=(SIZE, SIZE)), 1)
    network = Network(links + links.T)
    spins = 2 * STATES.double() - 1
    energy = -((spins @ network.matrix) * spins).sum(1) / 2
    weights = torch.softmax(-energy / 0.8, 0).numpy()
    after = weights @ transitions(Hopfield(0.8), network, 1, step)
    np.testing.assert_allclose(after, weights, atol=1e-6)


def test_blocks_have_no_links_inside():
    graph = nx.barabasi_albert_graph(200, 3, seed=1)
    network = Network(graph)
    blocks = _blocks(Voter(), network)
    assert sorted(torch.cat([block.nodes for block in blocks]).tolist()) == list(range(200))
    for block in blocks:
        assert graph.subgraph(block.nodes.tolist()).number_of_edges() == 0
        torch.testing.assert_close(
            block.matrix.to_dense().double(), network.matrix[block.nodes], check_dtype=False
        )


def test_schedule():
    blocks = _blocks(Voter(), Network(nx.path_graph(2)))
    plan = [(blocks.index(block), time) for block, time in _schedule(blocks, 2, 0.5)]
    assert plan == [(0, 0.25), (1, 0.5), (0, 0.5), (1, 0.5), (0, 0.25)]


def test_the_opinion_that_wins():
    # The mean opinion with the degrees as weights does not change.
    graph = nx.star_graph(9)
    centre = simulate(Voter(), graph, [200], start=[1] + [0] * 9, runs=20_000, seed=1)["state"][0]
    assert (centre.all(-1) | ~centre.any(-1)).all()
    noise = 5 * 0.5 / math.sqrt(20_000)
    assert float(centre.double().mean()) == pytest.approx(0.5, abs=noise + 1e-3)


def test_people_alone_do_not_change():
    start = [1, 0, 1]
    for model in (Voter(), Languages()):
        run = simulate(model, np.zeros((3, 3)), 5, start=start, seed=1)
        assert (run["state"].int() == torch.tensor(start)).all()


def test_an_infection_among_everybody():
    # The fraction of infected people is 1 - 1 / b, with a correction of 1 / n.
    size, infection = 100, 2.0
    links = (np.ones((size, size)) - np.eye(size)) / size
    run = simulate(
        Epidemic(infection), links, np.arange(10, 40, 2), start=0.5, runs=100, step=0.25, seed=1
    )
    assert float(run["state"].double().mean()) == pytest.approx(0.5, abs=0.03)


def test_memory_recovers_a_pattern():
    patterns = torch.rand((3, 200), generator=torch.Generator().manual_seed(1)) < 0.5
    damaged = patterns[1].clone()
    damaged[:40] = ~damaged[:40]
    run = simulate(Hopfield(), memory(patterns), [0, 5], start=damaged, step=1, seed=1)
    assert float(overlap(run["state"][0], patterns[1])) == pytest.approx(0.6)
    assert overlap(run["state"][-1], patterns[1]) > 0.98


def test_a_tie_at_zero_temperature():
    field = torch.tensor([0.0, 1.0, 2.0])
    fire, stop = Hopfield(0.0).rates(field, torch.tensor(2.0))
    assert fire.tolist() == [0, 0.5, 1]
    assert stop.tolist() == [1, 0.5, 0]


def test_shapes_and_seeds():
    graph = nx.cycle_graph(30)
    options = {"time": [0, 0.33, 5], "start": 0.3, "runs": 50}
    one = simulate(Voter(), graph, **options, seed=5)["state"]
    assert one.shape == (3, 50, 30)
    assert float(one[0].double().mean()) == pytest.approx(0.3, abs=0.06)
    assert torch.equal(
        one, simulate(Voter(), graph, [0, 0.33, 5], start=0.3, runs=50, seed=5)["state"]
    )
    assert not torch.equal(one, simulate(Voter(), graph, **options)["state"])
    assert disagreement(one, graph).shape == (3, 50)


def test_your_own_model():
    class Forget(Switch):
        def rates(self, total, strength):
            return 0, 1.0

    run = simulate(Forget(), nx.path_graph(2), [1], start=1, runs=50_000, seed=1)
    assert float(run["state"].double().mean()) == pytest.approx(math.exp(-1), abs=0.01)


def test_wrong_options():
    with pytest.raises(ValueError, match="itself"):
        simulate(Voter(), [[1, 1], [1, 0]], 1)
    with pytest.raises(ValueError, match="between zero and one"):
        simulate(Voter(), nx.path_graph(2), 1, start=[2, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="there is no graphics card")
def test_graphics_card():
    run = simulate(Epidemic([0.5] * 9), nx.star_graph(8), 5, runs=20_000, seed=1, device="cuda")
    here = simulate(Epidemic([0.5] * 9), nx.star_graph(8), 5, runs=20_000, seed=1)
    assert run["state"].device.type == "cuda"
    one, two = (float(x["state"][-1].double().mean()) for x in (run, here))
    assert one == pytest.approx(two, abs=0.015)
