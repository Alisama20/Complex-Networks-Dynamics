import networkx as nx
import numpy as np
import pytest
import torch
from scipy import sparse

from netdyn import Kuramoto, Network, disagreement, memory, order_parameter, overlap, simulate

MATRIX = [[0, 2, 0], [1, 0, 0], [0, 3, 0]]


@pytest.mark.parametrize(
    "links",
    [
        MATRIX,
        np.array(MATRIX),
        sparse.csr_array(MATRIX),
        torch.tensor(MATRIX, dtype=torch.float32),
        Network(MATRIX),
        nx.DiGraph([(1, 0, {"weight": 2}), (0, 1), (1, 2, {"weight": 3})]),
    ],
)
def test_the_same_network_from_everything(links):
    network = Network(links)
    order = [network.nodes.index(node) for node in range(3)]
    assert network.matrix[order][:, order].tolist() == MATRIX
    assert network.strength[order].tolist() == [2, 1, 3]
    assert network.size == 3
    assert len(network.weight) == 3


def test_a_graph_keeps_the_names():
    graph = nx.Graph([("a", "b"), ("b", "c")])
    network = Network(graph)
    assert network.nodes == ["a", "b", "c"]
    assert network.matrix.tolist() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    assert repr(network) == "Network(3 nodes, 4 links)"


@pytest.mark.parametrize(
    ("links", "message"),
    [
        (np.ones((2, 3)), "square"),
        (np.ones(3), "square"),
        ([[0, np.nan], [1, 0]], "finite"),
        ([[0, np.inf], [1, 0]], "finite"),
    ],
)
def test_wrong_networks(links, message):
    with pytest.raises(ValueError, match=message):
        Network(links)


def test_the_two_ways_to_sum_agree():
    # A dense network multiplies matrices, and a sparse one goes through a list of links.
    links = np.random.default_rng(1).random((12, 12))
    assert Network(links).dense is not None
    one, two = (
        simulate(Kuramoto(coupling=0.1), network, 5, runs=3, seed=2, tolerance=1e-9)["phase"]
        for network in (links, _Listed(links))
    )
    torch.testing.assert_close(one, two, rtol=1e-6, atol=1e-6)


class _Listed(Network):
    dense = None


def test_order_parameter():
    even = torch.arange(6) * torch.pi / 3
    assert order_parameter(even) < 1e-6
    # Two groups at a right angle.
    assert float(order_parameter(torch.tensor([0, torch.pi / 2]))) == pytest.approx(2**-0.5)


def test_disagreement_has_an_answer_for_each_run():
    states = torch.tensor([[True, False, True, False], [True, True, True, True]])
    assert disagreement(states, nx.cycle_graph(4)).tolist() == [1, 0]


def test_memory():
    network = memory([[1, 1, 0], [1, 0, 0]])
    assert torch.allclose(
        3 * network.matrix, torch.tensor([[0, 0, -2], [0, 0, 0], [-2, 0, 0.0]]).double()
    )
    assert float(overlap(torch.tensor([1, 1, 0]), [0, 0, 1])) == -1
    with pytest.raises(ValueError, match="zeros and ones"):
        memory([[1, -1]])
