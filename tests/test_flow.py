import math

import networkx as nx
import numpy as np
import pytest
import torch
from scipy.linalg import expm

from netdyn import (
    FitzHughNagumo,
    Flow,
    HodgkinHuxley,
    Kuramoto,
    LotkaVolterra,
    PowerGrid,
    Voter,
    equilibrium,
    simulate,
)
from netdyn.models import _ratio
from netdyn.network import Network
from netdyn.simulate import _rate, _slope

ALONE = np.zeros((1, 1))
PAIR = nx.path_graph(2)


class Decay(Flow):
    """The simplest one, with all the defaults."""

    def node(self, x, total):
        return total - x

    def link(self, own, other):
        return other


def test_a_linear_model_is_an_exponential():
    links = np.random.default_rng(1).normal(size=(5, 5)) / 5
    start = np.arange(5.0)
    times = [0.5, 1, 3]
    run = simulate(Decay(), links, times, start=start, tolerance=1e-10)
    exact = [expm(time * (links - np.eye(5))) @ start for time in times]
    np.testing.assert_allclose(run["x"], exact, rtol=1e-8)
    assert run.time.tolist() == times


def test_shapes_and_seeds():
    run = simulate(Decay(), nx.cycle_graph(6), 2, runs=4, seed=1)
    assert run["x"].shape == (201, 4, 6)
    assert run.last["x"].shape == (4, 6)
    same = simulate(Decay(), nx.cycle_graph(6), 2, runs=4, seed=1)
    other = simulate(Decay(), nx.cycle_graph(6), 2, runs=4)
    assert torch.equal(run["x"], same["x"])
    assert not torch.equal(run["x"], other["x"])
    assert simulate(Decay(), nx.cycle_graph(6), [0], start=3.0)["x"].tolist() == [[3.0] * 6]


def test_two_simulations_are_the_same_as_one():
    model, start = FitzHughNagumo(0.5, 0.1), {"v": [1, 0, -1]}
    whole = simulate(model, nx.path_graph(3), 20, start=start, tolerance=1e-10)
    half = simulate(model, nx.path_graph(3), 10, start=start, tolerance=1e-10)
    rest = simulate(model, nx.path_graph(3), 10, start=half.last, tolerance=1e-10)
    for name in model.variables:
        torch.testing.assert_close(rest.last[name], whole.last[name], rtol=1e-6, atol=1e-6)


def test_two_oscillators():
    # The difference of the phases d follows d' = 1 - 2 K sin(d).
    model = Kuramoto(frequency=[0, 1.0], coupling=1.0)
    phase = simulate(model, PAIR, 40, start=0.0, tolerance=1e-8).last["phase"]
    assert float(phase[1] - phase[0]) == pytest.approx(math.asin(1 / 2), abs=1e-6)
    # If the coupling is small they do not follow each other, with the period of the pendulum.
    model = Kuramoto(frequency=[0, 1.0], coupling=0.3)
    period = 2 * math.pi / math.sqrt(1 - 0.6**2)
    run = simulate(model, PAIR, [0, period], start=0.0, tolerance=1e-10)
    turn = run["phase"][-1, 1] - run["phase"][-1, 0]
    assert float(turn) == pytest.approx(2 * math.pi, abs=1e-6)


@pytest.mark.parametrize("damping", [0.1, 5.0])
def test_a_line_between_a_generator_and_a_consumer(damping):
    # The angle d follows d'' = 2 P - a d' - 2 K sin(d).
    found = equilibrium(PowerGrid([0.6, -0.6], damping), PAIR)
    phase = found.state["phase"]
    angle = math.asin(0.6)
    assert float(phase[0] - phase[1]) == pytest.approx(angle, abs=1e-9)
    root = np.emath.sqrt(damping**2 / 4 - 2 * math.cos(angle))
    expected = [-damping / 2 + root, -damping / 2 - root, 0, -damping]
    np.testing.assert_allclose(
        np.sort_complex(found.eigenvalues.numpy()), np.sort_complex(expected), atol=1e-6
    )
    assert found.stable


def test_a_line_that_cannot_carry_the_power():
    with pytest.raises(RuntimeError, match="did not find"):
        equilibrium(PowerGrid([1.1, -1.1]), PAIR)
    frequency = simulate(PowerGrid([1.1, -1.1]), PAIR, 100).last["frequency"]
    assert frequency[0] > 5 > -5 > frequency[1]


def test_when_a_simple_neuron_fires():
    # The trace of the matrix is zero if v^2 = 1 - b e, and the current follows from it.
    v = -math.sqrt(1 - 0.8 * 0.08)
    current = v**3 / 3 - v + (v + 0.7) / 0.8
    assert equilibrium(FitzHughNagumo(current - 1e-4), ALONE).stable
    assert not equilibrium(FitzHughNagumo(current + 1e-4), ALONE).stable


def test_when_the_neuron_of_the_squid_fires():
    # Guckenheimer and Oliva, SIAM J. Applied Dynamical Systems 1, 105 (2002): 9.78. With a very
    # large current it stops again.
    states = [equilibrium(HodgkinHuxley(current), ALONE) for current in (9.77, 9.79, 154, 155)]
    assert [state.stable for state in states] == [True, False, False, True]
    voltage = simulate(HodgkinHuxley(20), ALONE, 100)["v"]
    assert voltage.max() > 30
    assert voltage.min() < -70


def test_the_default_start_is_the_rest():
    for model in (HodgkinHuxley(), FitzHughNagumo()):
        state = equilibrium(model, ALONE).state
        for name, value in zip(model.variables, model.initial((1,), None), strict=True):
            assert float(state[name][0]) == pytest.approx(value, abs=1e-3 * max(1, abs(value)))


def test_neurons_with_the_same_voltage_do_not_feel_the_synapses():
    alone = simulate(FitzHughNagumo(0.5), ALONE, 50)["v"]
    together = simulate(FitzHughNagumo(0.5, coupling=2.0), nx.star_graph(4), 50)["v"]
    torch.testing.assert_close(together, alone.expand(-1, 5))


def test_ecosystem():
    links = 0.3 * np.random.default_rng(2).normal(size=(8, 8)) / math.sqrt(8)
    np.fill_diagonal(links, 0)
    found = equilibrium(LotkaVolterra(1.0), links)
    population = np.linalg.solve(np.eye(8) - links, np.ones(8))
    np.testing.assert_allclose(found.state["population"], population, rtol=1e-9)
    slope = population[:, None] * (links - np.eye(8))
    np.testing.assert_allclose(
        np.sort_complex(found.eigenvalues.numpy()), np.sort_complex(np.linalg.eigvals(slope))
    )
    assert found.stable
    last = simulate(LotkaVolterra(1.0), links, 60, seed=1).last["population"]
    np.testing.assert_allclose(last, population, rtol=1e-5)


@pytest.mark.parametrize(
    "model",
    [
        Kuramoto(coupling=0.7),
        PowerGrid(0.3, 0.2),
        FitzHughNagumo(0.1, 0.4),
        HodgkinHuxley(5.0, 0.3),
        LotkaVolterra(0.4),
        Decay(),
    ],
)
def test_the_matrix_of_the_derivatives(model):
    generator = np.random.default_rng(3)
    network = Network(generator.random((4, 4)) * (generator.random((4, 4)) < 0.7))
    state = torch.from_numpy(generator.random((len(model.variables), 4)))
    whole = torch.autograd.functional.jacobian(lambda now: _rate(model, network, now), state)
    size = state.numel()
    torch.testing.assert_close(_slope(model, network, state), whole.reshape(size, size))


def test_a_ratio_without_a_hole():
    x = torch.tensor([-2, -1e-5, 0, 1e-5, 2], dtype=torch.float64, requires_grad=True)
    _ratio(x).sum().backward()
    exact = [-2 / (1 - math.e**2), 1 - 5e-6, 1, 1 + 5e-6, 2 / (1 - math.e**-2)]
    np.testing.assert_allclose(_ratio(x).detach(), exact, rtol=1e-9)
    np.testing.assert_allclose(x.grad[1:4], 0.5, atol=1e-5)


def test_the_result_has_the_gradient():
    def end(coupling, links):
        model = Kuramoto([0, 0.5, 1.0], coupling)
        return simulate(model, links, 3, start=0.0, tolerance=1e-9).last["phase"][0]

    links = torch.tensor([[0, 1, 0.5], [1, 0, 1], [0.5, 1, 0]], dtype=torch.float64)
    coupling = torch.tensor(0.4, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        end, (coupling.requires_grad_(), links.requires_grad_()), eps=1e-5, atol=1e-5
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"start": 0.0}, "dictionary with v, w"),
        ({"start": {"u": 0.0}}, "no variable u"),
        ({"start": {"v": [0.0, 1.0]}}, "shape"),
        ({"time": [2, 1]}, "increase"),
        ({"time": -1}, "increase"),
        ({"time": []}, "increase"),
        ({"tolerance": 0}, "positive"),
        ({"step": 0}, "positive"),
    ],
)
def test_wrong_options(change, message):
    options = {"model": FitzHughNagumo(), "network": nx.path_graph(3), "time": 1}
    with pytest.raises(ValueError, match=message):
        simulate(**options | change)


def test_wrong_models():
    with pytest.raises(TypeError, match="a Flow, a Switch or Stages"):
        simulate("neurons", PAIR, 1)
    with pytest.raises(TypeError, match="only a Flow"):
        equilibrium(Voter(), PAIR)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="there is no graphics card")
def test_graphics_card():
    model = FitzHughNagumo(np.linspace(0, 1, 5), 0.1)
    here, there = (
        simulate(model, nx.cycle_graph(5), 5, device=device)["v"] for device in ("cpu", "cuda")
    )
    torch.testing.assert_close(here, there.cpu(), rtol=1e-6, atol=1e-6)
