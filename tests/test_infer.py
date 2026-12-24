"""Tests of the search of links."""

import numpy as np
import pytest
import torch

import netdyn as nd

SIZE = 8


def chain(links, count, seed=0, noise=1.0):
    """Signals of nodes that add half of their value, the messages and a random number."""
    generator = np.random.default_rng(seed)
    signals = np.zeros((count, len(links)))
    kicks = noise * generator.normal(size=signals.shape)
    for k in range(1, count):
        signals[k] = 0.5 * signals[k - 1] + links @ signals[k - 1] + kicks[k]
    return signals


@pytest.fixture(scope="module")
def links():
    generator = np.random.default_rng(3)
    matrix = np.zeros((SIZE, SIZE))
    pairs = generator.permutation(np.argwhere(~np.eye(SIZE, dtype=bool)))[:12]
    matrix[*pairs.T] = generator.choice([-1, 1], 12) * generator.uniform(0.15, 0.3, 12)
    return matrix


@pytest.fixture(scope="module")
def found(links):
    return nd.find_links(chain(links, 6000), step=1, waves=50)


def test_the_strengths_are_those_of_the_linear_nodes(links, found):
    pairs = ~np.eye(SIZE, dtype=bool)
    difference = (found.strength.numpy() - links)[pairs]
    assert np.abs(difference).max() < 0.06
    assert 0.7 < (difference / found.error.numpy()[pairs]).std() < 1.4


def test_the_matrix_has_the_links_with_their_directions_and_signs(links, found):
    matrix = found.matrix(0.01).numpy()
    assert np.array_equal(np.sign(matrix[links != 0]), np.sign(links[links != 0]))
    assert (matrix[links == 0] != 0).sum() <= 1
    assert found.matrix(0.5).count_nonzero() >= found.matrix(0.01).count_nonzero()


def test_the_matrix_makes_a_network(found):
    assert nd.Network(found.matrix(0.01)).size == SIZE


def test_there_are_no_links_between_independent_nodes():
    empty = nd.find_links(chain(np.zeros((SIZE, SIZE)), 4000, seed=1), step=1, waves=50)
    assert empty.matrix(0.01).count_nonzero() <= 1
    assert empty.score.abs().max() < 4.5


def test_many_recordings_have_the_information_of_a_long_one(links, found):
    parts = [chain(links, 1500, seed) for seed in range(4)]
    many = nd.find_links(parts, step=1, waves=50)
    pairs = ~torch.eye(SIZE, dtype=torch.bool)
    assert 0.8 < float((many.error[pairs] / found.error[pairs]).median()) < 1.25
    assert np.abs(many.strength.numpy() - links)[pairs].max() < 0.08
    # A recording that is too short for one prediction does not change anything.
    again = nd.find_links([*parts, parts[0][:5]], step=1, waves=50)
    assert (again.score - many.score).abs().max() < 1e-6


def test_two_directions_are_better_than_one(links):
    both = np.triu(links + links.T, 1)
    both = both + both.T
    one = nd.find_links(chain(both, 3000), step=1, waves=50)
    two = one.mutual()
    assert torch.equal(two.strength, two.strength.T)
    pairs = both != 0
    assert np.abs(two.score.numpy()[pairs]).mean() > 1.2 * np.abs(one.score.numpy()[pairs]).mean()


def test_the_scale_and_the_mean_of_the_signals_do_not_matter(links, found):
    other = nd.find_links(5 + 1e-3 * chain(links, 6000), step=1, waves=50)
    assert (other.strength - found.strength).abs().max() < 1e-6


def test_the_links_of_clocks_need_the_effect_of_the_model():
    generator = np.random.default_rng(0)
    truth = np.triu(generator.random((10, 10)) < 0.3, 1)
    truth = truth | truth.T
    model = nd.Kuramoto(1 + generator.normal(size=10), coupling=0.05)
    run = nd.simulate(model, truth.astype(float), np.linspace(0, 300, 3001), seed=1)
    links = nd.find_links(run["phase"], link=lambda own, other: torch.sin(other - own), waves=100)
    assert 1 < links.step < 10
    assert np.array_equal(links.mutual().matrix(0.001).numpy() > 0, truth)


def test_a_slower_signal_has_a_longer_step():
    time = np.arange(4000)[:, None]
    generator = np.random.default_rng(0)
    phase, noise = generator.uniform(0, 6, 3), generator.normal(size=(4000, 3))
    fast, slow = (
        nd.find_links(np.sin(2 * np.pi * time / cycle + phase) + 0.05 * noise, waves=20).step
        for cycle in (40, 120)
    )
    # The cosine falls 10 % in 7 % of a cycle.
    assert abs(fast - 0.07 * 40) <= 1
    assert abs(slow - 0.07 * 120) <= 1


@pytest.mark.parametrize(
    ("signals", "options", "message"),
    [
        (np.zeros(5), {}, "row for each sample"),
        (np.full((50, 2), np.nan), {}, "not finite"),
        (np.ones((50, 2)), {}, "constant"),
        (np.random.default_rng(0).normal(size=(50, 1)), {}, "two nodes"),
        (np.random.default_rng(0).normal(size=(50, 4)), {}, "need at least"),
        (np.random.default_rng(0).normal(size=(50, 4)), {"step": 0}, "one sample"),
        ([np.eye(4), np.eye(5)], {}, "same nodes"),
    ],
)
def test_wrong_signals(signals, options, message):
    with pytest.raises(ValueError, match=message):
        nd.find_links(signals, **options)


@pytest.mark.parametrize("false", [0, 1, -0.1])
def test_wrong_fraction_of_false_links(found, false):
    with pytest.raises(ValueError, match="between zero and one"):
        found.matrix(false)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="it needs a graphics card")
def test_the_graphics_card_gives_the_same(links, found):
    card = nd.find_links(chain(links, 6000), step=1, waves=50, device="cuda")
    assert (card.score.cpu() - found.score).abs().max() < 1e-3
