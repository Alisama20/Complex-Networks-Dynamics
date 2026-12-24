"""Find the links of a network from the signals of its nodes."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
import torch
from torch import Tensor

_Link: TypeAlias = Callable[[Tensor, Tensor], Tensor] | None
_LAGS = 8
_PAST = 6
_BLOCKS = 60


@dataclass(frozen=True, eq=False)
class Links:
    """Links that `find_links` finds.

    Attributes
    ----------
    strength
        Matrix with the strength of the link from j to i in the row i and the column j. A positive
        one pushes the node in the direction of the message, and a negative one against it. The
        numbers are for a comparison between links, without the units of a model.
    error
        Standard error of each strength. The diagonal has ones.
    score
        How many errors each strength is away from zero. The errors are larger here if most of the
        pairs without a link need it.
    step
        Samples of the prediction.
    """

    strength: Tensor
    error: Tensor
    score: Tensor
    step: int

    def mutual(self) -> Links:
        """Join the two directions of each pair.

        If you know that each link goes in both directions with the same strength, this result is
        better, because it uses two measurements of each one.
        """
        weight = self.error**-2
        both = weight + weight.T
        strength = (weight * self.strength + (weight * self.strength).T) / both
        return _links(strength, both**-0.5, self.step)

    def matrix(self, false: float = 0.05) -> Tensor:
        """Keep only the clear links, for `Network` or `simulate`.

        Parameters
        ----------
        false
            Fraction of the links in the result that can be false, on average.
        """
        if not 0 < false < 1:
            raise ValueError("the fraction of false links must be between zero and one")
        size = len(self.score)
        pairs = ~torch.eye(size, dtype=torch.bool, device=self.score.device)
        chance = torch.special.erfc(self.score[pairs].abs() / math.sqrt(2))
        order = chance.sort().values
        rank = torch.arange(1, len(order) + 1, device=order.device)
        below = (order <= false * rank / len(order)).nonzero()
        limit = order[below[-1, 0]] if len(below) else order.new_tensor(-1.0)
        clear = torch.zeros_like(pairs)
        clear[pairs] = chance <= limit
        return torch.where(clear, self.strength, 0.0)


def find_links(
    signals: Any,
    *,
    link: Callable[[Tensor, Tensor], Tensor] | None = None,
    step: int | None = None,
    waves: int = 600,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> Links:
    """Find who has a link to whom, from a signal of each node.

    It does not need the equations of the nodes. For each one, it learns to predict the signal
    from its own past, and then it looks for the nodes whose past improves the prediction.

    The nodes need different signals. If they move together, or if all of them repeat the same
    cycle, one node has information about another one also without a link, and the result can have
    false links.

    Parameters
    ----------
    signals
        Array with a row for each sample and a column for each node, or a list of them if there are
        several recordings. The samples have the same time between them.
    link
        Effect of the other node of a link, from the signals of both, such as the method `link` of
        a `Flow`. Without it, the effect is proportional to the signal of the other node. This also
        includes the difference of the two signals.
    step
        Samples from the present to the prediction. In this time the signals have to change a
        little, but not much. By default, until their correlation falls 10 %.
    waves
        Size of the function that predicts a node from its past.
    seed
        Seed of that function.
    device
        Where to calculate, such as `"cuda"`.

    Examples
    --------
    >>> import numpy as np
    >>> generator = np.random.default_rng(1)
    >>> signals = np.zeros((4000, 3))
    >>> for before, now in zip(signals, signals[1:]):  # 0 pushes 1, and 1 pushes 2
    ...     now[:] = 0.8 * before + [0, 0.3 * before[0], 0.3 * before[1]]
    ...     now += generator.normal(size=3)
    >>> (find_links(signals).matrix() > 0).int().tolist()
    [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    """
    parts = signals if isinstance(signals, list | tuple) else [signals]
    records = [_signal(part, device) for part in parts]
    size = records[0].shape[1]
    if any(record.shape[1] != size for record in records):
        raise ValueError("all the recordings need the same nodes")
    if size < 2:
        raise ValueError("a network needs at least two nodes")
    if step is None:
        step = _step(records, link)
    if step < 1:
        raise ValueError("the step must be at least one sample")
    if link is None:
        records = [record - record.mean(0) for record in records]
        scale = torch.cat(records).std()
        records = [record / scale for record in records]
    ahead, gap = step, round(1.45 * step)
    span = max((_PAST - 1) * gap, (_LAGS - 1) * ahead)
    records = [record for record in records if len(record) > span + ahead]
    samples = sum(len(record) - span - ahead for record in records)
    if samples < 4 * _LAGS * size:
        raise ValueError(
            f"{size} nodes with a step of {step} samples need at least "
            f"{4 * _LAGS * size + span + ahead} samples"
        )
    waves = min(waves, samples // 5)
    generator = torch.Generator().manual_seed(seed)
    found = [_node(records, node, link, ahead, gap, span, waves, generator) for node in range(size)]
    effect, spread, direct = (torch.stack(part) for part in zip(*found, strict=True))
    strength, error = _strength(effect, spread, direct)
    return _links(strength, error, step)


def _links(strength: Tensor, error: Tensor, step: int) -> Links:
    """Compare each strength with its error and with the other pairs."""
    pairs = ~torch.eye(len(error), dtype=torch.bool, device=error.device)
    score = torch.where(pairs, strength / error, 0.0)
    # Without a link the scores are normal numbers. If they are larger, something else is there.
    score = score / max(1.0, float(score[pairs].abs().median()) / 0.6745)
    return Links(strength, torch.where(pairs, error, 1.0), score, step)


def _signal(values: Any, device: Any) -> Tensor:
    """Check a recording."""
    record = values if isinstance(values, Tensor) else torch.from_numpy(np.asarray(values, float))
    record = record.detach().to(device, torch.float64)
    if record.ndim != 2:
        raise ValueError("a recording needs a row for each sample and a column for each node")
    if not record.isfinite().all():
        raise ValueError("the signals have values that are not finite")
    if len(record) < 2 or (record.std(0) == 0).any():
        raise ValueError("the signal of a node is constant")
    return record


def _step(records: Sequence[Tensor], link: _Link) -> int:
    """Count the samples until the correlation of the messages with themselves falls 10 %."""
    record = max(records, key=len)
    count, size = record.shape
    nodes = [0] if link is None else range(0, size, 1 + size // 8)
    total = record.new_zeros(count)
    for node in nodes:
        message = record if link is None else link(record[:, [node]], record).expand_as(record)
        wave = torch.fft.rfft(message - message.mean(0), 2 * count, dim=0)
        same = torch.fft.irfft(wave.abs() ** 2, dim=0)[:count]
        total += (same / same[0].clamp(min=1e-300)).sum(1)
    # The noise of the measurement is only in the first value, so the second is the reference.
    fallen = (total < 0.9 * total[1]).nonzero()
    return max(1, int(fallen[fallen > 1][0]) - 1)


def _past(record: Tensor, delay: int, ahead: int, span: int) -> Tensor:
    """Values of a record some samples before each moment that has all its past and future."""
    return record[span - delay : len(record) - ahead - delay]


def _message(
    record: Tensor,
    node: int,
    link: _Link,
    delays: Sequence[int],
    ahead: int,
    span: int,
) -> Tensor:
    """Return what the other nodes send to one, with the delays in the last index."""
    parts = []
    for delay in delays:
        other = _past(record, delay, ahead, span)
        parts.append(other if link is None else link(other[:, [node]], other).expand_as(other))
    found = torch.stack(parts, -1)
    return torch.cat([found[:, :node], found[:, node + 1 :]], 1)


def _node(
    records: Sequence[Tensor],
    node: int,
    link: _Link,
    ahead: int,
    gap: int,
    span: int,
    waves: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Effect of each delay of the others on a node, its covariance, and the effect of the last."""
    delays = [ahead * k for k in range(_LAGS)]
    change, past, message, block = [], [], [], list[int]()
    for record in records:
        own = record[:, node]
        now = _past(own, 0, ahead, span)
        change.append(own[span + ahead :] - now)
        past.append(torch.stack([_past(own, gap * k, ahead, span) for k in range(_PAST)], 1))
        message.append(_message(record, node, link, delays, ahead, span).flatten(1))
        parts = min(len(now), max(1, _BLOCKS // len(records)))
        block += [len(part) for part in now.tensor_split(parts)]
    y, own, x = torch.cat(change), torch.cat(past), torch.cat(message)
    # What the past of the node explains: a straight part and many waves with random directions.
    y, own, x = y - y.mean(), own - own.mean(0), x - x.mean(0)
    _, size, turn = torch.linalg.svd(own / len(own) ** 0.5, full_matrices=False)
    turn = torch.where(turn.sum(1, keepdim=True) < 0, -turn, turn)  # the sign has no meaning
    own = own @ turn.T / size.clamp(min=3e-3 * float(size[0]))
    direction = 0.7 * torch.randn(_PAST, waves, dtype=torch.float64, generator=generator).to(own)
    phase = 2 * torch.pi * torch.rand(waves, dtype=torch.float64, generator=generator).to(own)
    width = x.std(0).clamp(min=1e-300)
    # The errors of close samples are not independent, so they go together in blocks. A block is
    # also small enough for the fast memory of the processor.
    table = [
        torch.cat([torch.ones_like(b[:, :1]), b, torch.cos(b @ direction + phase), c / width, d], 1)
        for b, c, d in zip(
            *(torch.split(part, block) for part in (own, x, y[:, None])), strict=True
        )
    ]
    product = sum((rows.T @ rows for rows in table[1:]), table[0].T @ table[0])
    known = 1 + _PAST + waves
    fit = _solve(product[:known, :known], product[:known, known:], 1e-9)
    rest = product[known:, known:] - product[known:, :known] @ fit
    xx, xy = rest[:-1, :-1], rest[:-1, -1]
    direct = (xy / xx.diagonal().clamp(min=1e-300) / width)[::_LAGS]
    # What the others explain of the rest.
    inverse = _solve(xx, torch.eye(len(xx)).to(xx), 1e-10)
    effect = inverse @ xy
    residual = torch.cat([fit[:, :-1] @ effect - fit[:, -1], -effect, y.new_ones(1)])
    pushes = torch.stack([rows.T @ (rows @ residual) for rows in table], 1)
    noise = inverse @ (pushes[known:-1] - fit[:, :-1].T @ pushes[:known]) / width[:, None]
    noise = noise.reshape(-1, _LAGS, len(table))
    spread = noise @ noise.mT * len(table) / (len(table) - 1)
    others = torch.arange(records[0].shape[1], device=x.device) != node
    effects, first = x.new_zeros(len(others), _LAGS), x.new_zeros(len(others))
    spreads = x.new_zeros(len(others), _LAGS, _LAGS)
    effects[others] = (effect / width).reshape(-1, _LAGS)
    spreads[others] = spread
    first[others] = direct
    return effects, spreads, first


def _solve(matrix: Tensor, values: Tensor, ridge: float) -> Tensor:
    """Solve a system with a positive matrix, with a small number in the diagonal."""
    extra = ridge * matrix.diagonal().mean() * torch.eye(len(matrix)).to(matrix)
    found: Tensor = torch.linalg.solve(matrix + extra, values)
    return found


def _strength(effect: Tensor, spread: Tensor, direct: Tensor) -> tuple[Tensor, Tensor]:
    """Reduce the effects of the delays to one strength, with the same profile for all links."""
    size = len(effect)
    pairs = ~torch.eye(size, dtype=torch.bool, device=effect.device)
    effects, spreads = effect[pairs], spread[pairs]
    large = spreads.diagonal(dim1=1, dim2=2).sum(1)
    shape = (spreads / large[:, None, None]).mean(0)
    root = torch.linalg.cholesky(shape + 1e-9 * shape.trace() * torch.eye(_LAGS).to(shape))
    # In these units all the errors are similar, so the profile is the first singular vector.
    plain = torch.linalg.solve_triangular(root, effects.T / large.sqrt(), upper=False)
    first = torch.linalg.svd(plain, full_matrices=False)[0][:, 0]
    weight = torch.linalg.solve_triangular(root.T, first[:, None], upper=True)[:, 0]
    sizes = effects @ weight
    errors = torch.einsum("k,nkl,l->n", weight, spreads, weight).sqrt()
    # The profile has no sign and no size. The effects of the last messages alone give both.
    clear = 1 / errors**2
    unit = (clear * sizes) @ direct[pairs] / ((clear * sizes) @ sizes)
    strength, error = effect.new_zeros(size, size), effect.new_ones(size, size)
    strength[pairs], error[pairs] = sizes * unit, errors * unit.abs()
    return strength, error
