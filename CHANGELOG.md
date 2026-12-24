# Changelog

The format is the one of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-24

### Added

- `Stages`: models where the nodes have several states.
- `SIR`, `SEIR` and `Rumor`.
- `Calendar`: links that change with the time, for all the models.
- An example with the real contacts of a conference, and a comparison with a published simulation of the same epidemic.

## [0.2.0] - 2026-12-24

### Added

- `find_links`: the links of a network from the signals of its nodes, with their directions, their errors and without the equations. `Links.matrix` keeps the clear ones, and `Links.mutual` joins the two directions.
- `benchmarks/circuits.py`: the wires between 28 real circuits in 20 networks, and a comparison with published results.

## [0.1.0] - 2026-12-24

First version as a package. The tag `coursework` has the exercises that it began with.

### Added

- `simulate`: any model on any network, with many runs at once, on the processor or on a graphics card.
- `equilibrium`: states that do not change, and their stability.
- Models with continuous variables: `Kuramoto`, `PowerGrid`, `FitzHughNagumo`, `HodgkinHuxley` and `LotkaVolterra`.
- Models with two states: `Epidemic`, `Voter`, `Languages` and `Hopfield`.
- `Flow` and `Switch`, to write other models.
- `memory`, `order_parameter`, `overlap` and `disagreement`.

### Changed

- The license is MIT. It was GPL-2.0.

[0.3.0]: https://github.com/Alisama20/netdyn/releases/tag/v0.3.0
[0.2.0]: https://github.com/Alisama20/netdyn/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/netdyn/releases/tag/v0.1.0
