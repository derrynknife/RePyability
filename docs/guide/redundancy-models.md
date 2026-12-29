# Redundancy models

!!! tip "Learning this for the first time?"
    This page is the reference. The ideas behind it are taught step by step,
    with worked examples and exercises, in [Lesson
    5](../learn/dependence.md) (when redundancy disappoints).

Parallel branches in a diagram model *active* redundancy: every unit runs,
and each fails independently. Real redundancy is often not like that. Spares
wait in standby, identical parts are replicated, and units that share a load
wear each other out. The models on this page capture each of these as a
single node. Theory: [Concepts](../concepts.md#standby-and-repeated-nodes)
and [load sharing](../concepts.md#dependent-failures-load-sharing).

```python
import numpy as np
import surpyval as surv
from repyability import (
    LoadSharingModel,
    NonRepairableRBD,
    RepeatedNode,
    RepeatedStandbyNode,
    StandbyModel,
)

pump = surv.Weibull.from_params([100, 2])
```

## Standby: cold, warm and hot

A [`StandbyModel`][repyability.StandbyModel] holds `n` units of which `k`
operate at a time. When an operating unit fails, the next spare in list order
is switched in; the arrangement fails when fewer than `k` units survive.
`dormancy_factor` sets how fast a *dormant* spare ages, relative to an
operating one:

```python
cold = StandbyModel([pump, pump])                         # dormancy_factor=0
warm = StandbyModel([pump, pump], dormancy_factor=0.3)
hot = StandbyModel([pump, pump], dormancy_factor=1.0)

cold.sf(150)      # -> 0.6342   the spare only starts ageing when switched in
warm.sf(150)      # -> 0.4815   the spare ages at 30% of the rate while dormant
hot.sf(150)       # -> 0.1997   exactly two units in parallel
```

- **Cold** (`0`, the default): a dormant spare does not age. With `k = 1`,
  the lifetime is the sum of the units' lifetimes.
- **Warm** (between 0 and 1): a dormant spare ages at that fraction of the
  operating rate, so it can fail *latent*, dead before it is ever needed
  (it is skipped when its turn comes).
- **Hot** (`1`): spares age as fast as operating units, which is exactly
  `k`-out-of-`n` active parallel.

`k` operating units at once is supported for every dormancy:

```python
two_of_three = StandbyModel([pump, pump, pump], k=2)
two_of_three.sf(100)   # -> 0.5172
```

### Spares that fail to switch in or to start

A spare can let the arrangement down on demand in two ways, each a
probability given once for all spares or one per spare (in list order):

- `switching_probability`: the switch onto it works. A failed switch ends
  the arrangement then.
- `start_probability`: it starts once switched in. A spare that fails to
  start is lost, and the next spare is switched in at once.

Both apply to cold, warm and hot standby, with any `k`. A warm spare that
has died while it waited is passed over without a switch.

```python
unreliable_switch = StandbyModel([pump, pump], switching_probability=0.9)
unreliable_switch.sf(150)   # -> 0.5813   against 0.6342 with a perfect switch
StandbyModel([pump, pump, pump], k=2, switching_probability=0.9).sf(100)
# -> 0.479   against 0.5172
may_not_start = StandbyModel([pump] * 3, start_probability=0.8)
may_not_start.sf(200)   # -> 0.6133   against 0.786 if both spares always start
StandbyModel([pump, pump], dormancy_factor=0.3, switching_probability=0.9).sf(150)
# -> 0.4439   warm, against 0.4815
StandbyModel([pump] * 4, k=2, dormancy_factor=0.3, start_probability=0.8).sf(100)
# -> 0.6493   two running and two warm spares, against 0.7737
```

With two exponential units of rate `λ` and one warm spare, for example, the
spare is still alive when it is needed with probability `exp(-κλu)`, so the
reliability is `exp(-λt) (1 + sp (1 - exp(-κλt)) / κ)`, which falls to
`exp(-λt) (1 + sp λt)` cold (`κ` the `dormancy_factor`, `s` and `p` the
two probabilities).

### How the survival function is obtained

| Arrangement | Method |
|---|---|
| Identical Exponential units, cold, perfect switching and starts (any `k`) | Exact: Erlang. |
| Identical Exponential units, warm or hot, perfect switching and starts | Exact: hypoexponential. |
| Hot, any units (any `k`), perfect switching and starts | Exact: `k`-out-of-`n` of the units, each working independently. |
| Any other arrangement of Exponential units: different rates, any `k`, any dormancy, spares that may fail to switch in or start | Exact: a Markov chain of which units are left, operating or waiting, followed by uniformization (each probability, of working or of having failed, to full precision however small). A chain of more than 200 states (many different units, warm) is left to the methods below. |
| `k = 1`, any units, any dormancy | Numerical: when each unit is called on, worked out from when the one before it was. |
| `k ≥ 2`, spares all alike, cold, warm or hot | Numerical: each operating position runs one life after another, whatever happens at the others, and the arrangement fails when they have needed more spares between them than there are. |
| `k = 2` or `3`, more than `k` spares that differ (up to 43, or 16), cold, warm or hot, of lives that end evenly (below) | Numerical: each unit's chance of lasting written as a sum of exponentials, which have no memory, so that the arrangement follows linear equations. |
| `k ≥ 2`, up to five spares that differ, any other lives or more units operating | Numerical: given when each unit that has failed did, the others are independent, so the lifetime's distribution is an integral over those times, summed over who failed when. |
| `k = 2`, more than three spares that differ, any other lives | Numerical: when each of the two running units is to fail, rounded to a grid of times, from one spare to the next. |
| `k ≥ 4`, more than five spares that differ, of units not all Exponential (or `k = 3`, or fewer spares, [for some lives](#how-long-spares-that-differ-take)) | None: the arrangement draws lifetimes for the system's simulations, and `is_simulated` is `True`. The refusal says so. |

Spares are alike when they are of one life model and, unless cold, have one
chance of switching in and one of starting. The units that start operating
may differ. That the operating positions can then be worked out one at a time,
with any lives and any `dormancy_factor`, is
[proven and machine-checked](https://github.com/derrynknife/RePyability/tree/main/docs/proofs/lean),
and so are, for spares that differ, that sums of exponentials give the answer as
closely as is wanted, the integral over when each unit has failed, and that the
right answer lies between those of the times to failure rounded down and rounded
up.

A life *ends evenly* if it has no guaranteed period, no step and no end, and is
not all but fixed: a Weibull of a shape up to about 3 (up to 5 for one of the
units), a Gamma of a shape up to about 10, a LogNormal of a sigma of 0.3 or
more, an Exponential. Some units may be dead on arrival, and some may never
fail.

Where that way isn't taken, with three or more units operating and spares that
differ, a unit's life may still be of any kind that ends smoothly, all but fixed
or with a guaranteed period. One of a fixed length, a Uniform or a
non-parametric fit, whose chance of ending goes in steps, is simulated there.

A numerical one gives the chance of failing and the chance of working each
to the [accuracy standard](../accuracy.md), or warns. (Units that differ and
whose lives are all but fixed, a spread of a fifth or less, are where it may:
chances of about 1e-7 and less are then off by more. So may about one group in
eight with three units operating and more than three spares that differ, where
every life is nearly fixed: Weibulls of shapes between 2.2 and 3.3.) The first
question takes from some hundredths of a second to a few seconds, or longer
[where spares differ](#how-long-spares-that-differ-take); it is then read from a
table.

#### How long spares that differ take

Where every life ends evenly, some seconds: with two units operating, three for
five spares and ten for twelve, and with three, seven for five spares, ten for
six and some 30 to 40 for ten. It takes longer where the lives are of very
different lengths, or there are more spares, up to some minutes. (At most three
units may operate, with up to 16 spares behind three and 43 behind two.)

Otherwise longer the more there are: with three or more units operating, about
a second for up to three, some ten seconds for four and some minutes for five.
More than five are simulated there. Units with guaranteed periods (an offset,
`gamma`) must be told apart by when they fail, and there are the more ways to
the more of them there are: three spares, with such a period for each of six
units, take a minute or two, and four spares, with three such units, some five
minutes. A group that would take much longer than ten minutes is simulated, and
its refusal says so: with four spares, where more than about three units have
one; with five, where more than about one does; and with three, only where more
than about five of nine units or more do. Which it is, is known as the group is
made (`is_simulated`). With two units operating none is simulated for this.

An arrangement with no exact or numerical survival function is simulated
where it is used. Its `sf`, `ff`, `cs` and `mean()` raise
`NotImplementedError`, as do the analyses of a diagram that need its
reliability, naming the simulations that take it: `random`,
`mean(method="simulate")` and `unreliability_interval` of a
`NonRepairableRBD`, or `availability` and `cost` of a `RepairableRBD`.
Until 0.12 such an arrangement was given a Kaplan–Meier fit to simulated
lifetimes, which carried their Monte-Carlo error into every exact analysis
of the system; the `mc_samples`, `lower` and `seed` that set the fit went
in 0.13.

`mean()` and `random(size, seed=None)` give the arrangement's mean lifetime
and draw lifetimes; `df(x)` is its density and `cs(x, X)` its conditional
survival. A standby node cannot take a
[condition-based state](condition-based.md).
`mean(method="simulate", mc_samples=..., seed=...)` estimates its mean
life from that many new draws: the way to a simulated arrangement's mean,
and a check on an exact one.

A `StandbyModel` is one lifetime: in a repairable RBD the whole arrangement
is replaced as one unit when it fails. For a duty unit and a standby that
are each repaired on their own, the failed unit returning as the new spare, make
the node a [standby group](repairable.md#standby-groups) instead.

## Repeated nodes: n identical copies

[`RepeatedNode`][repyability.RepeatedNode]`(model, repeats, kind)` is
`repeats` independent copies of `model` in `"series"` or `"parallel"`, as one
node. It saves drawing them out one by one:

```python
three_in_series = RepeatedNode(pump, 3, "series")
three_in_parallel = RepeatedNode(pump, 3, "parallel")
three_in_series.sf(50)     # -> 0.4724   = pump.sf(50) ** 3
three_in_parallel.sf(50)   # -> 0.9892   = 1 − pump.ff(50) ** 3
```

Its reliability is exact, and so is its `mean()`, the area under it;
`mean(method="simulate", mc_samples=1_000_000)` estimates it from that many
draws instead. A `RepeatedNode` is *n* distinct copies; for the
*same* component in several places, see
[One component in several places](building.md#one-component-in-several-places).

## Repeated standby

[`RepeatedStandbyNode`][repyability.RepeatedStandbyNode]`(model, repeats,
switching_probability=1.0)` is `repeats` identical units in cold standby,
one operating at a time: the same as a `StandbyModel` of `repeats` copies of
one model with `k = 1`, and worked out in the same way.

```python
RepeatedStandbyNode(pump, 2).sf(150)                            # -> 0.6342
RepeatedStandbyNode(pump, 2, switching_probability=0.9).sf(150) # -> 0.5813
```

## Load sharing

Units that share a load fail dependently: when one fails, the survivors take
over its share, run harder, and wear faster. A
[`LoadSharingModel`][repyability.LoadSharingModel] makes such a group one
node. Each unit is an **accelerated-failure-time** model fitted in surpyval
with the load as its covariate; with `s` survivors sharing a total load `L`,
each carries `L / s`, and the group works while at least `k` survive.

```python
from repyability import RegressionNode

# Field data: life at various loads (higher load, shorter life).
rng = np.random.default_rng(0)
load = rng.uniform(0.5, 2.0, size=800)
life = rng.exponential(scale=100.0 / np.exp(0.6 * (load - 1.0)), size=800)
unit = surv.ExponentialAFT.fit(life + 1e-3, Z=load.reshape(-1, 1))

# Three units share a total load of 3.0; the group needs two.
group = LoadSharingModel([unit, unit, unit], load=3.0, k=2)
group.sf(50)          # -> 0.5842
group.is_simulated    # False: identical Exponential baselines have a closed form
group.mean()          # -> 70.36
```

Treating the three units as independent, each pinned at its initial share
(load 1.0), would overstate the group:

```python
p = RegressionNode(unit, covariates=[1.0]).sf(50)
3 * p**2 - 2 * p**3   # -> 0.6608   two-out-of-three, ignoring the load transfer
```

- Identical units with an **Exponential** baseline have an exact
  (hypoexponential) group lifetime. Other identical units (one baseline and
  one load response) have a numerical one, to the
  [accuracy standard](../accuracy.md) or with a warning: they all age alike,
  so they fail in the order of their exposures to failure, and the
  lifetime's distribution is worked out from the last failure back to the
  first. Either way `is_simulated` is `False`.
- Different units with Exponential baselines have an exact one, however many
  of them may be lost: a Markov chain of which units are left (of up to 200
  states, which seven units that all differ keep within).
- Other different units, of which the group can lose up to five, have a
  numerical one too, held to the same standard: how old each is by a time
  depends on when others have failed, and not on which they were, so the
  lifetime's distribution is an integral over those times
  ([proven](https://github.com/derrynknife/RePyability/tree/main/docs/proofs/lean)).
  It takes about a second where up to three may be lost, some five where four
  may, and half a minute or more where five may.
- Different units of which it can lose more than five have no exact or
  numerical survival function, and `is_simulated` is `True`: as for [standby](#how-the-survival-function-is-obtained),
  the group draws lifetimes for the system's simulations, its `sf`, `ff`,
  `cs` and `mean()` raise `NotImplementedError`, and
  `mean(method="simulate", mc_samples=..., seed=...)` estimates its mean
  life.
- For units that differ, units that are repaired, or a load that falls on
  components elsewhere in the diagram, use a `RepairableRBD` with
  [`Cascade`s](dependencies.md#when-a-failure-loads-the-others): with a few
  such units its first failure is worked out without simulating, whatever
  their lives.
- With no load effect the units neither share stress nor accelerate, and the
  group reduces exactly to `k`-out-of-`n` parallel.
- The units must be AFT models (they need the time-scaling `phi(load)`);
  anything else raises `ValueError`.
- Warm standby uses the same cumulative-exposure (virtual-age) machinery.

## Using them in an RBD

Each of these is an ordinary node:

```python
line = NonRepairableRBD(
    [("s", "pumps"), ("pumps", "filters"), ("filters", "t")],
    {"pumps": cold, "filters": three_in_parallel},
)
line.sf(50)   # -> 0.9798
line.is_analytically_solvable()   # True: worked out, not simulated
```

`is_analytically_solvable()` is `False` when some node has no exact or
numerical reliability, which `get_non_analytic_nodes()` names, or when the
diagram is too meshed to work out; `analysis_routes()` says how each analysis
is computed (see
[Is the system time-dependent, and is it exact?](building.md#is-the-system-time-dependent-and-is-it-exact)).
All of these models save with the RBD.
