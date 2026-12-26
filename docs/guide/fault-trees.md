# Fault trees

!!! tip "Learning this for the first time?"
    This page is the reference. The idea behind fault trees, and how they
    relate to block diagrams, is taught step by step in
    [Lesson 3](../learn/structure.md#the-same-logic-upside-down-fault-trees).

A reliability block diagram says how a system *works*. A **fault tree** says
how it *fails*: it starts from an undesired **top event** (the system
failing) and works down, through **gates**, to the **basic events** that
cause it (component failures). Safety and risk analyses are usually written
this way. [`FaultTree`][repyability.FaultTree] evaluates static fault trees
exactly, with the same engine as the diagrams, and converts them to and from
`NonRepairableRBD`s. It also takes [NOT gates](#not-gates-non-coherent-trees),
[components that wear before they fail](#components-that-wear-before-they-fail)
and the [dynamic gates](#dynamic-gates) (priority AND, spares, sequences and
functional dependencies), and writes and reads the
[Open-PSA](#exporting-to-open-psa) exchange format.

## Building a tree

A tree is its gates, keyed by name, and its basic events, keyed by name with
a probability or a lifetime model:

```python
import numpy as np
import surpyval as surv
from repyability import FaultTree

cooling = FaultTree(
    {
        "no cooling": ("or", ["no flow", "valve"]),       # either will do
        "no flow": ("and", ["pump 1", "pump 2"]),         # needs both
    },
    {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},        # probability each has occurred
)
cooling.top                        # 'no cooling'
cooling.top_event_probability()    # -> 0.0595   1 − (1 − 0.1²)(1 − 0.05)
cooling.ff()                       # -> 0.0595   the same, by an RBD's name
cooling.sf()                       # -> 0.9405   worked out in its own right
```

A tree answers to an RBD's names too, so the same code runs on either:
`ff` and `sf`, and the cut and path sets as a list
(`minimal_cut_sets()`, which an RBD has as well) or a set
(`get_min_cut_sets()`, as an RBD gives them).

| Gate | Written | Occurs when |
|---|---|---|
| OR | `("or", inputs)` | any input occurs |
| AND | `("and", inputs)` | every input occurs |
| VOTE | `("vote", k, inputs)` | at least `k` of the inputs occur (`k` out of `n`) |
| NOT | `("not", [input])` | the input has not occurred ([non-coherent](#not-gates-non-coherent-trees)) |
| PAND | `("pand", inputs)` | every input occurs, in order, left to right ([dynamic](#dynamic-gates)) |
| SPARE | `("spare", inputs)`, `("spare", dormancy, inputs)` | the primary (first) and every spare after it have failed |
| SEQ | `("seq", inputs)` | every input occurs; each starts ageing once the one before has occurred |
| FDEP | `("fdep", trigger, dependents)` | (no output) the trigger occurring makes each dependent occur |

An input is a gate or a basic event. The top event is the one gate that is
no other gate's input, or pass `top=`. Gates must not form a loop, every gate
and event must be below the top event, and a name cannot be both a gate and
an event; mistakes raise `ValueError`.

A basic event is a probability in [0, 1] that it has occurred, or a lifetime
model whose `ff(t)` is the probability that it has occurred by time `t`: a
surpyval distribution (`Weibull`, `FixedEventProbability`, ...) or any
RePyability node model. With lifetime models every method takes a time, a
number or an array:

```python
pump = surv.Weibull.from_params([8000, 1.8])
valve = surv.Weibull.from_params([20000, 1.5])
timed = FaultTree(
    {"no cooling": ("or", ["no flow", "valve"]),
     "no flow": ("and", ["pump 1", "pump 2"])},
    {"pump 1": pump, "pump 2": pump, "valve": valve},
)
timed.top_event_probability(5000)   # -> 0.2249   failed within 5000 h
timed.top_event_probability(np.array([1000, 5000, 10000]))
# array([0.01166, 0.22494, 0.72021])
```

The top event probability by time `t` is the unreliability of the system
the tree describes.

## Cut sets

A **minimal cut set** is a smallest set of basic events whose joint
occurrence makes the top event occur. They are the failure combinations the
tree allows, and a cut set of one event is a single point of failure:

```python
cooling.minimal_cut_sets()
# [frozenset({'valve'}), frozenset({'pump 1', 'pump 2'})]
cooling.ranked_cut_sets()           # most likely first
# [RankedCutSet({'valve'}, probability=0.05, share=0.840336),
#  RankedCutSet({'pump 1', 'pump 2'}, probability=0.01, share=0.168067)]
for events, p in timed.ranked_cut_sets(5000):   # at 5000 h the pumps dominate
    print(sorted(events), round(p, 4))
# ['pump 1', 'pump 2'] 0.1217
# ['valve'] 0.1175
```

A cut set's `probability` is the product of its events' (with
[common causes](#common-causes), that of its events occurring together).
Its `share` is what a report's table of dominant cut sets calls its
contribution, or its Fussell-Vesely importance: its probability over the top
event's, which is the probability that this cut set has occurred, given that
the top event has. Two things follow from the top event's probability being
exact:

- the shares of all the cut sets add up to 1 or a little more (here 1.0084),
  as two cut sets can have occurred at once. Codes that take the sum of the
  cut sets' probabilities for the top event's make them add up to 1, and
  their shares are lower by as much as that sum is too large;
- an event's `fussell_vesely` [importance](#importance-measures) is the same
  thing for all the cut sets that hold it: the probability that at least one
  of them has occurred, given the top event.

A large tree has more cut sets than anyone reads, and often more than can be
listed. `count=` keeps the most likely, once all of them have been listed.
`max_order=` lists those of at most so many events (a cut set's *order*), here
and in `minimal_cut_sets`. The larger ones are then dropped while they are being
put together, so the small ones come at once from a tree whose cut sets cannot
all be listed, as here, with a million million and one:

```python
trains = [f"train {i}" for i in range(12)]
station = FaultTree(
    {
        "no flow": ("or", ["suction valve", "no train"]),
        "no train": ("and", trains),
        **{x: ("or", [f"{x}, part {j}" for j in range(10)]) for x in trains},
    },
    {"suction valve": 1e-5, **{f"{x}, part {j}": 0.04 for x in trains for j in range(10)}},
)
station.minimal_cut_sets(max_order=2)   # [frozenset({'suction valve'})]
station.ranked_cut_sets(max_order=2)[0].share   # -> 0.8327   the others together make up the rest
```

`minimal_path_sets()` gives the dual: the smallest sets of events whose not
occurring keeps the top event from occurring. `occurs(events)` evaluates the
tree's logic for one combination: whether the top event occurs when exactly
`events` have.

## Repeated events

An event may feed several gates. Here two channels, either of which will do,
share a power supply:

```python
shared = FaultTree(
    {
        "no output": ("and", ["channel A", "channel B"]),
        "channel A": ("or", ["supply", "pump A"]),
        "channel B": ("or", ["supply", "pump B"]),
    },
    {"supply": 0.01, "pump A": 0.1, "pump B": 0.1},
)
shared.repeated_events           # frozenset({'supply'})
shared.top_event_probability()   # -> 0.0199   0.01 + 0.99 × 0.1²
```

Multiplying the channels' probabilities as if they were independent,
`(1 − 0.99 × 0.9)² = 0.0119`, would be 40% too low: one supply failure takes
out both channels at once. The tree is evaluated exactly, repeated events
included. Every gate below which nothing is shared with the rest of the tree
is a module with a closed form (an OR gate is `1 − ∏(1 − q_i)`, an AND gate
`∏ q_i`), and what the repeated events tie together is worked out by a
binary decision diagram built from the gates themselves, which branches on
one event at a time (the pivotal, or Shannon, decomposition, as for the core
of a block diagram: see
[Concepts](../concepts.md#how-the-system-quantity-is-computed)). The cut and
path sets are not listed to build it, as they multiply with the shared
events: an OR of fifty AND gates over twenty-five shared events is built and
evaluated in a fraction of a second. A tree whose diagram would pass two
million nodes (`repyability.fault_tree.DIAGRAM_LIMIT`) is refused, with the
advice to convert it with `to_rbd()` and simulate the diagram. There is no
rare-event or min-cut upper-bound approximation.

## Every gate's probability

A report's drawing of the tree has a probability beside each gate, not the
top event's alone. `gate_probabilities()` gives them all, each worked out
exactly as the top event of what is below it, with whatever is repeated there:

```python
shared.gate_probabilities()
# {'no output': 0.0199, 'channel A': 0.109, 'channel B': 0.109}
timed.gate_probabilities(5000)["no flow"]   # -> 0.1217
```

They cannot be combined further up: the channels' `0.109 × 0.109 = 0.0119` is
not the probability that both have failed, as they share the supply. A tree
of any kind gives them: with [common causes](#common-causes), with
[repaired and tested events](#repaired-and-tested-events) (the probability
that the gate is in effect at `t`), with NOT gates and with
[dynamic gates](#dynamic-gates) (`method="simulate"` where they cannot be
integrated).

## Common causes

Redundant pumps of one design, in one room, also fail together: from one flood,
one bad batch of seals, one maintenance error. `ccf_groups` declares such
groups over basic events, with the [common-cause models](common-cause.md) a
block diagram takes: a `BetaFactor` or `MGL` model splits each member's
probability into the part that is its own and the shared causes that fail
several members at once.

```python
from repyability import BetaFactor, CCFGroup

grouped = FaultTree(
    {"no cooling": ("or", ["no flow", "valve"]),
     "no flow": ("and", ["pump 1", "pump 2"])},
    {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
    ccf_groups=[CCFGroup(["pump 1", "pump 2"], BetaFactor(0.1))],
)
grouped.top_event_probability()   # -> 0.0671   against 0.0595 independent
grouped.ranked_cut_sets()
# [RankedCutSet({'valve'}, probability=0.05, share=0.744956),
#  RankedCutSet({'pump 1', 'pump 2'}, probability=0.018019, share=0.268467)]
grouped.criticality_importance()
# {'pump 1': 0.255, 'pump 2': 0.255, 'valve': 0.7315}
```

The pumps' pair now fails with probability `0.1 × 0.1 + 0.99 × 0.09² =
0.0180`, nearly twice the independent `0.01`: the shared cause fails both
with `β Q`, and without it each fails on its own with `(1 − β) Q`. A
`BetaFactor` group is that cause drawn as a repeated event (`OR(pump 1's
own, cause)` and `OR(pump 2's own, cause)`), which the group spares you
writing; an `MGL` group of three or more has a cause for each set of
members, as the [models](common-cause.md#what-each-model-assigns) assign.

- **Exact**, as for a diagram: the top event probability and every
  importance measure sum over the groups' shock outcomes, given each of
  which the events are independent; a member's importance is conditioned
  on its own state through them. A tree and its `to_rbd()` diagram, which
  carries the groups, give the same values.
- **The cut sets stay sets of basic events.** `ranked_cut_sets` gives each
  the probability that its events occur together, the shared causes
  included, so a pair of members often leads the ranking. (PRA tools that
  draw each shared cause as an event of its own list it as a cut set of
  one.)
- **Rules**, as a diagram's: a member is a basic event, in one group at
  most, and the members have one model. A group splitting a probability
  warns once its members' probability passes 0.1, and
  `basis="rate"` splits the failure rate over a lifetime
  ([Over a lifetime](common-cause.md#over-a-lifetime)).
- **Conversions keep them**: `to_rbd()` passes the groups to the diagram
  and `from_rbd` takes the diagram's, but for a group none of whose members
  can affect the system. Where only some of them can, the others stay in the
  tree as events, for the group's shared causes to strike.

## Importance measures

Each measure returns `{event: value}` (floats for a number `t`, arrays for an
array), with `Q` the top event probability and `q_e` the event's:

| Method | Definition |
|---|---|
| `birnbaum_importance(t)` | `Q(e occurred) − Q(e did not)`: how much `Q` depends on the event. |
| `criticality_importance(t)` | `I_B(e) · q_e / Q`: the share of the top event the event accounts for. |
| `improvement_potential(t)` | `Q − Q(e did not occur)`, which is `I_B(e) · q_e`: how far the top event would fall if the event could not occur. |
| `fussell_vesely(t)` | The probability that some minimal cut set containing `e` has occurred, over `Q` (`method="rare_event"`: their probabilities summed, which can pass 1). |
| `risk_achievement_worth(t)` | `Q(e occurred) / Q`. |
| `risk_reduction_worth(t)` | `Q / Q(e did not occur)`. |
| `structural_importance()` | The fraction of the other events' states in which `e` is pivotal: the Birnbaum importance with every event at 1/2, from the gates alone. |
| `differential_importance(t)` | Each event's share of a change in `Q` when every event's probability moves ([DIM](importance.md#shares-of-a-change-differential-importance)). |
| `joint_importance(t)` | Whether preventing two events together is worth more than preventing each ([second order](importance.md#pairs-joint-importance)). |
| `barlow_proschan_importance(t)` | The probability that the event's occurring is what brings the top event about, by `t` or ever: `I_B(e)` integrated over the rise of the event's own probability, as a share of the sum. |

```python
cooling.criticality_importance()
# {'pump 1': 0.1597, 'pump 2': 0.1597, 'valve': 0.8319}
cooling.risk_achievement_worth()["valve"]   # -> 16.81   top event certain once the valve fails
cooling.improvement_potential()
# {'pump 1': 0.0095, 'pump 2': 0.0095, 'valve': 0.0495}
cooling.structural_importance()             # the valve is pivotal unless both pumps have failed
# {'pump 1': 0.25, 'pump 2': 0.25, 'valve': 0.75}
timed.barlow_proschan_importance()          # which event brings cooling down, over its life
# {'pump 1': 0.3625, 'pump 2': 0.3625, 'valve': 0.2750}
```

They are the same measures, with the same definitions, as the
[importance measures](importance.md) of a `NonRepairableRBD`: a tree and the
diagram of the same system give the same values. The Barlow–Proschan
importance needs the events' models: an event given as a probability occurs
at the start or never, so it has no share.

## Error factors: how sure the numbers are

Risk assessments give an event's probability with an **error factor**: the
number is uncertain, lognormal, and its 95th percentile is the error factor
times its median (its 5th, the median over the error factor).
`error_factor(ef, mean=...)`, or `median=...`, is that distribution. Give
it to the tree as `uncertainty=`, under the event and its parameter's name
(a probability's is `p`), and
`top_event_probability_uncertainty` gives the top event probability's mean
and its 5th and 95th percentiles:

```python
from repyability import error_factor

supply = FaultTree(
    {"no flow": ("or", ["supply", "pumps"]),
     "pumps": ("and", ["pump 1", "pump 2"])},
    {"supply": 1e-4, "pump 1": 1e-2, "pump 2": 1e-2},
    uncertainty={
        "supply": {"p": error_factor(10, mean=1e-4)},
        ("pump 1", "pump 2"): {"p": error_factor(3, mean=1e-2)},
    },
)
band = supply.top_event_probability_uncertainty(
    n_draws=2**12, seed=1, sampling="sobol"
)
band.nominal                        # -> 0.0002    at the events' own values
band.mean                           # -> 0.000256  over what is known of them
band.interval(0.9)                  # (2.6e-05, 0.00083)
```

- **Events of one type go together**, in a tuple. The two pumps' probability
  is one number, estimated once: if it is higher than thought, it is higher
  for both. The mean of its square is `exp(σ²)` = 1.56 times the square of
  its mean (`σ = ln(EF) / 1.645`), so the mean of the top event probability is
  above its value at the events' means. Given one by one, `"pump 1"` and
  `"pump 2"`, they are drawn apart, and the mean is 0.0002.
- **How good the mean is.** `band.mean_se` is its standard error, which falls
  as the root of `n_draws`, and `sampling="sobol"` usually does better. With
  wide error factors the mean rests on the few draws that come out large: the
  square of a number with an error factor of 10 is known only to 10% after a
  quarter of a million. A warning says when too few draws carry it. The median
  and the percentiles settle far sooner.
- **An event's own value** stays what you give it, and every other method
  works at it. Risk assessments work at the means; from a table of medians,
  the mean is `error_factor(3, median=1e-3).mean()`.
- **A failure rate** takes one the same way, under its parameter's name:
  `{"failure_rate": error_factor(3, median=2e-6)}` for an exponential life.
- **A wide error factor about a large probability** reaches past 1 (a human
  error of 0.1 with an error factor of 10 does in one draw of a hundred).
  Such draws are refused, with their number, and not cut to 1, which would
  move the mean: give the event a distribution that stays within 0 and 1,
  `surv.Beta.from_params([a, b])` of the same mean.

What the tree carries is what every `*_uncertainty` method draws from unless it
is given another; it is saved with the tree and [written to
Open-PSA](#exporting-to-open-psa) (a distribution of surpyval's, as
`error_factor` gives, is; one of SciPy's can be drawn from, but not saved), and
`with_levers` keeps it but for the events it moves. A data table becomes both
in two lines:

```python
table = {"valve": (3e-4, 3), "switch": (1e-3, 10)}      # mean, error factor
events = {e: mean for e, (mean, ef) in table.items()}
known = {e: {"p": error_factor(ef, mean=mean)} for e, (mean, ef) in table.items()}
FaultTree({"top": ("or", list(table))}, events, uncertainty=known).uncertainty.keys()
# dict_keys(['valve', 'switch'])
```

A diagram's and a network's `sf_uncertainty` take the same distributions.

## Over a lifetime

With lifetime models the top event has a time, and the tree gives what a
diagram gives of its lifetime (see [Reliability of a
system](reliability.md)), worked out on the tree's own evaluation: the mean
time to the top event, the area under `sf`; the first
time by which `sf` is down to a reliability, or the top event has occurred
in `x` percent of systems, by root-finding; and the density, hazard and
cumulative hazard. The density is each event's own, times the probability
that the top event waits for that event alone, added up, so a small one keeps
its precision.

```python
timed.mean()                        # -> 8014.98   the mean time to loss of cooling
timed.bx_life(10)                   # -> 3360.3    10% of systems have lost cooling by then
timed.time_to_reliability(0.5)      # -> 7676.3    half have
timed.hf(5000)                      # -> 0.000117  the hazard rate at 5000 h
timed.Hf(5000)                      # -> 0.2548    the cumulative hazard, −ln sf
```

A tree of probabilities alone has no time to its top event: `mean`,
`bx_life` and `time_to_reliability` refuse it, saying so. A common-cause
group that splits a probability is refused by `mean` too, as a diagram
refuses it (its model assumes a small probability, while over a lifetime it
runs to 1): split the failure rate instead (`basis="rate"`).

### Sensitivities and levers

`parameter_sensitivity(t)` gives how far `sf(t)` moves with each parameter
of each event's model, the event's Birnbaum importance times the slope of its
own probability ([how a slope is taken](greeks.md#how-a-slope-is-taken); an
event given as a probability has the one lever `p`; a common-cause group's
parameters, and its model's `ccf_beta`, ..., are reported once under the
tuple of its members). `levers()` lists the parameters, with their values and
ranges, and `with_levers` builds the tree with some moved, as a diagram's
do ([Sensitivities: the Greeks](greeks.md)):

```python
timed.parameter_sensitivity(5000)["valve"]
# {'alpha': 7.27e-06, 'beta': 0.1343}
[(lever.key, lever.name) for lever in timed.levers()][:2]
# [('pump 1', 'alpha'), ('pump 1', 'beta')]
timed.with_levers({("valve", "alpha"): 40000.0}).mean()   # -> 8850.3   a valve lasting twice as long
```

### Uncertainty from fitted event models

`sf_uncertainty` and `mean_uncertainty` draw plausible models for the
uncertain events, from [what the tree carries](#error-factors-how-sure-the-numbers-are)
and the other events' surpyval fits' covariance by default, or from
distributions over named parameters, or a list of models, and work the
probability that the top event has not occurred (`sf`), or the mean time to
it, out exactly for each draw,
as a diagram's [`sf_uncertainty`](reliability.md#uncertainty-in-the-component-models)
does; the draws are those of the tree's diagram (`to_rbd()`, converted
once), so events of one population go together in a tuple, and a group's
members together. Here the pumps' Weibull scale is known only to lie
between 7000 and 9000 h:

```python
import scipy.stats as st

scale = {"alpha": st.uniform(7000, 2000)}
spread = timed.sf_uncertainty(5000, {("pump 1", "pump 2"): scale}, n_draws=2000, seed=1)
spread.nominal                      # -> 0.7751
spread.interval(0.9)                # (0.733, 0.804)
```

A B-life comes with its band the same way: `bx_life_uncertainty(10, ...)`
and `time_to_reliability_uncertainty(0.9, ...)` find each draw's time by
inverting its exact probability, from the same draws (several levels at
once come from one set of draws), and give the diagram's own result.

`analysis_routes()` says, without running anything, how each of the tree's
analyses is computed, as a diagram's does: exact, numerical, simulated, or
refused and why.

```python
timed.analysis_routes()["mean"].route     # 'numerical'
cooling.analysis_routes()["mean"].route   # 'refused'   no event has a lifetime
```

## Repaired and tested events

In a plant the basic events are mostly components that are repaired when
they fail, or hidden failures found by a periodic proof test, so the top
event comes and goes. Give such an event a component spec, as a
[`RepairableRBD`](repairable.md)'s component takes one: its
`"reliability"`, its `"repairability"` and, for a tested event, its
`"inspection"`. The tree then gives the standard results of IEC 61025 and
ISO/TR 12489, each event new at 0:

- `point_unavailability(t)`, the probability `Q(t)` that the top event is
  in effect at `t` (`top_event_probability(t)` gives the same);
- `mean_unavailability(t)`, its average over `[0, t]`, and with `t` left
  out its long-run value (the steady state, or the average over the
  tests' common period: a safety function's PFDavg);
- `failure_frequency(t)`, the top event's expected occurrences per unit
  time at `t`, `w(t) = Σ I_B^i(t) w_i(t)`, each event's failure intensity
  where it is critical; `expected_failures(t)`, its integral; and
  `system_failure_frequency()`, its long-run value;
- `vesely_rate(t)`, the same given that the top event is not in effect at
  `t`, `w(t) / (1 - Q(t))` (the conditional failure intensity), and with
  `t` left out its long-run value.

Here the pumps fail once in 1000 h and take 10 h to repair, and the
valve's failures are hidden until its monthly test:

```python
E = surv.Exponential.from_params
pump = {"reliability": E([1e-3]), "repairability": E([0.1])}
valve = {
    "reliability": E([2e-5]),
    "repairability": "instant",
    "inspection": {"interval": 720.0},
}
plant = FaultTree(
    {"no cooling": ("or", ["valve", "no flow"]),
     "no flow": ("and", ["pump 1", "pump 2"])},
    {"pump 1": pump, "pump 2": pump, "valve": valve},
)
plant.point_unavailability(700.0)   # -> 0.01400   just before the valve's test
plant.point_unavailability(721.0)   # -> 0.000118  just after it
plant.mean_unavailability(720.0)    # -> 0.007261  over the first month
plant.mean_unavailability()         # -> 0.007263  in the long run
plant.failure_frequency(700.0)      # -> 3.905e-05 occurrences per hour then
plant.expected_failures(8760.0)     # -> 0.3443    in the first year
plant.system_failure_frequency()    # -> 3.932e-05 in the long run
plant.vesely_rate(700.0)            # -> 3.961e-05 of the plants with cooling at 700 h
plant.vesely_rate()                 # -> 3.961e-05 in the long run
```

Each event's probability of being down at `t` is worked out as a
`RepairableRBD`'s component's is (in closed form for an exponential life and
repair, otherwise from its renewal or test cycle's curve;
[Accuracy](../accuracy.md) says how close), and the top event's from the tree's
own decision diagram, so repeated events, VOTE and NOT gates stay exact; a
small `Q` keeps its digits. The importance measures at `t` read the same
probabilities:

```python
plant.birnbaum_importance(700.0)    # {'pump 1': 0.0098, 'pump 2': 0.0098, 'valve': 0.9999}
```

These are the three numbers that Vesely and Narum's code KITT printed for a
tree of repaired events (*PREP and KITT: Computer Codes for the Automatic
Evaluation of a Fault Tree*, IN-1349, 1970). In its sample problem two sets of
three parts fail and are repaired in exactly 100 hours, and the top event is
two of either set down. At 100 hours page F26 gives 3.6739041e-5,
7.3265025e-7 and 7.3267716e-7:

```python
def part(rate):
    return {"reliability": E([rate]), "repairability": surv.ExactEventTime.from_params(100.0)}

kitt = FaultTree(
    {"top": ("or", ["first", "second"]),
     "first": ("vote", 2, ["a", "b", "c"]),
     "second": ("vote", 2, ["d", "e", "f"])},
    {**dict.fromkeys("abc", part(3.5e-5)), **dict.fromkeys("def", part(2.6e-6))},
)
kitt.point_unavailability(100.0)    # -> 3.6739e-05
kitt.failure_frequency(100.0)       # -> 7.3265e-07
kitt.vesely_rate(100.0)             # -> 7.3268e-07
```

For how the Vesely rate differs from a hazard rate, and the names IEC 61703
gives these, see [Repairable
systems](repairable.md#how-often-it-fails-at-a-time-and-while-it-is-up-exact).

The time to the top event (`sf`, `mean`, `bx_life`, ...) refuses such a
tree: the top event does not stay. A tree with NOT gates gives `Q(t)` and
its averages, and refuses the frequencies (a non-coherent top event can
also start when an event is repaired). An event takes those three keys,
and a `"priority"` where the events share
[repair crews](#repair-crews); it may also be a
[`MarkovComponent`](repairable.md#markov-components) restored by its own transitions.
[Dynamic gates](#dynamic-gates-over-repaired-events) take repaired events
too. `availability(t)` simulates the tree's history, whatever its events'
lives and repair times.

Repaired events can sit beside fixed probabilities (a failure on demand,
a human error) and lives that are not repaired over the mission. A fixed
probability is down with it at every time and never starts the top event
over time; a life that is not repaired is down from its end on, `F(t)`,
and fails at its density:

```python
mixed = FaultTree(
    {"no cooling": ("or", ["no flow", "operator"]),
     "no flow": ("and", ["pump", "seal"])},
    {"pump": pump, "seal": surv.Weibull.from_params([20000.0, 2.0]),
     "operator": 1e-3},
)
mixed.point_unavailability(8760.0)  # -> 0.002727  after a year
mixed.expected_failures(8760.0)     # -> 0.5253    in the first year
```

A tree with a life that is not repaired has no long run (once such an
event has occurred it stays), so `mean_unavailability()` and
`system_failure_frequency()` refuse it, while its values over a window
stay; and `to_repairable_rbd()` refuses a mixed tree, a diagram's
components being repaired.

Common-cause groups over repaired events (`ccf_groups`) split their
members' failure rates, as a `RepairableRBD`'s do: the tree's values over
time and in the long run are then its groups' chains', each conditioned
on within the smallest part of the tree holding its members, the same as
the diagram with the same groups gives. So are its failure frequency at
a time (each event outside the groups failing where it is critical, over
the groups' joint states then, and each common cause striking at its
rate where its strike starts the top event) and its importance measures,
cut-set probabilities and conditional probabilities at a time: an event
outside the groups is held occurred and not, a member conditioned on its
state through its group's joint states then, as a `RepairableRBD`'s
measures at a time (`x=`) take them. A group's members must be repaired
events, and `to_open_psa()` refuses such a tree: the format's
common-cause groups split their members' probabilities, not their
failure rates (export the tree without its groups, or convert it with
`to_repairable_rbd()`).
`to_repairable_rbd()` draws the tree as a `RepairableRBD`, for costs,
spares, crews, maintenance and simulation; a tree with an event that feeds
several gates cannot be drawn so (a diagram holds a component in one
place), and its own methods are the way to it.

## From diagrams to trees and back

`FaultTree.from_rbd(rbd)` turns a `NonRepairableRBD` into the tree of its
failure. Its series blocks become OR gates, parallel blocks AND gates, and
`k`-out-of-`n` blocks VOTE gates on `n − k + 1` failures; a part that is not
series-parallel (a bridge) becomes an OR gate over its minimal cut sets. The
nodes' models become the events', and nodes that can never fail
(`PerfectReliability` junctions) or never matter are left out. A supply that
the diagram names among its [dependencies](dependencies.md) is an event
beside each component it feeds, repeated for each:

```python
from repyability import NonRepairableRBD

fail = surv.FixedEventProbability.from_params
pumps_valve = NonRepairableRBD(
    [("in", "p1"), ("in", "p2"), ("p1", "v"), ("p2", "v"), ("v", "out")],
    {"p1": fail(0.1), "p2": fail(0.1), "v": fail(0.05)},
)
tree = FaultTree.from_rbd(pumps_valve)
tree.gates                        # {'G1': ('and', ['p1', 'p2']), 'TOP': ('or', ['G1', 'v'])}
tree.top_event_probability()      # -> 0.0595   = 1 − pumps_valve.sf()
```

`to_rbd()` goes the other way: an OR gate becomes its inputs in series, an
AND gate in parallel, and a VOTE gate a junction node (`PerfectReliability`,
named after the gate) that needs `n − k + 1` of its inputs working. A
repeated event becomes a [repeated node](building.md#one-component-in-several-places):

```python
diagram = cooling.to_rbd()
diagram.sf()                      # -> 0.9405
shared.to_rbd().repeated          # {'supply (2)': 'supply'}
```

An event or gate that feeds several gates is drawn once for each place,
its later appearances as repeated nodes that the diagram treats as the one
component, so every tree converts exactly: the diagram's reliability is one
minus the tree's top event probability. The tree of a bridge, for example,
whose events each appear in several cut sets, converts back to a diagram
with the bridge's logic.

## Saving

`to_json()` / `FaultTree.from_json()` (and `to_dict` / `from_dict`) save
the gates, the top event and the events, probabilities as numbers and
models as RePyability saves a diagram's node models, and the common-cause
groups as a diagram saves them. A tree built by `with_levers` saves the
same way: an event given as a probability is still one.

## NOT gates: non-coherent trees

A NOT gate occurs while its input has not occurred. With one, an event
occurring can make the top event *less* likely, and the tree is
*non-coherent*. Here an alarm is missed if the detector has failed, or if
a test is running while the bypass that should cover it is not in place:

```python
alarm = FaultTree(
    {
        "missed": ("or", ["detector", "masked"]),
        "masked": ("and", ["test running", "not bypassed"]),
        "not bypassed": ("not", ["bypass"]),
    },
    {"detector": 0.01, "test running": 0.05, "bypass": 0.2},
)
alarm.is_coherent                   # False
alarm.top_event_probability()       # -> 0.0496   0.01 + 0.99 × 0.05 × 0.8
alarm.birnbaum_importance()["bypass"]   # -> -0.0495   the bypass helps
[(sorted(i.occurred), sorted(i.not_occurred)) for i in alarm.prime_implicants()]
# [(['detector'], []), (['test running'], ['bypass'])]
```

- **Exact.** The tree is evaluated through its binary decision diagram,
  built from the gates with the NOT gates' inputs complemented, so the top
  event probability (and `sf`, worked out in its own right) is exact,
  repeated events included, with probabilities or lifetime models.
- **Prime implicants, not cut sets.** A non-coherent tree has no minimal
  cut sets: an event *not* occurring can be what makes the top event occur.
  `prime_implicants()` lists the smallest combinations of events occurring
  and not occurring that make it occur, each a
  [`PrimeImplicant`][repyability.PrimeImplicant], every one of them,
  including those the gates do not spell out (for `a b + a' c`, also
  `b c`). For a coherent tree they are the minimal cut sets.
- **Measures that still apply.** `birnbaum_importance` and
  `conditional_probabilities` are the top event conditioned on each
  event, which a non-coherent tree has; the Birnbaum importance of an
  event under a NOT gate can be negative. The other importance measures,
  the cut sets, the lifetime analyses (the top event can stop occurring,
  so it has no time to occur), the sensitivities and the uncertainty
  analyses, and the conversion to a block diagram, assume a coherent tree:
  each refuses, saying so, and `analysis_routes()` says which.
- Common-cause groups are not taken with NOT gates.

## Components that wear before they fail

A pump may give all of its flow, 60% of it or none. Those are three
**levels** of one component, which is at one of them at a time. A level
gate, `("level", 60, ["pump"])`, is in effect while the pump is at 60 or
worse, so that one part of a tree can ask whether the pump has worn and
another whether it has failed:

```python
plant = FaultTree(
    {
        "no cooling": ("or", ["too little", "pump", "valve"]),
        "too little": ("and", ["pump worn", "hot day"]),
        "pump worn": ("level", 60, ["pump"]),
    },
    {
        "pump": {100: 0.9, 60: 0.07, 0: 0.03},  # the chance of each level
        "hot day": 0.2,
        "valve": 0.01,
    },
)
plant.top_event_probability()       # -> 0.05356
```

To any other gate the pump has occurred once it has failed, at level 0 (as
an FDEP gate that forces it makes it). By hand, the pump loses the cooling with a chance of 0.03 + 0.07 × 0.2 = 0.044,
and the pump or the valve with 1 − 0.99 × 0.956 = 0.05356. Two independent
events, worn (0.1) and failed (0.03), would give 0.0589: they count a pump
that has failed as one that may not have worn.

**Over time**, the levels are those of the component's model:

- a [`DegradingNode`](capacity.md#components-with-several-levels) wears
  through its stages, each with a capacity, its level, and then fails. As the
  `"reliability"` of a component spec, it is repaired once it has failed;
- a [`MarkovComponent`](repairable.md#markov-components) with a `capacity`
  for each state may also be mended while it is worn, or fail from any state.

```python
from repyability import DegradingNode, MarkovComponent

rate = surv.Exponential.from_params
new = surv.Weibull.from_params([2000, 2.5])
pump = {
    "reliability": DegradingNode([(100, new), (60, rate([1 / 500]))]),
    "repairability": rate([1 / 24]),
}
left = FaultTree(plant.gates, {**plant.events, "pump": pump})
left.mean_unavailability()          # -> 0.06341   left until it fails

pump = MarkovComponent(
    ["good", "worn", "failed"],
    {
        ("good", "worn"): 1 / 1775,
        ("worn", "good"): 1 / 100,          # found and mended while worn
        ("worn", "failed"): 1 / 500,
        ("failed", "good"): 1 / 24,
    },
    capacity={"good": 100, "worn": 60, "failed": 0},
)
kept = FaultTree(plant.gates, {**plant.events, "pump": pump})
kept.mean_unavailability()          # -> 0.02099
```

**What each level does.** The cut sets and the importance measures name the
component at a level or worse as `(component, level)`, for each level that
the tree asks about:

```python
plant.minimal_cut_sets()
# [frozenset({('pump', 0.0)}), frozenset({'valve'}), frozenset({('pump', 60.0), 'hot day'})]
plant.birnbaum_importance()
# {('pump', 60.0): 0.198, ('pump', 0.0): 0.792, 'hot day': 0.0693, 'valve': 0.956}
plant.criticality_importance()
# {('pump', 60.0): 0.3697, ('pump', 0.0): 0.4436, 'hot day': 0.2588, 'valve': 0.1785}
```

| Measures | What they compare |
|---|---|
| `birnbaum_importance`, `joint_importance`, `structural_importance`, and those made of the first (`criticality_importance`, `differential_importance`) | The component exactly at the level, and one level better, of those the tree asks about (Griffith). The pump's wearing costs 0.99 × 0.2 = 0.198, and its failing once worn 0.99 × 0.8 = 0.792. |
| `conditional_probabilities`, `risk_achievement_worth`, `risk_reduction_worth`, `improvement_potential` | The component known to be at the level or worse, and known to be better than it: at the levels it can still be at, in proportion to their chances (Levitin, Podofillini and Zio). |
| `fussell_vesely` | The cut sets that hold the component at the level or worse. |

A component's criticality importances add up to the share of the top event's
probability that would go if it never wore: here 0.3697 + 0.4436 = 0.8133.

**How it is worked out.** The levels asked about are steps: at 60 or worse,
and then failed, given that. The decision diagram over the steps and the
other events is worked out as any tree's, so the levels exclude each other
exactly, and a rare one keeps its digits. Over time the values are as exact
as the component's own: a `MarkovComponent`'s, or a `DegradingNode`'s with its
stages and repair added up.

**What such a tree does not take**: dynamic gates, common-cause groups,
`repair_crews`, an `uncertainty` or a tested component. Nor does it give path
sets, prime implicants, `random`, `availability`, a diagram or an Open-PSA
file, all of which are of events that have occurred or have not; and it is no
heading of an event tree. Each refusal names the way round.

The measures are those of W. Griffith (*Multistate reliability models*,
Journal of Applied Probability 17, 1980, pages 735 to 744) and of G. Levitin,
L. Podofillini and E. Zio (*Generalised importance measures for multi-state
elements based on performance level restrictions*, Reliability Engineering &
System Safety 82, 2003, pages 287 to 298).

## Dynamic gates

A dynamic gate's output depends on the order in which things fail, so a
tree with one is worked out over time. A standby pump is a **SPARE** gate:
the duty pump is its primary (the first input), and the standby is
switched in when it fails. A standby that cannot fail while waiting (a
*cold* spare) makes loss of flow much less likely than two pumps running
together:

```python
pump = surv.Weibull.from_params([8000, 1.8])
standby = FaultTree(
    {"no flow": ("spare", ["duty", "standby"])},
    {"duty": pump, "standby": pump},
)
standby.ff(5000)                    # -> 0.0321   against 0.1217 for an AND
```

| Gate | Occurs when | Worked out exactly as |
|---|---|---|
| PAND `("pand", inputs)` | all inputs have occurred, in order, left to right (inputs that occur at one instant are in order) | `G_k(t) = ∫ G_{k−1}(s) dF_k(s)` over `[0, t]`, `G_1 = F_1` |
| SPARE `("spare", dormancy, inputs)` | the primary and every spare have failed; a spare waiting in reserve ages at the dormancy factor (0 cold, the default; 1 hot; between them warm), and one found failed when needed is passed over | the measure of each unit's failure time carried to the next: switched in at `s`, a spare has age `a s` and fails by `t` with `F(a s + t − s)` (for one cold spare, the convolution `∫ F_2(t − s) dF_1(s)`) |
| SEQ `("seq", inputs)` | all inputs have occurred; each starts ageing when the one before it occurs | the cold SPARE of its inputs: the sum of their lives |
| FDEP `("fdep", trigger, dependents)` | (no output) the trigger occurring makes each dependent occur at once | each dependent replaced by an OR of itself and the trigger: the static tree it is equal to |

A SPARE's spares and a SEQ's inputs are basic events (a SPARE's primary
may be a gate); an event may be a member of a sequence in one gate only,
but a spare may be shared by several SPARE gates (a **spare pool**: two
standby pumps' gates drawing on one spare motor, say). When a gate's
working unit fails it takes the first spare in its own list that has
neither failed in reserve nor been taken by another gate of the pool; a
spare once taken serves that gate alone, and gates whose working units
fail at one instant take a spare each, in the order the gates are listed.
The gates of a pool share one dormancy factor, and a primary may not
depend on a gate or spare of its own pool; both are refused, saying so.
Gates that share spares are not independent modules, so they are simulated
(`method="simulate"`), as below. A cold spare that is dead on arrival is
found so when it is switched in, and another gate it feeds sees it down
from then on. A **warm** spare ages at `dormancy` units of age per unit of
time in reserve, and from its age then once at work:

```python
warm = FaultTree(
    {"no flow": ("spare", 0.2, ["duty", "standby"])},
    {"duty": pump, "standby": pump},
)
warm.ff(5000)                       # -> 0.0448
```

**PAND**: a guard that fails before the motor overheats lets the hazard
through; one that fails after it has already tripped the motor:

```python
plant = FaultTree(
    {
        "loss": ("or", ["hazard", "no flow"]),
        "hazard": ("pand", ["guard", "overheat"]),
        "no flow": ("spare", 0.2, ["duty", "standby"]),
    },
    {
        "guard": surv.Exponential.from_params([1 / 20000]),
        "overheat": surv.Weibull.from_params([12000, 2.5]),
        "duty": pump,
        "standby": pump,
    },
)
plant.ff(np.array([2000, 5000, 10000]))
# array([0.002755, 0.06105, 0.4108])
plant.analysis_routes()["ff"].route        # 'numerical'
```

**How it is worked out.** Each dynamic gate that is an independent module
(nothing below it is shared with the rest of the tree, and its inputs share
nothing with each other) is integrated over its inputs' distributions, as in
the table: on a grid fine at every scale below `t`, halved until two
Richardson-extrapolated passes, and the spline between their points, agree (a
warning says if a grid reached its limit first). Its inputs' distributions are
the events' models or an independent gate's own; the static gates around the
dynamic ones are exact, by the tree's own engine, the dynamic gates its events.

A dynamic gate that shares events with the rest of the tree (here the duty
pump also feeds the PAND) is not a module, and cannot be integrated: the
exact method refuses, and `method="simulate"` simulates the smallest
independent part of the tree holding it, `mc_samples` times (seeded with
`seed`), keeping the rest exact:

```python
shared = FaultTree(
    {
        "loss": ("or", ["hazard", "no flow"]),
        "hazard": ("pand", ["guard", "duty"]),
        "no flow": ("spare", 0.2, ["duty", "standby"]),
    },
    {"guard": surv.Exponential.from_params([1 / 20000]), "duty": pump, "standby": pump},
)
shared.analysis_routes()["ff"].route       # 'refused'
shared.ff(5000, method="simulate", mc_samples=100_000, seed=1)   # ~> 0.0887
```

`random(size, seed)` simulates the whole tree's times to the top event:
each event's life drawn from its model (by its quantile function), the
spares aged at their dormancy, the sequences and priorities followed. Each
event has a random stream of its own, keyed by the seed and its place
among the events, so a part simulated alone draws what the whole tree
draws. A **functional dependency** is written out before any of this, so
a tree whose only dynamic gates are FDEPs is a static tree, with every
static analysis:

```python
powered = FaultTree(
    {
        "no flow": ("and", ["pump 1", "pump 2"]),
        "power": ("fdep", "supply", ["pump 1", "pump 2"]),
    },
    {"pump 1": pump, "pump 2": pump, "supply": surv.Exponential.from_params([1 / 50000])},
)
powered.ff(5000)                    # -> 0.2053
powered.minimal_cut_sets()
# [frozenset({'supply'}), frozenset({'pump 1', 'pump 2'})]
```

A tree with PAND, SPARE or SEQ gates gives the probability of its top event
over time (`top_event_probability`, `ff`, `sf`, and `tornado` with each
parameter moved) and of every gate (`gate_probabilities`), and simulated times
to the top event (`random`, and `compare` for the difference of two trees' mean
times, with `quantity="mean"` and `method="simulate"`); its other analyses (cut
sequences, importance, the mean time to the top event, the conversion to a
block diagram) are not available yet, and refuse, saying so. NOT gates and
dynamic gates in one tree, and common-cause groups with dynamic gates, are
refused.

## Dynamic gates over repaired events

Where the events are repaired, a dynamic gate comes and goes with them. A
standby pump keeps the water flowing while the duty pump is repaired, and
goes back to reserve once it is:

```python
def mended(life, repair):
    return {"reliability": E([1 / life]), "repairability": E([1 / repair])}

flow = FaultTree(
    {"no flow": ("spare", ["duty", "standby"])},
    {"duty": mended(1000, 50), "standby": mended(1000, 50)},
)
flow.mean_unavailability()          # -> 0.001189   no pump, of all the time
flow.system_failure_frequency()     # -> 4.756e-05  how often that begins, an hour
flow.point_unavailability(24.0)     # -> 0.000179   a day after both were new
flow.expected_failures(8760.0)      # -> 0.4143     in the first year
```

By hand, with `r = 50 / 1000` and a repairer for each pump, none is down,
one is, or both are in the proportions `1 : r : r² / 2`, so both are down
`0.00125 / 1.05125` of the time.

What a repair does to each gate is a rule, not a consequence of the logic,
and the published ones differ. Here:

| Gate | In effect while | When a repair ends |
|---|---|---|
| PAND | every input is down, and went down in order, left to right (at one instant is in order) | the first repair of any input ends it. An input that fails again counts from that failure, so it is then the last |
| SPARE | the primary and every spare are down, or serving another gate | a repaired primary takes over again at once, and so does a repaired spare listed before the one at work. The spare relieved goes back to reserve, with the age it has |
| SEQ | every input is down | an input ages only while the one before it is down. Once that one is repaired, its clock stands still at the age it has |
| FDEP | (no output) | a dependent is back with its trigger, unless it has failed on its own meanwhile: it ages, and is repaired, as if the trigger were not there |

- Each event is repaired on its own, from the moment it goes down: a spare
  that fails in reserve too.
- A spare that several SPARE gates want goes, once it is free, to the one
  listed first. No gate takes a spare that another is using.
- At one instant, the failures come first, all of them together, and then
  the repairs that end, one at a time in the events' order: a unit that
  comes back dead on arrival fails before the next one is back.
- A unit that is dead on arrival is found so once it ages: a warm or hot
  spare at once, a cold one only when a gate calls on it (and a SEQ's input
  when its turn comes). Until then it is up as an event, though dead.
- An event given as a probability is down for good from the start, or never
  is; in a SEQ, from when its turn comes.

These are the rules of G. Manno and others (*Conception of Repairable
Dynamic Fault Trees and resolution by the use of RAATSS*, Reliability
Engineering & System Safety 121, 2014, sections 2.1 to 2.4), but for a
spare that several gates want at once, which they draw at random. Others
count a PAND's inputs from their *first* failures (D. Codetta-Raiteri,
*Extended Fault Trees Analysis supported by Stochastic Petri Nets*, thesis,
University of Turin, 2005, section 6.1.4) or keep it in effect until its
*last* input is repaired (R. Monti, P. D'Argenio and C. Budde, *A
compositional semantics for Repairable Fault Trees with general
distributions*, LPAR-23, 2020). Manno's degrading sequence, which one repair
renews as a whole, is not a SEQ gate here: give it as one event, a
[`MarkovComponent`](repairable.md#markov-components).

**PAND**: an overspeed does harm if the guard was already out. If the guard
fails while the machine is overspeeding, it has done its work:

```python
harm = FaultTree(
    {"harm": ("pand", ["guard", "overspeed"])},
    {"guard": mended(2000, 50), "overspeed": mended(500, 10)},
)
harm.system_failure_frequency()     # -> 4.782e-05   (1 / 510) × (50 / 2050)
harm.mean_unavailability()          # -> 0.0003985   for 1 / (1/50 + 1/10) hours each time
```

An overspeed begins once in 510 hours, and the guard is out 50 hours of
each 2050. An AND gate would give 5.739e-05, the failures in the wrong
order among them.

**How it is worked out.** With exponential lives and repairs (or instant
ones), and fixed probabilities beside them, nothing is simulated: the
events under the smallest independent part of the tree with a dynamic gate
are followed together, as a Markov chain of which are down, in what order,
and which unit each SPARE gate runs on. The static gates above take that
part as one event. The values over time and in the long run are those of
[repaired and tested events](#repaired-and-tested-events), and
`gate_probabilities` gives every gate. A chain of more than 15,000 states
is refused.

### Other lives: simulated

With any other life or repair time the exact values refuse, and the tree is
simulated: `availability(t)` plays histories out over a window, and
`top_event_probability(t, method="simulate")` (or `gate_probabilities`)
gives the chance at a time:

```python
worn = {
    "reliability": surv.Weibull.from_params([1100, 2.5]),
    "repairability": surv.LogNormal.from_params([3.5, 0.8]),
}
wearing = FaultTree(flow.gates, {"duty": worn, "standby": worn})
wearing.analysis_routes()["mean_unavailability"].route     # 'refused'
year = wearing.availability(8760.0, mc_samples=20_000, seed=1)
1 - year.sample_mean_availability                          # ~> 0.000199
year.system_failures / year.n_simulations                  # ~> 0.0768   in a year
wearing.top_event_probability(8760.0, method="simulate", mc_samples=20_000, seed=1)
```

The result is a diagram's
[`AvailabilityResult`][repyability.AvailabilityResult], with its standard
error; a probability `Q` simulated `n` times is known to about
`sqrt(Q (1 − Q) / n)`. Each event's lives and repair times are drawn from
its models, a share dead on arrival or that never fails included. A life
that is not repaired is taken too, and so are tests that take no time and
find every failure, but not of a SPARE's units (the gate would run on a
unit whose failure nobody has seen).

### Repair crews

`repair_crews` limits how many events are under repair at once, in a static
tree or a dynamic one. A failed event waits for a crew by its `"priority"`
(the highest first), then in the order they failed, as a
[`RepairableRBD`'s components](repairable.md) do:

```python
alone = FaultTree(flow.gates, flow.events, repair_crews=1)
alone.mean_unavailability()         # -> 0.002375   r² / (1 + r + r²): twice as much
```

One waiting event can hold up any other, so with fewer crews than repaired
events the whole tree is one chain of the events and the repair queue, and
the measures that take the events as independent (importance, cut-set
probabilities) refuse.

### What such a tree does not give

The time to the *first* top event is not worked out: `expected_failures(t)`
is at least the probability that it has occurred by `t`, and close to it
where that is small. Importance measures, sensitivities, uncertainty and
the conversion to a diagram refuse a dynamic tree. A stock of spare parts,
a [`MarkovComponent`](repairable.md#markov-components) under a dynamic gate, and one beside events
that wait for a crew, are not taken. For standby units with a switch that
can fail, and load sharing, see [Redundancy models](redundancy-models.md).

## Exporting to Open-PSA

`to_open_psa()` writes the tree as an Open-PSA Model Exchange Format (MEF)
document, the XML that PRA tools read: the OR, AND, VOTE (`atleast`) and
NOT gates, an FDEP gate as its static equivalent, events given as
probabilities, exponential and Weibull lives as expressions of the mission
time, and common-cause groups splitting a probability: a `BetaFactor` as
the format's beta-factor model (its factor at the level of the whole
group), an `MGL` as its MGL model, and an `AlphaFactor` as its
alpha-factor model (whose formula is the non-staggered scheme's: staggered
alpha factors are written as the non-staggered ones of the same
probabilities). The format takes each set's probability as an
independent basic event, so an `MGL` or `AlphaFactor` of three or more
members is written with `shocks="independent"` and refused otherwise; a
group splitting the failure rate (`basis="rate"`) has no form in the
format and is refused. [Repaired and tested events](#repaired-and-tested-events)
are written as the format's `GLM` (an exponential life and repair) and
`periodic-test` (an exponential life found by tests every `interval`, the
first at its `offset` or else at the interval: 4 arguments for an instant
repair, 5 for an exponential one, and 11 for a test that takes a fixed
time, off line, finding every failure); other lives, repairs and test
options are refused, naming the event. A name that is not an MEF
identifier is made one, the name as given kept as its label.
`to_open_psa(t)` writes every event's probability at `t` instead (a
repaired event's unavailability), for models the format has no
expression for. The format has no dynamic gates, so a tree with PAND,
SPARE or SEQ gates is refused:

```python
print(cooling.to_open_psa().splitlines()[3])
# <define-gate name="no_cooling"><label>no cooling</label><or><gate name="no_flow"/><basic-event name="valve"/></or></define-gate>
```

The [uncertainty the tree carries](#error-factors-how-sure-the-numbers-are) is
written as the format's random deviates, in the place of each uncertain
number: a `LogNormal` as `lognormal-deviate` (its mean, its error factor and
0.95), a `Normal`, `Uniform`, `Gamma` or `Beta` as the deviate of its name.
Events drawn together are written over one parameter, which the format draws
once. The format's value of a deviate is its mean, so an event whose own value
is not its distribution's mean is refused; so are a fit (`"fit"`), a list of
models, any other distribution, and an `AlphaFactor`'s. `to_open_psa(t)`
writes each event as a number alone.

```python
print(supply.to_open_psa().splitlines()[8].strip())
# <define-basic-event name="supply"><lognormal-deviate><float value="0.0001"/>...
```

## Reading Open-PSA

`FaultTree.from_open_psa(source)` reads a tree back from an MEF document,
its text, a path or a file: what `to_open_psa` writes, and the trees other
PRA tools export. It reads the gates `or`, `and`, `atleast` and `not`, and
`nand`, `nor` and `xor` (of two inputs) through NOT gates; a formula nested
in a gate becomes a gate of its own, named after it (`"G1/1"`, ...). A
basic event's `exponential` or `Weibull` of the mission time becomes the
surpyval life, so the tree keeps its time dependence; any other expression
(a `float`, a `parameter`, arithmetic) is its value, at `mission_time=` if
it reads the mission time. House events are probabilities 0 and 1. A
`beta-factor` group is a `BetaFactor` `CCFGroup`, an `MGL` group an `MGL`
and an `alpha-factor` group a non-staggered `AlphaFactor`, each of three or
more members with `shocks="independent"`, as the format means them. A
`phi-factor` group, whose factors are each specific set's share of `Q`,
is the staggered `AlphaFactor` of the same shares where a member's sets
add up to `Q`, as every model here has them, and refused, saying so,
where they do not. A random deviate (`lognormal-deviate`, `normal-deviate`, `uniform-deviate`,
`gamma-deviate`, `beta-deviate`) is read as its mean, the format's value of
it, and the tree carries the distribution as its
[uncertainty](#error-factors-how-sure-the-numbers-are): an event's whole
probability, a parameter of its life or a rate of its repair, and a
beta-factor or MGL group's factor. Events that use one parameter are drawn
together, as the format draws it once; events with a deviate each, apart.
A `GLM` or
`periodic-test` of the mission time is a repaired or tested event's
component spec, where it is one: a `GLM` with no failure on demand
(`gamma` 0), and a `periodic-test` whose first test falls within its first
interval and, in its 11-argument form, whose test ages nothing, causes no
failure, takes the unit off line, finds every failure and restarts it
well. Each of the others is refused, naming what it has. Its value at a
test is the one just after the test. A name the writer had to
make an identifier comes back from its label, so a tree written and read
again is the tree it was:

```python
again = FaultTree.from_open_psa(cooling.to_open_psa())
again.gates == cooling.gates                       # True

import tempfile
from pathlib import Path

path = Path(tempfile.mkdtemp()) / "model.xml"
path.write_text(cooling.to_open_psa(name="FT-1"))
from_file = FaultTree.from_open_psa(path, tree="FT-1", mission_time=8760.0)
from_file.gates == cooling.gates                   # True

with_factors = FaultTree.from_open_psa(supply.to_open_psa())
again = with_factors.top_event_probability_uncertainty(
    n_draws=2**12, seed=1, sampling="sobol"
)
again.mean == band.mean                            # True
```

A document with several fault trees needs `tree=`, and one with several
gates that are no gate's input `top=`. A document that declares a document
type or an entity is refused before it is parsed (an entity can expand
without bound or read a file). What the reader does not take is refused by
its element name, saying what to do: a `GLM`, a `periodic-test` or a random
deviate inside another expression, the `iff`, `imply` and `cardinality`
formulas, a `histogram`, and event trees, which
[`EventTree.from_open_psa`](event-trees.md#saving-and-other-tools-files)
reads.

## The model and its limits

- **Gates.** OR, AND, VOTE, NOT and [level
  gates](#components-that-wear-before-they-fail), exactly; PAND, SPARE and SEQ
  over time, integrated where each is an independent module and simulated
  otherwise; FDEP as its static equivalent. Spares shared between SPARE gates
  are simulated. Over [repaired events](#dynamic-gates-over-repaired-events)
  they come and go, exactly for exponential lives and repairs and simulated for
  others. A member of a SEQ gate that is also in another SEQ gate or a SPARE's
  spare, and a SPARE's spare or a SEQ's member forced by an FDEP, are not
  supported.
- **Independent basic events,** but for the events they share, their
  [common causes](#common-causes) and the [repair crews](#repair-crews) they
  wait for.
- **Repair.** A tree of lifetime models gives the probability that the
  top event has occurred by `t`; a tree of [repaired and tested
  events](#repaired-and-tested-events) gives its unavailability and
  failure frequency over time, with too few [repair crews](#repair-crews)
  for them too. For costs, stocks of spares and maintenance, draw it as a
  [`RepairableRBD`](repairable.md) (`to_repairable_rbd()`).
