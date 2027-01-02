# Common-cause failures

!!! tip "Learning this for the first time?"
    This page is the reference. The ideas behind it are taught step by step,
    with worked examples and exercises, in [Lesson
    5](../learn/dependence.md) (when redundancy disappoints).

Redundancy only helps while the redundant units fail for *independent*
reasons. In practice they often share a cause: one manufacturing batch, one
power supply, one maintenance error applied to every unit. The exact engine
assumes independence, so on its own it **over-estimates** a redundant group.
A common-cause (CCF) group adds the shared failures back. Theory, including
the model's assumptions: [Concepts](../concepts.md#common-cause-failures).

A cause you can name and that has a life of its own, such as the one power
supply, is better given as itself, a component that [the others
need](dependencies.md): the group is for the causes you cannot.

## Declaring a group

Wrap the coupled nodes and a model in a [`CCFGroup`][repyability.CCFGroup]
and pass the groups with `ccf_groups=`:

```python
import surpyval as surv
from surpyval import FixedEventProbability
from repyability import AlphaFactor, BetaFactor, CCFGroup, MGL, NonRepairableRBD, PerfectReliability

# Two redundant pumps, each failing with probability 0.01 on demand
edges = [("s", "p1"), ("s", "p2"), ("p1", "t"), ("p2", "t")]
pumps = {
    "p1": FixedEventProbability.from_params(0.01),
    "p2": FixedEventProbability.from_params(0.01),
}
independent = NonRepairableRBD(edges, pumps)
coupled = NonRepairableRBD(
    edges, pumps, ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.1))]
)
independent.ff()   # -> 0.0001    both must fail independently: 0.01²
coupled.ff()       # -> 0.001081  ten times worse: the shared cause dominates
```

The system unreliability is ten times the independent estimate, because one
shared cause (probability `β · Q = 0.001`) now fails both pumps at once.

## The three models

[`BetaFactor(beta)`][repyability.BetaFactor]: a fraction `beta` of each
member's failure probability `Q` comes from a cause shared by the **whole**
group; the rest, `(1 − beta) Q`, is independent. `beta` is in `[0, 1]`: `0`
reproduces the independent result exactly and `1` makes the group no better
than one unit. Over a lifetime, split the failure rate instead,
`BetaFactor(beta, basis="rate")` (see [Over a lifetime](#over-a-lifetime)).

```python
NonRepairableRBD(edges, pumps, ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.0))]).ff()
# -> 0.0001
NonRepairableRBD(edges, pumps, ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(1.0))]).ff()
# -> 0.01
```

[`MGL(beta, gamma, ...)`][repyability.MGL]: the Multiple Greek Letter model
also describes *partial* common causes, which fail some but not all of a
larger group. `beta` is the probability that a failure is shared with at
least one other member, `gamma` the probability that a shared failure takes
at least three, and so on. A group of `m` members takes exactly `m − 1`
letters (`MGL(0.1, 0.3).group_size == 3`), and `MGL(beta)` on two members is
exactly `BetaFactor(beta)`.

[`AlphaFactor(alphas)`][repyability.AlphaFactor]: the alpha-factor model
describes the same partial causes by the shares of a group's failure
events that failed exactly one, two, ..., all `m` members, `alpha_1, ...,
alpha_m` (summing to 1). Each share is a count of events over the total,
so it is what common-cause data sources publish (NUREG/CR-5485, the
NRC's CCF parameter estimates), where MGL's letters cannot be counted.
The probability that a cause fails a specific set of `k` members is
`alpha_k / C(m − 1, k − 1) · Q` for members tested one after another
(`testing="staggered"`, the default) and `k / C(m − 1, k − 1) · alpha_k /
alpha_t · Q`, with `alpha_t = Σ k alpha_k`, for members tested all at
once (`testing="non-staggered"`), as the two schemes count a multiple
failure differently: use the scheme the estimates were published for. A
group of `m` members takes `m` alpha factors, and the model is the `MGL`
model with the letters those probabilities give, so everything below
holds for it as for `MGL`. Its levers (for `parameter_sensitivity`,
`levers()` and the parameter uncertainty) are `alpha_2, ..., alpha_m`,
named `ccf_alpha_2`, ..., with `alpha_1` the remainder.

Partial causes matter for *k*-out-of-*n* groups. For three units where two
must work, a cause that fails a pair is enough to fail the system:

```python
def two_of_three(model=None):
    return NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("s", "c"),
         ("a", "v"), ("b", "v"), ("c", "v"), ("v", "t")],
        {
            "a": FixedEventProbability.from_params(0.01),
            "b": FixedEventProbability.from_params(0.01),
            "c": FixedEventProbability.from_params(0.01),
            "v": PerfectReliability,
        },
        k={"v": 2},
        ccf_groups=[CCFGroup(["a", "b", "c"], model)] if model else None,
    )

two_of_three().ff()                  # -> 0.000298   independent
two_of_three(BetaFactor(0.1)).ff()   # -> 0.001241   every shared cause takes all three
two_of_three(MGL(0.1, 0.3)).ff()     # -> 0.001591   70% of shared causes take a pair
two_of_three(AlphaFactor([0.95, 0.04, 0.01])).ff()                           # -> 0.000969
two_of_three(AlphaFactor([0.95, 0.04, 0.01], testing="non-staggered")).ff()  # -> 0.001654
```

With the same `beta`, the MGL group is *worse* here: a cause that fails two
of the three is as fatal as one that fails all three, and MGL says most
shared causes are of that kind.

### What each model assigns

Each model gives every *specific* set of `k` of the `m` members a shared
cause, which strikes with probability `Q_k`, a fraction of each member's
failure probability `Q`, and leaves each member to fail on its own with the
rest. The causes strike independently of each other, so more than one may.
`decompose(members, Q)` shows what they do between them: each member's own
part, and mutually exclusive *shocks*, each a set of members that the
causes that have struck fail together, with its probability:

```python
import numpy as np

q_independent, shocks = MGL(0.1, 0.3).decompose(["a", "b", "c"], np.array([0.01]))
q_independent        # array([0.009])
[(sorted(members), round(float(p[0]), 7)) for members, p in shocks]
# [(['a', 'b'], 0.0003496), (['a', 'c'], 0.0003496), (['b', 'c'], 0.0003496),
#  (['a', 'b', 'c'], 0.0003004)]
```

Here `Q_2` is 0.00035 and `Q_3` is 0.0003: now and then two pairs' causes
strike together and take all three.

`required_group_size()` is the group size a model needs (`None` for
`BetaFactor`, which fits any group of two or more).

### Independent or exclusive causes

A member fails on its own, or by a shared cause, each a separate event, so it
fails with probability `Q` to first order, as in PRA's basic events
(`βQ + (1 − βQ)(1 − β)Q = Q − β(1 − β)Q²` for a `BetaFactor`: 0.0991 at
`Q = 0.1`, `β = 0.1`). Whether two *shared* causes may strike is a choice.

By default they may: each `Q_k` is a basic event of its own, independent of
the others, as fault tree programs
([SCRAM](https://github.com/rakhimov/scram/blob/develop/src/ccf_group.cc),
[RiskSpectrum](https://www.iapsam.org/psam12/proceedings/paper/paper_473_1.pdf))
and the Open-PSA format take it. With `shocks="exclusive"` one shared cause
strikes the group at most, which was the default up to 0.23. In the published
formulas
([NUREG/CR-5485](https://nrcoe.inl.gov/publicdocs/CCF/NUREGCR-5485_Guidelines%20on%20Modeling%20Common-Cause%20Failures%20in%20PRA.pdf))
two causes that share a member never strike together, and two that do not
may. For three members any two share one, so the formulas are those of
exclusive causes. For four they are neither's: one cause may fail `a` and `b`
while another fails `c` and `d`, but not `b` and `c`.

All of them agree to first order in `Q`, and mostly to the eye:

```python
W = surv.Weibull.from_params([1000, 1.5])          # Q = 0.0311 at t = 100

def vote(names, unit, k, model):
    """Units in parallel, k of them needed, in one group."""
    return NonRepairableRBD([("s", x) for x in names] + [(x, "t") for x in names],
                            {x: unit for x in names}, k={"t": k},
                            ccf_groups=[CCFGroup(list(names), model)])

vote("abc", W, 2, MGL(0.2, 0.3)).ff(100.0)                      # -> 0.010192
vote("abc", W, 2, MGL(0.2, 0.3, shocks="exclusive")).ff(100.0)  # -> 0.010219
```

Where no one cause is likely to fail the system, two that strike together are
much of what does. Then exclusive causes leave it out. For four units of which
any one is enough, each failing with `Q = 0.01`:

| Model | Published formula | Independent | Exclusive |
|---|---|---|---|
| `MGL(0.1, 0.3, 0.3)` | 9.28e-05 | 9.30e-05 | 9.26e-05 |
| `MGL(0.1, 0.1, 0.1)` | 1.150e-05 | 1.162e-05 | 1.123e-05 |
| `MGL(0.1, 0, 0)`, pairs alone | 5.02e-07 | 5.14e-07 | 1.69e-07 |

The probabilities of exclusive causes cannot add up to more than 1. Where
members fail often enough that they would, there is no such group, and its
values are refused, saying so. It takes a large shared part, members that
fail often and a large group: the sum is at most `βQm/2`.

A `BetaFactor`, or an `MGL` group with one shared cause, is the same either
way. By rate (`basis="rate"`, below) the causes always strike independently.

## Rules for groups

- **Symmetric.** Every member must carry an identical model (the standard CCF
  assumption); otherwise the constructor raises `ValueError`.
- **Disjoint.** A node can be in at most one group.
- Members must be component nodes of the RBD: not the input or output node,
  and not a [repeated component](building.md#one-component-in-several-places).
- An `MGL` or `AlphaFactor` model must match its group's size, of up to 16
  members (see [Large groups](#large-groups)). A `BetaFactor` takes any number.

## Time-dependent members

With lifetime models, `Q` is each member's failure probability at the time
asked for:

```python
unit = surv.Weibull.from_params([1000, 2])
pair = NonRepairableRBD(edges, {"p1": unit, "p2": unit})
pair_ccf = NonRepairableRBD(
    edges, {"p1": unit, "p2": unit},
    ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.1))],
)
pair.ff(100)       # -> 9.9e-05
pair_ccf.ff(100)   # -> 0.001075
```

**Keep each member's `Q` small.** By default the models split a failure
*probability*: they are the probabilistic-risk assessment basic-event models,
rare-event models for a mission or a proof-test interval, where each
member's `Q` stays small, not for a whole life. For a `β = 0.3` pair, the
result is within 3.5% of a rate-based treatment at `Q = 0.1`, but from about
`Q = 0.5` it comes out *more* reliable than an independent pair
([Concepts](../concepts.md#common-cause-failures) has the numbers). So the
diagram warns, once for each group, when a member's `Q` passes 0.1:

```python
pair_ccf.sf(1000)   # -> 0.6336   more reliable than the independent pair's 0.6004
# UserWarning: Common-cause group ['p1', 'p2'] (BetaFactor(beta=0.1)): its members'
# probability of failing reaches Q = 0.632 at the times evaluated, beyond the 0.1
# the probability split is meant for. [...] Over a lifetime, split the failure
# rate: BetaFactor(beta=0.1, basis='rate').
```

## Over a lifetime

`basis="rate"` splits each member's failure **rate** instead. The shared
cause is a shock that has not struck by `t` with probability `R(t)^β`, and
each member survives its own causes with `R(t)^(1 − β)`, `R` the members'
reliability:

- every member keeps its own life distribution, whatever it is: its
  reliability is `R(t)^β · R(t)^(1 − β) = R(t)`;
- the model holds over the whole life, so the system's reliability falls
  to 0 as its members' do, and the exact MTTF and the simulations include
  the group;
- while `Q` is small it agrees with the probability split to first order,
  so over a mission or a proof-test interval the two give about the same.
- members that have run for a while, all to one age, are taken at that
  age ([wear-out lives and ages](common-cause-ages.md)).

```python
pair_rate = NonRepairableRBD(
    edges, {"p1": unit, "p2": unit},
    ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.1, basis="rate"))],
)
pair_rate.ff(100)    # -> 0.00108   as the probability split's 0.001075
pair_rate.sf(1000)   # -> 0.5862    below the independent pair's 0.6004
pair_rate.sf(3000)   # -> 0.000247  where the probability split still gives 0.1712
pair_rate.mean()     # -> 1129.5    exact; the independent pair's is 1145.8
pair_rate.mean(method="simulate", seed=0)   # -> 1128.6   the shocks are drawn
pair_rate.bx_life(10)   # -> 581.9
```

`MGL(..., basis="rate")` gives each specific set of members a cause of its
own, which strikes independently of the others with the share of the
members' hazard that the probability split gives its probability (`Q_k / Q`
above). Several causes may have struck by a time, and a member has failed if
any of its causes has, so `decompose` lists the distinct sets the struck
causes fail between them, as before:

```python
q_independent, shocks = MGL(0.1, 0.3, basis="rate").decompose(["a", "b", "c"], np.array([0.01]))
q_independent[0]     # -> 0.0090045   1 − 0.99^0.9, against 0.009 by probability
[(sorted(members), round(float(p[0]), 7)) for members, p in shocks]
# [(['a', 'b'], 0.0003513), (['a', 'c'], 0.0003513), (['b', 'c'], 0.0003513),
#  (['a', 'b', 'c'], 0.0003018)]
```

The simulations draw a rate-split group through its members' quantile
function: in the members' cumulative hazard `H = −log R`, each cause strikes
at an exponential time of rate its share, and a member fails at the first
of its causes to strike. Members whose model has no quantile function (one
that draws its own random numbers) cannot be drawn so, and the simulations
refuse the group; its `sf`, `ff` and `mean` stay exact.

## Importance, sensitivity, uncertainty and allocation

A group's members fail together, so a member's state says something about
the others'. The importance measures condition on it: `R(1_i)` and
`R(0_i)`, the system's reliability given member `i` works and given it has
failed, are summed over the groups' shock outcomes, each weighted by the
member's chance of that state under it. A node outside the groups is held
working and failed, as without them. Birnbaum, improvement potential, RAW,
RRW and criticality follow from them as usual, and Fussell–Vesely sums,
outcome by outcome, the probability that a minimal cut set containing the
node has failed. Each is a sum of products, so a small probability keeps
its precision, and `beta = 0` gives the measures without the group. With a
valve in series with the pumps, the shared cause moves the importance from
the valve to the pumps:

```python
valve_edges = [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"), ("v", "t")]
valve_nodes = {
    "p1": FixedEventProbability.from_params(0.01),
    "p2": FixedEventProbability.from_params(0.01),
    "v": FixedEventProbability.from_params(0.001),
}
group = CCFGroup(["p1", "p2"], BetaFactor(0.1))
with_valve = NonRepairableRBD(valve_edges, valve_nodes, ccf_groups=[group])
with_valve.fussell_vesely()["p1"]          # -> 0.5197   independent: 0.0909
with_valve.fussell_vesely()["v"]           # -> 0.4808   independent: 0.9092
with_valve.risk_achievement_worth()["p1"]  # -> 52.45    independent: 9.99
```

The joint importance of a pair conditions on both states the same way:
`R(1_i, 0_j)` is the system's reliability given member `i` works and `j`
has failed, two members of one group conditioned on their joint state,
and a node outside the groups held. With `p1` failed, `p2` is likelier to
have failed too, so the valve is worth less then, and more of a
complement of each pump; the pumps' pair is as without the group, the
valve alone remaining given their states:

```python
with_valve.joint_importance()[("p1", "v")]    # -> 0.1082   independent: 0.01
with_valve.joint_importance()[("p1", "p2")]   # -> -0.999   independent: -0.999
```

A member held working or broken (`working_nodes`, `broken_nodes`) is
refused, as it is for `sf`.

`parameter_sensitivity` reports a group's parameters once, under the tuple
of its members. They carry one model, so each value is the derivative of
the system reliability as the parameter moves for all of them at once. The
parameters of the group's own model come with them, named `ccf_beta` (and,
for an `MGL` model, `ccf_gamma`, `ccf_delta`, ...; for an `AlphaFactor`
model, `ccf_alpha_2`, `ccf_alpha_3`, ..., `alpha_1` being the remainder):

```python
sensitivity = with_valve.parameter_sensitivity()
sensitivity[("p1", "p2")]["p"]          # -> -0.11606   the pumps' probability of failing
sensitivity[("p1", "p2")]["ccf_beta"]   # -> -0.00981
sensitivity["v"]["p"]                   # -> -0.99892
```

The parameter-uncertainty methods (`sf_uncertainty`, `mean_uncertainty`,
`time_to_reliability_uncertainty`, `bx_life_uncertainty`) work out each
draw with the groups. The members' uncertainty is given together, in one
tuple, and the group's own model can be uncertain too: give the group as a
key, with distributions over its parameters (or a list of models, drawn with
replacement):

```python
import scipy.stats as st

result = with_valve.sf_uncertainty(
    uncertainty={
        ("p1", "p2"): {"p": st.beta(2, 198)},   # about 0.01
        group: {"beta": st.beta(2, 18)},        # about 0.1
    },
    n_draws=10_000,
    seed=1,
)
result.interval(0.9)   # (0.99564, 0.9989); (0.99616, 0.99882) with beta known
```

`mean_uncertainty` refuses a group that splits a probability, as `mean`
does.

In `allocate_redundancy` and `redundancy_front` a copy of a member joins its
group, as it would in the plant: the shared cause fails it too. A
`BetaFactor` group's `beta` holds at any size, so its members can be copied:
active copies of their own model, with any number of them required. An
`MGL` or `AlphaFactor` model's parameters are for its group's size, so
copying its member is refused, as are options and cold spares for a member. The shared cause can
change what is worth buying. With two pumps that fail with probability 0.05
and a valve that fails with 0.002, a third pump is the better buy if the
pumps are independent, and a second valve if a fifth of their failures are
shared:

```python
weak = {
    "p1": FixedEventProbability.from_params(0.05),
    "p2": FixedEventProbability.from_params(0.05),
    "v": FixedEventProbability.from_params(0.002),
}
costs = {"p1": 1.0, "p2": 1.0, "v": 1.0}
NonRepairableRBD(valve_edges, weak).allocate_redundancy(costs, budget=4).units
# {'p1': 1, 'p2': 2, 'v': 1}
NonRepairableRBD(
    valve_edges, weak, ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.2))]
).allocate_redundancy(costs, budget=4).units
# {'p1': 1, 'p2': 1, 'v': 2}
```

`allocate_reliability_redundancy` takes the groups in for the nodes outside
them, and refuses to choose a member's component reliability, which is the
group's.

## What honours a CCF group

| Method | With CCF groups |
|---|---|
| `sf`, `ff`, `reliability`, `unreliability`, and what is derived from them (`df`, `hf`, `Hf`, `cs`, `time_to_reliability`, `bx_life`) | Include the common cause, exactly. A probability split warns once its members' `Q` passes 0.1. |
| `structural_importance` | Unaffected (it does not use probabilities). |
| `mean`, `mean_time_to_failure` (exact by default) | Include a group splitting the rate. Raise `NotImplementedError` for a group splitting a probability: the exact MTTF integrates the reliability over whole lifetimes, where `Q` runs to 1. |
| `random`, `mean(method="simulate")`, `mean_time_to_failure_interval`, `compare`, `unreliability_interval` | Draw a group splitting the rate with its shared shocks. Sample the members of a group splitting a probability **independently**, leaving the common cause out (`unreliability_interval` refuses such a group). |
| The importance measures (Birnbaum, improvement potential, RAW, RRW, criticality, Fussell–Vesely) | Include the groups, exactly: a member conditioned on its state through the shock outcomes, a node outside them held. |
| `parameter_sensitivity` | A group's parameters, and its model's (`ccf_beta`, ...), reported once, under the tuple of its members. |
| `sf_uncertainty`, `time_to_reliability_uncertainty`, `bx_life_uncertainty`, `mean_uncertainty` | Each draw worked out with the groups; the members drawn together, and the group's model too if it is given. `mean_uncertainty` refuses a group splitting a probability, as `mean` does. |
| `allocate_redundancy`, `redundancy_front` | A member's copies join its group: a `BetaFactor` group's, active copies of the member's own model. Copies of an `MGL` or `AlphaFactor` group's member, and options or cold spares for a member, raise `NotImplementedError`. |
| `allocate_reliability_redundancy` | Includes the groups; a member in `uses` raises `NotImplementedError` (its reliability is the group's). |
| The condition-based methods (`sf_given_state`, `remaining_life`, `mean_residual_life`, `importances_given_state`) | Include a group splitting the rate whose members are given one state (alive, at one age): each cause takes its share of the members' hazard from that age. Raise `NotImplementedError` for members in different states, and for a group splitting a probability. See [wear-out lives and ages](common-cause-ages.md), which also draws a shock that fails members of different ages as a node in series. |
| `working_nodes` / `broken_nodes` naming a group member | Raises `NotImplementedError`. |

```python
pair_ccf.mean(method="simulate", seed=0)   # -> 1147.4   the same as without the group
pair.mean(method="simulate", seed=0)       # -> 1147.4
pair.mean()                                # -> 1145.8   exact, without the group
```

Groups are saved with the RBD, their basis with them (and an alpha-factor
model's testing scheme).

### Many groups

Given the outcome of a group's shocks, its members are independent of
everything else, so the exact values condition on a group only within the
smallest module of the diagram that holds its members: groups in separate
modules (a pair of pumps in each of many stages) cost a sum each. Two or more
groups that share a module, as a group of each kind of component across
redundant trains does, would multiply their outcomes. Past 64 combinations,
RePyability counts instead. A group's causes treat its members alike, so all
that matters of the members still to be looked at is how many of them the
causes have struck, and not which. The diagram's members are gone through in
turn, and where two ways of getting there leave the same count and the same
question about the rest, they are one. The values are the same either way:

```python
def trains(kinds, model):
    """Three trains of `kinds` components in series, a group of each kind."""
    units = {f"{i}{j}": surv.Exponential.from_params([1e-3])
             for i in range(kinds) for j in "abc"}
    edges = [(("s" if i == 0 else f"{i - 1}{j}"), f"{i}{j}")
             for i in range(kinds) for j in "abc"]
    edges += [(f"{kinds - 1}{j}", "t") for j in "abc"]
    groups = [CCFGroup([f"{i}{j}" for j in "abc"], model) for i in range(kinds)]
    return NonRepairableRBD(edges, units, ccf_groups=groups)

big = trains(30, MGL(0.1, 0.3))
big.ff(1.0)                             # -> 0.0010049   30 groups across 3 trains
```

Each group's three members share a module with the other groups' (the
trains run through every stage), so conditioning on every combination
would take `5 ** 30` outcomes.

The redundancy allocations take every combination of the groups' outcomes, as
yet.

### Large groups

An `MGL` or `AlphaFactor` group has a cause for each set of two or more of its
members: 1,013 of them for ten members and 65,519 for sixteen. Counting the
members struck, a group of sixteen takes some thousandths of a second at each
time. Sixteen is the limit, the largest group that the generic estimates of
these parameters for nuclear plants cover (Idaho National Laboratory's
[INL/EXT-21-43723](https://nrcoe.inl.gov/publicdocs/CCF/INL-EXT-21-43723.pdf),
for groups of 2 to 16), and a larger one is refused when the diagram is built. A
`BetaFactor` has one shared cause whatever the group's size, and no limit:

```python
many = [f"c{i}" for i in range(12)]
twelve = NonRepairableRBD(
    [("s", c) for c in many] + [(c, "t") for c in many],
    {c: surv.Exponential.from_params([1e-4]) for c in many},
    k={"t": 3},
    ccf_groups=[CCFGroup(many, MGL(0.1, *[0.3] * 10))],
)
twelve.ff(100.0)                        # -> 8.3167e-08
```

Large groups that share a module are counted together, which takes longer the
more of them run through the same members: three groups of sixteen across the
same lines take some hundredths of a second at each time, and four some tenths
(their importance measures about a hundred times as long). Where that would
keep more than eight million values for each time, the groups are conditioned
on together instead, if they have up to about a million combinations of their
outcomes between them. Past that the analyses that need the groups are refused,
naming them, and `analysis_routes()` says so beforehand. To try harder, raise
`repyability.rbd._ccf_counted.MOST_VALUES`.

The [capacity distribution](capacity.md) counts the members too, beside the
capacity that gets through: three groups of sixteen across the same lines take
some tenths of a second. It is refused where more than eight million numbers
would say how many of each group are working, as for four such groups
(`repyability.rbd.capacity.MOST_NUMBERS`).

A [`Shocks`](common-cause-ages.md#shocks) group has up to ten members. Each of its causes is a component
of the diagram, 1,023 of them for ten members, which the importance measures
name, and the diagram is worked out with them.

A [`FaultTree`](fault-trees.md#common-causes) takes the same groups over its
basic events, with the same exact top event probability and importance
measures, and its conversions to and from a diagram keep them.

## Repairable systems

A [`RepairableRBD`][repyability.RepairableRBD] takes `ccf_groups` too. A
repairable component's failures are a rate, so a group's model always splits
the rate (whatever its `basis`): each cause, a member's own or a shared one,
strikes at its share of the failure rate and fails the members it names that
are up, at once. Each member on its own still fails at its rate, so
`node_availability` is as without the group; what changes is which members
are down together. With two pumps, each down a tenth of the time, a fifth of
their failures shared:

```python
from repyability import RepairableRBD

pump = {
    "reliability": surv.Exponential.from_params([0.01]),
    "repairability": surv.Exponential.from_params([0.1]),
}
independent = RepairableRBD(edges, {"p1": pump, "p2": pump})
shared = RepairableRBD(
    edges,
    {"p1": pump, "p2": pump},
    ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.2))],
)
independent.mean_unavailability()   # -> 0.008264   (1/11)^2
shared.mean_unavailability()        # -> 0.01585
```

The long-run values are exact: a group's members form a Markov chain of
how many of them are down, its long-run distribution found without
subtraction, so a small probability keeps its precision. (Members that are not
alike, as those of a `Shocks` group with rates of their own or those tested at
different times, are told apart: how many of each kind of them are down.) The
members need
exponential lives, and either revealed failures, with exponential repairs, as
here, or repairs of any kind (whose states say how far each has gone too, so a
few members: [how many](repairable.md#how-many-components-that-wear)), or
hidden failures found by tests (with one coverage for the group),
at offsets of their own if they are staggered, whose tests and repairs take
no time, a fixed time or an exponential one (#220), or any other length a
surpyval model gives (#106); see [the PFDavg of a
safety function](system-maintenance.md#common-cause-staggered-tests-and-test-coverage).
A test or repair of a fixed or exponential length is followed exactly. One
of another length (a Weibull repair, a lognormal test) ends at a rate that
changes with the time since the member's test, so the chain follows it on
short pieces of that time, each at constant rates chosen so that the
member's chance of still being in its test, or its repair, is exact at the
pieces' ends; the pieces are halved until a constant rate follows it within
each. The test and repair must be over by the member's next test
(but for a chance below 1e-12): one that can run longer is refused, and the
simulation takes it.
`mean_availability`, `mean_unavailability`, `system_failure_frequency`,
MTBF, MUT and MDT, the cost rate, `capacity_distribution`, and the interval
choices built on them take the groups in. So do the importance measures:
a member's are conditioned on its state at each time, as its state says
something of its group's, then averaged over the times as every node's
are. With `beta = 0` they are the measures without the group:

```python
shared.birnbaum_importance()["p1"]       # -> 0.1743   P(p2 down | p1 down)
independent.birnbaum_importance()["p1"]  # -> 0.0909
```

Given which of its members are down, a group is independent of everything
else, so, as for a non-repairable diagram, each group is taken only
within the smallest module of the diagram holding its members (#218): ten,
or fifty, pairs of tested units in series, each pair a group, cost a sum,
not a product, and take a fraction of a second. A module whose groups have up
to 64 combinations of their members' states between them is conditioned on
each. Past that the members are counted as the module is worked out, as [an
unrepaired diagram's](#large-groups) are, so large groups of alike members are
quick (one of 16 takes some hundredths of a second, or some seconds where its
tests or repairs of hidden failures take time):

```python
channels = [f"c{i}" for i in range(16)]
sixteen = RepairableRBD(
    [("s", c) for c in channels] + [(c, "t") for c in channels],
    {c: pump for c in channels},
    k={"t": 8},
    ccf_groups=[CCFGroup(channels, MGL(0.1, *[0.5] * 14))],
)
sixteen.mean_unavailability()           # -> 9.4732e-05
```

Members told apart are more work: those of a group have up to 20,000 states
between them, which is fourteen members each up or down, and the groups of a
module up to about 33 million (combinations of their members' states, times the
long-run grid's times). Past either the exact values refuse, saying so, before
working anything out: simulate such a system with `availability()` or
`cost()`. The redundancy allocations still take every combination of every
group's states at once, and refuse, before building them, where those would take
too much memory.

With limited repair crews a shared failure's members queue for a crew with
the other components, which the groups' own chains do not follow: the
[crews' Markov chain](repairable.md#repair-crews) takes the groups in
instead. A shared cause strikes at its rate and fails the members it names
that are up, and they join the queue one after another in the diagram's
order (the order of the nodes in `components`, whatever order the group
names them in), as the simulation takes [failures at one
instant](simulation.md#events-at-one-instant), so the first in the diagram
is repaired first when a crew is free; give `priority` to change that. The
long-run values, the importance measures and the values over time then
come from that chain, as without groups, for causes that strike any
number of members. Members repaired instantly or found by tests refuse;
the simulations take them.

Over time, each group's chain is followed from every member up at 0 (by
uniformization, or through the members' tests, after whose first periods it
repeats its long run), or from the members' states, and each group is
conditioned on within its module at each time, as in the long run. `point_availability`,
`mission_availability`, `expected_failures`, `failure_frequency`,
`expected_events`, `expected_cost`, `point_capacity` and `mission_capacity`
take the groups in, and settle into the long-run values. A member's own
events and downtime are those of a unit alone that fails at the member's
whole rate (its life's, and in a `Shocks` group its shocks' as well), from
its own state; the system's failures count each cause that takes it down, a
shared one several members at once:

```python
shared.point_availability(10.0)       # -> 0.98891   independent: 0.99632
shared.mission_availability(1000.0)   # -> 0.98429   settling to 0.98415
shared.expected_failures(1000.0)      # -> 3.158     independent: 1.639
```

The simulations (`availability`, `cost`, `compare`, `simulate_timelines`,
event stepping and `spares_demand(method="simulate")`) draw each group's
causes: each strikes as a Poisson process at its share of the members'
failure rate, and fails the members it names that are up, at once. A test
that can miss a failure tosses one coin for all the failures a cause makes.
They run in Python (the compiled engine does not draw the causes, as yet),
and they take in what the chains cannot: tests and repairs that can run
into the next test, and revealed failures' repairs of any distribution:

```python
run = shared.availability(1000.0, mc_samples=2000, seed=0)
run.system_uptime / (2000 * 1000.0)          # -> 0.9845   simulated
run.mean_availability_interval().estimate    # -> 0.98429  exact, as the chains give it
```

The parameter-uncertainty methods (`mean_availability_uncertainty` and the
rest; see [Repairable
systems](repairable.md#uncertain-component-models)) rebuild the diagram
with each draw's models, the groups included: a group's members are drawn
together, in one tuple, and the group's own model is an input of its own,
keyed by the group. A beta known only roughly, here to a Beta(4, 16)
distribution about 0.2, widens the availability's interval:

```python
import scipy.stats as st

group = shared.ccf_groups[0]
drawn = shared.mean_availability_uncertainty(
    {group: {"beta": st.beta(4, 16)}}, n_draws=1000, seed=0
)
drawn.interval(0.9)   # (0.9783, 0.9886)
```

In `allocate_redundancy` a member's copies join its group, as for a
non-repairable diagram: a `BetaFactor` group's, each copy alike in every way,
struck by the shared cause too, and tested with its member when its failures
are hidden. Copies of an `MGL` or `AlphaFactor` group's member, or of a
train holding one, are refused. Each design is scored exactly by its groups' chains, which count
how many of a member's copies are down rather than telling them apart, so a
design with many copies is quick to score. The copies are repaired at once
(the allocations assume as many repair crews as jobs), so a shared failure
ends with the first copy repaired, and a shared cause can make more pumps
worth buying, not fewer:

```python
costed = {
    "p1": {**pump, "acquisition_cost": 10000.0},
    "p2": {**pump, "acquisition_cost": 10000.0},
    "v": {
        "reliability": surv.Exponential.from_params([0.001]),
        "repairability": surv.Exponential.from_params([0.5]),
        "acquisition_cost": 3000.0,
    },
}
plant = RepairableRBD(valve_edges, costed, downtime_cost_rate=100.0)
plant.allocate_redundancy(87600.0, nodes=["p1", "v"]).units
# {'p1': 2, 'v': 2}
plant_shared = RepairableRBD(
    valve_edges,
    costed,
    ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.2))],
    downtime_cost_rate=100.0,
)
plant_shared.allocate_redundancy(87600.0, nodes=["p1", "v"]).units
# {'p1': 3, 'v': 2}
```

`availability_allocation` and `mttf_mttr_allocation` keep the members'
availability, as their MTTF and MTTR are their group's, and allocate the
other components', the system scored over the groups' joint states. The
members then bound what the others can bring: with the valve never down, the
shared failures hold the plant to 0.98415, and a higher target is refused:

```python
plant_shared.availability_allocation(0.983).mttf["v"]   # -> 1704.4   the valve's MTTF, at its 2 h repairs
```

### From the members' current states

The values over time, and the simulations, start from the members' states
(`state=`, a `NodeState` each, see [condition-based
evaluation](condition-based.md)), which says what the member is doing. The
members' lives are exponential, so an `age` says nothing of how soon one
fails, only since when it has been there for a shared cause to strike:

- a member up whose failures are revealed is up now, and needs no age;
- a member up whose failures are hidden needs both of its times:
  `NodeState(age=12000, since_scheduled=4000)`. It was last known to be up
  when it was last tested and found working (`since_scheduled` ago, which
  also places its test calendar) or put into service (`age` ago), whichever is
  later. A state with one of the two and not the other is refused, as there is
  no telling how long the member has been out of sight.
  It may have failed since, unseen: by its own cause, or by a shared cause,
  which would have struck the other members up then too;
- a member down (`alive=False`) is in a repair under way for `down_for`. If
  its failures are hidden, the last test due before the repair found it
  failed (or, where the repair began longer after that than a test takes,
  something else did, as the repair began), and the test before had found it
  working;
- a member called on now that may not start (`start_probability`) is up,
  as above, with that chance, and otherwise in a repair just begun. Each
  member starts or fails to start on its own: the group's causes are of
  failures in service, not of failures to start, so one that does not start
  says nothing of the others;
- `state="stationary"` starts every member in the group's long run, whose
  values over time then repeat the long run's every period. A group's
  members are in their long run together or not at all.

What the tests found of one member says how likely the others are to have
failed too. One found failed may have been struck by a cause that struck
them as well. One that has worked all along (up when last tested, and in
service since `age` ago) was struck by none, so no cause that it shares
failed another before that test. The chain starts from every member up at the
earliest time that one was last known to be, follows the causes to 0, and
keeps, at each test, what agrees with its finding.

Two trip channels tested every year, one tested today and found failed, the
other last tested eleven months ago, with a tenth of the failures shared:

```python
from repyability import NodeState

trip = {
    "reliability": surv.Exponential.from_params([2e-6]),
    "repairability": surv.Exponential.from_params([1 / 24]),
    "inspection": {"interval": 8760.0},
}
trips = RepairableRBD(
    [("s", "x"), ("s", "y"), ("x", "t"), ("y", "t")],
    {"x": trip, "y": trip},
    ccf_groups=[CCFGroup(["x", "y"], BetaFactor(0.1))],
)
found = {
    "x": NodeState(alive=False),
    "y": NodeState(age=30000.0, since_scheduled=8000.0),
}
trips.point_unavailability(0.0, state=found)   # -> 0.10582   both are failed
```

With no shared cause the chance that `y` has failed would be 1.6%, and had
`x` been found working instead, 1.4%. Two things a state does not say, so
the values do not know them. A member found failed and already back in
service is up at its `age`: nothing says that the unit before it had failed, and so that the
others may have with it. Test them, or work out how likely it is from a
[fault tree](fault-trees.md)'s `conditional_probabilities`. And a member
whose failures are hidden and repaired in no time cannot be given as down.

The simulations start from the same chances: a member's own cause's life is
drawn from when it was last known up, and one draw a group says which of the
members its shared causes have struck since. With two pumps of the example
above, one in a repair that has run four hours:

```python
shared.point_availability(10.0, state={"p1": NodeState(alive=False, down_for=4.0)})
# -> 0.97262   p1 in a repair at 0
shared.point_availability(10.0, state="stationary")   # -> 0.98415   the long run's
```

What the groups' chains need (exponential lives, and revealed failures, or
tests and repairs over by the next test) holds for
the exact and numerical values; the simulations need exponential lives
alone. A member held working or broken, a member with a life of its own (a
`level` or `model` in its state), a member maintained on a schedule,
repaired imperfectly or in a maintenance group, and with limited repair
crews a member repaired instantly or found by tests, are refused, with
the reason; `analysis_routes()` says which. (With limited
repair crews a member may be held: it is struck no more, and the causes it
shares still strike the others.)

### Shocks at a rate of their own

The models above split the members' own failure rate, so their members
must have exponential lives. [`Shocks(rate, p, lethal_rate)`][repyability.Shocks]
adds failures instead: shocks come at `rate`, whatever the members' ages,
and each fails each member with probability `p` (`lethal_rate` adds shocks
that fail every member), while each member keeps its own life, of any kind,
for its other failures. The members need not be alike. A strike fails the
members it names that are up, in the diagram's order; each is then repaired
on its own, and a tested member's failure waits, unseen, for its test (with
a test that can miss, one coin for all the failures of a strike). A member
that is down when a shock comes is not struck.

For members with exponential lives, tested or repaired, a `RepairableRBD`
works such a group out exactly, as it does the groups above: each member
fails, while it is up, at its own rate and at the rate of every shock that
can fail it, and the shocks that fail several members at once are the
group's shared causes, each at its own rate. The members may have rates,
repairs and tests of their own. The long run, importance, the values over
time, each member's own availability and its spares are then exact (with
repair crews too, through their chain):

```python
from repyability import Shocks

pumps = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    {
        "a": {
            "reliability": surv.Exponential.from_params([1e-3]),
            "repairability": surv.Exponential.from_params([0.1]),
        },
        "b": {
            "reliability": surv.Exponential.from_params([2e-3]),
            "repairability": surv.Exponential.from_params([0.05]),
        },
    },
    ccf_groups=[CCFGroup(["a", "b"], Shocks(rate=1e-3, p=0.5))],
)
pumps.analysis_routes()["mean_availability"].route   # 'exact'
pumps.mean_availability()     # 0.997771
pumps.node_availability()     # {'a': 0.98522, 'b': 0.95238}
```

Pump `a` alone is up `0.1 / (0.1 + 0.001 + 0.0005)` of the time: its own
failures at 0.001 an hour and the shocks that fail it, at `1e-3 * 0.5`.

For members of other lives and repairs, a `RepairableRBD` follows how far
each has gone beside the group's states, and the same values are numerical,
for a few members ([how many](repairable.md#how-many-components-that-wear)):

```python
worn = {
    "reliability": surv.Weibull.from_params([300, 2.0]),
    "repairability": surv.Exponential.from_params([0.1]),
}
struck = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    {"a": dict(worn), "b": dict(worn)},
    ccf_groups=[CCFGroup(["a", "b"], Shocks(rate=1e-3, p=0.5))],
)
struck.analysis_routes()["mean_availability"].route    # 'numerical'
struck.mean_availability()    # 0.997371
struck.node_availability()    # {'a': 0.96075, 'b': 0.96075}
```

Members of such lives that are tested or maintained are simulated
(`availability`, `cost`), in Python, and so are more members than it has room
for.

For exponential members the shocks are the rate-split groups above, strike
for strike: own failures at `2^-10` with lethal shocks at `2^-10` are a
`BetaFactor(0.5)` pair of rate `2^-9`, so its exact values are the pair's
and a seeded run of one is the other's. A member of a `Shocks` group may
be tested or repaired, maintained on a schedule, repaired imperfectly, or
in a maintenance group (simulated: a strike fails it before its own
failure or task, and an imperfect repair then takes its virtual age on by
the time it ran), and started from a state: a tested member last found
working may have been failed, unseen, by a shock since its test, which the
simulation draws (and, for exponential members, the chain starts from).
Without repairs, the same model is exact for members of any lives: see
[wear-out lives and ages](common-cause-ages.md).

Common-cause groups can also be added to a diagram in the browser in
[Reliafy](https://reliafy.com/guides/common-cause-group).
