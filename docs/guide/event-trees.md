# Event trees: from an initiating event to each outcome

An event tree follows an **initiating event** (a loss of cooling, an
overpressure, a release) through the barriers that should stop it. Each
**heading** asks whether one barrier works on the demand: a safety
function, a protection layer, an operator's action. A **sequence** is one
path through the headings, each succeeding, failing or not asked, and an
**outcome** gathers the sequences that end alike. The frequency of an
outcome is the initiator's frequency times the probability of its
sequences (NASA's *Probabilistic Risk Assessment Procedures Guide*;
IEC 62502; LOPA, IEC 61511-3 Annex F).

[`EventTree`][repyability.EventTree] takes each heading as a
[`FaultTree`][repyability.FaultTree] (its top event, the barrier failing)
or as a probability (an independent protection layer), and works out
every sequence **exactly, where the barriers share basic events**.

## Why shared events matter

Barriers often need the same support: one power supply, one instrument
air header, one operator. Then a barrier failing says something about the
next one, and a sequence's probability is not the product of its
branches'. Each sequence here is written as one fault tree: its top is
the AND of each failed heading's top event and the NOT of each heading it
succeeds, over the headings' gates and their events, an event of one name
being one event in every heading. The tree with NOT gates is evaluated by
its decision diagram (see
[NOT gates](fault-trees.md#not-gates-non-coherent-trees)), so nothing is
approximated, and the sequences' frequencies sum to the initiator's.

## A loss of cooling

A loss of cooling occurs 0.1 times a year. It must be detected (an
operator, missing it with probability 0.01), then injection and later
recirculation must work. Each pump needs the one power supply:

```python
from repyability import EventTree, FaultTree

injection = FaultTree(
    {"no injection": ("or", ["pump A", "power"])},
    {"pump A": 0.05, "power": 0.01},
)
recirculation = FaultTree(
    {"no recirculation": ("or", ["pump B", "power"])},
    {"pump B": 0.1, "power": 0.01},
)
tree = EventTree(
    0.1,
    [
        ("detection", 0.01),
        ("injection", injection),
        ("recirculation", recirculation),
    ],
)
tree.shared_events            # -> frozenset({'power'})
```

By default every combination of the headings is a sequence of its own,
every heading succeeding first. The sequence in which detection works and
both pumping stages are lost:

```python
exact = tree.sequence_frequencies()
naive = tree.sequence_frequencies(approximation="independent")
path = ("success", "failure", "failure")
exact.frequencies[path]   # -> 1.480050e-03 a year
naive.frequencies[path]   # -> 6.420645e-04
```

By hand: injection and recirculation both fail when the power fails, or
when it does not and both pumps fail, so the sequence's frequency is
`0.1 × 0.99 × (0.01 + 0.99 × 0.05 × 0.1) = 1.480050e-3`. The product of
the branches, `0.1 × 0.99 × 0.0595 × 0.109 = 6.420645e-4`, counts the
power failure twice as independent and is 57% too low.

| Sequence (detection, injection, recirculation) | Exact, a year | Product of the branches |
|---|---|---|
| success, success, success | 8.379855e-02 | 8.296056e-02 |
| success, success, failure | 9.310950e-03 | 1.014894e-02 |
| success, failure, success | 4.410450e-03 | 5.248436e-03 |
| success, failure, failure | 1.480050e-03 | 6.420645e-04 |
| failure, success, success | 8.464500e-04 | 8.379855e-04 |
| failure, success, failure | 9.405000e-05 | 1.025145e-04 |
| failure, failure, success | 4.455000e-05 | 5.301450e-05 |
| failure, failure, failure | 1.495000e-05 | 6.485500e-06 |

The exact column sums to 0.1; the product's does too here, but only
because a heading's success and failure are each other's complement: each
sequence on its own is wrong, by up to a factor of 2.3.

## Paths, outcomes and headings not asked

Give the paths as `{path: outcome}`, each path a tuple with an entry per
heading: `"success"`, `"failure"`, or None where the path does not ask
the heading (once detection fails, nothing else is tried). The paths must
cover every combination exactly once; a gap or an overlap is refused,
naming a combination on none or on both.

```python
tree = EventTree(
    0.1,
    [("detection", 0.01), ("injection", injection),
     ("recirculation", recirculation)],
    {
        ("success", "success", "success"): "ok",
        ("success", "success", "failure"): "core damage",
        ("success", "failure", None): "core damage",
        ("failure", None, None): "core damage",
    },
)
outcomes = tree.outcome_frequencies()
outcomes.frequencies      # -> {'ok': 0.08379855, 'core damage': 0.01620145}
outcomes.sequences["core damage"]   # the three paths that end there
```

`sequence_probabilities` gives each path's probability given the
initiator, `sequence_frequencies` its frequency, and
`outcome_frequencies` the sums by outcome. Each takes `t` where an event
is a lifetime model (its probability of having failed by `t`) or a
repaired component (its probability of being down at `t`, its tree's
point unavailability).

## LOPA: protection layers alone

A layer of protection analysis is the simplest event tree: every heading a
probability of failing on demand, each layer asked only where the ones
before it failed.

```python
lopa = EventTree(
    0.2,                                   # overpressures a year
    [("alarm", 0.1), ("relief", 0.01), ("dike", 0.05)],
    {
        ("success", None, None): "safe",
        ("failure", "success", None): "safe",
        ("failure", "failure", "success"): "contained",
        ("failure", "failure", "failure"): "release",
    },
)
lopa.outcome_frequencies().frequencies["release"]   # -> 1e-05 a year
```

A heading given as a probability stands as a basic event named for the
heading, so it can be asked for its importance as any other event.

LOPA then sets this mitigated frequency against the one that can be
tolerated. Where it is too high, the tolerable frequency over the
mitigated one is the most a further safety function may fail on demand, and
[`sil_band`][repyability.sil_band] says which safety integrity level that
is. If a release may be tolerated once in two million years:

```python
from repyability import sil_band

mitigated = lopa.outcome_frequencies().frequencies["release"]
allowed = 5e-7 / mitigated           # -> 0.05
sil_band(allowed, "low_demand").sil  # 1
```

## The initiator as a fault tree

The initiator can be a fault tree of repaired events, whose long-run
frequency of its top event
([`system_failure_frequency`][repyability.FaultTree.system_failure_frequency])
is the initiator's. Its events are taken apart from the headings': the
headings are probabilities on demand, given that the initiator has
occurred.

## Reconciling with other tools

Many tools quantify a sequence from its failed headings alone, as the
probability that they fail together, and drop the successes (about 1 when
failures are rare). `approximation="rare_event"` gives that value, so a
result can be set beside such a tool's. It overstates each sequence, and
the sequences then sum to more than the initiator (here 0.01785 of core
damage a year for the exact 0.01620). `approximation="independent"` gives
the product of the branches. Both return the same result types, with the
approximation named in them.

`sequence_tree(path)` returns a sequence's fault tree itself, whose
[`prime_implicants`][repyability.FaultTree.prime_implicants] are the
sequence's smallest combinations of events occurring and not occurring
(its cut sets, with the successes it needs).

## What the outcomes cost

Give each outcome its consequence, a number 0 or more (fatalities, money,
tonnes released), and the frequencies add up to a risk. An outcome left out
costs nothing. A gas release, once in 100 years, may catch fire at once, or
drift and explode, with people near or not:

```python
release = EventTree(
    0.01,
    [("no jet fire", 0.1), ("no explosion", 0.3), ("area clear", 0.24)],
    {
        ("success", "success", None): "dispersed",
        ("success", "failure", "success"): "explosion",
        ("success", "failure", "failure"): "explosion among people",
        ("failure", None, None): "jet fire",
    },
    consequences={"jet fire": 1, "explosion among people": 8},
)
risk = release.expected_consequence()
risk.total                               # -> 0.006184 fatalities a year
risk.contributions["jet fire"]           # -> 0.001
risk.shares["explosion among people"]    # -> 0.8383
```

By hand: a jet fire comes `0.01 × 0.1 = 0.001` times a year and an
explosion among people `0.01 × 0.9 × 0.3 × 0.24 = 0.000648` times, so the
expected fatalities are `0.001 × 1 + 0.000648 × 8 = 0.006184` a year.

One total cannot tell a death every few years from a disaster every few
centuries. `exceedance_frequencies` keeps them apart: the frequency of a
consequence of N or more against N, the numbers of an **F-N curve**, ready
to draw or to set against a criterion.

```python
curve = release.exceedance_frequencies()
curve.levels        # -> (1, 8)
curve.frequencies   # -> (0.001648, 0.000648) a year
curve.outcomes      # [['jet fire'], ['explosion among people']]
curve.at(5)         # -> 0.000648  five or more
```

The curve is flat between one level and the next, and the area under it is
the expected consequence. Outcomes with several consequences have them by
name, `{"jet fire": {"fatalities": 1, "cost": 2e6}, ...}`, and both methods
take the one wanted as `of="cost"`. Both are exact, as the frequencies are.

## Importance: which event matters

Each measure takes an outcome (or one path, for that sequence alone) and,
where an event depends on time, `t`. With `F` the outcome's frequency:

- `birnbaum_importance` is `F` given that the event occurred less `F`
  given that it did not: the rate at which `F` rises with the event's
  probability.
- `improvement_potential` is how far `F` would fall if the event never
  occurred, and `risk_reduction_worth` how many times smaller `F` would
  be.
- `risk_achievement_worth` is how many times larger `F` would be if the
  event had occurred for certain.
- `fussell_vesely` is the share of `F` the event's occurring takes part
  in, `(F − F given the event did not occur) / F`, the form PSA codes
  report as `1 − 1/RRW`. `F` moves in a straight line with an event's
  probability, so `criticality_importance` is the same number.

All are exact, on each of the outcome's sequences' trees conditioned on
the event. An event that a success branch needs not to occur can lower an
outcome, so an importance can be negative and a worth below 1.
`importances` gives them all in one table.

```python
tree.fussell_vesely("core damage")
# -> {'pump A': 0.2722, 'power': 0.05225, 'pump B': 0.5747,
#     'detection': 0.05225}
rows = tree.importances("core damage").rows()   # a dict per event
rows[2]["component"]                 # 'pump B'
rows[2]["risk_reduction_worth"]      # -> 2.351
rows[2]["risk_achievement_worth"]    # -> 6.172
```

## What moves an outcome

`parameter_sensitivity(outcome, t)` gives the slope of the outcome's
frequency in every number the tree is made of: each parameter of each
event's model (`p` for a probability), and the initiating event's
`frequency`, under `None`. A slope that does not exist is NaN, with a
warning: one in a test interval, at the very time of a test ([how a slope is
taken](greeks.md#how-a-slope-is-taken)). These numbers
are the tree's *levers*: `levers()` lists them with their values and ranges,
and `with_levers` builds the tree with some of them moved, a shared event in
every heading that has it.

`tornado(outcome, t)` puts them on one footing: the frequency with each
lever at its low and at its high, a tenth of its value either way or a
range given, the widest swing first. Here the initiating event is known to
a factor of 2 and the power supply's probability to a factor of 3:

```python
spread = tree.tornado(
    "core damage",
    ranges={
        (None, "frequency"): (0.05, 0.2),
        ("power", "p"): (0.01 / 3, 0.03),
    },
)
[row.key for row in spread.rows]
# [None, 'power', 'pump B', 'pump A', 'detection']
widest = spread.rows[0]
widest.value_low, widest.value_high      # -> (0.00810, 0.03240)
```

`compare` sets one design against another: the exact difference of an
outcome's frequency, this tree's less the other's.

```python
better = tree.with_levers({("pump B", "p"): 0.05})
better.compare(tree, "core damage").estimate   # -> -0.004655 a year
```

## How sure the frequencies are

The numbers an event tree is made of are seldom known well.
`outcome_frequencies_uncertainty` draws plausible values of them and works
the tree out exactly for each draw, so each outcome's frequency comes with
a band; `sequence_frequencies_uncertainty` does the same for each path.
They take the `uncertainty` argument of a fault tree's
[`sf_uncertainty`][repyability.FaultTree.sf_uncertainty]: distributions of
an event's parameters (a probability's is `p`), `"fit"` for an event whose
model was fitted to data, or a list of models. The initiating event is
`None`, and its parameter `frequency`.

Say the loss of cooling was seen 4 times in 40 years, pump B failed 10
times in 100 demands, and the power supply's probability of failing is
known to within a factor of 3 either way:

```python
import scipy.stats as st

spread = tree.outcome_frequencies_uncertainty(
    uncertainty={
        None: {"frequency": st.gamma(4, scale=1 / 40)},
        "pump B": {"p": st.beta(10, 90)},
        "power": {"p": st.loguniform(0.01 / 3, 0.03)},
    },
    n_draws=10_000,
    seed=1,
)
damage = spread.frequencies["core damage"]
damage.nominal         # -> 0.01620  the tree's own numbers
damage.interval(0.9)   # -> (0.0052, 0.0325)
```

Each result is an [`UncertaintyResult`][repyability.UncertaintyResult],
its `samples` one frequency a draw. A draw gives an event one value in
every heading that has it, so here a poor power supply takes out both
pumping stages at once, as it does in the tree. The samples of different
outcomes go together, draw by draw, so they can be compared or added up.
Where the outcomes have consequences, `expected_consequence_uncertainty`
takes the same arguments (and `of`) and gives the total risk, and each
outcome's part and share of it, as such results; the consequences themselves
are taken as given.

A repaired event's uncertainty is given by role (`{"reliability": ...,
"repairability": ...}`), as a
[diagram's component's](repairable.md#uncertain-component-models) is.

The tree can carry its numbers' uncertainty, as
[a fault tree does](fault-trees.md#error-factors-how-sure-the-numbers-are):
each heading's fault tree its events', and the event tree the rest. Then the
methods draw it when they are given none, beside every event fitted by
surpyval. With the power supply's error factor in the injection tree:

```python
from repyability import error_factor

known = EventTree(
    0.1,
    [
        ("detection", 0.01),
        ("injection", FaultTree(
            {"no injection": ("or", ["pump A", "power"])},
            {"pump A": 0.05, "power": 0.01},
            uncertainty={"power": {"p": error_factor(3, mean=0.01)}},
        )),
        ("recirculation", recirculation),
    ],
    uncertainty={None: {"frequency": st.gamma(4, scale=1 / 40)}},
)
spread = known.sequence_frequencies_uncertainty(
    n_draws=2**12, seed=1, sampling="sobol"
)
lost = spread.frequencies["success", "failure", "failure"]
lost.nominal, lost.mean   # -> (0.001480, 0.001480)
lost.interval(0.9)        # -> (0.000387, 0.00350)
```

- **An event of several headings is drawn once**, for all of them, whichever
  heading's tree carries its uncertainty. Two that carry different ones are
  refused, naming the event, unless the event tree is given one for it, which
  stands in place of theirs.
- **An initiator that is a fault tree** is drawn through its own events,
  apart from the headings'.
- `with_levers` keeps what is carried but for the events it moves. A saved tree
  and an Open-PSA file keep it too, where its distributions are surpyval's: for
  the frequency here, `surv.Gamma.from_params([4, 40])` in place of SciPy's.

## Saving, and other tools' files

`to_dict` and `to_json` save an event tree with its headings' fault
trees, and `from_dict` and `from_json` load it (see
[Saving](saving.md)).

`to_open_psa()` writes it as an Open-PSA Model Exchange Format (MEF)
document, the XML that PRA tools read. Each heading is a functional event,
its fault tree written as
[a fault tree's](fault-trees.md#exporting-to-open-psa) is; each fork
collects the heading's top event on its failure path and the NOT of it on
its success path; and the outcomes are the document's sequences, each
keeping its consequence as an attribute. The initiating event is written
as a parameter, its frequency, whether it was given as a number or worked
out from a fault tree. The uncertainty the tree and its headings' trees
carry is written as random deviates, the frequency's among them, and read
back. `EventTree.from_open_psa(source)` reads a document, from its text, a
path or a file:

```python
again = EventTree.from_open_psa(tree.to_open_psa())
again.outcome_frequencies().frequencies   # -> {'ok': 0.08379855, 'core damage': 0.01620145}
sorted(again.shared_events)               # ['power']
```

It reads other tools' event trees where each fork has two paths, one the
complement of the other: a formula (`collect-formula`) and its `<not>`,
over the document's fault trees, or two factors (`collect-expression`)
that add up to 1. Branches used in several places and sequences that go on
to another event tree are followed. What a functional event asks may
depend on the path, as an operator's chance of acting depends on whether
the alarm sounded: each thing asked is then a heading of its own,
`"operator"`, `"operator/2"`, ..., asked on its own paths. Where the
document gives the initiating event no frequency, give it, as
`initiator=0.1`.

Everything else is refused by its element's name, saying what to do:

- A fork whose success path collects nothing, as some tools write it. Its
  sequences overlap, so their frequencies are too high: collect the
  `<not>` of the failure's formula there.
- A fork of more than two paths: write it as forks of two.
- The instructions that change a fault tree along a path
  (`set-house-event` and the like): define the changed tree as gates of
  its own, and collect those on that path. So are `if`, `block` and
  `rule`.
- Groups of initiating events or of consequences, alignments,
  substitutions, and what [a fault tree's
  reader](fault-trees.md#reading-open-psa) does not take.

## What an event tree refuses

- A heading tree with dynamic gates (PAND, SPARE, SEQ), as a NOT over an
  order of failures has no agreed meaning: give its top event probability
  as the heading, if it shares no event.
- A heading tree with common-cause groups: write each shared cause as a
  basic event of its own under the members it fails.
- An event with different models in two headings, named: an event of one
  name is one event.
- An FDEP gate that forces an event another heading has.

Drawing the tree (or a bow-tie) is left to the application that shows it.
