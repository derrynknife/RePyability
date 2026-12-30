# Accuracy

RePyability holds its numbers to one written standard. It says how close a
result is to the right answer, for which problems, and how that is checked.
Every release is checked against it in the same way, and so is every report
of a wrong number.

In short: give RePyability a model within [the range](#the-range), and any
number it works out, rather than simulates, without a warning is within 0.1%
of the right answer for that model. One that is not is a fault, and will be
fixed.

## The promise

For a problem in the [range](#the-range) below, a result that RePyability
works out (its [route](guide/saving.md#what-is-exact-and-what-is-simulated) is
*exact* or *numerical*) is **within 0.1% of the right answer**. Where it
cannot be, RePyability tells you: it refuses, and says what to use instead, or
it gives the number with a warning. A number that comes with a warning is
outside the promise, so read the warning before you use it. Where the warning
says how far off the number may be, that is held to as well: the number is
never more than ten times as far off as it says.

The right answer is the one for the model you gave: those lives, repairs and
costs, laid out like that. The standard says nothing about how well they
describe your equipment. A life fitted to five failures can be wrong by half,
and whatever is worked out from it is then as wrong, however exactly it is
worked out.

A *simulated* result is an estimate, and most come with their standard error.
(A few methods work most models out and simulate the rest, and give a plain
number either way: a phased mission's `expected_mission_time()`, for one.
[`analysis_routes()`](guide/saving.md#what-is-exact-and-what-is-simulated)
says which it is for yours.) The right answer is nearly always within five
standard errors (chance alone puts about one estimate in two million further
out), as long as the simulations have seen what makes the number at least 100
times between them: the system's failures, say; or the runs without one, where
nearly every run has one; or the long outages, where a few of those are most
of the time down. With fewer, the standard error is a guess too, and where
they saw none it is 0: run more simulations, or use the methods made for
[small probabilities](guide/simulation.md#small-failure-probabilities). A range
that comes from drawing uncertain models (from the methods whose names end in
`_uncertainty`) is an estimate in the same way: what each draw gives is worked
out to 0.1%, and the number of draws says how sure the ends of the range are.

Four things say what 0.1% is measured against:

- **The value itself, however small.** A probability of being down of
  0.000002 is right to within 0.000000002. So a reliability of 0.999998 is
  held to the standard through its unreliability, which has a method of its
  own.
- **A floor, for what is next to nothing.** A probability or a number of
  events smaller than 1e-12, a millionth of a millionth, is right to within
  1e-15. A time or an amount of money goes by the chance in it: one smaller
  than 1e-12 of the window, or of the price, is right to within 1e-15 of
  that. A chance of being up is one less that of being down, so its floor is
  higher: one smaller than 1e-9 is right to within 1e-12.
- **The parts, for an amount that is a difference.** A net present value or
  a saving can be close to zero while the costs and incomes in it are large:
  it is right to within 0.1% of those. A slope is measured for a change in
  proportion to the input, against itself or a hundredth of the result it is
  a slope of, whichever is larger.
- **What is achieved, for a best choice.** The cost of the replacement age
  RePyability picks is within 0.1% of the lowest there is. The age itself can
  differ more where the cost hardly changes with it.

Most results are far closer than this. The [table](#the-latest-check) gives
the worst that the latest check found for each.

The standard is for results that are numbers. Lists, such as cut sets, are
right or wrong and never nearly right, and the package's other tests hold them.

## The range

| | From | To |
| --- | ---: | ---: |
| Spread of a life (standard deviation over mean) | 0.1 | 3 |
| Spread of a repair, replacement or test time | 0 (fixed) | 3 |
| Share of units dead on arrival | 0 | 50% |
| Share of units that never fail | 0 | 50% |
| Mean repair, replacement or test time, as a share of the mean life | 0.00001 | 1 |
| Time between planned tasks, in mean lives | 0.01 | 10 |
| Times asked about, in mean lives | 0 | 100 |
| Discount rate, a year | 0 | 20% |
| Cost of a planned task, as a share of a failure's | 0.01% | 99% |

A spread of 0.1 is a Weibull life of shape 12, and a spread of 3 one of shape
0.4; an exponential life has a spread of 1. In a system, the mean life here is
that of its longest-lived part. Beyond the range a result is
usually as good, but the standard does not promise it.

## What is refused

For some models nothing that RePyability has meets the standard. It then
refuses, and its message says what to use instead: nearly always a simulation
(`availability()`, `cost()`, or `method="simulate"`). `analysis_routes()` says
which results of your diagram it would refuse
[before you ask for any](guide/saving.md#what-is-exact-and-what-is-simulated),
and the [table](#the-latest-check) how often each was refused in the check.
The refusals you are most likely to meet are of the values, over time and in
the long run, of:

- units that may have to wait for a repair crew, that one cause can fail
  together or that depend on each other, where a life or a repair is not
  exponential;
- standby units whose lives or repairs are not exponential, where there are
  too many of them (mostly four or more), some are dead on arrival or a life
  is of a fixed length, unless they are a pair of which one is needed;
- units replaced on set dates or on condition of which some are dead on
  arrival, where a repair takes time;
- units that a repair restores only partly, but by a Kijima model where [the
  guide](guide/repairable.md#imperfect-repair) says that they are worked out,
  and units that a service restores only partly on set dates or on condition;
- tested units that are upgraded and of which some are dead on arrival or
  never fail, and units whose test can take longer than the time between
  tests.

## What the right answer is

Two people can only agree that a number is right if they agree on the
question. Where a definition could be read in two ways, these are the ones
RePyability takes:

- A value at the instant something happens is the value just after it. A unit
  taken down at 1,000 h for a planned replacement is down at 1,000 h. A time
  that only a computer's rounding tells from the instant (one part in a
  million million) may be read as the instant.
- A count over a window leaves out what falls exactly on its end.
- What happens at one instant is taken in
  [a set order](guide/simulation.md#events-at-one-instant): failures, then
  planned stops, then units coming back.
- A method that is an approximation by name (METRIC and VARI-METRIC for
  spares held at several sites, IEC 61508-6's simplified formulas, the
  rare-event sum) is held to what the published method gives. The guide says
  how far the method itself can be from the truth.

The [guide](guide/index.md) gives the rules of each kind of model.

## How it is checked

The check is part of the package, so you can run it yourself. (Some of the
right answers are worked out with mpmath, which the `dev` extra installs.)

```bash
pip install "repyability[dev]"
python -m repyability.tests.accuracy
```

It works through a set of problems. For each one it asks RePyability for the
result, works the right answer out separately, and compares the two. The right
answers never come from RePyability's own code. They come from a published
example, a closed form, counting every state a system can be in, or following
the system in steps, made smaller until the answer no longer changes. For a
few problems the system is played out many times instead, and the comparison
allows for chance.

- **Fixed problems** have the same numbers every time.
- **Drawn problems** make up a new system each time: its layout, the lives of
  its parts, their repairs and maintenance, and the times asked about, all
  within the range. A seed says which system is drawn, so anyone with the same
  version of RePyability can repeat it.

Look further than the usual three seeds, or at other systems, with (`--jobs`
shares the work among processes):

```bash
python -m repyability.tests.accuracy --drawn 100 --seed 5000 --jobs 4
```

It prints a table like the one below, every result that misses the standard
with the problem and the seed that show it, and every refusal and warning with
how often it came up. (What numpy and SciPy say of their own arithmetic does
not count as a warning.) Before each release every fixed problem is run, and
twenty seeds of each drawn one: the table below is what they found. The same
problems, with a seed each, are part of the test suite.

The check is a sample, and no proof. It cannot try every system in the range,
so there may still be a miss that no problem has met. The promise covers those
too. These are the places where it looks less, as a separate right answer takes
too long to work out there:

- **Large systems.** Most drawn systems have up to eight parts. Two problems
  draw 30 to 60, all independent of each other.
- **Units that depend on each other.** Units that wait for a repair crew, share
  a load or stand by for each other mostly have constant failure rates.
- **Repaired systems of parts that wear out sharply or fail very unevenly.** In
  most problems of whole repaired systems the spread of a life is 0.45 to 1, or
  it is a mixture of such lives, of a spread up to 3. Single units, and systems
  of two or three, are drawn over the whole range.
- **Work that takes long beside the time between tasks.** For units replaced on
  set dates or on condition, and for tested ones, tasks are drawn up to one
  interval long, repairs up to three, and tests up to a thirtieth of one.
- **Far ahead.** Times are drawn up to 100 mean lives for parts, repaired
  systems and most missions, but up to about 30 for the slopes of whole
  repaired systems and for a part's costs on a plan (5 where its life spreads
  widely), 10 for missions with repairs, 4 for spares with time off, and 3 for
  campaigns.
- **Money for ever.** Values without an end are drawn at discount rates from 5%
  to 20% a year.

## Is this number wrong?

It is a fault, and will be fixed, when all three of these are true:

1. the problem is in the range,
2. the result is further from the right answer than the standard allows, and
3. RePyability said nothing, or its warning named less than a tenth of the
   real error.

[Report it](https://github.com/derrynknife/RePyability/issues) with the model,
the call you made, what RePyability gave, and the answer you believe is right
with how you worked it out. Once fixed, the problem joins the check, so that
the fault cannot come back unseen.

If any of the three is not true, it is not a fault by this standard. It may
still be worth doing better, and that is a request for a better standard, not a
fault in the package.

**Known and not yet fixed.** Two results, `availability_rate()` and
`failure_frequency()`, can be further off than the standard allows for a moment
after a date: within about a millionth of a unit's mean life, which is some four
seconds for a part that lasts a thousand hours. What they are the rates of, the
availability and the failures so far, is right there. The moments are:

- for units that may be dead on arrival, just as a repair that always takes at
  least so long can first be over (up to about 7% off), and just after a planned
  replacement (up to about 13%, and only in the first thousandth of a second),
- for a unit kept in service through an upgrade, one replacement age after the
  upgrade (about 0.4%).

## How the standard changes

This is version 2, of 30 December 2026. (Version 1, of earlier that month, held
a result with a warning to nothing, whatever the warning said.) The numbers on
this page change only between releases, by the maintainer's decision, and the
[changelog](https://github.com/derrynknife/RePyability/blob/main/CHANGELOG.md)
says so. A result that misses the standard is fixed, or refused, or warned
about: the standard is never loosened to let it pass. Problems are added, and
never taken away. One whose own right answer proves wrong is corrected, and a
correction never lets a result be further off.

## The latest check

<!-- accuracy:start -->
RePyability 0.22 against version 1 of the standard: 86,969 results of 687 problems, the drawn ones for 20 seeds each.

Added since, by the same check: `EventTree.expected_consequence_uncertainty`, 140 results of one problem. And `Repairable.cost`, `cost_rate`, `find_optimal_overhaul_interval` and `optimal_overhaul_policy` of units under imperfect repair, worked out since: 332 results of one problem, none off by more than 0.00001%. And a `StandbyModel` with several units operating and warm spares all alike, on its own and in a diagram, worked out since: 264 results of one problem for 30 seeds, none off by more than 0.0001%, and its draws within 2.9 standard errors. And a `StandbyModel` with several units operating and spares that differ, cold, warm or hot, on its own and in a diagram, worked out since: 2,332 results of two problems for 200 seeds, none off by more than 0.04%, and its draws within 2.6 standard errors. And units whose repairs undo a part of their wear (Kijima I over time, and replaced in the long run; Kijima II in the long run), worked out since: 772 results of two problems for 32 and 42 seeds, none off by more than 0.04%. And the values over time of units under a load or on a duty that changes: 600 results of one problem, none off by more than 0.05%. And units that a service by age restores only partly, worked out since: 1,583 results of 5 problems, none off by more than 0.02%. And units that differ and share a load, worked out since: 2,071 results of two problems for 120 seeds, none off by more than 0.02%, and its draws within 3.0 standard errors. And groups whose units each fail by themselves (hot spares, half of them with a guaranteed period and some dead on arrival or never to fail, and units that a load does nothing to): 508 results of one problem for 60 seeds, none off by more than 0.01%, and their draws within 2.5 standard errors. And two or three units operating with three to eight spares that differ, each life written as a sum of exponentials, worked out since: 4,448 results of two problems for 400 and 120 seeds, none off by more than 0.01%, none that warned, and their draws within 2.9 standard errors.

| Result | Checks | Refused | Warned | Worst error |
| --- | ---: | ---: | ---: | ---: |
| `AlphaFactor.decompose` | 16 |  |  | none |
| `BetaFactor.decompose` | 10 |  |  | none |
| `CalendarContext.rule_times` | 80 |  |  | none |
| `CalendarPolicy.next_replacement` | 14 |  |  | none |
| `CalendarPolicy.schedule` | 14 |  |  | 0.001% |
| `Campaign.completion` | 44 |  |  | none |
| `Campaign.completion` (simulated) | 120 |  |  | 3.2 standard errors |
| `Campaign.completion_uncertainty` | 8 |  |  | 0.04% |
| `Campaign.failures` | 82 |  |  | 0.000001% |
| `Campaign.failures` (simulated) | 71 |  |  | 2.5 standard errors |
| `Campaign.failures_uncertainty` | 21 |  |  | 0.06% |
| `Campaign.hand_off` | 3 |  |  | none |
| `Campaign.missions_completed` | 62 |  |  | none |
| `Campaign.missions_completed` (simulated) | 42 |  |  | 1.9 standard errors |
| `Campaign.missions_completed_uncertainty` | 21 |  |  | 0.02% |
| `Campaign.states` | 112 |  |  | none |
| `Campaign.states` (simulated) | 71 |  |  | 3.1 standard errors |
| `DegradingNode.capacity_distribution` | 20 |  |  | 0.000002% |
| `DegradingNode.cs` | 45 |  |  | 0.00001% |
| `DegradingNode.df` | 21 |  |  | 0.000005% |
| `DegradingNode.ff` | 75 |  |  | 0.000004% |
| `DegradingNode.mean` | 54 |  |  | none |
| `DegradingNode.random` (simulated) | 20 |  |  | 2.3 standard errors |
| `DegradingNode.sf` | 53 |  |  | 0.00001% |
| `DegradingNode.stage_fractions` | 40 |  |  | none |
| `DegradingNode.stage_probabilities` | 60 |  |  | 0.00002% |
| `EventTree.birnbaum_importance` | 34 |  |  | 0.0000005% |
| `EventTree.compare` | 20 |  |  | 0.000004% |
| `EventTree.criticality_importance` | 33 |  |  | 0.0000005% |
| `EventTree.exceedance_frequencies` | 80 |  |  | none |
| `EventTree.expected_consequence` | 100 |  |  | none |
| `EventTree.expected_consequence_uncertainty` | 40 |  |  | none |
| `EventTree.expected_consequence_uncertainty` (simulated) | 100 |  |  | 2.6 standard errors |
| `EventTree.from_open_psa` | 20 |  |  | none |
| `EventTree.fussell_vesely` | 20 |  |  | 0.04% |
| `EventTree.importances` | 120 |  |  | 0.04% |
| `EventTree.improvement_potential` | 33 |  |  | 0.0000005% |
| `EventTree.outcome_frequencies` | 42 |  |  | 0.07% |
| `EventTree.outcome_frequencies_uncertainty` | 48 |  |  | none |
| `EventTree.outcome_frequencies_uncertainty` (simulated) | 48 |  |  | 2.7 standard errors |
| `EventTree.parameter_sensitivity` | 60 |  |  | 0.00009% |
| `EventTree.risk_achievement_worth` | 34 |  |  | none |
| `EventTree.risk_reduction_worth` | 21 |  |  | none |
| `EventTree.sequence_frequencies` | 121 |  |  | 0.0004% |
| `EventTree.sequence_frequencies_uncertainty` | 22 |  |  | none |
| `EventTree.sequence_frequencies_uncertainty` (simulated) | 44 |  |  | 2.1 standard errors |
| `EventTree.sequence_probabilities` | 20 |  |  | none |
| `EventTree.sequence_tree` | 2 |  |  | none |
| `EventTree.tornado` | 20 |  |  | none |
| `EventTree.with_levers` | 21 |  |  | 0.08% |
| `FaultTree.Hf` | 100 |  |  | none |
| `FaultTree.availability` (simulated) | 80 |  |  | 2.1 standard errors |
| `FaultTree.barlow_proschan_importance` | 22 |  |  | 0.0000001% |
| `FaultTree.birnbaum_importance` | 124 |  |  | 0.00001% |
| `FaultTree.bx_life` | 40 |  |  | none |
| `FaultTree.bx_life_uncertainty` | 21 |  |  | none |
| `FaultTree.bx_life_uncertainty` (simulated) | 4 |  |  | 1.0 standard errors |
| `FaultTree.compare` | 35 |  |  | none |
| `FaultTree.compare` (simulated) | 16 |  |  | 1.6 standard errors |
| `FaultTree.conditional_probabilities` | 100 |  |  | none |
| `FaultTree.criticality_importance` | 140 |  |  | 0.00001% |
| `FaultTree.df` | 133 |  | 3 | none |
| `FaultTree.differential_importance` | 60 |  |  | none |
| `FaultTree.expected_failures` | 120 |  |  | 0.000008% |
| `FaultTree.failure_frequency` | 163 |  |  | 0.0007% |
| `FaultTree.ff` | 228 |  |  | 0.0001% |
| `FaultTree.ff` (simulated) | 20 |  |  | 3.7 standard errors |
| `FaultTree.fussell_vesely` | 80 |  |  | none |
| `FaultTree.gate_probabilities` | 222 |  |  | 0.0001% |
| `FaultTree.gate_probabilities` (simulated) | 80 |  |  | 3.6 standard errors |
| `FaultTree.hf` | 102 |  |  | none |
| `FaultTree.importances` | 6 |  |  | none |
| `FaultTree.improvement_potential` | 20 |  |  | none |
| `FaultTree.joint_importance` | 20 |  |  | 0.004% |
| `FaultTree.mean` | 60 |  |  | none |
| `FaultTree.mean` (simulated) | 20 |  |  | 1.5 standard errors |
| `FaultTree.mean_unavailability` | 248 |  |  | 0.00002% |
| `FaultTree.mean_uncertainty` | 20 |  |  | none |
| `FaultTree.mean_uncertainty` (simulated) | 4 |  |  | 1.0 standard errors |
| `FaultTree.minimal_cut_sets` | 144 |  |  | none |
| `FaultTree.minimal_path_sets` | 62 |  |  | none |
| `FaultTree.parameter_sensitivity` | 20 |  |  | 0.000001% |
| `FaultTree.point_unavailability` | 142 |  |  | 0.0007% |
| `FaultTree.prime_implicants` | 20 |  |  | none |
| `FaultTree.random` (simulated) | 60 |  |  | 2.8 standard errors |
| `FaultTree.ranked_cut_sets` | 392 |  |  | 0.000006% |
| `FaultTree.risk_achievement_worth` | 86 |  |  | none |
| `FaultTree.risk_reduction_worth` | 40 |  |  | none |
| `FaultTree.sf` | 227 |  | 5 | 0.02% |
| `FaultTree.sf_uncertainty` | 41 |  |  | none |
| `FaultTree.sf_uncertainty` (simulated) | 4 |  |  | 0.9 standard errors |
| `FaultTree.structural_importance` | 20 |  |  | none |
| `FaultTree.system_failure_frequency` | 126 |  |  | 0.0000003% |
| `FaultTree.time_to_reliability` | 40 |  |  | none |
| `FaultTree.time_to_reliability_uncertainty` | 21 |  |  | none |
| `FaultTree.time_to_reliability_uncertainty` (simulated) | 4 |  |  | 1.0 standard errors |
| `FaultTree.top_event_probability` | 202 |  |  | 0.006% |
| `FaultTree.top_event_probability` (simulated) | 2 |  |  | 1.7 standard errors |
| `FaultTree.top_event_probability_uncertainty` | 21 |  |  | none |
| `FaultTree.top_event_probability_uncertainty` (simulated) | 24 |  |  | 2.1 standard errors |
| `FaultTree.tornado` | 40 |  |  | none |
| `FaultTree.vesely_rate` | 282 |  |  | 0.000009% |
| `FaultTree.with_levers` | 40 |  |  | none |
| `JointNode.Hf` | 21 |  |  | 0.000004% |
| `JointNode.df` | 21 |  |  | 0.000008% |
| `JointNode.ff` | 21 |  |  | 0.000004% |
| `JointNode.hf` | 21 |  |  | 0.000006% |
| `JointNode.mean` | 7 |  |  | 0.0000001% |
| `JointNode.qf` | 20 |  |  | 0.000004% |
| `JointNode.random` (simulated) | 20 |  |  | 1.6 standard errors |
| `JointNode.sf` | 21 |  |  | 0.000001% |
| `LoadSharingModel.cs` | 27 |  |  | 0.002% |
| `LoadSharingModel.df` | 34 |  |  | 0.002% |
| `LoadSharingModel.ff` | 33 |  |  | 0.00003% |
| `LoadSharingModel.mean` | 34 |  |  | 0.000006% |
| `LoadSharingModel.random` (simulated) | 33 |  |  | 1.9 standard errors |
| `LoadSharingModel.sf` | 34 |  |  | 0.002% |
| `MGL.decompose` | 18 |  |  | none |
| `MarkovComponent.Hf` | 41 |  |  | 0.00002% |
| `MarkovComponent.capacity_distribution` | 40 |  |  | none |
| `MarkovComponent.df` | 41 |  |  | none |
| `MarkovComponent.failure_frequency` | 20 |  |  | none |
| `MarkovComponent.ff` | 41 |  |  | none |
| `MarkovComponent.hf` | 40 |  |  | none |
| `MarkovComponent.mean` | 41 |  |  | none |
| `MarkovComponent.mean_availability` | 20 |  |  | none |
| `MarkovComponent.mean_unavailability` | 20 |  |  | none |
| `MarkovComponent.point_availability` | 20 |  |  | none |
| `MarkovComponent.point_unavailability` | 20 |  |  | none |
| `MarkovComponent.qf` | 42 |  |  | none |
| `MarkovComponent.random` (simulated) | 40 |  |  | 2.6 standard errors |
| `MarkovComponent.sf` | 41 |  |  | none |
| `MarkovComponent.stage_fractions` | 40 |  |  | none |
| `MarkovComponent.stage_probabilities` | 20 |  |  | none |
| `MarkovComponent.state_probabilities` | 20 |  |  | none |
| `MarkovComponent.steady_state` | 20 |  |  | none |
| `MarkovModel.capacity_distribution` | 20 |  |  | none |
| `MarkovModel.expected_cost` | 60 |  |  | none |
| `MarkovModel.expected_cost_rate` | 20 |  |  | none |
| `MarkovModel.expected_failures` | 20 |  |  | none |
| `MarkovModel.expected_visits` | 61 |  |  | none |
| `MarkovModel.failure_frequency` | 20 |  |  | none |
| `MarkovModel.first_failure_ff` | 24 |  |  | none |
| `MarkovModel.first_failure_sf` | 20 |  |  | none |
| `MarkovModel.mean_availability` | 20 |  |  | none |
| `MarkovModel.mean_down_time` | 15 |  |  | none |
| `MarkovModel.mean_time_between_failures` | 15 |  |  | none |
| `MarkovModel.mean_time_to_first_failure` | 18 |  |  | none |
| `MarkovModel.mean_unavailability` | 26 |  |  | none |
| `MarkovModel.mean_up_time` | 15 |  |  | none |
| `MarkovModel.mission_availability` | 20 |  |  | none |
| `MarkovModel.mission_capacity` | 20 |  |  | none |
| `MarkovModel.mission_unavailability` | 21 |  |  | none |
| `MarkovModel.parameter_sensitivity` | 192 |  |  | none |
| `MarkovModel.point_availability` | 20 |  |  | none |
| `MarkovModel.point_capacity` | 20 |  |  | none |
| `MarkovModel.point_unavailability` | 20 |  |  | none |
| `MarkovModel.state_probabilities` | 21 |  |  | none |
| `MarkovModel.steady_state` | 26 |  |  | none |
| `MarkovModel.system_failure_frequency` | 26 |  |  | none |
| `MarkovModel.tornado` | 20 |  |  | none |
| `MarkovModel.vesely_rate` | 35 |  |  | none |
| `MissionProgramme.simulate` (simulated) | 545 |  |  | 2.9 standard errors |
| `MissionProgramme.spares_demand` | 604 |  |  | 0.005% |
| `MissionProgramme.spares_stock` | 66 |  |  | none |
| `MissionProgramme.spares_stock` (simulated) | 20 |  |  | 2.2 standard errors |
| `Network.Hf` | 100 |  |  | none |
| `Network.availability` (simulated) | 45 |  |  | 2.0 standard errors |
| `Network.barlow_proschan_importance` | 20 |  |  | none |
| `Network.birnbaum_importance` | 20 |  |  | none |
| `Network.bx_life` | 40 |  |  | none |
| `Network.bx_life_uncertainty` | 20 |  |  | none |
| `Network.capacity_distribution` | 484 |  |  | 0.04% |
| `Network.capacity_distribution` (simulated) | 20 |  |  | 2.1 standard errors |
| `Network.capacity_importance` | 56 |  |  | 0.001% |
| `Network.compare` | 34 |  |  | none |
| `Network.compare` (simulated) | 31 |  |  | 1.8 standard errors |
| `Network.criticality_importance` | 40 |  |  | 0.0008% |
| `Network.df` | 111 |  |  | none |
| `Network.differential_importance` | 60 |  |  | 0.0002% |
| `Network.expected_failures` | 40 |  |  | 0.000007% |
| `Network.failure_frequency` | 81 |  |  | 0.0007% |
| `Network.ff` | 102 |  |  | none |
| `Network.ff` (simulated) | 20 |  |  | 2.7 standard errors |
| `Network.first_failure_sf` | 20 |  |  | 0.008% |
| `Network.fussell_vesely` | 80 |  |  | none |
| `Network.hf` | 102 |  |  | none |
| `Network.importances` | 4 |  |  | none |
| `Network.improvement_potential` | 20 |  |  | none |
| `Network.joint_importance` | 20 |  |  | 0.001% |
| `Network.mean` | 60 |  |  | none |
| `Network.mean` (simulated) | 20 |  |  | 1.6 standard errors |
| `Network.mean_availability` | 40 |  |  | none |
| `Network.mean_availability_uncertainty` | 40 |  |  | none |
| `Network.mean_time_to_first_failure` | 20 |  |  | 0.0001% |
| `Network.mean_unavailability` | 40 |  |  | none |
| `Network.mean_uncertainty` | 16 |  |  | none |
| `Network.minimal_cut_sets` | 20 |  |  | none |
| `Network.minimal_path_sets` | 20 |  |  | none |
| `Network.mission_availability` | 40 |  |  | none |
| `Network.mission_availability_uncertainty` | 40 |  |  | 0.000003% |
| `Network.mission_capacity` | 224 |  |  | 0.00004% |
| `Network.mission_unavailability` | 40 |  |  | 0.00003% |
| `Network.parameter_sensitivity` | 40 |  |  | 0.0002% |
| `Network.point_availability` | 42 |  |  | 0.0000002% |
| `Network.point_availability_uncertainty` | 40 |  |  | 0.000007% |
| `Network.point_capacity` | 224 |  |  | 0.00006% |
| `Network.point_unavailability` | 60 |  |  | 0.0003% |
| `Network.random` (simulated) | 20 |  |  | 2.5 standard errors |
| `Network.risk_achievement_worth` | 20 |  |  | none |
| `Network.risk_reduction_worth` | 20 |  |  | none |
| `Network.sf` | 134 |  |  | 0.00003% |
| `Network.sf` (simulated) | 20 |  |  | 1.9 standard errors |
| `Network.sf_uncertainty` | 40 |  |  | none |
| `Network.structural_importance` | 20 |  |  | none |
| `Network.system_failure_frequency` | 40 |  |  | none |
| `Network.time_to_reliability` | 40 |  |  | none |
| `Network.time_to_reliability_uncertainty` | 20 |  |  | none |
| `Network.tornado` | 60 |  |  | none |
| `Network.vesely_rate` | 42 |  |  | 0.000004% |
| `Network.with_levers` | 40 |  |  | none |
| `NonRepairable.age_replacement_value` | 165 |  |  | none |
| `NonRepairable.avg_replacement_time` | 120 |  |  | none |
| `NonRepairable.compare_replacement_options` | 107 |  |  | 0.0001% |
| `NonRepairable.cost_by_window` | 465 |  |  | 0.002% |
| `NonRepairable.cost_by_window` (simulated) | 40 |  |  | 1.3 standard errors |
| `NonRepairable.cost_distribution` | 156 |  |  | 0.006% |
| `NonRepairable.cost_distribution` (simulated) | 20 |  |  | 2.4 standard errors |
| `NonRepairable.cost_of_missed_visit` | 140 |  |  | none |
| `NonRepairable.cost_of_waiting_for_visit` | 200 |  |  | none |
| `NonRepairable.cost_rate` | 121 |  |  | none |
| `NonRepairable.counts_by_window` | 361 |  |  | 0.004% |
| `NonRepairable.delay_effect` | 160 |  |  | none |
| `NonRepairable.failure_frequency` | 20 |  |  | none |
| `NonRepairable.failures` | 129 |  |  | 0.00005% |
| `NonRepairable.failures,` | 20 |  |  | 0.003% |
| `NonRepairable.find_optimal_replacement` | 2 |  |  | 0.01% |
| `NonRepairable.mean_availability` | 20 |  |  | none |
| `NonRepairable.mean_unavailability` | 20 |  |  | none |
| `NonRepairable.next_event` (simulated) | 40 |  |  | 2.6 standard errors |
| `NonRepairable.opportunity_policy_cost` | 440 |  |  | 0.007% |
| `NonRepairable.opportunity_prices` | 121 |  |  | none |
| `NonRepairable.optimal_next_replacement` | 200 |  |  | 0.0000002% |
| `NonRepairable.optimal_opportunity_policy` | 240 |  | 2 | 0.05% |
| `NonRepairable.optimal_replacement_policy` | 164 |  |  | 0.01% |
| `NonRepairable.optimal_replacement_policy` (simulated) | 7 |  |  | 1.6 standard errors |
| `NonRepairable.renewal_forecast` | 371 |  |  | 0.0002% |
| `NonRepairable.skip_next_replacement` | 110 |  |  | 0.00009% |
| `NonRepairable.slack_effect` | 140 |  |  | 0.000001% |
| `NonRepairableRBD.Hf` | 100 |  |  | none |
| `NonRepairableRBD.agree_allocation` | 367 |  |  | none |
| `NonRepairableRBD.allocate_redundancy` | 196 |  |  | 0.0000004% |
| `NonRepairableRBD.allocate_reliability_redundancy` | 42 |  |  | 0.00009% |
| `NonRepairableRBD.barlow_proschan_importance` | 44 |  |  | 0.0000002% |
| `NonRepairableRBD.birnbaum_importance` | 140 |  |  | 0.0003% |
| `NonRepairableRBD.bx_life` | 40 |  |  | none |
| `NonRepairableRBD.bx_life_uncertainty` | 40 |  |  | none |
| `NonRepairableRBD.capacity_distribution` | 100 |  |  | 0.000001% |
| `NonRepairableRBD.compare` | 15 |  |  | none |
| `NonRepairableRBD.compare` (simulated) | 15 |  |  | 1.9 standard errors |
| `NonRepairableRBD.cost_based_allocation` | 37 |  |  | 0.007% |
| `NonRepairableRBD.criticality_importance` | 120 |  |  | 0.004% |
| `NonRepairableRBD.cs` | 20 |  |  | none |
| `NonRepairableRBD.df` | 208 |  | 2 | none |
| `NonRepairableRBD.differential_importance` | 160 |  |  | 0.000001% |
| `NonRepairableRBD.equal_allocation` | 21 |  |  | none |
| `NonRepairableRBD.feasibility_allocation` | 370 |  |  | none |
| `NonRepairableRBD.ff` | 391 |  |  | 0.0001% |
| `NonRepairableRBD.fussell_vesely` | 180 |  |  | none |
| `NonRepairableRBD.held_probabilities` | 20 |  |  | none |
| `NonRepairableRBD.hf` | 102 |  |  | none |
| `NonRepairableRBD.importances` | 8 |  |  | none |
| `NonRepairableRBD.importances_given_state` | 64 |  |  | 0.00002% |
| `NonRepairableRBD.improvement_allocation` | 20 |  |  | 0.0000006% |
| `NonRepairableRBD.improvement_potential` | 60 |  |  | 0.00009% |
| `NonRepairableRBD.is_system_working` | 40 |  |  | none |
| `NonRepairableRBD.joint_importance` | 60 |  |  | 0.007% |
| `NonRepairableRBD.mean` | 221 |  |  | 0.000006% |
| `NonRepairableRBD.mean` (simulated) | 20 |  |  | 1.5 standard errors |
| `NonRepairableRBD.mean_residual_life` | 47 |  |  | none |
| `NonRepairableRBD.mean_time_to_failure` | 20 |  |  | 0.00001% |
| `NonRepairableRBD.mean_time_to_failure_interval` | 5 |  |  | none |
| `NonRepairableRBD.mean_time_to_failure_interval` (simulated) | 36 |  |  | 3.9 standard errors |
| `NonRepairableRBD.mean_uncertainty` | 35 |  |  | none |
| `NonRepairableRBD.minimal_cut_sets` | 20 |  |  | none |
| `NonRepairableRBD.minimal_path_sets` | 20 |  |  | none |
| `NonRepairableRBD.minimum_effort_allocation` | 21 |  |  | none |
| `NonRepairableRBD.node_ff` | 20 |  |  | none |
| `NonRepairableRBD.node_mttf` | 40 |  |  | none |
| `NonRepairableRBD.node_sf` | 20 |  |  | none |
| `NonRepairableRBD.parameter_sensitivity` | 60 |  |  | 0.0000007% |
| `NonRepairableRBD.path_set_probabilities` | 20 |  |  | none |
| `NonRepairableRBD.qf` | 65 |  | 1 | 0.00006% |
| `NonRepairableRBD.random` | 4 |  |  | none |
| `NonRepairableRBD.random` (simulated) | 46 |  |  | 2.7 standard errors |
| `NonRepairableRBD.random_block` (simulated) | 13 |  |  | 1.9 standard errors |
| `NonRepairableRBD.redundancy_front` | 80 |  |  | none |
| `NonRepairableRBD.reliability` | 20 |  |  | 0.00004% |
| `NonRepairableRBD.reliability_rate` | 60 |  |  | 0.000003% |
| `NonRepairableRBD.remaining_life` | 39 |  | 1 | 0.0008% |
| `NonRepairableRBD.risk_achievement_worth` | 114 |  |  | none |
| `NonRepairableRBD.risk_reduction_worth` | 80 |  |  | none |
| `NonRepairableRBD.sf` | 370 |  |  | 0.01% |
| `NonRepairableRBD.sf_given_state` | 45 |  |  | none |
| `NonRepairableRBD.sf_uncertainty` | 41 |  |  | none |
| `NonRepairableRBD.sf_uncertainty` (simulated) | 36 |  |  | 0.8 standard errors |
| `NonRepairableRBD.simple_allocation` | 40 |  |  | none |
| `NonRepairableRBD.structural_importance` | 40 |  |  | none |
| `NonRepairableRBD.structure_summary` | 20 |  |  | none |
| `NonRepairableRBD.system_capacity` | 20 |  |  | none |
| `NonRepairableRBD.system_probability` | 40 |  |  | none |
| `NonRepairableRBD.system_timeline` | 20 |  |  | none |
| `NonRepairableRBD.time_to_reliability` | 40 |  |  | none |
| `NonRepairableRBD.time_to_reliability_uncertainty` | 20 |  |  | none |
| `NonRepairableRBD.tornado` | 60 |  |  | none |
| `NonRepairableRBD.uncertainty_importance` | 40 |  |  | 0.00001% |
| `NonRepairableRBD.uncertainty_importance` (simulated) | 2 |  |  | 0.8 standard errors |
| `NonRepairableRBD.unreliability` | 20 |  |  | 0.0001% |
| `NonRepairableRBD.unreliability_interval` (simulated) | 23 |  | 2 | 2.0 standard errors |
| `Opportunity.from_recurrence` | 80 |  |  | none |
| `PhasedMission.barlow_proschan_importance` | 39 |  |  | none |
| `PhasedMission.birnbaum_importance` | 118 |  |  | 0.04% |
| `PhasedMission.bx_life` | 79 |  |  | 0.0000001% |
| `PhasedMission.bx_life_uncertainty` | 21 |  |  | 0.07% |
| `PhasedMission.compare` | 20 |  |  | 0.0000006% |
| `PhasedMission.compare` (simulated) | 6 |  |  | 1.6 standard errors |
| `PhasedMission.criticality_importance` | 154 |  |  | 0.02% |
| `PhasedMission.df` | 235 |  |  | 0.000001% |
| `PhasedMission.differential_importance` | 166 |  |  | 0.02% |
| `PhasedMission.expected_mission_time` | 96 |  |  | none |
| `PhasedMission.expected_mission_time` (simulated) | 20 |  |  | 1.0 standard errors |
| `PhasedMission.expected_mission_time_uncertainty` | 21 |  |  | 0.01% |
| `PhasedMission.failure_drivers` | 176 |  |  | 0.006% |
| `PhasedMission.failure_drivers` (simulated) | 20 |  |  | 1.3 standard errors |
| `PhasedMission.ff` | 3 |  |  | none |
| `PhasedMission.fussell_vesely` | 116 |  |  | none |
| `PhasedMission.importances` | 14 |  |  | 0.00001% |
| `PhasedMission.improvement_potential` | 98 |  |  | 0.003% |
| `PhasedMission.joint_importance` | 39 |  |  | 0.003% |
| `PhasedMission.mean_time_to_failure` | 90 |  |  | 0.0000005% |
| `PhasedMission.mean_time_to_failure_uncertainty` | 21 |  |  | 0.004% |
| `PhasedMission.minimal_cut_sets` | 20 |  |  | none |
| `PhasedMission.parameter_sensitivity` | 19 |  | 1 | 0.0000002% |
| `PhasedMission.phase_failure_probabilities` | 161 |  |  | 0.001% |
| `PhasedMission.phase_failure_probabilities` (simulated) | 81 |  |  | 3.4 standard errors |
| `PhasedMission.phase_failure_probabilities_uncertainty` | 21 |  |  | 0.06% |
| `PhasedMission.reliability` | 164 |  |  | 0.0003% |
| `PhasedMission.reliability` (simulated) | 60 |  |  | 1.9 standard errors |
| `PhasedMission.reliability_interval` (simulated) | 48 |  |  | 2.5 standard errors |
| `PhasedMission.reliability_over_time` | 240 |  |  | 0.0004% |
| `PhasedMission.reliability_over_time` (simulated) | 20 |  |  | 2.3 standard errors |
| `PhasedMission.risk_achievement_worth` | 98 |  |  | none |
| `PhasedMission.risk_reduction_worth` | 58 |  |  | none |
| `PhasedMission.sf` | 3 |  |  | none |
| `PhasedMission.sf` (simulated) | 3 |  |  | 0.6 standard errors |
| `PhasedMission.sf_uncertainty` | 42 |  |  | 0.02% |
| `PhasedMission.sf_uncertainty` (simulated) | 20 |  |  | 3.0 standard errors |
| `PhasedMission.structural_importance` | 58 |  |  | none |
| `PhasedMission.summary` | 79 |  |  | 0.0001% |
| `PhasedMission.tornado` | 57 |  |  | none |
| `PhasedMission.uncertainty_importance` | 40 |  |  | none |
| `PhasedMission.unreliability` | 194 |  |  | 0.000001% |
| `PhasedMission.unreliability` (simulated) | 40 |  |  | 2.4 standard errors |
| `PhasedMission.with_levers` | 60 |  |  | none |
| `PosteriorPredictive.Hf` | 41 |  |  | 0.00003% |
| `PosteriorPredictive.cs` | 41 |  |  | 0.00002% |
| `PosteriorPredictive.df` | 41 |  |  | 0.0002% |
| `PosteriorPredictive.ff` | 41 |  |  | 0.00003% |
| `PosteriorPredictive.hf` | 41 |  |  | 0.0002% |
| `PosteriorPredictive.mean` | 41 |  |  | none |
| `PosteriorPredictive.qf` | 47 |  |  | 0.00002% |
| `PosteriorPredictive.random` (simulated) | 41 |  |  | 3.2 standard errors |
| `PosteriorPredictive.sf` | 41 |  |  | 0.00002% |
| `Recurrence.after` | 500 |  |  | none |
| `Recurrence.dates` | 1,000 |  |  | none |
| `Recurrence.includes` | 500 |  |  | none |
| `Recurrence.number` | 316 |  |  | none |
| `Recurrence.to_rrule` | 532 |  |  | none |
| `RegressionNode.ff` | 41 |  |  | none |
| `RegressionNode.mean` | 41 |  |  | none |
| `RegressionNode.random` (simulated) | 40 |  |  | 0.9 standard errors |
| `RegressionNode.sf` | 41 |  |  | none |
| `RepairOrReplace.break_even_frailty` | 20 |  |  | 0.0001% |
| `RepairOrReplace.fleet_policy` | 160 |  |  | 0.00007% |
| `RepairOrReplace.unit_decision` | 111 |  |  | 0.001% |
| `RepairOrReplace.unit_decisions` | 240 |  |  | none |
| `Repairable.cost` | 20 |  |  | none |
| `Repairable.cost_rate` | 40 |  |  | none |
| `Repairable.expected_time_to_nth_failure` | 41 |  |  | none |
| `Repairable.find_optimal_overhaul_interval` | 21 |  |  | 0.0000007% |
| `Repairable.find_optimal_replacement_failure_count` | 40 |  |  | none |
| `Repairable.optimal_failure_limit_policy` | 40 |  |  | none |
| `Repairable.optimal_overhaul_policy` | 81 |  |  | none |
| `Repairable.optimal_overhaul_replace_policy` | 100 |  |  | none |
| `Repairable.overhaul_replace_cost_rate` | 20 |  |  | none |
| `RepairableRBD.agree_allocation` | 367 |  |  | none |
| `RepairableRBD.allocate_redundancy` | 255 |  |  | 0.000001% |
| `RepairableRBD.availability` | 37 | 2 |  | 0.0001% |
| `RepairableRBD.availability` (simulated) | 1,610 |  |  | 3.5 standard errors |
| `RepairableRBD.availability_allocation` | 192 |  |  | 0.0000004% |
| `RepairableRBD.availability_from_chunks` | 60 |  |  | 0.00002% |
| `RepairableRBD.availability_from_chunks` (simulated) | 34 |  |  | 1.9 standard errors |
| `RepairableRBD.availability_kinds` | 882 |  |  | 0.00002% |
| `RepairableRBD.availability_rate` | 983 | 24 |  | 0.01% |
| `RepairableRBD.barlow_proschan_importance` | 462 |  |  | 0.00002% |
| `RepairableRBD.best_switch_time` (simulated) | 140 |  |  | 3.1 standard errors |
| `RepairableRBD.birnbaum_importance` | 139 |  |  | 0.02% |
| `RepairableRBD.capacity_distribution` | 200 |  |  | 0.0000003% |
| `RepairableRBD.compare` | 45 |  |  | 0.0003% |
| `RepairableRBD.compare` (simulated) | 11 |  |  | 2.5 standard errors |
| `RepairableRBD.compare_npv` (simulated) | 1 |  |  | 1.0 standard errors |
| `RepairableRBD.cost` | 16 | 1 |  | 0.002% |
| `RepairableRBD.cost` (simulated) | 449 |  |  | 3.1 standard errors |
| `RepairableRBD.cost_based_allocation` | 65 |  |  | 0.007% |
| `RepairableRBD.cost_by_window` | 20 |  |  | 0.00004% |
| `RepairableRBD.cost_by_window` (simulated) | 17 |  |  | 2.8 standard errors |
| `RepairableRBD.crew_jobs` | 20 |  |  | none |
| `RepairableRBD.crew_states` | 35 |  |  | none |
| `RepairableRBD.criticality_importance` | 143 |  |  | 0.0000004% |
| `RepairableRBD.delivery` | 877 |  |  | 0.0005% |
| `RepairableRBD.delivery` (simulated) | 148 |  |  | 2.6 standard errors |
| `RepairableRBD.differential_importance` | 120 |  |  | 0.0000003% |
| `RepairableRBD.equal_allocation` | 41 |  |  | none |
| `RepairableRBD.expected_cost` | 252 |  |  | 0.00005% |
| `RepairableRBD.expected_cost_rate` | 62 |  |  | 0.000001% |
| `RepairableRBD.expected_cost_rate_uncertainty` | 35 |  |  | 0.05% |
| `RepairableRBD.expected_cost_rate_uncertainty` (simulated) | 19 |  |  | 1.9 standard errors |
| `RepairableRBD.expected_events` | 13,260 | 580 | 3 | 0.09% |
| `RepairableRBD.expected_events` (simulated) | 220 | 60 | 2 | 2.8 standard errors |
| `RepairableRBD.expected_events_by_window` | 193 |  |  | 0.00003% |
| `RepairableRBD.expected_failures` | 120 |  |  | 0.00002% |
| `RepairableRBD.expected_npv` | 270 |  |  | 0.00008% |
| `RepairableRBD.expected_npv_uncertainty` | 22 |  |  | 0.00001% |
| `RepairableRBD.expected_npv_uncertainty` (simulated) | 18 |  |  | 2.4 standard errors |
| `RepairableRBD.failure_frequency` | 521 | 60 |  | 0.07% |
| `RepairableRBD.feasibility_allocation` | 370 |  |  | none |
| `RepairableRBD.first_failure_bounds` | 490 |  |  | 0.00005% |
| `RepairableRBD.first_failure_sf` | 385 | 44 |  | 0.09% |
| `RepairableRBD.first_failure_sf` (simulated) | 24 |  |  | 2.4 standard errors |
| `RepairableRBD.fussell_vesely` | 264 |  |  | 0.0000004% |
| `RepairableRBD.importances` | 338 |  |  | 0.0000001% |
| `RepairableRBD.improvement_allocation` | 60 |  |  | 0.002% |
| `RepairableRBD.improvement_potential` | 60 |  |  | 0.000007% |
| `RepairableRBD.joint_importance` | 58 |  |  | none |
| `RepairableRBD.least_spend_for_downtime` | 332 |  |  | none |
| `RepairableRBD.least_spend_for_downtime` (simulated) | 675 |  |  | 3.5 standard errors |
| `RepairableRBD.maintenance_effect` | 267 |  |  | 0.0005% |
| `RepairableRBD.mean_availability` | 625 | 28 | 1 | 0.0004% |
| `RepairableRBD.mean_availability_uncertainty` | 38 |  |  | 0.0005% |
| `RepairableRBD.mean_availability_uncertainty` (simulated) | 10 |  |  | 1.8 standard errors |
| `RepairableRBD.mean_down_time` | 593 | 27 | 1 | 0.009% |
| `RepairableRBD.mean_time_between_failures` | 565 | 27 | 1 | 0.007% |
| `RepairableRBD.mean_time_to_first_failure` | 195 | 19 |  | 0.009% |
| `RepairableRBD.mean_time_to_first_failure` (simulated) | 12 |  |  | 2.2 standard errors |
| `RepairableRBD.mean_time_to_first_failure_bound` | 40 |  |  | 0.000004% |
| `RepairableRBD.mean_time_to_first_failure_bound,` | 20 |  |  | 0.00001% |
| `RepairableRBD.mean_unavailability` | 839 | 29 | 4 | 0.006% |
| `RepairableRBD.mean_up_time` | 613 | 27 | 1 | 0.003% |
| `RepairableRBD.minimum_effort_allocation` | 23 |  |  | none |
| `RepairableRBD.mission_availability` | 696 | 38 |  | 0.0002% |
| `RepairableRBD.mission_availability_uncertainty` | 20 |  |  | none |
| `RepairableRBD.mission_availability_uncertainty` (simulated) | 7 |  |  | 2.1 standard errors |
| `RepairableRBD.mission_capacity` | 146 |  |  | 0.00004% |
| `RepairableRBD.mission_unavailability` | 905 | 38 | 3 | 0.05% |
| `RepairableRBD.mttf_mttr_allocation` | 54 |  |  | 0.0000005% |
| `RepairableRBD.next_actions` | 44 |  |  | 0.000008% |
| `RepairableRBD.node_action_rates` | 236 |  |  | 0.0002% |
| `RepairableRBD.node_availability` | 115 |  |  | 0.00001% |
| `RepairableRBD.npv_distribution` (simulated) | 8 |  |  | 1.8 standard errors |
| `RepairableRBD.optimal_inspection_intervals` | 58 |  |  | 0.000004% |
| `RepairableRBD.optimal_replacement_intervals` | 65 |  |  | 0.0000001% |
| `RepairableRBD.parameter_sensitivity` | 986 | 19 | 2 | 0.02% |
| `RepairableRBD.path_set_probabilities` | 20 |  |  | none |
| `RepairableRBD.pfd_breakdown` | 170 | 9 |  | 0.0000008% |
| `RepairableRBD.plan_vs_actual` | 180 |  |  | 0.000001% |
| `RepairableRBD.point_availability` | 936 | 57 |  | 0.0005% |
| `RepairableRBD.point_availability_uncertainty` | 16 |  |  | 0.00009% |
| `RepairableRBD.point_availability_uncertainty` (simulated) | 10 |  |  | 1.7 standard errors |
| `RepairableRBD.point_capacity` | 326 |  |  | 0.0006% |
| `RepairableRBD.point_unavailability` | 2,018 | 57 | 3 | 0.07% |
| `RepairableRBD.repair_levels` | 95 |  |  | 0.007% |
| `RepairableRBD.replacement_cycle` | 20 |  |  | 0.000002% |
| `RepairableRBD.risk_achievement_worth` | 79 |  |  | 0.0000004% |
| `RepairableRBD.risk_reduction_worth` | 83 |  |  | 0.0000002% |
| `RepairableRBD.simple_allocation` | 60 |  |  | 0.000001% |
| `RepairableRBD.simulate_timelines` (simulated) | 40 |  |  | 2.0 standard errors |
| `RepairableRBD.simulation_samples` (simulated) | 8 |  |  | 2.5 standard errors |
| `RepairableRBD.spares_allocation` | 454 |  |  | 0.09% |
| `RepairableRBD.spares_demand` | 573 |  |  | 0.007% |
| `RepairableRBD.spares_front` | 564 |  |  | 0.07% |
| `RepairableRBD.spares_stock` | 468 |  | 32 | 0.02% |
| `RepairableRBD.structural_importance` | 40 |  |  | none |
| `RepairableRBD.system_capacity` | 20 |  |  | none |
| `RepairableRBD.system_failure_frequency` | 841 | 34 | 4 | 0.007% |
| `RepairableRBD.tornado` | 935 | 1 |  | 0.000003% |
| `RepairableRBD.total_cost` | 21 |  |  | 0.000001% |
| `RepairableRBD.uncertainty_importance` | 36 |  |  | 0.000003% |
| `RepairableRBD.uncertainty_importance` (simulated) | 12 |  |  | 2.8 standard errors |
| `RepairableRBD.value_now` | 102 |  |  | 0.000006% |
| `RepairableRBD.vesely_rate` | 161 | 1 |  | 0.00004% |
| `RepeatedNode.ff` | 40 |  |  | none |
| `RepeatedNode.mean` | 40 |  |  | none |
| `RepeatedNode.sf` | 40 |  |  | none |
| `RepeatedStandbyNode.df` | 20 |  |  | 0.000002% |
| `RepeatedStandbyNode.ff` | 20 |  |  | 0.00001% |
| `RepeatedStandbyNode.mean` | 20 |  |  | none |
| `RepeatedStandbyNode.random` (simulated) | 1 |  |  | 1.2 standard errors |
| `RepeatedStandbyNode.sf` | 20 |  |  | 0.000001% |
| `SafetyFunction.architectural_constraints` | 86 |  |  | none |
| `SafetyFunction.measure_uncertainty` | 20 |  |  | none |
| `SafetyFunction.measure_uncertainty` (simulated) | 40 |  |  | 2.8 standard errors |
| `SafetyFunction.pfd_avg` | 261 |  |  | 0.03% |
| `SafetyFunction.pfd_breakdown` | 80 |  |  | none |
| `SafetyFunction.pfh` | 306 |  |  | 0.04% |
| `SafetyFunction.safe_failure_fraction` | 20 |  |  | none |
| `SafetyFunction.sil` | 40 |  |  | none |
| `SafetyFunction.simplified_formulas` | 504 |  |  | none |
| `SafetyFunction.spurious_trip_rate` | 100 |  |  | none |
| `Shocks.causes` | 20 |  |  | none |
| `StandbyModel.cs` | 47 |  |  | 0.002% |
| `StandbyModel.df` | 76 |  |  | 0.00003% |
| `StandbyModel.ff` | 247 |  | 1 | 0.002% |
| `StandbyModel.mean` | 109 |  |  | 0.0003% |
| `StandbyModel.random` (simulated) | 38 |  |  | 3.0 standard errors |
| `StandbyModel.sf` | 272 |  | 1 | 0.004% |
| `Strategy.alignment` | 1,086 |  |  | none |
| `Strategy.visits` | 891 |  |  | none |
| `StrategyVisits.by_period` | 400 |  |  | none |
| `Task.due` | 3,671 |  |  | 0.008% |
| `Task.long_run_value` | 120 |  |  | 0.0008% |
| `UnitPlan.cash_flows` | 520 | 88 |  | 0.002% |
| `UnitPlan.events_by_period` | 39 |  |  | 0.0007% |
| `UnitPlan.events_by_period` (simulated) | 117 |  |  | 3.9 standard errors |
| `UnitPlan.expected_cost` | 53 |  |  | 0.00003% |
| `UnitPlan.expected_cost_rate` | 79 |  |  | none |
| `UnitPlan.expected_npv` | 20 |  |  | 0.00003% |
| `UnitPlan.failures_by_period` | 65 |  |  | 0.00003% |
| `UnitPlan.failures_by_period` (simulated) | 39 |  |  | 1.5 standard errors |
| `UnitPlan.least_spend_for_downtime` | 60 |  |  | none |
| `UnitPlan.least_spend_for_downtime` (simulated) | 120 |  |  | 3.4 standard errors |
| `UnitPlan.next_actions` | 42 | 8 |  | 0.00003% |
| `UnitPlan.npv_distribution` | 2 |  |  | 0.0003% |
| `UnitPlan.npv_distribution` (simulated) | 338 |  |  | 3.0 standard errors |
| `UnitPlan.optimal_inspection_interval` | 63 | 2 |  | 0.000002% |
| `UnitPlan.optimal_replacement_interval` | 64 |  |  | 0.0002% |
| `UnitPlan.plan_vs_actual` | 380 | 36 |  | 0.00005% |
| `UnitPlan.value_now` | 80 | 16 |  | 0.00002% |
| `UsageForecast.at` | 84 |  |  | 0.0002% |
| `UsageForecast.by_period` | 212 |  |  | 0.0001% |
| `UsageForecast.due` | 160 |  |  | 0.0003% |
| `UsageForecast.duty` | 20 |  |  | 0.00005% |
| `UsageForecast.life_at_usage` | 56 |  |  | none |
| `UsageForecast.model_time` | 40 |  |  | 0.0001% |
| `UsageForecast.moment` | 30 |  |  | 0.0006% |
| `UsageForecast.rate` | 56 |  |  | 0.00001% |
| `UsageForecast.reading` | 20 |  |  | none |
| `UsageForecast.schedule` | 24 |  |  | 0.0002% |
| `UsageForecast.when` | 260 |  |  | 0.0006% |
| `architectural_sil` | 66 |  |  | none |
| `best_packages` | 122 |  |  | none |
| `best_switch_time` | 20 |  |  | 0.001% |
| `error_factor` | 42 |  |  | 0.06% |
| `events_by_period` | 451 |  |  | 0.0001% |
| `events_by_period` (simulated) | 40 |  |  | 2.5 standard errors |
| `failure_finding` | 175 |  |  | 0.003% |
| `failure_finding_window` | 457 |  |  | 0.0004% |
| `failures_by_period` | 619 |  | 17 | 0.01% |
| `failures_by_period` (simulated) | 80 |  |  | 1.2 standard errors |
| `layered_cost_rate` | 40 |  |  | 0.00004% |
| `minimal_repair_time_to_nth_failure` | 20 |  |  | none |
| `on_condition` | 102 |  |  | 0.00004% |
| `operating_schedule_value` | 235 |  |  | 0.002% |
| `optimal_failure_finding_interval` | 90 |  |  | 0.000004% |
| `optimal_failure_finding_interval` (simulated) | 13 |  |  | 2.3 standard errors |
| `optimal_layered_visits` | 40 |  |  | 0.003% |
| `optimal_on_condition_interval` | 55 |  |  | none |
| `run_to_failure` | 100 |  |  | none |
| `scheduled_replacement` | 162 |  |  | none |
| `shutdown_spec` | 80 |  |  | none |
| `sil_band` | 52 |  |  | none |
| `stress_strength` | 71 |  |  | none |
| `stress_strength` (simulated) | 20 |  |  | 2.4 standard errors |
| `stress_strength_over_time` | 10 |  |  | none |
| `task_value` | 1,426 |  |  | 0.008% |
| `task_value` (simulated) | 120 |  |  | 2.8 standard errors |
| `total_cost_by_window` | 100 |  |  | 0.02% |
| `value_plan` | 152 | 6 |  | 0.000001% |
| `value_plan` (simulated) | 82 |  |  | 2.1 standard errors |
| `work_by_period` | 180 |  |  | 0.000005% |

Every result has a problem in the check.
<!-- accuracy:end -->
