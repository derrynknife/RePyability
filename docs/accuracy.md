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
outside the promise, so read the warning before you use it.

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
- standby units whose lives or repairs are not exponential, unless they are a
  pair of which one is needed;
- units replaced on set dates or on condition of which some are dead on
  arrival, where a repair takes time;
- units that a repair or a service restores only partly;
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
3. RePyability said nothing.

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

This is version 1, of December 2026. The numbers on this page change only
between releases, by the maintainer's decision, and the
[changelog](https://github.com/derrynknife/RePyability/blob/main/CHANGELOG.md)
says so. A result that misses the standard is fixed, or refused, or warned
about: the standard is never loosened to let it pass. Problems are added, and
never taken away. One whose own right answer proves wrong is corrected, and a
correction never lets a result be further off.

## The latest check

<!-- accuracy:start -->
<!-- accuracy:end -->
