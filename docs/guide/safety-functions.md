# Safety functions: PFDavg, PFH, spurious trips and the SIL

A safety instrumented function is a set of channels (transmitters, logic
solvers, valves) voted M-out-of-N: it acts on a demand when M of its N
channels do. A functional-safety study (IEC 61508, IEC 61511) asks four
numbers of it:

- the **PFDavg**, the average probability that it cannot act on a demand,
  for a function demanded rarely (low demand);
- the **PFH**, the average frequency of its dangerous failure, for one
  demanded often or all the time (high demand, continuous);
- the **spurious-trip rate**: how often it acts with no demand;
- the **SIL**, the band the PFDavg or the PFH falls in, and no higher
  than the function's architecture allows.

[`SafetyFunction`][repyability.SafetyFunction] gives all four from the
channels' failure rates, repairs and proof tests. It draws two
[`RepairableRBD`][repyability.RepairableRBD]s and takes each number from a
method they already have, so the values are exact (or numerical to a
stated accuracy), not the standards' first-order formulas. Those formulas
are there too, to set beside them.

## A channel

A channel's failures are split two ways. A **dangerous** failure stops the
channel acting; a **safe** one makes it act with no demand. A dangerous
failure is **detected** where diagnostics reveal it at once, and
**undetected** where only the proof test finds it.

```python
from repyability import SafetyChannel, SafetyFunction, sil_band

transmitter = SafetyChannel(
    dangerous_undetected=2e-6,   # per hour
    dangerous_detected=3e-6,
    safe=5e-6,
    repair=8.0,                  # mean time to restoration, hours
    proof_test_interval=8760.0,  # yearly
    element_type="B",            # it has a processor in it (IEC 61508-2)
)
transmitter.safe_failure_fraction   # -> 0.8   (5 + 3) / 10
transmitter.diagnostic_coverage     # -> 0.6   3 / (2 + 3)
```

`SafetyChannel.from_rate(1e-5, dangerous_fraction=0.5,
diagnostic_coverage=0.6, ...)` makes the same split from a total rate. The
undetected failures can be a surpyval life model (a fitted Weibull, say)
in place of a rate; a proof test can miss (`proof_test_coverage`, with the
`full_test` interval that finds the rest); channels can be tested at
different times (`proof_test_offset`); and the repair of a failure the
proof test finds can differ from a revealed one's (`undetected_repair`,
the standard's MRT beside its MTTR). A repair given as a number is an
exponential time of that mean.

## One call

```python
function = SafetyFunction(
    {"a": transmitter, "b": transmitter, "c": transmitter},
    k=2,                  # 2oo3
    beta=0.1,             # common cause, undetected failures
    beta_detected=0.05,   # detected failures
    beta_safe=0.1,        # safe failures
)
result = function.results("low_demand")
result.pfd_avg                # -> 1.1227e-03
result.sil.sil                # -> 2
result.sil.risk_reduction_factor   # -> 890.7
result.sil.margin_to_lower    # -> 1.123    the PFDavg is 1.12 times SIL 3's edge
result.pfh                    # -> 5.6465e-07   per hour
result.spurious_trip_rate     # -> 5.0101e-07   per hour
result.mean_time_to_spurious_trip / 8760   # -> 227.9   years
```

The demand mode is always given: it decides whether the SIL is read from
the PFDavg (IEC 61508-1 Table 2) or from the PFH (Table 3), and nothing in
the channels says which. Each band takes its lower edge and not its upper
one, so a PFDavg of exactly `1e-3` is SIL 2:

```python
sil_band(1e-3, "low_demand").sil      # -> 2
sil_band(9.99e-4, "low_demand").sil   # -> 3
function.sil("high_demand").sil       # -> 2   from the PFH
```

The PFH's bands are per hour. For channels whose rates are in another
unit, say how many hours it is: `function.sil("high_demand",
hours_per_unit=8760)` for rates per year.

`result.safe_failure_fraction` gives each channel's as a number.
[The SIL the architecture allows](#the-sil-the-architecture-allows) reads
it.

## What is computed

`function.dangerous` is the diagram of the dangerous failures. Each
channel is two components in series: its undetected failures, `(name,
"DU")`, hidden until the proof test (a component with an `"inspection"`),
and its detected ones, `(name, "DD")`, repaired as they happen. The
channels are voted `k`-out-of-N.

- The **PFDavg** is its
  [`mean_unavailability`][repyability.RepairableRBD.mean_unavailability]:
  the probability that the function is down at each time of the proof
  tests' period, averaged over the period.
- The **PFH** is its
  [`system_failure_frequency`][repyability.RepairableRBD.system_failure_frequency]:
  each channel's failure rate times the probability that its failure takes
  the function down, averaged the same way.

`function.safe` is the diagram of the safe failures under the dual vote. A
2oo3 function trips when two channels have failed safe together, so it
stays clear of a spurious trip while two of three have not: an M-out-of-N
function is (N − M + 1)-out-of-N against spurious trips. The
**spurious-trip rate** is that diagram's `system_failure_frequency`.

Both diagrams are ordinary `RepairableRBD`s, so everything else is open on
them: the PFD over time (`function.dangerous.point_unavailability`), the
importance measures, `optimal_inspection_intervals`, the simulation.

```python
breakdown = function.pfd_breakdown()
breakdown.fractions[(("a", "DU"), ("b", "DU"), ("c", "DU"))]   # -> 0.781
```

Here 78% of the PFDavg is the undetected failures' common cause.

### Detected failures that trip

By default a channel with a detected dangerous failure stays dangerous
until it is repaired. Where the logic takes a detected failure as a vote
to trip, pass `detected_trips=True`: the detected failures then leave the
dangerous diagram and count as safe ones.

```python
tripping = SafetyFunction(
    {"a": transmitter, "b": transmitter, "c": transmitter},
    k=2, beta=0.1, beta_detected=0.05, beta_safe=0.1, detected_trips=True,
)
tripping.pfh()                  # -> 2.8278e-07
tripping.spurious_trip_rate()   # -> 8.0258e-07
```

A channel holding an undetected failure is still counted dangerous while
a detected failure has it voting to trip, which is conservative: each
channel's chance of being dangerous is high by the factor `1 + λDD
MTTR`, the PFDavg of a vote one or two failures from the function's
(1oo1, 1oo2) by exactly `(1 + λDD MTTR)^(N - M + 1)` without common
cause, here `1.00024` and `1.00048`.

### Votes in series

Sensors, a logic solver and final elements are votes in series: the
function acts when each does, and trips when any does.
`SafetyFunction.series` draws them into one dangerous and one safe
diagram, so votes tested at the same times are not treated as independent
on average.

```python
valve = SafetyChannel(
    5e-6, safe=2e-6, repair=24.0, proof_test_interval=8760.0, element_type="A",
)
valves = SafetyFunction({"v1": valve, "v2": valve}, k=1, beta=0.05)
whole = SafetyFunction.series(function, valves)
whole.pfd_avg()   # -> 2.7774e-03
```

### Votes of votes

Some arrangements are votes of votes: four transmitters wired as two
pairs, each pair voting 2oo2 and the pairs 1oo2, act while either pair
has both channels working, which is not the 2oo4 vote of the four.
`SafetyFunction.vote(k, *functions)` votes on functions, each a vote, a
vote of votes or votes in series, and draws the whole into one dangerous
and one safe diagram. The function trips spuriously when `k` of the
functions voted on trip. A `beta` given to the outer vote is a cause
shared by every channel beneath it.

```python
pair_a = SafetyFunction({"a1": transmitter, "a2": transmitter}, k=2)
pair_b = SafetyFunction({"b1": transmitter, "b2": transmitter}, k=2)
pairs = SafetyFunction.vote(1, pair_a, pair_b, beta=0.05)
pairs                         # SafetyFunction(1oo2(2oo2, 2oo2); ...)
pairs.pfd_avg()               # -> 8.0068e-04
pairs.spurious_trip_rate()    # -> 7.9994e-10
four = SafetyFunction({c: transmitter for c in "wxyz"}, k=2, beta=0.05)
four.pfd_avg()                # -> 4.4284e-04   the 2oo4 vote
four.spurious_trip_rate()     # -> 2.3996e-09
```

IEC 61508-6's 1oo2D (two channels voting 2oo2 that degrade to the
channel without a detected fault, and go to the safe state on faults in
both or a discrepancy no diagnostic places) is not one of these, and is
not built: the annex's formulas weigh the detected failures by a factor
`K` that no openly available text defines.

## The SIL the architecture allows

Rates low enough reach any SIL on paper, so the standards also limit what
a vote may claim from its structure alone. Its **hardware fault
tolerance** (HFT) is how many dangerous failures it is sure to survive:
N − M for an M-out-of-N vote, so 0 for one channel, 1 for 1oo2 and 2oo3.
Diagnostics do not add to it. A table then gives the highest SIL, by one
of three routes.

**Route 1H** (`"1H"`; IEC 61508-2, clause 7.4.4.2, Tables 2 and 3) reads
the channels' safe failure fraction and element type. Type A is a simple
element: its failure modes are defined, its behaviour under fault is
known and its failure data are dependable. Anything else is type B.

| Safe failure fraction | A, HFT 0 | A, 1 | A, 2 | B, HFT 0 | B, 1 | B, 2 |
|---|---|---|---|---|---|---|
| below 60% | 1 | 2 | 3 | none | 1 | 2 |
| 60% to below 90% | 2 | 3 | 4 | 1 | 2 | 3 |
| 90% to below 99% | 3 | 4 | 4 | 2 | 3 | 4 |
| 99% and above | 3 | 4 | 4 | 3 | 4 | 4 |

**Route 2H** (`"2H"`; IEC 61508-2, clause 7.4.4.3) and **IEC 61511-1:2016's
Table 6** (`"61511"`; clause 11.4, as corrigendum 1 of 2016 prints it)
read the HFT and the demand mode alone:

| Demand mode | HFT 0 | 1 | 2 |
|---|---|---|---|
| low | 2 | 3 | 4 |
| high or continuous | 1 | 3 | 4 |

`architectural_sil` reads one cell, and a function's
`architectural_constraints(route, mode)` reads one for each of its votes
in series. The SIL claimed is the lowest of those and of the SIL the
PFDavg or the PFH reaches:

```python
from repyability import architectural_sil

architectural_sil(1, "1H", element_type="B", safe_failure_fraction=0.8)   # -> 2

claim = whole.architectural_constraints("1H", "low_demand")
claim.hardware_fault_tolerance   # {('a', 'b', 'c'): 1, ('v1', 'v2'): 1}
claim.sil_allowed                # {('a', 'b', 'c'): 2, ('v1', 'v2'): 2}
claim.sil_reached.sil, claim.sil_claimed   # -> (2, 2)
```

It matters most where there is no redundancy. One of these transmitters
tested monthly reaches SIL 3 by its PFDavg, and may claim SIL 1:

```python
from dataclasses import replace

single = SafetyFunction({"a": replace(transmitter, proof_test_interval=730.0)}, 1)
single.pfd_avg()   # -> 7.6959e-04
claim = single.architectural_constraints("1H", "low_demand")
claim.sil_reached.sil, claim.sil_claimed   # -> (3, 1)
```

**Channels that differ.** IEC 61508-2 gives elements in series the lowest
SIL among them, and elements in parallel the highest SIL among them plus
the HFT. A vote is read the same way however it is put together: every
set of channels that takes it down by failing together is read by its best
channel at the set's own tolerance, and the vote takes the least. Four type
B devices in three channels voted 1oo3, one channel of two devices in
series (safe failure fractions of 75% and 95%) and two of one (85% and
92%), may claim SIL 4, and SIL 2 without the third channel (the worked
example of M. A. Lundteigen's compendium for TTK4175, NTNU, chapter 9,
section 9.7.1.4):

```python
def device(name, fraction):
    unit = SafetyChannel(
        (1 - fraction) * 1e-7, safe=fraction * 1e-7, repair=8.0,
        proof_test_interval=8760.0, element_type="B",
    )
    return SafetyFunction({name: unit}, 1)

first = SafetyFunction.series(device("1", 0.75), device("4", 0.95))
three = SafetyFunction.vote(1, first, device("2", 0.85), device("3", 0.92))
three.architectural_constraints("1H", "low_demand").sil_claimed   # -> 4
two = SafetyFunction.vote(1, first, device("2", 0.85))
two.architectural_constraints("1H", "low_demand").sil_claimed     # -> 2
```

**What it does not judge.** The answer is a table's, read with the numbers
given. It says nothing of what an assessor also asks:

- the *systematic capability* of each element (how it was specified,
  designed, made and programmed), which caps the claim by itself;
- whether an element is of the type given, and whether every failure
  counted in `safe` is a safe one: a failure with no effect is not;
- the data. Route 2H wants field data collected to a standard, with the
  failure rates' uncertainty carried to a 90% confidence that the target is
  met, and IEC 61511 wants evidence of prior use or a certified device. The
  one condition of theirs that is a number is checked: Route 2H refuses a
  type B channel with a diagnostic coverage below 60%;
- the cases where a standard lets a lower tolerance be argued for.

## The simplified formulas, beside the exact values

IEC 61508-6 Annex B gives formulas for 1oo1, 1oo2, 2oo2, 2oo3 and 1oo3
votes (B.3.2.2 for the PFDavg, B.3.3.2 for the PFH).
`simplified_formulas()` evaluates them for the function's vote. With
`λD = λDU + λDD`, the channel's and the group's mean down times are

```text
t_CE = (λDU / λD) (T1/2 + MRT) + (λDD / λD) MTTR
t_GE = (λDU / λD) (T1/3 + MRT) + (λDD / λD) MTTR
```

and, for example,

```text
1oo1   PFDavg = λD t_CE                          PFH = λDU
1oo2   PFDavg = 2 ((1-βD) λDD + (1-β) λDU)² t_CE t_GE
                + βD λDD MTTR + β λDU (T1/2 + MRT)
       PFH    = 2 ((1-βD) λDD + (1-β) λDU) (1-β) λDU t_CE + β λDU
2oo3   as 1oo2, with 6 in place of 2
```

```python
simplified = function.simplified_formulas()
simplified.pfd_avg   # -> 1.1473e-03   2.2% above the exact 1.1227e-03
simplified.pfh       # -> 2.8839e-07
function.pfh(undetected_only=True)   # -> 2.8302e-07
```

The formulas are approximations, in four ways:

1. **First order in `λ T1`.** They keep the leading term of the exact
   value. With undetected failures alone and repairs in no time, the 1oo1
   formula `λDU T1 / 2` is high by `λDU T1 / 3` of the value; the error
   grows with the redundancy and with `λ T1`.
2. **Products of averages.** `t_CE t_GE` multiplies down times where the
   exact value averages the product of the channels' probabilities of
   being down. The two agree for the undetected failures (that is what
   `T1/3` is for) and differ in the terms that mix detected and undetected
   failures.
3. **Common cause and repair.** The formulas add `βD λDD MTTR`: the
   channels fail together and the vote is down for one repair. Channels
   that fail together are repaired one by one, and a 1oo2 or 2oo3 vote is
   back when the first enough of them are: the exact share of the detected
   failures' common cause is about half the formula's for 1oo2. And a vote
   one failure takes down (1oo1, 2oo2) has no common-cause term in the
   annex, where a shared cause takes one failure for two: `2 λ` is high by
   `β/2` for 2oo2.
4. **What the PFH counts.** The annex's PFH counts the function's failures
   that an undetected failure completes: it takes a detected failure to be
   answered by bringing the equipment to a safe state. `pfh()` counts
   every dangerous failure of the function, and
   `pfh(undetected_only=True)` what the annex counts. With diagnostics the
   two differ by much more than any approximation: here a detected failure
   completes about half the function's failures. If a detected failure
   does trip the channel, say so with `detected_trips=True`, and the PFH
   is that of the undetected failures alone.

For the transmitter above (`λDU = 2e-6`, `λDD = 3e-6`, `λS = 5e-6` per
hour, `T1 = 8760 h`, `MTTR = MRT = 8 h`), without common cause and with
`β = 10%`, `βD = 5%`, `βS = 10%`:

| Vote | β | PFDavg, exact | Annex B | gap | PFH, exact | of it, undetected | Annex B | gap to undetected |
|---|---|---|---|---|---|---|---|---|
| 1oo1 | – | 8.748e-03 | 8.800e-03 | +0.6% | 4.956e-06 | 1.983e-06 | 2.000e-06 | +0.9% |
| 1oo2 | 0 | 1.015e-04 | 1.035e-04 | +1.9% | 8.647e-08 | 3.459e-08 | 3.520e-08 | +1.8% |
| 2oo2 | 0 | 1.740e-02 | 1.760e-02 | +1.2% | 9.826e-06 | 3.930e-06 | 4.000e-06 | +1.8% |
| 2oo3 | 0 | 3.019e-04 | 3.105e-04 | +2.8% | 2.564e-07 | 1.026e-07 | 1.056e-07 | +3.0% |
| 1oo3 | 0 | 1.325e-06 | 1.372e-06 | +3.5% | 1.503e-09 | 6.012e-10 | 6.209e-10 | +3.3% |
| 1oo2 | 10% | 9.591e-04 | 9.683e-04 | +1.0% | 4.221e-07 | 2.279e-07 | 2.295e-07 | +0.7% |
| 2oo2 | 10% | 1.654e-02 | 1.760e-02 | +6.4% | 9.490e-06 | 3.737e-06 | 4.000e-06 | +7.0% |
| 2oo3 | 10% | 1.123e-03 | 1.147e-03 | +2.2% | 5.647e-07 | 2.830e-07 | 2.884e-07 | +1.9% |
| 1oo3 | 10% | 8.773e-04 | 8.799e-04 | +0.3% | 3.508e-07 | 2.003e-07 | 2.005e-07 | +0.1% |

At these rates (`λDU T1 = 0.0175`) the formulas are a few percent high,
which is the safe side. They are not always close. A channel ten times
less reliable (`λDU = 2e-5` per hour, nothing else) gives

```python
worn = SafetyChannel(2e-5, repair=8.0, proof_test_interval=8760.0)
voted = SafetyFunction({"a": worn, "b": worn, "c": worn}, k=2)
voted.pfd_avg()                       # -> 2.4808e-02
voted.simplified_formulas().pfd_avg   # -> 3.0835e-02   24% high
voted.pfh()                           # -> 7.9104e-06
voted.simplified_formulas().pfh       # -> 1.0531e-05   33% high
```

### A published worked example

The 61508 Association's workshop slides "SIL Calculations: Practical
Guidance in the use of IEC 61508-6:2010" (I. Dolan, 2024, openly
available at 61508.org) work Annex B's formulas through a HIPPS function:
2oo3 pressure transmitters, 2oo3 input modules, 1oo2 processors and
output modules, and 1oo2 valve assemblies, proof-tested yearly. Their
subsystem PFDavg values, on slide 11 as given, on slide 14 with the 2oo3
votes' betas times 1.5 (IEC 61508-6 Table D.5), and on slide 21 with
proof test coverage, are each reproduced by `simplified_formulas()` to the
three figures printed (taking MRT as the MTTR, which the slides do not
state, and T2 as 10 years for slide 21, which reproduces all five):

| Subsystem | Slide 11 | formulas | exact | Slide 21 (PTC) | formulas | exact |
|---|---|---|---|---|---|---|
| Transmitters, 2oo3 | 2.36e-04 | 2.3576e-04 | 2.3538e-04 | 6.76e-04 | 6.7606e-04 | 6.6926e-04 |
| Input modules, 2oo3 | 6.97e-07 | 6.9668e-07 | 6.8357e-07 | 1.21e-06 | 1.2107e-06 | 1.1910e-06 |
| Processors, 1oo2 | 5.34e-07 | 5.3395e-07 | 4.8196e-07 | 6.12e-07 | 6.1158e-07 | 5.5947e-07 |
| Output modules, 1oo2 | 6.68e-07 | 6.6846e-07 | 6.3313e-07 | 7.76e-07 | 7.7642e-07 | 7.4092e-07 |
| Valve assemblies, 1oo2 | 1.05e-03 | 1.0488e-03 | 1.0261e-03 | 2.71e-03 | 2.7138e-03 | 2.5979e-03 |

The exact values are 0.2% to 11% below the formulas. The processors' gap
is the third way above: their detected failures' common cause is a fifth
of the value, and the formula counts a whole MTTR where the vote is back
at the first of two repairs. The slides give no PFH; the PFH formulas
follow Lundteigen and Rausand's slides on the PFH (NTNU, chapter 9,
slides 31 to 34), which write them out term by term as the code does.

A proof test that can miss (`proof_test_coverage` PTC, everything found
every `full_test` T2) takes `PTC T1 + (1 - PTC) T2` in place of `T1` in
the down times and the common-cause term (B.3.2.5), as slide 18 writes
it, and as Rausand and Lundteigen's slides on imperfect proof testing
(NTNU, chapter 11, slides 13 to 18) write each koon formula out. The PFH
takes the same down times; no published number checks that, and against
the exact values it holds as far as the substitution does:

- **One failure from the function's** (1oo2, 2oo3), the PFH is the rate
  times the chance that another channel is down, whose average is what
  the substitution gives: the formula is right to first order, its gap
  to `pfh(undetected_only=True)` falling tenfold with the rate (0.25%
  for 1oo2 at `λDU = 2e-7`, PTC = 90%, T2 = 5 T1, and 0.025% at `2e-8`).
- **Two other channels down at once** (the PFDavg of 1oo2, the PFH of
  1oo3), the formula takes the square of the average wait where the
  exact value averages the square of the wait, which is longer after a
  missed failure: the formulas are high by `T_eff² / (3 E[w²])` however
  small the rate, 10.1% for PTC = 90% and T2 = 5 T1.

The spurious-trip rate's rare-event form (`N λS` for 1ooN, `2 λS² MTTR`
for 2oo2, `6 λS² MTTR` for 2oo3, plus `βS λS` where two failures are
needed) is within 0.01% of the exact rate here without common cause. With
it, a 1ooN vote's exact rate is lower, as a shared cause trips once where
`N λS` counts it N times: 9.50e-06 against 1.00e-05 for 1oo2.

```python
pair = SafetyFunction({"a": transmitter, "b": transmitter}, k=1, beta_safe=0.1)
pair.spurious_trip_rate()                       # -> 9.4993e-06
pair.simplified_formulas().spurious_trip_rate   # -> 1.0000e-05
```

## Uncertain rates

A failure rate is an estimate. `measure_uncertainty(measure,
uncertainty)` draws the rates from distributions (or a fitted life from
its fit) and gives the PFDavg, the PFH (`"pfh"` or `"pfh_undetected"`)
or the spurious-trip rate of each draw, as an `UncertaintyResult`.
Channels sharing a cause are one population, drawn alike:

```python
from scipy import stats

rate = stats.gamma(3, scale=1 / 1.5e6)   # 3 failures in 1.5e6 hours
result = function.measure_uncertainty(
    "pfd_avg", {("a", "b", "c"): {"dangerous_undetected": rate}},
    n_draws=50, seed=1,
)
result.nominal          # -> 1.1227e-03
result.interval(0.9)    # -> (3.300e-04, 3.019e-03)
```

A vote's common-cause fractions are drawn too, under the tuple of the
vote's channels (`levers()` lists the votes): `{("a", "b", "c"):
{"beta": stats.beta(2, 18)}}`. A beta drawn takes the channels beneath
it alike, so their rates are drawn as one population or not at all.

## Levers

`levers()` lists what a what-if can move, each a `Lever` with its value
and range: each channel's rates, repairs and proof test (keyed by the
channel, or by the tuple of channels sharing a cause, which move
together), a model's parameters in place of a rate, and each vote's
betas (keyed by the tuple of its channels). `with_levers` builds the
function with them moved; a proof test interval takes the full test with
it, every so many tests as before.

```python
tests = (("a", "b", "c"), "proof_test_interval")
sooner = function.with_levers({tests: 4380.0})   # tested every six months
sooner.pfd_avg()   # -> 5.0242e-04, from 1.1227e-03
```

## Saving

`to_dict()`/`from_dict()` and `to_json()`/`from_json()` save a function
(its votes, how they are joined, and each channel once, its models in
surpyval's format) and rebuild it through its constructors.

## How each value is worked out

`function.analysis_routes()` says, without running anything, whether each
result is exact, numerical or refused, as the diagrams' own reports do.
The simplified formulas are refused, with the reason, for a vote the annex
has no formula for, channels that differ, a life with no constant rate,
votes in series and votes of votes; the exact values hold for all of
those.

```python
function.analysis_routes()["pfh"].route   # 'numerical'
```
