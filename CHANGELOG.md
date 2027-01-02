# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions have two parts, major.minor (until 0.10.1 they had three): from
1.0, a release that breaks compatibility raises the major number, and any
other release, fixes included, the minor. A third part marks a small
release between minors that only adds (0.19.1).

## [Unreleased]

### Added
- **More of what a diagram gives is proven**, in
  [Lean](https://github.com/derrynknife/RePyability/blob/main/docs/proofs/lean/README.md):
  how long a diagram lasts (its reliability over time, its mean life, its
  failure rate, and groups or diagrams within it), that the lists of minimal
  path sets and cut sets have every set and no other, and that common-cause
  groups are worked out right, in each of the ways that the package has,
  counting how many of a large group's members are struck among them.
  `scripts/check_against_lean.py` now also compares the package's lists, counts
  and common causes with a calculator that is proven right, on thousands of
  random diagrams. It found the first fault below.
- **Parts that wear, and that affect each other, are worked out in a
  `RepairableRBD`**, where there are a few of them: their availability, in the
  long run and over time, with the costs, the events, the importances and the
  slopes that come from it. Until now each of these was simulated as soon as
  one life was not exponential, or one repair:
  - parts that share **limited repair crews** (`repair_crews`, `call_out`,
    priorities), and a **crew delay** of any kind, a fixed time too;
  - parts that **load each other** (`Cascade`), or that **stop or fail for want
    of a supply** (`FunctionalDependency`);
  - parts that **shocks** fail together (`Shocks`), and a common-cause group of
    exponential lives (`BetaFactor`, `MGL`, `AlphaFactor`) whose repairs are
    not exponential, where failures are revealed. Such a group's first failure
    is worked out too;
  - any of these together.

  How far each life and each repair has gone is followed beside which parts are
  down, more and more closely until two levels agree, or the value is refused
  and the error names the simulation. Two or three parts take up to some
  seconds, and a long-run value of four that all differ, or of seven alike, up
  to some ten
  ([how many](docs/guide/repairable.md#how-many-components-that-wear)).
  `analysis_routes()` says which values may be refused. `parameter_sensitivity`
  warns of a slope so small beside its value that it is known less well, and
  says how well.

### Changed
- **First failures and standby groups of lives or repairs that are not
  exponential** are followed in stages that rounding no longer moves. Values
  change by up to about 1e-4 of themselves, a tenth of what they are right to.
- **The shared causes of an `MGL` or `AlphaFactor` group strike independently
  by default.** Each specific set's `Q_k` is now a basic event of its own, as
  fault tree programs and the Open-PSA format take it
  (`shocks="independent"`, which was an option). Until now one shared cause at
  most struck a group (`shocks="exclusive"`, still there to ask for). That is
  what the published formulas (NUREG/CR-5485) say of up to three members. Of
  four or more they let two causes strike that share no member, such as one
  that fails `a` and `b` and another that fails `c` and `d`. Leaving those out
  gave too low a probability of failing where only a whole group's failure
  fails the system. For four units of which any one is enough, each failing
  with 0.01, against the published formula: `MGL(0.1, 0.3, 0.3)` was 0.2% low
  and is 0.2% high, `MGL(0.1, 0.1, 0.1)` was 2.3% low and is 1.1% high, and
  `MGL(0.1, 0, 0)`, whose causes fail pairs alone, was 66% low and is 2.4%
  high.
  - The values of groups of three or more change a little: 0.010192 for
    0.010219 in the guide's 2-out-of-3 group. A `BetaFactor`, a group of two,
    a split of the failure rate and a `RepairableRBD`'s groups give what they
    gave.
  - A saved diagram or tree keeps its meaning: a file of 0.23 or before whose
    group does not say how its causes combine is read as exclusive. New files
    always say.
  - An `MGL` or `AlphaFactor` group of three or more can be written to
    Open-PSA as it is.
- **Exclusive shared causes whose probabilities add up to more than 1 are
  refused** (`shocks="exclusive"`, members that fail often, and a large shared
  part). There is no such group, and its values could pass 1 or fall below 0.
  The error says to take independent causes, or to split the failure rate.
- **A common-cause group of an `MGL` or `AlphaFactor` model takes up to 16
  members**, the largest group that published estimates of their parameters
  cover (INL/EXT-21-43723, for groups of 2 to 16), and a larger one is refused
  when the diagram or tree is built. It has a cause for each set of its
  members, which would fill the memory. A `BetaFactor`,
  which has one shared cause, takes any number.
- **Large common-cause groups are worked out by how many of their members the
  causes strike**, and not which: the causes treat the members alike. A group
  of 16 takes some thousandths of a second at each time, and so do several
  groups across the same parts of a diagram or tree but for the largest: three
  of 16 take some hundredths. The values are the same. Where that would still
  be too large, as for five groups of 16 across the same parts, the groups are
  refused. The error names them, and `analysis_routes()` says so beforehand.
  - **So are those of a `RepairableRBD`** whose members are alike (the same
    repairs and tests): how many of them are down. Groups of up to 16 are worked
    out in hundredths of a second, in the long run and over time, with their
    importance measures. Until now a group of ten took a second or two, one of
    12 minutes, and one of 15 or more was refused. Where their tests or repairs
    of hidden failures take time it is seconds, where a group of five took most
    of a minute and one of eight was refused. Members that are not alike, as
    those tested at different times, are told apart, up to 14 of them.
  - **So are those of a capacity distribution**, in the long run and over time
    too: a group of 16 takes some hundredths of a second, where one of 12 took
    minutes. Many pairs across the same lines are quicker too. Groups that would
    keep more than eight million numbers
    (`repyability.rbd.capacity.MOST_NUMBERS`), as four of 16 across the same
    lines, are refused.
  - How a jump of the availability is split between the members
    (`availability_rate`, at a group's tests) is worked out by how many alike
    ones have been tested, so it is no longer refused for more than twelve of
    them.

- **Systems whose parts share limited repair crews are worked out much faster,
  and for more parts.** Seven parts and one crew (13,700 states of parts and
  queue) took one to three seconds a value, and take a tenth of one. Up to
  200,000 states are followed, where 15,000 were: eight parts and one crew
  (109,601 states) take a second.
  - Past that the longest queues are left out, where that is known to put no
    probability off by more than 0.05% of that of the rarest event a value
    turns on: ten parts and two crews take a third of a second, twelve and two
    some one and a half. `analysis_routes()` says so, and how many are followed
    down at once. A system too heavily loaded for that is refused, as is
    `crew_states` or a capacity of more than 200,000 states
    ([how large a system the crews may have](docs/guide/repairable.md#how-large-a-system-the-crews-may-have)).
  - **`parameter_sensitivity` takes one more solution**, for the long-run
    availability's slopes in every life, repair and delay at once: half a second
    for the seven parts, where it took more than a minute.
  - **Lives of any shape are taken in the long run** where every repair is
    exponential, all at one rate, and no job goes first: only their means
    count there.
  - Every value is as it was, to rounding, and a small one keeps its digits
    under any load: with repairs a thousand times as long as the lives, what
    was left was off by some per cent. A chain that settles too slowly, as
    where repairs take ten thousand times as long as lives, is refused. An
    importance over time that is 0 is exactly 0.
- **surpyval 0.37 is the least RePyability runs with** (it was 0.36). What it
  changes for the models you give: more data that have no best fit are refused
  when they are fitted, and a model's `mean()` follows its parameters when they
  are changed by hand. RePyability's own values of a model are as they were.

### Fixed
- **With surpyval 0.37, blocks given one fitted model are drawn as one again.**
  0.37 leaves part of a fit until it is first asked for, which RePyability took
  for a change of the model: each block had a copy of its own, drawn apart from
  the others, and so the band of the first diagram built around a new fit was too
  narrow (by a quarter, for two pumps in series). Values without a band were
  right.
- `optimal_on_condition_interval` to an extremely small `target_failure_rate`
  (1e-300, say) ends with surpyval 0.37 too, which rounds chances that small a
  little more coarsely.
- **A band no longer takes a parameter as known where its fit could not say how
  well it is known.** In a regression with weights (`w`), a coefficient that one
  unit alone tells of has no standard error (surpyval 0.37 says so, where 0.36
  gave one that was far too small). Such a fit is now left out of a band drawn
  by default, or refused by `"fit"`, with the reason, as is one of which too few
  weighted units tell, and one with a covariate that the others determine. A
  regression fitted by `how="MPS"` or `"MOM"`, which 0.37 adds, is named as left
  out too.
- **From today's state, what a test found of one member of a common-cause
  group says how likely the others are to have failed**, in the exact values
  and the simulation alike. A member found failed may have been struck by a
  cause that struck the others too, and one that has worked all along was
  struck by none. Both were left out, which is on the unsafe side just after a
  failure is found: of two valves that share a tenth of their failures
  (2e-6 an hour), last tested 8,000 hours ago, one found failed today, the
  other has failed with a chance of 0.114, and 0.016 was given. With one
  found working it is 0.0143, and 0.0159 was given. Each member's own expected
  failures go by the same chance. States that cannot be together (one member
  failed by a cause that would have failed another, which worked on) are now
  refused.
  - Seeded simulations that start a group whose failures are hidden from its
    members' states give other draws than before, where the group has more
    than one shared cause or a member is down.
- **A state's fields are used or refused.** Some `NodeState` fields were taken
  without a word and made no difference. Calls that ran, and gave the wrong
  answer, now raise a `ValueError` that names the component and says what to
  give instead:
  - **In a `NonRepairableRBD`**, `down_for`, `maintenance`, `since_scheduled`,
    `stationary`, `virtual_age` and `due_in`, in every method that takes a
    state. Nothing there is repaired, replaced or tested. A unit of
    `NodeState(age=500, virtual_age=300)` was taken as 500 hours old: give
    `age=800`.
  - **A unit's own model in the uncertainty of a `RepairableRBD`.**
    `point_availability_uncertainty`, `mission_availability_uncertainty`,
    `expected_npv_uncertainty` and `uncertainty_importance` took a
    `NodeState(model=...)` as certain, so their ranges were too narrow. They
    refuse it, as a `NonRepairableRBD`'s uncertainty methods do.
  - **A component tested for hidden failures, given one of its two times.**
    What may have failed unseen depends on how long ago it was last tested
    *and* on when it was put in. A valve last tested 12,000 hours ago, given as
    `NodeState(since_scheduled=12000)` or as `NodeState(age=12000)`, was taken
    as known to be working now: an unavailability of 0, and not of 0.018. The
    first is refused when the state is made, for a block replacement or an
    inspection too, where the unit was taken as new; the second by the analysis,
    which knows that the component is tested. Give both. `age=0` still says that
    a unit was put in just now, between two dates.
  - **`plan_vs_actual(start_state={"a": "stationary"})`** took the component as
    new at the plan's start. It is refused, as with `NodeState(stationary=True)`.
- **A tested unit that may be dead on arrival, put in at its very last test**
  (`NodeState(age=a, since_scheduled=a)`), gave impossible simulated results: a
  dead one was found by the test before the start of the run, so that the
  availability could come out above 1. It now waits for the next test, as in
  the exact values, which were right.
- **`availability_rate` of a system with a hidden common-cause group was wrong
  after a test that takes time or whose repairs do**, where the repairs follow a
  Weibull, a Gamma or any other uneven time, or take a fixed time after a test
  of a random one. The repairs that end were left out, so the rate could even
  have the wrong sign. The availability itself was right. And at the very time
  of a test the rate is now the one just after it, as everywhere else.
- **A `NonRepairableRBD` with a large common-cause group could run on and
  fill the memory**: with the default model of nine members or more of
  which up to about three are needed, as a 3-out-of-9 vote. Groups of ten or
  more in a `FaultTree`, and groups whose causes exclude each other, were slow.
  They take some thousandths of a second now (see above).
- The same with a `Shocks` process that reaches nine or ten parts of which a
  few are needed: nine took 5 GB or ran out of memory. Ten take a second or
  two. So do ten that are drawn in more than one place, as in a ring of which
  some neighbours are needed, which was refused as too meshed.
- A diagram's risk achievement worths took as long as working the diagram out
  once for each component. They take one pass now: two seconds for the 1,033
  components of ten parts that shocks fail, where they took minutes.
- A core given to its minimal path sets, as one with few of them is, could
  likewise take all the memory where the sets are long, or fail with a
  `RecursionError`. Past 25 million steps, about a gigabyte
  (`repyability.rbd.shannon.STEP_LIMIT`), it is now worked out from its decision
  diagram, or refused where that is too large as well.
- Common-cause groups of an `MGL` or `AlphaFactor` model whose causes exclude
  each other (`shocks="exclusive"`, the default until now) and that leaves
  out a shock (a `gamma` of 0, say), many of them across the same trains,
  where the members next to never fail (a probability below about 1e-8): two
  causes were taken to happen together now and then, which gave three trains
  1.2 times their probability of failing (1.15e-17, and not 9.6e-18). They
  are worked out exactly.
- `structure_summary()` said that its counts of path sets and cut sets were
  only upper bounds (`counts_exact` was `False`) where a component is drawn in
  more than one place. They are exact there too, which is now proven, and
  `counts_exact` is `True` whenever the counts are given.

## [0.23] - 2026-12-31

A fault in 0.22 to know of, and exact answers for more systems. **If you used
0.22 for a standby pair whose spare runs, or ages, while it waits, ask for its
long-run values again.** Where repairs are short beside the lives and a few of
them take far longer than the rest, as log-normal repair times do, its
unavailability and failure frequency were up to a quarter too low, with a
warning that named a far smaller error, or none. 0.21 was right, and so is
0.23. A diagram drawn with two components in parallel was never affected.

The accuracy standard is now version 2: where a warning says how far off a
result may be, the result is held to that. `python -m
repyability.tests.accuracy` checks the package against it before every release:
for this one, 90,813 results of 716 problems, none of them missed.

A diagram whose parts are not repaired is now worked out in nearly every case
that was simulated: standby with several units operating and spares that
differ, and units that differ and share a load. So are, for repaired systems,
repairs and maintenance that undo only part of the wear, loads that change with
the calendar, the first failure of systems with tests, planned replacements and
standby groups, and standby groups of three units or more. For spares over
several bases: how hard each works its systems, demand that falls while they
wait, and sub-systems. Several of the methods are proven in Lean
(`docs/proofs/lean`).

A model changed in place after a diagram was built no longer gives a mixture of
old and new answers: a diagram holds a copy of each model that it is given.

0.23 refuses the two things that 0.22 warned of: stops on dates for a life that
names no unit, and a forecast given a site's policy that was timed from another
day. It deprecates nothing. surpyval 0.36 is the minimum (it was 0.35).

### Added

- **One table of every kind of node, and how it is worked out**: exact,
  numerical or simulated, for diagrams that are repaired and that are not
  (`docs/nodes.md`, and "How each node is worked out" on the documentation
  site). It is made from what `analysis_routes()` says, and a test keeps it so.
- **Maintenance by age that restores a unit only partly, worked out.** A
  `"preventive"` spec with a `"restoration"` or a `"restore_to"`, under the
  `"age"` policy, with a `"replace_every"` or without, where a failure is
  repaired as new: its availability, failures, costs and importances, over time
  from new and in the long run, its spares (with tasks that take no time or a
  fixed one) and its best interval were refused, and only simulated. How old the
  unit is after its tasks does not depend on chance, so its life is one phase
  after another, which is proven in Lean (`docs/proofs/lean`). A pump overhauled
  every 4,380 running hours, each overhaul leaving 30% of the wear and every
  third replacing it, costs 16,763 a year over ten years and 17,314 in the long
  run, and is best overhauled every 4,223 hours. `availability()` and `cost()`
  give the worked-out means for it by default, as they do for any other unit
  that is worked out. On the calendar or on condition, with a `"repair"` of its
  own, for the first failure or from a state it is simulated as before.
- **Warm spares with several units operating.** A `StandbyModel` with `k` of
  two or more, a `dormancy_factor` above 0 and spares all alike (one life
  model, one chance of switching in and one of starting) has a reliability,
  a mean life and a density, worked out in a fraction of a second. It had
  none, and only simulations took it. The units that start operating may
  differ. Each operating position can be followed by itself, whatever the
  lives: that is proven in Lean (`docs/proofs/lean`). A diagram with such a
  group is worked out too, and its `mean()` needs no `mc_samples` (which it
  refuses, as any exact mean does; `method="simulate"` still takes them).
- **Several units operating with spares that differ.** The spares of a
  `StandbyModel` need no longer be alike to have a reliability, a mean life and
  a density, cold, warm or hot, each with its own chances of switching in and
  starting. Until now only two units operating with cold spares had one. They
  are worked out in one of two ways, by the units' lives:
  - With two or three units operating, each unit's life is written as a sum of
    some 15 to 45 exponentials of its own. Exponentials have no memory, so
    linear equations then follow the arrangement. It takes up to 43 spares
    behind two units and 16 behind three: some five seconds for five spares, ten
    for twelve behind two units, and half a minute for ten behind three. The
    lives may be of any kind without a guaranteed period, a step or an end that
    isn't all but fixed (a Weibull's shape up to about 3, or up to 5 for one
    unit). That such sums come as close to the lives, and to the answer, as is
    wanted is proven in Lean (`docs/proofs/lean`); how close they came is
    checked each time by working it out again with closer ones, and a warning
    says so if it isn't close enough.
  - Otherwise, and with any number of units operating, with up to five spares:
    given when each unit that has failed did, the units are independent, so the
    lifetime's distribution is an integral over those times. That is proven in
    Lean, for the arrangement as the simulation draws it. It takes about a second
    for up to three spares, some ten seconds for four and some minutes for five,
    and longer where units have guaranteed periods (a minute or two for three
    spares and six such units). With two units operating there may be more than
    five.

  What is still simulated: four or more operating with more than five spares
  that differ, or three where a life has a guaranteed period, a step or an end,
  or is all but fixed; three or more operating with units whose life has steps
  or starts or stops all at once (a fixed length, a Uniform); or with so many
  guaranteed periods that it would take hours (four spares and more than about
  three such units, five and more than about one). Units that differ and whose
  lives are all but fixed (a spread of a fifth or less) may warn: their least
  likely values are then off by more than the standard. So may about one group
  in eight with three operating where every life is nearly fixed (Weibulls of
  shapes between 2.2 and 3.3).
- **Units that differ and share a load.** A `LoadSharingModel` of units that
  are not alike has a reliability, a mean life and a density where it can lose
  up to five of them, of any lives, worked out in the same way and as proven:
  about a second where up to three may be lost, some five where four may, and
  half a minute or more where five may. Units with Exponential baselines have
  exact ones however many may be lost, by a Markov chain of which are left (up
  to 200 states). Only other groups that can lose more than five are still
  simulated. So a `NonRepairableRBD` with a group of either kind has every
  exact analysis that its other nodes allow, and its `mean()` needs no
  `mc_samples`.
- **Repairs that undo part of the wear, worked out.** A component's `"repair"`
  by Kijima I, `q` below 1, now has its values over a window from new
  (`point_availability`, `expected_failures`, `expected_cost` and the others) and,
  replaced at its `N`-th failure or at an age, its long-run values and its best
  age. By Kijima II it has its long-run values, never replaced or replaced at its
  `N`-th failure, in closed form for a Weibull life. Only simulations took them,
  minimal repair apart. They hold for any life and any repair times, and what
  they rest on is proven in Lean. A fitted `GeneralizedRenewal` gets them too.
  The guide's pump, repaired by halves, is up 0.8524 of its first year. So
  `availability()` and `cost()` of a diagram whose units are repaired by Kijima I
  give the worked-out means by default, as they do for any worked-out diagram.
- **Bases that work their systems harder.** In `spares_front` and
  `spares_allocation`, a part's `"demand_rate"` may be given by base, and its
  `"demand_factor"` (one number or by base) multiplies the demand that the
  diagram's lives give. With the south base of the guide's fleet flying twice
  as much, the stock for 95% costs 332,000 and not 246,000.
- **Demand that falls while systems wait.** `spares_front` and
  `spares_allocation` take `waiting_demand`: `"part"`, where a system asks for
  no more of a part it waits for, or `"system"`, where one that waits for any
  part is down and asks for nothing. By default (`"full"`) the demand goes on,
  as before. The guide's stock for 95% gives 0.9578 so, 0.9618 with `"part"`
  and 0.9648 with `"system"`.
- **Spares over bases for systems with sub-systems.** `spares_front` and
  `spares_allocation` take a diagram with nested `RepairableRBD`s, their parts
  named `(node, component)` as elsewhere.
- **A front by availability that is sure to be the best at one base.**
  `spares_front(objective="log-availability")`, for systems that need every
  part: no stock at a point's spend or less is more available. With several
  bases it is the product of their availabilities that is the best, not the
  fleet's mean.
- **A shelf of spares with more kinds of maintenance.** A component's
  `"spares"`, and `spares_stock(method="simulate")`, take replacement on
  condition, maintenance groups, a shutdown's early renewals, and tested units
  with repair crews, which were refused. A unit found due waits for its spare
  running; a stop renews early only the units whose spares are on the shelf; and
  a crew leaves a failure that its test has found while the spare is on its way.
- **Shelves of spares and sub-systems.** A sub-system's component draws on a
  shelf whatever its own tasks, tests or crews, at any depth, and one shelf
  serves components at several levels: `spares_stock(method="simulate",
  parts={"pump": ["p", ("skid", "p1")]})`.
- **Shelves of spares on the compiled engine.** With numba, the shelves of a
  system's own components, plain or under age or block replacement, are
  simulated compiled, to the same results: 5 to 19 times as fast as in Python on
  three diagrams of 2 to 40 components.
- **The first spares for a base that is never up.** Where a base waits for two
  parts in every system it has, no one part's spares bring one back, and the
  front by availability ended with an error. It now takes a step of several
  parts at once.
- **The first failure of systems with tests and planned replacements, worked
  out.** `first_failure_sf` and `mean_time_to_first_failure` take components
  tested at an interval (on the same dates or staggered, by tests that take
  time or can miss a failure) and components replaced at an age, on block
  dates or at given times, in no time or in one that is fixed or varies.
  Both refused them until now, and asked for a simulation. Any lives and
  repairs do, units dead on arrival or that never fail among them, and so do
  common-cause and standby groups beside them. Two pumps, each lasting 20,000
  hours or so (Weibull, of shape 3) and mended in a day, fail together once in
  5.2 million hours on average; replaced every 4,000 hours in no time, once in
  4.1 billion; and with 8 hours off line for each replacement, once in 123
  million, as nearly every failure of the pair is then one pump failing while
  the other is being replaced. Planned work that takes the system down is no
  failure of it. A redundant part of more than two or three such units is
  mostly refused, as is a value that does not settle to `rtol`.
  `analysis_routes()` calls the way `"dates"`.
- **Standby groups of three units or more, and with more than one needed, of
  any lives and repairs, worked out**, in the long run and over time, and load
  sharing likewise. They were simulated until now, as was a warm pair whose
  switch can fail over time. Of three pumps of which two must run (Weibull
  lives of 8,000 hours and shape 2.5, lognormal repairs of 120 hours) with the
  third cold, fewer than two run 0.0469% of the time, and it happens 0.054
  times a year. Each life and repair is followed in a few stages, closer and
  closer until two answers in a row agree to 0.1%; a warning says how far
  apart they were where they do not. More units than some three or four, units
  dead on arrival and lives of a fixed length are refused as before. What
  could be worked out before is worked out as it was, to the last bit, and
  `availability()`, `cost()`, `compare()` and the others that simulate by
  default simulate these groups as they did, as following one over time may
  take a minute: ask for the worked-out value (`mission_availability`,
  `expected_events`, `expected_cost`, ...).
- **The first failure of a system with a standby or a load-sharing group of
  units that wear** is worked out too (`first_failure_sf`,
  `mean_time_to_first_failure`), from new: 18.7 years on average for the three
  pumps above. So is one with a `Shocks` group whose members wear.
- **The method for a diagram's reliability is proven, by machine.**
  [docs/proofs/lean](https://github.com/derrynknife/RePyability/blob/main/docs/proofs/lean/README.md)
  proves in Lean that how RePyability reduces and works out a diagram gives,
  for every valid diagram of independent parts at one moment, exactly what
  adding up every combination of working and failed parts gives. The proof is
  of the method, not of the Python, so `scripts/check_against_lean.py` compares
  the package with a calculator proven right in the same place, on 7,200
  random diagrams, before each release. The package itself does not need Lean.
- **How sure an event tree's total risk is.**
  `EventTree.expected_consequence_uncertainty()` gives the spread of the
  expected consequence, and of each outcome's part and share of it, over
  plausible values of the tree's numbers, drawn as
  `outcome_frequencies_uncertainty()` draws them.

### Changed

- **The accuracy standard is now version 2: a warning is held to what it
  says.** Until now a result that came with a warning was held to nothing. Where
  every warning says how far off the result may be ("the last two solutions
  agree to 5e-05"), the result is now never more than ten times as far off as
  that, or it is a fault. The warning about the standby pairs below named less
  than a thousandth of the real error. The check has two new problems, of
  standby pairs whose repairs are log-normal, Weibull, gamma or a mixture,
  against closed forms: it had such pairs with repairs in exponential stages
  alone.
- **The cost and the best overhaul of a unit under imperfect repair are worked
  out, not simulated.** `Repairable`'s `cost`, `cost_rate`,
  `find_optimal_overhaul_interval` and `optimal_overhaul_policy`, of a surpyval
  `GeneralizedRenewal` (Kijima I or II), `GeneralizedOneRenewal`, `ARA` or
  `ARI` model, take the expected failures surpyval 0.36 works out, to about six
  digits, in a tenth of a second to a second, and the best interval is no
  longer one of 250 ages but the minimum between them.
  `is_simulated` is `False` for such a unit and its `analysis_routes()` say
  numerical. Give `mc_samples` for the simulation, whose results for a `seed`
  are as they were; a `seed` alone no longer simulates. The failure limits are
  simulated as before.
- **The values over time of a unit whose load changes with the calendar are
  worked out, not simulated.** A component with `"covariates"` (a schedule or a
  path, that ends or repeats), or on a duty plan or a demand plan that changes
  and with repairs that take time, now has a `point_availability`,
  `mission_availability`, `expected_events`, `expected_cost`,
  `failure_frequency`, `mission_capacity` and the rest, from new, where it is
  repaired as new and has no task, tests, maintenance group or shutdown. When a
  unit goes in depends on the past through the one before it alone, which is
  proven in Lean (`docs/proofs/lean`). `availability()` and `cost()` give those
  means by default for a system of such units, as for any other that is worked
  out, and `schedule.events_by_period` counts nothing by simulation; the
  simulations are as they were, and `control_variate=False` gives their own
  means. The long run, and anything else such a unit has, are refused as
  before, and the message says what is worked out.
- **surpyval 0.36 is the least RePyability runs with** (it was 0.35).
- The values over time of a unit repaired minimally, in repairs that take time,
  take a third to a quarter of the time where it fails hundreds of times: the
  sum over its failures ends once the rest no longer matters.
- `spares_allocation(budget=...)` spends the whole budget. It gave the front's
  last point within it, and left the rest, or bought nothing where the front's
  first step cost more. It now goes on with the best steps that what is left
  pays for, by every `objective`. The guide's fleet with 100,000 buys for
  100,000 and not 94,000. On 100 drawn fleets of two bases and two parts at
  prices from 1 to 39, by availability at 800 budgets, 742 buy the best there is
  and not 539, and the stock is 0.001 less available than that on average and
  not 0.034. `spares_front`'s points do not depend on the budget.
- `spares_front` and `spares_allocation` by availability, where a base waits for
  two parts in every system it has while another is up, spent on the other until
  nothing was left to gain there. A step of several parts at once is now weighed
  from the start, so these fronts and allocations change. (On 1,328 drawn fleets
  the front has more than before at 2.5% of the spends, by 0.26 on average, and
  less at 0.1%, by 0.06 at most.) Such a front takes longer (ten bases and ten
  parts, 11 s and not 5). Where one part's spares are enough to bring every base
  up, the front is as it was.
- A diagram, and everything else that takes models, holds a copy of each model
  it is given, so `diagram.reliabilities["pump"] is life` is no longer true,
  and neither is it of the models in `diagram.spec()` or a plan's `spec()`,
  which no longer equals the spec the plan was read from. A model read back
  from a diagram is the diagram's own: change the one you gave, not that one.
- A band drawn by default (no `uncertainty` given) warns of each part whose
  life or repair surpyval fitted to data another way than by maximum
  likelihood (`how="MSE"`, `"MPS"`, `"MOM"` or `"MPP"`). Such a fit has no
  covariance to draw from, so it is left as it was fitted and the band is too
  narrow; until now only the guide said so. The bands are the same.
- The values over time of a part replaced at an age and kept in service through
  an upgrade (`"replace_in_service": False`) take about a third to a sixth of
  the time: seconds, where a year of them took up to half a minute. The units
  first put in after the upgrade were followed in more groups than they need.

### Removed

Both warned in 0.22, and raise a `ValueError` that says what to give:

- **Stops on dates for a life that names no unit.** Given `now=`,
  `optimal_opportunity_policy`, `opportunity_policy_cost` and
  `optimal_next_replacement` no longer take the times of a life with no unit
  as hours. Give `unit=` (the unit the life was fitted in, such as `"days"`),
  or a model that carries it (surpyval's `unit=`). A life in a unit that is no
  time, such as km, needs a `plan=` to turn it into dates.
- **A forecast given a policy timed from another day.** `failures_by_period`
  refuses a site's policy (`calendar=`) that was worked out from another day
  than the forecast's start, or on another plan. Work the policy out with
  `now=` the forecast's start, and `plan=` its plan.

### Fixed

- **`is_analytically_solvable()` for a diagram too meshed to work out.** It
  said `True` where every node has a reliability of its own, though the
  structure is one that only the simulations take, so that `sf()` refused what
  the check had promised. It is now `False`, as is
  `structure_check["is_analytically_solvable"]`. A diagram that has such a
  diagram as a node was given as exact by `analysis_routes()` too, and refused
  when asked: the check, `get_non_analytic_nodes()` and the routes now say so
  beforehand.
- **The density of two units operating with cold spares, soon after a guaranteed
  period.** With `k=2`, two or more cold spares that differ and lives with an
  offset, the density of a `StandbyModel` (`df`, and the failure rates made of
  it) came out too high soon after the units could first fail: with a switch
  that works nine times in ten, 500 times at a hundredth of an hour past an
  offset of 30 hours, and still by half ten hours past it. The chance of having
  failed by then, itself next to nothing, was too high for the first half hour
  too. The reliability was right.
- **How fast a unit's availability changes, in its first instants.** Of a unit
  that may be dead on arrival, `availability_rate()` could be 0.2% off in the
  first billionth of an hour or so, on processors without AVX-512: which of its
  tables are fine enough to be blurred by rounding was told from how even their
  first steps are, and rounding may come out even.
- **Slopes long before the last time asked for.** `parameter_sensitivity()` at
  several times gave the slope of a chance a billionth of the largest asked for
  with it or less the rounding of that one: 0.02% of the slope, in the case
  found. Such times are now worked out by themselves.
- **Failures still to come from an age of a life that may never end.** Of a
  life with a share of units that never fail (`lfp_p` below 1), at an age that
  all but few of the others have failed by, the chance of failing soon after
  lost its digits, and came to 0 below about 1e-16. Those that do fail are now
  taken by themselves, so it keeps its digits.
- **Parts replaced at an age by work whose length has a heavy tail**, as a
  log-logistic of shape under 2 or a lognormal of a spread of 4 (most jobs
  short, a few hundreds of times as long): every value over time after the first
  replacement was wrong, in 0.21 and 0.22 alike, and so were those of a part
  replaced at an age that starts in such a repair, or can be dead on arrival
  and has such repairs. Each job was taken for one of exactly the average
  length, or followed in steps of hours to years. A part of `Weibull([1000, 2])` replaced at 500 h by work of
  `LogLogistic([10, 1.05])` was given an availability of 0.51 at 1,900 h, where
  it is 0.94. The long-run values, the simulation, and heavy-tailed repairs of
  parts with no replacement age were right.
- **A life, repair or replacement of infinite mean (a tail heavier still, as a
  log-logistic of shape 1 or less) has its long-run values.** They were nan, or
  contradicted each other, and one such part made the whole system's nan. A
  part whose mean life is infinite is up in the long run (availability 1,
  failure frequency 0), one whose mean repair is infinite is down (0 and 0), and
  one with both is refused, saying what to ask instead, as neither ever takes a
  settled share of the time. A tested part of such a life, refused after 20
  seconds, is worked out at once. `NonRepairable`'s own `mean_availability` and
  `failure_frequency` do the same.
- A life of shape under 1 replaced at an age no longer gives two numpy warnings
  from inside the package. Its values were right.
- `run_to_failure`, `scheduled_replacement`, `failure_finding`,
  `failure_finding_window` and `optimal_failure_finding_interval`, given the
  model of a life in place of a part, raised an `AttributeError` about the
  package's own names. They now say to give `NonRepairable(model)`.
- `spares_front(objective="availability")` could split a part's spares badly
  between bases where one is never up until it has several, as its first ones
  gain it nothing. With one part, whose every point is promised to be the best
  at its spend, a point of a drawn front gave 0.8106 where 0.8257 was to be had
  for the same money; 8 points of 665 were short, by up to 0.015. Every split
  is now weighed there. Other fronts are as they were.
- **Large diagrams refused as too meshed that are not.** The vertices of what
  the reduction leaves are decided in the cheapest of a few orders, and none of
  them kept to one branch before starting the next. A fourth now does, back
  from the output. Twenty bridges side by side, their edges listed a layer at a
  time, were refused and are now worked out in hundredths of a second; so are
  18 of 7,200 random diagrams (152 to 305 nodes) that a check against exact
  answers had to leave out. A diagram that was worked out before gives the same
  reliability, but for the last digit or so where the order changes.
- `core_structure` could return a core for a diagram that reduces fully: a vote
  whose inputs became alike only once another node was found never to matter
  was sometimes left as it was, depending on the order of the nodes. No
  reliability was wrong.
- With surpyval 0.36, a band from a fit that is not at a maximum of its
  likelihood (its `maximum` is `"unverified"` or `"no finite maximum"`) comes
  with one warning that names the component, or for `RepairOrReplace` the
  joint frailty model, and says what to do instead, given from your own line.
  surpyval 0.36 warns of such a fit's covariance, and its warning pointed at a
  line inside RePyability and named no component. No result changes.
- **With surpyval 0.36, a band could leave a fitted part out without a word.**
  Fitted with a share that never fails (`lfp=True`) or is dead on arrival
  (`zi=True`) where the data show none, a life now has that share at exactly 1
  or 0, the end of its range. RePyability took such a part for one with no
  uncertainty, so by default a band was the other parts' alone: two parts in
  series, of 40 failures each, had a 90% band on the reliability at 60 h of
  0.42 to 0.56, for 0.40 to 0.59. The share is now held at its end, where
  surpyval gives it no spread, and the rest of the fit is drawn, with a warning
  that says what the band leaves out. `"fit"` asked for by name, which
  refused such a part, draws it too. (With surpyval 0.35, whose fits stop a
  hair short of the end, the same band ended in an error.)
- The same, with every version of surpyval, of a renewal process whose
  restoration factor is fitted at the end of its range, as where repairs leave
  the unit as new: it was left out, and refused by name.
- By default, an offset fit is drawn from its refits to resampled data whether
  or not it has a covariance, which they do not need. surpyval 0.36 gives none
  to some fits whose search stopped at no maximum of the likelihood (1 in 14 of
  those we tried), which were left out.
- Any other fit by maximum likelihood that the default uncertainty cannot
  draw, as one that surpyval gives no covariance, or an offset fit to three
  failures, whose every refit fails, is now named in a warning, once for all
  the parts that hold it: the band is too narrow without it.
- `Repairable`'s expected times to failures, and its failure limits, for units
  that can stop failing for good (an `ARI` process whose intensity falls) are
  refused with surpyval 0.36's reason and with what to ask instead, where the
  message only said that the model "may be degenerate". Such a time is
  infinite; with surpyval 0.35 it was given as a number near 1e18.
- The search for the best overhaul of an `ARI` process stopped at 15 units of
  time, whatever the unit, with its warning that the cost was still falling
  there. It now goes to 15 times the mean time to the first failure, as for
  every other process.
- With limited `repair_crews`, a hidden failure (`"inspection"`) that no test
  was left to find took a repair crew and never gave it back, so with one crew
  nothing else in the diagram was repaired from then on. It happened after the
  last of a shutdown's given `"times"`, and with tests counted in operating
  time on a duty plan that ends. A hidden failure that no test would find
  before its component's `"upgrade"` held a crew in the same way until the
  upgrade, or put the upgrade off until a crew was free. None of these takes a
  crew now. A pump down for 173 h of a year was given as 613 h beside such a
  spare, with one crew. Only the Python simulation was wrong, since 0.21;
  every other seeded result is the same.
- **A tested unit dead on arrival, on a duty plan that changes over time,
  counted too little downtime** in a simulation by the Python loop (since
  0.20): put in at a test, it was often found by that very test instead of the
  next. A valve of Weibull life (3.5 h, shape 2), 1 in 4 dead on arrival,
  tested every 0.7 h and renewed in no time, on a plan of 0.9 of the time and
  then 0.3, was down 1.77 h of 14 (2,000 simulations), for 2.02 h by hand.
  numba's loop had it right, and the two now give the same results to the last
  bit. So too where a repair of a fixed length ends at a test. Repaired
  imperfectly (from 0.21), such a unit is as new after its repair there as off
  a plan: it was sometimes given a tiny age, and so was never dead again.
- The same of a tested unit that fails so soon after it is put in that only
  rounding tells it from then, on a plan or off one, in both loops and in
  every version so far. It takes a very small shape for that: of 0.05 (scale
  50 h, tested as above), 0.80 h down of 14 where the exact value is 0.99 h.
- **The age of a unit repaired imperfectly, counted on the calendar on a duty
  plan that changes** (since 0.21), was worked back from its operating time,
  which cannot say when in a stretch at no duty the unit was put in. It was
  replaced too soon, or again and again at one instant, and the simulation
  never ended. It is now its time in service since it was renewed, as off a
  plan, for age replacement, a calendar policy and a renewal in a shutdown.
  Replaced every 100 h of the calendar on 60 days of 8 h run and 16 h stood, a
  unit had 14 replacements by 1,399 h, and now has the 13 that fall due.
- **A unit repaired imperfectly and replaced at a shutdown once
  `"older_than"` an age** had that age started again by each repair, on a plan
  or off one (since 0.17), and so was hardly ever replaced: one failing every
  2 h on average, repaired as bad as old, with a shutdown every 7 h that
  replaces it from 10 h old, had 0.02 replacements by 28 h in place of 2. Its
  age is its time in service since it was put in as new.
- **The share of a life dead on arrival (`f0`) was left out of the simulation
  of a component that is also called on at set times or on a demand plan**
  (since 0.21): it was as the same component without it. A Weibull life of
  100 h and shape 2, 4 in 10 dead on arrival, failing 1 time in 5 at a demand
  every 30 h to 180 h, with repairs of 5 h on average, was down 6.2% of 200 h
  in place of 11.6%.
- In a simulation, a unit put in at a demand at a set time does not meet it,
  whichever side of the demand rounding puts it: failing at every demand it
  met, every 0.7 h, and back from a repair of 0.7 h as the next came, a unit
  failed 105 times in 140 h in place of 100.
- A component that is always dead on arrival and repaired at once is refused
  on a duty plan that changes over time too, as it is off one: its simulation
  ran until there was no memory left.
- Seeded results on a duty plan that changes over time move for units dead on
  arrival: tested ones as above, and others by a rounding of the time of their
  failures (some 1e-14 of an hour in 300 h).
- A simulation started from a state (`NodeState`) in which a tested unit may
  have failed since its last test left such a unit down until its next test,
  though its component's `"upgrade"` replaces it before that. A unit with a
  Weibull life of 100 h (shape 2), at an age of 500 h, last tested 400 h ago
  and next in 600 h, with its upgrade in 300 h, was given as available for 39%
  of the next 1,000 h, and is for 70%, as `mission_availability` has it. Since
  0.21.
- A new diagram gives the answers of its models as they are when it is built.
  After a model was changed in place (`life.params = ...`, or a write into that
  array), a new diagram, tree, network, mission, plan or part around it often
  went on giving the old model's answers, with no warning: what had been worked
  out of a model was kept by the model object. The mean availability was wrong
  for most kinds of component, and so were the time to the first failure, the
  expected failures and downtime, and the default `availability()` run, which
  is corrected by exact values. Everything that takes models now takes a copy
  of each as it is then, so a diagram already built also goes on giving the
  answers of the models (and the specs) it was built with, where it could mix
  old and new. One model given to several nodes is still one model. Results do
  not change where no model is changed in place. [Concepts](https://derrynknife.github.io/RePyability/concepts/#the-models-a-diagram-is-given)
  says what is followed for each kind of model.
- **Lifetimes drawn of a group with a unit of a fixed probability of
  failing** (surpyval's `FixedEventProbability`) by a `StandbyModel`,
  `RepeatedNode`, `RepeatedStandbyNode` or `DegradingNode` itself, by its
  `random` or its simulated mean, or in a diagram with a mixture. The unit's
  draws, 1 where it fails and 0 where it does not, were taken as lifetimes of
  1 and 0. It now fails at the start or never, as it does in `sf` and in a
  diagram's own draws, which were right. One that fails 1 time in 10, with a
  spare of 50 h (Weibull, shape 2), was drawn as working past 100 h 2% of the
  time, and is 90%.
- **Standby with two or more units operating whose last chance to fail is at
  a fixed time** (every unit of a fixed life or probability) left that failure
  out, or put it at the start: two units that fail 1 time in 10 and 1 time in
  5, with a spare that lasts 50 h, had a reliability of 0.72 from just after
  0, in place of 0.98 until 50 h.
- A `StandbyModel` with another one among its units could have a reliability
  that was not a number.
- **The long run of a warm or hot standby pair whose repairs are short beside
  its lives, a few of them far longer than the rest** (a log-normal repair
  time, say), with one crew or a crew each: its unavailability, its failure
  frequency and what is priced from them were off, mostly too low, a fault
  that came in with 0.22. Two hot units of 1,000 h (exponential) and repairs
  of 0.1 h (log-normal, of a standard deviation 1.3 times their mean) with a
  crew each were given an unavailability 10% too low, and with one crew 17%;
  with a standard deviation of twice their mean, 17% and 26%. It mostly warned
  that it had not settled, but of a difference far smaller than that, and not
  always. The part of the integral over the repair past its 0.9 quantile was
  not cut again. Values over time, and pairs of cold units, were right.
- The same values of a warm or hot pair with a crew each were some 0.02% off,
  with a warning, for repairs that are not exponential and short beside the
  lives: what is left of a life was read at half its density at its start.
- **The failures of a used part soon after it starts, replaced at once by ones
  likeliest to fail when new** (a life of shape under 1): `failures` from an
  `age`, `expected_events` from a state, and the costs, spares and present
  values made of them. How many of the new ones fail within the first moments
  was read on too coarse a grid, one that went by the last time asked for. Asked
  for beside a time 0.6 of a mean life on, a part half a mean life old had 0.3%
  too many a millionth of a life on, and 5% a billionth on, with a gamma life of
  shape 0.6; and of shape 0.2, 1.4% too few a ten-thousandth on, and 10% too many
  a hundred-thousandth on. Later counts, and those from new, were right.

## [0.22] - 2026-12-26

One standard of accuracy, and exact answers in many places that had only a
simulation. What RePyability works out is now held to a written promise, on the
new page [Accuracy](https://derrynknife.github.io/RePyability/accuracy/): over
a stated range of problems it is within 0.1% of the right answer, or it comes
with a warning, or it is refused. `python -m repyability.tests.accuracy` checks
the package against answers worked out apart from it, in the same way before
every release: for this one, 86,969 results of 687 problems, none of them
missed.

New for systems: a whole system given by its states (`MarkovModel`), components
that need others or wear faster while others are down (`FunctionalDependency`,
`Cascade`), or that may not start when called on, the first failure of
redundant units, and standby pairs, of any lives and repairs, what is delivered
against a demand that varies, with a tank between two stages, and repair crews
that take time to come or work shifts. For missions: the life over a mission's
profile, blocks used by how often a phase calls on them, repairs while other
blocks stand by, how sure an answer is, campaigns that repair between missions,
and a fleet on a programme of missions (`MissionProgramme`). For trees: dynamic
gates over repaired events, error factors, how sure an event tree's frequencies
are and what its outcomes cost. For safety functions: the highest SIL that the
architecture allows, and the 1oo2D vote. For spares: where each part is best
repaired, parts within parts, emergency orders, and bases that help each other
out.

New for single parts and their plans: an asset's maintenance packages on one
calendar (`schedule.Strategy`), and which of its tasks to do together
(`best_packages`); how sure a best replacement age, overhaul or test interval
is, when the life behind it was fitted to data (`uncertainty="fit"`), and an
age or an interval set by a tolerable risk in place of a cost; the failures,
planned replacements and costs of a part, a fleet or several parts as
distributions (`counts_by_window`, `total_cost_by_window`); tests that take
time, miss some failures or leave the device as new; and what a plan is worth
as events come in (`value_now`). Schedules say much more: working days, several
counters, first and last dates, units that take turns, runs and shutdowns by a
rule, financial years, and the failures and costs by month of a part that is
inspected, replaced or serviced.

Results change. Most values over time move by less than a part in 100,000; tiny
ones, and those soon after a start or a repair, by more. And answers that were
off by more than 0.1% are corrected, nearly all of them for parts that can be
dead on arrival, units tested or replaced on dates, lives with a hazard ratio,
tiny probabilities, and windows that end as something happens: each is under
Fixed, with its numbers. What falls just on a window's end is outside it in
every unit of time, and a time that only rounding tells from an event's is that
instant. Slopes are taken one way in every class. Some seeded simulations
change: those of campaigns, missions and a part's costs by window whose lives
are Bayesian fits, mixtures or diagrams, and those where only rounding told two
events apart (`engines.API` is 5).

Values over time of units replaced at an age or on dates take longer than in
0.21, the price of following each new unit closely: often ten times as long,
and about half a minute for one that an upgrade leaves in service. With numba
installed, `engine="auto"` no longer compiles the simulation engine, which
takes minutes: run `repyability.warm_up()` once after installing.

0.22 removes nothing. It deprecates two things, refused from 0.23: stops on
dates for a life that names no unit, and a forecast given a site's policy that
was timed from another day. surpyval 0.35 is the minimum (it was 0.31).

### Added

- **One written standard of accuracy, and a check against it.** The new page
  [Accuracy](https://derrynknife.github.io/RePyability/accuracy/) says how
  close to the right answer a result is (within 0.1%, or RePyability warns or
  refuses; a simulated one within five of its standard errors), for which
  problems, and what is measured against what. `python -m
  repyability.tests.accuracy` checks the package against it: fixed problems,
  and systems drawn at random from the standard's range (`--drawn 100` for
  more of them), each answer worked out separately from the package's own
  code. The tests run it, and they fail for a new result that has no problem
  there. A report of a wrong number is held to the same standard.
- Maintenance packages and a strategy of several on one asset (UC-91):
  `schedule.Package` (tasks done together on one visit, on a
  `Recurrence` or `Usage` clock, with a visit cost, downtime and a
  window of days early and late), `schedule.PackageTask` (on every
  visit, or every Nth from a first visit; covering other tasks at the
  same stop, each named by its name or, where several packages have a
  task of that name, by a `(package, task)` pair) and
  `schedule.Strategy(packages).visits(start, end)`: a
  bigger package `covers` a smaller one, whose visit due within its
  window of the bigger's is covered there, at the nearest date, not
  held; its clock then restarts from that date or keeps its own dates
  (`resets=`, by default as `Task.resets`). An overdue first visit is
  held on `start`, or covered in what is left of its window. The result
  gives each stop (one call-out, the longest downtime or the sum), each
  package's visits, the next due dates, and the totals against every
  package on its own (`separate`), naming any cost, hours or downtime
  not given.
- A package that joins another's visit, or needs another (UC-92):
  `Package(joins=, needs=)`. A visit of a package that needs another
  is done at that package's last held visit on or before its due date
  plus its late window, after it was last done (or held on its due
  date and marked `"unplaced"`); otherwise, when not covered, it joins
  the nearest held visit of a package it joins within its window, at
  the same stop. Known stops are a package with no tasks on
  `Recurrence.on`.
- A package by running hours (UC-93): `Package(every=Usage(...),
  also=...)` through `Strategy.visits(start, end, usage)`, its clock
  the `Task` machinery's limit by use, counted again from the meter's
  reading when the visit was done (held, covered, joined or at a needed
  visit) or kept to multiples of the interval; a limit of two that set
  none of the dates is named in the notes.
- A strategy by period, and each package counted (UC-94):
  `StrategyVisits.by_period(period, year_start=)` gives the strategy's
  and each-on-its-own totals (stops, visit and task costs, labour hours,
  downtime) in each day, week, month, quarter or year, and
  `StrategyVisits.packages` each package's visits held, covered,
  joined, at a needed visit and unplaced, the most days early and late,
  and the longest gap between its attended dates.
- Whether packages' intervals nest (UC-95): `Strategy.alignment(start,
  end)` gives, for each pair of packages on their own clocks, each of
  the longer one's dates against the shorter one's nearest due date:
  how many meet on the same day, how many fall within the shorter one's
  window, and the nearest miss in days.
- A tolerable risk in place of a cost, for a failure mode with safety or
  environmental consequences (UC-79): `scheduled_replacement` takes
  `target_failure_probability` (the chance of a failure in each cycle)
  and `target_failure_rate` (failures per unit time) and gives the
  longest replacement age within them, exact, with the risk at it; and
  `optimal_failure_finding_interval` takes
  `target_multiple_failure_rate` with the `demand_rate`. A limit needs no
  prices; one that running to failure meets, or that no age meets (a
  hazard that falls), is refused saying which.
- `optimal_on_condition_interval(target_failure_rate=)` gives the
  longest inspection interval that keeps the warnings missed within a
  tolerable rate of failures (UC-82), exact; its prices are now
  optional, needed only for the cheapest interval.
- A hidden failure's test that takes time, and a device every test
  leaves as new (UC-96): `failure_finding` and
  `optimal_failure_finding_interval` take `test_duration` (how long each
  test takes the device off line, by the convention of a component's
  inspection `"duration"` in a `RepairableRBD`) and `renewed_at_test`
  (an overhaul or a swap at every test, whatever it finds), apart or
  together, exact. The mean unavailability is then the whole, failed or
  under test, and the result's `test_unavailability` the tests' own
  share. With a duration the unavailability has a least value: a target
  gives the longest interval that meets it, or is refused naming the
  least there is and its interval. With either keyword, prices at which
  testing never pays give an interval of `inf`, with the numbers of
  leaving the device failed. The defaults are the test there was: in no
  time, a working device keeping its age.
- How sure a best interval is, when the life or failure process behind it
  was fitted to data (UC-97): `NonRepairable.optimal_replacement_policy`
  (with a `discount_rate` or without), `Repairable.optimal_overhaul_policy`
  and `optimal_failure_finding_interval` take `uncertainty="fit"` (or a
  list of models, or a life's `{parameter: distribution}`), `n_draws` and
  `seed`. The model's parameters are drawn together, as correlated as the
  fit has them, and each draw is asked the same question; the answer is
  the one given without it, and its new `uncertainty` maps each of its
  numbers to an `UncertaintyResult`. A draw whose answer is never to act
  counts, at infinity. A draw with no interval (a target that no test
  interval meets) is kept as `nan`, counted and warned of. A simulated
  search uses one simulation seed for the answer and every draw.
- `UncertaintyResult.undefined` counts the draws that gave no value; the
  mean, median, percentiles and intervals are over those that did.
- `NonRepairable.failures(age=, target_failure_probability=,
  target_expected_cost=)` gives the latest replacement from the unit's
  age (the longest window) that keeps the chance of a failure first, or
  the expected cost of failures, within a limit, with the forecast over
  it (UC-85); `t` is optional with a limit. Called with neither `t`
  nor a limit it raises a `ValueError` saying so (it was a `TypeError`
  for the missing `t`). Its chance is taken from the life's `F` where
  under a half, keeping the digits of a small chance (it was one less
  the survival's ratio): small chances are more precise, and change
  relatively (`8e-39` where it was 0, `1.47e-16` where it was
  `1.11e-16`). A cost limit of fewer expected failures than the counts
  resolve (1e-12) is refused, naming the least limit. Each window is
  the last number within its limit (halved until the next number up
  passes it).
- An inspection for a warning on dates (UC-90): `task_value(task,
  schedule.Inspects(part, pf_interval=, detection_probability=,
  found_cost=), usage, ...)` values a round that finds a warning the P-F
  interval before a failure (on condition), the part changed when one is
  found, against running it to failure, by period and as present
  values, with the warnings `found`. Worked out on a grid, forward in
  time from the part's age with the rounds at their times on its clock
  (`maintenance._inspection_window`), to 1e-6 of the failures and finds
  or as close as the work limit allows, its error in `precision`.
  Richardson's step is taken at the coarse grid's edges, where both
  grids have values, and its correction carried linearly between them
  onto the finer grid's line, no longer subtracting the coarse line's
  own error between the edges: a period's expected failures are not
  clipped at 0, and may come out slightly below it. More than 2,000
  inspections, or so many within the P-F interval of each other that the
  work would pass some 1e9 survival values (half a minute), are refused,
  saying what to shorten.
- `TaskValue.period_precision`: how far any one period's value can be
  out, beside `precision` for the total (#681). What `Finds` and
  `Inspects` do to a part is worked out on two grids, whose errors
  largely cancel over the whole forecast and not inside it: a bearing
  aged 9,000 h (`Weibull(24000, 2.6)`), inspected monthly for three
  years, has its failures over the window to 2e-9 of a failure and over
  a part of it to 4e-6. A present value weighs the periods, so its
  `precision` now takes in what they can add to it.
- `repyability.warm_up()` compiles the compiled simulation engine ahead
  of time (`python -c "import repyability; repyability.warm_up()"`),
  filling numba's cache on disk: after installing, in a container's
  build, or before timing anything. With the loop already cached it
  returns at once.
- `scripts/benchmark.py` measures where the time goes on workloads
  sized like real use (a repairable line of 70 components, a meshed
  diagram for the analyses that rebuild it, a chain of bridges, crews,
  common-cause groups, missions, campaigns, networks, schedules and
  both simulation engines): each workload's best, median and worst
  time, a profile, a digest of its value to the last bit for comparing
  trees, and the docs' statements, slowest first. A measurement for
  development: nothing is asserted.
- A test that misses or takes time (UC-89): `schedule.Finds` takes `coverage=`
  (the share of failures a test can see; the rest wait for a demand, as a
  diagram's inspection coverage has it) and `duration=` (the time a test takes
  the device off line, in its unit: it does not age then, and a demand then
  costs the consequence), in `task_value`. The dated model behind it follows
  the seen share of the failed chance (`failure_finding_window` takes both too,
  as `coverage=` and `test_duration=`); a coverage of 1 and no duration are the
  test there was.
- The present values' ranges of a part's failure costs (UC-84):
  `schedule.failures_by_period(..., discount=)` gives `npv_low` and `npv_high`
  (the 5th and 95th percentiles of each period's cost as a present value) and
  `total["npv_low"]` and `total["npv_high"]` for the whole forecast. Simulated
  (`mc_samples=`, 10,000 by default, and `seed=`, kept in the result's `seed`):
  each failure's cost discounted from the moment it falls, each run weighted by
  the exact chance of its number of failures in the period, so a period whose
  cost's percentile is 0 has a present value's of exactly 0. The runs are
  `cost_by_window`'s own simulation, which now also prices and discounts each
  event, so any policy it takes is covered. The expected present values are
  unchanged.
- Whole runs lost (UC-10): `DutyPlan(..., utilisation=0.9, lost="runs")` takes
  each planned run (of `Runs`, `Shifts` or a `Roster`) to go ahead with the
  chance `utilisation`, independently, where `utilisation` alone counts each
  planned hour as its share. The readings are the same expected values; when
  the hours reach a reading (`UsageForecast.when` and `due`, and so `Task.due`
  by use) is then its median, with its 5th and 95th percentiles as `earliest`
  and `latest`, exactly (the run a reading falls in is the nth to go ahead: a
  negative binomial where the runs are alike). A reading is reached already
  where its chance by the start is at least a half, and a task by use passes
  every due reached by when it was done (reset, it counts on from the most
  reached then). Only the hours are worked out so: another meter that moves
  with the runs (starts, a meter per hour or per run) is refused there, a meter
  driven by a sure rate of its own is read plainly, and a range of rates on the
  hours, `fill="top_up"` with specific parts, and readings taken after the
  start are refused. The runs are folded on the first reading asked for, the
  total kept whole at a few run ends and each step keeping the runs since
  (#665). Saved plans keep it (`"lost"`; one saved before reads as `"hours"`,
  the default, under which every result is as it was).
- Financial years and quarters (UC-78): `year_start=` (a month, 1 to 12
  or a name such as `"July"`) on `schedule.work_by_period`,
  `failures_by_period`, `events_by_period`, `task_value` and
  `UsageForecast.by_period` starts each year, and the quarters counted
  from it, in that month: `work_by_period(tasks, "year", start, end,
  year_start=7)` gives the work and costs by financial year from 1 July.
  Exact, as before: only the periods' edges move. By default 1, the
  calendar year, and every result is as it was.
- A part's value for ever on dates (UC-87): `schedule.failures_by_period(...,
  discount=, for_ever=True)` adds, for a part run to failure,
  `total["npv_beyond"]`, `total["npv_for_ever"]` (the dated window, then the
  discounted long run past it where the duty plan keeps a steady pace), its
  `"npv_precision_for_ever"` and `"eac_for_ever"`. The duty plan is followed
  for a whole number of its own cycles, each failure discounted from when the
  plan's own runs bring it, and a warning says where its cycles do not come
  round together and that may matter by more than 0.1%. A plan that does not
  keep a steady pace past the window, a policy, a replacement that takes time,
  or no discount is refused, saying why.
- A replacement task's value for ever (UC-88):
  `schedule.task_value(task, Replaces(part), ..., discount=, for_ever=True)`
  adds `total["with_task_for_ever"]`, `"without_task_for_ever"`,
  `"value_for_ever"` and `"npv_precision_for_ever"`: the window, then the task
  going on by its own dates past it at the duty's steady pace, each planned
  replacement discounted from its date and each failure from when the plan's
  own runs bring it. A task with no cost takes the part's `planned_cost`, as
  over the window. A part whose replacement takes time is refused, as is a task
  with more dates to lay out at its discount than `Task.due` takes (refused at
  an estimated 900,000: a daily one at 1%), naming `discount=`.
- A phased mission's life over its profile (UC-80):
  `PhasedMission.df` (the density of the time to failure within the
  phases, its steps at a phase's start left to `reliability_over_time`),
  `bx_life` (a phase's start where a step there passes the target),
  `mean_time_to_failure` (of the missions that fail: one that succeeds
  has no time to failure), `tornado` (the mission's reliability with
  each lever at its low and at its high) and `structural_importance`
  (each other component's phase of failure, or none, equally likely).
  Exact or numerical wherever `reliability_over_time` is exact, refused
  with the reason where it is simulated; `analysis_routes()` says which.
- Blocks of a mission used by how many times a phase calls on them, not by
  its time: `MissionPhase(..., demands={block: n})`, for a gear lowered
  once or a valve stroked three times. A block whose model is a
  probability of failing survives `n` demands with `(1 - p) ** n`, and one
  whose model is a life counted in demands ages by `n`; with 0 the block
  neither ages nor can fail in the phase, and one a phase does not name
  wears with its time, as before. The demands are spread evenly over the
  phase, which matters only to what depends on the time within it (the
  reliability over time, the density, the mean times, a spare's take-over,
  a repair). Every analysis of a mission takes them, exact or simulated as
  it was, with common-cause groups, standby, repairs, levers and saving.
  Refused, with the reason: demands on a nested diagram of probabilities,
  unequal demands on the members of a group that splits their failure
  rate, demands in a phase of no duration where a block is on standby or
  repaired (and for the Barlow-Proschan importance), and such a mission as
  a campaign's leg. A mission with no demands gives every result as it
  was, to the last bit.
- A campaign's legs can repair between their missions (UC-83):
  `Leg(repair_time=...)`, each member's crew working one job at a time
  in the window to the next mission's start, a repaired unit new, a job
  not done by then leaving its unit failed for that mission and going on
  after it. `failures()` and `states()` are exact a place at a time
  where no repair can overrun its window, and simulated otherwise;
  `completion()` is simulated, and its new `ready` is the chance every
  repair window of a leg closes with nothing left to repair. A leg that
  does not repair plays as before, seeded results included.
- `Campaign.missions_completed()` (UC-86): the expected number of each
  leg's missions that each member completes, and over the fleet, in a
  new `CampaignMissions`. Exact wherever `failures()` is (each place its
  own affair, the mission at each start a `PhasedMission` of the units'
  possible ages), so with repairs that cannot overrun it is exact
  though the completion is simulated; `method="simulate"` otherwise.
  The campaigns guide shows a maintenance stop inside a mission as legs
  of one mission each, the first repairing in the stop.
- Public names for what was reached only through private ones, each giving
  the private call's own values:
  - `RBD.spec()`: a diagram's constructor arguments as it was given them,
    so that `type(rbd)(**{**rbd.spec(), "repair_crews": 2})` is the diagram
    with that changed;
  - `RBD.importance(measure, node_probabilities, node_failures=None)`: any
    of the six importance measures (Birnbaum's, the improvement potential,
    the risk worths, criticality, Fussell-Vesely) at probabilities of
    your own, and `RBD.held_probabilities(node_probabilities,
    working_nodes, broken_nodes)`: those with some nodes held working or
    broken;
  - `RepairableRBD.crews_couple()`: whether a component can wait for a
    repair crew behind another's job;
  - `AnalysisRoute.solver`: the short name of the way a first failure's
    values are worked out (`"series"`, `"chain"` or `"phases"`);
  - `covariate_count(model)`: how many covariates a surpyval regression
    model was fitted with; and `process_spec(model)`: the life and repair a
    surpyval repairable-unit model (Crow-AMSAA, a renewal process, ...) is
    as a component.
- Failures and planned replacements by window, for a part or a fleet
  (UC-98): `NonRepairable.counts_by_window` takes `cost_by_window`'s
  windows, policies and state, needs no prices, and gives in each window
  and over the whole span the chance of each number of failures with each
  number of planned replacements, each one's own distribution, their
  expected numbers, and percentiles of each and of the two together
  (`WindowCounts`, `CountDistribution`). With `age` a list and `units` how
  many are at each age (and `since_renewal` a list too, for block
  replacement) they are a fleet's, its independent units' convolved. Its
  tables hold only the counts that have a chance (less than 1e-13 is left
  out at each end each time units are added up, and is in `precision`), and
  `failures` and `planned` say which. For a calendar policy
  `expected_by_kind` gives the expected planned replacements at each kind
  of opportunity. `cost_by_window` prices these same counts.
- What several independent parts cost together, by window (UC-98):
  `total_cost_by_window(parts, budget=, levels=)` adds up each part's
  `cost_by_window` over the same windows, planned work included: the mean, the
  standard deviation, percentiles, the chance of exceeding a budget, and the
  expected failures and planned replacements, in each window and over the span
  (`TotalWindowCosts`, `TotalCostDistribution`). Every total is kept up to
  50,000 of them a window (fewer where parts have hundreds of amounts of their
  own); past that those closest together are put together, `moved` says how far
  any was moved at most, and a percentile that may be 0.1% off or more is
  warned of. With a part that was simulated the total says it is an estimate,
  with the standard error of its mean.
- A component that is called on as a window begins, and may not start:
  `NodeState(age=300.0, start_probability=0.97)`. With that chance it is in
  the rest of its state; otherwise it is down from 0 with its repair just
  begun, as `NodeState(alive=False)` is. Each value is the mean over every
  combination of components that start and that do not, weighted by their
  chances, in one call: three such components took eight, weighed by hand.
  Every analysis of a `RepairableRBD` that takes `state=` has it for any
  component it takes down at 0: the exact methods, with repair crews,
  common-cause groups, nested diagrams and the first failure, and the
  simulations, each of which draws which components start, from a stream of
  its own, so that a run in chunks merges as any other. In a
  `NonRepairableRBD` (`sf_given_state`, `mean_residual_life`,
  `remaining_life`, `importances_given_state`) a component that does not
  start has failed. A failure to start is not one of the window's failures
  and its repair is not charged, but the time it takes is downtime, and a
  system it leaves down has had its first failure at 0. Refused by name for
  a component that cannot be down at 0 (one repaired in no time, a standby
  group), for more of them down, or that may be, than repair crews, and in a
  `NonRepairableRBD` for a member of a common-cause group that splits its
  members' failure rate. A state without it gives what it gave, to the last
  bit. The repairable guide works through a generator, a pump and a valve.
- Working days in a recurrence rule (UC-99): `Recurrence.monthly(workday=-1,
  every=3, anchor=...)` is the last working day of each quarter (1 the
  first, 2 the second, -1 the last), `Recurrence.yearly(month=, workday=)`
  the same in a named month, and `excluding=` takes days of the week
  (`"Sat-Sun"`) beside its dates and ranges, so that `moved="before"` or
  `"after"` gives the nearest working day of any rule: the 15th, or the
  next working day. The working days are those `excluding=` leaves in,
  Monday to Friday where it names no day of the week; the holidays and
  shuts are the dates you pass.
- Services due by several counters (UC-100): `Task` and `Package` take each
  meter's reading when last done, `last_done_reading={"hours": 11_990,
  "starts": 922}`, and `also=` takes a list of limits, so that a service
  every 250 hours, 30 starts or 6 months falls due by whichever comes
  first. `limits` names the further ones `"also 2"`, `"also 3"`.
- A work plan of several assets, each running its own hours (UC-101):
  `work_by_period(tasks, ..., usage={"Pump A service": usage_a, "Pump B
  service": usage_b})`, each task's forecast by its name.
- Runs that go on day and night through the days given (UC-102), for two
  pumps that take turns: `Roster((7, 7), "2027-01-04", "08:00", "08:00")`,
  a week on and a week off, each turn one run with one start; and
  `Shifts("Mon-Fri", "06:00", "06:00")`, from Monday 06:00 to Saturday
  06:00. A stop at the start's time was refused.
- A first service at its own reading (UC-103): `Usage(250, "hours",
  first=50)` falls due at 50 hours on the meter and then every 250, for a
  run-in service or an inspection from a threshold. Once the task has been
  done (`last_done_reading=` or `last_done=`), only the interval counts.
- A forecast by period of a part that is inspected for a warning (UC-104):
  `failures_by_period(Inspects(part, pf_interval=, detection_probability=),
  usage, task=round)` gives each month's failures and changes on a warning,
  with their ranges, their cost and its range, and the chance of each number
  over the whole forecast; with `discount=`, the present values too. In
  model time, `cost_distribution`, `cost_by_window` and `counts_by_window`
  take `rounds=InspectionRounds(times, pf_interval=, ...)`.
- A forecast by period of a part that a task replaces (UC-105):
  `failures_by_period(Replaces(part), usage, task=service)` gives the
  failures left between the services, month by month, and what they and the
  services' parts cost, with the ranges, the chance of each number and, with
  `discount=`, the present values. In model time, `cost_distribution`,
  `cost_by_window` and `counts_by_window` take `replace_at=[...]`: block
  replacement at times that need not be evenly apart.
- A forecast by period of a unit that a task services (UC-106):
  `failures_by_period(Services(plan, effect), usage, task=service)` gives
  the failures the services do not prevent, month by month, and what they
  cost, with the ranges, the chance of each number and, with `discount=`,
  the present values. The effect is a `Restoration` (a Kijima factor, or a
  virtual age to restore to), and a failure takes a new unit or is repaired
  in place, which is then exact. `task_value` still says what the service is
  worth.
- A service that keeps a unit on its life, and what being late with it costs
  (UC-111): `Services(plan, HazardRatio(2.5, overdue_after=2208.0))` is a
  unit whose hazard is 2.5 times as high once it has run 2,208 h since its
  last service, until the next. `failures_by_period` gives its failures by
  month, with ranges, and `task_value` what the task is worth against
  leaving the unit overdue, both worked out, not simulated. The time since
  the last service at the start comes from the task (`last_done_reading=`,
  or `last_done=` by the duty plan). As JSON the effect is `{"kind":
  "hazard_ratio", ...}`.
- A part changed at a stop only once it has run so many hours (UC-113):
  `AtShutdown("stop", older_than=1000, basis="operating")`, or those keys of
  a `"preventive"` spec, counts its age at the stop in running hours, through
  its `"duty"`: a fixed share of the time, or a duty plan. It was refused.
- What a service that restores a unit partly is worth, worked out (UC-112):
  `task_value` with `Services(plan, Restoration(...))` no longer simulates
  it where `failures_by_period` can work out the failures (a unit put right
  in no time, by a new one or in place), so services at two intervals can be
  compared to the dollar. See Changed.
- Extra runs and shutdowns by a rule in a duty plan (UC-107): the days of
  `Shifts` may be a `Recurrence` (the first Saturday of the month), and
  each of `outages=` may be days and times as `Shifts` takes them, on days
  of the week or of a rule, or a `Recurrence` alone for the whole of its
  days (the public holidays). A stop given as a number is how many hours a
  run or an outage lasts: `(second_monday_of_july, "06:00", 14 * 24)`. A
  plan saved with rules answers for any year; plans saved before load as
  they did.
- Jobs done once at given readings (UC-110): `Usage.at([500, 2000],
  "hours", by=["2027-04-04", "2028-01-04"])` falls due at each reading, or
  on its date where that comes first, as `Recurrence.on` does on given
  dates. A run-in service at 50 hours or a month is then a job with a price
  of its own. It is saved as version 2, which an earlier release refuses.
- Intervals in working days (UC-109): `Recurrence.every(10, "working days",
  "2027-01-04", excluding=holidays)` counts the days that `excluding=`
  leaves in, Monday to Friday where it names no day of the week; a report
  due 5 working days after an inspection is the first date after its
  anchor.
- Rules that end (UC-108): `until=` on `Recurrence.every`, `weekly`,
  `monthly` and `yearly` is the last date the rule may fall on, included.
  With a second rule in `also=`, a job done every Monday for its first three
  months and then monthly is one task. `to_rrule()` writes it as iCalendar's
  `UNTIL`. A rule with an end, and a task or package with a first reading of
  its own, are saved as version 2, so that an earlier release says to
  upgrade rather than read them without it.
- `events_by_period` and `RepairableRBD.cost_by_window` answer by
  simulation for a diagram whose events or costs have no exact value (a
  service that restores a unit only partly, repair crews with lives that are
  not exponential, a shelf of spares, ...). They refused it, the second
  naming itself as the way out. The means are then the simulations' own, and
  the notes and `analysis_routes()` say so.
- `failures_by_period` gives the range of the planned replacements and of
  the parts each period takes, planned or not, on every policy:
  `planned_low`, `planned_high`, `replacements_low`, `replacements_high`,
  and in `total` the chance of each number.
- Error factors, as risk assessments give an event's uncertainty:
  `error_factor(3, mean=1e-3)` (or `median=`) is the lognormal whose 95th
  percentile is 3 times its median (`level=` for another), to give wherever
  an `*_uncertainty` method takes a distribution, for trees, diagrams and
  networks alike.
- A `FaultTree` carries its events' uncertainty: `FaultTree(gates, events,
  uncertainty={"valve": {"p": error_factor(10, mean=1e-4)}, ("pump 1",
  "pump 2"): {"p": error_factor(3, mean=1e-2)}})`. Its `*_uncertainty`
  methods draw from it unless they are given another, `with_levers` keeps it
  but for the events moved, and it is saved with the tree (such a tree saves
  as version 2 of the form, which RePyability 0.21 and earlier load without
  it; a form later still is refused).
- `FaultTree.top_event_probability_uncertainty(t, uncertainty)`: the top
  event probability's mean, median and 5th and 95th percentiles over what is
  known of the events, worked out exactly for each draw and in its own right,
  so that a small one keeps its digits. It warns where the mean rests on few
  of the draws, as with wide error factors.
- `UncertaintyResult.mean_se`, the standard error of its `mean`.
- Open-PSA random deviates, both ways: `FaultTree.from_open_psa` reads
  `lognormal-deviate`, `normal-deviate`, `uniform-deviate`, `gamma-deviate`
  and `beta-deviate` as their mean, and the tree carries their distributions
  (events on one parameter drawn together, as the format draws it once), and
  `to_open_psa` writes what the tree carries. A histogram, a deviate inside
  arithmetic and an alpha factor's are refused by name.
- `FaultTree.gate_probabilities(t)`: the probability of every gate, each
  worked out exactly with the repeated events and common causes below it, for
  every kind of tree (repaired and tested events, NOT gates and dynamic gates
  too).
- `FaultTree.ranked_cut_sets(t, count=, max_order=)`: the first so many cut
  sets, and those of at most so many events. Each entry is a `RankedCutSet`:
  the pair `(events, probability)` it was, with its `share` (its
  Fussell-Vesely share: its probability over the top event's exact one) and
  its `order`.
- `FaultTree.minimal_cut_sets(max_order=)`: the cut sets of at most so many
  events, the larger ones dropped while they are put together, so that a tree
  with too many cut sets to list still gives its small ones.
- `RepairableRBD.failure_frequency(x)`: the system's expected failures per
  unit of time at each time (IEC 61703's instantaneous failure intensity),
  from new or from the components' states, as a fault tree and a network give
  theirs. It takes what `expected_failures` takes, but for components replaced
  or inspected on a calendar, and refuses the rest by name.
- `vesely_rate` of a `RepairableRBD`, a `FaultTree` and a `Network`: how often
  the system fails per unit of the time it is up (the Vesely rate, or IEC
  61703's conditional failure intensity), its failure frequency over its
  availability, at each time and in the long run. The guide says how it
  differs from a hazard rate, and gives the standard's names for the rates.
  It gives the values that Vesely and Narum's KITT printed for its sample
  problem (1970). It is nan, with a warning, at a time when the chance of
  being up is so small (some 1e-12 and less) that rounding leaves nothing of
  it.
- Repair during a mission that has blocks on standby (UC-150), which was
  refused: `PhasedMission.from_diagram(..., repairability=)` takes both, so
  that a pump can stand by for another while the crew repairs whichever
  fails. A repaired block waits, the first to be called on, until the spare
  in use fails or the phase ends; a spare that fails idle is found, and its
  repair starts, when it is called on. Exact, from one Markov chain, where
  every life and repair has a constant rate, and simulated otherwise. The
  phased missions guide states the rules ("Repair with blocks on standby").
- How sure a mission's answer is, from the fits of its lives and repairs
  (UC-151): `PhasedMission.sf_uncertainty` (for the mission or at times
  within it), `phase_failure_probabilities_uncertainty`,
  `bx_life_uncertainty`, `mean_time_to_failure_uncertainty` and
  `expected_mission_time_uncertainty`, each an `UncertaintyResult`. The
  parameters are drawn exactly as a diagram's `*_uncertainty` methods draw
  them, and each draw's mission is worked out exactly; a mission that is
  simulated is refused, with the way round.
- `PhasedMission.uncertainty_importance`: whose record to add to first, each
  input's share of the variance of the mission's reliability, B-life or mean
  times, by the delta method or by Sobol indices.
- How sure a campaign's answer is (UC-151): `Campaign.completion_uncertainty`,
  `missions_completed_uncertainty` and `failures_uncertainty` give the results
  `completion`, `missions_completed` and `failures` give, with the ranges in
  their new `uncertainty` field, laid out as the values are.
- The SIL a safety function's architecture allows, beside the one its
  PFDavg or PFH reaches: `SafetyFunction.architectural_constraints(route,
  mode)`, by IEC 61508-2's Route 1H (`"1H"`, Tables 2 and 3) or Route 2H
  (`"2H"`), or IEC 61511-1:2016's Table 6 (`"61511"`), gives each vote's
  hardware fault tolerance and the SIL it allows, and the SIL the function
  may claim (an `ArchitecturalConstraints`). A `SafetyChannel` takes an
  `element_type` (`"A"` or `"B"`) for Route 1H. `architectural_sil` reads
  one table for one vote. Neither judges systematic capability, prior use
  or the quality of the data.
- The 1oo2D vote (IEC 61508-6, Annex B.3.2.2.4): `SafetyFunction({"a": unit,
  "b": unit}, 1, switching_efficiency=K)`, two channels voted 1oo2 whose
  diagnostics take a channel with a detected failure out, and trip when
  they take out both. `K` is the share of the detected dangerous failures
  that they act on. A `SafetyChannel` takes `safe_diagnostic_coverage`, the
  share of its safe failures that they detect. Its PFDavg, PFH and
  spurious-trip rate are worked out from its states as the other votes'
  are, `simplified_formulas()` gives the annex's formulas beside them, and
  it goes into series with other votes, into `levers()` and
  `measure_uncertainty()`, and is saved.
- AGREE's reliability allocation for a series system:
  `rbd.agree_allocation(target, modules, mission_time, importance=None,
  operating_times=None)`, on every RBD class, gives each subsystem's
  required `reliability`, `failure_rate` and `mttf` (a
  `ReliabilityAllocation`) from its number of modules, the probability that
  the system fails if it does, and the time it operates.
- The feasibility-of-objectives allocation for a series system (MIL-HDBK-338B,
  section 6.3.4): `rbd.feasibility_allocation(target, ratings,
  mission_time)`, from four ratings of 1 to 10 a subsystem.
- The accuracy check covers safety functions and allocations
  (`python -m repyability.tests.accuracy --only safety_functions`, and
  `--only design`), against chains of every state of the channels, the
  tables of IEC 61508-1, IEC 61508-2 and IEC 61511-1, the published Markov
  values of Brissaud and Oliveira (2012) and Omeiri, Innal and Liu (2021),
  and the published allocations of MIL-HDBK-338-1A, MIL-HDBK-338B, Mettas
  (2000) and Morris (2011).
- How sure an event tree's frequencies are.
  `EventTree.outcome_frequencies_uncertainty(t, uncertainty, n_draws=,
  seed=, sampling=)` and `sequence_frequencies_uncertainty` give each
  outcome's and each sequence's frequency as an `UncertaintyResult`, over
  plausible values of the events' numbers (`{"pump": {"p":
  distribution}}`, or `"fit"`) and of the initiating event's frequency
  (`{None: {"frequency": distribution}}`). Each draw is worked out
  exactly, and gives an event one value in every heading that has it.
- An event tree carries its numbers' uncertainty, as a fault tree does: its
  headings' trees each their events', and `EventTree(..., uncertainty=)`
  the rest, the initiating event's among them. The methods above draw from
  it unless they are given another, beside every event fitted by surpyval.
  Two headings that carry different uncertainties of one event are refused,
  naming it, unless the event tree is given one for it, which stands in
  place of theirs. An initiator that is a fault tree is drawn through its
  own events.
- What moves an outcome's frequency. `EventTree.parameter_sensitivity
  (outcome, t)` gives its slope in every number the tree is made of, the
  initiating event's frequency (under `None`) among them; `levers()`,
  `with_levers({("pump", "p"): 0.05})`, `tornado(outcome, t)` and
  `compare(other, outcome, t)` are as a fault tree has them. A slope is
  within 0.1%, or NaN with a warning, as in a test interval at the very time
  of a test, where there is none.
- The importance measures event trees lacked: `improvement_potential`,
  `risk_achievement_worth`, `risk_reduction_worth`,
  `criticality_importance`, and `importances`, all of them in one table.
  Every measure takes a path in place of an outcome, for that sequence
  alone.
- What outcomes cost. `EventTree(..., consequences={"jet fire": 1,
  "explosion": 8})`, a number for an outcome or several by name
  (`{"fatalities": 1, "cost": 2e6}`), gives `expected_consequence(t, of=)`,
  the total a year with each outcome's part and share of it, and
  `exceedance_frequencies(t, of=)`, the frequency of a consequence of N or
  more against N (the numbers of an F-N curve; `.at(N)` reads one). The
  guide reads a layer of protection analysis from the same tree: its
  mitigated frequency against a tolerable one, with `sil_band`.
- Open-PSA event trees, both ways. `EventTree.to_open_psa(t)` writes the
  event tree with its headings' fault trees, its outcomes and their
  consequences, and `EventTree.from_open_psa(source, tree, mission_time,
  initiator=)` reads one: forks of a formula and its NOT or of two factors
  that add up to 1, branches used in several places, sequences that go on to
  another event tree, and a functional event that asks different things on
  different paths. Random deviates are read and written as the uncertainty
  the tree carries, the initiating event's frequency included. What changes
  a fault tree along a path (`set-gate` and the like), forks of more than
  two ways, `if`, `block`, `rule` and the format's groups are refused by
  name.
- **Which of an asset's tasks to do together, and how often** (UC-120):
  `best_packages(tasks, packages, start, end)`, in `repyability.schedule`,
  puts each task in one of the packages offered so that the visits cost the
  least over the period, or keep the asset out of use the least
  (`least="downtime"`), within `downtime_limit=` hours if there is one. A
  `TaskChoice` says which packages a task may go in, how far it may move and
  what it needs, and what it does to a life (as `task_value` takes it), whose
  failures then count. `together=` and `apart=` tie tasks, `most=` limits the
  packages, and `fixed=` are those held whatever is chosen, such as the
  site's shutdowns. The strategy it gives is priced by `Strategy.visits`. Up
  to 2,000 strategies (`tries=`) are all priced; of more, it says whether the
  one found is `proven` the best, and what none can be better than (`bound`).
- `PackageTask(downtime=)`: the hours out of use that a task adds to its
  visit, the longest of the tasks' there, or their sum. A task that has them
  is saved as version 2, which an earlier release refuses.
- **What a test, an inspection or a service is worth for ever, and what it
  costs a year** (UC-121 to UC-123): `task_value(..., for_ever=True)` takes
  `Finds`, `Inspects` and `Services`, where it took a replacement alone. The
  forecast is taken further, on the task's own dates, until what they cost
  repeats. `eac_for_ever` is what each side comes to a year; with no
  discount, where there is no sum for ever, it is what each costs a year in
  the long run. A trip tested every 6 months costs 3,928 a year, every
  quarter 3,384. A service whose failures are simulated is refused, as is a
  unit that goes on failing more and more often with no discount.
- **The range of a system's present values** (UC-124):
  `events_by_period(..., cost=True, discount=)` gives the 5th and 95th
  percentiles of each period's present value, `npv_low` and `npv_high`, and
  `present`, the runs behind them, for the whole forecast's
  (`present.total_percentile(95)`). `CostByWindow.percentile_error(q)` and
  `total_percentile_error(q)` say how sure a simulated percentile is.
  Diagrams with costs that an up and down history does not show (a standby
  unit's failure, a test in no time) had no present values where they had to
  be simulated, and now have them. Where the runs do not have the whole
  spread (a cost drawn at random, a call-out crew's fee, a set-up), a note
  says so and there is no range.
- **A test that misses some failures and takes time**, at given times and in
  the long run (UC-125, UC-126): `failure_finding_window` takes `coverage=`
  and `test_duration=`, as the calendar's `Finds` does, and gives
  `test_unavailability`; `failure_finding` and
  `optimal_failure_finding_interval` take `coverage=` and
  `demands_reveal=`, for failures that no test sees and a demand shows, and
  give `failures_shown_rate`.
- **`MarkovModel`: a whole system given by its states** and the rates between
  them (IEC 61165), up in the states of `up` or in those with a capacity.
  Its state probabilities (`state_probabilities`, `steady_state`) and the
  time in each state, the visits to it and the transitions over a window
  (`expected_visits`); a `RepairableRBD`'s availability, failure frequency,
  first failure, capacity and cost by the same names, with costs by the hour
  in a state and by the transition, discounted if asked, over a window or for
  ever; the chance of a first failure summed as itself
  (`first_failure_ff`), so that 1e-15 keeps its digits; and how far each value
  moves with each rate (`parameter_sensitivity`, `tornado`, `levers`). All
  exact, for up to 500 states. A `MarkovComponent` is the same chain as one
  component of a diagram.
- **A fleet on a programme of missions** (UC-152 to UC-155):
  `MissionProgramme(mission, fleet, demand, per=24.0, ...)` is a
  `PhasedMission` that falls due again and again, flown by whichever member
  of a fleet is ready: aircraft on sorties, trucks on a round, ships on
  patrol. The new guide page
  [Mission programmes](https://derrynknife.github.io/RePyability/guide/programmes/)
  says when to take it and when a `Campaign`.
  - `spares_demand(720.0)`: the units of each part used by period if every
    mission is flown, after failures and by scheduled replacements, with a
    90% range and the chance of each number (`ProgrammeSpares`). Worked out
    exactly, from each component's age and its own running time. It is
    refused, naming `simulate`, where the parts used turn on more than that:
    a block on standby, a hidden failure that waits for a check, or a check
    between two missions that may find a new unit dead on arrival.
  - `simulate(720.0, seed=1)`: the missions flown, completed, aborted and
    lost by period, the share of the time a member is fit to fly or waits
    for a spare, and the parts used, each with its standard error
    (`ProgrammeResult`). A member back from a mission is turned round
    (`turnaround=`), repaired (`repair_time=`, `repair_crews=`) with spares
    that may be on order (`stock=`, `lead_time=`), and serviced.
  - `tasks=[ProgrammeTask("engine change", 300.0, "operating",
    replaces=["engine"], duration=24.0)]`: work every so many hours flown,
    missions, or hours on the calendar, which replaces components, or checks
    those whose failures do not show (`hidden=`), or only takes time.
  - `spares_stock(720.0, flown=0.95, prices=...)`: the cheapest stock on
    which a share of the missions is flown (or `completed=`, or the fleet is
    `fit=` for a share of the time), every stock tried on the same simulated
    programmes (`ProgrammeStock`).
- **A delay before a repair starts (UC-131).** A component's spec takes
  `"repair_delay"` beside its `"repairability"`: what a repair waits for
  before work on it begins (a permit, a fitter sent for, a part), a number or
  a model of the time. The component is down for the delay and then for the
  repair, worked out exactly or numerically wherever a repair time is; before
  a limited crew it is simulated: the delay runs first, then the job asks for
  a crew (a component down at the start, or that may not start, too). It is a
  lever, can be uncertain, and is saved with the diagram.
  `UnitPlan` takes it as `repair_delay=`.
- **Availability by its named kinds (UC-130).**
  `RepairableRBD.availability_kinds()` gives the inherent, the achieved and
  the operational availability of the system and of each component side by
  side, each with its mean up and down times and the definition it follows
  (MIL-HDBK-338B, section 10.4, and DoD 3235.1-H). The results are
  `AvailabilityKinds`, `ItemAvailability` and `UpAndDownTimes`.
- **Dynamic gates over repaired events (UC-160, UC-161).** A `FaultTree`'s
  `"pand"`, `"spare"` and `"seq"` gates take repaired events, which were
  refused: a standby pump that keeps the water flowing while the duty pump is
  repaired, one standby shared by two pumps, a protection that only helps if
  it was working when the hazard came. The guide states what a repair does to
  each gate, beside the published rules. With exponential lives and repairs
  (or instant ones) and fixed probabilities, `point_unavailability`,
  `failure_frequency`, `vesely_rate`, `expected_failures`,
  `mean_unavailability`, `system_failure_frequency` and `gate_probabilities`
  are exact: the events under the smallest independent part of the tree are
  followed as a Markov chain, one event of the static tree above. Two pumps of
  1,000 hours' mean life and 50 hours' repair, the standby cold, are both down
  0.1189% of the time. A chain of more than 15,000 states is refused.
- **Repair crews in a fault tree (UC-162).** `FaultTree(repair_crews=1)` limits
  how many events are under repair at once, in a static tree or a dynamic one;
  a failed event waits by its spec's `"priority"`, the highest first, then in
  the order they failed, as a `RepairableRBD`'s components do. Exact for
  exponential lives and repairs. The measures that take the events as
  independent (importance, cut sets' probabilities) refuse once events wait.
  Such a tree is saved as version 3 of the form, which RePyability 0.21 and
  earlier load without its crews.
- **`FaultTree.availability(t)` (UC-163)**: a tree of repaired events, static
  or dynamic, played out over a window for lives and repairs of any shape,
  with a diagram's `AvailabilityResult`. Where dynamic gates or repair crews
  make the events depend on each other, `top_event_probability` and
  `gate_probabilities` take `method="simulate"` too.
- A repairable `MarkovComponent` can be an event of a static `FaultTree`, down
  in its failed states and restored by its own transitions.
- **A planned replacement that has been moved, in a component's state.**
  `NodeState(due_in=)` is the time from now to a component's next planned
  replacement, at an age or on block dates, where that is not when its policy
  has it (`inf` for never; on block dates also the times of the next few).
  Every method that takes a state takes it.
- **Repair crews that take time to come (UC-170).** `RepairableRBD(crew_delay=)`
  is the time from when a crew takes a repair until its work starts: a number,
  a model, or `{"time": ..., "per": "job" | "call"}` (before every repair, or
  only when an idle crew is called to one). `call_out` takes a `"delay"` of its
  own. The crews' Markov chain follows an exponential delay, or a Gamma one of
  a whole shape, exactly (in the long run, over time and until the first
  failure); any other is simulated, in Python. The delays are levers
  (`crew_delay`, `call_out.delay`, or their models' parameters).
- **Repair crews that work shifts (UC-171).** `RepairableRBD(crew_hours=)`
  gives the hours the crews work, `{"period": 24.0, "on": [(8.0, 16.0)]}`:
  work under way at the end of a shift stops and goes on in the next, or with
  `"run_over": True` goes on until it is done. Planned maintenance that takes
  time and falls due off shift is put off to the next. Simulated, in Python.
- `df(x)` of a `StandbyModel`, a `RepeatedStandbyNode`, a `DegradingNode` and
  a `LoadSharingModel`: how likely it is to fail at each time, worked out as
  its `ff` is rather than differenced from it. What may fail at one given
  instant (a fixed life among its units) has no density, and is refused.
- Cold standby with three or more units running and one spare, of lives that
  are not exponential, has its reliability and mean life worked out; it was
  refused. (With two or more spares that differ it still is.)
- A repairable cold standby pair whose unit's life is itself made of others (a
  `DegradingNode`, say) has the long-run values, and the values over time,
  that a pair of any other units has; it was refused.
- **Planned work that is due now and still to be done, in a component's
  state.** `NodeState(since_scheduled=)` may be the whole interval: the next
  replacement on block dates, inspection or test falls now (0 still says that
  it has just been done). And `due_in=0` is a replacement moved to now. It is
  then done at 0, by the exact methods and the simulations alike; a component
  that is down at 0 misses it. Until now the state on the very day of a
  replacement could not be told from the state just after it. Two starts are
  refused, saying what to do: replacement by degradation level (the level given
  is an inspection's reading) and a common-cause group's member due for a test
  that takes it off line.
- **How sure a repaired network's availability is (UC-200).**
  `Network.mean_availability_uncertainty`, `point_availability_uncertainty`
  and `mission_availability_uncertainty`: the uncertain lives, repairs and
  test durations of its links and nodes are drawn (from their fits, from
  distributions of their parameters, or from a list of models), and each
  draw's availability is worked out as the network's own is.
- **Components that need others to work: `FunctionalDependency`** (UC-181; a
  power supply's loads), given to a block diagram as `dependencies=[...]`,
  wherever they are drawn; the supply need not be drawn, and `k=` of several
  supplies may be enough. In a `NonRepairableRBD` (and a mission made of
  them) a supply is in series with what it feeds, exactly. In a
  `RepairableRBD` you say what its loss does to them: they stop with it and
  are back at the age they had (`effect="stops"`), fail with it and need
  their own repair (`"fails"`), or run on (`"runs"`, as a fault tree's
  functional dependency gate). Every analysis is exact for exponential lives
  and exponential or instant repairs, with or without limited repair crews;
  the simulation takes any lives, in Python. The new guide page
  [Components that need others](https://derrynknife.github.io/RePyability/guide/dependencies/)
  says when to take it and when to draw the supply.
- **`Cascade`: components that wear faster while another is down** (one pump
  left with the whole flow, a drive without its fan), given to a
  `RepairableRBD` among its `dependencies`. While the trigger is out, the
  lives of the components named run `factor` times as fast, and what is used
  stays used; several multiply, `k=` counts triggers that share a load, and
  the trigger need not be drawn. Exact for exponential lives and exponential
  or instant repairs, with or without limited repair crews; the first failure
  is numerical for any lives, and so gives the reliability of units that
  share a load and are not repaired; the simulation takes any lives, in
  Python. The factors are levers.
- **Components that wear before they fail, in a fault tree (UC-164,
  UC-166).** A `FaultTree` takes a component that can be at several levels, a
  pump that gives all of its flow, 60% of it or none, and a new gate,
  `("level", 60, ["pump"])`, in effect while it is at that level or worse; to
  any other gate the pump has occurred once it has failed. The event is the
  probability of each level, `{100: 0.9, 60: 0.07, 0: 0.03}`; a
  `DegradingNode`, whose stages' capacities are its levels (as the
  `"reliability"` of a component spec it is repaired); or a `MarkovComponent`
  with a `capacity` for each state. A component is at one level at a time, so
  its levels exclude each other: with that pump losing the cooling when it
  fails, or when it is worn on one of the two days in ten that are hot, and a
  valve that has failed one time in a hundred, the cooling is lost with a
  chance of 0.05356, where the pump drawn as two independent events gives
  0.0589. The top event's values at a time, over a window and in the long run
  are worked out as any tree's are. The cut sets and the importance measures
  name the component at a level or worse as `("pump", 60.0)`, and say which
  matters more, that it wears or that it then fails. Not taken with dynamic
  gates, common-cause groups, repair crews or an `uncertainty`, nor as a
  heading of an event tree; each refusal names the way round. Such a tree is
  saved as version 4 of the form, which an earlier release refuses.
- **What is delivered against a demand that varies over time (UC-172).**
  `RepairableRBD.delivery(demand, t)` gives what is demanded, delivered and
  not over a window, the hours the demand is not met and the share of the
  time it is, and per unit of time in the long run without `t`. The demand
  is a number, or a new `DemandSchedule(times, demands, period=None)` of
  steps, repeating or not. Exact wherever `mission_capacity` and
  `capacity_distribution` are; a window they refuse is simulated, with
  standard errors. The new result is a `Delivery`. And
  `CapacityDistribution.meets` and `delivered_fraction` take several demands,
  one for each of the distribution's times (`DemandSchedule.demand_at(x)`
  gives them), or any number for a distribution at one time.
- **How a schedule starts and ends (UC-190 to UC-192).** A first due date or
  reading (`first_due=` on a `Task` and a `Package`); rules that end after so
  many times (`count=` on a `Recurrence` and a `Usage`) or at a reading
  (`Usage(until=)`); the later of two limits (`which="last"`); and a date
  moved to the nearest working day (`Recurrence(moved="nearest")`).
- **How early and how late a task may be done, and what the next one counts
  from (UC-193 to UC-195).** `Task(tolerance=)` and `Package(window=)` in days,
  in an amount of use or as a share of the interval, early and late apart. With
  `resets="window"` the next one counts from where this one was due if it was
  done inside its window, and from where it was done outside it; with
  `resets="due"`, for work the law requires, work done late changes nothing of
  the next one (`last_due=` and `last_due_reading=` say what the last one was
  due at). `limit=` is the most there may be since it was last done, and
  `past_limit` says which are done past it.
- **Visits put off, left out, and a rhythm started again (UC-196)**:
  `deferred=`, `skipped=` and `restarted=` on `Task.due` and
  `Strategy.visits`, and what became of each in their `changes`.
- **A task on a rule's dates in a package, and a usage forecast for each
  package (UC-197, UC-198)**: `PackageTask(on=Recurrence)`, and
  `usage={package: forecast}` on `Strategy.visits` and `Strategy.alignment`.
  A rule or a task that uses any of these is saved as version 2 of its form,
  which an earlier release refuses; one that does not saves as it did.
- **The mean life, B-lives and quantiles of a `NonRepairableRBD` from
  today**: `mean` takes `working_nodes` and `broken_nodes`; `qf`, `bx_life`
  and `time_to_reliability` take `state`; the condition-based methods take
  held nodes too; and `mean_uncertainty`, `bx_life_uncertainty` and
  `time_to_reliability_uncertainty` take all three.
- **A Markov component from the state it is in now**:
  `NodeState(state="degraded")` starts a `MarkovComponent` in one of its
  states. Its costs count in `objective="eac"` at a discount rate, its
  failures in `spares_demand`, `spares_stock` and `spares_front`, and
  `plan_vs_actual` takes its log (`Timeline(end_state=)`). As a spec's
  `"reliability"`, a chain with a capacity in each state is followed through
  its repairs. The compiled engine simulates Markov components, and follows
  their states' capacities.
- **What a repaired network with capacities delivers (UC-201 to UC-203).**
  `Network.availability` follows the maximum flow through its simulated
  histories, against a `demand=`; `Network(capacity=)` takes nodes as well as
  links (a pumping station's own limit); and `capacity_distribution`,
  `point_capacity` and `mission_capacity` take `working_nodes=` and
  `broken_nodes=`.
- **Standby pairs of any lives and repairs, worked out where they were
  simulated.** A cold pair with a crew each over time (UC-205), a switch that
  can fail included; a warm or hot pair with one repair at a time and a sure
  switch over time (UC-206); a warm or hot pair with a crew each over time
  (UC-114); and one whose switch can fail in the long run (UC-207): their
  availability, their expected failures and the costs that rest on them. Two
  pumps of `Weibull(1000, 2.5)` lives and `Weibull(300, 1.5)` repairs, the
  spare ageing at half the rate, are up 97.35% of their first 2,500 hours with
  a crew each and 96.24% with one; both were refused. A cold pair with one
  repair at a time may have repairs of a fixed length (UC-115): with 300 hours
  each, the same pumps are up 99.64% of that time. Where a pair is all that
  limited crews work on, a `crew_delay` before every repair is taken with them.
  Still simulated over time, unless the units are exponential: a warm pair
  whose switch can fail, more than two units, lives of a fixed length, and
  repairs of one for any other pair.
- **Opportunity policies for parts some of which are dead on arrival**
  (`optimal_opportunity_policy`, `opportunity_policy_cost`,
  `optimal_next_replacement(site=)`, and the counts and costs of a window under
  such a policy). Each part put in comes after those that fail at once, each
  charged as a failure: at 1 a stop and 5 a failure, with a stop every 30
  hours, a `Weibull(1000, 2.5)` part costs 0.003998 an hour at best where one
  in 20 is dead on arrival, and 0.003464 where none is. 0.21 left those out
  with no word: it gave 0.003464 for both, and for 3 in 10 dead 0.0035 where
  it is 0.0071.
- **`analysis_routes()` on a single part and on every life**:
  `NonRepairable`, `Repairable`, `RepairOrReplace` and the nodes that are
  lives (`StandbyModel`, `DegradingNode`, `LoadSharingModel`, ...) say how
  each analysis is worked out, exact, numerical, simulated or refused, and
  why, as the diagrams do. A diagram's report now sees into what a node is
  made of: a standby of units with no reliability was reported as numerical,
  and refused.
- **A log keeps an outage that starts at its end.** `Timeline.from_outages([...,
  (now, None)], now)` changes nothing in the log's own window, as before, but
  `plan_vs_actual` knows of it: the component is down now, just begun, and what
  the work costs is in the rest of the plan. `Timeline.to_dict()` gives it too
  (its time, cause and whether it was planned, after the others), so that a log
  sent as data says the same.
- **A plan's value kept current (UC-132).** `RepairableRBD.value_now(history,
  now, horizon)` takes what has happened since a plan began, as a list of
  `PlanEvent`s (failures, repairs over, planned replacements done, moved or
  left out, ages read, money paid), and gives what the plan is worth now: what
  has been spent and earned, and what the rest is expected to be worth from how
  the components are now. Each event has a line with its effect on the value,
  and so has the time in between; together they add up to the whole change
  since the plan (`ValueNow`, `ValueChange`). It is worked out as
  `expected_npv` is, with no simulation. `UnitPlan.value_now` is one unit's,
  and `value_plan` takes `"value_now"` with its `"history"`.
- **A tank between two stages (UC-173).** `delivery(demand, t,
  storage={"tank": {"size": 500.0, "level": 250.0}})` keeps the second stage
  supplied from what a junction holds while the first is down, and fills it
  again with what the first makes beyond what is taken: simulated, the level
  followed through each history with nothing approximated between changes. The
  `Delivery` then has the level over time and on average, and the shares of
  the time the tank is empty and full. With `"idle_ageing": False` a stage
  that stands waiting does not age, the rule of the published results on
  production lines. A tank at the end that starts full is a backlog.
- Emergency orders (UC-140): a spare had sooner for a price when the
  shelf is empty. `spares_stock(..., emergency_time=, emergency_cost=)`
  gives the chance that an order is an emergency
  (`emergency_probability`), how many to expect per unit of time
  (`emergency_rate`) and what they cost (`emergency_cost_rate`), at the
  stock found and at any other (`emergency_probability_for`,
  `emergency_rate_for`): exact for units of one constant failure rate
  replaced in no time, and simulated with the shelf in the runs with
  `method="simulate"`. In `spares_front` and `spares_allocation` a part's
  `"emergency_time"` and `"emergency_cost"` (from outside), and
  `"depot_emergency_time"` and `"depot_emergency_cost"` (from the depot),
  by the approximation of Özkan, van Houtum and Serin (2015), which the
  result names (`models`), with `met_from`, `emergency_rate` and
  `supply_cost_rate`.
- `spares_allocation(depot_stock=, base_stock=)` (UC-145): what a stock
  already held at the bases and the depot gives, rather than the stock to
  hold. The arguments are a result's own fields, so that the stock found
  for one fleet can be valued for another.
- Parts within parts (UC-141): a part's `"modules"` in `spares_front` and
  `spares_allocation`, each repair changing one of them at most, stocked
  at the bases and the depot too (MOD-METRIC with `method="metric"`,
  VARI-METRIC with two indentures by default). A module is
  `(part, module)` in the results.
- Parts taken from systems already down (UC-142): `spares_front` and
  `spares_allocation` take `cannibalise=True`, a base's holes then
  gathered into as few of its systems as can be. `availability`, and a
  target, are for that; `availability_in_place` is what the same stock
  gives with each hole left in the system it opened in.
- Spares sent from base to base (UC-143): `spares_front` and
  `spares_allocation` take `pools=`, the groups of bases that send each
  other the parts with a `"transfer_time"` (and a `"transfer_cost"`). A
  pool is one shelf of all its stock; how often each base has a spare of
  its own is Axsäter's approximation (1990) as Kranenburg adapted it
  (2006), which the result names (`models`), with `met_from`,
  `transfer_rate` and `supply_cost_rate`.
- Where each part is best repaired (UC-144): `RepairableRBD.repair_levels`
  weighs, for each part and module of a fleet at bases with a depot,
  repairing it at the bases, repairing it at the depot and throwing it
  away, over a horizon (a repair-level analysis, LORA). The test equipment
  that parts share is bought once for a site, the spares are those that
  save more waiting than they cost, and the cheapest levels together are
  found exactly. It returns a `RepairLevels`: the `levels`, their
  `total_cost`, the `alternatives` (what each other level of each part
  would come to), and the costs, the equipment and the spares.
- **What the next planned replacement is worth now (UC-133).**
  `RepairableRBD.next_actions(history, now, horizon, defer_by=)` values each
  component's next planned replacement done as planned, at once, later or not
  at all, by its effect on the plan's value from the state the history gives
  (`NextActions`, `ActionValue`). `UnitPlan.next_actions` is one unit's, and
  `value_plan` takes `"next_actions"`.
- **Links that lose part of their capacity (UC-165).** A `Network`'s link, or
  a node that can fail, can be at several levels: a road with one lane closed
  still carries half of its traffic. It is given by the probability of each,
  `{100: 0.88, 50: 0.10, 0: 0.02}`; by what it carries while it works,
  `capacity={"road": {100: 0.9, 50: 0.1}}`, beside its model; or by a model
  that has levels of its own: a `DegradingNode`'s stages, a
  `MarkovComponent`'s states with a `capacity` each, a diagram's capacities.
  `capacity_distribution`, `point_capacity` and `mission_capacity` are as
  exact for them as for links that work or have failed. `availability(t)`
  follows what is delivered through the states of a `MarkovComponent`, but not
  through the stages of a life that degrades: with a `demand` or another
  link's capacity it refuses, naming the way round. Such a network is saved
  with its levels, which an earlier release does not read.
- **`Network.capacity_importance(demand, x)`**: how much each level of each
  element matters to meeting a demand, by how much likelier it is to be met
  with the element one level better (Griffith's importance; for a link that
  works or has failed, Birnbaum's). It says which loss of capacity to put
  right first.
- A repairable `MarkovComponent` can be a link or a node of a `Network`, down
  in its failed states and restored by its own transitions.
- **Hidden failures of units some of which are dead on arrival or never
  fail.** A tested component (`"inspection"`) whose life has a share dead on
  arrival (`f0`) or a share that never fails (`lfp_p` below 1), or is a
  `MixtureModel`, has its long-run values, its values over time and its
  `spares_demand` worked out, whatever its tests and its repairs take. Where
  they take time, and for a share that never fails, they were refused. A unit
  that is upgraded, or whose life has a hazard ratio, is refused still.
- The failures, replacements and costs of a part whose life is a
  `StandbyModel` are counted over windows (`counts_by_window`,
  `cost_by_window`, `cost_distribution`), which they were refused.

### Changed

- **What takes longer than in 0.21, and what is quicker**, in seconds on one
  core.
  - The values over time of a unit replaced at an age or on dates take longer,
    as each new unit is now followed closely from when it is put in. For 200
    times over a year: a unit replaced at an age takes 1.6, where it took 0.14;
    one replaced on dates 0.2, for 0.01; one replaced at an age and upgraded 3,
    for 0.07, and 34, for 0.09, where the upgrade leaves it in service until it
    comes to its age. (One that is never replaced takes 0.08, for 0.03.) What
    is counted and priced over a window follows: of two units replaced at an
    age, `expected_events` over a year takes 4.7, for 0.4, and `expected_npv`
    1.0, for 0.5.
  - So do some analyses of many components and of fits: of 70 components in a
    line, `importances()` takes 3.3, for 0.5, `tornado()` 6.2, for 2.9, and
    `parameter_sensitivity(x=)` 5.2, for 1.4; and the best replacement age of a
    Bayesian fit takes 5, for 0.9.
  - Quicker are the long run of tested units whose repairs last many tests (10,
    where 0.21 was not done after 110) or that can fail together (1.2, for
    9.3), the best rule for replacing at opportunities (0.1 to 0.4, for 1.7 to
    16), a warm standby pair's long run (0.4 to 0.5, for 1.1 to 1.8),
    `spares_front` (0.02, for 0.06), the cheapest test interval of a device
    with a lognormal life (0.5, for 1.6), and, of those 70 components,
    `parameter_sensitivity()` in the long run (0.7, for 2.8), `tornado(x=)` (3,
    for 5.9) and `point_availability_uncertainty` (1.3, for 3.3).
- `optimal_failure_finding_interval` leaves out work that cannot change its
  answer, so that its answers are others only where they were wrong (see
  Fixed): what is left of the sum over the tests is not integrated where it
  cannot change the sum, the search for the cheapest passes over intervals
  whose tests alone cost more than the best found, and the one for a target
  starts from the longest interval whose failures could wait briefly enough for
  a test. The cheapest interval for a device that fails at a known age
  (surpyval's `ExactEventTime`) is answered right: a life of exactly 1,000
  hours was given 166.7 (a test costing 1, 0.001 demands an hour at 1,000)
  where 1,000 is best.
- `failure_finding` and `optimal_failure_finding_interval` refuse a
  device whose mean life is infinite (some never fail, or the tail is too
  heavy) at once, saying so and to use `failure_finding_window`. They
  summed over the tests for some seconds first, and then advised testing
  less often.
- The longest age or interval within a limit is the last number within it, by
  one bisection (`scheduled_replacement`'s and
  `optimal_on_condition_interval`'s targets,
  `optimal_failure_finding_interval(target_unavailability=)`): the last was
  stepped back to the limit's side, and gave an interval short of it by 1e-13
  of itself. `optimal_replacement_intervals` with `min_availability` or
  `max_cost_rate` holds the optimiser's answer to the target as given (it
  narrowed the target by 1e-12 so the optimiser landed inside), taking the last
  point within it on the way from a start that meets it.
- A unit's expected failures and probability of being down from the exact
  methods (`expected_events`, `expected_failures`, `point_unavailability`,
  `NonRepairable.failures` and what reads them) are worked out as themselves
  where they are tiny (#670). The first unit's failures come from the life's
  own CDF, not one less its survival; the later units' renewals are formed as
  `c * (1 - c)^-1`, not as `(1 - c)^-1` less its 1; and the unit's grid keeps
  its probability of being down, not one less it, which a node's downtime
  integrates, refined to its own size (it was refined to 1e-8 of an hour
  whatever its size); and each term of the later units' failures is to its own
  rounding, by FFTs of the series tilted at several rates, the few terms no
  tilt keeps to it (the first, tiny counts) summed directly. The rounding is
  then not of 1 or of the largest count (the renewals' own is of their
  largest): a lognormal unit from new counts 1.9e-263 failures over 1e-9 where
  it counted 0, a Weibull's over 1e-6 is its closed form where it was 4e-4 off,
  and the instrument air diagram's voting nodes, which fail at 1e-12 an hour,
  are down in proportion to that hazard, where one less the availability was up
  to 4e-5 off. A product of series on the grid that start at their terms `p`
  and `q` starts at `p + q`, exact zeros before (not the FFT's rounding): a
  unit of an exact 50-hour life has no later failures before 50 (it counted
  about 2e-18), and a cold standby pair's grid (`_standby_cycle`) of such lives
  is down 0 where it was 1e-73 to 4e-71; pairs whose lives can end from 0 do
  not change.
- Between the points of a unit's renewal grid, its expected failures, its
  probability of being down and its downtime are read as the renewal equation
  has them there, and no longer on a line (#677). Between two points each is a
  parabola, with the rate the renewals have there (the counts) or the integral
  the grid's own terms have over that step (the probability of being down), and
  the first unit's failures are known at any time from its life's CDF; in the
  step a unit can first fail in, the units down are those that have failed in
  it, and the finer grids a unit starts with start there (at 0, or at the end
  of a guaranteed life). Where what is down at a point is repaired well within
  a step, the probability falls from the point over the time that has the
  step's integral. This is every value over time of a unit that is not a closed
  form (`point_availability` and `point_unavailability`, `mission_availability`
  and `mission_unavailability`, `expected_events`, `expected_failures`,
  `NonRepairable.failures`), and what is priced or counted on them. The largest
  change is where a window is short beside the life: a Weibull(500, 3) unit
  repaired in 2 hours on average is down with a chance of 8.0e-18 a thousandth
  of an hour after its start, as its closed form is, where it was 8.9e-14; a
  unit whose life is offset by 5 hours is down with a chance of 0 until then,
  where a Weibull(10, 1.5) one was given 2.6e-6 at 5 hours; and one failing at
  1e-9 an hour with a LogNormal(0.1, 0.1) repair is down at 1 hour with a
  chance of 9.9203048e-10, where it was 9.896e-10. A pair in parallel, each
  guaranteed for 2,017.5 hours, failing at 1 in 30,000 hours from then and
  repaired in half an hour on average, was given 6.4% too much downtime 10
  hours on, and is now right to 1e-8; and a Weibull(9000, 2.5) unit replaced at
  6,000 hours, repaired as fast, was 4 to 7 times too likely to be down 1 to 3
  hours later, and is now right. A probability of being down, one less it and
  its integral are one reading, so a system's expected failures and downtime
  over a window, integrated from its nodes' curves, are its nodes' own. Values
  at the grid's points do not change (but where a unit's first hours take a
  finer grid than they did), nor does their error, which falls as the square of
  the grid's step.
- A repair time whose model gives no quantiles (a surpyval mixture of
  fixed times, or a model of your own with no `qf`) has them worked out
  from its survival function. Its integrals over the steps of a unit's
  grid were split nowhere without them, and missed a repair far shorter
  than a step: at 50,000 hours a unit failing once in 100,000 hours was
  98% too rarely down with a repair of your own of half an hour on
  average, and down twice as often as it is with one of half an hour or 4
  hours. A repair that takes no time most of the time has its first hours
  followed as closely as any other (59% too rarely down in the first
  minutes, for one in a thousand that takes 4 hours).
- A unit's expected downtime over a window is the integral of its
  probability of being down as it is read between the points of its
  renewal grid (#685, #677), which over a whole step is the integral of
  the grid's own representation of it (product integration); it was the
  trapezoid of the grid's values, under by `h^2 lam / 12`. This is
  `expected_events`' `node_downtime`, `node_unplanned_downtime` and
  `node_planned_downtime`, and what is priced or counted on them:
  `expected_cost`'s `component_downtime`, its `mean` and `by_component`,
  the exact controls of `cost()`, the node downtimes of a conditional
  run, and `maintenance_effect`'s window values. Over whole steps it is
  the grid's terms convolved with kernels integrated over a step (by FFT,
  as the grid's values are, each step's then summed), and over the part
  of a step at a window's end it is by quadrature; a down period starting
  at a known time (a dip: a unit starting down or dead on arrival, the
  first unit's maintenance), whose value is exact at any time, is
  integrated to 1e-10 by adaptive Gauss-Kronrod quadrature, and the later
  age replacements exactly against their reading. The instrument air
  diagram's voting nodes' downtime was 1.4e-5 under mpmath's and is now
  3e-11 off; a unit failing at 1e-9 an hour with a LogNormal(0.1, 0.1)
  repair is down 1.0430296e-9 hours in its first 1.5, its exact value,
  where it was 1.0420e-9; and a Weibull(500, 1.5) unit repaired in 2
  hours on average is down 1.1312e-12 hours in its first thousandth,
  where it was 1.7486e-12.
- Every node's probability of being down over time, whatever its curve,
  and the system's expected downtime are worked out as themselves (#686,
  #689). A unit replaced on a calendar or on condition, tested, upgraded,
  started from a state, on a duty plan or on standby, a nested RBD, a
  common-cause group and the repair crews' chain gave theirs as one less
  the availability, which is only good to about 1e-16 however small it
  is. `point_unavailability`, `mission_unavailability`, a node's downtime
  and the importances over time keep the digits of a small one for each of
  them now: a unit failing at 1e-12 an hour with a LogNormal(0.1, 0.1)
  repair, upgraded at 300, is down at 150 with a chance of 1.1107106e-12,
  its exact value, where it was 1.1106671e-12. `expected_events`'
  `system_downtime` and `system_unplanned_downtime`, and what
  `expected_cost`, the exact controls of `cost()` and `maintenance_effect`
  count or price on them, are the integral of the system's
  unavailability, to its own size, as `mission_unavailability` is, where
  they were the window less the up time, to 1e-8 an hour whatever their
  size: two units in series failing at 1e-13 an hour, each repaired in 2
  on average (exponential), are down 3.9920e-10 hours in 1,000, the closed
  form's value, where it was 3.9904e-10. And that integral no longer stops
  halving its pieces at a step of the curves' grids, which left
  `mission_unavailability` up to 1.4e-7 of itself off. Larger values move
  by up to 5e-6 of themselves.
- A unit dead on arrival and replaced in no time (a life with `f0`) is
  counted exactly at 0 (#673): each start is `1 / (1 - a0)` units at
  that instant, `a0` the chance of a unit dead on arrival whose
  replacement takes no time. A life 30% dead on arrival, replaced at
  once, has failed 3/7 just after 0 whatever other times are asked for
  (with a later time in the same call, to 1e-14, from the renewal
  grid's first cell); it counted 0.364.
- `NonRepairable.failures` from new (`age=0`) counts a unit dead on arrival in
  its chance of a failure over a window more than 0, `F(t)`, as its expected
  failures always counted it; it was conditioned on `R(0)`, leaving them out.
  That is a life with `R(0) < 1`: a zero-inflated life (`f0`), or a diagram
  with such a component. From an age the unit is known to work, as before, and
  a life with `R(0) = 1` is unchanged, but for rounding where its computed
  `R(0)` is not exactly 1 (a `StandbyModel`'s, by about 1e-16). What reads the
  chance follows it: `repyability.schedule`'s forecasts of such a part;
  `NonRepairable.renewal_forecast`'s `failure_probability_without_renewals` and
  its first `risk_before_service` from new (which now agrees with the later
  ones); and `failures(target_failure_probability=)`'s window from new is
  refused at or below the share dead on arrival. A cost limit's ceiling from
  new counts them too.
- `ScheduledReplacement` has a `basis` (`"given"`, `"cost"` or
  `"target"`), and its costs (`cost_rate`, `run_to_failure_cost_rate`,
  `saving_rate`, `worth_it`) are None for a part without prices, which a
  limit and a given interval now allow; its `failure_probability` is the
  life's `ff`, keeping its digits where it is small.
- `RepairableRBD.parameter_sensitivity()` in the long run takes a lever of one
  component through that component alone, where the components are independent
  and constant in time (no repair crews they wait for, no common-cause group,
  nothing on a calendar, no maintenance group): the component's long-run
  Birnbaum importance times its own derivative (and, for the cost rate, its own
  costs), so that a tiny derivative is no longer lost in the difference of the
  whole system's values. The diagram is no longer rebuilt twice for every
  lever.
- `engine="auto"` no longer starts numba's compiling. The first use of the
  compiled loop on a machine (and after numba or RePyability changes) compiles
  it, which takes minutes, and `"auto"` started that for any run longer than
  about half a second of Python. It now runs compiled only when the loop is
  ready in the process or in numba's cache on disk; otherwise the run stays in
  Python, with the same results to the last bit, and a `RuntimeWarning` says so
  once in a process, naming `repyability.warm_up()`. `engine="numba"` compiles
  on demand as before.
- `engine="auto"` chooses the engine of a run made in parts by the whole of it:
  the priced runs of `npv_distribution`, of the switch times and of the
  schedule's forecasts, taken a chunk at a time, and those of `cost_by_window`
  (and so of `events_by_period(cost=True)`), one to each window's end. It chose
  by each part alone, so that a run long enough to repay the compiled loop ran
  in Python when no part of it was. The engines agree to the last bit, so
  seeded results do not change.
- Work that was done again and again is done once, which changes no value: the
  curve of each unit that an analysis over time leaves as it is (`tornado`,
  `parameter_sensitivity` and `importances` with `x` or `window`, and the
  `*_uncertainty` methods), the curve that identical components share in the
  integrals over a window, each node's reliability in
  `NonRepairableRBD.joint_importance` (and so `importances`), and the costs
  from new that `expected_npv` discounts at several rates.
- **surpyval 0.35 is the minimum** (it was 0.31). Besides what an offset fit's
  draws take (below), it puts right, in every diagram, a joint model's
  prediction where the marker acts strongly on the life, the density of a gamma
  process's life and of a destructive test's once few units are left, and the
  quantiles of a model with a small hazard ratio.
- An offset fit's `"fit"` draws (`sf_uncertainty` and every uncertainty method:
  surpyval's refits to resampled data, its `bootstrap()`) are the refits of
  surpyval's case bootstrap, which resamples left- and interval-censored and
  truncated data too: such a fit's offset is drawn with the rest, where it was
  held where it was fitted, with a warning. **Their band is close to surpyval's
  own `cb(method="bootstrap")`, not the same**: a refit whose likelihood has no
  finite maximum is drawn at the estimate it reached, where surpyval's bounds
  count it at the limit it ran to, so the two differ where many refits have
  none (with few failures, say). The band is still `"confidence"`.
  - Where the offset was estimated (not fixed when fitting), the draws warn,
    from the caller's line, that a band from resampling at an estimated offset
    is not a consistent one (Bickel and Freedman, 1981, section 6), with how
    many refits put the offset past the data's first failure, and to fix the
    offset when fitting (`fixed={'gamma': value}`), whose draws then hold it
    with no warning. Where the refits are rough (any with no finite maximum or
    left out, or more than 2% at an unverified maximum, as surpyval warns),
    they say how many had no finite maximum, failed (left out) or stopped at an
    unverified maximum (kept). surpyval's own cautions about the refits, which
    pointed inside RePyability, are said this way instead; any other warning
    from its `bootstrap()` passes as it is.
  - An offset fit whose own likelihood has no finite maximum (surpyval's
    `maximum`) is drawn as before, by default too, with one warning a call
    naming every such node and how many they are: their parameters are where
    the fit's search stopped, not an estimate, so the band is not the
    uncertainty of one; fix the offset when fitting, or give the node's
    uncertainty as distributions over its parameters or a list of models.
  - The offset is held where it was fitted, with a warning saying why, where
    surpyval cannot resample (a model restored from a dict saved without its
    data), where every refit fails, and in `uncertainty_importance`'s delta
    method, which moves the parameters in a covariance with no row for the
    offset (it said surpyval could not resample).
  - With `sampling="sobol"`, the draws' warnings are given once a call: the
    count of the dimensions the draws take gave them too.
  - `expected_npv_uncertainty`, whose draws and variance shares both take such
    a fit, gives one warning for the whole call (it gave one for each), and its
    shares' warning that they hold an estimated offset says that the draws take
    it and `shares=False` leaves the shares out (it pointed to
    `method='sobol'`, which that method does not take); so does its refusal of
    shares for a fit whose parameters the delta method cannot move (a mixture,
    say), which `shares=False` draws. A call on one thread names only the fits
    its own draws take.
- `task_value` with a `Restoration` and neither `mc_samples=` nor `seed=`
  works the value out where it can (UC-112), where it drew a seed and ran
  4,000 simulations: `method` is then `"exact"`, the error is in
  `precision`, and there is no `value_lower`, `value_upper` or seed. Giving
  either asks for the simulation, which answers as it did. `value_plan`'s
  `"task_value"` does the same: its route is then `"numerical"`, and no seed
  is written into the request.
- `sf_uncertainty` and `top_event_probability_uncertainty` of a tree of
  repaired events are refused naming the diagram's methods that answer
  (`to_repairable_rbd().point_availability_uncertainty(t, uncertainty)` and
  `mean_availability_uncertainty(uncertainty)`).
- The simulation of a mission with blocks on standby or repaired during its
  phases is one loop for both. Seeded results are as they were, but in one
  corner: a repaired block that is dead on arrival and used by demands now
  fails in a phase of no duration that does not name it, as an unrepaired one
  does.
- A mission's `expected_mission_time`, where its reliability comes from its
  Markov chain, comes from the chain too, rather than from an integral of the
  reliability over time (the two agree to 1e-14).
- With nothing fitted to draw from, a diagram's `*_uncertainty` methods give
  `uncertainty={node: {parameter: distribution}}` as their example.
- `minimum_effort_allocation`'s refusal of a diagram that is not a series
  system names two methods that take one, `cost_based_allocation` and
  `simple_allocation`; the refusal is still a `ValueError`.
- A per-node option of an allocation (`max_probabilities`, `feasibility`)
  that is not a dict is a `TypeError` that says so.
- An `EventTree` with consequences or an uncertainty is saved as version 2
  of the form, which RePyability 0.21 and earlier load without them. One
  with neither saves as it did.
- A Markov chain of up to 64 states (repair crews, standby groups, common
  causes over time, `MarkovComponent`) is followed over time by doubling the
  time, so it is no longer refused when its rates are far apart (a repair of
  minutes beside a life of decades). Its values move by about 1e-9 of
  themselves at most.
- `MarkovComponent` takes its states in any order: a long chain listed from
  its least likely state no longer fails with a singular matrix.
- `plan_vs_actual` refuses, in place of giving a wrong rest, a component on a
  duty plan that changes over time, and a nested diagram with one, with an
  upgrade, or with replacements at the times of a plan (`"replace_at"`). Those
  clocks count from the plan's start, and the rest from now was valued as if
  they began again now. A pump idle for its first 1,000 hours and then run all
  the time (a failure every 100 hours, 100 each), at 1,000 hours of a plan of
  2,000, was given a rest of 0, where it is -1,000; and an upgrade for 1,000
  due at 1,500 hours inside a nested diagram was left out of the rest (-1,000,
  where it is -2,000). The error says what to do: value the rest with
  `expected_npv(state=)` on a diagram whose plan starts from now. (An upgrade
  or `"replace_at"` on the diagram itself was refused already.)
- A diagram with a `"repair_delay"` is saved as a version that an earlier
  release refuses, rather than read without its delay; every other diagram is
  saved as before.
- `RepairableRBD.crews_couple()` is also True where the crews have a delay or
  working hours, however many there are.
- A diagram with a crew delay or working hours saves its `repair_crews` as a
  dict, which an earlier release refuses (rather than leave them out); every
  other diagram is saved as before.
- A `DegradingNode` of exponential stages of different rates is worked out
  exactly, as the Markov chain it is. Its stages were added up numerically:
  with rates of 0.004, 0.002 and 0.001 an hour, its chance of failing by 0.5 h
  was 3.1e-10, and is 1.7e-10.
- **Every refusal says what to do instead.** Each `NotImplementedError` and
  `ValueError` of an analysis that cannot be worked out names the method, the
  option or the change of model that answers.
- **One way to take a slope, in every `parameter_sensitivity`.** A slope was
  one difference at a fixed step: `1e-5` of the number, or `1e-2` for a
  repaired system's values over time. That is too large a step for some
  numbers and too small for others. Diagrams, networks, fault trees, event
  trees and missions now take differences at a step, at a quarter of it, and
  so on, until they settle on one slope: to 0.1% of itself, or to a change of
  `1e-5` of the value for one of the number by the whole of its size. Of
  several times asked for together, one whose small chance is lost beside the
  later ones is worked out again without them. The guide says how, in
  [How a slope is taken](https://derrynknife.github.io/RePyability/guide/greeks/#how-a-slope-is-taken).
- `rel_step` is now the first and largest of those steps, as a share of the
  number's size, and is `0.01` by default everywhere (`rel_step=None`). The
  slopes do not turn on it, so no call has to give it. So it is for
  `uncertainty_importance(method="delta")` (it was `1e-4`) and
  `differential_importance`.
- A slope that does not exist is `nan`, with one warning that names the number
  and the time. A test interval has none at the very time of a test, which any
  change of it moves past; 0.21 gave a number there that came of its step
  (-0.043 for a unit that fails at 0.001 an hour, tested every 100 hours,
  asked at 500 hours). Nor has the interval of one of two parallel units that
  are off line for their work on the same dates: they are down together for
  less whichever way it moves. Ask a little before or after the time, or ask
  `tornado()` what a change of a size you choose does. The change that one
  more standby unit or repair crew makes is `nan` with the same warning where
  no value can be worked out with one more.
- A number that changes nothing has a slope of 0 itself, where it was the
  rounding of two values.
- How far this moves the slopes. From new, by less than 0.001% where the unit
  has more than about one chance in a million of having failed. Over time, on
  the repaired diagrams that the tests keep, 97% of them by less than 0.1%;
  the rest are mostly in a life's shape early in the life, by up to 1.5%, and
  in how often a unit is replaced or tested, by up to 4% at a time and 15%
  over a window. In the long run by about 0.1% at most, but for a unit
  replaced on condition. What was wrong is below. As they were taken, the
  slopes of 11 of 55 diagrams of the accuracy check were off by more than
  0.1%, of 12 of 60 networks, 13 of 60 fault trees and 3 of 57 missions,
  nearly all of them of rare failures, and those of all 24 units replaced on
  condition; none is now.
- `first_failure_sf` of units with exponential lives and repairs takes any
  rates and any time where its Markov chain has up to 512 states (nine
  units, with a crew each): it too is followed by doubling the time. Ten
  years of units that fail once in a century and are mended in minutes was
  refused.
- **The first failure of redundant units with lives and repairs of any
  kind** (`first_failure_sf`, `mean_time_to_first_failure`) is worked out for
  a redundant part of four such units, or a few more that are alike, with
  exponential ones beside them, where two were the most. `first_failure_sf`
  takes repairs a thousandth of the lives and shorter, which it often refused,
  and units far older than their lives: two pumps in parallel, each a Weibull
  life of 1,000 hours (shape 2) repaired at random in 10 hours on average, both
  6,000 hours old, have a chance of 0.0260 of being down together within 20
  hours. Each value is within `rtol` of itself, however small, where a chance
  of failing under a thousandth of the largest asked for was held to that
  thousandth's: of two of those pumps, new and repaired in 8 hours, 9.83e-9 by
  10 hours, asked for with 1,000 hours, where it is 9.90e-9. What was given
  before moves within `rtol`, but for what is under Fixed.
- One-way networks with many terminals are exact in many cases that were
  refused as too large (UC-204); no value changes. A repaired network with
  capacities is simulated by its own loop, in Python, not as its block
  diagram.
- `RepairableRBD.least_spend_for_downtime` answers with the cheapest of
  every design it has worked out, and tries every design that may be cheaper
  where they are few; the result's `cheapest` says whether it is certain.
- A mixture is compared (`compare(method="simulate")`), paired and followed
  to rare failures (`unreliability_interval`) in diagrams, networks and
  missions, by its quantile function; it was refused.
- `df`, `hf` and `reliability_rate` of a diagram, a fault tree and a network
  are worked out from the parts' own densities (see below), and are now
  `"exact"` in `analysis_routes()` unless a part's model gives no density.
- `analysis_routes()` says that `plan_vs_actual` is refused where it is: a
  diagram of several components of which one has a `"retire_at"` of its own,
  and a `"salvage"` that goes by the unit's age.
- `UnitPlan.analysis_routes()` gives `events_by_period` and
  `failures_by_period` the route they take: numerical, or, where the exact
  methods refuse (a unit that may be dead on arrival under block replacement
  with repairs that take time, say), simulated, their events counted in the
  runs' histories. It said "refused" there.
- **Parts that may be dead on arrival** (a life with `f0`) are counted by the
  windows (`counts_by_window`, `cost_by_window`, `cost_distribution`), the
  forecasts (`failures_by_period`), what a task is worth (`task_value`) and a
  part's `renewal_forecast` on fixed dates, which refused them. Each part put
  in, at the start, at a failure or by the plan, comes after those that do
  not work, `f0 / (1 - f0)` of them on average.
- **Units that may be dead on arrival, replaced on dates** (a life with `f0`,
  or one that could end before 0). The values of a diagram's component under
  block replacement, replaced on condition by its age or at given times are
  worked out where its repairs take no time, however long a replacement takes
  (over time, in the long run, from a state, and kept in service at an
  upgrade); they were refused. Where a repair takes time they still are, and
  `availability()` simulates them.
- `NonRepairable.renewal_forecast(resets=False)` (replacement on fixed dates,
  whenever the part last failed) takes a part of any life, which it refused:
  a pair in parallel (a `NonRepairableRBD` of lives of 1,000 hours, shape 2,
  and 1,500, shape 1.5), replaced whole every 700 hours, fails 0.427 times in
  3,000 hours.
- `RepairableRBD.availability(demand=)` refuses a `DemandSchedule` by name:
  what is delivered against one is `delivery`'s to say.
- **`spares_stock` takes a fleet's units that are block-replaced or tested as
  on the same dates.** Every system of a fleet is swapped, and tested, on the
  same dates, as `method="simulate"` has always run them, so a date's spares
  are asked for at one instant: the last of 20 pumps finds the other 19 just
  taken. The long run took each system to be on dates of its own and each
  demand to come alone. For 20 pumps swapped every 1,000 hours, a spare taking
  2,016, it gave 52 for a fill rate of 0.95 ("0.9618"), of which the shelf in
  the runs meets 0.39; it now gives 67 (0.9647, and 0.966 in the runs). 50
  valves tested every 4,380 hours, a spare taking 4,368, were given 13 where 10
  do. The values take the units as going on asking while they wait for a spare
  (`sources` is None), which holds a little more than is needed, as the warning
  says. The [guide](docs/guide/spares.md#a-fleets-stock-on-the-same-dates)
  shows how to add up a fleet whose systems have dates of their own. The
  components of a part that are block-replaced on one interval, refused until
  now, are counted together too.
- A `Network`'s element that is given no capacity, but whose model has levels
  of its own (a `DegradingNode`, a `MarkovComponent` with a `capacity`, a
  diagram with capacities), carries what its model says; it was taken to
  carry any amount. `capacity={link: inf}` gives it no limit.
- A network with a node's capacity, or with an element at several levels, is
  saved as version 2 of its form, so that an earlier release refuses it
  rather than reading it without them.
- The best rule for replacing at opportunities, over a calendar of stops that
  repeats, is found by making a rule better until none is better, and no longer
  by sweeping the calendar again and again. A policy's `settings` have
  `improved`, the times its rule was made better, in place of `sweeps`,
  `converged`, `cost_rate_bounds` and `npv_bounds`.
- **The age from which a rule replaces at an opportunity** is the one at which
  keeping the part and replacing it cost the same, read between the steps of
  the grid. It was the first step past it, so that a part just old enough was
  kept, up to 0.6% dearer for one stop on a date of its own: the guide's annual
  shut replaces from 87.96 days, not 88.375.
- What a `UnitPlan` refuses names methods that a plan can reach
  (`diagram().availability()`, `diagram().cost()`), and `npv_distribution`'s
  refusal no longer says that `expected_npv` takes every plan it refuses. The
  warnings of opportunities off the grid, and of older ages kept, say what to
  do.
- **`spares_stock` warns where a stock is an approximation**, or comes from runs
  of the shelf, and says how to get the shelf's own numbers
  (`method="simulate"`, over a horizon of many lead times). It is exact for
  units of one constant failure rate replaced in no time. For others it can be
  several percent off where stock-outs are common, and only the result's
  `method` said so.
- The counts under a calendar policy that replaces nothing by the last window's
  end are worked out as run to failure; its windows then name no `kinds` of
  planned replacement.
- **`RepairableRBD.barlow_proschan_importance` over a window** takes units that
  fail at one instant (as two that are dead on arrival do) one at a time, in
  the diagram's order, as the simulation does: the one whose failure stops the
  system has the credit, which was split among them.
- `point_unavailability()`, `point_availability()`, `failure_frequency()` and
  `availability_rate()` warn where a time asked for is soon after a tested unit
  that was put in later, after a test or a repair that takes a varying time,
  may first fail, once its guaranteed life is over, and the value may be off by
  about 0.1% or more.
- `optimal_inspection_intervals` warns where a shorter interval than the best it
  found could not be compared with it.

### Deprecated

- **Stops on dates for a life that names no unit.** Given `now=`,
  `optimal_opportunity_policy`, `opportunity_policy_cost` and
  `optimal_next_replacement` take the times of a life with no unit as hours, as
  they did, and now say so with a `FutureWarning`: 0.23 will refuse. Give
  `unit=` (the unit the life was fitted in, such as `"days"`), or a model that
  carries it (surpyval's `unit=`). It is the same for a life in a unit that is
  no time, such as km, with no `plan=` to turn it into dates. With `horizon=`,
  and at stops on given dates, 0.21 ended in an `AssertionError`: these answer
  too, in hours, with the warning.
- **A forecast given a policy timed from another day.** `failures_by_period`
  takes the stops of a site's policy (`calendar=`) as if they were timed from
  the forecast's start, on its plan. Where the policy was worked out from
  another day, or on another plan, that puts them off their dates: it warns
  now, and 0.23 will refuse. Work the policy out with `now=` the forecast's
  start, and `plan=` its plan.

### Fixed

The numbers given as wrong are 0.21's, or those of the code just before the
correction, from which 0.21's own can differ a little.

- `optimal_failure_finding_interval` finds the cheapest interval wherever
  it is. It was the best of 200 intervals from a ten-thousandth of a mean
  life to 20 of them: the first of those where a failure is so dear that
  tests pay oftener (a device failing at 0.001 an hour, a test costing 1
  and a device down 1e9 an hour: 0.1 hours at 50,008 an hour, where
  0.0014 hours at 1,414 is best); a dip beside the lowest for a life that
  ends in a narrow range of ages (29% dearer for a normal life of 1,000
  hours, 10 either way); and 20 mean lives where testing never pays,
  where `interval` is now `inf`. An answer that was right is the same,
  its cost to 1e-14.
- A discounted cost counts the units dead on arrival. For a life some
  of whose units fail at once (`f0`), the equivalent annual cost at a
  discount rate took each new unit as one that had started: for a
  `Weibull([1000, 2.5], f0=0.3)` whose failures cost 5 and planned
  replacements 1, at a rate of 0.0004, 0.00445 at the best age where it
  is 0.00721. So did what is worked out from it: `age_replacement_value`
  and `optimal_replacement_policy` with a `discount_rate`, a component's
  own cost in a diagram (`optimal_replacement_intervals` with a rate, for
  its replacements by age and its tests), a new part's
  `failures_by_period(for_ever=True)`, and, with no discount, a new
  part's `delay_effect` and the calls that take it, which now give the
  chance of failing that `failures` does. A part with none dead on
  arrival is unchanged.
- A campaign flies a mission on the lives the mission has. A phase's own
  life model or covariates for a block (`BlockSetting(model=)` or
  `covariates=`) were left out, and the block ran on its node's: a leg of
  a mission whose second phase of 10 runs its one block at a failure rate
  of 0.05, and its first at 0.001, was completed with a probability of
  0.980 where the mission's is 0.600. Set alike in every phase, they are
  now the component's life in the campaign; a life that changes by phase
  is refused, as `Leg` said it was. And the refusal of a component whose
  model differs between two legs, which says to hand the state from one
  campaign to the next, gives the factor its ages need where the change
  rescales its time (an accelerated-life model at other covariates).
- The cheapest replacement age is the least of the whole cost curve.
  Without a discount rate, `NonRepairable.find_optimal_replacement` and
  `optimal_replacement_policy` searched downhill from the mean life. The
  cost rate of a life with a long tail dips early and is all but flat
  beyond, and that of a mixture can dip twice, so the search could stop
  at the wrong dip or find none and say never to replace. A
  LogNormal(6.9, 1) unit whose failures cost twenty times a planned
  replacement was never to be replaced, at 0.01223 a unit of time;
  replaced at 181 it costs 0.01032. A `StandbyModel`'s search, on ages
  evenly spaced up to its oldest, stepped over a dip far below them: two
  exponential units of mean life 10 and 10,000 in cold standby, failures
  costing 5,000 times a planned replacement, were to be replaced at 131,
  at 0.469, where 8.25 costs 0.281. Every life is now scanned over every
  decade of its ages, as it was with a discount rate. The
  `optimisation_results` attribute is now scipy's result for the
  last step of the search, its `x` the age (it was the age's logarithm).
- `NonRepairable.avg_replacement_time`, and `cost_rate` with it, at an age
  far past the life. Replaced at 10,000,000, a Weibull(1000, 2.5) unit had
  a mean time to replacement of 0 and an infinite cost rate; it is 887.3,
  its mean life. A standby pair's was 12,500 at 100,000,000 for a mean
  life of 2,249. At an infinite age it is the mean life, infinite for a
  LogLogistic(1000, 0.9), where it was -10,206. A standby arrangement's
  costs with a discount rate had the same fault for a life with a very
  long tail.
- Replacement on condition (`policy="condition"`) where nothing can
  happen to the unit in its first inspections. Over a window its intervals
  were taken to have settled into repeating at the first two alike, so such
  a unit was never replaced and never failed, however long the window; and
  in the long run a unit first replaced after more than about 22
  inspections raised a `ZeroDivisionError`. A Weibull(10000, 8) unit
  inspected every 100 at a threshold of 1e-4 is replaced 4.998 times in
  20,000 (it was 0 times), and 2.6305e-4 times a unit of time in the long
  run (it raised). The intervals are now followed until they repeat, and a
  cycle until it has ended; a unit some of whose cycles never end (it may
  never fail, and never reach the threshold) is refused in the long run,
  saying so.
- A planned replacement that outlasts its interval is planned downtime to
  its end. Past the next replacement due, its downtime was counted as
  unplanned, over a window and in the long run (the total was right): a
  unit that never fails, replaced every 100 with each replacement taking
  150, is down 700 of 1,000 as planned and 0 unplanned, where it was 500
  and 199.9; and 75% of the time in the long run, all planned, where it was
  split 50% and 25%. The end of one of a fixed length is exact, where it
  was spread over a step of the grid; and so is the age, at its first
  inspection, of a unit put into service at the end of the repair of a
  fixed length that it started in: a Gamma(3, 0.02) unit 4 hours into a
  repair of 60, inspected first at 60 and every 100 from then, is down at
  61 with a chance of 1.547e-4, where it was 1.555e-4.
- A unit long in service (`NodeState(stationary=True)`) whose tests take
  time may be in one at the start: that test is planned downtime, where it
  was counted as unplanned. Tested every 100 for 10, half way through a
  test at the start, a Weibull(900, 2) unit repaired in 20 is down 89.57 of
  1,000 as planned and 78.24 unplanned, as from anywhere else in the
  interval, where it was 85.09 and 82.71.
- A unit back from a replacement, or from the repair it started in, just
  as its next planned stop falls due misses that stop, as in the simulation
  (at one instant a stop comes before a restoration); the exact methods
  took it as back. Inspected every week and replaced on condition in a
  week, a Weibull(26, 3) unit has 488.85 inspections in 520 weeks
  (simulated 488.82), where it was 511.50.
- In the long run, a unit replaced on a calendar (under block
  replacement, on condition or at a shutdown) was back from a replacement
  that takes time somewhere in a step of the grid over its interval, a
  2,000th of it (4.4 hours in a year), not when it was done, so that what
  else is down just then did not fit it: the shutdown itself, or a unit
  replaced at the same time. A line shut for 72 hours a year, its pump (a
  Weibull(30000, 2), repaired in 24) replaced then, is down 71.99 hours a
  year as planned and 1.96 unplanned, as in its settled years, where it was
  71.15 and 3.88. Two units in parallel, replaced together every 8,760,
  were both down 6% too little for replacements of 5 on average
  (exponential) and 93% too little for ones of 0.3. Every long-run value
  (availability, frequencies, `maintenance_effect`, importances,
  `expected_cost_rate`) now takes a replacement at the time itself, from
  how long one takes.
- The unavailability of a unit replaced on a calendar and repaired
  quickly. With repairs of a random length far shorter than that step, it
  and the downtime over a window were far too small: replaced every 8,760,
  a Weibull(30000, 2) unit repaired in 0.01 (exponential) was down 3.5e-10
  of the time, where it is 9.46e-8, its failures of a mean repair each. And
  whatever the repair, the unit's own long-run value (`node_availability`)
  was off by 3.4e-9 for that unit, so that a small unavailability was 0; it
  is its failures' and replacements' mean times over its cycle now. One
  replaced every 100, a Weibull(3e8, 2) unit repaired in a Weibull(3, 3),
  is down 2.977e-15 of the time, where it was 2.86e-14.
- A unit's unavailability at a time was taken to have settled at its
  long-run value once within 1e-10 of it, whatever its size, so a tiny one
  was held there while it still moved: a Weibull(1000, 10) unit repaired in
  about 1e-9 was down with a chance of 1.056e-12 at 8,500, 9,000 and 9,500
  alike, where it is 1.172e-12, 9.40e-13 and 1.169e-12 (in proportion to a
  repair 100,000 times as long, as it should be).
- A unit started from a state, or maintained at shutdowns, lost about 1e-8
  of its probability at its first block time or shutdown, which was counted
  as unplanned downtime: up to 5e-6 of it.
- A unit started from a state and replaced at given times (`replace_at`, or
  at a shutdown's `times`), two of them much closer together than the start
  is to the first: at 60, 70 and 200 from an age of 30, say, raised a
  `ValueError` about the shapes of its arrays.
- The system's planned outages (`system_planned_outages` of
  `expected_events`, `expected_events_by_window` and a calendar's
  `events_by_period`), where a component is replaced or tested at fixed
  times and started from a state, could stop growing with the window, or
  raise an `IndexError`: a part replaced every 720 from an age of 147.89
  gave the system 2 planned outages over 4,586 hours and 2 over 29,016,
  where it gives 6 and 40. (The component's own counts were right.) It hung
  on how the time of the event from which the counts start to repeat was
  rounded, and came to about one in five of the cases tried.
- A window that ends just as a replacement, an inspection or a test falls
  due leaves it out, however the two times are rounded. The system's
  planned outages could be one too many.
- A component replaced on condition and started from its settled state
  (`state="stationary"`) at an inspection counted that inspection too: 9.96
  inspections in 950 hours, inspected every 100, where there are 8.97.
- `mean_up_time` and `mean_down_time` of a system with planned outages.
  Where a component replaced in no time (on a calendar or on condition) sat
  beside outages on another interval, its own interval was left out, and its
  chance of being down at each outage was read at the wrong ages: in
  parallel, one replaced every 100 taking 5 and one every 150 in no time are
  up for 4,808 at a time and down for 4.18, where it was 2,680 and 2.33. And
  a shutdown that starts a third of the way through the calendars' common
  period, or at another share of it that rounds, was not counted as an
  outage: two in parallel, each shut for 10 of every 30, one after the
  other, are down for 6.31 at a time, where it was 7.33.
- `availability_rate` where a repair, a replacement or a test of a fixed
  length ends: its units come back together, a jump that `jump_times`,
  `jumps` and `node_jumps` left out in about half of the schedules tried,
  wherever the end (a start plus a length) rounded to just before the time
  the curve turns at; and the rate at exactly that time was the jump over a
  step (24,510 an hour, where it is -4.6e-6 just before and just after).
- `expected_events` warns where its planned and unplanned downtime are left
  out (`None`) because they would take too many steps, and says why.
- `NonRepairable.cost_by_window` and `cost_distribution` with planned
  replacements, and `schedule.failures_by_period`, which asks the first, in two
  cases:
  - a planned replacement due on a window's edge is the next window's, in any
    unit. Where the unit rounded the two times apart it was counted in the
    window before, or the chance that the part had not failed by then was lost,
    and `precision` need not have shown it: a Weibull(5, 2) replaced at an age
    of 0.7, with windows ending at 2.1, 4.9, 7 and 10.5, had 2.94, 3.92, 2.94
    and 0.88 expected planned replacements where it has 2.00, 3.99, 2.99 and
    4.98, as in sevens, and a part all but sure to reach its age raised
    `ZeroDivisionError` (replaced every 0.6, over 48). The simulations counted
    such a one in the window before. An edge that only rounding tells from a
    replacement's time is now taken as at it.
  - age replacement over more than 30 of its intervals: the tail left out of
    the failures was left out once for each planned replacement that could come
    before it. A Weibull(100, 1.5) replaced every 1 had 1.98 expected failures
    over 2,000 where it has 2.00, with a `precision` of 0.04, and a
    Weibull(365, 2) due now and replaced every 292 had 34.2 over 17,628 where
    it has 34.6, with a `precision` of 1e-6. The tails are now followed over
    every number of planned replacements, on a grid of the interval's own, and
    the time goes with the failures there can be, not with the planned
    replacements.
- A surpyval model with a hazard ratio (`surv.Weibull.from_params([1000, 2],
  hr=4)`, the life of a Weibull(500, 2)) is the life it states wherever
  RePyability reads a life's parameters: they are read in one place
  (`_model_utils.life_parameters`), which folds the ratio into an Exponential's
  rate and a Weibull's scale, and leaves any other model with one to the
  general route. Each of these left the ratio out, and is corrected (the
  numbers change for such models alone):
  - the life left at an age in a simulation (imperfect and minimal repair, a
    task that restores in part, a duty plan's unit, a unit started from a state
    at an age, and the repair or task under way in a state): an Exponential's
    and a Weibull's closed form drew the base model's life (832.55 for `u =
    0.5` from new where its `isf(0.5)` is 416.28), and any other model's draw
    through surpyval's `conditional_gaps` left the ratio out too (surpyval
    0.35, now the minimum, takes it);
  - a minimally repaired Weibull replaced at its `n`-th failure: the exact
    cycle took the base model's power law (a mean availability of 0.9823 where
    it is 0.9652 for that model, repaired in 10 on average and replaced at its
    third failure);
  - an Exponential life with demands on it (a `"demand"` at a rate): its
    failure rate left out the ratio;
  - `stress_strength`'s closed forms: a Weibull or Exponential took the base
    model's parameters, and a Normal or LogNormal with a ratio the base model's
    closed form (now worked out numerically);
  - the typical failure time of a limited failure population's units that fail
    (the scale of grids and searches), which rebuilt the model without its
    ratio;
  - two models that differ only in their hazard ratio were taken as one:
    identical components shared one curve, so the values over time took one
    unit's for the other's (a Weibull(1000, 2) at a hazard ratio of 4 in
    parallel with a Weibull(1000, 2), each repaired in 10 on average:
    `point_availability` at 100 and 600 was 0.9999507 and 0.9994858, and is
    0.9999874 and 0.9997862, as for a Weibull(500, 2) beside it); a standby
    group's units were taken as alike (that unit and two Weibull(1000, 2)s, two
    operating and the third a cold spare: survival at 800 and 2000 was 0.0827
    and 3.8e-10, and is 0.4785 and 0.00197); and units with a shared
    uncertainty were taken to have one model;
  - an Open-PSA export refused an Exponential or Weibull life with a hazard
    ratio; it writes the rate and scale with the ratio folded in.
- A task by use with `visits=` whose due fell on a visit's day, after
  that day's midnight, was taken as done at the midnight, before it fell
  due. Done there, with `resets=True`, it counted on from the meter at
  that midnight, so the next due came early (runs of 3 h a day from
  13:00, 10 h dues, a visit every day: 110, 119, 128 and 137 h, now 110,
  120, 130 and 140 h), or, where the meter ran an interval or more from
  the midnight to the due, met the same due again; with `resets=False`
  it always met it again, for a million passes, and raised. Due on a
  visit's day, it is done when due, as with no visits (dates of calendar
  tasks are unchanged), and `task_value` values it then too: it took
  every task with visits at midnight, so with a visit each day it
  replaced a part every 30 h at 24, 48, 72 h, now at 30, 60, 90 h, as
  `Task.due` lists them (one rule for both).
- A task by use on fixed readings (`resets=False`) counts its dues by their
  index, and goes on from its own due once that is reached. It counted on from
  the meter read back at the date, which could fall short of the due's reading
  (the moment rounded to the microsecond: 1023.6 read as 1023.599999999938,
  every 0.01 h on a range of rates; or an interval of a few hundred last bits
  of the reading, 7.3 h at 1e9 h), and met the same due for a million passes
  and raised.
- `Task.due` refuses the same due twice (an error in RePyability, to
  report), and, at once, a task by use whose interval is under 2**-40 of
  the reading (the last reading, or the meter at the period's start),
  where the dues could not be told apart: it laid out a million of them
  before it raised, or gave one or none where the meter did not move.
- `on_condition` refuses a miss it would sum over more than 200,000 inspection
  intervals (a tiny `detection_probability` at a short interval), naming what
  to change: it returned the partial sum (a Weibull warning of scale 30 and
  shape 2, every 1e-4, `detection_probability=1e-6`: 0.32 for a miss of about
  0.77). The sum stops by one rule, at the cap as before it: once what is left,
  at most `q^k` times the warnings yet to end, is within 1e-16 of it.
- `on_condition` counts a warning of length 0 (a warning model with mass
  at 0, `sf(0) < 1`) as missed: it was counted as found.
- `on_condition` with a warning model and an interval thousands of times
  the warnings' mean integrates the warning's survival on pieces between
  its quantiles: it gave a detection of 0.
- `on_condition`'s failures (warnings missed) are worked out as
  themselves, not as one less the chance of finding them, which rounded
  a miss below about 1e-16 to 0: a fixed warning's from its closed form
  (its remainder exact), a warning model's as a sum of parts none of
  which is subtracted or multiplied by the interval, from its CDF where
  few warnings have ended, the sum ending where what is left is a
  rounding of the miss.
- `optimal_failure_finding_interval(target_unavailability=)` works out
  the interval for a life that is not exponential: it searched from a
  hundred-millionth of a mean life, where the sum over the tests is too
  long, and refused. The answer is the longest interval there is, though
  a life that ends in a narrow range of ages has several stretches of
  intervals within a target (a `Weibull([1000, 10])` device is down 20%
  of the time tested every 595 hours, and every 1,184), and the
  unavailability it reports is within the target. A target that an
  interval of 50 mean lives keeps (98% or so), refused as needing no
  testing, has its interval too. An exponential life's target at or below
  1e-9 works (it raised a sign error); its unavailability is taken from
  its series where it is small, where the closed form cancelled (results
  move by 1e-15 to 7e-10, towards the exact). The sum over the tests ends
  where what is left is a rounding of the unavailability, the rest taken
  as its integral (it ended at an absolute survival, off by up to 1e-5 of
  a small unavailability).
- A hidden failure tested at given times (`failure_finding_window`, and
  `task_value` with `Finds`) reads the chance of being failed and the
  time failed between its grid's points to a higher order (#680): a
  parabola through the chances where Richardson's step can be taken, and
  that parabola's integral. The step was taken between the points on two
  straight lines, each with its own error there, and the result cut off
  at 0. A new Weibull(10, 2.2) device never tested has a chance of
  0.909681865 of being failed at 14.9, as its life has it (0.909681990
  before), and a trip failing at 0.1 a year one of 9.9970e-5 a
  thousandth of a year after a test (9.9974e-5). The time failed no
  longer falls between two times (by 1.1e-6 just after a test of a
  Weibull(1.263, 4) device). What the tests find and the totals over the
  window are unchanged, and a present value moves in its last digits (by
  2e-13 of it in UC-54's example, towards the exact one).
- A phased mission's importance measures (`birnbaum_importance` and
  those built on it) held a block "failed from the start" in a phase in
  which it is guaranteed (it cannot fail there): it is now failed from
  the first phase it can fail in, on the decision diagram and on the
  Markov chain alike. A block guaranteed where it is needed and needed
  nowhere it can fail now has an importance of 0, not near 1.
- The documentation's checks now read a quoted list, tuple or string after `->`
  (`# -> [..]`, `# -> (..)`, `# -> '..'`) and a `# -> ...` line right after a
  statement, which were taken as remarks and not checked. Five such quotes were
  wrong and now give what the code does: the structure summary of a 2-out-of-3
  vote (3 components, 3 cut sets), the route of the JSON NPV call
  (`'numerical'`), the cheapest scheduled replacement of the maintenance
  guide's bearing (217 days at 0.9762 a day), the network tornado's first row,
  and the block-replaced pumps' spares method (`'approximate'`: 0.21's note
  that they had the shelf's values from the runs was mistaken, as their
  stock-outs one spare short are not common enough to simulate). The 2-out-of-3
  vote's path and cut sets in the building guide are now quoted as checked
  lists, without the vote, which the structure folds out. Quoted dicts, `inf`
  and `nan`, and quotes that run over several comment lines are read too, and
  an arrow quote that opens as a value but does not parse fails the check
  rather than passing as a remark; so the repairable guide's node
  availabilities no longer list the input and output nodes `s` and `t`, and two
  quoted numpy arrays are written as lists.
- A campaign's exact values for a unit started far in its life's tail
  (its probability of having failed by its age rounding to 1): the
  chance of failing from its age is now a difference of the survival
  function there, where a difference of `ff` gave 0 (`completion()`
  then gave 1 and `failures()` 0).
- The simulated first failure of a system that is down at the start
  (`first_failure_sf` and `mean_time_to_first_failure` with a `state` and
  `method="simulate"`): it has failed at 0, as the exact methods and the
  documentation have it, where each simulation waited for the system to
  be repaired and fail again. Two units in series, each an
  Exponential(1/300) repaired in an Exponential(1/10), one of them down:
  the mean is 0 and the reliability 0 from the start, where they were
  about 160 and 0.55 at 100.
- **A part already past its replacement age**, in `failures_by_period` with
  `every=`: it is replaced as the forecast starts, and its next replacement,
  due just as a run stops, is counted in that period. A part 44 h old, replaced
  every 40 h on weekday shifts of 8 h, is replaced twice in the first week and
  once in each after it; 0.21 gave once in the first too.
- **A unit that may be dead on arrival, none of whose live ones can fail
  before the last time asked for**, has its small chances of being down to
  their digits: with 36% dead and repairs of 3.3 h on average, one of 1.5e-9
  was 0.35% too large.
- **Just after a replacement age**, new units are in together: their failures,
  and how many are down, are followed closely from that moment on, not on
  steps of a fraction of an hour. For a gamma life of mean 1,000 h and shape
  0.4, replaced at 1,000 h in no time, 0.21 gave 88% too few failures in the
  first 36 seconds after it, and 58% too many between 6 and 18 minutes after
  it (shape 0.7: 65% too few, 1.4% too many). With repairs of 10 h on
  average, the chance of being down 6 minutes after a replacement of an hour
  is over was 5% too small (shape 0.7: 2% too large). For a unit that wears
  sharply (a Weibull life of 1,000 h and shape 12, replaced every 1,000 h,
  repairs of half an hour), it gave 3.3e-7 at 2,001 h for 1.5e-7.
- **Just after repairs of a fixed time are over**, the units that failed as
  soon as they were put in are back together, and those dead on arrival then
  are back as long after that, and again: they are followed closely from each
  of those moments on too. For a gamma life of mean 700 h and shape 0.7, a
  fifth of the units dead on arrival and repairs of 50 h, 0.21's chance of
  being down was 12% too small 18 seconds after 50 h and 12% too large 18
  seconds after 100 h, and still 6% too large 3 minutes after 100 h.
- The probability of being down of a unit replaced at an age soon after its
  guaranteed life (an offset) is followed on steps that resolve the ages it
  can fail at: a very small one, that takes several failures in turn, was up
  to 0.3% off.
- **As the units that a replacement put in come to the end of their own
  guaranteed life**, where the replacement takes a time that varies: they can
  fail from many times on, one soon after another, and a repair far shorter
  than those are apart was not followed. A part guaranteed for 60 hours and
  then failing early (a Weibull life of 1,000 hours and shape 0.7 from there),
  replaced at the age of 400 hours for 5 hours on the mean and repaired in 12
  minutes, was given as down 0.078% of the time six minutes after 460 hours
  where 0.035% is right, and with repairs of 4 hours 0.207% after a quarter
  of an hour for 0.199%.
- **A life that ends exactly as a mission does has failed**, in any unit of
  time, in `PhasedMission` and `Campaign`, exact and simulated: a mission of
  seven phases of 3,000 h on a part that lasts 21,000 h had a reliability of 0
  in hours and of 1 in years, and a campaign's simulation counted its last
  mission as completed.
- **A warm or cold standby pair's long-run values that do not settle** warn
  each time they are asked for. They are kept for the pair's models, and only
  the first value asked for of them warned.
- **A unit replaced at an age whose new units often fail at once** (a gamma
  life of shape 0.24, say) has its values right about each age: units that
  had failed twice soon after the age before were taken to come to theirs
  before it. Replaced every 5,936 h in no time, the replacements expected
  just before 2, 3 and 4 ages were 0.9855, 1.9160 and 2.8243 for 0.9627,
  1.8971 and 2.8104, and with repairs of 3 h the chance of being down 7 h
  after the first age was 0.0111 for 0.0098. Such a unit is followed on a
  finer grid, which takes up to a few seconds.
- **A unit of a guaranteed or exactly known life that no task replaces**, put
  in late after a repair of varying length (down at first, dead on arrival,
  or, for an exact life, as every unit after the first is), has the right
  values just after its first possible failure: with 1,000 h guaranteed and
  repairs of 10 h on average, its chance of being down half an hour later was
  2.7e-8 for 4.1e-9, and with a life of 1,000 h exactly it was down at 2,000 h
  with a chance of 0.023 for none.
- **An upgrade under age replacement** gives the right values at the very
  times that its new unit is back, comes to its age and is back from that,
  where these are known (it read those of an instant before, or something
  between), and a unit back from a repair or a replacement at the instant of
  the upgrade is no longer replaced again, as in the simulation. Replaced at
  the age of 783 hours for 24, and upgraded at 807 hours as the first
  replacement ends, a part was given 52.7 hours of planned downtime in 2,000
  where 43.3 is right. In the hours about those times the chances were off too:
  an exponential life of 3,000 hours, replaced at the age of 1,000 for exactly
  40 and upgraded at 1,500 hours to one of 5,000, was given as down 0.336 of the
  time just before its new unit comes to its age, where 0.008 is right. And
  where an upgrade fell just as a replacement ended, every value after it was
  `nan` for a unit guaranteed for longer than the age.
- **A part guaranteed for a time whose units often fail just after it** has its
  expected failures right: in 2,000 h, guaranteed for 1,000, a gamma life of
  shape 0.111 gave 0.8749 for 0.8184 (and in 2,000.1 h 0.8822 for 0.9055: some
  of the second units have failed), and a Weibull of shape 0.4 0.6330 for
  0.6321.
- **Small amounts keep their digits**: a discounted cost by category, component
  and period is held to its own size (`expected_npv` gave 4.7610e-7 for
  4.7737e-7 beside costs of thousands), the failures by period of a part
  just changed are counted from it (9.983e-13 for 1.0000e-12), and so are a
  unit's under block replacement over a window far shorter than its interval
  (1.23e-9 in the first 0.01 h for 1.23e-10: a Weibull life of 900 h and shape
  2, replaced every 200 h).
- **`failure_finding_window` leaves a test on the window's end to the next
  window**, in any unit of time: tested every month over seven it paid for
  seven tests, where six fall inside, and refused the times if their sum
  rounded past the end. One given there is left out of `test_times`.
- **A device tested on several dates while the plant stands** has those as one
  test in `task_value`'s `unavailability_with`: tested every midnight on a
  plant that runs Monday to Friday, it was given Friday's 1.6% all weekend
  though Saturday's test had found what failed.
- **A task by use that falls due in the hour that comes twice**, as the clocks
  go back, is done in the one of the two that its use is reached in:
  `task_value` and the counts by period had it done in the first, up to an
  hour of running early (at 8.5 h for 9.5 on a night shift in Havana).
- **What falls as a window ends is outside it in any unit of time**, in the
  exact methods as in the simulation: `expected_events`, `expected_cost`,
  `expected_npv` by period, `plan_vs_actual` and what is made of them. A date
  that rounding put just before the end was counted: a unit replaced every
  54.5 h at 100 a time cost 900 over ten intervals in hours and 1,000 in
  years. A log's event at a period's end is likewise in the next period, and
  a value over time asked for a rounding before a date is the one just after
  it, a diagram's as a repaired fault tree's or network's, and a unit's after
  an upgrade: one tested every 0.7 h and upgraded at the third test was down
  with a chance of 0.23 at its twelfth, 8.4 h, where the test has just renewed
  it.
- **A life along a covariate that changes continuously** (a surpyval
  `CovariatePath`, or a condition of the time since the last service) is drawn
  faster. The path's points and breakpoints now reach surpyval's quadrature, so
  a life near a sharp change is right to 1e-10 of its cumulative hazard, where
  it could be 1.5e-4 out; seeded results on such a path may move by as much.
- The long-run values of a `RepairableRBD` in which two or more components
  have cycles made of fixed times alone (a life known exactly, with a fixed or
  instant repair), or one does beside work done on a calendar, warn: such
  components never lose step, and the number given is the average over every
  way they could be in step. It was given with no word.
- A unit already in service (a state's age) whose covariates change
  continuously on the diagram's clock (a surpyval `CovariatePath` as its
  `"covariates"`) can be simulated: it stopped with "The path starts at 0: it
  has no value before it".
- A `JointNode` whose marker acts strongly on the life: with an accelerated
  model of shape 3, an effect of 3 and a spread of 0.5 between units, the
  chance of failing was up to 7% off. surpyval 0.35, now the minimum, has it
  right, or warns.
- `compare` of two diagrams, networks or fault trees that may both never fail
  warns that the difference of their means is no number, and says what to
  compare instead; it gave nan and said nothing. Simulated, where only one of
  the two may never fail, the interval's limits are infinite too, not nan.
- `RegressionNode.mean()` and `random()` of a zero-inflated regression give
  its mean life and its lifetimes, the units dead on arrival at 0. They were
  refused as if the model were a semiparametric one, though a diagram of the
  node gave the mean.
- A `RegressionNode` of a regression with coefficients on several parameters
  (surpyval's mixture cure, zero inflation or distributional models) loads
  back once saved, alone or in a diagram, a network or a fault tree, and
  takes such a model rebuilt by `with_params`. It counted the coefficients
  as covariates, and refused the unit's own.
- **The long-run failure frequency of a tested part whose life has hard
  limits**, or nearly always ends in one part of the test interval, was up to
  4% off: a life spread evenly between 20 and 30 hours, tested every 25 hours,
  failed 0.02557 times an hour, where 0.02667 is right (1 / 37.5). A part
  whose life is a fixed time (`ExactEventTime`) is now refused by name for
  every exact value: its long-run unavailability was given, up to 0.06% off,
  and its failure frequency refused with surpyval's words on densities. One
  some of whose units never fail is refused by name too, at once, and
  `analysis_routes` says so: it said the values were worked out, and they
  were refused.
- **The values over time of some ordinary tested parts were refused** ("The
  renewals at the tests settle too slowly to add up"): 3 to 4 in 100 of parts
  drawn at random, those whose life nearly always ends before the next test.
  They are now worked out as the others are.
- **Parts tested for hidden failures that may be dead on arrival were
  simulated wrongly, and miscounted by the exact methods.** A dead unit put
  in at a test waits for the next test. The simulations found it at the test
  that put it in: with 2 in 10 dead, lives of 500 hours and a test every
  100, they had the part down 9.3% of 1,000 hours where 15.0% is right, as
  the exact value was. `expected_events` left out the failure of a
  unit dead at 0 (2.12 for 2.32), and the long-run values the failures of
  those put in at tests (`system_failure_frequency`,
  `mean_time_between_failures`, `mean_up_time`, `mean_down_time`, a safety
  function's PFH: 1.73 per 1,000 hours for 2.17). A state of age 0 with a
  `since_scheduled` took the unit as known to work; it is one not yet tested.
  Seeded results with such parts change, on both engines.
- **`failure_finding` and `optimal_failure_finding_interval` had a test in
  no time find a device dead on arrival as it was put in**, where a diagram
  has it wait for the next test: 22.0% down for the 29.7% that is right (a
  Weibull life of 1,000 hours, shape 2, 2 in 10 dead on arrival, tested every
  500 hours). All of them now follow the diagram's rule, and
  `failure_finding_window`, which followed it, no longer needs a very fine
  grid for such devices (3 minutes and more for four tests).
- **Planned outages were miscounted where one part goes off line for a test,
  or a replacement on dates, at the instant another's test renews it.** The
  part goes off line first, as the simulations and the guide have it, and the
  exact methods renewed the other first: for two in parallel tested together
  every 100 hours, one for 2 hours and the other in no time (lives of 200
  hours), they gave no planned outages in 1,050 hours where 3.93 is right,
  and in series 10 for 6.07. `mean_up_time` and `mean_down_time` follow (in
  series 77.5 hours up for the 55.4 they gave). Parts in a common-cause group
  are counted the same way.
- **Planned outages that depended on the unit of time.** Work that falls due
  together by intervals of its own (every 163.5 hours, every 109 and every
  54.5) falls at times that differ in their last digits, and was taken as one
  thing after another. Two of three needed, two that never fail replaced on
  those dates for an hour and the third tested in no time (a failure in 1,000
  hours), have 2.318 planned outages in 681.25 hours; 0.21 gave 2.000 in
  hours, and 2.212 with the same system in months. Dates within a rounding of
  each other are now one instant, over a window as in the long run. A set-up
  that two such replacements share was paid for twice where their dates came
  apart: 681.25 hours of two units replaced every 54.5 and 163.5 hours, a
  set-up costing 500, cost 6,000 in set-ups given in hours, and 8,000 with the
  same units in months.
- **A simulation takes times that only rounding tells apart as one instant**
  too, whatever the unit of time. Work that falls due together could be taken
  one thing after another: of two units, either enough, one is off line for 24
  hours every 3,000 and the other tested every 1,000; they had 0.94 planned
  outages in 30,000 hours simulated in months, and 0.85 in hours, where 0.856
  is right. Runs given one node's history (`conditional=True`) are cured the
  same way. Seeded results move only where such times met, and `engines.API`
  is 5: an engine from another package must take its events
  so.
- **Units that fail in step.** The expected failures of a diagram over a window
  (`expected_failures`, `expected_events`) now count units that fail together
  because their lives and repairs are of fixed lengths. Two side by side, each
  up for 10 hours and down for 2, fail the system 100 times in 1,200 hours,
  where 0.21 gave 50.5. Where such lengths are several, taken by chance, a
  warning says what the count leaves out.
- **Parts dead on arrival that are put in at one instant fail one at a
  time**, in the diagram's order, each before the next is in, in the exact
  methods as in the simulations.
- **The hours after a test were off where the test's time and the repair's
  both vary** (neither fixed nor instant), their total read off the grid of
  the test interval. For a part of mean life 40,000 hours tested once a year,
  its tests an hour and its repairs three on average, the chance of being
  down 6 hours after a test was 5.9% for the right 4.2%, and the system's
  `availability_rate` followed. The total is now worked out as itself. A part
  of a steep life first tested early (`offset`) was up to 0.1% off in the
  hours after that test, and is now right to a thousandth of that.
- **Standby pairs whose units may be dead on arrival were worked out wrong.**
  Unless both units aged alike or had a crew each, the numerical methods left
  the dead units out of the pair's failures or its downtime. With 1 in 10
  dead, lives of about 900 hours and repairs of about 270, a cold pair with
  one crew failed 0.10 times in 1,000 hours for the right 0.22 (0.15 in the
  first 2,000 hours for 0.35); with a crew each it was down 1.2% of the time
  for 3.2%, or with repairs of a fixed time (50 hours, lives of at least 60)
  never for 1.9%; and a warm pair (`dormancy_factor` 0.3) with one crew 4.5%
  for 5.2%. The simulations were right, but where two units' repairs end at
  one instant: both went back in before the first, dead, had failed. They now
  go in one after the other, as separate parts do (1.55 failures in 1,000
  hours with 3 in 10 dead, for 1.19), on both engines.
- **Units dead on arrival were left out of the values over time of a part
  with demands at set times, or on a plan that changes, beside its life.** With
  2 in 10 dead it said 1.62 failures in 300 hours where 2.07 is right. Such a
  part is now refused there, and simulated.
- **A standby pair's value at a time long before the last one asked for was
  too high.** With lives of about 900 hours and repairs of about 45, the
  chance of being down after an hour, asked together with 20,000 hours, was
  3.1e-13 for 1.7e-13, and for a few pairs hundreds of times too high.
- **A fault tree or network with repaired parts left out the failures of
  those not repaired that are dead on arrival, or fail at a fixed time.** An
  OR of a life never repaired, 3 in 10 dead on arrival, and a repaired one, 2
  in 10, gave `expected_failures(100)` as 0.18 for the right 0.48.
- `importances`, `joint_importance` and `birnbaum_importance`'s pairs refused
  a starting `state` ("held working or broken: give it no state"). They now
  take one, over a window or at a time.
- `cost_by_window` and `cost_distribution` named a stop with several dates in
  the policy's cycle once for each, by a name of the package's own ("shut"
  followed by a number); it is one kind, under its own name.
- A standby pair that is hardly ever down gave SciPy's integration warnings,
  and one whose values were right to about 1e-8 a warning that they "did not
  settle". Neither says anything now unless the answer could be off by more
  than a thousandth of what the accuracy standard allows.
- A standby pair with a share of units that never fail (`lfp_p`) is up for
  good in the long run: its numerical values were a rounding's noise with
  overflow warnings, or never came back. One whose life, or repair, takes a
  fixed time is refused by name where it cannot be worked out, where
  `analysis_routes()` said it could and SurPyval's own error came up.
- **An age that a task restores a unit to was read on the calendar for a
  unit that runs a fixed share of the time.** With `"duty": 0.5`,
  `"restore_to": 1000` (`Restoration(to_age=1000)`) left the unit 1,000
  calendar hours old, 500 running hours, and the same in `task_value` on a
  usage of 12 hours a day; on a duty plan that changes over time it was
  1,000 running hours. It is the life's own age on both. A `restore_to`
  given as `X / duty` for that reason is now to be given as `X`.
- **A salvage by age was given calendar ages for a unit that runs a fixed
  share of the time.** With `"duty": 0.5`, or on a duty plan of a constant
  rate (12 hours a day), the function took a unit in for 960 hours as 960
  hours old in `expected_npv`, `npv_distribution` and the others, where one
  on day shifts was 480. It is the operating age on both, as documented for a
  duty plan. A function written for calendar ages with a `"duty"` of a share
  `d` is now to divide the age it is given by `d`.
- **`older_than` at a stop was counted in running hours for a unit on a duty
  plan that changes over time**, where it is the calendar time since the unit
  was put in, as it is on a fixed share of the time: on weekday shifts, a
  seal to be changed at a stop once 1,500 hours old was left until it had run
  1,500, about 19 weeks. It is the calendar's on both; `"basis": "operating"`
  gives what the plan gave. And a unit within rounding of that age at a stop
  is replaced, in the simulations as in the exact values.
- **`task_value` with a `Restoration` and a service due on the forecast's
  first day was wrong in two cases.** Under Kijima I the next service took
  part of the age that the first had left, as well as of the age gained
  since; and an age to restore to was ignored for a unit new at the start. A
  service due on that day alone failed, asking for the times of a
  replacement. One of those after which the unit is replaced
  (`replace_every=`) was not counted, and is now refused. For a unit that is
  not new at the start, seeded runs with a service on the first day draw
  other lives than they did.
- **A service with limits on two meters could be given the wrong first
  date.** `Task` took the one `last_done_reading` as the reading of
  whichever meter a limit goes by: every 250 hours or 30
  starts, last done at 11,990 hours, the starts were due at 12,020
  starts, and never set a date. One reading (but 0) for limits on two
  meters is now refused, asking for each meter's, or the date it was last
  done. A task given that date (`last_done=`) and no reading was right,
  and is unchanged.
- `Task.due` and `work_by_period` left out what falls due by use after the
  usage forecast ends, with no word: a year's plan on a forecast of three
  months showed no service from April. Their `notes` now say so, with the
  date to forecast to.
- `Recurrence.to_rrule()` wrote a yearly rule in a season of months on
  every month of the season: 1 June, in April to September, came out as
  the 1st of all six. The rule's own dates were right.
- `Recurrence.notes()` left out the years with no such day (29 February,
  a fifth Saturday) for a yearly rule counted from an anchor in another
  month. Its dates were right.
- The note on an overdue task or package last done at a meter reading read
  "after it was last done (None)": it now gives the reading, or says that
  it was never done. The note on a limit that set none of the dates now
  counts the days between the dates it names (from the 6th to the 8th
  could read "3 days later").
- `cost_by_window` and `cost_distribution` refused some mixtures as lives
  that fail at age 0, where the weights add up to just under 1 as floats (0.7,
  0.2 and 0.1).
- **`events_by_period(cost=True, discount=)` on a duty plan that changes
  over time, with repairs or tasks that take time, gave wrong present
  values** for a unit whose plan has terms of its own. Its purchase price
  was in the first period, its salvage was credited at every period's end, a
  retirement stopped the costs, and its own escalation was applied. A
  period's present value is of its costs alone, as the exact ones are and as
  the result's note says. A plan with none of these is unchanged.
- **`task_value` ignored the `escalation` of a serviced unit's own plan.**
  The unit's costs now grow at it, with the service and without; giving
  `escalation=` as well is refused, as there would then be two.
- A standby or load-sharing group's repairs (`node_corrective`) were counted
  only when the group itself failed, in `events_by_period` of a diagram with
  a unit on a duty plan that changes over time: a standby pair of units that
  fail every 500 hours showed 0.7 repairs a year where it has 17.5. Each
  unit's is now counted, as in the exact events. Its costs were right.
- A duty plan whose outage ends exactly as one part hands over to another,
  inside a run of the second, left that start out of `"starts"`: the
  equipment comes back from the outage then. Its hours were right.
- **A task by use lost its later dates where its usage forecast starts partway
  through a day.** Whatever is done on the first day before the forecast starts
  (an overdue task is, and so is what falls due by the calendar that day) had
  no reading to count on from, and no date by use came after it, with no word:
  a service overdue by 50 hours on a forecast from 08:00 was done once in six
  months, not six times. `Task.due`, `work_by_period`, `failures_by_period` and
  `task_value` count on from the reading as the forecast starts. A forecast
  that starts on a later day than the dates asked for does so too, and the
  `notes` say so.
- **A run that starts just as a usage forecast starts or ends was
  miscounted by one.** With a run at midnight every day,
  `UsageForecast.by_period` gave January 30 starts where the meters were read
  on 1 January and 31 where they were read the day before, and
  `rate("starts")` took the same count. The reading at a forecast's end
  lacked the run that starts just then, though a longer forecast had it at
  the same moment, so a limit in starts reached there was not due, where one
  in hours or in days is. A month now has every run that starts in it, and a
  reading taken as a run starts counts it. Hours were right.
- `Task.due` and `work_by_period` left out, with no word, what falls due
  after the last visit of a task done at visits on given dates. Their
  `notes` now say so, and `TaskDue.unvisited` is the first such date.
- `events_by_period(discount=, escalation=)` and `task_value` with `Services`
  raised an error for costs that grow faster than they are discounted, where
  they are simulated.
- `FaultTree.failure_frequency(t)` and `Network.failure_frequency(t)` at early
  times, for repaired events whose lives wear out: the failures were
  differenced over a step of a grid, which near 0 is longer than the time
  itself. For a Weibull life of shape 1.5 and short repairs the value was 2.3
  times what it is at a ten-millionth of the mean life and 0.4% low at a
  hundred-thousandth, and for one of shape 3 it could be negative. The rate
  now comes from the lives' own densities, and just after a repair or a
  replacement of a fixed time too; later values move by about one part in a
  million.
- The failure rate at exactly 0 of a life with a share dead on arrival
  (`reliability_rate(0)`, `failure_frequency(0)`) was that share, a
  probability; it is now the density of the rest.
- `barlow_proschan_importance()` of a diagram, a fault tree and a network was
  `nan`, without a word, for a life whose density is infinite where it starts
  (a gamma of shape below 1; a Weibull of shape below 1 with an offset), and
  took seconds for a Weibull of shape below 1 from 0. It now gives the shares.
  A life so steep that a part of it lies closer to its offset than two times
  can be told apart is warned of, with that part.
- `FaultTree.df` and `hf` where the density is small beside events that occur
  at the start or never do: they were differences of the top event
  probability, which lost the density's digits (for a Weibull life of 1,000
  hours and shape 4 beside an event of probability 0.2, 3.6% low at 3 hours,
  and 0 at 1 hour). They now add up each event's own density times its
  Birnbaum importance, exactly; at 0
  they are the density there (0 or infinite for a Weibull life, by its shape)
  and not its average over the first step. With an event that is a
  non-parametric fit they are differences as before.
- `FaultTree.birnbaum_importance` keeps its precision where the top event is
  all but certain, as a diagram's does.
- `FaultTree.barlow_proschan_importance` was `nan`, without a word, with an
  event that is a non-parametric fit (Kaplan-Meier, say), which has no
  density; it is now refused, naming the event.
- The exact end of a life that is itself a diagram (a part of it lasting
  exactly so long) is found at its own time, and not within some roundings of
  it: `RepairableRBD.expected_failures` to a window that ends exactly then
  counted the failure as in the window. And the failure of an event that is
  not repaired, at an exact time beside repaired events, has no rate in
  `failure_frequency`, as a repaired event's has none (`expected_failures`
  counts it).
- Test intervals of which one is a whole number of times another could be
  refused as having no period in common: 112.45083324655198 hours (from an
  optimiser, say) and exactly twice it were, while 730 and 1,460 were not. It
  is now their ratio that counts, so the answer no longer depends on the unit
  of time either. The same goes for block replacements and shutdowns.
- The uncertainty methods of a `RepairableRBD` with a common-cause group of
  `Shocks`, whose members keep a life each: members with fits of their own
  were refused as if they had to share one, and so were a shock's rates above
  1. Each member's life is now drawn on its own, and a shock's rate within
  its range.
- `FaultTree.criticality_importance(kind="success")`, `improvement_potential`
  and `parameter_sensitivity` where the top event is all but certain, and
  `birnbaum_importance` there with common-cause groups: an event's importance
  was the difference of two probabilities near 1, which has none of its
  digits. Of three events of failure rates 0.03, 0.01 and 0.002 an hour, any
  of which brings the top event about, the third's success-oriented
  criticality at 1,000 hours was 0; it is 1. So were the proportional shares
  of `differential_importance(kind="success")`, which are made of it. They now
  take the structure's own derivative, as a diagram's do, which is quicker
  too.
- **Common-cause groups under test whose repairs outlast the next test.** The
  group was taken as settled after two of its test periods, but a member
  found failed may still be in its repair at the next test, and at any number
  after it. It is now followed until a period ends in the states it began in.
  For a pair of units (lives 1,000 h, a test every 100 h, a tenth of the
  failures shared, `BetaFactor(0.1)`) with repairs of 100 h on average, the
  long-run unavailability was given as 0.02191 and is 0.02362; with repairs
  of 400 h, 0.0450 and 0.1046. Every value of such a group is affected, over
  time too (from its third test on). Repairs shorter than the interval were
  right, or nearly: weekly tests with 72 h repairs were 0.12% low.
- **The first system failure with a unit repaired `"instant"`.**
  `first_failure_sf` and `mean_time_to_first_failure` left out a failure that
  is mended at once, though the system is down for that instant when the rest
  of it is down. For a pair of units with lives of 500 h, one repaired at
  once and the other in 20 h, the mean time to the first failure was given as
  infinite and is 13,500 h, and the chance of no failure in 1,000 h as 1.0
  and is 0.9298; in line with a third unit (life 5,000 h), 5,000 h was given
  and 3,652 h is right. With one repair crew the values were right.
  `first_failure_bounds` was right.
- **The events of a common-cause group's members, counted one by one.** Over a
  window, a member's own failures, repairs and tests (`expected_events`), and
  what they cost (`expected_cost`, `cost`, `cost_by_window`), were those of a
  new unit without its group: its state at the start was left out, and in a
  `Shocks` group the failures the shocks cause. A pair with lives of 500 h
  that a shock fails together once in 500 h was given 1.92 failures of each
  unit in 1,000 h, and has 3.71 (a cost of 3.85 against 7.42 at 1 a repair);
  with repair crews too. A member (life 500 h, repairs of 20 h) down at the
  start was given 0.194 failures in 100 h, and has 0.156. The system's own
  failures and downtime were right.
- **A common-cause group with a member in a repair that is not exponential.**
  Between the points its chain follows the repair on, the chance that the
  repair was over was read too coarsely while it was small: a member an hour
  into a `Weibull(8, 3.5)` repair, in line with another, was given an
  availability of 0.00810 an hour later, where it is 0.00709 (and 0.0339 for
  0.0311 two hours later); side by side, the chance of both down was up to
  0.5% off. Every such value is now within about 0.01% of itself. Tests and
  repairs that both vary in length are added up far more closely too.
- **A unit renewed only when its maintenance group stops**: an age policy with
  an `"opportunity"` and an `"interval"` of `inf`. The interval never coming,
  the opportunity was dropped with it, and the unit was never renewed. It is
  now replaced at its group's stops, from the age given. A unit of life
  `Weibull(5000, 3)`, renewed for 100 from age 1,000 h whenever its neighbour
  (once in 2,000 h) fails, at 1,000 a failure of its own, was given a cost of
  21,963 over 100,000 h, and costs about 12,270 (simulated; its long-run rate
  over that time is 12,549). A unit alone in its group (no stop but its own)
  now has exact values, and an opportunity without a group is refused whatever
  the interval.
- **Repair crews, standby groups and Markov components over minutes.** Their
  downtime over a short window was taken as a difference of much larger
  numbers: three units side by side with one crew (lives 2,000 h, repairs
  1,000 h) were given an unavailability of 4.55e-13 over a quarter of an hour,
  where it is 4.88e-13, and 0 over the first minute, where it is 1.4e-16. A
  cold group of three such units took minutes over an hour's window, and was
  then refused: 5.2e-12, at once. Values, downtimes and counts now keep nine
  digits or more, however small.
- **Importance measures over time with repair crews.** They were made of one
  less the system's availability, which loses a small unavailability's digits,
  or turns a 0 into 1e-16. For a pair of units (lives 500 h, repairs 20 h, one
  crew) the risk reduction worth of either at 1,000 h was given as 2.7e13,
  and is infinite: with either held up the pair is never down.
- **How fast a tested unit's availability changes, in the hours after a
  test** (`availability_rate`). It was differenced over the curve's own
  step, 4.4 hours for a yearly test, where the repairs of what the test found
  come back faster than that. For a unit of a mean life of 50,000 h, tested
  once a year in 2 h and repaired in 8 h on average, 48 hours after its
  first test: 4.607e-5 an hour, and 4.642e-5 is right (now 4.6422e-5).
- **A device tested at given times was misread just after it can first
  fail.** `failure_finding_window`'s `unavailability` was read off a grid:
  for a life of 1,000 hours after an offset of 500, 1.5 hours past the
  offset, it was 0.001417 for the 0.001499 the life gives, 5% off, and
  `task_value` with `Finds` had the day the offset ends in up to 3% off.
  Until a test finds a failure or a demand shows one, the chance of being
  failed is now the life's own, and every time asked for is worked out as
  itself. The other values are the same, to the precision given.
- `NonRepairableRBD.allocate_reliability_redundancy` stopped where it
  started when the system seldom fails, and, from a lowest reliability of
  0, wherever no one node could help the system alone (two in series): it
  now searches on the system's log-odds of working, as closely however
  small the chance of failing is, from the lowest reliabilities and from
  the most the budget has for every node alike. Two parts in series beside
  a spare that fails once in a million, with 62 to spend: it spent 9.2 on
  parts of reliability 0.5 and 0.5 (the system failing 7.5e-7 of the time);
  it now spends the 62, on 0.951 and 0.905 (1.4e-7). The design is also
  kept within the budget itself, not within a billionth of it.
- `RBD.cost_based_allocation` and `RepairableRBD.mttf_mttr_allocation`
  gave designs that were not the cheapest for a target close to 1 (from
  about 1 - 1e-8, and earlier with a warning that the search had stopped
  short), as the cost they minimise is then in the billions and the search
  took its first step for the last. Two nodes in series, at 0.9 and 0.97, the
  first hard to improve (0.3) and the second easy (0.8), to a target of
  1 - 1e-8: chances of failing of 7.69e-9 and 2.31e-9 before, 9.21e-9 and
  7.9e-10 now, at a log total cost of 7.6e6 in place of 9.1e6. For any target
  the search goes all the way: it stopped where the cost hardly falls, up to
  3e-4 off in a part's chance of failing, and improved a part that cannot
  matter (one of two ways on from another part, 0.9 to 0.998; now left at
  0.9). Where parts side by side seldom work, improving fewer of them by more
  can cost less, and is tried. The needless warnings are gone (18 of 40 drawn
  searches gave one), and the two share one search.
- The redundancy searches no longer depend on the unit the money is counted
  in. `allocate_redundancy` (both diagram classes), the spares' lowest total
  cost and `allocate_reliability_redundancy` let a design go over a limit,
  or call two costs the same, by 1e-9 of the *unit* where the amounts were
  under 1: with copies at 3 and 2 and a budget of 16, counted in billionths,
  the design cost 17, and in units of 1e-12 it cost 75. Both now cost 15, as
  they do counted in ones.
- `barlow_proschan_importance` of a diagram, a fault tree and a network is
  integrated against each part's own failures instead of its density, which
  put right:
  - a life whose density is infinite where it starts (a Weibull or gamma
    life of shape below 1) gave `nan`, by a time and over the whole life. A
    Weibull(1000, 0.9) in series with an Exponential(0.001) causes 0.5244 of
    the failures by 500;
  - a part that ends at a fixed time had no share at all: one that ends at
    30 in series with an Exponential(0.02) gave 0, and causes
    exp(-0.6) = 0.5488 of the failures;
  - a non-parametric fit in a tree or a network gave `nan`; it now takes its
    share like any other life.

  It asks the lives for a tenth of the values or fewer: two parts to a
  twentieth, 50 times at once to about a tenth.
- `FaultTree.mean` and `Network.mean` with a non-parametric fit of few
  failures were off by a few in 100,000: a Kaplan-Meier fit of ten failures,
  one a day from day 1 to 10, in series with an Exponential(0.2) gave
  3.04719, and the area under it is 3.04730. A piece of the integral now
  starts at each failure in the data.
- **`opportunity_policy_cost` and `optimal_opportunity_policy` of a life read
  off its records** (a Kaplan-Meier fit, say) were up to several percent out: a
  fit of 60 records gave 0.003549 an hour where it costs 0.003440. A cost that
  does not settle now says so in a warning.
- `optimal_replacement_intervals` could miss the best age of a unit under
  minimal repair that is replaced at a set failure. A Cox-Lewis process (rate
  0.001 an hour, growing by 0.5% an hour) replaced at its second failure was
  best replaced at 400 h, for 0.02166 an hour; it is at 361 h, for 0.02143.
- **When to replace a part next** (`NonRepairable.optimal_next_replacement`).
  Its integrals missed the whole of a life that is long in the unit it is
  counted in, so that running to failure was costed at a failure and nothing
  for the time served. A new part of Weibull(50,000 h, 3), 900 to replace
  and 1,000 when it fails: running to failure was given as 1,000.02 more
  than the policy and is 0.0056 more, and the answer was to replace the new
  part at once; it is now to keep it. (For Weibull(20,000 h, 4) at 100 and
  1,000: 1,000.02, and 723.75.) Where running to failure is the best, the
  planned choice cost up to 0.2% of a failure too much, as the search for
  its time stopped short of never. The answers are now to about seven
  digits, with no warnings from scipy.
- A part some of whose units never fail (`lfp_p`) can be asked when to
  replace it next: it was refused. A new part (age 0) may be dead on
  arrival (`f0`), as in the other methods; it was taken to work.
- **Visits to two layers** (`optimal_layered_visits`). A part whose renewal
  at a visit costs nearly what its failure does was visited where running it
  to failure is cheaper: the cost dips at some 0.8 of a life, and that dip
  was never compared with no visits at all. For Weibull(1,000 h, 6) at 80 a
  renewal and 100 a failure it gave a visit every 3,671 h, 0.11587 an hour;
  the answer is now none (`inf`), 0.10779 (and at 70 a renewal 0.11314, now
  0.10779). A part some of whose units never fail (`lfp_p`) ended in a
  ValueError from inside; it is taken now: left alone it costs nothing in
  the long run, and renewed at the other layer's visits, its failures.
- `PhasedMission.barlow_proschan_importance` gave a component that fails at a
  fixed time (`surpyval.ExactEventTime`) no share of the failures: one that
  fails at 12 h, in series with an Exponential(0.02) through phases of 10 h
  and 20 h, was given 0 and the other 1, where they are 0.78663 and 0.21337.
  Each component's part is now integrated against its own failures, as a
  diagram's is, and needs no density.
- `PhasedMission.reliability_over_time`, `sf`, `ff` and `df`, asked for the
  time at which a phase starts, gave the value just before it wherever the
  durations do not add up exactly in binary, for a mission with blocks on
  standby or repaired (and `df` for one whose blocks have a model of each
  phase's own). Two units that fail at 1 an hour each and are repaired at 5
  an hour, either enough for 0.1 h and both needed for the next 0.2 h: at
  0.1 h the reliability was 0.99222 and the density 0.13721; they are 0.85501
  and 1.71001.
- `Campaign`'s exact values left out units dead on arrival (a life with
  `f0`): the completion, the missions completed, the failures and the states.
  One unit of Weibull scale 1,000 h and shape 2, 1 in 10 of them dead on
  arrival, flown twice for 100 h: it completes both with probability 0.86471
  (given as 0.96079), completes 1.75576 missions on average (1.95084) and is
  failed at the end with probability 0.13529 (0.03921). The simulation drew
  them but did not count them in `failures`; it does now, so a seeded
  simulation gives more failures for such a life (of the unit above in
  200,000 campaigns with `seed=1`, 0.0353 -> 0.1347). The guide says what
  such a unit does in a campaign.
- A phase that guarantees a block which no earlier phase has run now spares it
  being dead on arrival in the simulation too, as the exact values did, and
  the guide says so. A Weibull unit of scale 1,000 h and shape 2, 1 in 10 of
  them dead on arrival (`f0=0.1`), guaranteed for 100 h and then run for
  100 h, was simulated to succeed with 0.87249 where the exact value is
  0.97045 (now 0.97019, 200,000 missions). The same mended a guaranteed block
  whose model is a probability of failing (simulated 0.899, exactly 1), one
  whose life has a fixed end within the phase, and a spare guaranteed before
  it is first called on. Seeded simulations of such missions change; all
  others draw as before.
- A block whose model changes from phase to phase lost its units dead on
  arrival, in the exact values and in the simulation: the unit above, on a
  Weibull of scale 500 h and shape 2 in its second 100 h, gets through both
  with 0.79029 (given as 0.87810).
- A block on standby whose model changes from phase to phase is dead on arrival
  with the share of the model that it first runs on (it was always the first
  phase's), and one that would never fail on its first model may fail on the
  next. A unit failing at 0.05 an hour with a cold spare at 0.02 an hour, 4 in
  10 of which never fail, for 10 h, then 30 h with the spare on a model of
  0.08 an hour, gets through both with 0.30272 (simulated as 0.50539; now
  0.30358, 400,000 missions). Seeded simulations change where such shares
  differ from phase to phase.
- **Shocks on a component drawn in two places.** A `Shocks` group's member
  repeated elsewhere in a `NonRepairableRBD` was struck only at its own place,
  so a system needing it in both came out too reliable (10% in the case
  tested). `shock_nodes` now writes each cause after every place of the
  members it fails.
- **The best intervals of a diagram and of a `UnitPlan`**
  (`optimal_replacement_intervals`, `optimal_inspection_intervals`). The
  search ran downhill from the interval given and a few about each part's
  mean life, and a cost can dip more than once along an interval. Each
  part's whole range is now looked at, before the intervals are moved
  together and again after.
  - A part most of whose units end early, or some of them (a lognormal
    life of spread 1.3; a mixture), was given the wrong dip, or never. For
    LogNormal(7, 1.3), a replacement at 1 and a failure at 1,000: never, at
    0.392 an hour; now every 16.2 h, at 0.0983. For 30% of units of
    Weibull(2,000 h, 2) and the rest of Weibull(20,000 h, 4), at the same
    prices: every 12,098 h, at 0.0442; now every 116 h, at 0.0173.
  - A tested unit that is sure to work for a time was given a test interval far
    from the best: its cost dips once for each number of tests that fill that
    time, and the search stepped over the dips. For a mean life of 1,000 h after
    2,493 h guaranteed, a test at 1.6, a failure at 1,000 and 119 an hour down:
    every 34.8 h, at 0.919 an hour; now every 9.72 h, at 0.616.
  - Never replacing is `inf` where it is as good as any interval (for
    Weibull(1,000 h, 2) at 90 and 100 it was given as 886,227 h).
  - **Tests that cost more than they save are never made**: the interval
    is `inf`, as `optimal_failure_finding_interval` gives it, with the
    cost rate of leaving the part failed. It was the longest interval
    looked at, ten lives, at a higher cost than not testing: for a life of
    1,000 h, a test at 500, a repair at 1,000 and 0.5 for an hour down,
    every 10,000 h at 0.600 an hour, now never, at 0.500. An
    `"inspection"` and `with_intervals` take no `inf`: their error says
    what to do instead.
  - `objective="npv"` could stop on the wrong side of an interval that
    puts an action on the horizon, where the value jumps: for
    Weibull(1,000 h, 5.5) at 27 and 1,000 over 890 h it chose 298 h, worth
    -57.7; now 447 h, worth -50.1. The two best stretches between the jumps
    are searched now.
  - An interval at an end of those looked at, where one past it may be as
    good or better, now warns, naming the part and saying why: nothing is
    priced that the action costs, or the values at a shorter interval
    cannot be worked out. A minimally repaired part that is best never
    replaced (its failures no likelier with age) gets the longest interval
    looked at with such a warning; it was refused.
- **A unit down at the start, as soon as it is back.** How often it has failed
  again, its rate of failing, and (after a repair of a fixed length) its
  chance of being down were read too coarsely in the first minutes after the
  start, or after the fixed repair ended. A unit of a mean life of 1,000 h
  with 10.3 h gone of a 48-hour repair was given a chance of 2.7e-5 of being
  down 36 seconds after it is back, where it is 1.0e-5. After a repair of a
  fixed length it is now a new unit from the time it is back; after one that
  varies, its first hours are followed as finely as a new unit's.
- **The first moments of a test and then its repair, both taking a time that
  varies.** The chance that both are over by a time was read as 0 below about
  1 in 10^13, and too low a little above it, so the availability just after a
  test was too. For a unit found failed by a test that takes a
  `Gamma(100, 1)` time (100 hours on average) and is then repaired in an
  exponential hour, the chance of being back 45.5 hours after the test began
  is 1.000e-12, and was given as 9.11e-13 (now 9.999e-13); 43.7 hours after,
  1.00e-13, given as 3.86e-14 (now 9.995e-14); 42.1 hours after, 1.0e-14,
  given as 0 (now 9.95e-15). Chances of 1e-9 and more were right.
- A repair time that is one of a few fixed times (surpyval's `MixtureModel` of
  `ExactEventTime`) can be simulated: `availability` and `cost` raised
  "ExactEventTime has no density". Its exact values were right.
- **The mean time to a first failure that is rare.** It was the solution of
  equations that are all but singular when failures are rare, and lost the
  digits: five units side by side, all needed down (lives of 10,000 h, repairs
  of 1 h), could be given a mean of less than nothing (-3.4e19 h, for
  2.0e19 h). It now keeps thirteen digits, however rare; so does a small
  chance of a first failure: five units with lives of 20,000 h and repairs of
  24 h were given 5.25e-12 in a year, and have 4.49e-12.
- **What falls due as a run stops, falls then.** A task, a test, a fixed life
  or a replacement counted in running hours (or another meter) that is due at
  exactly the reading a run ends on, every 40 hours on a week of 40, falls as
  the run ends, on the Friday, and not as the next one starts, on the Monday.
  So a month that ends over that weekend counts it, and its cost is discounted
  from the Friday. For a part replaced every 40 running hours on weekdays from
  08:00 to 16:00, January to March 2027 have 4 planned replacements each, where
  `failures_by_period`, `expected_events_by_window` and `events_by_period` gave
  3, 4 and 5 (a simulation had them right). And whichever way the hours round:
  on weekdays from 06:00 to 22:00 at a `utilisation` of 0.9, 72 hours a week,
  `UsageForecast.when` and `Task.due` had some whole weeks' readings on their
  Friday and others on the Monday after (360 hours on 8 February 2027 at 06:00,
  not on the 5th at 22:00).
- **A simulation that never ended.** A task or a test in running hours that is
  due as a run stops, but for rounding (every 36 hours on a 40-hour week run
  90% of the time; every 100 hours on weekdays from 08:00 to 15:20), was done
  over and over at that moment.
- **A unit put in while the plant stands, and dead on arrival, was counted
  more than once** in a simulation. With 3 in 10 dead, twelve replacements
  each made before Monday's first run had 7.2 of them, where 12 × 0.3 / 0.7 =
  5.14 is right. (The exact methods refuse such a life here.)
- **A life counted in run starts, by month.** A run that starts as a month
  does is that month's, as in `UsageForecast.by_period`: with one run a week
  from midnight on Mondays and a failure a start, `failures_by_period` gave
  February to June 2027 4, 4, 4, 5 and 4 failures, where there are 4, 5, 4, 5
  and 4 runs (1 March and 1 February are Mondays). So is `task_value`; and a
  part put in just as a run starts has that start.
- `Crossing.next_stop_after`, for a run still going as the forecast ends, is
  the start of an outage that comes after that and before the run's own end
  (12:00, where 22:00 was given).
- A task with `resets=True` that cannot count on from the day it is done (a
  rule on Mondays, done on a Saturday) is refused naming the task, the day and
  the way out (`resets=False`), not the rule alone.
- **A new part dead on arrival fails on the day it is put in.** `task_value`
  with `Replaces`, and `failures_by_period` for a part new at the start, had it
  fail when the plant next ran, so its cost could fall in the next month. With
  half the parts dead on arrival and one changed every Saturday on a plant that
  runs from Monday to Friday, the failures by month were 3, 4, 5 and 4 where 4
  parts are put in each month, and the year's present value was 1.9% low.
- **A dynamic gate's probability of not having occurred, late on.** `sf` of a
  tree with a SPARE, SEQ or PAND gate that is worked out (not simulated) was
  one less the probability of having occurred, which rounds: for two pumps of
  1,000 hours' mean life, the second a cold spare, it gave 8.9e-16 at 40,000
  hours, where it is 1.7e-16, and still 8.9e-16 at 50,000, where it is
  9.8e-21; three such units in sequence gave 4.6e-15 at 40,000 hours, where it
  is 3.6e-15. It is now worked out beside `ff`, to about 1 in 10^8 of itself.
  Values above about 1e-11 were right.
- **A cold spare that is dead on arrival, in a tree of which nothing is
  repaired** (where gates share the spare, so that the tree is simulated). It
  counted as failed from the start, not from when it is switched in. For a
  duty pump and a cold standby of 1,000 hours' mean life, one standby in ten
  dead on arrival, a PAND gate over the pump and then the standby, which
  occurs whenever both have failed, had a chance of 0.2385 by 1,000 hours; it
  is 0.3010, that of the SPARE gate. And where the units of several gates fail
  at one instant, the first gate had a second spare, its first being dead,
  before the others had one: two lines whose pumps stop with their power
  supply, with two such standbys between them, had chances of 0.156 and 0.190
  of no pump by 500 hours; both are 0.172. Trees whose spares cannot be dead
  on arrival draw the same times as before.
- **A simulation from a state part way through a calendar** (`NodeState`'s
  `since_scheduled`) could do one planned replacement on block dates, or one
  test, twice: its date, worked out in two ways, differed in the last digit.
  Of 300 calendars drawn, 11 had one replacement too many in five and a half
  intervals (every 505.8 hours, 434.3 hours since the last: 7 replacements by
  2,781.9 hours, where there are 6). The exact methods were right.
- **What replacements done late cost in the long run**
  (`NonRepairable.slack_effect(...).mean_cost_rate_late`) is the mean cost
  of a cycle over its mean length, each replacement late by a time of its
  own, any up to the slack as likely. It was the mean of the cost rates at
  each lateness, which counts a short cycle as much as a long one, so it
  was too high, by more the longer the slack is against the interval: a
  bearing (Weibull 365 days, shape 2; 150 planned, 400 at a failure) due at
  100 days and up to 200 days late costs 1.2172 a day, not 1.2524 (2.9%
  too much).
- **Standby arrangements, degrading parts and units that share a load are
  worked out to the accuracy standard** (their chance of failing and of
  working, each within 0.1% of itself from the first instant to the far tail,
  and their mean life), or warn. Unless their units were exponential, their
  reliability came from an even grid of times, read on straight lines, which
  is far off where a life is spread out, starts steeply or is looked at
  early, and it said nothing:

  | Case | was | is |
  |---|---|---|
  | Two cold units of LogNormal(ln 1000, 1.5), `ff(20)` | 2.3e-3 | 3.0e-6 |
  | The same of LogNormal(6.9, 2.0), mean life | 16,892 | 14,664 |
- **The first failure of redundant units whose lives or repairs are not
  exponential.** In `first_failure_sf` and
  `mean_time_to_first_failure` two coarse grids of the units' ages could agree
  by accident (where many units fail early, or most fail close together), and
  only the chance of having failed was held to `rtol`, not the chance of not
  having. For two units side by side (repairs of
  1 h; lives of 10 h, and of 2 h for 40% of one unit's and 10 h for the rest)
  the chance of no failure in 400 h was given as 2.94e-4 and is 2.88e-4; for
  another pair the mean time was given as 32,612,350 h and is 32,759,977 h.
  A redundant unit with a share dead on arrival, whose values never settled, is
  refused by name.
- **Tiny chances of lasting, from `first_failure_sf`.** Long after the mean
  life, where most of what still lasts is one very long life (a lognormal's,
  or that of a life that fails less and less), the value could be several
  times too high with nothing said: 1.6e-10 at 141 mean lives of a lognormal
  unit beside an exponential one, where it is 2.55e-11, and 9.29e-6 for 7.76e-6
  with a gamma life. Such a chance is now right or refused.
- `first_failure_sf` and `mean_time_to_first_failure` raised a `ValueError`
  about `crew_cost_rate` for a diagram with a nested `RepairableRBD`, a
  repair crew for every job and a `crew_cost_rate`.
- `RepairableRBD.availability` raised a `KeyError` for a diagram with
  capacities and a `MarkovComponent` that has no capacity for each of its
  states (one given a capacity in the diagram, or none).
- **The slope in a test's interval, many tests on.** Over time each number was
  moved by 1%, which moves the 50th test half an interval, past the time
  asked. A valve that fails once in 1,000 hours, tested every 100 hours and
  mended at once:

  ```python
  E = surv.Exponential.from_params
  valve = {
      "reliability": E([0.001]),
      "repairability": "instant",
      "inspection": {"interval": 100.0},
  }
  rbd = RepairableRBD([("s", "valve"), ("valve", "t")], {"valve": valve})
  slope = rbd.parameter_sensitivity(x=5003.0)["valve"]["inspection.interval"]
  ```

  At 5,003 hours the last test was the 50th, 3 hours before. An hour more in
  the interval puts it 50 hours later, so the availability moves by
  `50 * 0.001 * exp(-0.003)`, 0.0499 an hour. 0.21 gave -0.0005, of the wrong
  sign, and at 5,050 hours 0.0005 for 0.0476. A repaired `Network` did the
  same.
- **The slopes of a unit replaced on condition** (`"policy": "condition"`), in
  the long run too. The age at which an inspection replaces it moves with its
  life, the interval and the `threshold`, by less for a step of `1e-5` than
  from one point of the grid to the next. A life of two stages at 0.002 an hour
  each (a mean of 1,000 hours), mended at once, inspected every 250 hours and
  replaced in 10 hours when likelier than 0.1 to fail before the next: its
  availability rises by 0.0416 for each unit of the threshold (by 0.0004 from
  0.10 to 0.11), and falls by 3.13 for each of the rate. 0.21 gave 0, and a
  rise of 0.33.
- The slope in a repair, a test or a replacement of a fixed length, over a
  window. With the valve's repair taking 5 hours, its mean availability over
  170 hours falls by 0.000525 for each hour more; 0.21 gave 0.000727. The
  window's sum did not follow the time that the repair ends at.
- The slopes of a rare failure. The reliability of a unit that fails at 1e-12
  an hour falls at the rate 1 with that rate, over one hour: 0.21 gave 0, and
  0.08% too little at 1e-9. They were differences of a reliability near 1, and
  are now of the probability of having failed.
- The delta method where failures are rare
  (`uncertainty_importance(method="delta")`). Two blocks in parallel that fail
  at 1e-6 and 2e-6 an hour, known to 30% and to 10%, over one hour: the
  standard deviation is 6.32e-13, and 0.21 gave 5.27e-13. At 3e-7 and 5e-7 it
  gave 0 and shares of `nan`, for 4.74e-14 and shares of 0.9 and 0.1. The same
  in `differential_importance(over="parameters")`: for a Weibull of scale 1,000
  and shape 3 in series with a unit that fails at 1e-10 an hour, over 0.1
  hours, the shares are 0.145, 1.339 and -0.485, and 0.21 gave 0.25, 1.25 and
  -0.5.
- The slope of a mission's reliability in a number of a rare failure mode or
  at the end of its range, up to 1% off (a one-sided difference).
- `Network.levers()` raised `AttributeError` for an element with an
  `"inspection"`.
- **`uncertainty_importance(method="delta")` and `parameter_sensitivity` of a
  parameter that is 0, or near it**, gave it no slope. In the guide's fitted
  plant, whose pumps' repairs are a lognormal fitted with a `mu` of almost 0
  (a median of one hour), the pumps had 0.12 of the uncertainty where 0.19 is
  right, and the valve 0.88 for 0.81.
- **Dates asked for exactly.** For a component replaced on condition, by age
  or by level, or on a period, `point_unavailability` and
  `point_availability` at a date of the schedule gave the value at the date
  before it, with no warning, where no later time was asked for in the same
  call and the date, divided by the interval, came to a rounding less than a
  whole number: inspected every 0.7, 0.0 at the third inspection for the
  right 0.958, and 0.96 at the fourth for 0.0093. Where the replacement takes
  a fixed time, or the date is a test's for hidden failures, it was so with a
  later time asked for too: replaced on condition every 0.7, for 0.05, the
  part was down with a chance of 0 at `3 * 0.7`, for 0.843; and tested every
  0.7 and renewed in no time, 0.0294 for 0. A group with shared causes, whose
  tests take a fixed time, was as wrong at their ends.
- **The end of work of a fixed length.** A replacement or a test of a fixed
  time that begins on a date, asked about at the moment it ends, could be read
  as still going on, by a rounding: replaced every half an hour for 0.025
  hours, a part was down for certain at 1.025 hours, when it is back. Its end
  is now the date and its length added up, as you would add them.
- **The chance of being down in the hours after a planned replacement was
  off**, by up to 0.7% on a period, at given times, on condition or by level,
  and by much more at the second and later replacements at an age, which the
  solver read off a grid of a few hours. A part of a mean life of 1,000 hours
  (a gamma of shape 3), replaced at the age of 600 hours for 3 hours on the
  mean, was given as down 0.78% of the time just as its second replacement
  fell due, where 0.56% is right. Each unit put in at a time that is known, or
  nearly, is now followed by its own curve, and every value checked, at the
  replacement's instant and after it, is within 0.1%.
- **The rate at which the availability changes at 0** (`availability_rate`) is
  its limit just after 0, or `nan`, with a warning that names the components,
  where there is none: a life of shape under 1 starts to fail at a rate without
  end. It was differenced over a step that went by the other times asked for:
  for a lognormal life whose logarithm spreads by 4 it was -0.13 or -0.49 an
  hour, where 0 is right.
- **The rate at which the availability changes, at the instant of a planned
  replacement at an age**, was that of neither side of it: 0.00062 per hour
  for 0.00162 (`availability_rate(100)`; a Weibull life of 300 hours and shape
  2, repairs of 20 hours on the mean, replaced at 100 hours for 20 hours). It
  is the rate just after it; and where there is none, as units that often fail
  at once go in, or repairs that often end at once begin, it is `nan`, with a
  warning that names the times and the components: for a Weibull life of
  500 hours and shape 0.7, replaced at 200 hours in no time, it was -0.005.
  After an upgrade it was as wrong for some minutes about the end of each
  replacement: -2.25 per hour for 0.0013 (units of 500 hours and shape 2.5,
  replaced at 200 hours for 2 hours, and from 300 hours on others of 900 hours
  and shape 1.5).
- **The rate at which the availability changes, as the first repairs of a
  fixed length end**, was likewise that of neither side of it, there and up to
  a minute either side: -0.00060 an hour for 0.0000316
  (`availability_rate(20)`; units that fail at a constant rate of 1 in 790
  hours, and take 20 hours to repair). It is the rate just after it, or `nan`
  with the same warning, where the units that failed almost at once are back
  almost at once: for a Weibull life of 790 hours and shape 0.7 it was 0.013.
- **A unit that starts in a repair or a replacement comes to its age as long
  after it is back.** With a repair of exactly 8 hours, 3 hours in, and a
  replacement at the age of 200 hours for exactly 2 hours,
  `point_availability` gave 0.52 at 205 hours, when the replacement starts,
  where 0.04 is right, and 0.52 at 207 hours, when it is over, for 0.998. The
  events and the costs of a window that ends at such an instant are counted
  at that instant too. Where the repair varies, the first replacement was spread
  over the hours before it: with 10 hours of repair to go on average, and a
  replacement at the age of 5,000 hours, a unit that cannot have come to its age
  had been replaced by 4,999 hours with a chance of 0.015.
- **Units that may be dead on arrival, replaced at an age.** Those put in at a
  replacement in no time, or of a fixed time, are dead at that instant, and
  the solver spread them over the hours either side: with 1 in 10 dead, lives
  of 1,000 hours, repairs of exactly 10 hours and a replacement in no time at
  500 hours, the part was down 4.5% of the time at 500 hours for the right
  8.2%, and 2.4% at 510.25 hours for 1.7%. `expected_cost` of a window that
  ends as units are put in counted half of the dead ones that come after its
  end (698.75 for 663.16 in 5,000 hours, 1 in 20 dead, replaced every 1,000),
  and two such units replaced at one instant failed together too often: a
  line of two failed 4.285 times in 3,000 hours where 4.274 is right.
- **A unit that may be dead on arrival, repaired in a fixed time**, never
  replaced: down 4.5% of the time at 10 hours for the right 9.0%, and 5.9% at
  20 hours for 2.7% (3 in 10 dead, repairs of exactly 10 hours).
- **An upgrade that leaves the unit in service until it comes to its age**
  (`"replace_in_service": False` beside a `"preventive"` interval) had the
  same faults, with the old life as with the new. In a repair at first, 4
  hours in of 10, and replaced at the age of 200 hours for 3 hours, the part
  was given as down 38% of the time at 412 hours where 1.1% is right; one
  replaced for half an hour, by units of a much better life, 54% too often an
  hour after its second replacement since the upgrade. From its long run
  (`state="stationary"`) such a unit, unless it is tested, is refused, saying
  what to give instead: it was given its long run after the upgrade, from the
  start on. These values take far longer than they did (see Changed).
- **Replacements at given times close together, long after the start.** The
  repairs under way at one of them were carried on a grid made for the long
  time before, whose steps may be longer than they last: 0.3 hours after the
  second of two replacements half an hour apart, at 3,300 hours, a part was
  given as down 0.476% of the time where 0.417% is right.
- **Planned replacements on condition of a part that is rarely inspected**
  (at an interval of a mean life or more) were miscounted, by up to 1.1%: the
  first inspection of a part of mean life 1,000 hours, inspected every 9,000
  and repaired in 400, replaces it with probability 0.5039, not 0.5044. Its
  long-run cycle is right with it (801.44 hours for the 801.28 it gave, for
  the part of the tests).
- **The last value asked for could be the long run's** where its time was a
  whole number of the solver's steps but for rounding: 0.0196 for 0.000112
  down at 10.25 hours, for a part replaced at the age of 0.1 * 41 hours. Asked
  for with a later time, the same value was right.
- `state="stationary"` raised an `AttributeError` for a part with tests, whose
  repairs take no time, that an upgrade leaves in service. It gives the
  values.
- **A review on the day of a planned replacement.** `plan_vs_actual` took the
  state on the day a block replacement (or an inspection on condition) falls
  due as the state just after it, so that replacement was in neither the money
  so far nor the rest. What falls at `now` is now the rest's, as what falls at
  a window's end is the next window's. For a part of `Weibull(40000, 2.5)`
  replaced every 8,760 hours for 1,000, and mended for 5,000 when it fails,
  reviewed at 17,520 hours of a plan of 43,800, the change since the plan was
  given as +834.86 and is +221.78, as it is an hour before and an hour after.
- `plan_vs_actual` left out an outage logged as starting at `now`. A failure
  then was not in the money so far, nor in the state the rest is worth from.
- `plan_vs_actual` keeps the life of a unit that was in service at the start,
  has one of its own (`start_state` with `NodeState(model=)`) and has not
  failed since: the rest was valued with the component's life. For a unit of
  a make that lasts 400 hours, 100 hours old at the start, in a place where
  new ones last 1,000, and 100 for a repair, the 500 hours after the first 200
  were valued at -42.1, where they are -107.1. A start state that does not say
  how old that unit is by now (`stationary`, a `level`) is refused, and asks
  for its state now.
- **Densities and hazard rates.** The failure density, the hazard rate and the
  reliability's rate of change (`df`, `hf`, `reliability_rate`) of a diagram,
  a fault tree and a network are now each part's own density times the chance
  that the system waits for that part alone, added up, common-cause groups
  included; a tree without groups already was. As differences of the system's
  own probability, `df` and `hf`
  - lost a small density beside a large chance of having failed: a part of
    Weibull scale 1,000 h and shape 4 in line with one that has failed with a
    chance of 0.2 fails at 3.2e-12 an hour after an hour, which was given as
    0, and after 2.28 h at 3.79e-11 (3.65e-11);
  - gave half of what comes just after the instant some part's failures begin:
    two parts in line that each fail at 0.001 an hour from 1,000 h on fail at
    0.002 an hour at 1,000 h, which was given as 0.001 (and between that and
    0.002 for up to a millionth of the time after it);
  - took a chance of failing at one instant for a density: a part that always
    lasts 30 h beside one that fails at 0.02 an hour gave 7,520 an hour at
    30 h, and gives 0.01098 (what is left to the other).
- `FaultTree.df` and `hf` of a part that wears by a gamma process (or is known
  from destructive tests) lost their digits once few units were left: a
  hazard of 0.0642 an hour was given as 0 where 2e-13 of them were.
- `RepeatedNode` and the diagrams that hold one keep the digits of a small
  reliability of copies in parallel: it was one less a number near 1.
- `qf` of a life with no median, B-lives far below one unit of time, and the
  mean life left at an age far past a steep life's end.
- **Missions from a diagram with `Shocks`.** A phase that does not need a
  member (`"not_needed"`) still counted the shocks that fail that member
  alone, so the mission came out too unreliable (0.638 where it is 0.705 in
  the case tested). A phase can no longer guarantee a member of the
  diagram's `Shocks` group, as it cannot one of the mission's own groups:
  the shocks struck it all the same.
- **How often a system with units tested for hidden failures fails in the
  long run** (`system_failure_frequency`, the mean time between failures and
  the mean up time, a safety function's PFH) was wrong for a unit whose
  failure rate has no bound where its life starts (a Weibull or a gamma shape
  below 1): 1.8% too low for one of 1,000 h, shape 0.5 and an offset of 100
  h, tested every 500 h; 0.9% for a gamma of shape 0.111; and without bound
  for one of shape 0.4 and an offset of 68.5 h tested every 50 h. It is taken
  against the unit's own failures now, and is right to a millionth.
- `failure_frequency` of a fault tree and a network at an instant where
  failure rates start infinite gives the limit just after it, where it gave 0
  (two units side by side of a Weibull life of shape 0.5 start at a finite
  rate), and `nan` where it cannot be told.
- `importances_given_state` gave a criticality of 0 to a part whose chance of
  failing is about 1e-14.
- **A seed gave other lifetimes in another process.** `FaultTree.random(seed=)`
  and what is simulated from it drew the events' lives in an order that
  changes from one process to the next. They are drawn in the tree's own order
  now, so a tree's seeded draws may differ from an earlier release's.
- **`allocate_redundancy` with limited repair crews** gave copies a crew each
  where the diagram as given has no more jobs than crews: a second and a third
  pump that share one crew were counted as if they never waited. Copies wait
  wherever they can outnumber the crews, and `parameter_sensitivity`'s "one
  more standby unit" is `nan`, with a warning, where it may wait for one. And
  copies of nodes (or trains) that adjoin feed each other's, as the nodes
  themselves do.
- **`task_value` and `failures_by_period`, period by period.** The failures of
  an inspected or a serviced part by a period's end were read off a line, so a
  period had some of the next one's (up to three times a small first month, 1%
  elsewhere, and its `expected_npv` up to 6%), though the totals were right.
- A task on a recurrence rule done at a clock time (`OnRule(rule,
  at="08:00")`, `CalendarContext.rule_times(rule, "08:00")`) no longer
  raises a `ValueError` when the calendar ends earlier than that on one of
  the rule's dates, or starts later: a date whose moment is after the
  calendar's end, or gone by at its start, is left out. An `Opportunity`
  read from a rule in operating hours (`Opportunity.from_recurrence(...,
  usage=..., at=...)`) likewise leaves out a date gone by as the forecast
  starts.
- A `MarkovComponent` without capacities crashed the simulation of a diagram
  that has them (`KeyError`); and one with capacities, held broken, was
  counted as able to carry any amount (it carries nothing; held working it is
  refused, as that does not say in which state).
- The share of the time that a repaired degrading unit spends in a stage that
  is very short beside the others, over time: up to 2% off.
- How fast the availability of a very reliable unit changes
  (`availability_rate`) keeps its digits.
- `stress_strength(method="simulate")` takes a strength that a share of parts
  never lose, as the exact method does.
- `RepeatedNode` draws copies of a standby arrangement, a mixture or a
  diagram, and the cost of a window is simulated for a life at one unit's
  covariates: both raised errors.
- `sf` and `ff` of a hot standby arrangement take times in rows and columns,
  as every other life's do.
- **Each period's present value** (`expected_npv` of `failures_by_period`, and
  `task_value`'s with a discount) is worked out to `npv_tolerance` of itself.
  The work stopped once the whole forecast's was that close, which left the
  late years of a long one, worth little of the whole, further out; and where a
  policy's replacements fall at known times, the check of how close it was
  could be satisfied by chance. Thirty years of a $900 replacement every 7,000
  hours at 20% a year: 2056 is worth $4.119, not $4.092 (0.65% too little), and
  the whole $5,716.34, not $5,716.15. Units that often fail early have theirs
  right in the first months too: a gamma life of shape 0.4 and mean 200 days,
  replaced at the age of 100, is worth $368.08 in a year at 10%, not $367.91. A
  diagram's `expected_cost(t, discount_rate=)` at several `t` is worked out the
  same way, and moves by about 1e-9 of itself.
- **Windows that end soon after a planned replacement** (`cost_distribution`,
  `cost_by_window`, `counts_by_window`, and what is worked out from them:
  `failures_by_period`'s ranges, `spares_demand` of units replaced in no time).
  Such a window leaves little time for the failures of a part that has its last
  planned replacement in it, and the grid's step was longer than that time. A
  part of a gamma life of shape 0.7 and mean 1,000 h, replaced 100 h old, had
  over 1,200.1 h twelve planned replacements and two failures with a chance of
  1.94e-5, for 1.26e-5, and four with 2.2e-9 for 1.0e-10 (of shape 0.115,
  chances of about 0.005 were 32% too large and 87% too small). The grid now
  starts from the shortest such time and is halved until each chance has
  settled; one that the finest grid leaves unsure by more than 0.1% of itself
  is warned of, with how far off it may be. The expected failures of a life of
  steep infant mortality settle too: a gamma life of shape 0.111 and mean 1,000
  h, 400 h old and so overdue for its replacement at 333 h, expects 1.766
  between 700 h and 1,000 h from now, which was 1.730.
- **Lives that end just as a window does** (`counts_by_window`,
  `cost_by_window`, `cost_distribution`, `failures_by_period`). What falls on
  a window's end is in the next one for a part's own counts too: a part that
  lasts 54.5 hours every time fails twice in 163.5 hours and four times in the
  218 after them, whether run to failure, replaced at an age of 54.5 or on
  fixed times that far apart. It was given 2.79 and 5.04 failures, 2.79 and
  4.38, and 3 and 4. Simulated, on a calendar too, it was replaced each time
  and never failed: the failure now comes first there as well, and a seeded
  simulation changes only where the two fall at one instant. And a window that
  ends a moment after a planned replacement has it: one of 8,760.000001 hours,
  with a replacement every 8,760, had none.
- `Network.availability` and the simulated first failure of a network with a
  link whose life is a `DegradingNode` refused, as though asked what the
  network delivers: they are of the connection, which asks only whether the
  link works.
- **A life or a time that its model lets end before 0** (a negative offset, a
  Normal) is read one way everywhere: a unit is dead on arrival with the
  chance that the model gives it there, and a repair or a task takes no time.
  Draws, a unit's mean life and long-run values averaged in the time below 0,
  and the survival function did not: for `Weibull(1000, 2)` from -300 with a
  mean repair of 10, the long-run unavailability was 0.01677 for 0.01653. Nor
  did the hidden failures of such a unit: tested every 200 hours, it was given
  as down 6.8% of the time at 100 hours, where 14.8% is right, and as failing
  1.153 times in 1,000 hours for 1.239. The exact values of a tested unit that
  is upgraded refuse such a life, as do those of block replacement and of
  replacement on condition where a repair takes time, unless hardly any of its
  units would fail before 0.
- **A block task in no time done twice on one date.** A planned replacement
  every 247.47301339000353 hours that takes no time was simulated, and paid
  for, seven times by 6.5 intervals: at one of its dates the next came to the
  same instant, by the last digit. It is done once on each date, at the
  offset and a whole number of intervals.
- **Bounds on the first failure of a system with units dead on arrival.**
  `first_failure_bounds` and `mean_time_to_first_failure_bound` counted a
  system that starts dead twice, as down at the start and as a failure there.
  Two units in line, each dead on arrival 1 time in 4, were given a lower
  bound of 0.125 on the chance of no failure just after the start, which is
  0.5625, and one of 1.2 h on the mean time to the first, now 27.5 h; at 3
  times in 10 the first was 0, and the second raised `OverflowError`. A
  planned stop due at the start was taken for a failure, so that the lower
  bound was 0 from then on. And at the start itself, a unit dead on arrival
  and mended in no time was given a lower bound of 1.
- **A part that cannot fail in its first inspections never failed.** A life
  with an offset (`gamma`) of several inspection intervals, replaced on
  condition, or once `older_than` an age at a shutdown, and started from a
  state or first inspected sooner than an interval from the start, was taken
  to have settled before it could fail: guaranteed for 1,000 hours and lasting
  900 more on average, inspected every 100 and half an hour old, it had 0
  failures and no downtime by 1,999 hours, with no warning, where 0.671
  failures are right.
- **Very small expected numbers of replacements** on condition, or once old
  enough at a shutdown, were given as 0: 0 for 9.49e-13 by 30,000 hours, for a
  part of which one unit in 1e12 gets to the age of its replacement, inspected
  every 500.
- **Tested units whose rate of failing has no bound as they start** (a gamma or
  a Weibull shape well below 1) lost some of the failures of their first
  moments. A unit of gamma shape 1/9 and a mean life of 1,000 h, tested every
  500, fails 7.110e-4 times an hour in the long run, not 7.047e-4; and two
  tested in turn were given a rate of 9.4e290 an hour for 5.53e-4. Nor is a
  failure lost where such a life starts within a rounding of a test: two in
  line tested every hour, half an hour apart, the second a gamma of shape 0.15
  after 0.3 hours without failures, fail 0.696 times an hour in the long run,
  not 0.538.
- **How often a cold standby pair with one repair crew fails in the long run**
  was too low where the units' lives have an offset and then fail without
  bound: 1.212e-6 an hour for 1.253e-6, for lives of 300 h and then
  `Weibull(200, 0.6)`, mended in 50 h.
- **A cold standby pair just after the time its units are guaranteed for.** Its
  chance of being down there was read off a grid of a few hours: for
  `Weibull(200, 1.5)` after 300 hours, repairs of 50 hours on the mean, one
  crew and a switch that works 8 times in 10, it was 1.260e-5 at 300.3 hours
  where 1.159e-5 is right.
- **A mission's block that is guaranteed past its life.** Exposed after a
  phase that guarantees it, a block so old that next to none would be left
  failed with a chance of 0 in `unreliability` and the phases' chances, where
  `reliability` was right: 300 h into `Weibull(100, 4)`, an hour's chance of
  failing was 0 for 0.662.
- B-lives and the times to a reliability (`bx_life`, `time_to_reliability`,
  `remaining_life`, `qf` and their uncertainties) of a diagram, a fault tree,
  a network and a mission are found from the chance of having failed where
  that is the smaller, and are the first time at which the level is reached:
  - very small shares lost their digits: a unit of Weibull scale 1,000 h and
    shape 1.5 reaches 1e-12 percent failed at 4.6416e-7 h, which was given as
    4.6394e-7 (a mission's as 4.6369e-7);
  - in a fault tree or a network whose lives are read off records
    (`surpyval.KaplanMeier`), which fall in steps, a time could be given past
    the step, or the next one: of ten units that failed at 1, 2, ... 10 h, 10%
    have failed by 1 h (given as 1.5) and 90% by 9 h (given as 10);
  - a level at which the reliability stays was refused: where half of the
    units fail between 10 h and 20 h and the rest never do, half have failed
    by 20 h;
  - and `qf` of a diagram exactly half of whose units are dead on arrival
    raised a `ValueError` ("math domain error").

  `x` of `bx_life` keeps all of its digits, however small; a target of
  `1 - x / 100` is rounded before RePyability is given it. Several shares at
  once are found together, some five times quicker than one by one.
- **A planned replacement at the very end of a plan.** `plan_vs_actual`
  could count one in the rest of a plan that has it outside: reckoned from
  the day of the review, its date came to just before the plan's end, by its
  last digits. A part replaced every month (1/12 of a year) for 100, in a
  plan of one year reviewed at 0.35 of it, was given 8 replacements to come,
  not 7. The rest now has such a date on the side of the end that the plan
  has it on.
- `Recurrence.to_rrule()` of a rule of given dates with a `season` wrote the
  dates out of the season too.
- **What a rule for replacing at opportunities costs.** With stops on real
  dates, or every so many days, `opportunity_policy_cost` and
  `optimal_opportunity_policy` moved each stop to the nearest step of a grid,
  and were up to about 0.6% off with nothing said: a part guaranteed for 350
  days and then failing once in 415 on average, at 10,000 a failure and 1,000 a
  stop, replaced at each of four stops in 772 days (on days 100, 480, 600 and
  760), costs 4,697.38, and 0.21 gave 4,684.82. A rule's cost is now worked out
  with every stop at its own time, whichever way the best rule was found;
  `failure_timing` says only how it is looked for. With a duty plan, a
  replacement at a stop is discounted from the stop's own date.
- **The best policy where the opportunities fall together again only after many
  lives** is priced over all of that cycle, or 1,000 mean lives of it. It was
  priced over a part too short to tell: a `Weibull(1000, 4)` part at 20 a
  failure, with stops every 414, 448 and 1,728 at 3, 2 and 1, was given as
  costing 0.0057696 a unit of time, and costs 0.0058616. Nor does the end of a
  whole cycle cut a part's service short: one replaced every 148 days like
  clockwork, at stops every 5, 17, 29 and 37 days, was given as costing
  0.046741 a day, and costs 0.046642. A cost over part of a
  cycle has its standard error (`cost_rate_se`), and says so where that leaves
  it more than 0.1% uncertain.
- The ages to replace from at stops on given dates, followed by a long run
  (`"dated_then_long_run"`), are the best ones: the pump bearing in the guide
  was told 1,543.8 and 798.5 hours for its two turnarounds, and 1,533.8 and
  796.6 cost less.
- A part some of whose units never fail, replaced at opportunities, was refused
  without a `max_age`, and priced as if it failed by then with one. In the long
  run it costs nothing left alone, and is never replaced. `max_age` no longer
  changes an answer.
- **A share that never fails, of a life with a hazard ratio** (`lfp_p` and
  `hr`), is the share to the power of the ratio. The long-run availability of a
  unit some of whose repairs never end was wrong with one (0.682 for 0.712: 3
  units in 10 never fail and 2 repairs in 10 never end, at a ratio of 2), and a
  window or a replacement age for a chance of failure above the plain share was
  refused as out of reach.
- **A part that fails at once with a given chance, or never** (a
  `surpyval.FixedEventProbability` as the life of a `NonRepairable` or a
  component) was given that chance as its mean life, which is what surpyval's
  own `mean()` of one is. With a chance of 0.1 and replacements of 2 h its
  long-run availability was 0.048, with a failure every 2.1 h; sooner or later
  a unit that never fails is in, so it is 1, with no failures and nothing to
  pay. `spares_stock`, `spares_front` and `spares_allocation` refuse it, as
  they do any life that may never end; `spares_demand` counts its spares over a
  window.
- `run_to_failure` of a part some of whose units never fail gives an
  availability of 1, where it gave `nan`: sooner or later one of those is in.
- `RepairableRBD.parameter_sensitivity` raised a `ValueError` ("`lfp_p` ... must
  be in (0, 1]") for a component whose share that ever fails is within 1% of 1.
- A diagram some of whose units never fail can be used as a life and simulated;
  a draw past its last failure raised a `ValueError`.
- Such a diagram used as a life, and tested and renewed in no time, has its
  values over a window worked out as a plain life's are; they were refused for
  the want of a long run.
- The availability over time of a unit whose life is a `DegradingNode` or a
  `StandbyModel` with a share that never fails is followed on a grid of its own
  life, not of the window: at 120 mean lives it was 0.5% out.
- `RepairableRBD(repair_crews="one")` is refused naming the argument; it said
  "invalid literal for int() with base 10".
- A phased mission whose repairs are too quick for its Markov chain to be
  followed (time for more than a million of them in a phase) is refused, saying
  what to give instead. It went on for minutes.
- **The counts and costs of a window for lives that many fail of in their first
  moments, and small chances** (`cost_distribution`, `cost_by_window`,
  `counts_by_window`). A failure was placed at the middle of its step, so those
  came late, and each chance was a difference of larger ones. For a gamma life
  of shape 0.15 the expected cost of a short window long after the start was
  0.3% low (0.6724 for 0.6744), and a part of `Weibull(1000, 0.5)` replaced at
  500 h had a chance of 2.6e-6 that nothing was done to it from 300 h to 800 h,
  which cannot be. Each chance is now a sum of chances, right to a share of
  itself down to 1e-12, and what cannot happen has the chance 0.
- `optimal_failure_finding_interval` raised "math domain error" for a device of
  which some units never fail and at least half of the others are dead on
  arrival. It gives the interval, or refuses and says what to ask instead: an
  exponential device of 0.001 failures an hour, renewed at each test, with 6 in
  10 dead on arrival and 3 in 10 that never fail, is best tested every 433 hours
  (a test costs 10, a repair 100 and a missed demand 10,000, one demand in
  1,000 hours).
- `failures_by_period(calendar=)` refuses a policy worked out from another day,
  or on another duty plan, than the forecast's. It took the policy's stops as
  counted from the forecast's start.
- `analysis_routes()` of a fault tree, an event tree or a network of repaired
  events asks what the methods ask: it said that a tested event whose life the
  tests' model refuses is worked out, and that the long run of tested or
  wearing events is exact where it is numerical.
- **How many spares are used where repairs and planned replacements take no
  time** (`spares_demand`) is counted as a part's replacements in a window are,
  each chance to about 0.01% of itself. Over whole replacement ages the counts
  were off where units often fail early: for a gamma life of shape 0.111 and
  mean 700 h, replaced at 700 h, the chance that one is used by then was 0.137
  for 0.159, and the mean 3.730 for 3.696.
- **How many spares are used where they do take time**, from new and in a lead
  time (`spares_demand`, `spares_stock`): each chance is worked out as itself,
  a small one as close as a large one. For swaps far shorter than the time
  between them the chances were wrong outright: of a part swapped every 7 hours
  of running, in 3 minutes on average, the chance that just 212 are used in
  1,500 hours was given as 0.593, for 0.989. Where the times cannot be told
  finely enough for chances within 0.1%, a warning names the component.
- `spares_demand` and `spares_stock` leave out a failure that falls just as the
  time counted to ends, as the simulation does: a unit that lasts 1,000 hours
  every time (`ExactEventTime`) uses 6 spares in 7,000. The seventh was counted
  half the time.
- `spares_front` and `spares_allocation` warn where a part's units are replaced
  or tested on the same dates in every system. They take a base's demands as
  coming one at a time, which holds too little for a date: of four pumps swapped
  every 1,000 hours, a spare taking 500, two held leave 1.0 owed on average,
  not the 0.54 they give.
- **Units far older than their kind get to be.** What is left of a unit at an
  age was worked out over its chance of getting there, which a float cannot
  tell once the unit has spent some 710 of its cumulative hazard: the values
  were off from there, and from 745 the unit failed at once, with nothing said.
  They go by the hazard spent from then on now:
  - `PhasedMission`: a block that a phase guarantees until it is that old, or
    that goes on with another model (`BlockSetting(model=)`, `covariates=`)
    from there. One of Weibull scale 1 and shape 12, guaranteed for 1.8 and
    then used for 0.0001, was said to fail surely, and fails with probability
    0.53766. The simulations were right.
  - `Campaign`: units as old as that at the start. One of a constant rate, 800
    mean lives old, flown for a twentieth of one more, was said to fail
    surely, exactly and by simulation, where 0.04877 is right; one of Weibull
    scale 1,000 h and shape 4, 5,300 h old, was never to complete an hour's
    mission, which it does with 0.5512.
  - A `RegressionNode`'s value from its age (`sf_given_state`), and in a
    mission.

  A life worked out from others' (a standby arrangement, a repeated or
  load-sharing block, a nested diagram) is known by its reliability alone,
  which says nothing of what is left of it at such an age: a mission, a
  campaign or a programme that meets one refuses now, naming the block and its
  age. A repaired diagram, a part's planned replacements and its costs over a
  window refuse a unit from the age that fewer than 2.2e-308 of its kind get
  to, as their values had lost their digits there: at 744 mean lives of a
  constant rate, `delay_effect` gave a chance of 0.5 of failing in the next
  tenth of one, for 0.0952.
- **Simulated lives of units of some age.** The simulated costs and counts of a
  part (`cost_distribution`, `cost_by_window` and `counts_by_window` with
  `method="simulate"`, and the ranges of `failures_by_period`'s present values)
  drew the life left to it wrongly: from any age, if its life is a Bayesian
  fit's (4.97 for the 3.27 that a part 700 h old costs over the next 500 h, its
  life 300 draws of a Weibull of about 1,000 h), and for every life from the
  age that fewer than one in 1e16 of its kind get to (a part of a constant
  rate, 38 of its mean lives old, never failed). A `Campaign`'s simulation did
  the same with the units of a mixture (`surpyval.MixtureModel`) and of a
  nested diagram: of units of two exponential modes, 0.3 at rate 1 and 0.7 at
  rate 0.5, 76 old, none failed in the next 0.1, where 0.0488 do. All are drawn
  in one way now, right at any age, and these simulations change with the same
  seed.
- `Campaign` simulates units of which more than half never fail (`lfp_p` under
  0.5), and units that all last as long (`surpyval.ExactEventTime`): it refused
  the one, and raised surpyval's words about a hazard rate for the other.
- A mission whose phase puts a block on a life that has ended by its age (a
  uniform life to 10 h, from 12 h on) gave `nan`, and its simulation counted
  the failure in the phase before. The block fails as the phase begins.
- `mean_time_to_first_failure_bound` gives `inf` where units that never fail
  end a system's failures before one is expected (a pair in parallel, 30% of
  one's units never failing). It did not finish, or refused.
- `RepairableRBD.availability_allocation` and `mttf_mttr_allocation` keep their
  solver's result in `rbd.res` on a diagram with an upgrade too; asking for it
  raised an `AttributeError`.
- **Expected failures at whole multiples of a guaranteed life.** A unit
  guaranteed for a time, of whose kind many then fail at once, was given too
  many failures at twice that time and later multiples: 5% at 194 h, of a
  gamma life of shape 0.111 and mean 1,000 h after 97 h guaranteed.
- **The value of a test by period** (`task_value` with `Finds`) of a device
  that hardly ever fails (one in ten can, twice a year): the failures without
  the test in the third of twenty years were 0.002835 for 0.002871, stated to
  within 9. Each period is settled now, not the total alone, and a value that
  may be more than 0.1% off warns.
- The chances of the rarest numbers of spares keep their digits: eleven parts
  of a gamma life of shape 2 and mean 200 h used in 400 h had a chance of
  3.3690e-10, for 3.3652e-10.
- `system_probability`, `system_capacity`, `importance` and
  `is_system_working` of a diagram that were given no entry for one of its
  nodes said its name alone (`KeyError: 'v'`). They say which are missing and
  what to give, a junction included.
- **Parts that fail together at an age, or in their first moments**
  (`counts_by_window`, `cost_by_window`, `cost_distribution`,
  `failures_by_period`): lives that end at a fixed time if nothing ends them
  before, of steep infant mortality, replaced on fixed times as far apart. A
  part put in a moment after a replacement was taken to reach that age by the
  next, which only one put in at the replacement does. Of a gamma life of
  shape 0.12 and mean 1,000 h that ends at 100 h if not before, replaced
  every 100 h whatever fails, 5.127 fail in 250 h, not 5.358; at a shape of
  0.2, 3.565 and not 3.684 (and the chance of so many was up to 28% off).
- **`point_unavailability`, `expected_events` and the like at a vanishingly
  short time** (under about 1e-154 of the unit of time) of a component that
  may be dead on arrival: some stopped with an `OverflowError`.
- **Small chances under a calendar policy** (`calendar=` of
  `cost_distribution`, `cost_by_window` and `counts_by_window`) are held to
  0.1% of themselves, as under the other policies: the policy's grid is
  halved until each has settled, where two grids were taken whatever they
  gave. A part of a gamma life of shape 0.3 and mean 400 days, 30 days old,
  which no shut every 180 days replaces, fails 14 times in 200 days with a
  chance of 2.482e-6, not 2.474e-6, and 26 times with 2.734e-12, not
  2.697e-12. An expected number of failures below 1e-13 is no longer 0: a
  part of a Weibull life of shape 12 and scale 400 days, replaced at a free
  stop every 30 days, fails 3.2e-14 times in 40 days.
- **A tested unit just after its guaranteed life may first end.** What it does
  then was read off a grid of steps too long for it: for a unit of 790 h on
  average and shape 0.7, guaranteed for 100 h and tested every 500 h, the time
  it is down over a window that ends at 100.04 h was 0, where 2.3e-5 h is
  right; for one tested every 60 h, 36 seconds after its guaranteed life, the
  chance of being down was 17% too large. Where its tests take a varying time
  it was several percent off for the first two hours. What the first unit does
  is now worked out as itself. So is what those put in later do, where tests
  and repairs take fixed times: of a Weibull life of 790 h and shape 0.7 after
  499 h guaranteed, tested every 500 h for 5.3 h and repaired in 1.1 h, 36% too
  many were down 4 seconds after the units put in after a test may first fail,
  and 9% too many three minutes after it.
- **A unit of a guaranteed life, soon after it can first have failed a second
  time.** An exponential life of mean 100 h after a guaranteed 1,000 h, with
  repairs of an hour, had a chance of being down at 2,000.1 h of 6.35e-7,
  where 4.74e-7 is right, and one still 5% too large an hour later; with
  repairs of six minutes it was six times what is right after 36 seconds.
  Where units may be dead on arrival, and repairs often end at once, the
  first time was off too: by 0.3% to 0.7% in the first six minutes after
  5,000 guaranteed hours, 30% dead and repairs of shape 0.3 and mean 300 h.
- **A unit that is down at the start and replaced at an age**, in its first
  moments, where a much later time is asked for too: with a Weibull life of
  1,000 h and shape 0.7, repairs of 10 h on average and replacements at
  1,000 h, it had five times too many failures by 0.0001 h, and 6% too few by
  0.001 h.
- **A component repaired as it was (minimal repair), in repairs that take
  time.** Its chance of being down, its failures and its time down soon after
  new were read off a grid sized by its life. For a Weibull life of 10,000 h
  and shape 2, repaired in an hour on average and followed for a year, its
  chance of being down was 2.3 times what is right at half an hour, and 43%
  too small at eight hours, 14% at a day and 3% at four days.
- **The first seconds of a unit whose repairs often end almost at once** (a
  gamma distribution of a shape well under 1), and of one that has just
  failed, where a later time is asked for too. With a mean life of 1,000 h:
  a new unit whose repairs have a shape of 0.2 and take 200 h on average was
  up to 4.6% too often down in its first four seconds; one that had just
  failed, with repairs at a constant rate of 1 in 1,000 h, had 4.9e-10
  failures by 36 seconds for 5.0e-11; and the availability of a new one, 30%
  dead on arrival and with repairs of shape 0.5, changed by 0.282 an hour
  after 0.4 seconds, for 0.374 (`availability_rate`).
- How fast a unit's availability changes soon after it starts
  (`availability_rate`), where a much later time is asked for too: for a gamma
  life of shape 4 and mean 1,000 h with repairs of 300 h it rose by 7.7e-11 an
  hour at 1 h, where it falls by 4.25e-11, and fell by 1.36e-9 at 3.1 h for
  1.25e-9.
- The slope of a unit's availability in the interval of its block
  replacements, many of them on: for one replaced every 3,358 h it was 6.3e-5
  at 75,490 h, where 1.687e-7 is right.
- The failure rate just after a block replacement
  (`replacement_cycle(...).failure_rate`), while units that were under repair
  when it fell due are still out: for a Weibull life of 500 h and shape 0.7,
  replaced in 5 h, it was 15% too low in the first of the interval's steps with
  repairs of some hours, and up to 36% too low with repairs of a few minutes.
- The last of units that are dead on arrival, repaired and dead again: some ten
  repairs on, up to 0.15% too many were still down (35% dead on arrival,
  repaired at 30 an hour, at 0.82 h).
- A tested unit's chance of being down at the time of a test is the one just
  after the test, however that time is rounded. It could be the one just
  before.
- The expected events over a window of a few hundredths of a second, of a unit
  that is not new, took ten seconds or more, or were refused ("takes 5005259
  pieces").
- **A component of which many units fail as soon as they are put in, some of
  them dead on arrival, was refused over time** ("would need more than 4194304
  grid points"): it is followed now.
- `system_failure_frequency` and `mean_down_time` of a system with
  common-cause groups that is held down for good (`broken_nodes`) are exactly
  0 and infinite. Rounding could leave 7e-19 and 1e18.
- **A cold standby pair over time**, with units that have a guaranteed life,
  between one wave of failures and the next: its chance of being down was up to
  5% off. In its first moments, where a much later time is asked for too, it
  could be far too small: 4.8e-14 for 1.0e-10. And with repairs far shorter
  than the lives, all of nearly the same length, it was 0.1% too large where
  units fail most often when new (shape 0.5).
- `StandbyModel.sf` of two units running, with cold spares that differ, was far
  off where one life is thousands of times shorter than the others: 0.965 at
  158 h where 0.500 is right, and 0.652 at 9,686 h for 7.65e-5.
- A time that only rounding puts before the start of a phase is read as the
  phase's start by a `PhasedMission`: of two engines (0.005 failures an hour),
  either of which does for 0.1 h + 0.2 h and both of which are needed then, the
  reliability at 0.3 h was 0.9999978, and is 0.9970045.
- The chance that a system can carry little or nothing, and its shortfall
  against a demand, keep their digits however small they are. Those under
  about 1e-15 were lost.
- `UsageForecast.due` could leave out the last service of a long forecast, due
  just as its last run stops: every 0.4 h over 280 h of running there were 699,
  where 700 are due.
- A change that falls due at a week's last run is counted in that week, where
  the next run starts just as the week ends: over 24 weeks of night shifts
  there were 11, each a week late, where there are 12.
- A part on a duty plan that does not run in a forecast counts those dead on
  arrival: with a tenth of them dead, and replaced in no time, it had 0
  failures for 0.1111.
- **A unit replaced at an age many times over, each replacement taking a time
  that varies.** The later a replacement, the more such times it is late by,
  and the grid of their sum grew too coarse for how each of them begins. For a
  Weibull life of 1,000 h and shape 2.5, repaired in lognormal times and
  replaced every 100 h in lognormal times of 1.9 h on average, 0.21's chance
  of being down was 1.7% too large at 10,000 h and 7.7% at 20,000 h (0.00771
  for 0.00716); it is now within 0.02%. Of a unit that never fails before it
  is replaced, every 100 h in gamma times of shape 0.4 and 2 h on average, it
  was up to 2% off about the twentieth replacement.
- **Tested units, of whose repairs or tests a share takes no time** (surpyval's
  `f0`: a reset, say, where the others wait for a part). Where either all the
  tests or all the repairs took no time, the units back at that very instant
  were followed as if they came back over a stretch of time. Of a mean life of
  2,000 h, tested every 256 h in no time and repaired half of the time at once
  and otherwise in 40 h on average, the chance of being down an hour after the
  first test was given as 0.119 where 0.059 is right, and the long-run
  unavailability as 0.129 for 0.070; with 13% of the repairs at once and the
  others 640 h, 0.120 for 0.105, and 0.268 for 0.255.
- **`mean_up_time` and `mean_down_time` of a system with units whose tests
  take no time now and then.** A test that takes a working unit off line is a
  planned outage, however short, and was counted as one over a window but not
  in the long run. Of a mean life of 2,000 h, repaired in 20 h and tested every
  200 h, a fifth of the tests in no time and the others in 4 h on average, the
  mean up time was 226.9 h where 185.7 h is right, and the mean down time
  17.4 h for 14.3 h.
- **Groups of parts that can fail together (`ccf_groups`), of whose tests or
  repairs a share takes no time**, had the same fault: those over at once were
  taken to last a moment. Of two parts, either of which will do, a tenth of
  whose failures are of both (lives of 1,500 h on average, tested every 200 h
  in no time and repaired half of the time at once and otherwise in 4 h on
  average), the chance that both are down was given as 0.0259 just after the
  first test where 0.0065 is right, and as 0.0158 for 0.0040 an hour later;
  with a third of the tests in no time and the others in 1 h on average, it was
  0.194 for 0.109 an hour after it, and 0.0140 for 0.0126 in the long run.
- **How long a system lasts before its first failure, from a unit that has only
  just failed** (`first_failure_sf`, `mean_time_to_first_failure`, a
  `NodeState` down for no time, a `start_probability`), of whose repairs a
  share takes no time: that share was left out of the repair under way. Of two
  units, either of which will do, with lives of 100 h on average and repaired
  half of the time at once and otherwise in 8 h on average, one of them just
  down, the chance of no failure by 20 h was given as 0.958 where 0.926 is
  right, and the mean time to the first as 1,400 h for 1,350 h.
- **Standby pairs whose repairs may take no time, or next to none.** A cold
  pair with a repair crew for each unit (lives of 887 h on average, repaired
  half of the time at once and otherwise in 1,083 h on average) was given as
  down 12.5% of the time where 8.5% is right, and as failing 4.6 times in
  10,000 h for 3.1. Where units may be dead on arrival too it was far worse:
  with a fifth of them dead, and half of the repairs over within a second and
  the others 100 h on average, down 0.014% of the time for 0.41%; and with one
  crew the pair's failures were as good as left out, 5.5e-6 an hour for
  2.83e-4.
- **How often a cold standby pair with one crew fails in the long run, of units
  that may be dead on arrival and are otherwise guaranteed for a time**
  (`system_failure_frequency`): 1.5e-7 an hour for 4.6e-4, of units 30% dead on
  arrival and otherwise guaranteed for 200 h of lives of 910 h on average,
  repaired in 50 h. How often it is down was right.
- **A tested unit replaced at its upgrade was counted as a failure by the
  simulation**, where its repairs take no time: tested every 100 h and upgraded
  at 250, it failed 1.327 times a run of 350 h where 0.328 is right
  (`availability(...).system_failures`, and what is made of it).
  Where its repairs take time the replacement was counted twice, and the
  seeded results of such a unit move a little.
- **The spares of a tested unit that is upgraded at a time** (`spares_demand`,
  `spares_stock`, `spares_front`, `spares_allocation`) were counted as if it
  never was: a stock of 7 was given for a fleet of ten whose new kind of unit
  needs 6. They are refused now, as an untested unit's are, and the refusal
  says to count them by simulation (`method="simulate"`), which follows the
  upgrade.
- **Work that never takes less than a set time** (a surpyval model with an
  offset: two hours at the least, say). `availability_rate` at the very instant
  that such a replacement can first be over was the rate just before it:
  0.0013 an hour for 0.414, of a unit replaced at the age of 100 h in 2 h and,
  on average, 2 h more. And in the first minutes after the second such
  replacement can begin, the chance of being in it was too high: 8.7e-5 for
  5.0e-5 after 36 seconds, where what it takes past its 2 h is a gamma time of
  shape 2.
- **How fast the availability changes as a guaranteed life ends**
  (`availability_rate`), of units that may be dead on arrival, was half of what
  it is just after: -0.0015 an hour at 50 h where -0.0030 is right (a tenth
  dead on arrival, the others guaranteed for 50 h and then failing at 1 in
  300 h).
- **A unit that an upgrade leaves in service until it comes to its age**, in the
  minutes about its next planned replacement and the hours after it. Of units
  of 1,500 h and shape 2.4, one in fifty dead on arrival, replaced every 399 h
  and upgraded at 499 h to a kind that lasts 20 times as long, the chance of
  being down was given as 0.0058 six minutes before the replacement at 798 h
  where 0.00088 is right, as 0.0133 six minutes after it for 0.0184, and up to
  0.3% too high in the next ten hours. Every unit is now followed from when it
  is put in, with the life of its own kind, and nothing is taken from anything
  else.
- **An analysis could wait for ever after a parallel run, on Python 3.11.**
  The scipy that a fresh install there gets (1.17.1; from 1.16.2 on) carries
  an OpenBLAS whose next large solve after a fork may never come back
  ([scipy 23686](https://github.com/scipy/scipy/issues/23686)). `n_jobs`'
  processes are started by a fork on Linux up to Python 3.13, and so are those
  of a program's own `multiprocessing`; the best policy at opportunities
  (`optimal_opportunity_policy`, `opportunity_policy_cost`) and how long
  redundant units of lives that all end at nearly one age last before their
  first failure then took no more time and gave no answer. RePyability has the
  library ready first, so that they come back whatever ran before them; no
  value changes.

## [0.21] - 2026-12-06

Campaigns, more exact standby pairs, and networks of repaired elements.
A `Campaign` follows one or more members through legs of repeated
missions or operating periods, the state carried from leg to leg with a
stock of spares: the chance each leg is completed, the expected
failures and demands, and the state at each leg's end, exact where
nothing feeds back and simulated on request. The long-run values of a
warm standby pair are worked out for both units repaired at once and
for one repair at a time with a switch that can fail, and a cold pair
of any lives with a failing switch; a `MarkovComponent` gives a
component's states and rates as a chain. A network of repaired elements
is simulated, drawn as a `RepairableRBD` where it can be, and has
levers, sensitivities and tornado charts; spares over bases and a depot
take diagrams with redundancy. Fault trees take repaired and tested
events, common-cause groups and Open-PSA exchange; event trees and
safety functions (IEC 61508's PFDavg, PFH and spurious trips) are new.

0.21 removes what 0.20 deprecated: `Calendar`, `Shutdown` and
`Shutdowns` (use `Opportunities` and `Opportunity`), a price on an
opportunity (the part carries its prices), `optimal_calendar_policy`
and `calendar_policy_cost` (use `optimal_opportunity_policy` and
`opportunity_policy_cost`), and `method="auto"` sampling a calendar too
long to work out exactly, which now refuses with a ready horizon. 0.21
deprecates nothing. surpyval 0.31 is the minimum (0.32 to draw a
joint unit's parameters).

### Removed

- `Calendar`, `Shutdown` and `Shutdowns`, deprecated in 0.20 (UC-45):
  give the opportunities as `Opportunities([Opportunity(...), ...])`
  and each part its prices. `Opportunities.from_dict` refuses a saved
  `Shutdowns`, naming how to rebuild it.
- A price on an opportunity: `Opportunity(name, cost, ...)`,
  `Opportunity(..., cost=)`, `Opportunity.from_recurrence(name, cost,
  ...)` and `Opportunities(any_day=<price>)` raise `TypeError`, and a
  saved opportunity's `cost` or a collection's `any_day_price` or
  `failure_price` is refused: give the part its `planned_cost`,
  `unplanned_cost`, `opportunity_cost` or `opportunity_costs={name:
  price}`. `OpportunityPrice.source` is no longer `"opportunity"` or
  `"collection"`.
- `NonRepairable.optimal_calendar_policy` and `calendar_policy_cost`,
  deprecated in 0.20: `optimal_opportunity_policy` and
  `opportunity_policy_cost` take the same arguments.
- `method="auto"` (the default) over opportunities in model time whose
  cycle is too long to sweep no longer samples (it warned in 0.20,
  UC-44): it raises `NotImplementedError` naming a ready `horizon=` and
  `method="sampling"`, which gives the estimate as before.

### Added

- Added: `"fit"` draws a joint model's unit (a `JointNode`, or a
  surpyval `DynamicPrediction`) from its fit's parameter covariance,
  with surpyval 0.32 or later (`DynamicPrediction.with_params`): each
  draw is the same unit's prediction from the joint model at drawn
  parameters, each parameter drawn on its scale, and two units of one
  joint fit share its draws (each its own prediction at the same
  parameters), as regression nodes of one fit do. The entries the fit
  did not estimate (an aliased coefficient, a spread held at 0, a
  two-stage fit's marker part) keep their fitted values. It was refused,
  asking for a list of predictions; with an older surpyval it still is,
  naming the version. So a diagram with a joint unit whose uncertainty
  is left to the default (`fitted_together`) now carries the joint fit's
  uncertainty, where the joint model was held at its fit: its bands
  widen.

- Added: spares shared between SPARE gates in a fault tree (a spare
  pool). When a gate's working unit fails it takes the first spare in its
  own list that has neither failed in reserve nor been taken by another
  gate; gates whose units fail at one instant take spares in the order
  the gates are listed. Such gates are simulated (`method="simulate"`,
  `random`); their exact values are refused, as for any dynamic gate
  that is not an independent module. Gates sharing a spare must have the
  same dormancy factor, and a primary may not depend on its own pool;
  both are refused with what to change. An event shared with a SEQ gate
  is still refused (it was refused for SPARE gates too).

- Added: `Campaign` and `Leg` (#628, UC-77 of the maintenance README):
  legs of repeated missions or operating periods, for one or more
  members, with the state carried from one leg into the next. A `Leg`
  is a `PhasedMission` flown `count` times (`every` so often) or a
  `NonRepairableRBD` operated for a `duration` at a `duty`; a
  `Campaign` is the legs in order for its members, each from its
  components' ages and failures (`NodeState`), with a stock of spare
  parts. Nothing feeds back (every mission is flown whatever has
  failed), a failed component stays failed until it is swapped, and a
  leg that draws on the stock (`spares=True`) swaps before its first
  mission and after each. `Campaign.hand_off(leg, failed=, state=)`
  gives the state at a leg's end (a `CampaignState`: ages, failed
  components, stock, operating and elapsed time) from what failed in
  it. `completion()` gives the chance each leg, and the campaign, is
  completed, by member and for every member at once: exact where
  nothing is swapped, each leg its last mission with the others' time
  before it and the legs one `PhasedMission` from the components' ages.
  `failures()` gives the expected failures by component and leg, the
  demands by part and the units issued, and `states()` the state at
  each leg's end (each component's chance of being failed and the age
  of the unit fitted, the stock left and its distribution): exact a
  place at a time, where a part in stock is fitted at one place or
  nothing is swapped. Each refuses what it does not work out, and
  `analysis_routes()` says which. Each takes `method="simulate"` (with
  `mc_samples`, `seed` and `confidence`) for what feeds back, a kit
  shared between places: the campaigns are played by the same rules as
  the hand-off, each unit's life drawn given its age, and every value
  comes with its confidence interval (`intervals`). See the
  [campaigns guide](docs/guide/campaigns.md).

- The long-run values of a warm standby pair whose units are both
  repaired at once (`"dormancy_factor"` above 0, a sure switch, a crew
  for each unit), which were refused: `mean_availability`,
  `mean_unavailability`, the frequencies and the cost rate. The pair is
  followed on the operating unit's used life each time a repair starts
  beside it, and on how long the other unit's repair has left each time
  a unit starts to operate after the pair was down, the second on a
  finer grid of the repair's range (`_standby_warm_both.py`). Checked:
  exponential units against the Markov chain to 1e-9, for three rate
  pairs and spares ageing at 0.1, 0.5 and 1 (within 3e-10); a spare
  that hardly ages against the cold pair with a crew each (1e-6;
  within 5e-9); a hot pair against two units each a life and a repair
  in turn, its unavailability the square of one's (1e-8; within
  2e-11); Weibull(1000, 2.5) lives, Weibull(300, 1.5) repairs and a
  spare ageing at 0.5, 0.967283 against 0.967274 simulated (8 seeded
  batches of 50 runs of 1e6 h, -0.1 SE) and 2.4919e-4 failures an hour
  against 2.4938e-4 (+0.3 SE); Weibull(1000, 1.5) lives, LogNormal(5,
  0.6) repairs and 0.2, 0.987048 against 0.986974 (-1.1 SE) and
  1.4788e-4 against 1.4837e-4 (+0.8 SE). That last pair's values agree
  to 1.7e-9 on the largest grid, not 1e-9, and say so in a warning
  (its life's density is not smooth at 0); it takes some 25 s, the
  others 2 to 10. A warm pair with both repaired at once and a switch
  that can fail is still refused, naming `repair_crews=1`.

- A network of repaired elements has levers: `levers()` and
  `with_levers` take its elements' specs' parameters (named as a
  diagram's component's, `"reliability.failure_rate"`, ...),
  `parameter_sensitivity(x)` gives its availability's derivative in each
  at `x`, or in the long run with `x` left out, and `tornado(x)` (its
  `quantity` now `"availability"` by default for such a network) the
  availability with each at its low and high. They are the drawn
  diagram's (`to_rbd`) where it can be drawn. `parameter_sensitivity`'s
  `rel_step` is now None by default, 1e-5 as before for a network that is
  not repaired.

- `RepairableRBD.spares_front` and `spares_allocation` (repairable
  spares over bases and a depot) take a diagram that is not a series
  system, which they refused: a base's availability is the diagram's own
  with each of a part's places empty with the chance its backorders
  give, so a part with a stand-in need not ground a system. A part's
  places that stand in for each other are taken together (see Changed).
  A diagram with a sub-system is still refused.
- Their `objective`: `"backorders"` (the front as it was: the fewest
  expected backorders at each spend), `"availability"` (each step the
  spares that add the most fleet availability per unit of spend from the
  stock reached) or `"auto"`, the default: `"backorders"` for a series
  system, whose results are unchanged to the last bit, and
  `"availability"` otherwise. `SparesAllocation.objective` says which.
- A part's `"base_repair_fraction"`, `"base_repair_time"` and
  `"ship_time"` may each be a base's own, as `{base: value}`.
- A part's `"demand_rate"` may come with its `"nodes"` (it was refused):
  the nodes say where the part sits in the diagram, and the rate replaces
  their own. A part with a `"demand_rate"` that is no component of the
  diagram is needed by every system, as before.
- A network of repaired elements is simulated: `Network.availability(t)`
  runs its histories as a `RepairableRBD`'s `availability` does, as the
  network's drawn diagram where it can be drawn (`to_rbd`) and otherwise
  on the Python event loop with the connection found by a search along
  the working links (both draw the same for a seed); so is a network too
  large for its decision diagram. `first_failure_sf(x)` and
  `mean_time_to_first_failure()` give the time to the first loss of the
  connection, exactly for links in series and from the Markov chain of
  the elements' states, and by `method="simulate"` otherwise. A network
  with probabilities or lives that are not repaired refuses them, naming
  the elements.

- `Network.to_rbd()` draws a network of repaired elements as a
  `RepairableRBD`, each element a component with its spec, whose values
  over time and in the long run are the network's (to 1e-12; its mission
  availability to the diagram's own 4e-6), and which takes the costs,
  crews, maintenance and spares a network does not. It also draws a
  network whose links work both ways, where every path between the
  terminals crosses each link the same way (a series-parallel network),
  which it refused before; a bridge, whose middle link is crossed both
  ways, still refuses, now with a `NotImplementedError` naming the link.
- `SafetyFunction.levers()` and `with_levers()`: each channel's rates,
  repairs and proof test (once for channels sharing a cause, which move
  together), a model's parameters in place of a rate, and each vote's
  betas, keyed by the tuple of its channels; a proof test interval takes
  the full test with it.
- `SafetyFunction.measure_uncertainty` draws a vote's `beta`,
  `beta_detected` and `beta_safe` under the tuple of the vote's
  channels, which it refused. Seeded draws of rates are unchanged.
- The safety-function guide says how far the simplified formulas with a
  proof test that misses lie from the exact values (the PFH of 1oo2 and
  2oo3 is right to first order; the PFDavg of 1oo2 and the PFH of 1oo3
  are high by 10.1% at PTC 90%, T2 = 5 T1, however small the rate), and
  how conservative `detected_trips=True` is for a channel holding an
  undetected failure (exactly `(1 + λDD MTTR)^(N - M + 1)` on the PFDavg
  of 1oo1 and 1oo2).

- The long-run values of a warm standby pair with one repair at a time
  whose switch can fail (`"dormancy_factor"` above 0 with
  `"switching_probability"` below 1, `repair_crews=1`), which were
  refused: `mean_availability`, `mean_unavailability`, the frequencies
  and the cost rate. After a failed switch the pair is down while the
  failed unit is repaired and the spare goes on ageing (it may fail in
  that repair), so beside the operating unit's used life each time a
  repair starts, the pair is followed on the waiting spare's each time
  a unit starts to operate with it waiting: two coupled equations on
  the grid the sure switch's one is solved on. Checked: exponential
  units against the Markov chain to 1e-9, for three rate pairs, spares
  ageing at 0.1, 0.5 and 1 and switches of 0.9, 0.5 and 0 (within
  2e-10); exponential lives against their closed form with Weibull and
  lognormal repairs and a switch of 0.7 (1e-8; within 2e-10); a switch
  that fails once in 1e12 against the sure one (1e-8; within 1e-11); a
  spare that hardly ages against the cold pair's two states (1e-6;
  within 2e-9); Weibull(1000, 2.5) lives, Weibull(300, 1.5) repairs, a
  spare ageing at 0.5 and a switch of 0.8, 0.901162 against 0.900888
  simulated (8 seeded batches of 50 runs of 1e6 h, -1.1 SE) and
  4.3164e-4 failures an hour against 4.3191e-4 (+0.3 SE);
  Weibull(1000, 1.5) lives, LogNormal(5, 0.6) repairs, 0.2 and 0.5,
  0.901068 against 0.901249 (+0.9 SE) and 5.8515e-4 against 5.8417e-4
  (-0.9 SE). A sure switch's values are unchanged to the bit. A
  failing switch takes some 3 to 15 s where the sure one takes about
  one (more for a switch that never works).

- An upgraded component with tests no longer refuses its values over a
  horizon (`point_availability`, `mission_availability`,
  `expected_events`, `expected_cost`, `expected_npv`) when its tests or
  repairs are of varying length, nor when the unit in service is kept
  (`"replace_in_service": False`) with tests or repairs that take time
  or tests that miss failures. Replaced at the upgrade, a unit off line
  for its test or in a repair is replaced once what is left of it is
  over, as a distribution. Kept, each unit has the life in service when
  its repair puts it in: the component's own values, less the line of
  the first units put in from the upgrade with the old life, plus the
  same with the new; upgraded to its own life, it is the component to
  1e-12. Only tests on a calendar of their own are still simulated. No
  seeded result changes.

- A `MarkovComponent` with a capacity in each state is simulated:
  `availability()` (and `cost()`), which refused such a diagram, follow
  the state it is in, at that state's level (the capacity's time at
  each level, its mean and the demand delivered). Checked against
  `mission_capacity`, within four standard errors, and, alone in
  series, against the system's up and down time simulation by
  simulation. Seeded results without such a component are unchanged.
- A diagram with `repair_crews` takes a `MarkovComponent`, which it
  refused at construction: the component takes no crew (it is restored
  by its own transitions), and the crews serve the other components,
  their chain beside the component's own, as beside a nested
  `RepairableRBD` with crews of its own. The long run, the values over
  time and over a window, the importance measures and the first failure
  are those of the same diagram with the crewed components nested (to
  1e-12); the redundancy allocation with crews refuses it, naming
  `compare()`.

- The values over a window of a life that wears out with demands at
  set times or on a plan beside it (a spec's `"demand"` with `"times"`
  or `"plan"`), which only the simulations gave: `point_availability`,
  `mission_availability`, `expected_failures`, `expected_cost` and what
  is made of them are now numerical, from new or up at an age, by a
  renewal equation on the diagram's clock solved forward on a grid whose
  points take in the demands (`_demand_renewal.PlannedDemandsCurve`).
  The failures at set demands are exact atoms; the rest is second order
  in the step. With a life that never fails it equals the set-times
  demand component to 1e-12; a plan of one rate equals the rate's own
  route; the hand-worked case (Weibull(40, 1.5), one demand at 50 with
  0.3, repairs of 35, over 68) is 1.1e-7 off the nested integrals, and
  seeded simulations at set times, on a plan and from an age agree within
  4 standard errors. Its long run and mean lives are still refused, as
  are a unit down at 0, imperfect repair, tasks, tests, groups and
  shutdowns over a window (simulated). Long windows are worked out too:
  the grid's uniform points are a lattice on which, where the demands,
  the plan's times and the fixed repairs' ends share a common step, they
  all lie, and the renewal sums from lattice points are convolutions
  (FFT in blocks, `O(n log n)`), so a window of up to 2**17 steps (about
  2,600 typical up times at the coarsest, a 50th of one) is numerical,
  where more than about 80 was refused; tests every week over twenty
  years of a unit that lasts a few weeks take about 3 s. A fixed repair
  carries a share of failures at a point as its hat, so that its
  renewals are not all on one side of a demand there (an error first
  order in the step otherwise: 3.6e-5 pointwise on the hand-worked
  case, now 9e-6, and its mission 4.1e-6 off, now 1.1e-7); windows of 2000 (120 up times)
  agree with seeded simulations within 4 standard errors.

- A directed `Network` (`directed=True`) takes more than two terminals,
  which it refused: `Network(links, source="G", terminals=[...],
  directed=True)` works while the source reaches every terminal along
  working one-way links, and `terminals="all"` (with the `source`) while
  it reaches every node; a list with no `source` is reached from its
  first node. Every method works on it as on two terminals (the
  importance measures, the path and cut sets, the B-lives, the
  uncertainty, `compare`, the levers, the simulation, repaired links and
  saving); `to_rbd()` and capacities stay two terminals', and say so.
  Checked against every state enumerated in exact arithmetic on 32
  directed graphs with cycles (1e-13), and against the undirected
  network where every link works each way.
- A directed network's exact values come from a decision diagram built
  from the network, as an undirected one's do, in place of its listed
  paths: a state says which nodes the source has reached and which of
  the others each leads to, so cycles are allowed and the diagram grows
  with the network's width, not its paths. A mesh of more than 100,000
  simple paths, which refused (or needed `to_rbd()`, without cycles), is
  worked out: an 11-by-11 grid of links right and down (184,756 paths)
  in 0.2 s, and a 6-by-6 grid with a link each way (1.3 million paths,
  with cycles) in 0.3 s. It follows at most 64 nodes at once, and refuses
  past that or past `MAX_STATES`, saying to simulate.
- `AnalysisRoute.may_refuse`: for a route that is not refused but whose
  call can still refuse depending on what is asked, when it does and
  what to use instead (`analysis_routes()` prints it as "numerical (may
  refuse)"). The first failure's routes by a chain, and by phases (whose
  values may not settle to `rtol`), say so.
- A fault tree with common-cause groups over repaired events gives its
  failure frequency at a time, `failure_frequency(t)`, and its
  probability-based measures at a time (Birnbaum, criticality, RAW, RRW,
  Fussell-Vesely, improvement potential, joint and differential
  importance, `ranked_cut_sets` and `conditional_probabilities`), which
  were refused. The frequency counts each event outside the groups where
  it is critical over the groups' joint states at `t`, from their
  chains, and each cause at its rate times the rise its strike makes in
  the top event's probability; the measures hold an event outside the
  groups occurred and not and condition a member on its state through
  its group's joint states then, each group within the smallest part of
  the tree holding its members, as a `RepairableRBD`'s measures at a
  time do. Checked: each measure against `to_repairable_rbd()`'s at the
  same times to 1e-12 (within 3e-14), repaired and tested members; the
  frequency against the pair's four-state Markov chain to 1e-12, and at
  a late time against `system_failure_frequency()`; its integral against
  `expected_failures` (1e-6); and against 20,000 seeded simulations of
  the diagram over 300 h, 0.2284 top events against 0.2229 (-1.7 SE),
  and the top event given a member down at 250 h, 0.0696 against 0.0671
  (-0.2 SE). Trees without such groups give the same values to the bit.
  `to_open_psa()` still refuses such a tree, the format's groups
  splitting probabilities, not rates.
- `SafetyFunction.vote(k, *functions, beta=..., beta_detected=...,
  beta_safe=...)`: a vote of votes (a 2oo4 arrangement wired as 1oo2 of
  2oo2, say), each function voted on a vote, a vote of votes or votes in
  series, with a cause shared by every channel beneath the vote. It acts
  when `k` of the functions act and trips spuriously when `k` of them
  trip. Checked against the multi-phase Markov chain of the four channels
  (1e-8) and against the plain vote where each function is one channel
  (equal).
- `SafetyFunction.to_dict`, `from_dict`, `to_json` and `from_json`: a
  function saved with each channel once (its models in surpyval's
  format) and rebuilt through its constructors.
- `SafetyFunction.measure_uncertainty(measure, uncertainty)`: the PFDavg,
  the PFH or the spurious-trip rate over uncertain channel rates (from
  distributions, or a fitted life from its fit), as an
  `UncertaintyResult`.
- `SafetyFunction.simplified_formulas()` takes a proof test that can miss
  (IEC 61508-6 B.3.2.5: `PTC T1 + (1 - PTC) T2` for `T1` in the down
  times and the common cause), which it refused. Its PFDavg reproduces
  the fifteen subsystem values of a published worked example (The 61508
  Association's "SIL Calculations" slides, 2024) to the three figures
  printed; the guide sets them beside the exact values.

- A cold standby pair with one repair at a time and a switch that can
  fail (`"switching_probability"` below 1) is followed over time, from
  new or from its long-run state, which was refused: `point_availability`,
  `point_unavailability`, `mission_availability`, `expected_failures`,
  the expected costs and the other values over a window, and the exact
  means `availability()` and `cost()` report. The pair starts afresh in
  two states (a unit starting to operate as the other starts its repair,
  or with the other ready, as at 0), whose renewal equations are solved
  together on the grid a sure switch's one is. Checked: exponential
  units against the Markov chain followed by uniformization at the
  grid's points to 1e-9, for three rate pairs and switches of 0.9, 0.5
  and 0 (within 2e-10); a switch that never works against one
  exponential unit's closed form (1e-9); the Laplace transforms of the
  unavailability and of the failures against the two states' own, by
  quadrature of the models (1e-6), for Weibull and Weibull/lognormal
  pairs; Weibull(1000, 2.5) lives, Weibull(300, 1.5) repairs and a
  switch of 0.9 over 2,500 h, 0.971158 against 0.970917 simulated
  (20,000 runs, -0.6 SE) and 0.3365 failures against 0.3388 (+0.6 SE);
  Weibull(1000, 1.5) lives, LogNormal(5, 0.6) repairs and a switch of
  0.7 over 1,200 h, 0.958258 against 0.958306 (+0.1 SE) and 0.3385
  against 0.3382 (-0.1 SE). A sure switch's values are unchanged to the
  bit.
- An upgraded component's values over a horizon (`point_availability`,
  `mission_availability`, `expected_events`, `expected_cost`,
  `expected_npv`) no longer refuse, from new or from a state, when the
  unit in service is kept (`"replace_in_service": False`) under block
  replacement or with tests and repairs in no time that find every
  failure, nor when it is replaced at the upgrade with tests or repairs
  of fixed lengths or tests that miss failures. A unit kept is the
  component's own values with the units put in from the upgrade given
  the new life (only the block stretch holding the upgrade is split);
  upgraded to its own life, it is the component, to 1e-12. A unit
  replaced is replaced as the simulation does: up or failed unseen at
  the upgrade, off line for its test once the test is over, in a test
  that found it failed or its repair once that is over. Tests or
  repairs of varying length, and a unit kept with tests that take time
  or miss, are still simulated. No seeded result changes.

- The long-run values of a warm standby pair (two units, one needed, a
  spare that ages at `"dormancy_factor"` while it waits and can fail in
  standby, a sure switch) of any lives and repairs with one repair at a
  time (`repair_crews=1`), which only a simulation gave:
  `mean_availability`, `mean_unavailability`, the frequencies and the
  cost rate, inside larger diagrams too. Each time a unit starts its
  repair, what follows depends only on how much of its life the
  operating unit has used, so the pair is a Markov renewal process on
  that; it is solved on a grid (the step's sums by quadrature at each
  point, so a repair far shorter than a step costs nothing), halved
  until two extrapolated solutions agree to 1e-9. Checked: exponential
  units equal the Markov chain to 1e-9 for three rate pairs and spares
  ageing at 0.1, 0.5 and 1 (within 3e-10); exponential lives against
  their closed form with Weibull and lognormal repairs (1e-8), and an
  unavailability of 1e-9 against it (1e-6); a spare that hardly ages
  against the cold pair's cycle; Weibull(1000, 2.5) lives and
  Weibull(300, 1.5) repairs with a spare ageing at 0.5, 0.953177 against
  0.952999 simulated (400 runs of 1e6 h, standard error 1.7e-4, -1.0
  SE), and hot, 0.922191 against 0.922522 (+1.6 SE); Weibull(1000, 1.5)
  lives and LogNormal(5, 0.6) repairs at 0.2, 0.981165 against 0.981051
  (-1.0 SE). A warm pair with both units repaired at once or a switch
  that can fail, and any warm pair over time, are refused as before,
  pointing to the simulation. `analysis_routes()` reports the pair as
  numerical.
- A `Network` of repaired elements may now mix them with fixed
  probabilities and lives that are not repaired, which it refused before
  (as a `FaultTree` does): a probability is down with it at every time
  and never starts a loss of the connection over time; a life that is not
  repaired is down from its failure on. The values over time, the
  importance measures and the capacity over time take both; the long run
  (`mean_availability`, `mean_unavailability`,
  `system_failure_frequency`, `capacity_distribution()`) takes
  probabilities and refuses a life that is not repaired, naming the
  values over a window. A repaired element also takes an `"inspection"`
  (a hidden failure found by periodic tests), as a diagram's component.
  Checked against closed forms, the fault tree of the network's cut
  sets, every state enumerated in exact fractions and the `RepairableRBD`
  of the same tested components.

- `RepairableRBD.first_failure_sf` and `mean_time_to_first_failure` work
  out a redundant structure whose lives or repairs are not exponential
  (Weibull, gamma, lognormal, any model with a distribution function)
  without simulating, where they refused: in the Markov chain whose
  system-down states absorb, each such time is followed as phases (a
  mixture of Erlangs on a grid of ages, which converges to the time as the
  grid is refined), the grid halved and the values extrapolated until
  they agree to the new `rtol` (1e-3 by default: of each probability
  of failing, or of the mean). A gamma time of
  whole shape (an Erlang) has its own phases and is exact. Repair crews
  that jobs wait for are taken as before, with phases; each series
  factor of the structure is chained alone, and a state gives a unit's
  age or how long its repair has gone on. A chain of more than 400,000
  states (more than two units that are not exponential in one redundant
  part, as a rule), or values that do not settle to `rtol`, refuse,
  saying how far they agreed and naming `first_failure_bounds` and the
  simulation; a start in the long-run state is refused with phases.
  Common-cause groups and standby groups (load-sharing groups and blocks
  of identical units too) of units with exponential lives and repairs
  are in the chain, exactly, where they were refused: a group's shared
  causes strike in it as in the repair crews' chain, and a standby
  group's own chain goes beside the rest. Scheduled maintenance and
  tests stay refused (a fixed interval is no time a chain's phases
  follow), and the refusal says so.
  `analysis_routes()` reports the route. Exponential diagrams keep their
  values, to rounding: the survival's steps are now summed off the
  threaded BLAS, and a chain started with units down is listed from that
  state, which moves a value by up to about 1e-15 (1e-13 of a mean). A
  chain that can never fail now gives exactly 1. No seeded result
  changes.
- Link capacities in a `Network` (`capacity={link: amount}`): the network
  delivers the maximum flow between its two terminals, each working link
  carrying up to its capacity (either way, unless the network is
  directed) and a link given none limiting nothing.
  `capacity_distribution(x)` gives the exact distribution of what is
  delivered at `x`, a `CapacityDistribution` (`meets`, `mean`,
  `delivered_fraction`); with repaired links, `capacity_distribution()`
  is the long-run distribution, `point_capacity(x)` the distribution at a
  time and `mission_capacity(t)` its average over a window. The exact
  values enumerate the states of the links and nodes that change the
  flow, each with the product of its elements' probabilities; a network
  of more than `repyability.network.MAX_CAPACITY_STATES` (100,000) such
  states refuses, pointing to `method="simulate"`, which draws the
  elements' states (`mc_samples`, `seed`). Capacities take two terminals,
  are saved with the network, and `to_rbd()` passes a directed network's
  on to its diagram. Checked against the least cut of every state and
  the distribution of every state enumerated in exact fractions, a
  `RepairableRBD`'s capacity analysis of the same series-parallel system
  (to 1e-9), closed forms, and the seeded simulation (within 4 standard
  errors).
- A `FaultTree` of repaired or tested events may now mix them with fixed
  probabilities (a per-demand failure, a human error) and lives that are
  not repaired over the mission, which it refused before. A fixed
  probability is down with it at every time and never starts the top
  event over time; a life that is not repaired is down from its end on,
  `F(t)`, and fails at its density. `point_unavailability`,
  `mean_unavailability(t)`, `failure_frequency`, `expected_failures` and
  the importance measures take both; the long run
  (`mean_unavailability()`, `system_failure_frequency`) takes fixed
  probabilities and refuses a life that is not repaired, which has none.
  `to_repairable_rbd()` refuses a mixed tree, as a diagram's components
  are repaired. An `EventTree` may likewise mix repaired headings with
  protection layers and probabilities. Checked against closed forms,
  numerical integrals, a unit started in its steady state in the
  diagram (to 1e-12) and a seeded simulation (within 4 standard errors);
  trees that mix nothing give the same values to the bit.
- Common-cause groups over a `FaultTree`'s repaired events (`ccf_groups`,
  which it refused before): its values over time and in the long run are
  its groups' chains', conditioned on module by module over the tree's
  structure, as a `RepairableRBD` with the same groups gives them (to
  1e-12), and `to_repairable_rbd()` passes the groups on. Such a tree
  refuses `failure_frequency(t)`, the importance measures and the Open-PSA
  export for now, naming what to use; a group's members must be repaired
  events.

- A switch that can fail (`"switching_probability"` below 1) in the
  long-run values of a cold standby pair of any lives and repairs, with
  one repair at a time and with both units repaired at once, which only
  a simulation gave. After a failed switch the pair is down while the
  failed unit is repaired, which then operates again with the spare
  still waiting, so the pair starts afresh in a second state (a unit
  starting to operate with the other ready); a switch that never works
  leaves one unit. Checked: exponential units equal the Markov chain to
  1e-9 for three rate pairs, switches of 0.9, 0.5 and 0 and both crew
  settings (within 4e-11); exponential repairs against the two-state
  closed form (1e-7); Weibull(1000, 2.5) lives, Weibull(300, 1.5)
  repairs and a switch of 0.9, 0.962044 with one crew against 0.962088
  simulated (400 runs of 1e6 h, standard error 1.8e-4, +0.3 SE) and
  0.964939 with a crew each against 0.965220 (standard error 1.6e-4,
  +1.8 SE). Over time such a pair is refused, pointing to the
  simulation.
- A life that wears out with a demand mode beside it, in one component
  of a `RepairableRBD` (a pump that wears and may fail to start): a
  spec's `"demand": {"probability": p, "rate": d}` beside its
  `"reliability"`. The two compete and are renewed together, so the
  unit's survival is `R(t) exp(-d p t)`, a life every exact, numerical
  and simulated analysis takes; with an exponential life of rate `λ` it
  is the exponential of rate `λ + d p`, to the bit. The spec is kept as
  given: saved, held by a `UnitPlan`'s `demand` and listed as the levers
  `demand.probability` and `demand.rate`. A duty moves the life alone,
  or the demands too with `"demand_basis": "operating"`. A
  `"demand_rate"` on a life is still refused, now naming `"demand"`.
- Demands at set times, or on a plan of rates that changes, beside a
  life that wears out, in one component: a spec's `"demand"` takes
  `"times"` or `"plan"` in place of `"rate"`. The demands compete with
  the life and are renewed with it, but stay on the calendar, so a unit
  put into service at `t0` at age `a` survives while the life's hazard
  from `a`, plus `-log(1 - p)` for each demand met (or `p` times the
  plan's expected demands), stays below its draw
  (`LifeWithPlannedDemands`). Only the simulations take it (the Python
  engine); the exact and numerical analyses refuse it, naming them. From
  new it equals the life and the set-times demand component in series
  (to 1e-12); a hand-worked case with a fixed repair (Weibull(40, 1.5),
  one demand failing it with 0.3, repairs of 35, over 68) agrees with
  4000 seeded simulations within 4 standard errors; set times every `h`
  with `p = c h` close in on the rate `c` as `h` shrinks; and a plan of
  one rate is that rate, to the bit. It is saved, held by a `UnitPlan`'s
  `demand` and has the lever `demand.probability`; a duty or a
  `"demand_basis"` is refused with it. A `"demand"` given both a rate
  and times now says to give one.

- A cold standby pair of any lives and repairs with one repair at a time
  (`repair_crews=1`) over time, from new, which only a simulation gave:
  `point_availability`, `point_unavailability`, `mission_availability`,
  `expected_failures`, `expected_events`, the expected costs and the
  other values over a window, and from a stationary `NodeState` its
  long-run state. Both units are ready at 0; the pair first regenerates
  when the first fails and then after each cycle, so its unavailability
  and its expected failures and repairs solve a renewal equation, worked
  out on a grid as a unit's is (measures that keep each cell's mass and
  mean, the renewals by a power series' inverse) on two grids, one of
  half the other's step, extrapolated. `availability()` and `cost()` now
  report such a pair's exact means by default (their simulations are
  unchanged). Checked: exponential units equal the Markov chain followed
  by uniformization to 1e-9 at the grid's points (within 2e-10), and
  within the bound of a linear curve between them; Weibull and lognormal
  pairs' Laplace transforms against the models' own by quadrature
  (1e-6); Weibull(1000, 2.5) lives and Weibull(300, 1.5) repairs over
  2,500 h 0.992249 against 0.992008 simulated (20,000 runs, standard
  error 2.1e-4, -1.2 SE; 400,000 runs: 0.992309, +1.3 SE) and 0.1279
  failures against 0.1328 (+1.9 SE; 400,000 runs: 0.1275, -0.7 SE);
  Weibull(1000, 1.5) lives with LogNormal(5, 0.6) repairs over 1,200 h
  0.994124 against 0.993631 (-2.1 SE; 400,000 runs: 0.994115, -0.2 SE)
  and 0.0679 failures against 0.0722 (+2.3 SE; 400,000 runs: 0.0680,
  +0.1 SE). Over time, the pair with both units repaired at once, warm
  spares, failing switches and more units stay simulated.
- Long-run values of a cold standby pair of any lives and repairs with
  both units repaired at once (a crew each, the default), which only a
  simulation gave (one repair at a time already had its cycle): two
  units, one needed, a cold spare that switches in surely. Each time a
  unit starts to operate, what follows depends only on how long the
  other's repair has run, so the pair is a Markov renewal process on that
  time; its equation is solved on a grid (the times rounded to it, from
  the distribution functions alone, by fast Fourier transforms), halved
  until two extrapolated solutions agree to 1e-8. `mean_availability`,
  `mean_unavailability`, the frequencies and the cost rate take it,
  inside larger diagrams too, and `analysis_routes()` says so. Checked:
  exponential units equal the Markov chain to 1e-9 (within 2e-10);
  exponential repairs against the memoryless closed form (1e-7) for
  Weibull lives of shape 3 and 0.8 and a lognormal; an unavailability of
  4e-13 against its quadrature; Weibull(1000, 2.5) lives and
  Weibull(300, 1.5) repairs 0.991724 against 0.991722 simulated (400
  runs of 1e6 h, standard error 6.4e-5, -0.03 SE), and Weibull(1000,
  1.5) lives with LogNormal(5, 0.6) repairs 0.992867 against 0.992870
  (standard error 4.9e-5, +0.04 SE). A pair whose lives are a small
  fraction of its repairs warns where the grid does not settle, and is
  refused where it cannot. Warm spares, failing switches, more units and
  values over time stay simulated.
- `RepairableRBD.spares_front(bases, parts, budget=, target_availability=)`
  and `spares_allocation(...)`: repairable spares over two echelons, the
  bases a fleet's systems run from and a depot behind them (Sherbrooke's
  METRIC and VARI-METRIC). Each part has a price, the chance a failure
  is repaired at the base, the base's and the depot's repair times and
  the order-and-ship time; its demand is the diagram's long-run
  replacement rate, or a `"demand_rate"` given. The front is the spend
  against the fleet's availability by marginal analysis, each point (a
  `SparesAllocation`) with every site's stock of every part, the
  expected backorders and each base's availability; the allocation is
  its cheapest point for a target, or its best within a budget. A base's
  pipeline has its variance by default (a negative binomial);
  `method="metric"` gives the textbook's Poisson numbers. Every part is
  taken as needed: a diagram that is not a series system is refused.
  See the spares guide, "Bases and a depot".

- An upgraded component that keeps the unit in service until its next
  failure or due replacement (the upgrade's `"replace_in_service":
  False`) is worked out over a horizon on its own or under age
  replacement: `point_availability`, `mission_availability`,
  `expected_events`, `expected_cost` and `expected_npv` no longer
  refuse it, from new or from a state. Each unit has the life in
  service when it is put in, on one renewal equation; upgraded to its
  own life it is the component without its upgrade, to rounding. With
  block replacement or tests a unit kept is still simulated. No seeded
  result changes.

- `MarkovComponent(states, rates, up=None, capacity=None, start=None)`:
  a component given as a continuous-time Markov chain, for one that is
  not a life and a repair (a degraded state it is restored from, a
  failure detected or not, standby and running modes). `rates` is
  `{(from, to): rate}`, `up` the states it works in (or `capacity` a
  level per state, working where it is above 0) and `start` its state at
  0 or the probability of each (by default the first state). It gives
  `state_probabilities`, `steady_state`, `point_availability`,
  `point_unavailability`, `mean_availability`, `mean_unavailability`,
  `failure_frequency` and `capacity_distribution`, from the chain
  followed by uniformization (as the crews' and standby groups' chains
  are) and its long-run distribution. With a way back from its failed
  states it is a component of a `RepairableRBD`, given as it is or in a
  spec with its prices (`"repair_cost"` and `"replace_cost"` per failure,
  `"downtime_cost"`, `"acquisition_cost"`): its long-run values,
  importance and long-run capacity exact, its values over time, expected
  events, costs and capacity over time numerical, from its `start`, the
  unavailability summed over its failed states; the Python engine
  simulates it, drawing its times in each state and its next states from
  streams of new names (so no seeded result of another diagram changes),
  and the compiled engines hand such a diagram over. Each rate is a
  lever (`reliability.rate:<from>-><to>`) and an uncertain parameter by
  name, and it saves with its diagram. Refused, each with what to do:
  `repair_crews` in its diagram, membership of a common-cause group, a
  `"repairability"`, maintenance, tests, spares or a maintenance group in
  its spec, a `NodeState` for it, the first failure's exact values, the
  spares analyses, and a simulation of a diagram whose capacity comes
  from its states. With no way back it has a lifetime (`sf`, `ff`, `df`,
  `hf`, `Hf`, `qf`, `mean`, `random`) and is a node of a
  `NonRepairableRBD` (its capacities taken by `capacity_distribution`)
  or the `"reliability"` of a repairable component's spec. See the
  guide's "Markov components".
- `FaultTree.to_open_psa` and `FaultTree.from_open_psa` exchange the
  MGL and alpha-factor common-cause models, and read the phi-factor
  model. The format takes each specific set's probability `Q_k` as an
  independent basic event, which is `shocks="independent"`: an `MGL` or
  `AlphaFactor` of three or more members is written with it (and refused
  with the default, exclusive shocks, which differ at second order), and
  read with it. The format's alpha-factor formula is the non-staggered
  scheme's, so an `alpha-factor` group reads as
  `AlphaFactor(..., testing="non-staggered")`, and staggered alpha
  factors are written as the non-staggered ones of the same `Q_k`. A
  `phi-factor` group reads as the staggered `AlphaFactor` of the same
  shares where a member's sets add up to its probability, and is refused,
  naming the sum, where they do not (as when the factors themselves sum
  to 1). A group splitting the failure rate is still refused, now saying
  the format has no form for it.

- `PhasedMission` takes repair during its phases (`repairability=`, on
  the constructor and `from_diagram`: each repaired block's model of its
  repair times). A repaired block is under repair from the moment it
  fails and then runs again as good as new, whatever the phase by then,
  so a phase's diagram can go down and come back: the mission fails at
  the first instant the diagram of the phase under way is down, and at a
  phase's start if its diagram is down then (it does not wait for a
  repair). Exact where every life has a constant failure rate in every
  phase and every repair is exponential: the mission's Markov chain over
  the blocks' states, carried through the phases, a phase's down states
  absorbing, which gives `reliability`, `phase_failure_probabilities`,
  `reliability_over_time`, `expected_mission_time`, `failure_drivers`,
  `summary`, the importance measures (a block held working, or failed
  and never repaired), `parameter_sensitivity` and the levers (a repair
  model's as `repairability.<name>`); one phase is
  `RepairableRBD.first_failure_sf`. Other lives and repairs are
  simulated, each repaired block's lives and repairs drawn as it fails
  and comes back (`method="simulate"`, `reliability_interval`, `summary`,
  `compare` with common random numbers), and the exact routes refuse,
  naming the simulation. At one instant failures come before a phase's
  start, and restorations after it. A repaired block is working or not
  needed in each phase, is in no common-cause group, and a mission with
  repairs takes no block on standby; Fussell-Vesely, Barlow-Proschan and
  the cut sets refuse such a mission. Missions without repairs play as
  before, to the last bit. Repair between phases or missions (a
  turnaround) is not modelled.

- `FaultTree.to_open_psa` and `FaultTree.from_open_psa` exchange trees of
  repaired and tested events. An event with an exponential life and
  repair is written as the format's `GLM` (no failure on demand), and a
  tested one with an exponential life as its `periodic-test`: 4 arguments
  with an instant repair, 5 with an exponential repair, and 11 for a test
  that takes a fixed time (the unit off line and not ageing in it, every
  failure found). The reader takes these forms back as component specs;
  a `GLM` with a failure on demand, a `periodic-test` whose first test
  falls past its first interval, and an 11-argument form with a failure
  in or caused by the test, a unit available in it, a test that can miss
  a failure or a bad restart are refused, naming what they have. Other
  lives and repairs, a test time that is not fixed and an inspection's
  other options are refused by the writer, naming the event;
  `to_open_psa(t)` writes each repaired event's unavailability at `t`.

- `PhasedMission` takes common-cause groups (`ccf_groups=`, on the
  constructor and `from_diagram`): a shared cause that strikes in one
  phase fails its members from then on. A group's model has a life for
  each cause: one that splits the failure rate (`BetaFactor`, `MGL` or
  `AlphaFactor` with `basis="rate"`, the members on one surpyval
  parametric model, each cause's life taken through surpyval's hazard
  ratio) or `Shocks` at a rate of their own (members of any models); one
  that splits a failure probability is refused, naming these. Each
  shared cause is written into the phases' diagrams as a component
  `("cause", members)` in series with every member it fails, so every
  analysis takes it: the exact values (its segments in the decision
  diagram, repeated across its members), the simulation (one life per
  cause), the importance measures and cut sets (which name the causes; a
  member's entry is its own failures'), `levers()` and
  `parameter_sensitivity()` (a group's under the tuple of its members:
  their model's, then `ccf_beta`, ...), and saving. A phase's diagram
  with groups of its own is still refused, now naming the mission's
  argument.

- A `Network`'s links and nodes can be repaired. Give each a component
  spec (`{"reliability": ..., "repairability": ...}`, as a
  `RepairableRBD`'s component's) and the network gives the connection's
  `point_availability(x)` and `point_unavailability(x)` (the latter
  worked out as itself, so a small one keeps its digits),
  `mission_availability(t)` and `mission_unavailability(t)`,
  `mean_availability()` and `mean_unavailability()` in the long run, and
  how often the connection is lost: `failure_frequency(t)`,
  `expected_failures(t)` and `system_failure_frequency()`. Each element's
  curve is a diagram's component's, and the connection follows from the
  network's own decision diagram, so two terminals, several, all of them
  and directed links all work; the importance measures made of the
  elements' probabilities are taken at their availabilities at `x`. What
  needs a time at which the terminals part for good (`sf`, `mean`, the
  B-lives, `random`) refuses a repaired network, as do the levers,
  `parameter_sensitivity`, `tornado` and `to_rbd` for now; an element
  takes a life and a repair only, every element is repaired or none is,
  and a repaired network is not simulated. `to_dict` saves the specs;
  `analysis_routes()` and the capability matrix show the new methods.

- `PhasedMission` saves and loads (`to_dict`, `to_json`, `from_dict`,
  `from_json`), a mission drawn as one diagram with its blocks' settings
  and vote counts by phase; and it has the measures the other models
  have: `differential_importance` and `joint_importance` (components held
  across every phase, the decision diagram replayed),
  `barlow_proschan_importance` (each component's part of the rate at
  which the mission fails within its phases, integrated over the
  mission's time; a failure at a phase's start takes no part),
  `expected_mission_time` (the mean time it runs, to its failure or its
  end: a mission that succeeds has no mean life), and `levers`,
  `with_levers` and `parameter_sensitivity` (each component's parameters
  and each phase's duration, by differences of the exact reliability).
  The importance measures of a mission with blocks on standby, which
  refused, are worked out from its Markov chain where the chain is (every
  life at a constant rate), a block held working or failed in it;
  Fussell-Vesely, the cut sets and Barlow-Proschan still refuse such a
  mission. There is no structural importance for a mission (a
  component's state is one per phase). `analysis_routes()`, the
  capability matrix and the phased missions guide show them.

- `Network.tornado(x)`: the numbers of a tornado chart for a network, as
  the diagrams and `FaultTree` give them: the exact reliability at `x`
  with each link's and failing node's parameter at its low and at its
  high (a given range, or a share of its scale either way), sorted by the
  swing. It works for two terminals, several, all of them and directed
  networks; `analysis_routes()` and the capability matrix show it.

- `Network` takes more than two terminals, and directed links.
  `Network(links, terminals=[...])` is the reliability of several nodes
  staying connected to each other (K-terminal), and `terminals="all"` of
  every node (all-terminal): exact, from the same decision diagram, whose
  states now say which of the frontier's parts hold a terminal (a 10-by-10
  grid with every node a terminal has 0.8 million states, where corner to
  corner it has 1.9 million). Every method works for them: the importance
  measures, the cut sets, the B-lives, the parameter uncertainty, the
  levers, `compare`, the simulation (a sample lasts until the terminals
  part) and saving (`to_dict` gains `terminals` and `directed`; an older
  save still loads). `path_sets()` then lists the trees that join the
  terminals, up to `MAX_PATHS`, and `network.METHOD = "paths"` refuses
  more than two terminals. `source` and `target` stay, and two terminals
  have the plans, values and seeded lifetimes they had.
  `Network(..., directed=True)` makes each link work from its first node
  to its second, for two terminals, decided from its simple paths (cycles
  allowed), and `Network.to_rbd()` gives the `NonRepairableRBD` of a
  directed network with no cycle. A directed network of more than two
  terminals is refused, with the reason.


- Demand plans for a probability of failing per demand in a
  `RepairableRBD` (a `"reliability"` that is a
  `surpyval.FixedEventProbability`), beside `"demand_rate"`:
  `"demand_times"`, the set times the unit is called on (a recurrence
  rule's through `CalendarContext.rule_times`), a life that ends only at
  one of them and is not restarted by a repair; its values over a window
  (`point_availability`, `mission_availability`, `expected_failures`,
  `expected_cost`) are exact, a sum over the demands, its long run is
  refused, and the Python engine simulates it, drawing the demands a unit
  survives from its own failure stream. `"demand_plan"`, the demands per
  unit of time from each of its times (`{"times", "rates"}` or a
  `schedule.DutySchedule`): an exponential life in demands on the plan's
  clock, as a duty plan that changes over time, worked out over a window
  where its repairs take no time and simulated otherwise. A duty with a
  demand plan or rate is refused unless `"demand_basis": "operating"`
  says it is counted in operating time, which the duty then puts on the
  calendar (a demand rate with a duty was refused before). `UnitPlan`
  takes `demand_times`, `demand_plan` and `demand_basis`; they are saved,
  and the probability is the lever. Seeded results of every other node
  are unchanged.
- `df`, `hf`, `Hf`, `parameter_sensitivity`, `levers` and `with_levers` on
  `Network`, as `NonRepairableRBD` and `FaultTree` have them. `Hf` is exact
  from the reliability and unreliability; `df` and `hf` differ the exact
  reliability with a step relative to the time (and, at 0, to the
  elements' typical life), so no unit of time matters; `parameter_sensitivity`
  is each element's Birnbaum importance times how far its model's
  reliability moves with a parameter, and `levers` and `with_levers` list
  and move those parameters, each with the range its model accepts.
  `analysis_routes()` and the capability matrix show them.
- `EventTree(initiator, headings, sequences=None)`: an event tree. The
  initiator is a frequency, or a `FaultTree` of repaired events whose
  `system_failure_frequency()` it is; each heading a `FaultTree` (its top
  event, the barrier failing) or a probability (a protection layer, for
  LOPA); the paths `{path: outcome}` give each heading's success, failure
  or None (not asked), and must partition the initiator (by default every
  combination is its own outcome). `sequence_probabilities(t)`,
  `sequence_frequencies(t)` and `outcome_frequencies(t)` are exact where
  headings share basic events: each sequence is one fault tree, the AND
  of each failed heading's top and the NOT of each succeeded one's, over
  the headings' gates and their events (one event to a name; two models
  for one name are refused), evaluated by the NOT-gate decision diagram
  (`sequence_tree(path)` returns it). `approximation="rare_event"` leaves
  out the successes, as other tools quantify a sequence, and
  `"independent"` takes the product of the branches.
  `birnbaum_importance(outcome, t)` and `fussell_vesely(outcome, t)` give
  each event's importance to an outcome's frequency; `analysis_routes()`,
  `to_dict`/`from_dict` and JSON. New results `SequenceProbabilities`,
  `SequenceFrequencies` and `OutcomeFrequencies`; a guide page, "Event
  trees".
- `bx_life_uncertainty` and `time_to_reliability_uncertainty` on
  `FaultTree` and `Network`: a B-life, or the time to a reliability, with
  its band over the uncertainty of the events' or links' models, as
  `NonRepairableRBD` has them. The draws are `sf_uncertainty`'s (a
  tree's are its diagram's), each draw's time found by inverting its exact
  reliability, so a tree's result is its diagram's and a series network's
  the series diagram's, bit for bit; several levels at once come from one
  set of draws. They refuse what `bx_life` refuses (a tree of
  probabilities, dynamic or NOT gates, repaired events; a network of
  fixed probabilities). `analysis_routes()` and the capability matrix
  show them.



- `compare` on `FaultTree`, `Network` and `PhasedMission`, as on the
  diagrams: a `ConfidenceInterval` of the difference, exact where both
  values are worked out and otherwise from paired simulations with common
  random numbers (an element of the same name in both drawing the same
  uniforms). A tree compares the mean times to its top event (simulated
  for dynamic gates, from the tree's own draws), or given `t` the top
  event probabilities; a static tree's simulated comparison is its
  diagram's on the same seed. A network compares its mean lifetimes, a
  mission its reliabilities (standby switches paired by phase). `random`
  and `reliability_interval` draw as before. Comparing different kinds
  is refused, naming the conversion; `NonRepairableRBD.compare` now
  refuses another kind the same way (its draws are unchanged).
- `SafetyFunction(channels, k, beta=0, beta_detected=0, beta_safe=0,
  detected_trips=False)`: a safety function of channels voted
  `k`-out-of-N, each a `SafetyChannel` (its dangerous undetected,
  dangerous detected and safe failure rates, its repair, its proof
  test's interval, coverage and offset; `SafetyChannel.from_rate` splits
  a total rate by a dangerous fraction and a diagnostic coverage).
  `results(mode)` gives, in one `SafetyFunctionResult`, the PFDavg
  (`pfd_avg()`), the average frequency of a dangerous failure
  (`pfh()`; `pfh(undetected_only=True)` for the part an undetected
  failure completes, which is what IEC 61508-6's formulas count), the
  spurious-trip rate (`spurious_trip_rate()`), the SIL band of the
  demand mode (`sil(mode)`, a `SILBand` with the band's edges, the
  margin to each and the risk reduction factor; `sil_band(value, mode)`
  for any value), each channel's safe failure fraction, and the
  PFDavg's shares (`pfd_breakdown()`). The function draws two
  `RepairableRBD`s, `dangerous` and `safe` (the dual vote: `k` channels
  failed safe together trip), and takes each value from their
  `mean_unavailability` and `system_failure_frequency`, so the values
  are exact or numerical, with no rare-event formula.
  `SafetyFunction.series` puts votes in series (sensors, logic, final
  elements) into one function. `simplified_formulas()` evaluates IEC
  61508-6 Annex B's formulas for 1oo1, 1oo2, 2oo2, 2oo3 and 1oo3 votes,
  to set beside the exact values: the guide's new
  [safety functions](docs/guide/safety-functions.md) page tabulates
  both and says where they part (a few percent at `lambda_DU T1` of
  0.02, 24% for a 2oo3 vote at 0.18, and a factor of two and more in the
  PFH
  where diagnostics detect most failures, as the annex leaves out the
  failures a detected failure completes). `analysis_routes()` gives the
  two diagrams' routes. No architectural-constraint verdict is made.
- Tornado data: `tornado()` on `RepairableRBD`, `NonRepairableRBD` and
  `FaultTree` gives the system's availability or cost rate (the
  reliability at `x`, the top event probability at `t`) with each lever
  of `levers()` at its low and at its high, every other at its value,
  each end the diagram rebuilt as `with_levers` builds it and worked out
  exactly or numerically. A `TornadoResult` holds the base value, a
  `TornadoRow` per lever (its low and high, the values there and the
  swing), sorted by the swing, and the levers skipped with the reason. By
  default a lever moves a tenth of its scale either way (`relative=`; a
  log-scale parameter's of 1, a counting lever one fewer and one more),
  cut to its range of values; `ranges=` gives a lever its own range,
  which a regression node's covariate needs. A quantity only simulation
  gives is refused.
- `RepairableRBD.first_failure_bounds(t, state=None)` brackets the
  reliability of the first system failure wherever `expected_events` is
  worked out, including where `first_failure_sf` refuses (a redundant
  structure of non-exponential units, maintenance, tests, standby or
  common-cause groups): `1 - Q(0) - W(t) <= R(t) <= 1 - Q(t)`, with `W`
  the expected system failures and `Q` the unavailability (the highest
  so far among the times given). Where the system can be down for
  planned work it can be down without having failed, and the upper
  bound is 1. It returns a `FirstFailureBounds` (`lower`, `upper`,
  `expected_failures`, `unavailability`, `planned_outages`).
  `mean_time_to_first_failure_bound(state=None)` integrates the lower
  bound: a lower bound of the mean time to the first failure. The
  refusals of `first_failure_sf` and `mean_time_to_first_failure` name
  them beside `method="simulate"`. No seeded result changes.

- `FaultTree.from_open_psa(source, tree=None, mission_time=None, *,
  top=None)` reads a fault tree from an Open-PSA Model Exchange Format
  document (text, a path or a file), the inverse of `to_open_psa`: the
  gates `or`, `and`, `atleast` and `not`, and `nand`, `nor` and `xor` (of
  two inputs) through NOT gates, a nested formula as a gate of its own
  (`"gate/1"`, ...); basic events as probabilities, `exponential` and
  `Weibull` expressions of the mission time as surpyval lives, any other
  expression (`parameter`, arithmetic) as its value at `mission_time`;
  house events as probabilities 0 and 1; a `beta-factor` group as a
  `BetaFactor` `CCFGroup`; a name the writer made an identifier from its
  label. A document that declares a document type or an entity is
  refused before it is parsed, and what is not read (`GLM` and
  `periodic-test`, the MGL, alpha-factor and phi-factor models, `iff`,
  `imply`, `cardinality`, uncertainty deviates and event trees) is
  refused by name, saying what to do. Every tree the writer exports reads
  back as itself.

- `importances`, on `NonRepairableRBD`, `RepairableRBD`, `FaultTree`,
  `Network` and `PhasedMission`: every importance measure the model has,
  in one call, as an `ImportanceTable`. Its `measures` are what each
  method returns (the Birnbaum importance is `birnbaum_importance`'s
  result, and so on), `refused` names each measure the model cannot work
  out with its reason (a simulated one is listed as such unless
  `simulate=True`), and `rows()` gives one plain dict per component for a
  table (the joint importance, which is per pair, is left out of it). It
  raises, naming each reason, when no measure can be worked out. Its
  route in `analysis_routes()` is the worst of the measures it runs.
  No existing result changes.


- A probability of failing per demand in a `RepairableRBD` (a pump's
  fail to start on demand): a component spec's `"demand_rate"`, with its
  `"reliability"` a `surpyval.FixedEventProbability`, makes the demands a
  Poisson process of that rate, each failing a working unit with the
  probability, so that the unit has an exponential life of rate the
  demand rate times the probability. Every analysis, exact, numerical and
  simulated, takes it as the diagram with that life (to the bit, and
  seeded runs bit for bit), where a bare probability is refused across
  the exact methods; that refusal now names the key. The probability and
  the rate are kept as given, saved, listed as levers (`reliability.p` in
  [0, 1], `demand_rate` above 0) and held by a `UnitPlan`'s
  `demand_rate`; a probability of 0 is a junction. A rate on a life that
  wears out is refused, saying to draw the two modes as two components
  in series, as is a rate with a duty.
- Fault trees of repaired and tested basic events. An event may be a
  component spec (`"reliability"`, `"repairability"` and, for a hidden
  failure found by periodic tests, `"inspection"`), and a tree of them
  gives the top event's unavailability over time
  (`FaultTree.point_unavailability`, also `top_event_probability`), its
  average over a window and in the long run (`mean_unavailability`), its
  failure frequency (`failure_frequency`, `w(t) = sum I_B^i(t) w_i(t)`),
  its expected occurrences in a window (`expected_failures`) and its
  long-run frequency (`system_failure_frequency`). Each event's curve is a
  `RepairableRBD` component's, and the top event comes from the tree's own
  decision diagram, so repeated events, VOTE and NOT gates are exact (a
  NOT gate refuses the frequencies). The importance measures and cut sets
  at a time read the events' probabilities of being down then; the
  analyses that need a time to the top event refuse, naming the ones that
  apply. `FaultTree.to_repairable_rbd()` draws a coherent tree without
  repeated events as a `RepairableRBD`, for costs, crews, maintenance and
  simulation. Events mixing specs with probabilities or lifetime models,
  other spec keys, common-cause groups and dynamic gates over repaired
  events are refused, saying what to use. Trees of repaired events save
  and load (`to_dict`, `to_json`); `to_open_psa` refuses them for now.
  `analysis_routes()` covers the new methods.

- A shelf of spares in a component's spec: `"spares": {"stock": S,
  "lead_time": L}` (and optionally `"repairs"`), also a `UnitPlan`'s
  `spares`. Every simulation takes it (`availability`, `cost`,
  `simulate_timelines`, `spares_demand(method="simulate")`, ...), on the
  rules of the shelf that `spares_stock(method="simulate")` and the
  `spares` lever of `least_spend_for_downtime` already ran, and a seeded
  run with it is the run with the same shelf given there, bit for bit.
  A sub-system's component keeps its shelf in the sub-system's own loop.
  Every exact and numerical analysis refuses a node with a shelf, saying
  to simulate, but those of the node probabilities given or of the
  structure alone (`analysis_routes()` says which). The compiled engine
  refuses a shelf, and `engine="auto"` runs Python. `spares_stock(method=
  "simulate")` and the `spares` lever try their own shelves on the nodes
  they are given, the other nodes keeping theirs; the lever takes the
  node's stock, lead time and `repairs` as its defaults, and a node's
  copies draw on its shelf. What a shelf is not simulated for (a unit
  replaced on condition, renewed early in a maintenance group or at a
  shutdown, tested with repair crews; in a sub-system, tasks, tests or
  repair crews; a shelf two levels down) is refused when the diagram is
  built. Saved and loaded with the diagram. No seeded result changes.

- An upgraded component (a spec's `"upgrade"`) may be under age
  replacement (`"preventive"` with `"policy": "age"`) or tested for
  hidden failures (`"inspection"`), which were refused. Under age
  replacement the unit up at the upgrade is replaced as at its age (at
  its cost and in its time, beside the capital cost) and every unit put
  in from then has the new life, its age counted from when it was put
  in; with tests, the unit in service, working or failed unseen, is
  replaced in no time, and the new unit is tested on the same calendar.
  Over a horizon (`point_availability`, `expected_events`,
  `expected_cost`, `expected_npv`) the old life's curve is followed to
  the upgrade and the new life's from the states the unit may be in
  then (up and replaced, or still in a repair or replacement, which ends
  with the new life), for tests and repairs in no time that find every
  failure; tests that take time or miss failures are simulated. The
  Python loop simulates them (the compiled engine leaves an upgrade to
  it, naming it). Checked against a memoryless unit's chain and a tested
  unit's closed form, against age replacement alone for an upgrade to
  the same life, and against 20,000 simulations from new and from
  states (UC-72 of the maintenance README). No seeded result changes.
- The upgrade's `"replace_in_service"` (and `Upgrade(replace_in_service=)`
  in a `UnitPlan`): True by default (the unit in service at the upgrade
  is replaced then); False keeps it in service until its next failure or
  due replacement (its age, its block time, or a test that finds it
  failed), and the unit put in then has the new life. Simulated, with
  any task an upgrade takes; its values over a horizon refuse, naming
  the simulation. Saved by `rbd_to_dict`.
- A `Shocks` group in a `RepairableRBD` is worked out exactly for
  members with exponential lives, tested or repaired, which may have
  rates, repairs and tests of their own: the long run, importance,
  `pfd_breakdown`, the values over time (from new, from the members'
  states or from the long run), each member's own `node_availability`,
  `spares_demand` and `spares_stock`, and with repair crews through
  their chain. The groups' chains take each member's own rate, to which
  the shocks that fail it alone add, and the shocks that fail several
  members as shared causes at their own rates. Checked against the
  equivalent `BetaFactor` and `AlphaFactor` groups (equal to 1e-12),
  against a Markov chain written out by hand (1e-10 in the long run, 1e-9
  over time), against closed forms for a member's own availability, and
  against the simulation (within four standard errors). A member of
  another life still refuses its own values, saying what to simulate.
- The simulation of a `Shocks` group takes members maintained on a
  schedule, repaired imperfectly or in a maintenance group, which it
  refused: a strike fails a member before its own failure or task, and an
  imperfect repair takes its virtual age on by the time it ran (checked
  against each member's process simulated by hand, within four standard
  errors). It also takes a tested member started from a state, which it
  refused: a shock may have failed it, unseen, since its last test, which
  is drawn as for a group that splits the rate. These run in Python; the
  compiled engine hands a diagram with common-cause groups over, as
  before.
- The values a `Shocks` group refused are now worked out, so
  `availability()` and `cost()` take the exact values as their controls
  for exponential members, as they do for the other groups: such a run's
  estimate is the exact value where it was the plain simulation's. No
  other seeded result changes, and a strike's failures keep their
  order.

- A salvage by age in the simulated runs (`npv_distribution`,
  `compare_npv`, `best_switch_time`, a service's values) for the units
  it refused, whose age at the end is more than the time since they were
  put in. A unit that keeps a virtual age (Kijima repair, a fitted G1 or
  ARA process, a task that restores it partly) is worth `worth(virtual
  age)`; a unit with hidden failures is worth nothing if it has failed
  unseen at the end, and otherwise its worth at its age since it was put
  in, less the tests that took it off line; a standby group, a
  load-sharing group or a block of identical units is worth the sum of
  each unit up at its own age (a spare's the life it has used up
  waiting, at its dormancy); a nested diagram's components are each
  credited by their own salvage (a number or by age, recursively, from
  the nested diagram's own runs), where their salvage was refused (their
  escalation and retirement still are); and a life on a duty plan that
  changes is worth `worth(operating age)`. Only a unit repaired by a
  fitted ARI process, which keeps no virtual age, is still refused.
  Checked run by run against each age worked out by hand from the run's
  histories, and against closed forms (Exponential units tested once in
  the window, a cold and a warm standby pair, identical units, nested
  units, a duty plan). numba's loop gives a tested unit's age and a duty
  plan's operating age from its histories, to the bit of the Python
  loop's; a group's units are the Python loop's alone (`"auto"` runs
  Python, `engine="numba"` refuses with the reason). No result changes
  where a salvage by age was taken before.
- A salvage by age in the simulated runs (`expected_npv` and the other
  priced runs) takes the compiled engine (numba): each unit's age at the
  end is worked out from the run's histories (its last change up, or its
  last task in zero time), where `engine="numba"` refused and `"auto"`
  ran Python. Checked to the bit against the Python loop's own ages, on
  plain units, an age task in no time, a block task that takes time and
  repair crews. Results are unchanged, the engines agreeing to the bit.
- The long-run `spares_stock` finds the stock with the shelf in the runs
  where its approximation errs: each unit's demand in a lead time one or
  more on average, lives not at a constant rate (wear-out), and
  stock-outs common at the margin (one spare fewer out of stock a tenth
  of the time or more). 200 runs of about 500 demands each, seeded by 1
  by default (`mc_samples=`, `seed=` now go to the long run for this).
  `SparesStock` gains `method` (`"exact"`, `"approximate"` or
  `"simulated"`), `reason` and `simulated` (the values at each stock
  tried). Weibull(1000, 3) with a 3,000 h lead time at an 85% fill rate
  now holds 4 (0.881; long runs of the shelf 0.880), where the
  approximation held 5 (0.824 at 4).

- Long-run values of a cold standby pair whose lives and repairs are not
  exponential (Weibull wear-out, say), which only a simulation gave: two
  units, one needed, a cold spare that switches in surely, one repair at
  a time. The pair regenerates whenever a unit fails with the other
  ready, so its availability, failure frequency and repairs follow from
  one cycle, `max(X, R)` long and down `(R - X)+`, by quadrature (to
  about 1e-10): `mean_availability`, `mean_unavailability`, the
  frequencies and the cost rate take it, inside larger diagrams too.
  Checked: exponential units equal the Markov chain with one crew to
  1e-9 (Weibull of shape 1 too); exponential repairs against the
  memoryless closed form; Weibull(1000, 2.5) lives and Weibull(300, 1.5)
  repairs 0.988301 against 0.988336 simulated (400 runs of 1e6 h, +0.4
  SE). Warm spares, failing switches, more units, parallel repairs and
  values over time stay simulated.
- `spares_demand(method="simulate")` counts a sub-system's components
  too, each as `(node, component)` from the sub-system's own runs on the
  same seed, where it refused (still refused where a shutdown stands the
  sub-system still or a group renews it); and `spares_demand` takes a
  part pooling spares across levels (`(node, component)` members), its
  count the sum of the independent demands. Checked: the simulated
  counts against the exact ones within 1.3 SE; a top-level unit and a
  sub-system's at constant rates pooled are Poisson(6) over 4,000 h to
  3e-7, simulated mean 5.93 (-1.8 SE).

- `spares_stock(method="simulate")` takes a sub-system's components, each
  on a shelf of its own keyed `(node, component)` in the sub-system's
  own loop (a shelf across levels is refused), and a fleet (`fleet=`):
  its systems draw on one shelf, run as one diagram of their components
  (refused where crews, groups, shutdowns or sub-systems would couple
  them). Checked: a sub-system's unit with no stock is up `1 / (1 + λL)`
  in the long run, and a fleet of two with nothing arriving in the
  horizon holds the Poisson(4) stock, 8 for 95%.
- `least_spend_for_downtime` takes two more levers: an upgrade at a
  later time (an `upgrades` offer with `"at": t`, the spec's own upgrade
  then) and `units={node: {"price":, "max":}}`, one unit more inside a
  standby, load-sharing or identical group a step. `DowntimeDesign.units`
  gives the units added. Checked: the upgrade's design is the spec's
  upgrade run for run, its mean downtime 211.4 h simulated against 211.1
  h exact (the old pump's to the upgrade, the better one's after, +0.1
  SE); a 1-of-1 identical group given a unit is the 1-of-2 group run for
  run, down 72.7 h a year against 8760 / 121 = 72.4 h (+0.4 SE).
- The simulated shelf of spares (`spares_stock(method="simulate")`, the
  `spares` lever of `least_spend_for_downtime`) takes repair crews,
  preventive tasks and tests of hidden failures, which it refused. A
  repair waiting for its spare queues for a crew only once the spare is
  in (no crew is held meanwhile); a task that replaces the unit takes a
  spare and, with the shelf empty, is put off until one is in, the unit
  running on (a failure first takes the task's spare); a test that finds
  a failure takes one, the repair starting once the test is over and the
  spare is in. Checked against closed forms: age replacement put off
  (0.7954 simulated, 0.7941 exact, +1.8 SE), a test's repair waiting
  (0.7683 against 0.7673, +1.4 SE), and a crew's job after its spare
  (q exactly as with no crews; p against its renewal value). Still
  refused: replacement on condition, maintenance groups, early renewals
  at shutdowns, a sub-system's components and, with crews, tested units
  and units a shutdown pauses. No result without a shelf changes.

- A service whose effect is a covariate of the time since it, a ramp:
  `schedule.Condition(life, since_service=True, fresh=, rate=, since=)`,
  `fresh + rate × (t - s)` from the last service `s`. A block's
  `"covariates"` also takes a surpyval `CovariatePath`, or the ramp's
  `SinceService`. Each life is drawn along the path by surpyval's own
  cumulative hazard (`Hf_tvc`), with no steps. Checked against the
  closed form of a constant-baseline PH life through `task_value`, and
  against `sf_tvc` for a Weibull PH life of shape 2. A ramp saves to
  JSON; a path given as a function pickles only.
- The compiled engine (numba) runs a diagram on a duty plan that changes
  over time, which it handed to the Python loop: `D` and `D⁻¹` at every
  draw (each life, an age or block task and the tests counted in
  operating time, a standby group's units), to the bit of the Python
  loop's results. A unit that keeps a virtual age on such a plan (and
  a covariate schedule) stays in Python.
- Standby groups on a duty plan that changes over time, which were
  refused: each unit's life is in operating time and is used up on the
  plan's clock `D`, at its pace while the unit operates and at its
  `dormancy_factor` of it while it waits (a warm spare ages at its share
  of the duty, a cold one not at all); repairs take calendar time.
- Spares and the first failure across a repairable sub-system (a nested
  `RepairableRBD`), which were refused. `spares_demand` and
  `spares_stock` with no `nodes` count each of a sub-system's components
  as `(node, component)`, exactly through its own models (the same as the
  system drawn flat); by simulation, and for a part across levels, they
  are refused with the reason. `first_failure_sf` and
  `mean_time_to_first_failure` draw a sub-system into the diagram in its
  place, where nothing couples it (repair crews that jobs wait for,
  common-cause, maintenance or shutdown groups, a state given for it).
  `analysis_routes` says so. No other result changes.
- A repair by a fitted process's own rule (G1, ARA, ARI) on a duty plan
  that changes over time, which was refused: each next failure is the
  process's quantile in operating time, given its state, run on through
  the plan (its uniform from the unit's failure stream there).
- Replacement on condition (a threshold on the chance of failing before
  the next inspection) on a duty plan that changes over time, which was
  refused: the threshold judges the risk through the operating time to
  the next inspection, `1 - R(a + D(next) - D(now)) / R(a)`, the age `a`
  in operating time, so nothing is replaced while the plan runs nothing.
  Inspected in operating time and done in zero time, the unit is exact
  through its plan. The level form (a measured degradation) is still
  refused there.
- `events_by_period` on a duty plan that changes over time, which counts
  each period's events in the simulations' histories, now takes tasks in
  zero time (counted in calendar time), tests of hidden failures and a
  site's shutdowns (each was refused): both engines record each
  component's events as the loop counts them, those that change no
  state included, so `node_preventive`, `node_inspections` and
  `node_corrective` (a hidden failure's at the test that finds it) are
  counted, and `shutdowns` is the shuts' starts (exact). A shut's hold is
  no longer counted as a preventive task there. No other result changes,
  and no seeded result.
- A shelf of spares in the simulation, and two ways to ask how many to
  hold. `spares_stock(lead_time, method="simulate", horizon=,
  no_stockout=)` runs each component's (or part's) shelf: a stock
  reordered one for one, each order arriving the lead time later, and a
  repair that finds the shelf empty waiting for a spare (the unit down
  meanwhile). It returns `SimulatedSparesStock`, the fewest spares whose
  chance of no stock-out over the horizon has its lower confidence bound
  (Clopper-Pearson, `confidence=0.95`) at the target, with the fill rate
  and time out of stock (also targets) and every stock tried.
  `least_spend_for_downtime(spares={node: {"price":, "lead_time":,
  "max":, "stock":}})` adds spares to a node's shelf as a lever, at a
  holding price each, every design run with the shelf; `DowntimeDesign`
  has `spares`. A replacement takes a spare; a failure repaired
  imperfectly takes one only with `repairs=True`. The shelf is the Python
  loop's: the compiled engine refuses it; repair crews, preventive
  tasks, tests of hidden failures, maintenance groups and a
  sub-system's components are refused with the reason. No existing
  number changes: a run without a shelf is as before.
- The simulated runs (`npv_distribution`, `compare_npv`,
  `best_switch_time`, a service's `task_value`) take a unit's own salvage
  by age: each run credits `worth(age)` of the unit in service at its end
  if it is up, the age recorded by the Python loop (such a run runs in
  it; `engine="numba"` is refused). A unit whose age is no one number
  (a virtual age, hidden failures, a group, a nested diagram, a duty
  plan that changes) is refused.
- `expected_npv(retire_at={node: t}, retired="failed"|"junction")`
  retires one unit inside a diagram of several (a unit's own
  `retire_at` in such a diagram does too, where it was refused): from
  `t` the unit is held failed (the default) or as a junction, its own
  costs stop, the system's go on, and its salvage is credited at `t`.
  `ExpectedNPV.retired_units` says which. A unit tied to the others
  (shared crews, a maintenance group, a common cause, a shutdown) is
  refused, as are the simulated runs and `plan_vs_actual`.
- A life counted in a unit of use (km, miles, cycles, starts) on a
  diagram: `CalendarContext(usage, duty={node: plan}, use={node: "km"})`
  gives the block a duty that is that use's rate per unit of the
  diagram's clock (400 km a day), read from the plan's meter
  (`UsageForecast.schedule(unit, use=)`; a `DutySchedule` has `use`).
  `events_by_period` and `task_value` with `Services` take it; a task in
  operating time is counted in that use; the notes name the meter read.
- `task_value` with `Services(plan, effect=Restoration(...))` values a
  restoring service on a duty plan that changes over time (weekday
  shifts), its virtual age counted in operating time; it was refused.
- One saved sub-system (a `RepairableRBD`) can be given for several nodes
  of a diagram: each node after the first gets its own copy, built from
  the same arguments and models, so the diagram is the one with the
  copies given (it was refused, asking for `copy.deepcopy`).
- On a duty plan that changes over time (a block's `"duty"` as a
  `DutySchedule`, or a `CalendarContext`'s plan), the simulation now
  takes a virtual age (a Kijima repair or a restoring task), tests
  counted in operating time, a start from a state (an age, a virtual
  age, the time since its last task or test, or down) and a maintenance
  group's opportunity age, each counted in operating time. A unit whose
  repairs and tasks take no time stays exact through its plan, from a
  state too (minimal repair: `H(D(t))`). Still refused there:
  replacement on condition by a measured level.
- `OnRule(rule, at=)`: a unit plan's task on a recurrence rule's dates (a
  `"preventive"` spec's `"rule"` and `"at"`). Its dates are the
  calendar's: `CalendarContext.diagram` now also takes a diagram's edges
  and components (and options) to build it on the calendar, putting each
  rule task at `rule_times(rule, at)`, and a `UnitPlan`'s analyses do so
  with `calendar=` (and `events_by_period` with a `CalendarContext`). A
  diagram given a rule task without a calendar refuses, saying so. A
  saved plan keeps its rule.
- `least_spend_for_downtime` takes two more levers: `crews={"price":,
  "max":}` (repair crews more than the diagram's `repair_crews`, each at
  its price and its salary at the `crew_cost_rate`) and `call_out=` (a
  call-out contract, or a list to try in order, priced by its expected
  fees and time engaged). Each `DowntimeDesign` gives its `crews` and
  `call_out`. A group of units (standby, load-sharing, identical) is one
  node to the levers: a copy is a second group in parallel.
- `least_spend_for_downtime(inspections={node: [intervals]})`: a unit's
  test interval as a lever, through the candidates given, at its tests'
  expected cost. Each `DowntimeDesign` gives its `inspections`. A
  lever's option a diagram cannot take (a test interval under its
  offset) is refused before the search, naming the lever.
- `least_spend_for_downtime(upgrades={node: offer or [offers]})`: a
  better life for a node's units from the start, each offer
  `{"reliability":, "cost":}` at its price per unit (the node's copies
  are upgraded units too, and pay it). Each `DowntimeDesign` gives its
  `upgrades` (the offer taken, from 1). A node with its own `"upgrade"`
  is refused.
- `least_spend_for_downtime(uncertainty=, n_draws=100)`: the fitted
  models' uncertainty, as `expected_npv_uncertainty` draws it. Each
  design is run over the same draws, its runs shared among them and
  pooled (the predictive distribution), and
  `DowntimeRiskResult.uncertainty` says what was drawn and held, and
  that the bound is then approximate.
- Load-sharing groups on a `RepairableRBD`: a component spec's
  `"load_sharing"` (`"units"`, `"k"`, `"load"`), with an
  accelerated-failure-time `"reliability"`, makes the node a group of
  identical units that share a load, each repaired on its own. While `s`
  units work, each ages at its life's `phi(load / s)`; when a failed unit
  is repaired, the load is shared again. With an exponential baseline and
  repairs the long-run values are exact (a birth-death Markov chain) and
  the values over time numerical; otherwise the group is simulated, in
  Python. See the guide's "Load-sharing groups".
- Blocks of identical units on a `RepairableRBD`: a spec's `"identical"`
  (`"units"`, `"k"`) makes the node `units` independent units, each
  repaired on its own, up while `k` of them are (series with `k` equal to
  `units`, parallel with 1), as one node. Exact from its chain with
  exponential lives and repairs; otherwise simulated, with the units drawn
  out as its exact twin. See the guide's "Blocks of identical units".
- `UnitPlan` takes `load_sharing` and `identical`, as the spec keys.
- UC-70 of the schedule README: replacing a part at planned stops on
  dates only if it is older than a threshold, by month, each part from
  its own age, from what is there (`shutdown_spec`, a
  `{"shutdown", "older_than"}` task and `events_by_period(state=)`),
  with its checks.
- Forecasts through a duty in a unit of use (UC-69 of the schedule
  README): a life in km, miles, cycles, starts or any meter of the duty
  plan's own is read from the plan's meter of it, in
  `UsageForecast.model_time` and `moment` (`unit="km"`), the new
  `UsageForecast.reading(unit)`, `failures_by_period` and `task_value`
  (`Replaces`, `Finds`). km and miles convert; a unit of another kind is
  refused, saying which meters the plan has. A model labelled `"km"` is
  no longer refused by `failures_by_period`.
- `value_plan` takes a `"task_value"` analysis: a service's value on
  dates (`task_value` with `Services(plan, effect=)`) from one JSON
  document, with the task, the usage forecast (its start, end and duty
  plan) and the effect as plain data: none (the default, exact), a
  Kijima `"restoration"` or a fitted `"condition"`. The diagram is the
  unit's plan, needed only with an effect, and a seed is drawn and
  written into the request for a stated effect. `npv_schema()` gives the
  new inputs, and a request's `"diagram"` is no longer required for
  this analysis. No other analysis's numbers change.
- Exact values over time on a duty plan that changes over time. A unit
  whose repairs take no time, and whose preventive task (if any) is
  counted in operating time and takes no time, is its operating-time
  process seen through the plan: `expected_events(_by_window)`,
  `expected_cost` (with `discount_rate`), `point_availability`,
  `cost_by_window`'s means, `cost`'s and `availability`'s default exact
  means, and `schedule.events_by_period` now work it out exactly rather
  than refusing or simulating it. Units whose repairs or tasks take
  time, or whose task is counted in calendar time, are simulated as
  before.

### Changed

- Spares over bases and a depot on a diagram with redundancy
  (`spares_front`, `spares_allocation`): a part's components that the
  system can do without are taken together, where each place was empty
  on its own with chance `EBO / P` (`P` the base's places of the part).
  A base's `B` backorders are holes in places drawn evenly, so a set of
  `j` such places is empty with chance `E[B (B - 1) ... (B - j + 1)] /
  (P (P - 1) ... (P - j + 1))`: a pair is missing both with `E[B (B -
  1)] / (P (P - 1))`, not `(EBO / P)^2`, which understated it by 14 to
  15% in the case checked (0.0256 for 0.0299 and 0.0328 for 0.0385; a
  seeded simulation gives 0.0295, standard error 0.0012, and 0.0361,
  0.0016). On the guide's fleet with two pumps to a system the
  availability with nothing held is 0.6973, not 0.6996, and the stock
  for 95% (the same stock, 210,000) gives 0.9511, not 0.9544; a front
  can take a step more to a target (24 points to 99%, not 23, ending at
  348,000, not 336,000). Checked against every placing of a base's holes
  counted, for k-out-of-n stages, two parts on a diagram that is not
  series-parallel and components of several places (within 1e-12), and
  the pair against the form above to 1e-12 of it. Up to 16 such places
  of a part in a system (an availability within 1e-9); a part with more
  is refused, naming its components as parts of their own. Unchanged,
  to the last bit: a series system, a component the system needs, a
  part of one component, and a part given by its `"demand_rate"` that
  the diagram does not draw.

- A directed `Network`'s exact values come from its decision diagram
  rather than from its listed paths, so they differ in the last digits
  (by up to 1e-15 in the tests' networks). `repyability.network.METHOD =
  "paths"` gives the old ones. Its simulated lifetimes are unchanged.
- `FaultTree.to_open_psa` writes a beta-factor group's factor at the
  level of the whole group (the number of members), not at 2, as SCRAM
  requires for a group of three or more; the reader takes either.

- `FaultTree.to_open_psa` keeps the name of a common-cause group's member
  that it makes an identifier, as an attribute of the group
  (`label-<identifier>`), as the format gives a member no label of its
  own; `from_open_psa` reads it back.

- The refusals of a shelf of spares (`spares_stock(method="simulate")`,
  the `spares` lever, and now a component's `"spares"`) say what to do as
  well as why: replace the unit at an age or on a block rather than on
  condition, take it out of its maintenance group or a shutdown's
  renewals, give the diagram (or a sub-system) no repair crews, or give
  the node no shelf.
- Long-run spares stocks for wear-out lives with long lead times and
  common stock-outs change (see Added): the stock can fall by one or
  more, and its fill rate and stock-out probability are the shelf's in
  the runs. The guide's block-replaced pumps keep 52, at 0.9618 (was
  0.9596), and with repairs that take time at 0.9684 (was 0.9667).
- surpyval 0.31 is the minimum (was 0.29): 0.30 for `qf_tvc` (below),
  and 0.31, the release 0.21 is built and tested against. Drawing a
  joint unit's parameters (`"fit"` on a `JointNode`) needs 0.32.
  RePyability used none of the names 0.30 removed. Seeded results of
  replacement on condition by level on a Wiener process can move in
  their last digits, by surpyval 0.30's quicker level given survival
  (within 1e-13 of each level), and such a run is faster for it
  (`test_level_replacement.py` takes 170 s, from 376 s on 0.29).
- Tested against surpyval 0.31, which leaves the minimum at 0.30:
  RePyability takes nothing from 0.31 (none of the surpyval workarounds
  can go on it) and used none of the names it removed. A recurrent
  model's simulations now hand back a `SurpyvalData`, which
  `expected_time_to_nth_failure` reads as it read 0.30's
  `EventHistoryData`, to the same values. Seeded results do not change.
- A life along a covariate path (a ramp of the time since service, or
  any `CovariatePath`) is drawn by surpyval 0.30's `qf_tvc` from the
  unit's age, where 0.20 took Newton's steps on `Hf_tvc` from the start
  (5.7 ms a draw on a Weibull PH ramp). Each life is checked against
  `Hf_tvc` (one call for all the draws of a path) and taken on by
  Newton's steps where it is not within `PATH_RTOL` (1e-10 of the
  cumulative hazard): `qf_tvc` is good to about 4e-10 there, and some
  4% of draws miss 1e-10 (reported as SurPyval #1509). A draw in a
  simulation, one at a time, takes about 3.5 ms (on a loaded machine;
  an interim grid of 512 ages on dev took 3.3 to 4.2 ms there, and the
  ramp's tests 40 s, now 38 s). The draws of one path go in one call,
  `PathLife.lives_left`: 300 take 0.4 to 0.6 ms each. Seeded results
  along a path move in their last digits: each life within 1e-10 of its
  target, as before, and within 8.4e-11 of the grid's draw (median
  3.8e-12).
- Seeded results on a duty plan that changes over time move: a unit
  that keeps no virtual age now draws each life in operating time from
  its stream (its model's draws, as both engines read them), where it
  inverted a uniform one draw at a time. The same lives in distribution;
  no expected value changes.
- RePyability's own copies of four things surpyval 0.29 (the minimum)
  now does are gone, and surpyval's are used:
  - a mixture's life left at a virtual age (imperfect repair, partial
    restoration, a unit started part-worn) is surpyval's
    `conditional_gaps`, now imported from `surpyval.recurrent`;
  - the level found at an inspection under replacement on condition by
    level is surpyval's level given survival
    (`level_at(..., given_survival=True)`), drawn by its quantile
    function from the same uniform;
  - a duty cycle puts a life on the calendar by the model's own
    `rescale_time` only (a model that cannot rescale its time is refused,
    with surpyval's reason);
  - `uncertainty="fit"` on a regression, a degradation or
    repairable-unit process or a mixture draws each parameter within
    surpyval's `parameter_bounds` (a renewal process's restoration factor
    still in [0, 1]), rather than ranges found by probing `with_params`.

  Intentional number changes, all in the last digits of seeded
  simulations: a mixture's life given an age moves by at most about
  1.5e-15 of `age + x` (both draws are within 2e-15 of a 50-digit
  root); a Wiener process's level given survival by at most about 1e-12
  relative, a gamma process's by about 7e-16. The parameter ranges are
  unchanged for every kind the tests draw. A simulation with replacement
  on condition by level on a Wiener process takes about three times as
  long (surpyval's quantile is a vectorised bisection, about 0.9 ms a
  draw).
- `schedule.events_by_period` on a duty plan that changes, for units
  whose repairs and tasks take no time: the events and the cost's means
  were the means of 1,000 simulations (by default), and are now exact,
  so its numbers move within the old simulations' error (they agree with
  `failures_by_period` through the same plan to 1e-6). `cost()` and
  `availability()` on such a diagram now take the exact means by default
  (`control_variate=False` for the simulations' own).

- **A nested `RepairableRBD`'s costs are counted in the diagram it is a
  node of** (they were left out, with a warning, which is gone). Its
  repairs, tasks, tests, its components' and its own downtime costs, its
  crews' salaries and call-outs, set-ups and capital go into the outer
  diagram's `expected_cost_rate`, `total_cost`, `expected_cost`
  (discounted too), `cost`, `availability().cost`, `expected_npv`,
  `npv_distribution`, `compare_npv` and `plan_vs_actual`, by category,
  each labelled with where it falls: `(node, component)` for a
  component inside it (the path, deeper), and the node's name for what
  the nested diagram pays itself. Its `downtime_cost_rate` is counted as
  the outer diagram's `component_downtime` (its node down). Its
  `acquisition_cost` is the node's purchase price in `acquisition_cost`,
  `total_cost` and the NPVs (not a node the redundancy allocations give
  copies to). `has_costs` is true when a nested diagram carries costs.
  Exact values add the nested diagram's own expected costs; a
  simulation adds, simulation by simulation, those of a run of the
  nested diagram alone, under the random streams of its place in the
  outer diagram, which draws exactly what it draws inside the outer run,
  so both engines agree to the bit and the compiled engine is unchanged.
  A nested node held working costs nothing, held broken its own downtime
  cost throughout. Refused, with the reason: a nested diagram with a
  downtime cost in a shutdown's scope, a simulation of one whose draws
  are not all streamed, and a valuation of one whose units carry their
  own salvage, escalation or retirement. See the costs guide's "A
  subsystem's costs".

  **Intentional number change**: every cost of a diagram with a nested
  diagram that carries costs goes up by the nested diagram's (nothing
  changes for any other diagram). For the guide's example, a pump pair
  (repairs at 200, its own downtime at 50) nested in a station, the
  station's `expected_cost_rate` goes from 56.0235 to 92.8004. Seeded,
  a crewed pump pair (repairs at 7) nested in series with a unit
  (`availability(600.0, mc_samples=150, seed=5)`): the mean cost goes
  from 120.394 to 175.601, its repairs from 7.087 to 62.294. Seeded
  results of diagrams with no nested costs are unchanged
  (`seeded_event_loop.json` is as it was). A conditional run's modules
  now carry their nested diagrams' costs, and a module shard's partial
  their labels.
- **Events at one instant are taken in a stated order** in a
  `RepairableRBD` simulation, on both engines: failures, then planned
  stops, then restorations; within each, a shared common cause or a
  shutdown before the nodes, and the nodes in the diagram's order. Until
  now the order of ties came from the shape of the event queue's heap. The
  repair crews' Markov chain now takes common-cause strikes of any number
  of members (three or more were refused), and queues a strike's members
  in the diagram's order rather than the order the group names them in.
  See the simulation guide's "Events at one instant". This changes
  results only where events tie:
  - the exact long-run and over-time values with repair crews and a
    common-cause group that names its members in another order than the
    diagram's (a group `["b", "a"]` on a diagram whose components are `a`
    then `b` is now repaired `a` first, as `["a", "b"]` is);
  - seeded simulations with ties. On the test catalogue's diagrams, three
    seeded results changed and none other: the restoration criticality
    index of a system with tested `Shocks` (1.4008 to 1.4224 over 150
    simulations) and of a shutdown of the line with its tasks (1.0086 to
    1.0220), where tests or tasks end at one instant, and a cost total in
    its last bit (2927.857805877194 to 2927.8578058771946). Every count,
    up time and availability was unchanged.
- `engines.API` is now 4: an engine from another package must take ties
  in the same order to give the same results as the built-in engines.

### Fixed

- A phased mission whose block's life is one surpyval equivalent-scale
  model at a usage rate that changes by phase (`model.at_usage(r)` as a
  phase's `BlockSetting(model=...)`) carries the age the block has worn
  on the combined clock into the next phase: its age on the first clock
  is rescaled by `(1 + k r1) / (1 + k r2)`. It kept the age in hours,
  with the hazard left to spend, which reads the wear at the old rate as
  if it had been at the new one. For a pump whose starts each wear it
  like 20 hours, run at 0.25 starts an hour for 336 hours then at 1/12
  for 1,824, the chance two pumps (both needed, then either) and a
  controller come through is 0.5918, not 0.6204. Numbers change for
  such missions only.

- A diagram with a tested component can be sent to worker processes
  (`n_jobs`) again after an analysis has worked out its tested units:
  what a diagram keeps between analyses held functions and weak
  references that do not pickle, and the run was refused. A diagram's
  kept values now start empty when it is pickled or deep-copied, and
  are worked out again when wanted.
- An undirected `Network` whose decision diagram's states take more
  than one 64-bit word (a frontier of about 13 nodes or more) merges its
  equal states, which it did not: such a network kept every state
  apart and passed `MAX_STATES` (or took long) where its diagram is
  small. The values are unchanged, bit for bit.
- `FaultTree.failure_frequency(t)` and `Network.failure_frequency(t)`
  with repaired events gave NaN at `t = 0` where an event whose density
  starts infinite (a Weibull life of shape below 1) was not critical
  (a mixed bridge's, for one): its infinite intensity met an importance
  of 0. The frequency at 0 is now the initial failure intensity, each
  event at its life's density at 0 where it is critical and nothing
  where it is not; a repaired event's intensity at 0 is its life's
  density exactly, where the differences on its curve gave about it
  (-5.6e-8 for a Weibull of shape 1.5, 1.55 for one of shape 0.8).
- `first_failure_sf` and `mean_time_to_first_failure` with lives or
  repairs followed as phases refused small redundant diagrams the guide
  works out (`NotSettled`): the pair of Weibull lives and lognormal
  repairs in the guide, at 300, 1000 and 2000 hours, needed a grid finer
  than its steps were allowed to follow to 2000 hours. Each time is now
  taken to finer grids only until its own value settles, with the chain
  followed only to the times still unsettled (a short time settles on
  finer grids than a long one, and those are cheap), and the work a chain
  may take is 1e10 steps-times-transitions, up from 3e9. The guide's pair
  now gives 0.99927, 0.98477 and 0.95649 in about ten seconds. A time
  asked beside others now gets the value it gets asked alone, which can
  move a value that settled before by less than `rtol`.
- The values over a horizon of an upgraded component with tests in no
  time took its curve from the upgrade on to settle to a constant once
  it had settled, where a tested unit's repeats every test interval: a
  memoryless unit's integrals past that point were wrong (0.954 for
  0.936 mission availability over 1,000 hours of a unit failing at
  1/200 an hour, then 1/800, tested every 50). They now follow the
  repeating curve; a life whose curve had not settled by the horizon is
  unchanged.

- A surpyval model with a hazard ratio (`hr=`) draws its lifetimes with
  it in a `NonRepairableRBD`'s and a `PhasedMission`'s simulations
  (`random`, `method="simulate"`): the batched draws took the
  distribution's quantile function, without the ratio, so the simulated
  lives were those of the model at `hr=1` (a Weibull `[100, 2]` at
  `hr=0.3` drew a mean life of 88.6, not 161.8). Seeded results change
  for such models only.
- A `RepairableRBD` with a test or task whose `"duration"` is a number
  saves and loads (`to_dict`): it was refused as a model it could not
  save. The number is saved as it is.

- **A tested component with an inspection `"offset"`, started from a
  state with no `since_scheduled`, is on its calendar as from new in
  the exact methods too**: first tested at the offset and every
  interval after it, known up at 0, as the simulation has always taken
  it. The exact methods (`point_availability`, `mission_availability`,
  `expected_failures`, `expected_events`, `expected_cost` and the
  others) put its tests at multiples of the interval and dropped the
  offset, for each kind of tested component (instant tests and repairs
  of an exponential life, of any life, and tests or repairs that take
  time); a stationary state with no `since_scheduled` is placed the
  same way. A unit whose tests or repairs take time, new and given
  `since_scheduled=0` (tested at 0), is now tested after an interval,
  as the simulation has it, rather than at the offset.
  **Changed numbers:** an exponential life of mean 300, tested every 50
  from an offset of 20 and repaired in no time, from
  `NodeState(age=100)`: `mission_availability(1000)` 0.92111 → 0.92295
  (by hand: 20 before the first test, 19 whole intervals and 30; the
  simulation of 20,000 histories gives 0.92314); the same with a
  Weibull(300, 2) life, 0.91523 → 0.91687, and with fixed 3-long
  repairs, 0.91372 → 0.91538; the unit with 3-long repairs from
  `NodeState(age=0, since_scheduled=0)`, 0.91538 → 0.91372. Seeded
  simulations do not change.
- **The long-run `spares_stock` takes in that a unit waiting for a spare
  makes no demand.** It took the demand as going on while a repair
  waited, which overstated the risk where stock-outs are common. A
  stock's fill rate, time out of stock and the stock for a target are
  now a finite source's (a machine-repairman model): the units drawing
  on the shelf (the fleet times a part's components) less those waiting.
  Exact for units with one constant failure rate replaced in no time and
  on no schedule (`SparesStock.exact`); an approximation otherwise, said
  so in the result and documented (within the shelf simulation's error
  for lead times short of a life, and on the side of holding more where
  stock-outs are common, by much for wear-out lives with a lead time of
  several lives: check those with `method="simulate"`). New:
  `SparesStock.sources`, `exact` and `on_order_for(stock)`; `on_order`
  and `on_order_at_demand` are as before, the demand as if it went on.
  Intentional number changes, every long-run stock value: one spare for
  a unit failing at 0.001 an hour, replaced in no time, with a 300-hour
  lead time, fill rate 0.7408 → 0.7692 (`1 / 1.3`, the simulated shelf's
  0.7689), time out of stock 0.2592 → 0.2565; with a 3,000-hour lead time
  and three spares 0.4232 → 0.6538; the spares guide's fleet of 20, the
  pumps' fill rate 0.9724 → 0.9737 (28 held), the seals' stock 17 → 16,
  the pooled seals' fill rate 0.9704 → 0.9714 (17 held). A Poisson
  unit's `on_order` is now the Poisson probabilities in closed form
  (it was the grid's, to 1e-6). Seeded and simulated results do not
  change.
- `task_value` with `Services` and an effect, on a duty plan of one
  share below 1 (a `Rate` of hours a day), took `age=` as calendar time
  rather than the operating age it is: the service's value now starts
  from the right age. On 12 h a day from 4,000 operating hours, a
  service as new is worth 2,939 (SE 94) against the replacement's exact
  2,890, where it gave 965.
- A parameter sensitivity or uncertainty no longer takes a regression
  model's parameters (its baseline's and its coefficients) as its
  distribution's: `model_parameters` gives None for one, as for any model
  it cannot rebuild, rather than a rebuild that fails.
- A tested unit with an exponential life, whose tests or repairs take
  time, fails at its rate while it is up, in a `RepairableRBD`'s long-run
  values and over time: between two points of its grid, its expected
  failures follow its exposure (the test's and the repair's CDFs exact at
  any time), where they were linear across the cell, and the long-run
  values are averaged at three Gauss points a cell, not two. A system's
  failures with another unit in the same repairs were off by the cell's
  width squared. Against the Markov chain of two or three voted channels
  (undetected failures at 2e-5 an hour, tested every 8,760 h, a repair of
  24 h on average after the test), the relative differences were:
  `system_failure_frequency` 5.2e-7 (1oo2), 4.6e-8 (2oo2) and 4.6e-7
  (2oo3), now 1.1e-9, 2.1e-10 and 1.0e-9; the undetected failures' part
  1.3e-6, 1.2e-7 and 1.2e-6, now the same 1.1e-9 at most;
  `mean_unavailability` 1.8e-8, 1.6e-9 and 1.3e-8, now 1.7e-9 at most.
  Over time, `expected_failures` past the first test was 5.2e-7 off and
  is now within 1e-9 of the long run, and the unit's own availability in
  a repair, 2.9e-7 off (1.7e-5 in the cell a test of a fixed time ends
  in), is within 1e-9. So these values of diagrams with such units move
  by up to about 1e-6 relative (`SafetyFunction.pfh` and `pfd_avg` among
  them: the guide's worn 2oo3 `pfh()` reads 7.9104e-06, where it read
  7.9105e-06); a unit with any other life is worked out as before.
  Seeded and simulated results do not change.
- A tested unit whose life is not exponential, with tests or repairs
  that take time, was read as lines across the cells of its grid, its
  new units put into service at the grid's points: its failures within a
  cell were off wherever a repair's or a test's CDF bends there, and for
  a life whose CDF rises as a power of the age below 1 (a Weibull's of
  shape below 1), at the grid's points too. Now:
  - new units' failures are the life's CDF against when they go into
    service, as a density linear across each cell that keeps the cell's
    probability and mean, with the CDF integrated over each cell of
    ages; over the first 32 cells from where they start going in, on a
    grid 64 times finer; and from a fixed time, at their exact age;
  - the units working at a test fail for each unit of the time they
    have been back from it, which is exact at any time;
  - between the grid's points the failures are a cubic through each of
    those parts, the long-run means are that curve's means and the
    long-run rate of failing its rate of change, where the failures were
    lines, the means a trapezoid rule's and the rate constant across a
    cell;
  - the long-run values are averaged on cells that close in on where
    new units start going into service.

  Two units tested together every 8,760 h, repaired in 24 h on average
  after a test (exponential), against the same written out as a series
  (relative; before, now):

  | Weibull life | `system_failure_frequency` | `mean_unavailability` |
  |---|---|---|
  | (50,000, 3) | 1.3e-10, under 1e-12 | 1.4e-10, 3.4e-12 |
  | (50,000, 1.5) | 6.9e-8, under 1e-12 | 7.5e-10, 4.2e-12 |
  | (50,000, 0.8) | 1.1e-6, 7.6e-11 | 3.3e-8, 9e-13 |
  | (20,000, 0.6) | 1.1e-4, 4.8e-9 | 8.4e-7, 2.2e-11 |

  One such unit's availability within its repair was 1.0e-6 off (shape
  0.8) and 3.2e-5 (0.6), now 2e-11 and 5e-10, and its rate of failing in
  the first cells after a test 8% and 56%, now 1e-6 and 4e-5. With
  tests or repairs of other kinds (Weibull(50,000, 0.8); against a grid
  eight times finer), the pair's `system_failure_frequency` was off by
  1.3e-3 with a test of 6 h (1.1e-3 for a shape of 1.5), by 2.8e-4 with
  a repair of a fixed 24 h, and by 1.5e-4 with a test of 6 h on average
  and a fixed repair; now by 1.8e-8, 5e-12 and 3.4e-8. So the values of
  diagrams with such units move by up to those sizes: about 1e-3
  relative in a redundant system's failure frequency where a test takes
  a fixed time, 1e-4 for a life of shape 0.6, 2e-6 in an unavailability
  (`SafetyFunction.pfh` and `pfd_avg` among them). An exponential
  unit's values move by about 1e-9 (its new units' failures and its
  means are worked out the same way; against the grid eight times finer
  it was 1.7e-9 off and is 4e-12). Seeded and simulated results do not
  change. Such a unit's values over time take 1.3 to 2.5 times as long.
  Left as they were: a test's time is still taken on the grid's points
  (about 1e-8, for any life), and so is the sum of a test's and a
  repair's times where both are spread (6e-5 in an unavailability, for
  any life).
- A component new at 0 (or up at any age) with an exponential life and an
  exponential (or instant) repair, and nothing else (no maintenance or
  tests, not down at 0 nor in its long-run state),
  has its values over time in closed form in a `RepairableRBD`, a
  `FaultTree` of repairable events and a repaired `Network`: its
  availability `1 - lambda / s (1 - exp(-s t))`, `s` the sum of its two
  rates, and its expected failures `lambda mu t / s + (lambda / s)^2 (1 -
  exp(-s t))`. `point_unavailability` already took the closed form;
  `point_availability`, `mission_availability`, `expected_failures`,
  `expected_events` and the rest came from the unit's renewal grid,
  whose step is sized by the typical life and the last time asked for,
  and which does not resolve a repair hundreds of times shorter within
  its first steps. For a failure rate of 0.002 and a repair rate of 0.5,
  asked at `[0.5, 3, 40, 1000]`: `point_availability(0.5)` was 1.1e-5
  off (0.99912634 for 0.99911485, and 6e-14 off asked alone),
  `mission_availability` 8.6e-6 and `expected_failures` up to 9.3e-8
  (3.6e-6 of a small count); all are now exact to rounding, the same
  whichever times are asked together, and `point_availability` is one
  less `point_unavailability`. Values over time of diagrams with such
  components move by up to those sizes (typically in the 7th digit);
  any other life, repair or state goes through the grid as before.
  Seeded and simulated results do not change.
- A component whose values over time come from its renewal grid (any
  life and repair but the exponential pair above: a Weibull life, a
  lognormal or fixed repair, a unit down at 0 or at an age, age
  replacement, an upgrade) is now followed from 0 on *early grids* too.
  The grid's step is sized by the life and the last time asked for, so
  a repair many times shorter started and ended within its first steps:
  the values there were off, and changed with which other times were
  asked. Each early grid has a quarter of the step of the one before,
  down to a step across which the curve is all but a line (to 1e-8, as
  repairs start and end, and as the life first bends: a Weibull's of
  shape below 1 has a density unbounded at 0), and is the curve up to
  its end. A fixed repair time, at which the curve bends, is put on the
  grid's points (with the replacement age, where both are whole
  multiples of one step). For a life of scale 500 and a repair of mean
  2, asked at 0.1 to 40 together with 1000, against one grid of 8,192
  steps an hour:

  | life / repair | `point_availability` | `expected_failures` | `mission_availability` (to 3, 40) |
  |---|---|---|---|
  | Weibull, shape 1.5 / exponential | 2.4e-6, now 2.7e-10 | 1.8e-8, 1.5e-9 | 3.3e-7, 1.5e-10 |
  | Weibull, shape 0.8 / exponential | 2.7e-4, now 6.5e-10 | 2.0e-7, 1.6e-8 | 3.4e-5, 2.5e-10 |
  | exponential / lognormal (0.5, 0.5) | 1.2e-5, now 3.2e-9 | 9.3e-8, 5.6e-9 | 5.9e-6, 1.4e-9 |
  | exponential / lognormal (0, 1.5) | 1.9e-5, now 5.2e-10 | 9.3e-8, 3.5e-10 | 5.2e-6, 3.5e-10 |
  | exponential / fixed 2 | 7.7e-5, now 5.7e-10 | 9.6e-8, 1.4e-10 | 7.0e-6, 9.8e-11 |
  | exponential pair, down at 0 | 2.6e-5, now 4.5e-9 | 1.1e-5, 2.5e-9 | 7.3e-6, 1.1e-9 |
  | Weibull 1.5 / exponential, aged 100 | 1.1e-5, now 1.2e-9 | 4.1e-8, 3.3e-9 | 4.4e-6, 3.7e-10 |

  The value at one time no longer depends on the other times asked (to
  the sizes in the table's "now"). The curve's last grid point, which
  held half of its renewals, is now as the others (a unit down at 0 was
  7.1e-7 off at the last time asked for). After an upgrade, what is
  left of a repair under way is read from its table by a monotone cubic
  (taken as linear, it was 2e-5 off, as much as the curve after the
  upgrade then was). Values over time of diagrams, fault trees and
  networks with such components move by up to the sizes above:
  typically in the 5th to 7th digit within the first repair times of
  the start (a `mission_availability` to 100 by 8.5e-6 for a diagram of
  90 such components; the networks guide's `expected_failures(10.0)`
  reads 0.0035740, where it read 0.0035738), and in the 9th after. Left
  as they were: the
  first steps after each replacement at a fixed age (about 1e-6, as
  the start was), and `expected_failures` far from the start (about
  1e-7: sums of times on the grid are spread a little wider than the
  times are). A curve takes about twice as long to work out. Seeded
  and simulated results do not change.

## [0.20] - 2026-11-22

Money over time and site shutdowns. Net present values are exact by
default, refused where they can't be and worked out to a `horizon=` on
request. They cover a unit's plan valued alone (`UnitPlan`), upgrades,
retirement and salvage, value schedules and escalation, and the spread
of a plan's value with contract payoffs. Schedule forecasts discount
each cost from when it is expected to fall. A site's `Opportunities`
are one record for its parts' policies and its diagram. The release
also adds repair crews that cost something, a call-out crew, shocks at
a rate of their own, and the best time to switch a whole diagram from
one way of running to another.

The minimum surpyval is 0.29. Some numbers change on purpose; each is
marked "intentional" under Changed. 0.20 deprecates a price on an
opportunity, the `Calendar` names and `method="auto"` sampling a long
calendar, all refused from 0.21. It removes nothing.

### Added

- Added: `allocate_redundancy` and `redundancy_front` take
  `start_probability` (a number, or a dict by node) for cold standby: a
  spare that fails to start is skipped, and the next one is tried, as a
  `StandbyModel`'s `start_probability` and a standby block's mean. Each
  cold design is scored as the `StandbyModel` it fits, so with two or
  more spares the reliability the search reports is the diagram's once
  the design is applied (with `switching_probability`, a failed switch
  ends the arrangement, which is lower). Giving both is refused.
- Added: `npv_distribution` and `compare_npv` take a unit's own
  `retire_at` and `salvage` (a `UnitPlan`'s, or a component spec's),
  which they refused: the runs end at the retirement, and each run is
  credited the salvage at the end, discounted as `expected_npv`
  discounts it (`NPVDistribution.salvage`, `undiscounted_salvage` and
  `retire_at`). A salvage by age of the unit in service, and one unit
  of several retiring, are still refused, saying what to give.
  Results without them are unchanged.
- Added: `best_switch_time`, `plan_vs_actual` and a service's
  `task_value` take a unit's own `retire_at` and `salvage` too, which
  they refused. `best_switch_time` scans switch times up to the
  retirement and credits every candidate's runs the salvage
  (`SimulatedSwitchTime.salvage`, `undiscounted_salvage`, `retire_at`);
  `plan_vs_actual` values the plan and the rest from today to the
  retirement, with the salvage there (by age, from the unit's state
  today), lists the salvage among what a log does not record, and
  refuses a `now` past the retirement; `task_value` runs each side to
  its plan's retirement, credits the salvage in the period it falls
  in, and does no service after it. Results without them are
  unchanged.
- Added: `RepairableRBD(shutdowns=)` takes the site's `Opportunities`
  in model time, so a site's shuts are one record for its parts'
  policies and its diagram: each `Opportunity` is a shutdown of its name
  (its period and offset or its dates, its duration, None taking no
  time, `takes_down` as the scope), with the new
  `Opportunity(idle_ageing=, opportunistic=)` and
  `Opportunities(shut_costs=)` (the site's own cost of each shut, not a
  part's price) for what only a diagram uses. The dict form stays as its
  shorthand: the record gives the diagram its dicts make, with the same
  values and seeded runs, and saves as them. Shuts on real dates go
  through `Opportunities.on_diagram`, and a `ShutdownPolicy` is refused,
  naming the record to give. Saved opportunities without the new options
  are read as before.
- Added: `RepairableRBD.least_spend_for_downtime(horizon, limit, ...)`
  and `UnitPlan.least_spend_for_downtime` (UC-68 of the maintenance
  README): the least spend that keeps a bad run's downtime (hours, or
  cost with `measure="cost"`) under a limit at `level` (95% by default),
  counting all system downtime or `downtime="unplanned"`. A design meets
  the limit when an upper confidence bound on the downtime's quantile
  (an order statistic, exact) or tail mean (`objective="cvar"`,
  normal) is under it. Levers: `redundancy` (copies at a price each) and
  `intervals` (a preventive interval's candidates), searched greedily on
  common random numbers, with no bound on spend unless `budget=`. The
  result has the frontier of spend against the bad run's downtime, each
  design's planned and unplanned downtime (mean and bad run, hours and
  cost), and, when the limit is not met, the floor that stopped the
  levers. The risk measures are in `repyability.value._risk`.
  `AvailabilityResult.unplanned_downtimes` gives each run's unplanned
  downtime, which both engines already worked out. No existing result
  changes.
- Added: `schedule.task_value` values a service (UC-67 of the schedule
  README) with `Services(plan, effect=)`. By default a service has no
  effect on the life: it is an accepted cost, and its value is minus its
  cost's present value, exactly, with the notes saying so. A benefit
  comes only from a stated effect: a `maintenance.Restoration` (a Kijima
  factor from 0, as new at 0 under Kijima II and no effect at 1; a
  virtual age; a fitted process) or a `schedule.Condition` (a regression
  life fitted with a serviced-or-overdue covariate, as a covariate
  schedule from the service's dates). With an effect, the plan's one-node
  diagram is simulated with the service on its dates and without it on
  the same random numbers, each run priced with the plan's prices by
  period; `TaskValue` gains `method`, `value_lower`, `value_upper`,
  `confidence`, `n_simulations` and `seed`. `task_value` takes
  `mc_samples=`, `seed=` and `confidence=`. No existing result changes.
- Added: a `RepairableRBD` takes `Shocks(rate, p, lethal_rate)` as a
  common-cause group's model, for members of any lives, which need not
  be alike. Shocks come at a rate of their own and each fails each
  member with probability `p`; a strike fails the members it names that
  are up, in the group's order, each then repaired on its own, and a
  tested member's failure waits for its test. The simulations run it (in
  Python; the compiled engine hands a diagram with groups over, as
  before), and every exact and numerical method refuses, naming the
  simulation, as do a member's own long-run availability
  (`node_availability`) and its exact spares (`spares_demand`,
  `spares_stock`), which its own life no longer gives;
  `spares_demand(method="simulate")` counts them. For exponential
  members a seeded run is the equivalent rate-split group's, strike for
  strike, as the shocks' causes take the shared causes' streams; no
  existing seeded result changes. Scheduled maintenance, imperfect
  repair or a maintenance group on a member, and a tested member started
  from a state, are refused by name. The group's `rate`, `p` and
  `lethal_rate` are levers (`ccf_rate`, `ccf_p`, `ccf_lethal_rate`).

- Added: a `NonRepairableRBD` as a unit's life (UC-66 of the
  maintenance README): a subassembly replaced whole at its failure,
  taken wherever a life is (`UnitPlan`, a spec's `"reliability"`,
  `NonRepairable`) by its functions, exact where the routes are and
  simulated from the streams as any model's draws. `NonRepairableRBD.qf`
  inverts its `ff` to near machine precision in both tails.

- Added: a unit's plan valued alone (UC-65 of the maintenance README).
  `UnitPlan` has `expected_npv`, `cash_flows`, `npv_distribution`,
  `plan_vs_actual`, `expected_cost`, `expected_cost_rate`,
  `events_by_period`, `failures_by_period`,
  `optimal_replacement_interval`, `optimal_inspection_interval` and
  `analysis_routes`, each the method of its one-node diagram
  (`UnitPlan.diagram()`, the node `"unit"`), on a
  `schedule.CalendarContext` given as `calendar=`. A plan holds the
  unit's own money: `salvage` (a number or a function of age),
  `escalation` (a growth rate for its prices) and `retire_at`, which are
  also component spec keys; `expected_npv` takes them as its arguments
  of the same names for the node (the arguments still work, and win).
  A unit's retirement in a diagram of several, and a unit's salvage or
  retirement in `npv_distribution`, `compare_npv`, `best_switch_time`
  and `plan_vs_actual`, are refused, saying what to use.

- Added: the long run of a diagram with an upgrade (UC-64 of the
  maintenance README): `mean_availability`, `expected_cost_rate`,
  `node_availability`, the importance measures (by default, in the long
  run), `replacement_cycle` and the other long-run methods give the
  values once upgraded, those of the diagram built with each upgraded
  component's new life (its block replacement kept, the time before the
  upgrade and its capital cost ignored), where they refused. Asked over
  time, the measures follow the upgrade as before; `total_cost` still
  refuses, its horizon starting before the upgrade.

- Added: a block kept unless it is due (`"older_than"`, or on
  condition with a threshold) at a shutdown's given times, valued
  without simulation. Over a horizon, `point_availability`,
  `mission_availability`, `expected_events`, `expected_cost`,
  `expected_npv` and the windows follow the condition recursion stretch
  by stretch, from new or from a state; the units kept at an outage are
  moved onto the next stretch's grid of ages keeping their mass and mean
  age. Equally spaced times give the shutdown on that period's values.
  A block tested at given times stays simulated, and the exact methods
  say so.

- Added: each unit's own duty plan on the calendar (UC-64 of the
  schedule README). A block's `"duty"` takes a `DutySchedule` (the
  shares of the time it runs over the diagram's clock, from
  `UsageForecast.schedule()`) as well as one share: its life is drawn in
  operating hours and put on the calendar through the plan (a unit put
  in at `t0` fails when the plan has run its life on from `t0`), and a
  `"preventive"` task counted in operating time (`"basis":
  "operating"`) falls when the plan reaches it. Such a block is
  simulated (the Python engine; the exact methods refuse it, saying
  why), and `cost_by_window` then takes each window's mean from the
  simulations, as it does for a covariate schedule.
  `schedule.CalendarContext(usage, duty={node: forecast or share},
  unit=)` is the calendar an analysis runs on: `events_by_period` takes
  it, giving each unit its plan (counting the events in the
  simulations' histories, and discounting each simulated cost from when
  it falls, where a plan changes), and `rule_times` gives a recurrence
  rule's dates on the diagram's clock for a task's `"replace_at"`.

- Added: `UnitPlan`, one unit's maintenance plan (UC-63 of the
  maintenance README): its life and repair models, its tasks (`AgePolicy`,
  `BlockPolicy`, `ConditionPolicy`, `CalendarReplacement`, `AtShutdown`,
  `Inspection`, `Upgrade`, with a `Restoration` for a task that restores
  partly), its imperfect repairs (`ImperfectRepair`) and its `Prices`,
  each task in its own clock, as frozen plain data that saves
  (`to_dict`, `from_dict`). A `RepairableRBD` node takes a plan as it
  takes the spec dict, which is the plan's shorthand
  (`UnitPlan.from_spec`, `plan.spec()`); `RepairableRBD.plans` reads
  each spec node back as a plan. A node given a plan is the node given
  its spec: no result changes. (The name `MaintenancePlan` stays the
  result of choosing intervals.)

- Added: a value schedule and escalation in the simulated NPV and in
  a plan against what happened (UC-57 of the maintenance README, part
  2). `npv_distribution`, `compare_npv` and `plan_vs_actual` take
  `value_rate` as a `ValueSchedule` and `escalation=`, `rates=` and
  `inflation=` as `expected_npv` does; `best_switch_time` takes
  `escalation=`, `rates=` and `inflation=`. Each cost in a run or a log
  is charged at its price grown to when it fell, each up span earns
  each step's rate over its part of it, grown, and each is discounted
  exactly. `plan_vs_actual` values the plan with `expected_npv` on the
  same arguments, and the rest from now with the schedule's steps from
  then, each stream grown to now. The results state the basis
  (`rate_basis`, `inflation`, `escalation`, `value_schedule`). With a
  number and no growth every value is unchanged.

- Added: `Shocks(rate, p, lethal_rate)`, shocks at a rate of their own
  as a common-cause group's model: `CCFGroup(members, Shocks(...))`. A
  `NonRepairableRBD` writes the group's causes into its structure as
  `shock_nodes` does (the same nodes and the same values, to the last
  bit), so the members keep their own lives and ages and every analysis
  takes the shocks; the diagram is saved with the group as given. A
  fault tree refuses the model, saying what to draw instead.

- Added: maintenance that does harm (UC-62 of the maintenance README).
  A `"preventive"` spec's `"restoration"` takes a restoration factor `q`
  above 1, a task that leaves the unit older than it was (Kijima II with
  `q = 1.1` takes the virtual age to `1.1 (v + x)`), where it was held
  to [0, 1]; the lever `preventive.restoration.q` ranges from 0 up. A
  repair's `q` stays in [0, 1], and its refusal now says only a task's
  may be above 1. `q = 1` gives the failures of no service; with
  `compare_npv` against the plan without the task, a plan shows whether
  a task is worth stopping. Simulated as any restoration (in Python).

- Added: `shock_nodes(edges, nodes, members, rate, p, lethal_rate)`,
  shocks that fail each member they reach with a probability (the
  binomial failure rate model), for a `NonRepairableRBD` whose members
  have any lives, each its own, at their own ages. Shocks at a constant
  rate that fail each of `m` members independently with probability `p`
  are an independent cause for each set of members, at rate `rate p^j
  (1 - p)^(m - j)` for a set of `j`; the function writes each into the
  diagram as an exponential node after every member it fails (one
  component in several places), so every analysis takes them as it
  takes any repeated node: the reliability, MTTF, B-lives and importance
  exactly, given each member's age too, and the simulations. For
  exponential members the values are the alpha-factor group's by rate
  (to 1e-12). In the guide: "Common causes with wear-out lives and
  ages".

- Added: common causes for members that wear out and have aged. The
  condition-based methods (`sf_given_state`, `remaining_life`,
  `mean_residual_life`, `importances_given_state`) take a common-cause
  group that splits the failure rate (`basis="rate"`) when its members
  are given one state (alive, at one age): each cause takes its share of
  the members' hazard from that age on, whatever their life. They
  refused every group before. Members in different states, a failed
  member and a group splitting a probability are refused, saying what to
  do. A new guide page, "Common causes with wear-out lives and ages",
  shows it beside the model for members of different ages: a shock at
  its own rate that fails every member it reaches, drawn as an
  exponential node in series with them (a repeated node where they sit
  in different branches), with the Weibull and exponential closed forms
  of the split as checks.

- Added: the NPV spread of a diagram with shutdowns (UC-61 of the
  maintenance README). `npv_distribution`, `compare_npv` and
  `best_switch_time` price the runs of a diagram with shutdowns, where
  they refused it: each shut's cost at each of its starts, discounted
  exactly; a component held off line by a shut not charged for the
  hold; and a failure in the shut, or a renewal made in it (an
  opportunistic renewal, a task at the shut), charged as anywhere else.
  The Python loop's histories mark each hold and record the changes a
  hold hid (for pricing; `simulate_timelines`' timelines are unchanged).

- Added: `value_plan(spec)`, an NPV question asked and answered as JSON
  documents. The request names a diagram (`to_dict()`), the analysis
  (`expected_npv`, `expected_npv_uncertainty`, `npv_distribution`,
  `compare_npv`, `plan_vs_actual`) and its inputs by name in plain data
  (states, timelines, a `ValueSchedule`, escalation, real rates,
  salvage, retirement); the answer is strict JSON with the request, the
  units, the route and the result, or the refusal and every NPV
  analysis's route. Valuing the echoed request gives the same answer (a
  seed is drawn and recorded for a seeded analysis given none).
  `npv_schema()` gives the documents' JSON Schema
  (`repyability/schemas/npv-1.json`).

- Added: block replacement on an upgraded component (UC-60 of the
  maintenance README). A component with an `"upgrade"` may have a
  `"preventive"` of `"policy": "block"` on its own interval: it is
  replaced every interval with the life in service, and at the
  upgrade's time as at a block time (at its cost and in its time,
  beside the capital cost). Numerical over a horizon and simulated;
  other tasks with an upgrade are still refused, now saying block
  replacement is taken.

- Added: an upgraded component is simulated (UC-52 of the maintenance
  README). `availability`, `cost`, `simulate_timelines`,
  `npv_distribution` and `compare_npv` take a component's `"upgrade"`:
  a life that starts at or after the upgrade's time is the upgrade's,
  drawn from the same random number the old life would have taken, so
  an upgrade to the same life at no cost is a replacement at its time,
  run for run, and `compare_npv` against keeping the old life matches
  the runs. The capital cost is charged at its time in every run that
  reaches it. In Python (the compiled engine leaves an upgrade to it);
  the long run, the spares counts and `plan_vs_actual` still refuse.
  Seeded results of diagrams without an upgrade are unchanged.

- Added: a part renewed at several shutdowns (UC-59 of the maintenance
  README). A `"preventive"` spec's `"shutdown"` takes a list of the
  diagram's shutdowns: the part is renewed at every start of each, each
  renewal taking its own shut's length. Exact over a horizon
  (`point_availability`, `mission_availability`, `expected_events`,
  `expected_cost`, `expected_npv`, the windows), followed stretch by
  stretch between the merged starts; simulated in Python. The long-run
  methods and a long-run or in-maintenance state refuse it, and two of
  its shutdowns may not start together. A list of one name is that
  shutdown. Saved with the diagram.

- Added: a task that leaves a part as if a given age (UC-58 of the
  maintenance README): a `"preventive"` spec's `"restore_to"`, at a
  shutdown or on the part's own calendar, sets its virtual age to that
  age whatever it was, its next life drawn given it. Simulated, as a
  Kijima `"restoration"` is (one or the other); `restore_to=0` is a
  renewal, exact where renewals are. Saved with the diagram.

- Added: value and prices over time in a net present value (UC-57 of
  the maintenance README). `expected_npv` takes `value_rate` as a
  `ValueSchedule(times, rates)` of steps in model time; `escalation=`
  a growth rate per unit time for any cost category, component,
  `"value"` or `"salvage"` (an amount at `t` is its price times
  `exp(g t)`; a growth above the discount rate is valid over a
  horizon); and `rates="real"` with `inflation=` to value in real terms
  (every amount made nominal, which leaves the present values as they
  are). `ExpectedNPV` states `rate_basis`, `inflation`, `escalation`
  and `value_schedule`; with no schedule or growth every value is as
  before. On dates, `Task.due`, `Task.long_run_value`,
  `work_by_period`, `failures_by_period`, `events_by_period` and
  `task_value` take `escalation=` (a yearly rate) beside `discount=`:
  the present values take each cost grown to when it falls.
  `npv_distribution` and `plan_vs_actual` refuse a `ValueSchedule`,
  naming `expected_npv`.

- Added: opportunistic work at a planned outage (UC-56 of the
  maintenance README). A shutdown takes `"opportunistic": {node: age}`
  (or one age for every block in its scope under age replacement): at
  each shut, such a block that is working and at least that old is
  renewed as its own age replacement renews it, and its next
  replacement counts from then. Simulated, in Python: `availability()`
  gives the expected count renewed at each shut with a 95% interval
  (`AvailabilityResult.outage_jobs`) and each block's total
  (`opportunistic_renewals`); the renewals are charged as preventive
  work. The exact methods refuse it, naming `availability()` and
  `cost()`; an age of `inf` is the plan without the rule. Saved with
  the diagram.

- Added: how sure an NPV and a choice of intervals are (UC-55 of the
  maintenance README). `expected_npv(rate_sensitivity=True)` gives the
  NPV's derivative in the discount rate, with an estimate of its error
  (`ExpectedNPV.rate_sensitivity` and `rate_sensitivity_error`).
  `RepairableRBD.expected_npv_uncertainty(horizon, uncertainty, ...)`
  values the plan over draws of the fitted models, as the other
  uncertainty methods draw them, in an `NPVUncertainty`: each draw's
  NPV, its intervals, each input's share of the variance (the delta
  method) and the models held fixed. `optimal_replacement_intervals`
  takes `robust=True` (the choice against its neighbours under each
  draw) or `robust="reoptimise"` (against each draw's own best), with
  `uncertainty=`, `n_draws=` and `seed=`, and gives the plan a
  `PlanRobustness`: the share of draws in which the choice stays the
  best, and its expected regret.

- Added: what a test of a hidden failure is worth (UC-53 of the
  maintenance README and UC-54 of the schedule's).
  `failure_finding_window(device, test_times, window, age=, test_cost=,
  repair_cost=, demand_rate=, consequence_cost=, discount_rate=)` is
  `failure_finding` over a window in model time: a protective device
  tested at any list of times (none for "never tested"), from its age,
  giving the chance each test finds it failed, the time it is failed,
  the demands that meet it failed, the unavailability over time, and the
  plan's cost and present value, in a `FailureFindingWindow`. A demand
  that meets the device failed shows the failure, which is repaired
  then (`demands_reveal=False` for `failure_finding`'s convention, whose
  long-run numbers even tests over a long window then give). Exact at
  the tests where only a test finds a failure, numerical where a demand
  shows it, to the `precision` given. On dates,
  `repyability.schedule.task_value` takes `Finds(device, demand_rate=,
  consequence_cost=, repair_cost=)` for a task that tests the device:
  the tests' cost, the repairs and the demands that meet the device
  failed, against never testing it, by calendar period and as present
  values with `discount=`. `TaskValue` gains `found`,
  `unavailability_with` and `unavailability_without` (None for
  `Replaces`, whose values are as before).

- Added: mid-life upgrades, retirement and salvage in a net present
  value (UC-52 of the maintenance README). A component spec takes
  `"upgrade": {"at": time, "reliability": new_life, "cost": capital}`:
  from that time its units have the new life (the unit in service is
  replaced by one of it, in no time), and the capital cost is charged
  then under a new cost category, `"capital"`. Its values over a horizon
  are worked out (`point_availability`, `mission_availability`,
  `expected_events`, `expected_cost`, `expected_npv`), from new or from
  a state; an upgrade to the same life at no cost is a replacement at
  that time. `expected_npv` takes `retire_at=` (nothing is earned or
  spent after it; the equivalent annual cost is over the time to it) and
  `salvage=` (a number for the system, or a dict by component, credited
  at the retirement or the horizon and discounted from there; a
  component's may be a function of the age of its unit in service, for a
  plain component from new). `ExpectedNPV` gains `salvage`,
  `undiscounted_salvage` and `retire_at`, and its cash flows the
  categories `"capital"` and `"salvage"`. An upgraded diagram has no
  long run and is not simulated yet: those methods refuse, saying what
  to run. Every cost breakdown gains a `"capital"` entry of 0; without
  an upgrade, a retirement or a salvage every value is as before.

- Added: outages at given times, valued without simulation (UC-24 of the
  maintenance README). A diagram's `shutdowns` at `"times"` (each with
  its duration, scope and cost; several shutdowns for different
  outages) were simulated only. Over a horizon they are now worked out
  where every block worked on in them is renewed (`"preventive":
  {"shutdown": name}`): `point_availability`, `mission_availability`,
  `expected_events`, `expected_cost`, `expected_npv`,
  `expected_events_by_window`, `compare`, `maintenance_effect` over a
  window, and a run's default means. A renewed block is replaced at each
  outage if it is up, taking the outage's time; the blocks in scope are
  held off line in each window; each outage's cost and each job's is
  charged and discounted at the outage's start. Outages at a period's
  times give the shutdown on that period's values. A job that restores
  part-way, a block kept unless due (`"older_than"`, on condition) and a
  test at outages at given times stay simulated, and the exact methods
  say so.

- Added: a component replaced at a list of times (UC-51 of the
  maintenance README). A `"preventive"` spec takes `"replace_at"`, the
  times in the diagram's time from 0 (positive, increasing), in place of
  an `"interval"`: block replacement at those times, the unit replaced at
  each if it is up, with the task's `"cost"` and `"duration"`, and after
  the last no more. Its values over a horizon are numerical, with no
  simulation: `point_availability`, `mission_availability`,
  `expected_events`, `expected_cost`, `expected_npv` (each replacement
  counted and discounted at its exact time) and what is built on them
  (`availability_rate`, `compare`, `maintenance_effect`,
  `expected_events_by_window`, a run's default means), from new or from a
  state (the times counted from now). Equally spaced times give block
  replacement's values over the same horizon. The simulations replace at
  the times (in Python; a compiled engine leaves a plan to it). Each
  time is a lever, `preventive.replace_at.0`, ..., between its
  neighbours. A plan ends, so the long-run methods refuse, saying to ask
  for a horizon or give an interval; `spares_demand`, `spares_stock` and
  `plan_vs_actual` refuse too, saying what to run instead. It is saved
  by `to_dict`, and with `"basis": "operating"` its times go onto the
  calendar through the block's duty. Without it every value is as
  before.

- Added: redundancy chosen by net present value.
  `RepairableRBD.allocate_redundancy(horizon, objective="npv",
  discount_rate=, value_rate=)` chooses the copies with the highest net
  present value over the horizon: what the system earns while it works
  (`value_rate` per unit time, at its long-run availability) less the
  copies bought at the start and the running costs, each over the
  horizon's present value as `total_cost` counts them.
  `objective="eac"` chooses by the equivalent annual cost less the value
  earned, which over one horizon is the same design. The
  `TotalCostAllocation` gains `objective`, `value_rate`, `npv`, `eac`,
  `value`, `running_cost` (`npv = value - acquisition_cost -
  running_cost`) and `basis`, which says what is approximate (a system
  new at the start is up more often at first; `expected_npv` values a
  design from new). A value earned is a cost of downtime, so the search
  and its bounds are the total cost's with an hour down costing
  `downtime_cost_rate + value_rate`: `min_availability`, `max_units`,
  `trains`, common-cause groups and both methods work as before, and
  with no value the design and its total cost are exactly the total
  cost's. `objective="cost"`, the default, is unchanged; a `value_rate`
  with it is refused, naming the objectives.

- Added: test intervals chosen at a discount rate.
  `RepairableRBD.optimal_inspection_intervals` takes the objectives of
  `optimal_replacement_intervals`: `objective="eac"` (with
  `discount_rate=` and `value_rate=`) for the lowest equivalent annual
  cost in the long run, and `objective="npv"` with a `horizon` for the
  highest `expected_npv`, with `allowed`, `offset_shares`,
  `min_availability` (a PFDavg limit) and `max_cost_rate` as before. A
  component with hidden failures, tested and repaired in no time by
  tests that find every failure, is discounted over its own cycle, the
  tests up to the one that finds it failed: each test when it is made,
  the failure when it is found, its own downtime from the failure to
  that test (for an exponential life a closed form, which the tests
  check; the first cycle from the tests' offset). So such a component is
  no longer refused by `optimal_replacement_intervals(objective="eac")`
  either. Tests or repairs that take time, and tests that can miss a
  failure, refuse `"eac"` at a discount rate and name `"npv"`. At a rate
  of 0 the plan is the cost rate's.

- Added: what a scheduled replacement is worth against running to failure,
  on real dates (UC-50 of `repyability/schedule/README.md`).
  `task_value(task, Replaces(part), usage, *, age=0.0, unit=None,
  discount=None, period="month", npv_tolerance=1e-3)` takes the task's
  dates from `Task.due` (by the calendar, or by use when the meter reaches
  its reading), fits a new part at each whatever its age (a failure in
  between is replaced too and does not move the dates), and compares it
  with the part run to failure from the same age over the same dates. It
  returns `TaskValue`: by period and in total, the cost with the task,
  without it, and `value` (without less with: positive when the task
  pays), the task's own cost, the expected failures each way and those
  avoided, with the undiscounted costs beside; with `discount=` the money
  is a present value (each failure's cost discounted as
  `failures_by_period` discounts it, to within `precision`; the task's
  cost from when it is done) with each side's `eac`. The expected failures
  are `NonRepairable.failures`' over the stretches between the task's
  dates. The task's `cost` is the planned replacement's price, else the
  part's `planned_cost`; two different prices are refused, naming both. A
  new ring at every 6-monthly service on UC-38's pump saves $1,436.74 over
  the year (0.549 failures avoided), $1,366 at 7% a year. `Replaces` is
  the only kind of task valued so far: anything else is refused with what
  to run.
- Added: replacement intervals chosen at a discount rate.
  `RepairableRBD.optimal_replacement_intervals(objective="eac",
  discount_rate=, value_rate=)` chooses the age-replacement intervals for
  the lowest equivalent annual cost in the long run, less a value earned
  per unit time while the system works: each component's own costs
  discounted over its renewal cycle, exactly (Fox, 1966; one unit's plan
  is `NonRepairable.optimal_replacement_policy(discount_rate=)`'s), the
  cost of the system's downtime and the value at its long-run
  availability, an approximation the plan states. `objective="npv"` with
  a `horizon` chooses them for the highest `expected_npv` from new: every
  combination of `allowed` valued, or a local search (without gradients)
  from the long run's best plan; much slower, as each plan's curves are
  followed over the horizon. `min_availability` and `max_cost_rate` are
  kept with both. The `MaintenancePlan` says what was minimised
  (`objective`, `discount_rate`, `value_rate`, `horizon`), what it came
  to (`objective_value`) and what that is made of (`basis`). At a rate
  of 0, `"eac"` is the cost rate: the same search and the same plan. A
  priced component with no renewal cycle of its own worked out (a tested
  unit, a standby group, block replacement, a common-cause group, ...)
  refuses `"eac"` at a discount rate, naming `"npv"`. The default,
  `objective="cost"`, is unchanged.

- Added: present values on the calendar forecasts
  (`repyability.schedule`; UC-47 to UC-49 of its README). `discount=` is
  the effective yearly rate (0.07 for 7% a year, a year of 365.25 days),
  as on the dated replacement policies, and money is discounted to the
  forecast's first date. `Task.due(start, end, discount=)` adds `npv`
  (each cost discounted from the date the task is done) and `eac`, the
  equivalent annual cost; `work_by_period(..., discount=)` adds each
  period's `npv`, `total_npv` and `eac`. `Task.long_run_value(start,
  discount, precision=1e-9)` is what a task repeating for ever is worth,
  returning a `LongRunValue`: a closed form for a plain interval of days
  or weeks, otherwise the dates summed until a bound on what is left is
  under `precision`; refused, saying what to run, at a discount of 0,
  for given dates and for a limit by use. $250 every 30 days at 7% is 13
  tasks and $3,144.10 in the first year, and $45,112 for ever.
  `failures_by_period(..., discount=, npv_tolerance=1e-3)` adds each
  period's `expected_npv`, with `npv`, `npv_precision` and `eac`: the
  expected cost of short windows discounted at each window's start and
  end, which bracket the true value (the middle is given, half the
  bracket is the precision); the ranges stay undiscounted.
  `events_by_period(..., cost=True, discount=)` adds each period's
  `expected_npv`, with `npv` and `eac`, exact
  (`RepairableRBD.expected_cost` with its `discount_rate`). With no
  `discount` every result is as before, with the new fields None.

- Added: redundancy allocation with limited repair crews.
  `allocate_redundancy` on a diagram whose components can wait for a
  repair crew (exponential lives and repairs) no longer refuses: a copy
  is one more job for the crews, so each design is worked out whole, from
  the crews' Markov chain of its components and their copies (a call-out
  crew and the crews' salaries counted), which counts how many of a
  component's alike copies are up rather than telling them apart, so a
  design with several copies stays small. The search keeps to the two
  bounds that still hold with crews (no design is down less than with a
  crew for every job; every copy is bought): `method="exact"` starts
  from the greedy design and solves the designs that could still beat
  it, the most promising first; `"greedy"` takes single steps. The
  result's `basis` says the designs came from the crews' chain. A design
  the search needs whose chain has more than 15,000 states is refused by
  name, as are whole trains, common-cause groups, maintenance groups and
  shutdowns with crews, each naming `compare()`; a node whose copies
  cost nothing to buy needs a `max_units`. The number of crews is not
  chosen by the search. `availability_allocation` and
  `mttf_mttr_allocation` still refuse with crews, now naming
  `allocate_redundancy`. With a crew for every component the results
  are as before.

- Added: common-cause groups in the repair crews' Markov chain. With
  limited `repair_crews` and `ccf_groups` whose members have exponential
  lives and repairs, the long-run values (`mean_availability`,
  `node_availability`, `system_failure_frequency` and the times from it,
  `expected_cost_rate`, `capacity_distribution`), the importance measures
  and the values over time (`point_availability`,
  `mission_availability`, `expected_events`, `expected_cost`,
  `availability_rate`) are exact or numerical, where they refused: a
  shared cause strikes at its rate and fails the members it names that
  are up, which join the crews' queue one after another in the group's
  order, as the simulation's do (the first named takes a free crew,
  whatever the priorities, which order the jobs that wait). A member
  fails on its own at its own cause's rate. The failures a shared cause
  makes are reported under the tuple of the group's members, as without
  crews (`barlow_proschan_importance`, `availability_rate`). A member
  held working or broken is struck no more, and the causes it shares
  still strike the others. The chain takes causes that strike two
  members: a group of two, or a larger `AlphaFactor` or `MGL` group
  whose causes of three or more have no share. A cause that strikes
  three or more keeps refusing, naming the simulation, as the simulation
  queues components struck at one instant in the order its event queue
  releases them, which is the group's order only for two; so do members
  repaired instantly or found by tests. No simulated result changes.

- Added: a call-out crew. `RepairableRBD(..., repair_crews=n,
  call_out={"when_waiting": k, "fee": f, "rate": c})` adds one crew that
  comes only when jobs queue: when a job falls due, finds every crew busy
  and is the `k`-th waiting, it comes at once and starts the waiting job
  the next free crew would have taken; it leaves at the first end of a
  job that leaves a crew with no waiting job to take (the crews are
  alike, so the job it has then is finished by the crew that came free),
  and jobs that wait while it is engaged call no other. Each call-out
  costs `f` and its time engaged `c` per unit time, under the `"crews"`
  category. With exponential lives and repairs the crews' Markov chain
  has it exactly: the long-run values (`mean_availability`,
  `expected_cost_rate`, the importance measures), those over time
  (`point_availability`, `expected_events`, `expected_cost`), the
  discounted ones (`expected_cost(discount_rate=)`, `expected_npv`) and
  the first failure, so the difference from the same diagram without
  `call_out` is what the contract is worth. `crew_states()` adds
  `call_out_rate` and `call_out_engaged`, the rate of call-outs and
  whether the crew is engaged in each state. The simulations follow the
  same rule in the Python event loop (the compiled engine hands such a
  diagram to it); `npv_distribution` and `compare_npv` refuse a priced
  call-out crew, whose call-outs the histories do not record, naming
  `expected_npv` and `cost()`. It needs `repair_crews`, does nothing
  where no job can wait, and is saved when given. Without it every value
  is as before.

- Added: repair crews that cost something. `RepairableRBD(...,
  repair_crews=n, crew_cost_rate=c)` pays each of the `n` crews `c` per
  unit time, busy or not, so a crew more is a trade-off rather than free.
  Every cost result has the crews' cost under the new category
  `"crews"`: `expected_cost_rate` adds `n c`; `total_cost`,
  `expected_cost` and `expected_npv` (and its cash-flow table, by
  period) add `n c T` over a window `T`, or `n c (1 - exp(-r T)) / r`
  discounted at `r`; the simulations (`availability`, `cost`,
  `cost_by_window`, `compare`, `npv_distribution`, `plan_vs_actual`'s
  actual side) add the same amount to every run, after it, on every
  engine. The interval choices with `assume_unlimited_crews=True` and
  `allocate_redundancy` keep the crews' cost in the cost rate they
  report and in a `max_cost_rate`, and the crew count lever moves it.
  `crew_cost_rate` without `repair_crews` is refused (as many crews as
  are needed cannot be priced); it is saved by `to_dict` when given.
  Without it every value is as before; the cost breakdowns gain a
  `"crews"` entry of 0.

- Added: the best time to switch a whole diagram from one way of running
  to another (UC-20 of the maintenance README, which was built for one
  unit). `RepairableRBD.best_switch_time(covariates, value_rates,
  horizon, *, discount_rate=0, mc_samples=1000, seed=None, scan=11,
  engine="auto", state=None)` takes, for each block on a covariate
  schedule that switches, its covariates before and after the switch,
  and what the system earns per unit of time up before and after. Each
  candidate switch time is the diagram with those schedules, simulated
  from one seed (common random numbers) and priced as `npv_distribution`
  prices its runs; the horizon is scanned and the best refined. It
  returns `SimulatedSwitchTime`: the switch time and choice, the NPVs of
  never switching and of switching at once, each one's runs, the scan,
  and `difference_interval(against, confidence)` on the gain. For one
  block it agrees with the numerical one-unit `best_switch_time`.
  `analysis_routes()` lists it (simulated; refused when no block runs on
  a covariate schedule).

- Added: contract payoffs and two plans compared in the simulated net
  present value. `AvailabilityContract(periods, target,
  penalty_per_point, bonus_per_point=0.0, cap=None)` states, as plain
  data (`to_dict`/`from_dict`), a penalty for each percentage point of
  availability below a target in each period and a bonus for each point
  above it, at most `cap` a period either way. `npv_distribution(...,
  contract=)` pays it run by run, from the share of each period the
  system was up in that run, at the period's end; the result keeps it
  apart (`contract_samples`, `contract_payoff`,
  `undiscounted_contract_payoff`) with each run's availability by period
  (`period_availability`, `period_ends`). `RepairableRBD.compare_npv(other,
  horizon, ...)` prices both plans' runs from one seed, a component in the
  same place in both drawing the same random numbers (as `compare` does),
  and returns `NPVComparison`: each run's difference, their mean with a
  confidence interval, the chance the other plan is better, the standard
  error two independent runs would have had, and both plans'
  `NPVDistribution`. Identical plans differ by exactly 0 in every run.
  Components whose draws cannot be matched are refused by name.
  `analysis_routes()` lists `compare_npv` (simulated). Results without a
  contract are unchanged.

- Added: the spread of a plan's net present value (UC-46 of the
  maintenance README). `RepairableRBD.npv_distribution(horizon, *,
  discount_rate=0, value_rate=0, mc_samples=10_000, seed=None,
  hurdle=None, tail=0.1, engine="auto", state=None)` prices each history
  of `simulate_timelines` (the same simulations, by seed, on either
  engine) with the diagram's own costs, each discounted at the time it
  fell, less the value earned while the system was up, the acquisition
  costs paid at the start. It returns `NPVDistribution`: each run's NPV,
  value and cost (`samples`, `value_samples`, `cost_samples`), the mean
  with `mean_interval()`, the split of value and cost as in
  `ExpectedNPV`, `p10`/`p50`/`p90` (`percentile(q)`, order statistics,
  and `percentile_interval(q)`, binomial), `probability_below_hurdle`
  (and `probability_below(x)`) and `cvar`, the mean of the worst `tail`
  of the runs. Its mean agrees with `expected_npv` within its interval;
  it also works for diagrams the exact methods refuse, such as crews
  with other lives. A cost the histories do not record (a standby
  group's units' failures, tests, planned replacements that take no
  time, calendar prices, set-up costs, shutdowns, a partial
  restoration's replacement) refuses the diagram, naming it; a cost
  given as a distribution is charged at its mean (`priced_at_mean`).
  `analysis_routes()` lists it (simulated). `plan_vs_actual` prices its
  log with the same code, moved to a module of its own; its results are
  unchanged.

- Added: one record of opportunities for every part, the prices on the
  part (UC-45 of the maintenance README). `Opportunity` says when a stop
  or shut happens (a period or numeric dates in model time; a rule,
  dates or `every=` on real dates), how long it lasts (`duration`) and
  what it takes down (`takes_down`), with no price; `Opportunities([...],
  any_day=True, time_zone=None)` collects them, in model time or on real
  dates by what they are (a mix is refused), with `dates`, `on_diagram`,
  `route`, `to_dict` and `from_dict` (which also reads a saved
  `Shutdowns`). `NonRepairable` takes `opportunity_cost` (at an
  opportunity; without one an opportunity is priced as any other day, at
  `planned_cost`), `opportunity_costs` (per opportunity, keyed by name or
  by the `Opportunity`; a key naming no opportunity of the collection is
  refused when the policy runs, listing the names) and `job_duration` (an
  opportunity shorter than the job is not used for the part), all saved
  with it. `NonRepairable.optimal_opportunity_policy` and
  `opportunity_policy_cost` take every keyword the calendar methods took,
  and `where=` (only the opportunities that take that label down); the
  policy's `prices` (`OpportunityPrices`, in `to_dict` too) give each
  opportunity's price and where it came from, and each one not used and
  why. `NonRepairable.opportunity_prices(opportunities, *,
  replacement_cost, replacement_duration, failure_cost, failure_duration,
  downtime_cost)` works the prices out (at a stop the job fits in the
  replacement alone; on any day it plus the downtime; at a failure the
  failure's cost plus its downtime), and its `apply(part)` gives the part
  them. No numerical method changed.

- Added: a discount rate for the long-run replacement policies (Fox,
  1966). `NonRepairable.find_optimal_replacement(discount_rate=)` and
  `optimal_replacement_policy(discount_rate=)` (continuous, per unit of
  the life's time) choose the age with the least equivalent annual cost
  (EAC), the present value of every replacement forever spread as a
  steady cost; `inf` where running to failure is cheaper, which a high
  rate can make it. `MaintenancePolicy` gains `discount_rate`, `npv` and
  `eac` (defaults 0, `inf` and `cost_rate`); `cost_rate` stays the
  undiscounted rate of the age chosen. `optimal_calendar_policy` takes
  `discount_rate=` for a `Calendar` (a periodic one of a short cycle, by
  discounted value iteration on the grid or by quadrature), and, for a
  `Shutdowns` site, `discount=` (yearly) without a horizon: the exact
  routes and plain age replacement discounted, and the dated window
  discounted to its end with the recurring shuts' discounted long run
  after it, where it was valued undiscounted. `CalendarPolicy` and
  `ShutdownPolicy` carry the rate, `npv` and the EAC (a site's `cost`,
  measure `"equivalent annual cost"`). Sampling, averaged gaps, given
  dates in model time, long cycles, duty plans and pricing a given rule
  refuse a rate, saying what to give instead. At rate 0 every number is
  unchanged. See the maintenance README's UC-44.

- Added: exact by default, refused where it can't be, and `horizon=`
  never refused (the maintainer's decision of 16 Nov 2026, UC-44).
  Opportunities in model time take `horizon=` (a time in their own time)
  with `discount_rate=` (0 for the plain total), in
  `optimal_opportunity_policy` and `opportunity_policy_cost`: a backward
  sweep from the horizon over every opportunity as it falls (given dates
  as they are, nothing assumed after them), the policy's `npv` the net
  present cost to it, `eac` the steady cost a unit of time worth it, and
  `basis` `"horizon"`. `opportunity_policy_cost(..., discount_rate=)` in
  model time, and `discount=` on a site's exact routes and dated window,
  price a given rule's discounted long run exactly (discounted value
  iteration with the decisions fixed, on the grid or by quadrature): the
  rule the optimiser picks prices at its own EAC, and a site's
  `ShutdownPolicy.compare()` prices each simpler rule so (age
  replacement at the discounted best age). `ShutdownPolicy` and
  `RuleCost` gain `eac` (and `RuleCost` `npv`): a horizon's net present
  cost spread over its years, which its words now give too.
  `NextReplacement` and `NextReplacementOnDates` gain `discount_rate`.
  Every refusal of a discounted long run (a cycle too long to sweep,
  given dates in model time, shuts that drift on real dates, a duty
  plan, sampling, pricing a rule where nothing repeats) now names a ready
  horizon worked out from the inputs: with a discount, where costs are
  discounted to under one part in a billion (`horizon='2333-11-16'` at
  7% from 16 Nov 2026; `horizon=112000` days at 7% a year in model
  time); with none, the full cycle and three life spans (at most two
  million grid steps).

### Deprecated

- Deprecated, for removal in 0.21 (each warns with a `FutureWarning`
  naming its replacement, and gives the same numbers as before):
  `Calendar` and `Shutdowns` for `Opportunities`; `Shutdown` for
  `Opportunity`; a price on an opportunity (`Opportunity(name, cost,
  ...)`, `cost=`, `Opportunity.from_recurrence(name, cost, ...)`,
  `Shutdown(replace_cost=)`, `Shutdowns(any_day=<price>)`,
  `Opportunities(any_day=<price>)`), taken as the part's price there,
  and `Calendar(failure=, anytime=)`, taken as the failure and any-day
  prices; `NonRepairable.optimal_calendar_policy` and
  `calendar_policy_cost` for `optimal_opportunity_policy` and
  `opportunity_policy_cost`.
- Deprecated, refused from 0.21: `method="auto"` in model time sampling
  a periodic calendar whose cycle is too long to sweep. It still samples,
  with a `FutureWarning` (it was a `UserWarning`) naming a ready
  `horizon=` and `method="sampling"`; from 0.21 it refuses with them
  (exact by default, simulation on request).

### Changed

- Changed: the minimum surpyval is 0.29. The examples and guides build
  the renewal processes with `from_params` (`GeneralizedRenewal`,
  `GeneralizedOneRenewal`, `ARA`, `ARI`), the name surpyval 0.29 gives
  `fit_from_parameters`, which warns there and goes in surpyval 0.30.

- Changed: RePyability takes surpyval's `JointModel` and
  `SemiParametricRegressionModel` from their subpackages
  (`surpyval.univariate.joint`, `surpyval.univariate.regression`), not
  its top level, where surpyval 0.29 warns of them. Nothing else
  changes.
- Changed: a schedule forecast's present values (`failures_by_period`
  and `task_value` with `discount=`) discount each expected cost from
  when it is expected to fall, by the diagram's own integral (the
  Gauss-Kronrod rule, its pieces halved to `npv_tolerance`), in place
  of short windows each discounted at its middle; `npv_precision` (and
  `TaskValue.precision`'s share from it) is the integral's error
  estimate, plus, run to failure, how far the expected failures (worked
  out on a grid, linear between its points) can be from the true ones,
  not half a bracket. Values move by about the old
  precision's size or less: the README's wear ring (UC-48) is
  $2,882.74 to within $0.016, from $2,882.77 give or take $2.47 (each
  month by up to $0.02, the EAC $2,869.51 from $2,869.53), and its
  run-to-failure cost is worked out from `failures`, about twice as
  fast. Diagram results are unchanged to the bit. The private
  `bracket` helper is gone.
- Changed: every result made of several runs on one seed draws that seed
  the same way when given none: from numpy's global RNG, so
  `np.random.seed` makes the call repeatable, as it already did for
  `cost_by_window` and a single run. This covers `npv_distribution`,
  `compare_npv`, `least_spend_for_downtime`, `best_switch_time`,
  `RepairOrReplace.unit_decision(s)` with uncertainty and `value_plan`
  requests, which drew it from the operating system's entropy. Seeded
  results are unchanged.
- Changed: one definition of the discounted equivalent annual cost of
  age replacement, `maintenance._options.cycle_eac` (Fox, 1966, with
  every category of a unit's own: its failures' and planned
  replacements' prices, and its downtime over repairs and planned work
  that take time). `NonRepairable`'s discounted optimum and run to
  failure and a diagram component's EAC (`objective="eac"`) both take
  it. Nothing changes in value: the old two computed the same
  arithmetic, which the shared one keeps.

- Changed: `value_plan` takes a unit's plan (`UnitPlan.to_dict()`) as
  its `"diagram"`, valued as its one-node diagram (`npv-1.json` says
  so).

- Changed: a preventive or inspection task's `"duration"` may be a
  plain number, a fixed time (surpyval's `ExactEventTime`), where it had
  to be a model or `'instant'`; 0 is `'instant'`. A negative or
  non-finite number is refused, naming the task.
- Changed: the `*_uncertainty` methods (and `uncertainty_importance` and
  `optimal_replacement_intervals`) keep `n_draws`, the number of draws of
  the uncertain models' parameters, each worked out without simulating
  it; given `mc_samples=` (which counts simulations) or a name 0.12
  removed, they refuse it naming `n_draws`, where Python said only that
  the keyword was unexpected. `FaultTree` refuses the removed names as
  the diagrams do.
- Changed: a session's first diagram no longer imports surpyval's joint
  and degradation models (with its regression code and pandas) to check
  whether a node is one; the first build took about 2 s, later ones
  about 1 ms, and now the first takes about 0.05 s.
- Changed: `BetaFactor`'s docstring says first which `basis` to use
  (`"probability"`, the default, for a mission or proof-test interval;
  `"rate"` for a whole life), and the warning past `Q = 0.1` names the
  default basis it is about.
- Changed (docs): the costs guide has a table of which cost is charged
  when, and the component spec says `replace_cost` is the replacement on
  failure, a planned replacement being charged its `"preventive"` task's
  `"cost"`.

- Changed: a task counted in operating time on a block with no
  `"duty"` is no longer refused: the diagram's clock is then the
  block's operating time (as a share of 1), until an analysis's
  calendar gives the block its plan. Nothing that ran before changes.

- Changed: a block's `"duty"` (and a life at a usage rate) moves its
  life onto the calendar by the model's own `rescale_time` where
  surpyval has it (its release after 0.28), so any model that rescales
  itself takes a duty, a mixture among them. Values move in the last
  bits where surpyval's arithmetic differs from RePyability's own (a
  scale times `1 / d` rather than over `d`): exact window counts by
  some 6e-15 relative on the diagrams checked. With surpyval 0.28
  nothing changes.

- Changed: money has one home, `repyability.value`: discounting (one
  convention, continuous at a rate per unit time, with a yearly rate
  converted to it in one place), escalation and real rates,
  `ValueSchedule` (still `repyability.ValueSchedule`), the cost
  categories and the cash-flow table. The diagrams, the maintenance
  module and the schedule module use it in place of their own copies.
  No result changes.

- Changed (intentional, the numbers can differ): a shutdown that takes
  no time and has a cost is charged at each of its starts by
  `availability()` and `cost()` (and so `npv_distribution`), as
  `expected_cost` and `expected_npv` charge it; the simulation charged
  it nothing. Its other values and seeded draws are unchanged.

- Changed: the long-run methods' refusal of shutdowns at given times now
  says why and what to ask for (they end, so there is no long run: a
  horizon, or a period), where it said that the exact methods take
  shutdowns on a period.

- Changed: a `Recurrence` counted from an anchor (every so many days,
  weeks, months or years) finds its dates far from the anchor without
  walking to them from it. The dates are the same; a `Task.due` over
  centuries, which took a time growing with the square of the dates,
  now takes one in proportion (400 years of a 30-day task: 25 s to
  0.1 s).
- Changed (intentional, the numbers can differ):
  `Repairable.optimal_overhaul_replace_policy` searched only "overhaul
  every `T`, replace after `K` periods", and its best was often beaten
  by a plan it did not price. It now prices four plans and returns the
  cheapest: overhaul and replace (`K` from 2 to `max_cycles`), overhaul
  only (never replace; the age settles at `f T / (1 - f)`, `cycles` is
  `inf`), replace only (`K = 1`) and a failure limit (replace at the
  best `n`-th failure, at the replacement cost; new `max_failures`,
  default 30). `OverhaulReplacePolicy` gains `plan`, `failure_count`,
  `alternatives` (each plan's cost rate and settings), `saving` (against
  the next best) and `cycles_limit_reached`; the old fields keep their
  meaning. The documented example (overhaul every 177.7, replace every
  second period, 0.1172 per unit time) now returns overhaul only, every
  73.8, at 0.1129. A unit that does not wear out returns plan `"run to
  failure"`, as before with `interval` `inf` and `cycles` 1.

- Changed: `optimal_next_replacement` with a policy chosen at a discount
  (a `MaintenancePolicy` or `CalendarPolicy` with `discount_rate`, or a
  site's discounted `ShutdownPolicy` or horizon) now discounts its own
  choices at the policy's rate and values the time the part serves at
  the policy's equivalent annual cost: each choice's present value and
  the policy's after it, less the policy's from now (Fox, 1966). It took
  the EAC (or, in model time, the undiscounted `cost_rate`) as its
  baseline and chose undiscounted. A horizon policy's baseline is now
  its continuous equivalent annual cost (`ln(1 + d)` where it used `d`).
  Undiscounted policies give the same numbers as before.
- Changed: a site's `discount=` without `horizon=` was refused ("goes
  with horizon="); it now asks for the discounted long run.
- Changed: a meshed diagram's decision diagram tries a third order of
  its nodes, a greedy one that looks a node ahead, and keeps it where it
  leaves the narrowest frontier (meshes a few nodes wide and random
  meshed diagrams; grids keep the order they had). Where the order
  changes the diagram is a little smaller or larger (1,700 small random
  cores: 2% fewer steps in all), and its probabilities can differ in
  their last bits. `scripts/bdd_benchmark.py` measures what the diagrams
  cost: at the step limit the search holds some hundreds of megabytes at
  most, so the steps, not the memory, are what stops a core.
- Changed: `events_by_period`'s and `failures_by_period`'s notes, their
  docstrings and the schedule guide say that with `discount=` the
  costs by period (`cost`'s mean and range, `expected_cost`) stay
  undiscounted, the present values being `expected_npv` and `npv`; the
  note read as if `cost` were discounted. The values are unchanged.
- Changed: `RepairableRBD`'s docstring and the costs guide say that a
  component's `"downtime_cost"` and the system's `downtime_cost_rate`
  add up (an hour a series component is down costs both), so lost
  output is priced in one of them. No behaviour changes.

### Fixed

- Fixed: the API reference has a page for `UnitPlan` and its tasks
  and prices (`Prices`, `AgePolicy`, `BlockPolicy`, `ConditionPolicy`,
  `CalendarReplacement`, `AtShutdown`, `Inspection`, `Upgrade`,
  `Restoration`, `ImperfectRepair`), and lists
  `schedule.CalendarContext`; each of their parameters is documented,
  with its unit, as are `schedule.Condition`'s. No behaviour changes.
- Fixed: `RepairableRBD.cost_by_window` (and `events_by_period` with
  `cost=True`) without a seed gave windows that cost less than nothing
  in some simulations (on one diagram some 3,700 of 26,000, down to
  -309,000). A window's cost is a simulation's cost to its end less its
  cost to its start, which needs every end's run to draw the same
  histories; a seeded call did, but an unseeded one let each run draw
  its own. An unseeded call now draws one seed (from numpy's global
  random number generator) for all its runs, so it is the seeded call
  of that seed: never below 0, and the windows add to one run. Seeded
  results are unchanged. `events_by_period` likewise seeds its
  histories, costs and simulated present values once.

## [0.19.1] - 2026-11-16

One addition to 0.19: a life on two clocks, surpyval's life at a usage
rate, is a block. Nothing is removed or deprecated, and no number
RePyability gave before changes.

### Added

- Added: a life on two clocks as a block. Surpyval's life at a usage
  rate (`EquivalenceModel.at_usage(rate)`; for parts that wear by running
  hours and by starts) is a block's life in a `NonRepairableRBD`, a
  `NonRepairable` and a `RepairableRBD` component, in the first clock's
  unit (hours). Where a diagram needs a surpyval distribution, the life
  at the rate is the distribution it is (the combined clock's, its time
  divided by `1 + k rate`); a `"duty"` applies on top. Its rate is a
  lever (`"rate"`, or `"reliability.rate"` in a repairable component) of
  `parameter_sensitivity`, `levers()` and `with_levers`, and a diagram
  saves it (the model and the rate). The `EquivalenceModel` itself is
  refused as a block, saying to give `model.at_usage(rate)`. See
  [Building an RBD](docs/guide/building.md#a-life-on-two-clocks-hours-and-starts).

## [0.19] - 2026-11-15

Shutdown policies on real dates. A site's shuts become one record,
`Shutdowns`: each `Shutdown` by a calendar rule, given dates, a plain
period or a use on a meter (with a calendar limit, whichever comes
first), what replacing a part then costs and how long the shut lasts,
the price on any other day and the time zone. The same record gives a
part's replacement policy its cheap moments and a diagram its outages.
How a policy is worked out is never chosen silently: it is exact where
the shuts truly repeat in the part's own clock on a short cycle; for a
long cycle, or shuts that don't repeat, you choose the method, and every
result names its route, solver and measure in words.

No number RePyability gave before changes; the model-time `Calendar`
API keeps working as it was.

### Added

- A component repaired minimally (Kijima with `q = 1`, or a fitted
  Crow-AMSAA, Duane or Cox-Lewis process) and replaced at its
  `replace_after`-th failure, at an operating age (age replacement), or
  whichever comes first, now has exact long-run values (#402):
  `mean_availability`, `node_availability`, `system_failure_frequency`,
  `mean_time_between_failures`, `mean_up_time`, `mean_down_time`,
  `node_action_rates` and `expected_cost_rate`, alone and in any diagram,
  and with them the importance measures and the interval searches. They
  were refused ("a repair does not renew it"). Each replacement ends a
  renewal cycle: the failures between are a Poisson process in the
  operating age, so the cycle's operating time is the integral of the
  chance of fewer than `N` failures, in closed form for a power law and
  by quadrature for Cox-Lewis's intensity (reported as numerical), and
  its length adds each repair's mean time and the replacement's. A
  falling intensity that may never reach the `N`-th failure, with no
  age, is refused with the reason.
- `Repairable`'s failure-limit policy (`optimal_failure_limit_policy`,
  `find_optimal_replacement_failure_count`) and
  `expected_time_to_nth_failure` take an analytic (`cif`) model, exactly:
  `E[T_n]` in closed form for a power law (Crow-AMSAA, Duane, HPP) and by
  quadrature for any other (Cox-Lewis). They were refused. For a power
  law with shape `beta > 1` the best count is the smallest at or above
  `(co - cr) / (cr (beta - 1))` (a tie with the next at a whole number).
- `Shutdowns([...], any_day=, time_zone=)` and `Shutdown(name, rule |
  dates= | every= (a plain period such as "30 days", or a `Usage`),
  also_every=, replace_cost=, duration=, at=)`, with `describe()`,
  `dates(start, end)`, `to_dict()` / `from_dict()`, `route(part, ...)`
  (the route, solver, words and a time estimate, before anything is
  worked out) and `on_diagram(start, end, unit=)` (a `RepairableRBD`'s
  outages from the same record). A failure always costs the part's own
  `unplanned_cost`.
- `NonRepairable.optimal_calendar_policy(site, plan=, now=, readings=,
  age=, unit=, method=, horizon=, discount=, failure_timing=)` returns a
  `ShutdownPolicy` by one of four routes: exact (the shuts repeat in the
  part's clock on a cycle worked out in about a minute or less, a use on
  the life's own meter included whatever the duty); a long cycle, by
  `method="exact"` or `"sampling"` (with its standard error); averaged,
  `method="averaged"`, the renewal-reward formula with each shut spread
  evenly within its usual gaps (Dekker & Dijkstra 1992; Dekker &
  Smeitink 1991), its assumption stated on the result; or a horizon,
  `horizon=` and `discount=` (both required), the lowest net present cost
  on the real dates, naming from when decisions depend on the horizon's
  end. Anything that needs a choice is refused with what to choose. The
  result has `route`, `route_text`, `measure` (cost per year or net
  present cost), `cost` (and `cost_se`), `solver`, `failure_timing`, the
  `rule` in words and as data, `next_replacement` (a date), `schedule(until)`,
  `replacements_by_kind` and `compare()`.
- `failure_timing="half_step"` (the default: a grid, a failure's
  replacement counted half a step old) or `"exact"` (quadrature between
  the shuts, now also over a horizon and real-date shuts; a
  `SlowSolverWarning` when it would take over about 5 s, and refused
  beyond 20,000 ages or shuts, naming `half_step`). Over real-date
  shuts its age grid has 4,000 points a mean life (at least 801, at
  most 20,000): the cost to go has a kink at every later shut's
  threshold, and at 801 points linear interpolation moved a dated
  threshold by up to 8% (30.66 days at a turnaround where keeping and
  replacing cost the same at 28.40, checked by an independent forward
  computation; now 28.40). Costs were right to about 5e-5.
- `calendar_policy_cost(site, rule, ...)` prices a given rule by the same
  route and returns a `RuleCost` (with a `Calendar` it returns the rate,
  as before).
- `optimal_next_replacement(age, site=, ...)` on the real dates: now, the
  next two shuts of each kind, any other day, or run to failure, valued
  beyond at the policy's figure (a `NextReplacementOnDates`); `age` may
  be text in the part's unit ("3,100 h").
- `cost_distribution(until=, policy=)` and `cost_by_window(dates,
  policy=)` take a site's policy on real dates.
- A `ShutdownPolicy` worked out in calendar time is a `RepairableRBD`
  component's `"calendar"` policy (simulated, as before).
- The maintenance README's UC-43, and the maintenance guide's "Shutdown
  policies on real dates" with seven examples.
- **Fixed dates are never averaged: a dated window, then the long run.**
  A site with fixed dates (turnarounds on 3 Mar 2027 and 9 Sep 2028)
  takes the route `"dated_then_long_run"` unless a horizon is given: from
  now to the last fixed date every shut, the recurring kinds' too, is on
  its real dates, and after it only the recurring shuts remain, their
  long-run average cost a year (by the route they take on their own;
  `method` applies to them) valuing everything beyond, with no horizon or
  discount to choose. The result says so ("Dated window to 9 Sep 2028,
  then the long-run average: ..."), gives the rule in two phases (each
  fixed date's own threshold in `rule.dated`), the long run's figure as
  `cost`, the expected cost to the window's end as `dated_cost`, and
  `dated_until`, `long_run_route` and `long_run_solver` (also on
  `Shutdowns.route`). `dated_until=` extends the window past the last
  fixed date. `Shutdown(..., dates=[...], then_every="4 years")` keeps
  the known dates and then recurs at that gap from the last, stated on
  the result. The averaged route now spreads the recurring shuts only
  (it averaged fixed dates over the gaps between them before this
  release); `calendar_policy_cost` and `compare()` price a rule the same
  way (`RuleCost.dated_cost`), and `optimal_next_replacement(..., site=)`
  sees the fixed dates ahead.

### Changed

- RePyability needs surpyval 0.28 or later (it was 0.27). A Bayesian
  fit's quantile at 0 is surpyval's own now (RePyability's correction for
  an offset or zero inflation is gone; surpyval 0.28 gives the same
  values), and unit labels are always compared as units (`"h"` and
  `"hours"` agree), with no text comparison for older surpyval.
- A Bayesian fit as a life (`PosteriorPredictive`) takes `sf`, `df` and
  `hf` from the fit itself too, as `ff`, `Hf` and `qf` already were, so
  a posterior of more than 2,000 points is read from surpyval 0.28's
  cached table: within 1e-6 of the full sum relative (1e-5 for `df` and
  `hf`), many times faster. `fit.predictive_table = False` gives the
  full sum. Its quantile with an offset, a limited failure population or
  zero inflation is now the fit's own as well (RePyability's inversion
  is gone, so this release needs surpyval 0.28); at `p = 0` it is where
  the predictive starts (0 with zero inflation, else the smallest
  offset), not the fit's point offset.

## [0.18] - 2026-11-14

Schedules on the calendar, and units. A new module,
`repyability.schedule`, connects model time to dates as plain
calculations (it takes dates and rules from the caller, never reads the
clock and stores nothing): calendar rules (every so many days, weeks,
months or years, weekday patterns, given dates, seasons and excluded
dates); operating plans (runs, shifts, rosters, rates or all the time)
layered specific over general, so a specific part is used where it
covers and the general plan only fills the time it leaves; the map
between dates and operating hours (or any other meter) both ways; tasks
falling due on dates, by the calendar, by use or whichever comes first;
and a part's failures and costs, and a repairable system's events, by
calendar month (or day, week, quarter or year). Diagrams now read their
models' unit labels: one whose models name different units warns, naming
the blocks, and results carry the unit. RePyability still needs surpyval
0.27; `UsageForecast.life_at_usage` takes a life on two clocks, which
surpyval 0.28 will bring.

No number RePyability gave before changes. Removed: the demonstration
test functions deprecated in 0.17 (use `surpyval.test_planning`).

### Added

- Diagrams read their models' unit labels (surpyval's `unit=`, kept as
  `model.unit`). A `NonRepairableRBD`, `RepairableRBD` (lives and repairs
  alike), `FaultTree`, `Network` or `PhasedMission` whose models name
  different units, such as one block in hours and another in days, is built
  with a `UserWarning` naming the blocks and their units: RePyability
  converts nothing, so its answers would mix the two. Models with no unit
  say nothing, so diagrams of unlabelled models are as before. Labels are
  compared as units with surpyval's `same_unit` (`"h"`, `"hrs"` and
  `"hours"` agree), public from surpyval 0.28; with surpyval 0.27 they are
  compared as text.
- The diagram keeps its models' unit as `unit` (in its printout and its
  `to_dict()`), and the results its methods return carry it as
  `model_unit`, in their `to_dict()` too. Both are `None` when the models
  name no unit or name different ones.
- **`repyability.schedule`: schedules on the calendar.** RePyability now
  connects model time to dates, as plain calculations: it takes dates
  and rules from the caller, never reads the clock and stores nothing.
  The first part:
  - `Recurrence`: which dates a rule gives. `Recurrence.every(n, unit,
    anchor)` (days, weeks, months or years; months and years keep the
    anchor's day, a shorter month's last day), `weekly` (named weekdays,
    every n weeks), `monthly` (a day of the month, or its first to fifth
    or last to fifth-from-last weekday, every n months), `yearly` (a date
    or a weekday pattern in a named month: the first Tuesday of
    November), and `on` (given dates). Every rule takes `season=` (a
    `Season` of months or of days of the year), `excluding=` (dates or
    ranges), `moved=` (an excluded date skipped, or moved to the nearest
    day before or after) and `short_months=`. Its `dates(start, end)`
    include both ends; `on_or_after`, `after`, `includes` and `number`
    ask about one date; `notes` lists the months a fifth weekday or a
    short month skipped and the dates excluded or moved; `describe()`
    says the rule in plain words; `to_dict`/`from_dict` save it (and read
    a work package's cadence or a task's interval as earlier tools
    stored them); `to_rrule()` writes it as iCalendar text.
  - `Task`: when a task falls due by a rule, with a second limit
    (`also=`, whichever comes first), when it was last done, crew visits
    it waits for (`visits=`) and a tolerance; an interval counts again
    from when the task is done, a pattern keeps its own dates
    (`resets=` overrides). `Task.due(start, end)` returns a `TaskDue`:
    the dates, which limit set each, when each is done and how late, the
    count, cost and hours, and notes in plain words.
  - `work_by_period(tasks, period, start, end)`: the tasks, hours and
    cost in each day, week, month, quarter or year (`WorkByPeriod`).

  The use cases are in `repyability/schedule/README.md`, and the guide
  has a page, "Schedules on the calendar".
- Duty plans: `repyability.schedule.DutyPlan` says how equipment runs,
  from concrete runs (`Runs`), a repeating week (`Shifts`), a roster
  (`Roster`), a general rate or a range of rates (`Rate`: 3 h a day, 15 h
  a month, 2 to 4 h a day) or all the time (`Continuous`), with seasons,
  outages, a utilisation, other meters (starts, per hour, per run, or a
  rate of their own) and a time zone (real hours across daylight saving).
  A plan is a background with specific parts on top, used where they
  cover; the background applies only to the time they leave
  (`fill="pro_rata"`, or `"top_up"` for a budget), so no duty is made at
  the handover. Overlapping parts are refused, naming both. Every part
  and plan saves with `to_dict()`/`from_dict()`.
- `DutyPlan.forecast` gives a `UsageForecast`, the map between moments
  and meter readings both ways: `at`, `when` (with the stop before and
  after a mid-run moment), `due`, `by_period`, `model_time` and
  `moment`, `duty`, `rate` and `schedule`, and which layer each stretch
  came from (`describe`, `stretches`). `UsageForecast.calendar` is the
  identity map, for no plan.
- Limits by use on tasks: `Task(every=Usage(2000, "hours"),
  last_done_reading=...)`, alone or with a calendar limit (whichever
  comes first), with `task.due(..., usage=forecast)` and
  `work_by_period(..., usage=)`; `TaskDue` gives each due moment, reading
  and the stop after it.
- Failures, events and shuts on the calendar, through the map (the
  existing model-time methods, asked from dates, their answers labelled
  with dates; no new probability):
  - `failures_by_period(part, usage, period, age=)`: a `NonRepairable`
    part's expected failures, cost, chance of at least one failure and
    the range (5th to 95th percentile, 90% two-sided) in each day, week,
    month, quarter or year (`FailuresByPeriod`), from
    `NonRepairable.cost_by_window` and `failures`, run to failure or
    under a policy (`every=`, `resets=`, `calendar=`). The model's unit is
    read from its label (`unit="h"`, `"days"`), or given as `unit=`.
  - `events_by_period(rbd, usage, period, state=)`: a `RepairableRBD`'s
    expected events in each calendar period (`EventsByPeriod`), from
    `expected_events_by_window`; `cost=True` adds `cost_by_window`.
  - `Opportunity.from_recurrence(name, cost, rule, start, end, unit=,
    usage=)`: dated shuts as an opportunity on a part's model time
    (operating time through `usage=`, or calendar time), for a
    `Calendar`.
  - `shutdown_spec(rule, start, end, duration=, ...)`: shuts on dates as
    a `RepairableRBD` shutdown at given times (simulated; the exact
    methods take shuts on a period).
  - `UsageForecast.life_at_usage(model)`: a life on two clocks
    (surpyval 0.28's `EquivalenceModel`) at the plan's starts per
    operating hour.
- `TaskDue.notes` says when one of a task's two limits set none of the
  dates, and how far behind it was ("the hours limit would not have been
  reached until 4 Apr 2028, about 4.7 months later").

### Changed

- **python-dateutil (2.8.2 or later) is a dependency of its own**, for
  the schedule module's date arithmetic. Every install had it already,
  through surpyval's pandas.
- **tzdata is required on Windows**, for the duty plans' time zones
  (the standard library's zoneinfo; macOS and Linux have a zone database).

### Removed

- **The demonstration test functions and `DemonstrationPlan`**,
  deprecated in 0.17: `demonstration_sample_size`,
  `demonstrated_reliability`, `demonstration_test_multiple`,
  `demonstration_pass_probability`, `demonstration_plan`,
  `mtbf_test_time`, `demonstrated_mtbf`, `mtbf_pass_probability` and
  `mtbf_demonstration_plan`, with the module `repyability.demonstration`
  and the guide's "Demonstration testing" page. Test planning is
  surpyval's: `surpyval.test_planning` has the same functions under the
  same names (give `alpha_ci=1 - confidence`, by keyword, where these
  took `confidence`). 0.18 deprecates nothing.

## [0.17] - 2026-11-14

surpyval 0.27, and maintenance in model time. A `RepairableRBD` takes
shutdowns, tasks counted in running hours, preventive maintenance that
restores a unit only partly, and replacement on condition by a measured
level; it splits the downtime into planned and unplanned and gives the
failures a plan avoids (`maintenance_effect`), a plan against its outage
log (`plan_vs_actual`), the net present value of a plan (`expected_npv`),
the time to the first failure, and the expected events and costs by
window. A `NonRepairable` gives the numbers behind each maintenance
decision for a failure mode, from new or from its state. A phased mission
can be drawn from one diagram with a model per phase, a Bayesian fit is a
block with its credible band carried to the system, and stress-strength
interference is new, as is where a safety function's PFDavg comes from
(`pfd_breakdown`, each component's and common-cause group's share). A
part's cost over a window, and its spread, can follow a calendar policy
of opportunistic replacement, and replacement on condition by a measured
level starts from a state. RePyability is tested against surpyval 0.27
and needs it: 0.27 removes no name and deprecates nothing RePyability uses,
and the fitted models RePyability takes give the same values. Every
repair model surpyval fits is a repairable block (G1, ARA and ARI
simulated, Cox-Lewis exact), as is any surpyval model with a life's
functions (a Royston-Parmar fit, a regression at a unit's covariates)
and a Bayesian fit with an offset or shares; a repairable block's
covariates can follow a schedule over the system's time; common-cause
groups take tests and repairs of any length and start from the members'
states; standby arrangements of Exponential units are exact by their
Markov chain (warm standby, spares that fail to start, imperfect
switching), and a phased mission takes warm standby and spares that fail
to start, exactly where its blocks are Exponential; fault trees take NOT
gates (prime implicants), the dynamic gates PAND, SPARE, SEQ and FDEP,
and export to Open-PSA. `"fit"` uncertainty draws every fitted kind of
block, a `JointNode` takes surpyval `Measurements`, and
`RepairOrReplace` says whether to repair a unit again or replace it, from
a joint frailty model. RePyability now imports only surpyval's public
interface. The demonstration test functions are deprecated for
`surpyval.test_planning`'s, and 0.18 removes them. Nothing was
deprecated in 0.16, so nothing is removed.

Behaviour changes: surpyval 0.27 is required; `Repairable` refuses the
surpyval models whose count of failures it misread (a joint frailty
model, a regression, a cause-specific process); `"fit"` uncertainty now
draws every fitted kind of block (a regression, degradation process,
mixture, Royston-Parmar model or repairable-unit process was held at its
fit), and an offset fit's draws include its offset; the nine
demonstration functions warn (a `FutureWarning`). Numbers that change on
purpose: the uncertainty bands of diagrams holding those fitted kinds
widen to include their fits' uncertainty (the narrower bands understated
it), and an offset fit's band carries its offset's; a seeded
`RepairableRBD` run with a surpyval `MixtureModel` life draws it with
the mixture's own quantile, so its numbers can move in the last digit or
two (about 1e-16 relative: a mean availability of 0.9797765460669154
becomes 0.9797765460669152); a Bayesian fit's predictive `ff`, `Hf` and
`qf` are the fit's own, equal to 0.16's to about 1e-14 relative; the
demonstration functions' probabilities, test times and bounds are
surpyval's, equal to 0.16's to within 2e-15 relative (sample sizes,
failures and plans exactly); a `StandbyModel` of Exponential units that
was worked out numerically is now exact, its reliability and mean moving
by up to about 1e-5 (1e-4 for two different units operating); with a component replaced on condition by
its level, `availability()` and `cost()` give the exact expected values
as their means by default (the liner example's quoted mean moves); a
seeded run from the state of a unit repaired imperfectly now draws from
the unit's own stream, so its numbers differ from 0.16 (and are now
reproducible), as does a seeded run with a repair given a Royston-Parmar
fit, a regression at its covariates or a destructive degradation model
(now drawn from the component's stream).
Every other seeded result is unchanged.

### Added

- `NonRepairable.cost_distribution()` and `cost_by_window()` take a
  calendar policy, `calendar=` (the `CalendarPolicy` of
  `optimal_calendar_policy`: at each opportunity, replace the part if it
  is at least that time's threshold age): a part's cost over a window
  from its state, and in each of a run of windows, with its spread, under
  the policy found to be cheapest over a calendar of shuts. Planned
  replacements are priced by their opportunity, and the outcomes count
  them by kind (`outcomes()` gives `"planned": {kind: count}`; the
  results' new `kinds`, `kind_prices` and `kind_outcomes`). Numerical by
  default, to the `precision` reported: on a grid of half the policy's
  step, each count's renewals in the window passed on to the counts with
  one more event (failures by a convolution cut at each renewal's planned
  time), checked against the policy's own step; simulated with
  `method="simulate"`. A policy worked out by integration has no grid
  and is simulated only.
- **Where a safety function's PFDavg comes from**:
  `RepairableRBD.pfd_breakdown()` returns a `PFDBreakdown`, the long-run
  unavailability (for a periodically tested protective function, its
  PFDavg) split into each component's share and each common-cause
  group's, adding up to it. The common-cause share is what the PFDavg
  would fall by without the shared causes (split among several groups by
  their Shapley value); the rest, the PFDavg without them, is shared
  among the components by their Aumann-Shapley value at each time of the
  tests' period (each term of the system's unavailability shared equally
  among its components, so a redundant pair splits its coincident
  downtime half and half). Exact or numerical as `mean_unavailability`
  is, with up to eight groups; checked against the exact integrals of
  1oo1, 1oo2 and 2oo3 voting with and without a beta factor, IEC
  61508-6's simplified equations and the simulation. See the guide's
  "Where the PFDavg comes from".
- Common-cause groups in a `RepairableRBD` with tests and repairs of any
  length, and from the members' current states. A tested member's test or
  repair may now be any surpyval parametric model (a Weibull repair, a
  lognormal test), not only none, a fixed time or an exponential one, and
  an exponential test with a fixed repair is taken too: the group's chain
  follows a length that is neither fixed nor exponential on pieces of the
  time since the member's test, each at constant rates that keep the
  member's chance of being in its test, or its repair, exact at the
  pieces' ends (refined until a rate held constant follows it within the
  piece to 1e-5). The fixed and exponential lengths stay exact. A test
  and repair that can run into the member's next test (but for a chance
  below 1e-12) is refused, saying to simulate. The values over time
  (`point_availability`, `mission_availability`, `expected_events`, the
  importance measures over time, ...) now start from the members' states
  (`state=`): a member up since it was last tested or put into service
  (it may have failed since, unseen, by its own cause or a shared one), a
  member down in a repair under way, or every member in the group's long
  run (`state="stationary"`, whose values over time repeat the long run's
  every period). The simulations start from the same states: a member's
  own cause's life from when it was last known up, and, for each shared
  cause, when it last struck before 0, from a new stream (`CAUSE_START`).
  Refused: some members of a group in their long run and others not, a
  member with a life of its own (a `level` or `model`), and a member down
  whose found failures are repaired at once. `analysis_routes()`, the
  README's table and the guide say so. Seeded results are unchanged (the
  new stream is drawn only by runs from such states, which were refused).
- Covariate schedules on a `RepairableRBD`'s blocks. A component spec
  takes `"covariates"`, a surpyval `StepSchedule` on the diagram's clock
  (from 0, open-ended or cyclic), with a fitted regression model as its
  `"reliability"`: a load that steps between levels over the system's
  time. The schedule is the system's, not the unit's: each unit's life is
  drawn from when it is put into service, at the covariates in force as
  it ages, and its repairs and tasks reset its age as for any block while
  the schedule runs on. Proportional and additive hazards take the hazard
  at the unit's age and the covariates in force (`Hf(b, Z) - Hf(a, Z)`
  over a step), with Kijima repair and partial restoration too;
  accelerated failure time and accelerated life take the cumulative
  exposure model (no virtual age, as their clock changes speed);
  proportional odds is refused. Each life inverts the cumulative hazard
  along the steps, to the last bits within its step, one uniform from
  the block's own stream (seeded runs repeat). Only the simulations take
  such a block (`availability`, `cost`, `simulate_timelines`, in
  Python); the exact and numerical methods refuse it, saying so, as
  `analysis_routes()` reports, and a duty, a standby or common-cause
  group, replacement on condition by a threshold and a shutdown that
  stands the block still are refused with it. Saved and loaded with the
  diagram. A `NonRepairable` given a regression model says where
  schedules go. See the guide's "Covariates that change over time".
- Standby arrangements that had no exact answer. A `StandbyModel` of
  Exponential units is exact whatever it holds: units of different
  rates, any `k`, any `dormancy_factor` (warm standby with two or more
  units operating, cold standby of three or more different units
  operating) and spares that may fail on demand, by a Markov chain of
  which units are left, followed by uniformization (each probability, of
  working or of having failed, to full precision however small). Spares
  may now fail on demand in warm and hot standby too, where
  `switching_probability` raised `NotImplementedError`, and in two ways:
  `switching_probability`, a switch that fails and ends the arrangement
  then, and the new `start_probability`, a spare that fails to start, is
  lost and passed for the next at once (one value, or one per spare). The
  numerical methods take both: cold standby with one unit operating (a
  spare that may fail to start is one of life 0 then), cold standby of
  identical units (the renewal counts weighted by the chance that that
  many spares switch in and start), cold standby of two different units
  operating, and warm or hot standby with one unit operating (the
  recursion over the switch-ins). What has neither, units not all
  Exponential in warm standby with `k >= 2`, hot standby with `k >= 2`
  and spares that may fail, or cold standby of three or more different
  units operating, is simulated as before, and its refusal now says why
  and what would make it exact or numerical; a chain of more than 200
  states (many different units, warm) is simulated, saying so. Its draws
  play the spares' switches and starts out with a uniform each, seeded
  and replayed alike one draw at a time or in a diagram's blocks. A
  `start_probability` saves with the diagram (and only when it is not 1,
  so what earlier versions saved is unchanged).
- Tasks counted in running hours (UC-26). A `"preventive"` or
  `"inspection"` spec takes `"basis"`: `"calendar"` (the default, as
  before) or `"operating"`, the block's operating time. On a block with a
  `"duty"` `d`, a task every `N` operating hours is every `N / d` on the
  calendar: its times (a task's `"interval"` and `"opportunity"`, a
  test's `"interval"`, `"offset"` and `"full_test"`) are divided by the
  duty when the diagram is built, so every exact method, both engines and
  the planned split take it as they take a schedule given on the
  calendar, to the last bit. The spec keeps the operating hours and the
  basis: saving, the levers, `with_intervals` and the interval choices
  (`optimal_replacement_intervals`, `optimal_inspection_intervals`) take
  and give the intervals in operating time. Refused: `"operating"` with no
  duty, at a shutdown, or under a `"calendar"` policy. Seeded results are
  unchanged.
- Planned against unplanned downtime, and the failures a plan avoids
  (UC-25). The system is down *unplanned* when it would still be down
  with every planned task, test and shut in progress finished (its
  structure, with every block in planned work counted as up, is down),
  and *planned* otherwise; a block that has failed is down unplanned,
  also while a shut holds it. `RepairableRBD.maintenance_effect(t=None,
  state=..., method=None)` (and `MaintenanceEffect`) gives the split of
  the downtime and of the lost production (and the blocks' own downtime
  costs), and the failures, downtime and cost with the plan and against
  running to failure (no `"preventive"`, shutdowns or maintenance groups;
  tests of hidden failures kept), in the long run or over a window from a
  state: exact where both diagrams' values and the split are (plain
  units, age and block replacement and replacement on condition with a
  time to maintain, tests that take time, shuts on a period, nested
  RBDs), otherwise simulated from one seed, with the paired standard
  errors of the downtime and cost saved. `ExpectedEvents` and
  `EventsByWindow` gain `system_planned_downtime`,
  `system_unplanned_downtime`, `node_planned_downtime` and
  `node_unplanned_downtime` (None where the exact methods cannot tell
  them apart: planned outages with limited repair crews or common-cause
  groups); `AvailabilityResult` gains `system_planned_downtime` and
  `system_unplanned_downtime` (totals over the simulations, as
  `system_downtime` is), and `CostResult` `lost_production_planned` and
  `lost_production_unplanned` (the simulations' own means), both engines
  following the split path by path and agreeing to the last bit. Existing
  fields and seeded results are unchanged, and a diagram with no planned
  outage does no extra work.
- Shutdowns (UC-23): `RepairableRBD(..., shutdowns={name: spec})`, each
  an outage every `"period"` from its `"offset"` (or at given
  `"times"`) lasting a fixed `"duration"`, that holds its `"scope"` (by
  default the whole system) off line, at a `"cost"` per shut; idle
  blocks in scope keep ageing, or with `"idle_ageing": False` stand
  still. The work is given on the block: `"preventive": {"shutdown":
  name}` renews it at every shut (or, with the new `"older_than"`, only
  once that old; with `"policy": "condition"`, on its condition; with a
  `"restoration"`, partly), and `"inspection": {"shutdown": name}` tests
  it there, each translated into the block replacement or inspection it
  is, on the shut's calendar (block replacement gains an offset, which
  numba's loop takes too). Shuts on a period are exact or numerical
  where the blocks fail independently (the long run, the values over
  time, the expected events, costs and NPV, the levers); shuts at given
  times, a restoration at a shut and blocks tied together by crews,
  common causes or maintenance groups are simulated, in Python (numba's
  loop runs shuts that take no time and cost nothing). The results count
  the shuts (`shutdowns` in `ExpectedEvents`, `EventsByWindow` and
  `AvailabilityResult`), and the costs have a new category,
  `"shutdown"`, appended to the categories (so each engine's array of
  costs by category is one longer; the others keep their places). The
  importance measures, capacities, first failure, spares, allocations,
  parameter uncertainty, interval searches, `plan_vs_actual`, the crews'
  chain and stepping a simulation by hand refuse a diagram with
  shutdowns, in plain words, for now. Saved and loaded with the diagram.
  Outages at given times (UC-24) are simulated; their exact cost by
  window and NPV are open.
- Public, documented versions of values that were reachable only through
  private calls (the private ones keep working as they were):
  - `RepairableRBD.node_action_rates()` (and `NodeActionRates`): each
    component's corrective and preventive actions per unit time in the
    long run, its availability worked out within (repair crews, standby
    groups and held nodes included).
  - `RepairableRBD.crew_jobs()` (and `CrewJob`): the jobs the repair crews
    work on, a standby group's units each a job.
  - `RepairableRBD.crew_states()` (and `CrewStates`): with limited repair
    crews, each node's availability in each state of their Markov chain,
    and the states' long-run probabilities.
  - `RepairableRBD.replacement_cycle(node)` (and `ReplacementCycle`): the
    renewal cycle of a component under block replacement or replaced on
    condition.
  - `RepairableRBD.simulation_samples()` (and `SimulationSamples`): each
    simulation's availability and running cost, every draw from a stream
    named by its component (common random numbers), with held nodes and a
    seed or an entropy; and `seed_entropy(seed)`, the entropy a seed
    makes.
  - `RBD.junctions()` and `RBD.core_structure()` (and `CoreStructure`):
    a diagram's perfectly reliable drawing nodes, and the part of it that
    does not reduce to modules, repeated components kept in it.
  - `model_parameters(model)` (and `ModelParameters`): a parametric
    model's parameters, names and ranges, and `build(values)` to rebuild
    it with them moved.
  - `FaultTree.conditional_probabilities(t)` (and
    `ConditionalProbabilities`): the top event's probability, and given
    each basic event occurred and not.
- `NodeState.level` and `NodeState.model`: a unit's own life in a state.
  `level` is the degradation level measured now on a unit whose life is a
  surpyval Wiener or gamma degradation process: its life from now is the
  first passage from that level to the failure threshold, and its `age`
  stays its operating time (it conditions the life no further, the
  processes' increments being independent of their past). `model` is a
  life model of the unit's own (refitted to it, or a joint model's
  prediction from its readings), used instead of the node's for the unit in
  service now; in a `RepairableRBD` its replacements have the node's life
  again. Both are taken by `NonRepairableRBD.sf_given_state`,
  `remaining_life`, `mean_residual_life` and `importances_given_state`,
  and by a `RepairableRBD`'s exact analyses and simulations from a state,
  for a unit on its own or on age or block replacement; the rest (tested,
  imperfectly repaired, duty-cycled, grouped units, replacement on
  condition, the crews' and first failure's Markov chains) refuse them as
  not worked out yet. See the guide's "A measured level" and "A unit's own
  model".
- `operating_schedule_value()` (and `ScheduleValue`): what one unit run on
  an operating schedule is worth over a horizon. The schedule gives, in
  model time from 0, each stretch's covariates and the value earned per
  unit of time up there; the unit's life is a fitted surpyval regression
  model, so a unit put in at time `v` lives along the schedule from `v`
  (`sf_tvc`), and each failure costs `failure_cost` and a down time while
  a new unit is put in. Returns the NPV with the value and the failures'
  cost apart, the expected failures and time up, the undiscounted totals,
  the equivalent annual cost and a table by stretch. Numerical, with no
  simulation: a renewal equation whose life depends on when each unit
  was put in, solved on a grid halved until it agrees with its halving to
  a tolerance. `best_switch_time()` (and `SwitchTime`) finds the switch
  time between two ways of running that maximises the NPV, with the NPV
  of never switching and of switching at once, and the scan behind it.
- `PhasedMission.from_diagram(rbd, phases)`: a mission drawn as one
  diagram, each phase (`MissionPhase(name, duration, blocks=..., k=...)`)
  setting how its blocks behave: `"working"` (the default), `"standby"`
  (idle until the phase's structure needs it, called on in the order the
  phase names them; cold by default, warm with
  `BlockSetting(state="standby", dormancy_factor=f)`, ageing at `f` of
  the clock while idle and able to fail there, found failed when called
  on; and starting with `start_probability`, by default 1, a failed start
  a failure on demand, the next spare then called on, as a
  `StandbyModel`'s `dormancy_factor` and `start_probability` behave),
  `"guaranteed"` (ages but
  cannot fail in the phase) or `"not_needed"` (taken as working by the
  phase, while it ages and can fail), the covariates of a regression block
  in the phase (`BlockSetting(state=..., covariates=...)`, age carried
  over as along a step schedule), and the k of a vote. Missions with no
  block on standby are exact (the Esary-Ziehms segments, 1 in a
  guaranteed phase). With standby they are exact where every block's
  life has a constant failure rate in every phase (exponential lives, an
  exponential regression at each phase's covariates): a Markov chain over
  the blocks' states (running, idle, failed), carried through the phases
  with the take-overs, switching and dormancy as the simulation plays
  them, up to `_mission_chain.MAX_STATES` (20,000) states a phase, which
  gives the reliability, each phase's failure probability, the
  reliability over time, the take-overs and the drivers. Otherwise
  simulated (one simulation across the phases). `analysis_routes()` says
  which. A simulated `summary()` carries a confidence band about its
  reliability over time (`lower`, `upper`: Wilson's interval at each
  time, at `confidence`).
- `PhasedMission.reliability_over_time(t)`, `failure_drivers()` (the fall
  in each phase's failure probability if a block never failed, exact or
  with common random numbers) and `summary()`, the whole mission at once
  from one run (`MissionSummary`, `MissionPhaseSummary`,
  `MissionDrivers`).
- `BlockSetting(model=...)`: a block's life model in one phase of a
  mission drawn as one diagram, in place of its node's (a pump in its
  start-up phase, say), without drawing a second block. The block keeps
  one clock and one budget of hazard: entering the phase at age `a` it
  uses `H(a + d) - H(a)` of the phase's model, its age carried into the
  next phase. The model is checked as one the node could have been given;
  it goes with every state, exact without standby and simulated with it,
  and the summary's settings hold it in its saved form. A phase's
  covariates are now the special case of it (the node's regression model
  at them), worked out by the same per-phase lives.
- A surpyval Bayesian fit (`fit_bayes`, or `BayesianParametric.from_draws`)
  as a life: a block of a `NonRepairableRBD`, a `NonRepairable` (and the
  maintenance calculators on it) and a `RepairableRBD` component's life or
  repair time take the fit as it is. Its life is the posterior predictive,
  the survival at each posterior point averaged with the points'
  probabilities (equal for draws; the Lomax in closed form for an
  Exponential with a Gamma posterior), as the new `PosteriorPredictive`:
  each function to its own precision (`ff` averaged, not `1 - sf`), its
  quantile by inverting the mixture, its mean the points' means averaged,
  and its draws a posterior point and a life from one uniform, so seeded
  simulations stream it and both engines take it. It saves with the
  diagram (the fit's own `to_dict()`, its posterior whole) and pickles.
  Its credible band is carried to system results (see below). A fit of
  a discrete distribution is refused. A surpyval Bayesian fit
  is no longer taken for its distribution at the posterior medians by the
  model probes (`distribution_name`).
- Any surpyval model with a life's functions is a repairable block, taken
  by what it can do rather than by its class. A `RepairableRBD`
  component's life or repair, and a `NonRepairable`'s (with the
  maintenance calculators on it), takes any surpyval model whose `sf`,
  `ff`, `df`, `hf`, `Hf`, `qf` and `mean` work with times alone: newly a
  Royston-Parmar fit, a regression at one unit's covariates
  (`regression.at(Z)`, surpyval's `LifeAtCovariates`: a proportional
  hazards, accelerated failure time, proportional odds, distributional,
  zero-inflated or mixture-cure fit there) and a destructive degradation
  model, where before a life had to be a distribution, a mixture, a
  Bayesian fit or a degradation process. The exact methods integrate it
  through its functions, and the simulations draw it through its quantile
  function from the component's own stream, so a seed gives the same run
  on either engine and it can start part way through a life. A share
  that never fails (a cure model's) is up for good in the long run. It
  saves with the diagram in surpyval's own format (a regression at its
  covariates as the regression and the row), in a `NonRepairableRBD`
  too. Still refused, now saying which function is missing and why: a
  regression without its covariates (the message names `model.at(Z)`;
  as a repair it was taken and failed with a `TypeError` in the
  analysis), a Cox model at its covariates and non-parametric estimates
  such as `CompetingRisks` (their curves end at the data, so they have
  no mean), and a joint model's prediction. Seeded results of a repair
  given one of these models (taken before, drawn with the model's own
  `random` from numpy's global generator) now come from the component's
  stream, so they differ from before (and are now reproducible); every
  other seeded result is unchanged.
- A Bayesian fit with an offset, a limited failure population or zero
  inflation (`fit_bayes(offset=True)`, `lfp=True`, `zi=True`, or draws
  with `gamma`, `lfp_p` or `f0` columns) is a life too, where it was
  refused: each posterior point is its own model, its functions are the
  fit's own, a draw inverts the point's model (0 dead on arrival, `inf`
  never failing), its share that never fails is the points' `1 - lfp_p`
  averaged, and its credible band draws each point with its offset and
  shares. A fit of a discrete distribution is still refused.
- A Bayesian block's credible band, carried to the system's result. The
  parameter-uncertainty methods (`NonRepairableRBD.sf_uncertainty`,
  `mean_uncertainty`, `time_to_reliability_uncertainty`,
  `bx_life_uncertainty`, `uncertainty_importance` with `method="sobol"`,
  and `RepairableRBD.mean_availability_uncertainty`,
  `point_availability_uncertainty`, `mission_availability_uncertainty`,
  `expected_cost_rate_uncertainty`, `uncertainty_importance` with
  `method="sobol"`) take `"fit"` for a block (a life or a repair) given a
  Bayesian fit, and draw it by default: each draw a posterior point picked
  by its probability (grid points by their unequal weights, none thinned;
  a conjugate posterior's parameter from its exact family), the block in
  that draw the plain distribution at that point. Its draws mix with the
  covariance draws of ordinary fits in the same draws, seeded as before;
  the point value stays the posterior predictive. Blocks given one fit
  object share one draw of its posterior, as blocks given one ordinary fit
  share theirs (`as_life` gives one `PosteriorPredictive` per fit object).
  `UncertaintyResult` has a new field, `band`: `"confidence"` (fits'
  covariances), `"credible"` (Bayesian fits' posteriors), `"given"`
  (distributions or lists of models given) or `"mixed"`, a band over more
  than one kind at once; `Network`'s uncertainty results say theirs too.
  The delta method of `uncertainty_importance` refuses a Bayesian block in
  plain words (a posterior has no one value of the parameters to move:
  `method="sobol"` takes it), as does a `{parameter: distribution}` for
  one. Results for diagrams with no Bayesian block are unchanged to the
  last bit.
- `RepairableRBD.expected_npv()` (and the `ExpectedNPV` result): the
  expected net present value of running a system over a horizon, from new
  or from a state. Exact, with no simulation: the discounted expected
  cost (each event at its own time, a scheduled replacement at its exact
  time) less the discounted value earned (`value_rate` per unit time)
  while the system works, with the acquisition cost at the start. It gives
  the equivalent annual cost (which tends to `expected_cost_rate` over a
  long horizon), the undiscounted totals, and a cash-flow table by period,
  category and component. Also in `analysis_routes()`.
- `RepairableRBD.plan_vs_actual()` (and the `PlanVsActual` result): a plan
  against what happened. The plan's expected cash flows to `now` beside
  those an outage log implies (one `Timeline` per component, from the
  start of the plan to `now`), priced with the diagram's own costs and
  discounted at the times they fell, and the variance by period, category
  and component; then the rest of the horizon valued from the components'
  states now, read off their logs where the diagram's rules let it (or
  given in `state=`), and the plan's value with what happened so far
  beside its original value. Costs the log does not determine (tests that
  find nothing, a hidden failure's repair, set-up and acquisition costs,
  ...) are compared on neither side, listed with the reason. Exact, with no
  simulation. Also in `analysis_routes()`.
- `NonRepairable.age_replacement_value()` (and `AgeReplacementValue`): the
  present value (Fox, 1966) and equivalent annual cost of replacing a part
  at an age or at a failure for ever; undiscounted it is `cost_rate`.
- Stress-strength interference: `stress_strength` (the chance a strength
  exceeds a stress, `P(strength > stress)`, from two fitted models; closed
  forms for Normal, LogNormal, Exponential and common-shape Weibull pairs,
  quadrature otherwise, `n_loads` independent applications of the stress,
  `method="simulate"` and parameter-uncertainty bounds) and
  `stress_strength_over_time` (a strength model given for each age). Both
  models must share one unit, which is not checked.
- The numbers behind each maintenance decision for a failure mode, in model
  time: `run_to_failure`, `scheduled_replacement`, `failure_finding` (with
  `optimal_failure_finding_interval`, by a target on the mean unavailability
  or by cost) and `on_condition` (with `optimal_on_condition_interval`).
- Maintenance from a part's state, in model time (`NonRepairable`):
  `compare_replacement_options` (replace as planned, now, deferred, moved
  to a shut, or skipped, as present-value costs, extending
  `skip_next_replacement`), `renewal_forecast` (a part renewed at every
  service: the chance it fails before each, expected failures, renewals
  and cost over a window, against running to failure and the best age
  replacement), and the calculators `delay_effect`,
  `cost_of_waiting_for_visit`, `cost_of_missed_visit` and `slack_effect`
  (the risk and cost of a replacement done late), with
  `optimal_layered_visits` and `layered_cost_rate` (the best visit
  interval and depth ratio of a layered package of visits).
- `Repairable.overhaul_replace_cost_rate()` and
  `optimal_overhaul_replace_policy()` (and the `OverhaulReplacePolicy`
  result): a two-level policy that repairs failures minimally, overhauls
  every `interval` (taking off part of the unit's age) and replaces the
  unit after `cycles` periods. The long-run cost rate is exact for an
  analytic (`cif`) model.
- `RepairableRBD.first_failure_sf()` and `mean_time_to_first_failure()`: the
  probability that the system runs to `t` without a failure, and the mean
  time to its first failure, which differ from a non-repairable diagram's
  when repairs can come before the first system failure. Exact for series
  structures (any lives) and for exponential lives and repairs (any repair
  crews; a Markov chain with the system-down states absorbing, followed by
  uniformization), from new or from the components' states; the rest is
  simulated on request with `method="simulate"`.
- `RepairableRBD.expected_events_by_window()` and `cost_by_window()` (and
  the `EventsByWindow` and `CostByWindow` results): the work (each
  component's replacements, repairs and tests; the system's failures and
  planned outages) and the cost expected in each of a run of consecutive
  windows from the system's state now, each window's own and exact; the
  cost's spread in each window is simulated, from one seeded set of
  histories. Also in `analysis_routes()`.
- `RBD.structure_summary()`, `count_minimal_path_sets()` and
  `count_minimal_cut_sets()` (and the `StructureSummary` result): the
  number of components, modules, how deeply they nest, the size of the
  core that does not reduce, and the numbers of minimal path and cut sets,
  counted without listing them. These make public what callers had to
  reach through the private `_decomposition()`.
- Replacement on condition by a measured degradation level (`"preventive":
  {"policy": "condition", "level": ...}` on a Wiener or gamma process
  life) is numerical, from new, where it was simulated only: the long
  run (`mean_availability`, `expected_cost_rate`, the importance
  measures, the sensitivities and allocations) and the values over time
  (`point_availability`, `expected_events`, `expected_cost`,
  `expected_npv`, `mission_availability`). Between inspections the level
  is a Markov process, so the unit is followed from one inspection to the
  next by the distribution of its level on a grid of levels, as
  replacement on condition by age follows its ages; the long run is the
  interval this settles into. A Wiener process with no drift towards its
  threshold is refused. `analysis_routes()` says so.
- Replacement on condition by a measured degradation level (`"preventive":
  {"policy": "condition", "level": ...}` on a Wiener or gamma process
  life) starts from a state, where it was refused: a level measured now
  (`NodeState(level=..., since_scheduled=...)`), a unit new on its
  calendar's phase, one in a repair or a replacement, and (for the exact
  values) the long-run state, `"stationary"`. The values over time
  (`point_availability`, `expected_events`, `expected_cost`,
  `expected_npv`, `mission_availability`, the conditional runs and
  `plan_vs_actual` given the state) follow the level's distribution from
  the state to the first inspection and on from there, numerically; the
  simulations (`availability`, `cost`, `simulate_timelines`) start from
  it too, the unit's first inspection reading its level from the one
  measured. An age alone is refused there (it does not give the level),
  as is a model of the unit's own.
- `NonRepairable.cost_distribution()` (and the `CostDistribution`
  result): what a part's maintenance costs over a window from its state
  now, with its spread, under run to failure, age replacement or block
  replacement. It gives the chance of every number of failures and
  planned replacements in the window, and so of every cost, with the
  mean, standard deviation, percentiles, each outcome and the chance of
  exceeding a budget. Numerical by default, to a `precision` it reports
  (the counts' distribution worked out by convolutions on a grid sized
  from the life, checked against a grid twice as coarse), and simulated
  with `method="simulate"`. Replacements take no time.
- `NonRepairable.cost_by_window()` (and the `WindowCosts` result): a
  part's cost in each of a run of consecutive windows from its state now,
  with the same policies: each window's distribution of counts and cost,
  worked out through every earlier window (a failure in one renews the
  part for the next), the chance of each outcome (nothing, planned work
  only, one failure, several failures) and of exceeding a budget, and the
  whole span's own distribution. Numerical by default, simulated with
  `method="simulate"` (the windows of the same histories).
- Preventive maintenance that restores a unit only partly (UC-22): a
  `"preventive"` spec's `"restoration"`, Kijima's model and restoration
  factor `q` (0 as new, 1 as old as before; Kijima I takes away the share
  `1 - q` of the age gained since the last action, Kijima II scales the
  whole virtual age), given as a dict like `"repair"` or as a fitted
  surpyval `GeneralizedRenewal`. The unit keeps a virtual age, and its
  next life is drawn given it. `"replace_every": N` replaces the unit as
  new at every `N`-th task since it was last renewed, charged
  `"replacement_cost"` (by default the task's cost); only that task uses
  a spare. Under the age, block and condition policies (an inspection
  judges the unit by its virtual age); not with a calendar policy, a
  level or an opportunity. The simulations follow it, in Python, from new
  or from a state's `virtual_age`; the exact methods refuse it and say to
  simulate. `q` is a lever (`preventive.restoration.q`), and the diagram
  saves and loads with it. `q = 0` under Kijima II (or Kijima I with
  repairs that renew) is taken as no restoration, so its answers are
  today's.
- Every repair model surpyval fits is a repairable block. A fitted
  `GeneralizedOneRenewal` (G1), `ARA` or `ARI` given as a component's
  `"reliability"` is its life from new and a `"repair"` of `{"model":
  "process", "process": model}`, and the Python simulation steps the
  fitted model itself, failure by failure, with surpyval's public
  `states`, `next_failure_qf` and `advance` (surpyval 0.27): each life
  after a repair is the model's quantile at a uniform from the unit's
  own stream, so a seed gives the same run and the other units' draws are
  unchanged. Such a unit is taken only by the simulations
  (`availability`, `cost`, `simulate_timelines`, in Python; the exact
  methods refuse it, with the reason), may start from its age since new
  without a failure (not a virtual age), and is saved as the fitted
  model. Each of its failures costs about 0.1 to 1.5 ms more than a
  plain unit's (ARI's, whose quantile is solved numerically, the most).
  A fitted `CoxLewis` process is minimal repair of the life whose
  cumulative hazard is its cumulative intensity, as `CrowAMSAA` and
  `Duane` are, so its expected failures are exact (for a falling
  intensity the life is defective: the unit may never fail again).
  Before, these four were refused. A G1, ARA or ARI given as a
  preventive `"restoration"` is still refused. Every existing seeded
  result is unchanged.
- **A `JointNode` takes its readings as surpyval `Measurements`.**
  `JointNode(joint_model, markers=readings, i=unit_id, age=...)` reads the
  unit's readings out of a `surpyval.Measurements` (`for_unit(i)`), naming
  the measurement with `measurement=` where it holds several
  (`with_measurement`). The node gives the same prediction as the unit's
  `{age: value}` dict, and keeps the unit's id, the measurement's name and
  its unit label as typed (`i`, `measurement`, `marker_unit`) in its
  `repr`, `to_dict` and `from_dict` (so a saved diagram keeps them). An
  unknown unit, an unknown measurement, or several measurements and none
  named are refused, listing what there is. A plain dict works as before
  and saves as before.
- Repair again or replace, for a fleet whose units differ (UC-27).
  `RepairOrReplace` takes a surpyval `JointFrailtyModel` (repeat failures
  and write-offs fitted together, with each unit's frailty) and the costs
  of a repair, a failure's downtime, a replacement and a write-off, with
  an optional continuous discount rate. `fleet_policy()` gives, for a new
  unit, the cost rate of keeping on repairing it until it is written off,
  of replacing it at the best age, and of replacing it at the best count
  of failures, with the cheapest (`RepairOrReplacePolicy`).
  `unit_decision()` (and `unit_decisions()` for many) gives, for one unit
  at its age (and `just_failed`), whether to replace it now or which rule
  to keep it under, what each saves against replacing now, and the
  frailty at which the answer turns (`UnitDecision`;
  `break_even_frailty()`). Numerical, from the model's own functions at
  each frailty, with no simulation; every cost rate has a 90% two-sided
  band from draws of the fitted parameters (seeded), and every result
  says what its bands are. Refused: a model on the gap time scale. A
  model built from parameters has no bands. surpyval's joint frailty
  model is experimental. `Repairable`'s refusal of a joint frailty model
  now points here.
- **NOT gates and dynamic gates in fault trees.** `FaultTree` takes
  `("not", [input])`: a non-coherent tree, evaluated exactly through its
  binary decision diagram, with `prime_implicants()` (every smallest
  combination of events occurring and not occurring that makes the top
  event occur, consensus terms included; `PrimeImplicant`) in place of the
  minimal cut sets; `birnbaum_importance` (which can be negative) and
  `conditional_probabilities` apply, and the cut sets, the other
  importance measures, the lifetime analyses and the conversion to a
  block diagram refuse, saying why. The dynamic gates `("pand", inputs)`
  (priority AND, inclusive), `("spare", inputs)` and `("spare",
  dormancy, inputs)` (cold, warm and hot spares, a spare ageing at the
  dormancy factor in reserve), `("seq", inputs)` (sequence enforcing) and
  `("fdep", trigger, dependents)` (functional dependency) give the top
  event probability over time (`top_event_probability`, `ff`, `sf`): each
  PAND, SPARE or SEQ that is an independent module integrated over its
  inputs' distributions (Stieltjes sums for a PAND, the measure of each
  unit's failure carried to the next for a SPARE or SEQ, Richardson
  extrapolated on a grid halved until it agrees, to about 1e-9 for smooth
  lives), the static part around them exact; one that shares events with
  the rest refused exactly and simulated on request (`method="simulate"`,
  `mc_samples`, `seed`), only the smallest independent part holding it.
  `random()` simulates a dynamic tree's times to its top event, from a
  seeded stream per event. An FDEP is written out as its static
  equivalent, so a tree whose only dynamic gates are FDEPs has every
  static analysis. `to_open_psa()` exports a tree as an Open-PSA Model
  Exchange Format document (the static and NOT gates, an FDEP as its
  static equivalent, probabilities, exponential and Weibull lives, and
  beta-factor groups), refusing dynamic gates, which the format has none
  of. Trees save and load with the new gates (`to_dict` adds a SPARE's
  `"dormancy"`). Not yet: shared spares, importance measures and the mean
  time to the top event for dynamic trees, and NOT and dynamic gates in
  one tree.

### Changed

- surpyval 0.27 is required, the release this one is tested against.
- A `StandbyModel` of Exponential units that was worked out numerically
  (different rates, imperfect switching, or a dormancy too small for the
  hypoexponential form) is now exact, by its Markov chain: its
  reliability and mean move by up to about 1e-5 (1e-4 for two different
  units operating), to the exact values. Warm or hot standby with
  `switching_probability` below 1 is worked out (exactly, numerically or
  simulated, as above) where it raised `NotImplementedError`. A diagram
  holding an arrangement of Exponential units that was simulated (warm
  standby with two or more operating, cold standby of three or more
  different units) is now worked out exactly, so its analyses that
  refused give values, and a `RepairableRBD`'s means are the exact ones.
  Seeded draws of every arrangement that ran before are unchanged.
- With a component replaced on condition by its level, `availability()`
  and `cost()` now give the exact (numerical) expected values as their
  means by default, as for any component with a curve, where they gave
  each simulation's values given that component's history (a conditional
  run). The simulations themselves, their histories and the results with
  `control_variate=False` are unchanged. The guide's quoted mean for the
  liner example changes accordingly.
- A phased mission's take-overs by blocks on standby are worked out for
  all the simulated missions at once with numpy, rather than one mission
  at a time: about 5 to 10 times faster where many missions need them.
  Results are unchanged, to the last bit for a given seed.
- `"fit"` parameter uncertainty (`sf_uncertainty` and the other
  `*_uncertainty` methods, `uncertainty_importance`, a network's and a
  repairable diagram's) takes every fitted kind of block RePyability
  accepts, through surpyval 0.27's `covariance_names` and `with_params`:
  a regression node (at its own covariates), a Wiener or gamma
  degradation process, a mixture, a Royston-Parmar model, and a fitted
  Crow-AMSAA, Duane, HPP or generalised renewal process given as a
  repairable component's life (its restoration factor drawn too). Regression
  nodes of one regression fit share its draws, each at its own
  covariates. Each parameter is drawn on its own scale (log for one
  surpyval refuses below 0, logit for one it also refuses above 1 and
  for a renewal process's restoration factor, as it is otherwise; a
  mixture's weights as log-ratios), its covariance carried there by the
  delta method, so no draw is cut off. A draw surpyval still refuses is
  drawn again, with a warning counting them, and `"fit"` refuses (asking
  for a list of models) past 2% of the draws. A joint
  model's prediction is refused plainly: surpyval cannot rebuild it at
  other parameters.
- An offset fit's `"fit"` draws are surpyval's refits to resampled data
  (`bootstrap()`, 200 refits seeded 0, picked with replacement), so the
  offset is drawn too; before, it was held where it was fitted, with a
  warning. Where surpyval cannot resample the data (left- or
  interval-censored data, a model without its data), the offset is held,
  with the warning, as before.
- `NonRepairableRBD.uncertainty_importance`'s delta method varies these
  fits' parameters; a `RepairableRBD`'s refuses them (their parameters
  are not levers of `parameter_sensitivity`), naming `method="sobol"`.
- RePyability uses surpyval's public interface only. The regression
  families come from `surpyval.univariate.regression.kinds`, the
  degradation processes from `surpyval.degradation`, the Cox model and
  `JointModel` from `surpyval`, and a regression model's covariate count
  from its public attributes. A new test fails on any import from outside
  what surpyval's deprecation policy calls public, or any underscored
  surpyval name. Two names surpyval has no public home for yet are listed
  in it.
- A mixture life's quantile is surpyval's `MixtureModel.qf` (precise in
  both tails since surpyval 0.25, #821), in place of RePyability's own
  (`_sampling.mixture_quantile`, removed). The two agree to within 2e-15
  relative from `u = 1e-300` to 1, and a long simulation runs as fast or
  faster.
- A Bayesian fit's posterior predictive (`PosteriorPredictive`) takes its
  `ff`, `Hf` and `qf` from the fit (`BayesianParametric`, which keeps its
  digits in both tails in surpyval 0.27), in place of working them out
  from the posterior's points itself. They agree to about 1e-14 relative
  for probabilities from 1e-30 up.

### Deprecated

- **The demonstration test functions, for surpyval's.** Test planning is
  surpyval's: `surpyval.test_planning` has `demonstration_sample_size`,
  `demonstrated_reliability`, `demonstration_test_multiple`,
  `demonstration_pass_probability`, `mtbf_test_time`, `demonstrated_mtbf`,
  `mtbf_pass_probability`, `demonstration_plan` and
  `mtbf_demonstration_plan` under the same names. RePyability's are now
  calls to them and warn (a `FutureWarning`) naming surpyval's; 0.18
  removes them (`deprecation.NEXT_REMOVAL`), with `DemonstrationPlan`.
  surpyval's take `alpha_ci = 1 - confidence`, by keyword, where these
  took `confidence`. Compared on a grid of every argument before the
  change, the two give the same sample sizes, failures and plans exactly,
  and the same probabilities, test times and bounds to within 2e-15
  (relative: `1 - confidence` taken and given back); the messages for a
  bad `n` or `alpha_ci` are surpyval's, but a bad `confidence` is still
  refused as a confidence. The guide's examples use surpyval's.

### Removed

- `ROADMAP.md`. Planned work is tracked privately; questions and bug
  reports stay in the issue tracker. The user stories (`stories/`) stay.

### Documentation

- The surpyval workarounds still in RePyability were each checked
  against surpyval 0.27 (a mixture's life left at an age, a degradation
  level given survival, rescaling time for a duty cycle, parameter
  ranges of fits other than distributions, a joint frailty model's
  expected failures far past its write-off ages, and a Bayesian fit's
  quantile with an offset or shares). 0.27 fixes none of them, so all
  stay and no number changes; the joint frailty one can go once the
  minimum surpyval is 0.28. The contributor notes record what was
  measured, and no longer name a release as the latest; the maintenance
  stories' statuses are as of 0.17.
- The user stories' statuses are brought up to date with `dev`, each
  built part citing the test that is its oracle, and `stories/README.md`
  says how a story gets its oracle test and status. A new test checks
  `expected_npv` with limited repair crews against the Markov chain built
  by hand (story MX-13).
- The README's list of what RePyability does and the user guide's
  overview name 0.17's maintenance in model time (shutdowns, partial
  restoration, tasks in running hours, planned against unplanned
  downtime), `RepairOrReplace`, fitted repair models and joint models'
  readings, and say the demonstration functions are deprecated.

### Fixed

- `Repairable` took any model with a `cif` as the expected number of
  failures by an age, so it took surpyval 0.27's `JointFrailtyModel`
  (repairs and the unit being scrapped) and priced its `cif`, the repairs
  counted as if the unit were never scrapped: on one model, 2.83 repairs
  by age 200 where the model's own count (`mcf`) is 2.20, and the cost
  rate too high, without a word. It now takes from surpyval only the
  models whose count it reads right, a Poisson process (`HPP`,
  `CrowAMSAA`, `Duane`, `CoxLewis`) or a renewal process
  (`GeneralizedRenewal`, `GeneralizedOneRenewal`, `ARA`, `ARI`), and
  refuses any other (a joint frailty model, a proportional-intensity
  regression, a cause-specific process, a non-parametric estimate) with
  a message naming what it takes. A model of your own with `cif` or
  `mcf` is taken as before. A `RepairableRBD` no longer reads a
  proportional-intensity regression as the bare Poisson process it is
  built on (it raised an unclear error); it is refused by name.
- A unit repaired imperfectly and started from a state (a `virtual_age`
  or an `age`) drew what is left of its life from numpy's global random
  numbers rather than its own stream, so a seeded run from that state
  could differ between calls. It now draws from its own stream, as
  every other component started from a state does: such runs are
  reproducible, and their numbers differ from before.
- Stepping a simulation by hand (`initialize_event_queue` and
  `next_event`) from a state of a unit repaired imperfectly raised an
  `AttributeError`; it now starts from its virtual age.
- Age replacement of a component whose life is a fitted degradation
  process (a `"preventive": {"policy": "age", ...}` in a `RepairableRBD`,
  and `NonRepairable.avg_replacement_time`, `find_optimal_replacement` and
  `optimal_replacement_policy`) raised an `AttributeError`: its survival was
  taken for a non-parametric estimate's. It is a smooth curve, and is now
  integrated and searched as a distribution's is.
- The expected events of a nested RBD whose components repeat with a
  period (a block replacement, say), counted at a time a rounding past
  one of its events at an exact time and before its curves have
  settled, raised an `IndexError` (`index ... is out of bounds`): the
  end was taken for the end of the period the counts are extended by,
  moved down to the event, and extended a negative number of periods.
  It reached `availability()` and `cost()` through their exact means of
  a diagram with timed maintenance at several levels (both engines),
  and `expected_events()` and the other window counts of a diagram with
  such a nested RBD, at the end of a window. The bug was in 0.16 too.
  Only the end of the period the counts are extended by is moved now:
  an end a rounding past an event counts it, as any other end does.
  Nothing that ran before gives a different number.

## [0.16] - 2026-10-31

surpyval 0.26. RePyability is tested against surpyval 0.26 and needs it:
0.26 removes the names 0.25 deprecated (`RecurrentEventData`,
`EventHistoryData.items` and `get_times_to_first_events()`), none of
which RePyability uses, and its new features (weights, Bayesian fits,
distributional and spline regressions) leave the fitted models
RePyability takes unchanged. Nothing was deprecated in 0.15, so nothing is
removed.

Behaviour changes: surpyval 0.26 is required.

### Changed

- surpyval 0.26 is required, the release this one is tested against.

## [0.15] - 2026-10-17

surpyval 0.25, and a joint model in a diagram. A unit of a surpyval joint
model of readings and failures (`surpyval.WeibullJointPH`), given its
readings so far, is a block of a `NonRepairableRBD` (`JointNode`, or its
`DynamicPrediction` given as the node): its reliability is from now, and
it takes part in every analysis of the diagram. A `RepairableRBD` refuses
it, as the units that replace it are new and without its readings. What
0.14 deprecated is gone.

Behaviour changes: surpyval 0.25 is required; `NodeState`'s `phase` is
refused (it is `since_scheduled`).

### Added

- A unit of a surpyval joint model of readings and failures, given its
  readings, is a block of a `NonRepairableRBD`: a `JointNode`, or the
  unit's `DynamicPrediction` (`joint_model.predict(Z, markers, given)`)
  given as the node. Its reliability is from now, `pred.sf(age + t)`; its
  lifetimes `pred.random() - age`; its mean the unit's mean life left. It
  takes part in the reliability, MTTF, B-lives, importance measures,
  states, simulations and saving. Its age is its prediction's: a
  `NodeState` with another age is refused, as it would condition the unit
  again. A `RepairableRBD` and a `NonRepairable` refuse a joint model,
  whose units after the first are new and without its readings. See the
  condition-based evaluation guide.

### Changed

- surpyval 0.25 is required (for its joint models).

### Removed

- `NodeState`'s `phase`, deprecated in 0.14 and renamed `since_scheduled`
  (#350): giving it raises `TypeError`, and a state has no `phase`.

## [0.14] - 2026-10-16

Fitted models in, every kind of model brought up to the diagram, and
maintenance questions answered in model time. A component's life may be
what surpyval fits to a repairable unit's history (a Crow-AMSAA, Duane or
HPP process, or a Kijima `GeneralizedRenewal`), and a simulation starts
such a unit from its virtual age (#269); a fitted Wiener or gamma
degradation process is a life, and replacement on condition may go by its
measured level (#271); a component may operate part of the time
(`"duty"`, #276); and a regression node's covariates are levers (#272).
The alpha-factor common-cause model joins the beta factor and MGL (#311),
and the joint importance is worked out with common-cause groups (#317). A
`FaultTree` has the lifetime analyses, the remaining importance measures,
the sensitivities, levers and uncertainty a diagram has (#314), a
`Network` its importance measures, B-lives, uncertainty, saving and routes
(#315), and a `PhasedMission` its importance measures and cut sets (#316).
Over a window, the failure frequency, MUT and MDT are worked out with
common-cause groups whose tests take time (#293), the criticality and
Fussell-Vesely importance with repair crews around a nested RBD (#312),
and the availability, events and cost of a minimally repaired component
whose repairs take time (#318); `spares_stock` takes a block-replaced
component dead on arrival (#322). The maintenance module (#319) answers,
from a part's life and prices: its failures and their cost over a window,
whether to skip the next planned replacement (#350), the long-run optimal
replacement policy over a calendar of shuts (`optimal_calendar_policy`,
whose `CalendarPolicy` a `RepairableRBD` component takes, in a maintenance
group too, #349) and when to replace a part in service next, a calendar's
cost rate as the baseline (#348). Parameter uncertainty draws a fit's
shares too (#267), conditional survival keeps its precision at old ages
(#268), a regression node's mean and draws are exact, the importance
measures with common-cause groups whose tests take time are no longer NaN
(#294), and a mixture life with imperfect repair simulates in seconds
(#295). The 0.14 persona review's fixes run through the classes: the
fault tree, network and mission take the arguments the diagram takes and
refuse what it refuses, `expected_events` counts a common-cause group's
tests that take time and a test at its period's end once, a group's
members keep their own test offsets through `with_levers`, the cost
analyses refuse a diagram with nothing priced, and messages say what to
do. `RepairableRBD`'s code is in modules by analysis, with results
unchanged; the README shows what each model can do; surpyval 0.24 is
required; and what 0.13 deprecated is gone.

Behaviour changes: surpyval 0.24 is required; seeded uncertainty results
of limited-failure-population and zero-inflated fits change, as their
shares are drawn (#267); a regression node's mean is no longer low, and
seeded draws of a diagram with one change; seeded results with a mixture
life and imperfect repair change in their last bits (#295); a cold
standby's grid and the density's steps are sized from the lives, so
results for lives far from a unit of time move, and a LogNormal's `mu`
moves proportionally as a time does in differential importance; a
probability per demand is refused by a `RepairableRBD`'s long-run methods,
and one of 0 is a junction; a component with hidden failures repaired
minimally is refused by the exact methods, which gave the renewed unit's
values; the cost analyses refuse a diagram with nothing priced, where
`cost()` returned `None` and the others zeros; `expected_events`,
`mission_unavailability` and the measures over a window change with a
common-cause group whose tests take time (the tests are planned outages,
and their transients are integrated), and `expected_events` no longer
counts a test at its period's end twice; `FaultTree.criticality_importance`
and `differential_importance` take the success-oriented form, and
`fussell_vesely` the path-set form, as the diagram does; a simulation
option given to an exact call is refused everywhere with a `ValueError`
(a diagram raised `TypeError`), and `mean_time_to_failure_interval` and
`reliability_interval` refuse fewer than two samples; a network, a diagram
and a tree with every element a fixed probability refuse `mean()` and
`barlow_proschan_importance()` (a network refused with any fixed element,
a diagram gave `nan`); a phased mission's `components` leave the junctions
out, and its routes refuse a component with no exact reliability; a run's
`delivered_fraction` is the run's estimate (exact or conditional by
default), the simulations' own being `sample_delivered_fraction`;
`node_availability()` lists the components alone; `differential_importance`
over several windows gives one share per window; `spares_demand`,
`spares_stock` and the parameter uncertainty methods refuse a nested RBD
by default; `analysis_routes()` returns an `AnalysisRoutes` dict that
prints one method a line; `CCFGroup` refuses one name for its members and
any model naming the three it takes; a `RepairableRBD` component given a
`CalendarPolicy` worked out for another life is refused; an error in a
user's model is raised where it happens rather than taken for something
the model cannot do; private names of `repyability.rbd.repairable_rbd` are
in the modules it was split into; and what 0.13 deprecated is removed:
`optimal_inspection_intervals(offsets=)` raises `TypeError` (give
`offset_shares=`), as does calling `CapacityDistribution.mean()` (a
property), `mc_samples` or `seed` given to the exact `mean` of a
`StandbyModel`, `LoadSharingModel` or `DegradingNode` raises `ValueError`,
and `rbd._sensitivity`'s `levers` and `Lever` are gone (use `levers()`,
`Lever` and `with_levers`). Deprecated, to go in 0.15: `NodeState`'s
`phase`, renamed `since_scheduled` (#350).

### Added

- **The alpha-factor common-cause model (#311).**
  `AlphaFactor(alphas, testing=)` takes the shares `alpha_1, ..., alpha_m`
  of a group's failure events that failed exactly one, two, ..., all `m`
  members, the parameters common-cause data sources publish
  (NUREG/CR-5485, the NRC's CCF parameter estimates) because event counts
  estimate them directly, where MGL's letters cannot be counted. It gives
  each specific set of `k` members the standard basic-event probability
  `Q_k`: `alpha_k / C(m-1, k-1) · Q` for staggered testing (the default)
  and `k alpha_k / (alpha_t C(m-1, k-1)) · Q`, `alpha_t = Σ k alpha_k`,
  for non-staggered, so it is the `MGL` model with the letters those
  `Q_k` give, and goes everywhere a group's model goes: non-repairable
  diagrams and fault trees, conditioned on module by module; repairable
  diagrams, through the groups' chains; `basis="rate"` and
  `shocks="independent"`; saved with the diagram, its testing scheme with
  it. Its levers, for `levers()`, `parameter_sensitivity` and the
  parameter uncertainty, are `alpha_2, ..., alpha_m` (`ccf_alpha_2`,
  ...), `alpha_1` being the remainder; `testing` is not a lever. A
  rounded table's alpha factors, summing to within 1% of 1, are scaled to
  1. A `CCFGroup` refuses any other model naming the three it takes,
  where it said alpha-factor was not supported yet.
- **The stock of a block-replaced component dead on arrival whose repairs
  or block replacements take no time (#322).** `spares_stock` refused it
  (#160): a unit dead on arrival fails as it is put in, and its
  replacement, put in at that instant, may be too, so replacements come
  several at one instant. With repairs and block replacements in no time,
  each replacement of a unit that lasts, a failure or a block
  replacement, brings a geometric number more at its instant (`g` more
  with probability `q^g (1 − q)`, `q` the share dead on arrival),
  independent of everything else: the demand in a lead time is the
  lasting units' count compounded with it (`s` or more if, of the units
  put in one after another, the `s`-th has fewer than that count lasting
  before it, a binomial), and a demand has a geometric number of its
  instant's before it. Where the repairs or block replacements take time,
  a unit dead on arrival after one that took time fails on its own, and
  the recursion from a typical replacement follows it on the grid, where
  it keeps the units put in at a block time after its replacement apart
  from those put in just before it. An exponential life 15% dead on
  arrival agrees with the closed form (Poisson failures compounded) to
  1e-7, and a Weibull one with 5 million simulated windows within their
  noise, whether its repairs, its block replacements, both or neither
  take time. The README's "When is a simulation needed?" row no longer
  excepts it.
- **The joint importance is worked out with common-cause groups (#317).**
  `joint_importance` no longer refuses a diagram with common-cause groups,
  in `NonRepairableRBD`, `FaultTree` and `RepairableRBD` (in the long run,
  at times and over a window): the system given each of the pair working
  and failed is conditioned on their states, as the single-node measures
  condition on one (#294), a member's through its group's shock outcomes
  (a repairable system's, its chain's joint states), two members of one
  group on their joint state, and a node outside the groups held; where a
  state has no chance at a point, the system with the pair held so. The
  shared causes at zero give the pairs without the groups. The routes and
  the README's tables say so. Underneath, one method of the conditioning
  (`_ccf_modules.Evaluation.states`, with `given` and `held`) serves one
  node or a pair, on the model's outcomes and the chains' tables alike, in
  place of a method a node and a method a table.

- **A phased mission's importance measures and cut sets (#316).**
  `PhasedMission` has `birnbaum_importance()`, `improvement_potential()`,
  `risk_achievement_worth()`, `risk_reduction_worth()`,
  `criticality_importance(kind=)` and `fussell_vesely(method=)`, each
  component held across every phase, working throughout or failed from
  the start, by replaying the mission's decision diagram with its
  segments so held: exact, at the mission's end, a small measure keeping
  its precision in a reliable mission. The criticality is the share of
  the mission's failures a component accounts for (given a failure, that
  it would have succeeded with the component working throughout), which
  is the diagrams' form for one phase. `minimal_cut_sets()` gives the
  sets of events `(component, phase)`, the component failed by the end of
  that phase, that together fail the mission, the phases' own cut sets
  less those another implies (a failure by one phase is one by every
  later phase); the exact Fussell-Vesely importance takes the probability
  that some cut set naming a component has occurred from a decision
  diagram of those events over the segments, and `method="rare_event"`
  sums the cut sets' probabilities instead. `analysis_routes()` reports
  each of the mission's analyses, and the README's capability matrix has
  the new methods. Each phase's own importance, given that the mission
  reaches it, is not offered.
- **A network's importance measures, B-lives, parameter uncertainty,
  saving and routes (#315).** `Network` now has, over its links and
  failing nodes, the measures a `NonRepairableRBD` has beyond Birnbaum's:
  `improvement_potential`, `risk_achievement_worth`,
  `risk_reduction_worth`, `criticality_importance`, `fussell_vesely`
  (`fv_type`, `method`), `structural_importance`,
  `differential_importance`, `joint_importance` and
  `barlow_proschan_importance`, with the same definitions
  (`rbd/_measures.py`, the formulas over the system's values with an
  element held, which the diagram's methods share for the densities,
  the Barlow-Proschan shares and the inversion of the reliability), each
  from the network's decision diagram replayed with an element held, the
  exact Fussell-Vesely from a decision diagram of each element's cut
  sets; `bx_life` and `time_to_reliability`; `sf_uncertainty` and
  `mean_uncertainty`, whose draws are a diagram's with the same seed and
  sources; `to_dict`, `to_json`, `from_dict` and `from_json`, the links
  and nodes saved as a diagram's nodes are; and `analysis_routes()`,
  which refuses every analysis but the simulation for a network too
  large for its diagram, with the message the methods raise. On the
  bridge, each measure is the diagram's of the same system to 1e-12.
- **A fault tree's lifetime, density and hazard, the remaining importance
  measures, its parameter sensitivities and levers, and the uncertainty
  from fitted event models (#314).** `FaultTree` now has what
  `NonRepairableRBD` had and it lacked, on the same structures: the mean
  time to the top event (`mean`, the area under the exact probability that
  it has not occurred, to about 1e-10), the B-lives (`bx_life`,
  `time_to_reliability`, by root-finding), the density, hazard and
  cumulative hazard (`df`, `hf`, `Hf`), the structural importance (from
  the gates alone), the improvement potential, the Barlow-Proschan
  importance (each event's Birnbaum importance times its model's density,
  integrated), `parameter_sensitivity` (the Birnbaum importance times each
  parameter's derivative; a common-cause group's parameters and its model's
  by differences), `levers()` and `with_levers` (an event given as a
  probability has the lever `p`, and stays a probability), and
  `sf_uncertainty` and `mean_uncertainty`, drawn as the diagram of the
  tree draws them (`to_rbd()`, converted once). Each honours the tree's
  common-cause groups as `sf` does, conditioned module by module, and
  gives the values of `to_rbd()`'s diagram. The lifetime analyses call the
  functions `NonRepairableRBD`'s now are, with the tree's own evaluation
  (`cumulative_hazard`, `density_by_differences`, `invert_reliability`,
  `rate_parts`, `barlow_proschan`, `ccf_group_sensitivity` in
  `rbd/non_repairable_rbd.py`), rather than convert the tree at each call.
  `FaultTree.analysis_routes()` says how each of the tree's analyses is
  computed, as a diagram's does, and the README's capability matrix shows
  the methods.

- **The long-run optimal replacement policy over a calendar of shuts
  (#319).** `NonRepairable.optimal_calendar_policy(calendar)` finds, for a
  part whose planned replacement costs differently at different times
  (shuts on periods or dates, each `Opportunity` with its own price; a
  dearer day, or none; a failure), the threshold age at each time and the
  long-run cost rate (`CalendarPolicy`): what it does and costs by kind
  of replacement (`replacement_rates`, `cost_rates`, failures included),
  each shut's threshold and long-run chance of a replacement
  (`schedule()`), and when a unit in service will next be replaced
  (`next_replacement(age, now)`, a `PlannedReplacement`). Dynamic programming on a grid (exact for the grid over a
  periodic calendar's cycle), integration between opportunities in
  continuous time, or, for a cycle too long to sweep, a sampled cost rate
  with its standard error. `calendar_policy_cost(calendar, rule)` prices
  a given rule. A bearing (Weibull, 1000 days, shape 2.5) with an annual
  shut at 1, quarterly at 2, weekly at 3, any day at 4 and a failure at
  20 costs 0.006943 a day, against 0.007000 replacing at every annual
  shut and 0.01385 by age replacement on any day. In a `RepairableRBD`,
  a component's `"preventive": {"policy": "calendar", "calendar":
  policy}` replaces each unit at the first time its age reaches the
  policy's threshold, charged the calendar's price there: simulated (in
  the Python loop), refused by the exact and numerical analyses, and not
  saved. In a maintenance group it is a member like any other (#349):
  its planned replacements are stops of the group, and it takes an
  `"opportunity"` age (any age: the policy has no interval) from which a
  stop renews it early, charged the calendar's price for a planned
  replacement on the day (where the calendar allows none, its
  `replace_cost`), its next replacement then counted from the new unit;
  the policy is not re-optimised for the group's stops. Decisions to
  take on all of it: `repyability/maintenance/CALENDAR_DECISIONS.md`.
- **When to replace a part in service next (#319).**
  `NonRepairable.optimal_next_replacement(age, now_cost=,
  scheduled_outages=)` compares replacing it now, at each scheduled
  outage (given as time from now and price), at a planned replacement at
  its best time, and running it to failure. Each choice's cost is its
  expected cost until the part is replaced, less the time it serves
  valued at the baseline, the long-run cost a unit of time of its
  `optimal_replacement_policy`, so with no outages replacing now is the
  best from the optimal replacement age. Each choice comes with its
  break-even age, the youngest at which replacing now costs no more
  (`NextReplacement`, `ReplacementChoice`). A bearing 200 days old
  (Weibull, 365 days, shape 2; $150 planned, $400 at a failure, outages
  in 150 and 330 days at $100) is best kept to the outage in 150 days;
  replacing now is the best from 297.6 days old. Where cheap shuts keep
  coming, `policy=` makes the `cost_rate` of a `CalendarPolicy` the
  baseline (#348; a `MaintenancePolicy` is taken too, its cost rate
  alone refused): with a shut every 180 days at $100, a day of the bearing's
  service is worth 0.990 rather than 1.117, and replacing now beats the
  outage in 150 days from 256.1 days old rather than 288.4, and every
  later choice from 263.9.
- **A part's failures over a window, and its costs given by name (#319).**
  `NonRepairable` takes `planned_cost=` and `unplanned_cost=` (each alone
  if need be; both as `set_costs_planned_and_unplanned` sets them), and
  its `failures(t, age=)` gives, over a window `t` from the current
  unit's age, the chance it fails, the expected number of failures (each
  a replacement, new units' too, each taking the part's
  `time_to_replace`; exact, with no simulation) and their expected cost
  (`FailureForecast`). A bearing with a Weibull life (scale 365 days,
  shape 2), 224 days old, fails in the next 82 days with a chance of
  27.8%, with 0.283 replacements expected. Right after a failure, a new
  unit just in, `skip_next_replacement(every, resets=, time_to_next=,
  discount_rate=)` says whether to skip the next planned replacement of
  a plan in force (#350): the plan resets at each replacement (age) or
  keeps to fixed times (block, the next `time_to_next` away), and the
  result (`SkipValue`) is the present-value cost of doing the
  replacement against that of skipping it, their difference (the NPV of
  skipping) and the best, exactly, at a continuous discount rate per
  unit of the life's time (0 by default). The bearing on a plan every
  180 days, at 8% a year, is best left: skipping saves $26.56 on a plan
  that resets, and $123.08 on fixed times with the next replacement 30
  days away. Built one use case at a time
  (`repyability/maintenance/README.md`); its calendar side (tasks on
  dates, operating schedules, meters read by date) went to Reliafy, as
  RePyability is about timelines and Reliafy about calendars.
- **The failure frequency, MUT and MDT with common-cause groups whose
  tests, or another block's replacements, take time (#293).** They were
  refused there (#220): a test or a block replacement that takes time is
  a planned outage, at its time on the calendar, which takes the system
  down if it was up just before and is not just after. With groups,
  their members' joint states just before and just after each such time
  now come from their chains (a member's test starting is one of their
  jumps), the other nodes' as without groups. The common SIL case, a
  1oo2 with a beta factor and a proof test that takes the channel off
  line, has its exact MUT, MDT and MTBF, and Barlow-Proschan importance
  its shares; with no shared cause they are the independent members'.
- **Fitted repairable-unit models as components (#269).** A spec's
  `"reliability"` may be what surpyval fits to a repairable unit's failure
  history. A Poisson process (`CrowAMSAA`, `Duane`, `HPP`) is minimal
  repair of the life whose cumulative hazard is its cumulative intensity
  (a Weibull, or an exponential life), so its expected failures with
  repairs in no time are exactly the fitted ones; a `GeneralizedRenewal`
  (Kijima I or II) is its life distribution with the `"repair"` of its
  Kijima model and restoration factor. The spec is saved as that life and
  repair. surpyval's ARA, ARI and G1 renewal models are refused, their
  repairs not being Kijima's (SurPyval#833).
- **A regression node's covariates are levers (#272).** A
  `RegressionNode` at fixed covariates (a load, a temperature) lists each
  covariate in `NonRepairableRBD.levers()` as `"covariate.<name>"` (the
  model's feature name, or its place), `parameter_sensitivity` reports the
  system's derivative in it, and `with_levers` builds the diagram with the
  component run at another value. A covariate is unbounded: running
  outside the fitted conditions is extrapolation, as an accelerated life
  test's use level is, and is not refused.
- **A simulation starts an imperfectly repaired unit from its virtual age
  (#269).** `NodeState(age=a, virtual_age=v)`: its virtual age `v` at its
  last repair and its operating time `a` since; its life left is drawn
  from virtual age `v + a`, and its next repair takes the virtual age on
  by the whole time since its last. A fitted `GeneralizedRenewal`'s
  `unit_states()` gives both. The exact methods still refuse such a state,
  as do the simulations for a component also replaced after some
  failures, maintained or tested, which would need its history since it
  was renewed. Seeded runs from other states are unchanged.
- **Fitted degradation processes as lives (#271).** A surpyval
  `WienerProcess` or `GammaProcess` fit (with its failure `threshold`) is
  a node's life in `NonRepairableRBD` and a component's in
  `RepairableRBD`: the first-passage time from its starting level, which
  every exact method and both simulation engines take, and saving keeps.
  One fitted with stress covariates is refused: fit it at the stress the
  component runs at.
- **Replacement on condition by the measured level (#271).**
  `"preventive": {"policy": "condition", "level": x, ...}`, in place of
  `"threshold"`, for a component whose life is a degradation process:
  each inspection measures its level and replaces it at or past `x`. The
  level an inspection finds is drawn given that the unit has not failed
  since the last (a gamma increment truncated at the threshold, or a
  Wiener path killed there); surpyval does not give it yet (SurPyval#836).
  Simulated only, on the Python engine: the exact methods and a start
  state refuse such a component. Seeded runs without it are unchanged.
- **A component that operates part of the time (`"duty"`, #276).** A
  `RepairableRBD` spec's `"duty"`, the fraction of the time the component
  operates, puts a life fitted in operating time on the diagram's clock:
  `R(d t)`, the same surpyval distribution with its scale moved, which
  every method takes. Repairs, maintenance and tests stay on the clock;
  levers, draws and saving keep the life as given. The rescaling rule of
  each distribution is RePyability's until surpyval has one (SurPyval#845).
- **Criticality and Fussell-Vesely over time with repair crews around a
  nested RBD (#312).** With limited repair crews, the two measures at
  times or over a window are averages over the crews' Markov chain's
  states, and refused a nested RBD, which the Birnbaum importance, the
  improvement potential, the risk worths and `availability_rate` took
  in. A nested RBD has crews of its own, so it is independent of the
  chain: the chain's vectors are now taken for each pattern of the
  nested RBDs up and down and weighted by their own availabilities at
  each time, as `point_availability` is; over a window the ratio of the
  integrals, by quadrature. A nested two-unit group with its own crew in
  series with a pair sharing a crew: the pair's criticality is 0.317 five
  time units in, for 0.513 in the long run. Checked against the closed
  form from the two halves, and against seeded histories where the
  structure couples them.
- **Minimal repair whose repairs take time, over a window (#318).** A
  component repaired minimally (Kijima, `q = 1`) with repairs that take
  time, a fitted Crow-AMSAA, Duane or HPP process with a repair time
  among them, has its availability over time, its expected events and
  cost over a window, and the importance and sensitivity over time
  numerical, where every analysis but the simulation refused it. It fails
  at its life's hazard at its operating age, the time it has been up,
  which its repairs leave as it is, so its failures by operating age `a`
  are Poisson with mean `H(a)` and the repairs so far a compound Poisson
  sum: its availability and expected failures are sums, over the repairs
  so far, of that Poisson probability against the distribution of their
  total, on a grid of its operating age (`MinimalRepairCurve`, by
  `minimal_repair_lattice`; the error falls as the square of the step,
  about 1e-7). Checked against the two-state chain of an exponential
  unit, the renewal equation (an exponential life is renewed by any
  repair) and the simulations. The long-run values stay refused: a
  minimally repaired unit's rate of failures need not settle. A run's
  means are the numerical values by default, as for any system the
  methods over time work out. `analysis_routes()` says so, and the
  README's tables follow.

### Changed

- **The README shows what each model can do.** Its "What each model can
  do" section has two kinds of table, made from the code (`python -m
  repyability.tests.capabilities` writes them, and a test checks they are
  current): which analyses each model type has, by method, and how each
  family of analyses is worked out (exact, numerical, simulated or
  refused) for each kind of node or component, from `analysis_routes()`
  on the test catalogue's diagrams.
- **One automated test run.** The full suite runs on the pull request
  from `dev` into `master`, on every core (`pytest -n auto`), with
  coverage measured on Python 3.14 alone; nothing runs on pushes or on
  pull requests into `dev` (CONTRIBUTING.md says what to run locally).
  The `release` workflow publishes only what that run passed.
- **`NodeState.phase` is `since_scheduled` (#350).** The time since a
  component's last block replacement or test placed it on its calendar as
  its "phase", a word a phased mission uses for its own phases: the field
  is `since_scheduled`, and so is the keyword
  (`NodeState(age=300.0, since_scheduled=100.0)`) and what its `repr`
  shows. `phase=` still works and warns (a `FutureWarning`), as does
  reading `.phase`; giving both is refused. Both go in 0.15.
- **A roadmap and user stories.** `ROADMAP.md` holds the larger ideas and
  their designs (first among them a net present value simulator for
  maintenance plans), and `stories/` the questions users and agents should
  be able to answer, with how we will know they are answered; the README
  links both. Statuses are as of this release.
- **The README and the documentation mention Reliafy**, the hosted app built
  on RePyability and SurPyval: the README's new "Related" section, the docs
  home page, and one line at the end of the tutorial and of the repairable
  systems and common-cause guides, linking the matching Reliafy guide.
- **Parameter uncertainty draws a fit's shares too (#267).** `"fit"` drew
  only a distribution's own parameters (from surpyval's `hess_inv`) and
  kept a limited failure population's share that ever fails (`lfp_p`) and
  a zero-inflated fit's share dead on arrival (`f0`) at their fitted
  values. Long after the units that fail have failed, the reliability is
  that share alone, so its spread came out as nothing: with 42% of units
  ever failing, known to 0.029, every draw had 42%. It now draws every
  parameter the fit estimated from surpyval's `covariance()`, the shares on
  the logit scale, in `sf_uncertainty` and the other uncertainty methods,
  vega and both classes' `uncertainty_importance`, and seeded uncertainty
  results of such fits change. An offset is still held where it was
  fitted, as surpyval's covariance leaves it out (SurPyval#830); `"fit"`
  now warns that it does.
- **`lfp_p` and `f0` are parameters (#267).** Where a node's model has a
  limited failure population or zero inflation, `parameter_sensitivity`,
  `levers()` and `with_levers` take the shares as parameters, after the
  distribution's own (the order of surpyval's `covariance()`), with the
  range (0, 1), and an uncertainty `{parameter: distribution}` may name
  them.
- **A `RegressionNode`'s mean and draws are exact.** Its `mean()`
  integrated the survival curve tabulated on 4,096 points and stopped
  where the survival fell to 1e-4, so it came out low (8e-5 for a
  LogNormal AFT model; the heavier the tail, the lower), and its draws
  were read off that grid, so none fell past its end. The mean is now
  integrated as an RBD's MTTF is, to a relative 1e-10, on pieces split at
  the model's quantiles or the schedule's change points, and `inf` where
  some lifetimes never end (a `ValueError` before). A draw is the model's
  quantile `qf(u, Z)` at fixed covariates (surpyval 0.24), and along a
  schedule the time at which the cumulative hazard reaches `-log(1 - u)`,
  by bisection. Seeded draws of a diagram with a regression node change.
  surpyval's own `mean(Z)` is not used: on an additive-hazards model with
  a Normal, Logistic or Gumbel baseline it integrates a survival function
  above 1 before 0 (SurPyval#828), a model `RegressionNode` refuses.
- **surpyval 0.24 or later is required** (0.23 was). It gives a mixture
  life a survival function that keeps its precision in the far tail, and
  draws a life given an age (imperfect repair) reading a limited failure
  population's share by its own name, `lfp_p`, which a mixture lacks. The
  mixture's new quantile function loses the long lives' precision and is
  slow (SurPyval#821), so the simulations keep drawing a mixture's lives
  with RePyability's own; seeded results are unchanged.
- **The documentation is easier to find one's way in.** The API reference
  is a page per section (the largest 0.9 MB, where the one page was
  5.7 MB with its source inlined), each class's page lists what it
  inherits, and docstrings no longer show bare issue numbers. Maintaining
  a system (preventive maintenance in a diagram, replacement on
  condition, opportunistic maintenance, hidden failures and their
  intervals) has its own guide page, out of Costs. Concepts is the
  reference for how RePyability computes each value, and links the Learn
  lesson that teaches an idea where it restated it. Three statements were
  wrong: Concepts had `mean_time_to_failure()` average simulated
  lifetimes (it integrates exactly by default), and the Learn lesson on
  dependence had load sharing of identical non-exponential units
  simulated (it is numerical) and the standby arrangements without a
  reliability simulated with `seed=0` (since 0.12 they refuse, and the
  system's simulations draw them).
- **`RepairableRBD`'s code is in modules by analysis.**
  `repyability/rbd/repairable_rbd.py` (some 20,500 lines) holds the class
  alone (some 7,100): its constructor, its public methods, each calling a
  function of the same name in a module of its kind (`_runs`,
  `_event_loop`, `_curves`, `_windows`, `_long_run`, ...), and the hooks
  `RBD` calls. Results are unchanged. Code that imported private names
  from `repyability.rbd.repairable_rbd` (`_PythonRunner`, `_aged_life`,
  the worker functions, ...) finds them in those modules; the criticality
  indices of a run's counts are still importable from there. A
  simulation's state is one object (`_events._Run`), which a run's end
  forgets whole (it had left the common-cause groups' state behind), and
  `system_state`, `component_status`, `t_simulation` and
  `last_change_planned`, which `initialize_event_queue` and `next_event`
  document as kept on the diagram, are read-only properties of the run in
  progress.
- **A fault in a model is raised, not taken for something it cannot do.**
  Where RePyability probes a node's model (its quantiles to split a grid
  at, its mean, whether its rate is constant, whether a group's members
  save alike), it caught any error as "the model cannot do this" and went
  on without it. It now catches only what a model that cannot take the
  values raises (an arithmetic, type, value, lookup, attribute,
  not-implemented or runtime error; a save's type, value, attribute or
  not-implemented error), so a fault in a user's model, a `NameError` or
  an `AssertionError` say, is raised where it happens. `analysis_routes()`
  likewise reports only refusals, and raises any other error a check
  meets.

### Deprecated

- **`NodeState.phase`, renamed `since_scheduled` (#350).** Giving `phase=`
  and reading `.phase` still work and warn (a `FutureWarning`); 0.15
  refuses them (`deprecation.NEXT_REMOVAL`).

### Removed

- **What 0.13 deprecated.** `optimal_inspection_intervals` no longer takes
  `offsets=`, renamed `offset_shares=` as its values are shares of the
  interval where `with_intervals`' and the plan's `offsets` are times
  (#222): passing it raises `TypeError`. `CapacityDistribution.mean` is a
  property alone: calling it, `mean()`, raises `TypeError` (#235). The
  exact `mean` of a `StandbyModel`, `LoadSharingModel` or `DegradingNode`
  refuses `mc_samples` and `seed`, which it ignored, with the `ValueError`
  every exact call gives a simulation option (#233). `rbd._sensitivity`'s
  `levers` and `Lever`, the names callers used before the levers were
  public, are gone: use `levers()`, `Lever` and `with_levers` (#244).
  `test_removed_in_0_14.py` keeps them gone.

### Fixed

- **A fixed maintenance duration is fixed whatever numpy's rounding.** A
  duration known exactly (an `ExactEventTime`) is followed as a fixed
  time, where a spread one is convolved; it was told from its variance,
  a difference of two numbers about the duration squared, against a
  tolerance a few units of rounding wide: on numpy 2.0 the variance came
  out at 1e-15, and the exact and numerical analyses of a component
  maintained for a fixed time refused ("its later age replacements ...
  are too many ... to follow exactly"). The tolerance is a millionth of
  the duration.
- **A shut at an offset off the grid keeps its period (#319).** The
  grid's step for `NonRepairable.optimal_calendar_policy` was sized to
  put every period, offset and date on it, and fell back to the
  life-sized step when that made it far finer: a shut every 180 days at
  an offset of 0.1234 days (three hours into the day, what a date turned
  into model time gives) then had a step that did not divide 180, so the
  calendar lost its period, `"auto"` sampled it (57 s for 0.5 s, the
  cost rate 0.04% off, no `period`) and its schedule drifted (0.0,
  180.17, 360.03). The step is now a whole fraction of the periods (and
  a plan's repeat), the offsets and dates on it too only where that
  keeps it near the life's; an offset or date off the grid is laid at
  the grid time nearest it, within half a step, with the warning that
  said so already. The policy is the aligned calendar's: the same step,
  cost rate, thresholds and chances, exact, `period` 180, in the same
  time.
- **The maintenance planner, from the 0.14 persona review.**
  `optimal_calendar_policy` warns when `"auto"` falls to sampling (the
  cycle has more than 20,000 steps; each window is an exact solve of a
  second or more, so `mc_samples` sets the cost), and its docs say that
  a sampled policy's rates by kind and the schedule's chances are
  estimates from a unit run in, with no standard error (only
  `cost_rate_se` has one); it refuses a calendar that allows no planned
  replacement at all (no opportunities, and none on any day), as
  `optimal_replacement_policy` refuses with no costs, where it returned
  running to failure; a `CalendarPolicy` carries the saved form of the
  life it was worked out for (`life`), and a `RepairableRBD` component
  given a policy worked out for another life is refused, naming both
  (it was accepted, and simulated at a cost rate 19% off); and
  `next_replacement` replaces a unit past the oldest age the thresholds
  were worked out to at the next opportunity (or on any day now), where
  it answered `inf`. `optimal_next_replacement` takes a planned
  replacement as one later than now: where no later time beats
  replacing at once, the planned choice is replacing now, at `now_cost`
  (it was the planned price at time 0, which `now_cost` contradicted),
  so `now` is True exactly when the best choice is at time 0.
  `skip_next_replacement` on a plan that resets warns of a discount
  rate that discounts the costs away, as the plan on fixed times and
  `RepairableRBD.expected_cost` do, and gives `replace` and `skip` one
  meaning, the present value of the whole future under each choice:
  with no discounting both are endless (`inf`), and only `npv` is
  finite (they held the first cycles' comparison terms, 0 and -26.33).
  `MaintenancePolicy` and `FailureLimitPolicy` are result mappings like
  every other result, with `to_dict()` for JSON.
- **A junction is no component of a phased mission (from the 0.14 persona
  review).** A `PerfectReliability` node of a phase's diagram (a vote
  point, or one `FaultTree.to_rbd()` draws) was a component of the
  mission that could fail: it had a Birnbaum importance (the mission's
  reliability), a risk achievement worth and a place in every measure's
  dict, where the diagram's measures leave it out. The mission's
  `components` now leave the junctions out, as the diagram folds them out
  of its structure, so the measures have the real components alone, and
  the mission of one phase gives the diagram's values at the phase's end.
  `PhasedMission.analysis_routes()` also said every analysis was exact
  for a mission with a component that has no exact or numerical
  reliability (a `StandbyModel` only simulations take), while `sf()`
  raised: the exact analyses are now routed as refused with that
  component's message, and as numerical when a component's reliability
  is, as the diagrams' routes have it.
- **An irrelevant node behind a junction is found (from the 0.14 persona
  review).** `find_irrelevant_components()` and
  `structure_check["irrelevant_nodes"]` missed a node in parallel with a
  path through a `PerfectReliability` junction alone (`s-a-j-t` with
  `a-x-t`): `x` is in no minimal path set and has a Birnbaum importance
  of 0, but the structure was read before the junction was folded in.
  They now read the structure with the junctions folded in, as the path
  and cut sets do; a junction itself is no component and is never listed.
- **A network refuses surpyval's distribution itself (from the 0.14
  persona review).** `Network` took `surv.Weibull` (the class, not a
  model of it) for a link or node, and failed later with surpyval's own
  error; it now refuses it where it is given, as the diagrams and trees
  do, saying to fit it or give its parameters.
- **A fixed probability among lives, in a network (from the 0.14 persona
  review).** `Network.mean()`, `barlow_proschan_importance()` and
  `mean_uncertainty()` refused a network with any fixed-probability
  element, even a perfect link given as `0.0`, where a diagram and a
  tree give the finite answer: a fixed element fails at the start or
  never, so it has no density (no share of the failures over time) and
  the mean is `inf` where it keeps the terminals joined. They now refuse
  only when every element is fixed, and `mean(method="simulate")` is
  taken likewise. With every element fixed, a diagram's and a tree's
  `barlow_proschan_importance()` gave `{node: nan}` silently where the
  network refused: all three now refuse it, with the mean's reason (no
  lifetimes), and `analysis_routes()` says so.
- **The classes' methods take the same arguments (from the 0.14 persona
  review).** `FaultTree.criticality_importance(t, kind=)` and
  `differential_importance(t, kind=)` take the success-oriented form,
  and `fussell_vesely(t, fv_type=, method=)` the path-set form, as
  `NonRepairableRBD` and `Network` do, agreeing with `to_rbd()` with and
  without common-cause groups. `FaultTree.mean(method="simulate",
  mc_samples=, seed=)` and `FaultTree.random(size, seed=)` estimate and
  draw the times to the top event through the tree's diagram (the draws
  are `to_rbd()`'s), where a tree had no simulation at all. `Network`
  has `minimal_cut_sets()` and `minimal_path_sets()`, lists smallest
  first as every other class gives them (`cut_sets()` and `path_sets()`
  stay, as sets), and the README's table shows them. A simulation
  option given to an exact call (`mean(mc_samples=100)`,
  `sf(50.0, seed=1)`) is refused the same way everywhere, a
  `ValueError` saying it applies only to `method="simulate"`: a diagram
  raised `TypeError`, a network and a mission `ValueError` for
  `mc_samples` and nothing for `seed`. `mc_samples` and `size` are
  checked in `NonRepairableRBD.mean(method="simulate")` and `random()`
  (0 gave `nan` with numpy's warnings, 1.5 a numpy error), and an
  interval (`mean_time_to_failure_interval`,
  `PhasedMission.reliability_interval`) refuses fewer than two
  samples, where it returned a `nan` interval silently; both say
  `method="simulated"` in their `ConfidenceInterval`. A common-cause
  group's own parameters can be given to the uncertainty under its
  members' tuple by their lever names (`{("a", "b"): {"ccf_beta":
  dist}}`, as `levers()` keys them), which was refused as not a
  parameter of the members' model ("Did you mean 'beta'?"), besides
  under the `CCFGroup` as before.
- **Messages and printing (from the 0.14 persona review).** A misspelt
  keyword (`rbd.sf(t=50)`) is Python's `TypeError` for it, where the
  time check said "x is required", and that message names the kind of
  diagram ("this network", "this fault tree"). `RBD.from_dict` of a
  document with no `"type"` says so. `bx_life("10")` is refused as not
  a number, and a B-life the reliability never falls to (a fixed
  survivor in parallel keeps it at 0.9) says the target is never
  reached and what the reliability never falls below, where it asked
  for an `upper_bound`. A number landing in `working_nodes` or
  `broken_nodes` (`mission_availability(0, 100)`) is refused naming the
  argument, where it was "'int' object is not iterable", through one
  check every method that holds nodes shares. `analysis_routes()`
  returns an `AnalysisRoutes` dict that prints one method a line,
  `name: route -- reason`, with `to_dict()` for JSON, in every class.
  `NonRepairable` prints its life model, its replacement and its costs.
  The measures at `Q = 0` (`t = 0`) give their documented `nan` without
  numpy's warnings; a network's measure of an irrelevant link prints
  `0.0`, not `-0.0`. `with_levers` names the kind of diagram in its
  message for an unknown key (a diagram no longer mentions the repair
  crews). `path_set_probabilities` refuses a missing node with a
  `ValueError` naming it, and a time in place of the probabilities, and
  its values are in `minimal_path_sets()`'s order, as documented.
  `FaultTree.from_rbd` warns that a diagram's capacities are left out.
  `FaultTree.sf` and `Network.sf` (and their measures) take a 2-D array
  of times, shaped as given, as a diagram's do. `levers()` and the
  Greeks guide say that nested diagrams' and composite models' units are
  not reached. The tutorial's controller criticality reads 0.916 (it
  said 0.922), the costs lesson's share of years above the mean 0.48,
  and the quickstart uses `minimal_path_sets()` and
  `minimal_cut_sets()`.
- **`expected_events` counts a common-cause group's tests that take
  time (from the 0.14 persona review).** A group whose members' tests
  take time (a `duration`) had no planned outages over a window, and its
  down time was the instant tests' (a 1oo2 pair tested together for 8
  hours a year with a 0.1 beta factor: 0 outages and 84 h of down time
  over ten years, where the same pair without the group counts 9 and
  81 h, and `mission_unavailability` gave 156 h): the groups' chains
  were followed between the pieces of the integrals without their tests
  among the pieces' edges, and a test's jump was no event. The members'
  tests that take time are now the system's planned outages at exact
  times, from the chains just before and at each test, as a node's
  scheduled outages are, and the chains' bends are the integrals'
  pieces' edges: `system_planned_outages`, `system_downtime` (now `t -
  mission_availability(t) · t` again) and the members' down times agree
  with the pair without the group when nothing is shared, and with the
  simulation.
- **`mission_unavailability` with a common-cause group whose tests or
  repairs take an exponential time.** The transient after a test, at
  the test's or repair's rate, fell inside pieces of the integral far
  longer than it and was missed: the same pair's tests of 8 hours on
  average gave the instant tests' value (0.00096 for 0.00138 over ten
  years). The group's chain now bends, for the integrals, at geometric
  offsets after each test at the transients' scales, and the integral
  of the unavailability refines to those scales, as it does to a unit's
  closed form. `mission_availability` and `expected_events` take the
  same pieces.
- **A common-cause group's members keep their own test offsets through
  `with_levers`, and `levers()` lists them.** A group's levers were the
  first member's spec, rebuilt for every member: moving the group's test
  interval (or any lever) lost a staggered member's `offset`, so the
  derivative `parameter_sensitivity` reported for the interval was the
  pair tested together's (-9.8e-5 for -5.8e-5), and with tests that can
  miss a failure nonsense (-10.4). The levers the members hold at one
  value are the group's, moved in each member's own spec; a member's
  offset, its place on the calendar, and any lever the members hold at
  different values, are the member's own, under its name, in the range
  the constructor checks (`[0, interval)` for an offset). A group's test
  at the end of its calendar's period could also be worked out a
  rounding past it (3 × 99.9 for 299.7) and skipped by the chain, which
  then lost that member's full test (the unavailability doubled at
  intervals near 100): it is now the period's end.
- **`expected_events` counted a test at the end of its period twice
  (from the 0.14 persona review).** The counts over a window are
  extended, once every component has settled, a period at a time: a
  test a rounding short of the period's end (248.642 + 6 × 731.3, for
  a period ending at 248.642 + 5 × 731.3 + 731.3) fell in the period
  and was counted again in the extension, a quarter more planned
  outages for a staggered pair tested every 731.3 hours. The period
  now ends at such an event.
- **From the 0.14 persona review, smaller.** `BetaFactor` and `MGL`
  check their parameters as numbers, as `AlphaFactor` does (`True` read
  as 1, and `"0.1"` raised a bare `TypeError`); `CCFGroup` refuses one
  name for its members (`"v1"` read as the members `v` and `1`);
  `differential_importance` over several windows gives one share per
  window, as the other measures do, where it gave the first window's;
  the importance measures at a test's instant are documented as of the
  state just after it (a pair tested together cannot then be down, and
  its ratio measures are 0/0, NaN), as `point_availability` is; a
  shared cause's system failure in `simulate_timelines` is documented
  as the member's whose fall took the system down, and the timelines
  guide no longer says groups are refused; the README's capability row
  for a beta-factor group with revealed failures shows the group's own
  routes, exact, from a diagram of exponential members and repairs (its
  catalogue diagram had a block-replaced node); and a model's constant
  failure rate is kept while the model lives, where every diagram built
  around the same model (hundreds, in `optimal_inspection_intervals`)
  worked it out tens of times over: a staggered search over four
  intervals for a 2oo3 MGL group takes 2.6 s for 13 s, and without the
  group 0.6 s for 6.8 s.
- **A component with hidden failures repaired minimally was computed as
  if every repair renewed it.** A spec with `"repair": {"q": 1}` and an
  `"inspection"` went to the tested unit's curve before the imperfect
  repair was looked at, so `point_availability`, `mission_availability`,
  `expected_events` and `expected_cost` returned the renewed (`q = 0`)
  unit's values (0.45 at 40 for a Weibull life (10, 1.5) tested every 10,
  against 0.29 simulated), while `analysis_routes()` said they refuse,
  and `availability()` took that value as its exact mean. They now refuse
  as the routes say (its failures are found only by its tests), and a
  run's means fall back to the simulations' own.
- **The cost analyses refuse a diagram with nothing priced.** With no
  cost at all, not even an acquisition cost, `cost()` returned `None`
  (and `.mean` of it failed), `expected_cost` zeros and
  `expected_cost_rate` and `total_cost` `0.0`, while `analysis_routes()`
  said `cost` was simulated. They now refuse with `routes.Refused`
  ("Nothing is priced: give the components a repair_cost, ..."), as
  every analysis refuses a diagram with nothing it works on, and the
  routes say so; `compare(quantity="cost")` refuses the same way. With
  an acquisition cost alone they give the one-off purchase and no
  running cost, exactly, as before, and `availability()`'s `cost` stays
  `None` with nothing at all priced.
- **From the 0.14 persona review of repairable systems.** A nested
  `RepairableRBD` that carries costs is warned of when the outer diagram
  is built, naming the node, as the outer one does not count them; in
  `expected_events` a nested node's `node_preventive` and
  `node_corrective` are its system's planned outages and failures, as
  the simulation counts them for the node (its preventive count was 0);
  `spares_demand` and `spares_stock` refuse by default with a nested RBD,
  naming the components counted, where they left its components out
  silently. The parameter uncertainty methods say, by default and given a
  nested node, that a nested diagram's fits are not drawn here (its own
  methods take them), the default refuses with `routes.Refused` when no
  component's model is a fit, and `analysis_routes()` quotes that
  refusal in the methods' reason (they stay simulated, given the uncertain
  nodes). `parameter_sensitivity` over time leaves out the `repair.q`
  lever of a minimally repaired component (`q = 1`), where it reported
  `nan`, as the values over time take `q = 1` only. One `RepairableRBD`
  object given for two nodes is refused as the outer diagram is built,
  naming the nodes, where a simulation failed late. A run's
  `delivered_fraction` (the production availability) is taken as its
  `mean_availability` is: exact where `mission_capacity` works it out,
  given the modules' histories where a conditional run applies, and the
  simulations' own otherwise (`sample_delivered_fraction`), with the
  interval's `method` filled in every case. `node_availability()` lists
  the components alone, as `node_sf` and the importance measures do,
  without the input and output nodes. `NodeState` and the guide say a
  state's `age` is on the diagram's clock (a duty component's operating
  age is `duty * age`). `spares_demand` convolves on a grid once per
  replacement likely in the horizon, with each distribution's transform
  taken once (about half the time, to the bit), and its docstring says
  how the cost grows; a diagram rebuilt with a lever moved reuses the
  renewal cycles and tested units of the components the lever leaves,
  for `parameter_sensitivity`.
- **Spares from new of a block-replaced component dead on arrival, put in
  at a block time in no time (#322).** The unit a block replacement in no
  time puts in may be dead on arrival, and the one put in at its failure,
  in no time, is at the block time too, after its replacement: it is not
  replaced there again. On the grid rounded up, `spares_demand` took it
  for one put in just before the block time and replaced there, unless
  dead on arrival too, and so counted replacements that never come: a
  Weibull life (100, shape 2) 10% dead on arrival, block replaced every
  60, was 0.035 out by 130 (the chance of exactly three replacements
  0.331, for 0.366 simulated). The count of a typical replacement's
  followers with repairs or block replacements that take time now keeps
  such a unit apart too (a block replacement or a repair in under a step).
- **A mixture life with imperfect repair simulates in a few seconds
  (#295).** A component whose life is a `MixtureModel` and whose
  repairs are imperfect (Kijima) drew each life left given its virtual
  age through surpyval's `conditional_gaps`: the mixture's quantile
  below a cumulative hazard of 20, and a root search of the mixture's
  `H` above it, which a Kijima unit's growing virtual age reaches ever
  more often (a 15,000 h run of the issue's diagram took about 53 s,
  and 20,000 h did not finish). It is now drawn by Newton's steps on the
  mixture's cumulative hazard, worked out from its components, in about
  4 evaluations a draw (that run: about 2.6 s). The draws are the same
  roots to the last bits of the virtual age plus the life left, so
  seeded results with such a component change only in their last bits
  (about 1e-15 on the catalogue's diagram).
- **Importance measures with common-cause groups whose tests take time
  (#294).** While a member's test kept it off line it could not be up,
  and the system given it up was 0/0, so Birnbaum's measure, the
  improvement potential, the risk reduction worth, the criticality and
  the differential importance were NaN for every node, with no warning.
  Where a member's state has no chance, the system given it is now the
  system with the member held in that state, as for a node outside the
  groups: with no shared cause the measures are the independent members'
  own.
- **A component that never fails is a junction again.** A `RepairableRBD`
  component whose life is a probability of failing of 0
  (`FixedEventProbability` at 0, as a vote point is often drawn) was
  refused by the exact methods since a probability per demand was (and
  before that was read as a mean life of 0, an availability of 0). It is
  now a junction, as a life of `PerfectReliability` is: it never fails,
  every analysis leaves it out, and a cost or schedule given it is
  refused.
- **Conditional survival keeps its precision at old ages (#268).** The
  chance of surviving a further `x` given survival to an age `X` was the
  ratio `R(X + x) / R(X)`, which came out 0 once both were too small for a
  float: for a Weibull(100, 3) unit 1000 hours old, the next 10 hours'
  survival is 6.9e-14, where it gave 0. It is now worked out from the
  model's cumulative hazard, `exp(-(H(X + x) - H(X)))`, wherever the model
  has one (surpyval's models, and a diagram's own `Hf`), in
  `NonRepairableRBD.cs` and a node's age in `sf_given_state`. A diagram's
  own `cs` is still 0 once its reliability at `X` is below the smallest
  float, as its `Hf` is then infinite.
- **A probability per demand has no long run in a `RepairableRBD`.** A
  `FixedEventProbability` life (a unit that fails at once with that
  probability, or never) was read as a mean life by the long-run methods:
  `p = 0.1` gave an availability of 0.09 where the simulations give 0.999.
  The long-run values, frequencies, cost rate and importance now refuse
  it, as the values over time did, and the routes say so.
- **`RegressionNode` takes surpyval's accelerated-life models.** An
  Arrhenius, Eyring or power-law life was refused, its covariate count
  taken from its life model's parameters (two, for one stress); it is now
  the number of stresses the model was fitted with.
- **Results no longer depend on the unit of time.** A cold-standby
  group's grid started at time 1 whatever its lives' scale, and the
  density and hazard (and the reliability rate's parts) took steps of
  `1e-6` of time below time 1: in a diagram whose lives were about 1e-5
  of the unit long, a cold standby's probability of failing was off by
  up to 27% (and its density by 5%). Both
  are relative now: the grid starts at the typical life, a step is `1e-6`
  of the time (of the shortest typical life at time 0). A regression
  node's check for a proper survival curve looks just after 0, not at
  `1e-9`.
- **Proportional differential importance over parameters does not depend
  on the unit.** A LogNormal's `mu` (the log of a time) was moved by a
  share of itself, which changes with the unit (in hours its share of one
  diagram was 0.89, in years 19); a proportional change of it is now a
  proportional change of the time (`d mu = epsilon`), as for a Cox-Lewis
  process's `alpha`. A regression node's covariate, whose zero is its
  unit's, is refused (`change="uniform"` takes it).

## [0.13] - 2026-10-09

Simpler, faster and harder to misuse. Each computation now has one
implementation (#204): a simulation's random numbers are counter-based, a
function of the seed, the stream, the simulation and the draw alone
(#209); every timeline is recorded by the event loop (#205); numba's engine
takes every level's events in one loop (#206) and keeps whether each level
works up to date without truth tables (#255, #254); a decision diagram has
one search and one replay (#207); and a run's changes are put in time order
by numpy alone (#208). The exact curves are built several times as fast,
an MTTF takes a few hundred evaluations where it took thousands (#229),
and capacity runs, timelines and conditional runs spend less time around
the compiled loop (#246, #247, #248). Common-cause groups are worked out
module by module, linear in the groups rather than doubling per group, in
fault trees and non-repairable diagrams (#219) and in repairable ones
(#218), whose members' tests and repairs may now take time (#220); limited
repair crews refuse common-cause groups where they dropped them (#251,
#252); and `availability_rate` is exact just after a scheduled maintenance
(#240). From the 0.12 persona check (#213): a mixture as a repairable life
(#227), times first in the measures over time (#224), replacement intervals
from a calendar (#230), discounted costs from new and endless horizons
(#231), chunks of a plain run (#236), unavailability over time to its own
precision (#237), `to_dict()` on every result (#235), public levers
(#244), simulations of one diagram from several threads (#216), a shared
fitted model drawn once in parameter uncertainty (#214), messages that say
what to do and inputs checked where they are given (#232, #233), and docs
brought up to date (#238). What 0.12 deprecated is gone.

Behaviour changes: a `RepairableRBD` simulation's seeded results differ
from 0.12's, within their standard errors, as its random numbers are
counter-based (#209); exact curves move in their seventh or eighth
significant figure (a grid of 1,000 steps); a cost result's `mean`,
`cost_rate` and breakdowns, and the new `mean_availability`, are the run's
estimate (exact or conditional by default), the simulations' own being
`sample_mean` (#223); a model given for the input or output node is
refused (#217); costs, intervals and times given as text or booleans,
surpyval's distribution class in place of a model, and seeds that are not
whole numbers or lists of them are refused (#233, #232), as are unknown
nodes in `allowed=`, `offset_shares=` and `with_intervals` (#222) and a
component that fails and is repaired at once; a fixed-probability node's
simulated lifetime is 0 or infinite, so seeded draws of such a diagram
change; `compare(quantity="cost")` counts acquisition, and `cost()` with
only an acquisition cost gives a result (#234); a test offset within a
billionth of the interval is 0 (#237); a capacity run's probabilities can
differ from 0.12's in their last digits (#246); what 0.12 deprecated is
removed: calling `SparesDemand.mean()` or `std()` raises `TypeError` (they
are properties), as do `StandbyModel`'s and `LoadSharingModel`'s
`mc_samples`, `lower` and `seed`, and `StandbyModel`'s
`switching_probability` and `dormancy_factor` are given by name; and
surpyval 0.23 is required. Deprecated, to go in 0.14:
`optimal_inspection_intervals(offsets=)` (now `offset_shares=`), calling
`CapacityDistribution.mean()`, and the simulation options of an exact
`mean`.

### Added

- **A surpyval `MixtureModel` as a repairable component's life (#227).**
  A two-mode population (infant mortality and wear-out) fitted with
  surpyval's `MixtureModel`, which a `NonRepairableRBD` took, was refused
  by `NonRepairable`, and so by `RepairableRBD`, with "Unknown reliability
  function". It is now taken wherever a parametric life is: the exact and
  numerical analyses use its survival function, distribution, density
  and mean; the simulations draw its lives from their streams, one uniform
  a draw, by inverting its distribution function (it has no quantile
  function, surpyval #651), on both engines; and imperfect repair and a
  start from an age draw its life given the age through its cumulative
  hazard. Its parameters cannot be drawn by the uncertainty methods
  (expectation-maximisation leaves no covariance), which now say so,
  where they said to fit it with surpyval; a list of models can stand in.
  Any other life is refused naming the component and what it was given.
  A `NonRepairableRBD` draws a mixture as surpyval does, as before.
- **A repairable diagram's measures take their times first (#224)**, as a
  non-repairable diagram's do: `birnbaum_importance(5.0)` is
  `birnbaum_importance(x=5.0)`, and `barlow_proschan_importance(100.0)`
  takes its `window`, where the time was taken for node names ("'float'
  object is not iterable"). A number, or numbers none of which is a node,
  given first are the times, for the importance measures (Birnbaum,
  criticality, improvement potential, risk achievement and reduction
  worth, Fussell–Vesely, joint and differential) and
  `parameter_sensitivity`; node names are node names, as before.
- **Replacement intervals from a calendar (#230).**
  `optimal_replacement_intervals(allowed=...)` chooses each component's
  age-replacement interval from a list (one for every component, or a dict
  of a list each; `inf` among them for never), every combination tried
  when there are at most 2000, as `optimal_inspection_intervals` chooses
  tests': replacement every four weeks, say, rather than at 497 hours. The
  0.12 notes said it took `allowed` already; it did not. Its docstring now
  says the plan is the best for the long run, and that a new plant, whose
  units' first replacements fall together, can cost more in its first years
  (#234).
- **The discounted expected cost from new (#231).** `expected_cost(t,
  discount_rate=r)` discounts each cost when it falls, where `total_cost`
  spends the long-run rate from the start: `exp(-r t) C(t) + r * integral
  of exp(-r s) C(s)`, by parts from the expected cost from new, on
  Gauss-Kronrod pieces halved until within 1e-8 (closing in on the jumps
  of scheduled tests and replacements). The ten-year pump of `total_cost`'s
  example is worth 114,528 from new against 114,538 at the long-run rate.
  The result's `discount_rate` says it is a present value.
- **Endless and many horizons (#231).** `total_cost` (and
  `allocate_redundancy`) take an endless horizon when the costs are
  discounted: the acquisition and `rate / r`. `total_cost` takes an array of
  horizons too, as `expected_cost` does.
- **Chunks of a plain run (#236).** `simulate_chunk` and
  `availability_from_chunks` take `control_variate=False` and
  `conditional=False`, so a split run gives the means
  `availability(..., control_variate=False)` gives, where merged chunks
  always took the default ones. Given to `simulate_chunk`, it is kept with
  the chunk (and its saved form); chunks made with different ones do not
  merge. True, which simulates a twin or the modules alone, is refused.
- **Unavailability over time to its own precision (#237).**
  `RepairableRBD.point_unavailability(x)` and `mission_unavailability(t)`
  take what `point_availability` and `mission_availability` take and work
  out the probability of being down itself, where one less the
  availability rounds to 0 below about 1e-16: a component with an
  exponential life and repair by its closed form, the others from their
  curves of being down, and repair crews and common-cause groups through
  their chains. For a pair of valves failing once in 10^9 hours, repaired in
  8, `1 - point_availability(1000.0)` gave 1.1e-16 and
  `1 - mission_availability(8760.0)` 0; `point_unavailability(1000.0)`
  gives the exact 6.4e-17 and `mission_unavailability(8760.0)` 6.391e-17,
  so a small PFD(t) can be plotted on a log scale.
- **`to_dict()` on every result (#235)**, ready for `json.dumps`, for a
  service that hands results on: each field by name, arrays as lists,
  numpy numbers as Python ones, the results a result holds (its
  criticalities, cost or control variate) as their own `to_dict()`, and
  keys JSON cannot hold (tuple node names) as their text. An
  `AnalysisRoute`, `joint_importance`'s pairs (nested, `{first: {second:
  value}}`), a `Timeline` and `Timelines` have one too.
- **A simulated check of an exact mean (#233).** `StandbyModel`,
  `LoadSharingModel` and `DegradingNode`'s `mean(method="simulate")`
  estimates the mean from `mc_samples` draws (10,000 by default) with
  `seed`, as `NonRepairableRBD.mean` does; `method="exact"` refuses the
  draws' options.
- **A diagram's levers are public (#244).** `RepairableRBD.levers()` and
  `NonRepairableRBD.levers()` list what `parameter_sensitivity` moves, in
  the order it reports them, as `Lever` results: whose each is and its
  name, as the sensitivities key them, its value, the range of its values
  (one outside it is refused), whether it is discrete (one more standby
  unit or repair crew), and whether it moves a calendar its component
  shares with others (whose long-run sensitivity takes its schedule
  apart). `with_levers({lever: value})` builds the diagram with levers
  moved, as the sensitivities move them (a test interval taking its full
  tests with it, a common-cause group's members moved together), so that
  a what-if agrees with them. A report or an app no longer needs the
  private `repyability.rbd._sensitivity` to name, show or move the levers.

### Changed

- **Behaviour change: a `RepairableRBD` simulation's random numbers are
  counter-based (#209), so seeded results differ from 0.12's.** Uniform `k`
  of simulation `r` from a stream is now the `k`-th of numpy's Philox
  generator keyed from the run's seed and the stream's name, from the
  counter `(0, r, 0, 0)`: a function of those alone. Each block of
  simulations had a PCG64 generator of its own, whose numbers went to a
  simulation by the block's width, which followed from the component's
  models and the window, so a component's draws hung on how they were laid
  out. Now they do not: the layout (the blocks' widths and chunks) only
  decides how fast they are worked out, and `compare` and the control
  variate no longer give two systems' streams the same widths, which could
  make a seeded run's simulations differ with and without them. Results
  are as accurate as before, with other numbers: a seeded run gives
  different estimates, within their standard errors. With numba, Philox
  is compiled and a run takes as long as before; without it, working the
  numbers out takes longer (about 90 ns a uniform rather than 5), and a run
  of eight components on the Python engine took about a sixth longer.
  Engines from other
  packages read the run's blocks as before, but their numbers changed:
  `engines.API` was raised to 2 (and to 3 with #255).
- **`simulate_timelines` always records its histories in the event loop
  (#205).** On the Python engine, independent components' histories were
  drawn from their streams by a second implementation of their lives and
  repairs; the event loop now records them as it runs, as it did for every
  other diagram. The histories are the same, bit for bit, and
  `TimelineSimulation.method` is always `"event loop"` (it was `"streams"`
  for those diagrams). Without numba, such a run is slower: a bridge of
  five units over 20,000 simulations takes 7.6 s where it took 3.0 s, and
  a system with a nested diagram 9.7 s where it took 0.8 s. The numba
  engine, which records in its own loop, is unchanged; recording in the
  Python loop now costs about a quarter of the loop's own time, where it
  cost nearly a half.
- **A component that fails at once and is repaired at once is refused**
  when the `RepairableRBD` is built (an `ExactEventTime` of 0 for both its
  life and its repair). A simulation would change its state without end:
  `availability()` never returned, and `simulate_timelines` refused it.
- **numba's engine takes every level's events in one loop (#206).** The
  system's own events and a nested RBD's were written out twice in the
  compiled loop; one loop now takes both, a nested RBD's to its next change
  as it is wanted. Results are the same, bit for bit. A system with nested
  RBDs runs faster (a three-level system in about half the time), the
  others as before.
- **A decision diagram has one search and one replay (#207).** The search
  (`bdd.search`) and the replay (`shannon.replay`, `replay_gradient`) are
  each written once and run as Python or compiled by numba as written,
  where numba is installed and a core is large; the compiled search's
  separate design, its packing of states into integers and its fall back
  to Python for a wide frontier are gone. Plans are the same, step for
  step, and values the same, bit for bit, checked against plans and values
  recorded before the change. A core's compiled search takes about a third
  less time (a 12 by 24 grid, 0.15 s rather than 0.23 s); a compiled
  replay of 1,000 sets of probabilities takes 0.45 s rather than 1.0 s,
  and of its gradient 1.8 s rather than 2.9 s.
- **A run's changes are put in time order by numpy alone (#208).** The
  compiled radix sort and merge (`_time_order`, taken where numba was
  installed and a run had a million changes or more) are gone, with their
  tuning constants. The +1 and -1 changes of state are netted by one sort
  of integers (each time's bits above the change's sign), and the
  capacity's changes by one sort of (time, change) pairs. Results are the
  same, bit for bit. Without numba, a run of a million simulations puts
  its changes in order about 2.5 times faster than before; with numba, a
  capacity run of a million simulations takes about a tenth longer, and an
  availability run as long.
- **The compiled engine keeps whether the system works up to date, at
  every level, and builds no table of states (#255).** For a system of up
  to 20 components, and for every nested RBD, it built a table of whether
  the system works in each of the `2^n` states of its components, again
  on every run: a tenth of a second for 20 components, half of a short
  run. It now keeps the structure up to date as components change, as it
  did above 20 components, at every level in one structure; that is as
  fast as the table at every size measured (and a seventh faster at 20).
  A 1,000-simulation run of two lines of ten components takes 0.036 s
  rather than 0.119 s. Results are the same, bit for bit. A nested RBD of
  more than 20 components, which ran in Python, is now compiled.
  `engines.API` is now 3: the run's arrays an engine is handed changed
  (the system's no longer ends with a table, and `_System.kept` lays out
  every level's structure).
- **A run works out each stream's key once (#254)**, not once for each
  block of its draws: 40 keys rather than 800 for 20,000 simulations of
  20 components, about 0.035 s of a 0.65 s run. `_streams.Block` takes
  the key (`Plan.block` gives it). Laying the draws out more tightly was
  tried and left out: giving each simulation its own limit, extended
  alone, and starting nearer the expected draws worked out a third fewer
  values, but running again the simulations that ran out cost what that
  saved. Most of the draws' time is the models' quantile functions,
  whose overhead per value is raised in surpyval (SurPyval#769).
- **Faster capacity runs, timelines and conditional runs (#246, #247,
  #248)**. Timelines and conditional runs give the same results, bit for
  bit; a capacity run's probabilities can differ in their last digits.
  - A capacity run adds up equal levels with a sorted reduction rather
    than `np.add.at`, which sums a level's rows in another order (its
    probabilities equal to rounding, its levels the same), and tidies each
    level once: 25 redundant pairs with capacities (50 components),
    2,000 h, 500 simulations with numba, 0.31 s rather than 0.39 s; 70
    pairs on the Python loop, 3.5 s rather than 3.8 s.
  - A timeline's changes' histories and positions are worked out once,
    where every measure worked them out again, and a unit's own changes
    no longer store their index (their position): `simulate_timelines`
    on a 12-component bridge feeding a vote, 20,000 simulations, 0.69 s
    rather than 0.76 s, and the measures over its result 0.68 s rather
    than 0.79 s.
  - A conditional run puts the modules' changes in order with one sort
    (of a key that grows with the simulation and the time; equal keys
    then put in order exactly) rather than two multi-key sorts, and finds
    each joint state's stretches once: on a standby system of five
    components, 20,000 simulations, ordering the changes takes 0.11 s
    rather than 0.43 s, and a default `availability()` 7.1 s rather than
    7.5 s.
- **surpyval 0.23 or later is required** (0.22 was). Its next release drops
  0.22's name for a limited-failure population's share that ever fails,
  `p`, for `lfp_p`, which 0.22 does not know, so no example could be
  written for both; 0.23 also pickles its fits (SurPyval#573) and takes
  `success_run`'s level as `alpha_ci` (SurPyval#580). RePyability's
  workarounds for 0.22 are gone: a system of fitted models goes to `n_jobs`'
  worker processes as it is, rather than in its saved form, and models are
  read by `lfp_p` alone. Files saved before 0.10 with `p` in a model's
  extras still load.
- **The exact curves are built several times as fast** (`point_availability`,
  `mission_availability`, `expected_events`, `expected_cost` and the exact
  means a simulation run takes by default, #187). A 12-component system's
  exact mission availability over 5,000 h takes 0.33 s rather than 1.76 s,
  and a 70-component one's 0.86 s rather than 3.7 s:
  - each component's curve is built on a grid of 1,000 steps over its
    typical up time, rather than 2,000. The error falls as the square of
    the step: about 4e-7 at a point (up to 4e-6 soon after the start), and
    about 4e-8 in a mission average, four times what it was. Exact values
    change in their seventh or eighth significant figure;
  - a curve that has not settled at its long-run value is followed to
    where, judging by how fast it is settling, it will have, rather than
    four times as far: most of the work went on curves that had long since
    settled;
  - identical components (the same life and repair models, the same state
    at 0, with no schedule, tests or imperfect repair) share one curve;
  - each series in a curve's convolutions is transformed once.
- **A model given for the input or output node is refused (#217).** The
  input and output nodes are inferred from the edges and never fail, so a
  model given for one was dropped: forgetting a component's edge to the
  output node made it the output node, and the answer changed with no
  warning. Both RBD classes now refuse it as an invalid structure, naming
  the edge most likely missing ("'belt' is the output node ..., so the
  model given for it would be ignored: did you forget an edge from 'belt'
  to the output node?"). `PerfectReliability`, or a fixed probability of
  failing of 0 (as a `node_availability()` of 1 gives), may still be given
  for an end, and `on_infeasible_rbd="warn"` keeps the old behaviour.

- **A cost result's `mean` is its run's estimate of the expected cost
  (#223)**, the value its `mean_interval()` gives: exact where the exact
  methods work it out (by default since 0.12), taken given the modules'
  histories where those apply, and otherwise the simulations' own.
  `mean_se`, `cost_rate`, `by_category` and `by_component` follow it, the
  breakdowns exact or conditional too (but under `control_variate=True`,
  whose twin controls only the total). The simulations' own mean and its
  error are the new `sample_mean` and `sample_se`. Likewise the new
  `AvailabilityResult.mean_availability` is the estimate
  `mean_availability_interval()` gives, and `sample_mean_availability`
  the simulations' own, `system_uptime / (n_simulations *
  time_simulated_to)`. In 0.12 a result carried two expected values, and
  `mean`, `cost_rate` and the breakdowns were the noisier one, up to 3%
  off the exact value in a persona's study. Both results' reprs now
  summarise the run (the estimate, its standard error and method, the
  simulations' own mean and spread), where they printed every sample.
  `control_variate=False` keeps the simulations' own values, as before.

- **A fixed-probability node's simulated lifetime is 0 or infinite.**
  `NonRepairableRBD.random()` took surpyval's draw for it, a 0/1 event
  indicator, as a time, so the samples of a diagram with one did not
  follow its `sf` (the docstring called them "not meaningful"): the node
  now fails at the start with its probability, and otherwise never, as
  `sf` takes it. Seeded draws of such a diagram change. An MTTF estimate
  (`mean_time_to_failure_interval`, `mean(method="simulate")`) refuses a
  diagram of fixed probabilities alone, as the exact `mean` does: it fails
  at the start or never, and has no lifetimes to average.
- **An MTTF takes a few hundred evaluations of the survival function
  (#229),** where it took thousands: the integral split at every knot of
  every node model (127 quantiles each) and doubled into the tail up
  to 1e300 at once. It now starts from a few pieces a decade (one up to
  where the curve first falls by 1e-6), the knots thinned to two a decade
  but every kink kept (a numerical curve's grid, where a support starts),
  each piece integrated by the Gauss-Kronrod (7, 15) rule, whose Gauss
  points bound its error at no extra cost, and the tail followed only
  until it is 0. A diagram of 20 different Weibulls in series takes 513
  points where it took 63,100, to the same 1e-10. `Network.mean()` on the
  issue's 10x10 grid takes 7 s, where it took 209: its replay evaluates
  more times at once too (11 a chunk, at 12 ms a time, where two took 28
  ms), as does `sf` at many times.
- **A network refused as too meshed is refused at once after (#229)**:
  each call repeated the search that refused it (seven seconds on an 11x11
  grid).
- **Fussell-Vesely on a meshed structure takes half the memory (#229)**:
  the decision diagrams' table of combinations worked out starts again
  past half a million, where it kept 1.6 million (250 MB) for a mesh of
  50 nodes; a cofactor leaves the nodes after its variable alone.
- **Choosing the test intervals of a common-cause group, or of a unit
  whose tests take time, is faster (#229).** A group's chain keeps
  `exp(G dt)` for the steps it takes again, period after period, where it
  summed the series anew each time (48,000 times for one plan of a 2oo3
  group); a plan keeps its groups' states for its cost rate and its
  availability, and the plans of one search share the tested units'
  models. Each plan of the issue's 2oo3 group takes 0.2 to 0.3 s where it
  took 1.4 to 6.5, and its choice among five intervals 32 s where it took
  506. A tested unit's walk convolves directly or by FFT without scipy's
  choosing each time.
- **Of interval plans as good, the search keeps the first it tried
  (#229)**: plans whose cost rates are within 1e-10 of each other's, or
  whose availabilities are within 1e-10, are as good, where the last bits
  of their arithmetic chose between them. Which of identical members is
  tested more often no longer turns on them, and of plans that cost the
  same, the most available is chosen however their costs' last bits fall
  (as a stagger's offsets, which change no cost, are chosen).
- **`compare` is exact where both designs' expected values are (#236).**
  It simulated both designs with common random numbers even where the
  exact methods give the difference: two pump trains' availability
  0.005787 ± 0.000172 against the exact 0.005676. Now, as `availability`
  and `cost` take their means, where both `RepairableRBD`s' mission
  availability (and expected cost) are worked out, `compare` gives their
  difference with no error and no simulation (`method="exact"` on the
  result); `control_variate=False` simulates it as before
  (`method="simulated"`). A `NonRepairableRBD`'s `compare` gives the exact
  difference of the MTTFs where `mean` works both out, and simulates on
  request (`method="simulate"`, or where a `mean` is refused).
  `analysis_routes()` and the README's table say so.
- **`compare(quantity="cost")` counts the components' acquisition (#234).**
  It compared the running costs alone, so "is a second pump worth buying?"
  overstated the saving by its price: a second 20,000 pump "saved" 4,273 a
  year where it costs some 15,750 more to own. The cost compared is now what
  owning each design for the window costs, as `total_cost` and
  `expected_cost(...).total` count it, and a design priced by its purchase
  alone can be compared.
- **`cost()` with only an acquisition cost (#234)** gives a `CostResult`
  with no running cost, exactly, and the acquisition beside it, where it
  gave None (and `.mean` raised); so does `availability()`'s result. A
  system with nothing priced at all still gives None.
- **Inputs are refused where they are given (#233).** A cost given as
  text or as True or False (`repair_cost: "800"` was priced at 800, `True`
  at 1) is refused, as other non-numbers were, and so are an interval
  given as text (an inspection's `"interval": "8760"`) and times given as
  text (`sf("8760")`), with a TypeError naming them. surpyval's
  distribution itself (`surv.Weibull`) given where a model of it goes,
  which built and failed in surpyval at the first evaluation, is refused at
  once by a `NonRepairableRBD`, `RepairableRBD`, `FaultTree` or
  `NonRepairable`, saying to fit it or give its parameters; a repairable
  diagram given a life alone says it needs its repairs too. A part of
  `spares_demand` or `spares_stock` that lists a component twice, or a
  component in both a part and `nodes`, which stocked its spares on two
  shelves, is refused, as `allocate_redundancy` refuses a node in a train
  and `nodes`.
- **A test offset within a billionth of the interval is no offset
  (#237).** An offset of 0 puts a component's first test at its interval,
  but any positive one put a test at the offset, near the start: one more
  test, its cost and its outage, and a unit off line at once, so an offset
  worked out as a share of the interval fell on either side of the jump.
  An offset no more than `1e-9 * interval` is now 0. The constructor's
  docstring and the costs guide say what 0 and a small offset do.
- **Seeds are checked where they are given (#232).** A seed is a whole
  number from 0 to 2**32 - 1, a list of them, or None; a numpy
  `Generator`, refused deep in numpy before, is refused saying how to draw
  a seed from it (`seed=int(rng.integers(2**32))`).
- **Shorter reprs (#235).** A `SparesDemand` prints its mean, standard
  deviation and how many probabilities it holds, and a `ControlVariate` and
  a `ConditionalRun` their values and how many simulations, rather than
  their arrays. (A diagram's repr was already a summary, and so was the
  bound method printed when `()` is left off.)
- **Warnings point at the line that called the package (#232)**, where
  several pointed inside it.

### Deprecated

- **`optimal_inspection_intervals(offsets=)` is renamed `offset_shares=`
  (#222).** Its values are shares of the interval, where
  `with_intervals(offsets=)` and the plan's `offsets` are times, so a
  share passed to `with_intervals` undid a stagger without a word.
  `offsets=` still works, with a `FutureWarning`; 0.14 refuses it.
- **`CapacityDistribution.mean` is a property (#235)**, as the other
  results' values are and as 0.12 made `SparesDemand.mean`. Called,
  `mean()`, it still gives the mean, with a `FutureWarning`; 0.14 refuses
  it.
- **The simulation options of an exact mean (#233).** `StandbyModel`,
  `LoadSharingModel` and `DegradingNode`'s `mean(mc_samples, seed)`
  ignored them without a word where the mean is exact (or numerical); they
  now warn, with a `FutureWarning`, and 0.14 refuses them.
  `mean(method="simulate", ...)` simulates it.
- **The private names callers used for the levers (#244).**
  `repyability.rbd._sensitivity`'s `levers` and `Lever`, and its
  `_calendar_lever` and `_as_spec`, stay for 0.13 (its `Lever` tuple with
  a `bounds` field at its end), and may change or go in 0.14: use
  `levers()`, `Lever` (its `calendar` and `value`) and `with_levers`.

### Removed

- **What 0.12 deprecated.** `SparesDemand.mean` and `std` are properties
  alone: calling them, `mean()`, raises `TypeError` (#184). `StandbyModel`
  and `LoadSharingModel` no longer take `mc_samples`, `lower` or `seed`,
  which set a fit to simulated lifetimes that 0.12 removed (#149):
  passing them raises `TypeError`. `StandbyModel`'s `switching_probability`
  and `dormancy_factor` came after them, so they are now given by name, and
  a call that gave them by position is refused rather than misread.

### Fixed

- **`availability_rate` just after a scheduled maintenance** (#240). A
  component's rate was its whole curve differenced over its grid's step,
  which smoothed over a down time far shorter than a step: the greeks
  guide's valve, maintained for about 6 h on a grid of 0.04 to 0.08 days,
  had its rate a day after its replacement 1-2% low (0.0514, or 0.0509 on
  the coarser grid, for 0.0518). The down times a curve keeps off its grid
  (its dips, the later maintenances of an age-replaced unit and the return
  from a block replacement) are now differentiated on their own scale, and
  only the grid is differenced; a nested RBD's rate is its nodes' times
  their importance. The two guides' quoted rates change (0.0509 to 0.0518,
  0.07493 to 0.07491), each now within 1e-4 of its value on grids sixteen
  times finer.
- **`optimal_inspection_intervals` chooses the intervals of tests that can
  miss a failure (#221),** which 0.12 listed as numerical but refused: a
  component whose tests have a `coverage` below 1 keeps its full tests'
  interval, and its test interval is chosen among those that divide it,
  from `allowed` (an interval that does not is refused, by name, with
  some that do) or, left out, from every one in range.
- **Offsets and per-node options are checked (#222).** An offset given to
  `with_intervals` for a component with no tests is refused also when its
  interval is given (it was dropped); `allowed=` and `offset_shares=`
  dicts that name a node not chosen are refused, naming it, where a typo
  was dropped; a node that is not a component, in `nodes=` or
  `with_intervals`, is refused listing the components; and a plan from
  `optimal_inspection_intervals` has its `offsets` whether they were
  searched or not.
- **Parameter uncertainty draws a shared fitted model once (#214).** In a
  `RepairableRBD`, nodes holding the same fitted life but repair fits of
  their own (one fleet's life fit, repairs recorded by site) had their
  life drawn per node, by default, and no spec could share it: the
  intervals of `*_uncertainty` were some 40% too narrow, and the vega
  split wrong. Draws are now shared per fitted object in each role: a
  node may come under several inputs, a role of it under one
  (`{("a", "b"): {"reliability": "fit"}, "a": {"repairability": "fit"},
  ...}`), which the default now gives. In both diagram classes, a spec that
  draws one node and leaves others holding the same fitted object as they
  are is warned about. Seeded draws change where models were shared in
  some roles only.
- **A conditional run whose modules never changed state no longer reports
  a certain answer (#215).** When the dependent modules met only the state
  they started in, in every simulation (a standby pair that never went
  down), each simulation's expected values given them were the same: the
  run reported a standard error of 0, and a `tolerance` was met after the
  first batch, for the value of the rest of the system alone. Such a run
  now warns; a default run's mean intervals are its simulations' own
  (`method="simulated"`), and judge its `tolerance`; a run of the modules
  alone (`conditional=True`) has no error to give (`nan`), and runs on to
  `max_samples`. A run with no modules stays exact.
- **Common-cause groups no longer double the time per group (#219).** A
  `FaultTree`'s or `NonRepairableRBD`'s exact values conditioned on every
  combination of every group's shock outcomes: 15 groups took 2 s for the
  top event, and 8 over two minutes for the importance measures. A group is
  now conditioned on only within the smallest module of the structure
  holding its members, so groups in separate modules cost a sum each (the
  issue's 40 groups take milliseconds); where a module's groups would
  multiply past 64 outcomes, as a group of each kind of component across
  redundant trains does, their shared causes are written out as events of
  their own, repeated under every member they strike, which the decision
  diagram works out with the rest (30 groups across three trains in a
  tenth of a second). An MGL model's exclusive shocks are taken as
  independent causes that fail the same sets of members as often, which
  exist unless the model leaves out a set two pair shocks would fail
  together (`gamma = 0`), when such groups are conditioned on together, as
  before. The values are those of every combination, to rounding: the top
  event, `sf`, `ff`, the importance measures (Fussell–Vesely conditioning
  within the modules), `ranked_cut_sets` and the rare-event Fussell–Vesely
  (a product over the groups). The capacity distribution and the
  redundancy allocations still condition on every combination.
- **Common-cause groups in a `RepairableRBD` no longer take memory that
  doubles per group (#218).** The long-run values, the importance
  measures, the failure frequency (MTBF, MUT, MDT) and the values over
  time split each time by every combination of every group's members up
  or down: ten groups (pairs of tested units in series) were killed by the
  operating system for memory, with no message. Each group is now
  conditioned on only within the smallest module holding its members, as
  for a non-repairable diagram (#219), an owner's combinations worked out
  together a bounded chunk at a time: fifty such pairs take a third of a
  second, in flat memory. Where groups meet in one module (kinds of
  component across redundant trains) the values over time take far less
  too: with five kinds across three trains, `point_availability` at 200
  times took 42 s and 4 GB, and takes 0.1 s. Where a module's combinations
  would still be too many, the exact values refuse before working anything
  out, saying to simulate; the capacity distribution and the allocations,
  which still take every combination at once, refuse where that would
  take too much memory. The values are those of every combination, to
  rounding.
- **A common-cause group's members' tests and repairs may take time
  (#220).** The most common SIL calculation, a 1oo2 or 2oo3 with a beta
  factor and a mean repair time, was refused by every exact method. A
  tested member's level in its group's chain may now be off line for a test
  while working (where it neither ages nor is struck), under a test while
  failed, or under repair: a test or repair of a fixed length ends a fixed
  time after its test, and one of an exponential length at a rate, and a
  test that falls in a member's own test or repair is not done, as in the
  simulations. The long-run values, the importance measures and the values
  over time are numerical (to the members' own models' grids): the issue's
  1oo2, with an eight-hour MRT, has a PFDavg of 9.591e-4 against IEC
  61508-6's estimate of 9.609e-4. Refused, each saying what to do: tests or
  repairs of another distribution, a test of an exponential length
  followed by a repair of a fixed one, fixed lengths as long as the test
  interval, copies of such members in the allocations, and the failure
  frequency where their tests take time (planned outages). The chains'
  other refusals now say what to do too, and name a member as "the life of
  member 'v1'" where they printed "member 'v1''s".
- **Common-cause groups are no longer dropped with limited repair
  crews (#251).** With fewer `repair_crews` than jobs, `mean_availability`,
  `mean_unavailability`, the importance measures, the failure frequency
  and the capacity distribution gave the system without its groups (the
  crews' chain does not take common causes in), and `analysis_routes`
  called them exact. They now refuse, as the values over time did, and so
  does `node_availability`, which gave each component's value in the
  crews' chain without the groups, where a shared failure leaves one
  member waiting for the crew. The refusal now says to simulate, with
  `availability()` or `cost()`, which take both.
- **`ConfidenceInterval.method` names every case of a repairable run's
  mean (#223):** `"simulated"`, `"control_variate"`, `"conditional"` or
  `"exact"`, where the simulations' own mean and a controlled one were
  both `None`. The docs' examples are now checked for the `True` and
  `False`, strings, tuples and lists they quote, as well as their
  numbers: the costs guide's check that the interval holds the expected
  cost printed `False`, and the stepped simulation's first outage was
  quoted at a stale time.
- **Simulations of one diagram from several threads (#216)** crashed
  (`AttributeError: ... '_cancelled'`) or returned another seed's result:
  the event loop keeps a run's state on the diagram, and draws that cannot
  be streamed come from numpy's global RNG. The simulations now take turns,
  one run at a time in the process, so each call gives what it gives
  alone; the exact methods, and `n_jobs`' processes and the compiled
  engine's threads, are not held up.
- **`NonRepairableRBD.node_mttf()` leaves junctions out (#228)**, as the
  importance measures do, where it raised an `AttributeError` on a
  `PerfectReliability` node though `analysis_routes()` reported it exact;
  a `PerfectUnreliability` node's is 0. Both helpers have a `mean()`, as
  surpyval's models do: `inf` and 0.
- **`analysis_routes()` says what each method does on every kind of
  diagram (#239).** The routes test now calls every analysis the report
  lists (27 were never called) on a catalogue of 22 non-repairable and 49
  repairable diagrams, with junctions, k-out-of-n votes, every node class,
  every spec key, policy and option, and a guard that fails when a new one
  has no diagram. It found the report calling exact or simulated what the
  method refuses: `NonRepairableRBD`'s parameter-uncertainty methods on a
  diagram with a node that has no reliability or a structure too meshed to
  work out; `minimum_effort_allocation` off a series system (now found
  from the graph, a pass per node, rather than from the cut sets); a
  `system_capacity` whose nodes take their capacity from their models;
  and a repairable availability allocation with no component to allocate.
  Each is now refused in the report with the method's own message. The
  catalogue is shared by the engines' test, which checks that numba's loop
  agrees with the Python one on every diagram it runs, and the exact and
  numerical routes are checked against the simulation of the same
  quantity on each diagram (MTTF, reliability, availability over a window,
  expected cost).
- **A surpyval `MixtureModel` node** no longer breaks `analysis_routes()`
  or saving: its `dist` is only its components' distribution, so it was
  taken for a plain distribution of that name. It is saved with
  surpyval's `to_dict()`.
- **A node's name given alone is that node (#225).** `working_nodes="belt"`
  was taken as the nodes `"b"`, `"e"`, `"l"` and `"t"`, so the error
  changed from run to run with the strings' hashes, and a word made of
  one-letter node names was taken without a word. A string given to
  `working_nodes`, `broken_nodes` or `nodes`, on every method of either
  diagram class, is now one node, as `FaultTree.occurs("ab")`'s is one
  event; the unknown nodes are listed, in order, in one message.
- **The uncertainty methods take what the point methods take (#226).**
  `bx_life_uncertainty([1, 10])`, `time_to_reliability_uncertainty([0.99,
  0.9])` and `sf_uncertainty` of a 2-d array of times failed with numpy's
  errors, and `uncertainty_importance([10, 50], of="mission_availability")`
  blamed the window for its `x`: each now gives one row of draws per
  target, from the same parameter draws (each element what that target
  alone gives), with the times' shape; a percentage or reliability out of
  range is refused naming its argument. A life some of whose units never
  fail has an infinite mean in every draw, and `mean_uncertainty` infinite
  bounds, where it gave `nan` with numpy's warning.
- **A discount rate given per year with models in hours is warned of
  (#231).** `discount_rate=0.07` with models in hours discounts every cost
  after the first fourteen hours away: owning a 20,000 pump for ten years
  came to 20,021 where it is 114,538 at 7% a year. `total_cost`,
  `allocate_redundancy` and `expected_cost` now warn when the rate
  discounts the components' shortest mean life by more than `exp(-20)`, or
  a horizon by more than `exp(-1000)`, saying how to convert an annual
  rate (`math.log(1 + i) / 8760`). A long horizon at a high rate is no
  mistake, and is not warned of.
- **0.12's notes corrected (#230).** Its behaviour changes said an MGL group
  splitting a probability takes PRA's independent shocks: the default is
  mutually exclusive shocks, as before, and `shocks="independent"` is asked
  for. Its staggered-tests entry gave `optimal_replacement_intervals` an
  `allowed` it did not have (it has now, see Added), and the MGL example's
  probability is 0.0311.
- **Messages that say what to do (#232).** The names 0.12 removed (`N`,
  `max_N`, `n_sims`, `n_simulations`) are refused naming what took their
  place, where Python said only "unexpected keyword argument", and
  `fussel_vesely` names `fussell_vesely`. A node name with a typo (in a
  spares part, a train, a common-cause group, a state or an allocation)
  is answered with the closest name, whatever its case, and the
  components; a junction given where a component goes is called a
  junction. A role or parameter with a typo in an uncertainty spec is
  answered with the closest; a spec mixing the two says so; and
  `uncertainty_importance(of="cost_rate")` is `expected_cost_rate`. An
  outage log says which outage is wrong and how (not a pair, a start or
  end that is not a time, outside the window, ending before it starts)
  and, out of order, to give `merge=True`. Gates that form a loop say so,
  naming one, where the tree asked for its top event. `spares_stock` with
  repair crews says it has no simulation to fall back on, and what gives
  the stock when a crew is always free. And no message reads "'a''s".
- **`PerfectReliability()` is `PerfectReliability` (#232).** An instance,
  as a repairable diagram's node or a spec's `reliability`, is taken as
  the class, where the diagram refused it (a `NonRepairableRBD` took it
  already); a junction's spec without repairs is saved and loaded; and a
  `NonRepairable` given one says a life must end.
- **A single common-cause group (#232)** is taken by `ccf_groups=` as a
  list of one, by both diagram classes and `FaultTree`, where it was
  refused as "not iterable".
- **`NonRepairable(life, "instant")` (#233)** replaces in no time, as a
  spec's `"instant"` repairs, where it was taken as a model and failed at
  its first use; any other text is refused.
- **`UncertaintyResult.percentile` and `CostResult.percentile` warn of a
  share (#233)**: a `q` between 0 and 1 is taken on numpy's 0 to 100
  scale, as before, but warns that `percentile(5)` is the 5th percentile,
  where `interval()` takes shares.
- **An infinite risk reduction worth (#235)** no longer warns of dividing
  by zero in a `NonRepairableRBD` or `RepairableRBD`, as it did not in a
  `FaultTree`.
- **`FaultTree.from_rbd` keeps a common-cause member the logic makes
  irrelevant (#237)**, `b` in `a OR (a AND b)` with `a` and `b` in one
  group, where it was refused: the tree keeps it under the top event as
  `OR(G, AND(G, b))`, which is `G`, for the group's shared cause to
  strike it with `a`. 39 of 150 random trees with one common-cause pair
  were refused; every one now goes round.
- **Staggered tests in a common-cause group restore only the member
  tested (#237)**: each member is restored by its own test, as in the
  simulations; the costs guide said a shared failure was "found by
  whichever test comes first" and "twice as soon", as if a test restored
  both, which gives a little less (practice that restores both channels
  at the first test is not modelled).
- **The docs after 0.12 (#238).** The saving guide said a standby or
  load-sharing node with no exact reliability was fitted to simulated
  lifetimes, which 0.12 removed; the spares guide described `mean()` and
  `std()`, properties since 0.12; the common-cause guide, the concepts and
  `MGL`'s docstring said a member fails with probability `Q` exactly, where
  it is `Q` to first order (`Q - β(1 - β)Q²` for one shared cause, as in
  PRA's basic events: 0.0991 at `Q = 0.1`, `β = 0.1`); and
  `sf_given_state`, `remaining_life` and `mean_residual_life` said a
  number given as a node's state is refused, where it is its age.
- **0.12's features are easier to find (#238).** Junctions, pooled spares,
  discounting, whole trains, plans that keep both risks, common causes in
  fault trees and the unavailability over time are in the README's list,
  the docs' home table and the guide's index; the glossary defines
  junction, delta, gamma, theta, vega, differential and Barlow–Proschan
  importance, discount rate, fill rate, lead time, producer's and
  consumer's risk, and unavailability.
- **`help()` reads well (#238).** The package's docstring says where to
  start (the diagram classes, `analysis_routes()`, the docs); the API
  reference's cross-references read in `help()` as the names they link,
  where they showed as markup (the web pages, built from the source, keep
  their links); the sensitivity
  measures name the Greeks the guide calls them by; and `availability`'s
  longest options (`control_variate`, `conditional`, `engine`) point to the
  guide rather than repeat it. `initialize_event_queue` stays public, as
  the guide steps a simulation by hand with it, and the wheel keeps its
  tests (#167).
- **The values over time of a tested component with an exponential life
  are no longer refused on some platforms.** Where its tests or repairs
  take time, its curve follows its state from new until it is the long
  run's, which it took to be within 1e-15 of it. The state settles a few
  roundings from the long run's, how few depending on the platform's
  numerical libraries, and on some (CI's Python 3.12 and 3.13) it did not
  come that close: `point_availability`, `mission_availability`,
  `expected_events` and its other values over time were refused as not
  settled at times later than its curve can follow (some 2,000 tests). It
  now has to be within 1e-12, as a component's with any other life
  already did.

## [0.12] - 2026-10-04

Exact where there were estimates, and the sensitivities as one family. A
simulation run's expected availability and cost are exact by default where
the exact methods give them, and otherwise taken given its dependent
modules' histories, which a conditional run simulates alone, the rest exact
(#187, #189); a run controlled by the system itself is exact (#186).
Common-cause groups in a repairable diagram are followed over time, in the
simulations and in the allocations (#158); hidden failures whose tests or
repairs take time, or whose tests miss them, are numerical for any life
(#159); replacement on condition (#161) and repair crews around nested RBDs
(#162) are exact over time, and so is minimal repair in no time over a
window (#179); the spares of block-replaced components are counted, also
when their repairs or replacements take time (#160), and interchangeable
parts share one shelf (#183). The sensitivity measures read as one family,
the Greeks (#197): a repairable diagram's importance over time (delta,
#191), the sensitivity of its availability and cost to each lever (#192),
the shares of a change (#193), complements and substitutes (gamma, #194),
which component is moving the availability now and which caused the
failures (theta and Barlow–Proschan, #195, #199), and whose parameter
uncertainty widens the answer (vega, #196), with parameter uncertainty in a
repairable system and quasi-random parameter draws (#200). A repairable
diagram takes junctions, which are in no cut or path set (#175, #182,
#198); simulated timelines start from the plant as it is (#163); fault
trees take common-cause groups, demonstration plans keep both risks,
intervals are chosen for limited crews and staggered tests, total costs are
discounted and redundancy is allocated a train at a time (#184). Meshed
diagrams, networks and fault trees are worked out in a fraction of the
time, and a core too meshed to work out is simulated rather than built
without end (#171, #172, #173); with numba, large decision diagrams are
built and replayed compiled (#202); the analyses over a window cost little
more than the point curve (#164); and a capacity run's curve follows
`curve_points` (#190) and is built in linear passes (#201). Everything 0.11
deprecated is gone (#149).

Behaviour changes: what 0.11 deprecated is removed (#149): the old
simulation-count names and ignored arguments raise `TypeError`, a diagram
refuses a non-parametric node, and a standby or load-sharing model with no
exact or numerical reliability refuses `sf`, `ff`, `cs` and `mean()`,
leaving it to the simulations, where a fit to simulated lifetimes stood in;
`availability()` and `cost()` give the exact or conditional mean by default
(`method="exact"` or `"conditional"` in their mean intervals), and
`control_variate=False` keeps the simulations' own (#187, #189, #186);
`availability_from_chunks` refuses chunks with simulations missing, unless
`allow_gaps=True` (#176); a simulation over a window that is not positive
and finite is refused (#174), and so are bad counts and structures (#168,
#169, #178) and a count of `True` in the demonstration functions (#179);
junctions leave the minimal cut and path sets (#198); the window analyses
move by a few parts in 10^9, and the fixed planned outages after age
replacement and expected failures of hidden failures by up to a few in
10^4 (#164); `SparesDemand.mean` and `std` are properties, and calling
them, like `StandbyModel`'s and `LoadSharingModel`'s `mc_samples`, `lower`
and `seed`, warns until 0.13 (#184, #149); and surpyval 0.22 is required.

### Added

- **Junctions in a `RepairableRBD` (#182, #175).** A node given
  `PerfectReliability` (or a spec whose `"reliability"` it is) is a
  junction: it never fails, so a k-out-of-n vote can sit anywhere, such as
  two 2-of-3 stages in series, where before it could only be the output
  node's. It is no component: it is folded out of the structure
  (`modular.fold`: a series module leaves it out, a parallel one with it
  always works, a k-out-of-n one needs one fewer of the rest), so every
  analysis and both simulation engines see the components alone, and give
  what the same diagram drawn without the junction gives. The capacity
  analysis lets it pass what reaches it, up to a capacity if it has one; it
  takes no costs or maintenance, and cannot be held working or broken.
  `PerfectReliability` as a repairable component's life failed with
  "Unknown reliability function". A `NonRepairableRBD` node in the edges
  with no model is now told that a junction takes `PerfectReliability`, and
  `NonRepairable(PerfectReliability)` says to give it as the node itself.

- **One shelf for interchangeable parts (#183).** `spares_demand` and
  `spares_stock` sized each component's spares apart, where identical parts
  share one bin: the seals of a station's three pumps. `parts={part:
  [nodes]}` pools them under the part's name. The positions' demands are
  independent, so a part's is their sum; for its stock, a demand comes
  from each position with its share of the long-run replacement rates,
  finding its own position's spares on order as that position's demands
  do and the others' as at a random time. The positions may differ (one
  under age replacement, the others not). Thirteen stations of three
  wear-out seals, six weeks to restock, need 21 seals on three shelves for
  a 95% fill rate, and 17 on one. Members of one common-cause group, which
  their shared causes replace together, are refused; the results say which
  `members` a part holds.
- **Demonstration plans that keep both risks (#184).** Each demonstration
  function answered one question, so designing a test that a design at the
  target passes rarely and a good design passes often meant searching by
  hand; a success run that keeps the consumer's risk fails a design 50%
  better two times in three. `demonstration_plan(reliability,
  good_reliability, confidence, producer_risk)` gives the fewest units and
  the failures to allow (or, given `n` and the Weibull `shape`, the
  shortest test), and `mtbf_demonstration_plan` the least test time, for
  a constant failure rate: MIL-HDBK-781's fixed-length plans, keeping both
  risks. Both return a `DemonstrationPlan` with the plan's risks.
- **Intervals with limited repair crews, and plans applied (#184).**
  `optimal_replacement_intervals` and `optimal_inspection_intervals`
  failed with limited `repair_crews`, saying only to simulate, though
  crew-limited plants are the norm. They now refuse with the way through,
  and `assume_unlimited_crews=True` chooses the intervals as if every
  repair started at once. `RepairableRBD.with_intervals(plan)` gives the
  diagram with a plan's intervals (and test offsets), built as the
  diagram was, to simulate with its crews (`cost()`, `availability()`)
  or `compare()` with the schedules it has.
- **Staggered tests chosen with their intervals (#184).**
  `optimal_inspection_intervals` chose intervals but tested every
  component from its offset as given (usually 0), where testing redundant
  components apart finds a common-cause failure sooner: a 1oo2 with a 10%
  common cause has half the PFDavg with yearly tests six months apart.
  `offsets=` chooses the first tests' times too, as shares of each
  interval (a list, a dict per node, or `"stagger"` for even spreads),
  searched with the intervals; the plan's `offsets` gives them. At a
  PFDavg of 5e-4 that plan costs a third less than the best tested
  together. Of plans that cost the same, the most available is now chosen
  (it was the first found).
- **Discounted total costs (#184).** `total_cost` and
  `allocate_redundancy` were undiscounted, so over a 20-year life a copy
  bought now weighed the same as the running costs it saves later.
  `discount_rate=r`, a continuous rate per unit time of the models
  (`math.log(1.07) / 8760` for 7% a year in hours), gives the present
  value: the components bought at the start, the running costs discounted,
  the horizon counting as `(1 - exp(-r H)) / r`. A fourth pump train that
  pays undiscounted no longer does at 15% a year. `TotalCostAllocation`
  reports the `discount_rate`. Undiscounted by default, as before.
- **Redundancy a train at a time (#184).** `RepairableRBD.allocate_redundancy`
  copied single nodes, each in parallel with its own, so "should we add a
  fourth pump train?" could not be asked of it. `trains={name: [nodes]}`
  names chains of components in series that may be given copies as a
  whole: a copy is another path alongside the train into the node it
  feeds, which keeps its `k`, so copies of a train of a 2-out-of-3 vote
  make it 2-out-of-4. Each design is scored exactly, the copies drawn out
  as trains of their own, and `units` counts a train and its copies under
  its name (the result's `trains` lists their nodes). Given `trains`,
  `nodes` is by default none.
- **Common causes in fault trees (#184).** `FaultTree(..., ccf_groups=)`
  takes the `CCFGroup`s a diagram takes, over basic events: a tree could
  only draw a shared cause as a repeated event of its own. The top event
  probability and every importance measure sum over the groups' shock
  outcomes, exactly, as the diagram's do (a member conditioned on its own
  state through them); `ranked_cut_sets` gives each cut set's probability
  of its events occurring together, the shared causes included. `to_rbd()`
  and `from_rbd` keep the groups, where `from_rbd` refused a diagram with
  any, and the tree saves them. `from_rbd` drops a group none of whose
  members can affect the system, and refuses one with a member that cannot
  and one that can.
- **PRA's independent shocks for MGL groups (#180).** Splitting the
  probability, an MGL group's shocks were mutually exclusive (one shared
  cause at most), where PRA codes (SAPHIRE, CAFTA, RiskSpectrum) take each
  specific set's `Q_k` as an independent basic event: the two differ at
  second order in `Q` (a 2-out-of-3 group of `MGL(0.2, 0.3)` at
  `Q = 0.0311` fails with probability 0.010219 one way and 0.010192 the
  other).
  `MGL(..., shocks="independent")` combines them as PRA codes do (exact,
  over the unions of the causes that strike), to check a result against
  one; the default is as before. It is saved, kept by parameter changes
  and draws, and a `BetaFactor` or a single-shock MGL agrees either way.
  The guide and `MGL`'s docstring say so where the model is described.
- **`mean_residual_life(state)` on `NonRepairableRBD` (#179).** The mean
  remaining life given the components' states, the area under
  `sf_given_state` from now: `remaining_life` gives a percentile of it (the
  time to a reliability target), and this its mean.
- **Minimal repair in no time is exact over a window (#179).** A
  component repaired imperfectly (Kijima) was refused by every exact
  method. Minimally repaired (`q = 1`) and instantly, with no
  `replace_after`, preventive maintenance or tests, it is up throughout and
  its failures are a Poisson process whose rate is its life's hazard at its
  age, so it fails `H(t)` times by `t` on average, `H` its life's
  cumulative hazard. `point_availability`, `mission_availability`,
  `expected_failures`, `expected_events` and `expected_cost` take it in,
  its repairs charged their `repair_cost` alone, as the simulation charges
  them; `analysis_routes()` and the README's table say so. Its long-run
  values still refuse, as its rate of failures need not settle, and other
  imperfect repair is still simulated, the refusal naming what stands in
  the way.
- **Simulated timelines from the plant as it is now (#163).**
  `simulate_timelines` always started the components new.
  `state={node: NodeState}` now starts them as `availability(state=...)`
  does: their ages, a repair or maintenance under way, a nested RBD's own
  states. The histories are that run's simulations, each kept whole: a
  component down at 0 starts its history down, and the system its own in
  its state then, with no change at 0, so the time to the next failure
  and its cause can be read off today's plant. The event loop records
  them, in Python, as the compiled engine starts no component part way
  through a life.
- **Hidden failures whose tests or repairs take time, or whose tests miss
  them, for any life (#159).** A component with hidden failures had exact
  values only with tests and repairs in no time, and with tests that can
  miss a failure only for an exponential life; otherwise every exact
  method refused, and a proof test of hours on a valve tested yearly was
  simulated. Now a test of a working unit takes it off line (a planned
  outage) without ageing it, a failure is repaired once its test is over,
  the tests in the repair are not done, and a missed failure waits for the
  next full test, as in the simulation, numerically: the tests that find
  failures are the unit's regeneration points, and the cycle from one to
  the next is followed test by test, the unit's age at its tests a random
  walk on a grid (`_hidden_tests`), or, for an exponential life, its chain
  of states from test to test. The long run follows by renewal-reward over
  the cycle (with tests that miss, a Markov renewal over where the cycle
  starts in the full tests' period), and from new or from a state (up at
  an age, in a repair, or in its long-run state) the tests that find
  failures are a renewal process on the tests. So the long-run values, the
  frequencies and the planned outages at the tests, the cost rate (each
  test done charged), the importance measures, the availability over time,
  the expected events and costs of a window and
  `optimal_inspection_intervals` are numerical, to about 1e-8 (when a test
  is over, and a unit back in service, exactly). They agree with the
  closed forms and the sums of #144 where those apply, and with the
  simulation. Two valves of a 1oo2 pair proof-tested together for about
  3.6 hours a year have a PFDavg of 4.28e-4, the tests taking the function
  off line; tested half a year apart, 7.12e-5. `spares_demand` and
  `spares_stock` count such a component's spares too: its replacements
  still fall on the tests that find failures, a renewal process on the
  tests, or with tests that can miss a failure, a Markov renewal process
  over where each cycle starts between the full tests. A test that can
  last as long as its interval stays simulated (the refusal says how
  likely it is to), as do a common-cause group's members whose tests or
  repairs take time (#158).
- **The Greeks: the sensitivity measures as one family (#197).** A guide
  page, *Sensitivities: the Greeks*, reads them as one family, named after
  an option's Greeks: delta (`birnbaum_importance`, over time on a
  repairable diagram, #191), the levers' deltas (`parameter_sensitivity`,
  #192), their shares (`differential_importance`, #193), gamma
  (`joint_importance`, #194), theta (`availability_rate`,
  `reliability_rate` and `barlow_proschan_importance`, #195) and vega
  (`uncertainty_importance`, #196). It says what they share (the same `x`,
  `window`, `state`, `working_nodes` and `broken_nodes`, exact where the
  structure is, shares that add up) and runs one pumping station through
  every one. Rho, a plan's value's sensitivity to the discount rate, waits
  for the plan's net present value.
- **Uncertainty importance: whose uncertainty widens the answer (#196).**
  `NonRepairableRBD.uncertainty_importance(x, uncertainty)` gives each
  uncertain input's share of a system quantity's variance over the
  parameter uncertainty `sf_uncertainty` and the like propagate: the
  reliability at `x`, the MTTF, a B-life or the time to a reliability
  (`of=`), the inputs as those methods take them (a node, a population of
  nodes, a common-cause model). By default by the delta method, the
  quantity's derivative in each input's parameters (central differences
  of the exact value) with their covariance (a fit's `hess_inv`, or the
  variances of the distributions given), whose parts add up to the
  variance; `method="sobol"` estimates the first-order and total Sobol
  indices from draws (Jansen's estimators), which take nonlinearity and
  interactions in. An `UncertaintyImportance` holds the variance and the
  shares. On a `RepairableRBD` it came with #200, below.
- **Parameter uncertainty in a repairable system, and its vega (#200).**
  `RepairableRBD.mean_availability_uncertainty`,
  `point_availability_uncertainty(x)`, `mission_availability_uncertainty(t)`
  and `expected_cost_rate_uncertainty` give the spread of the availability
  and of the cost rate over plausible models of the components, as an
  `UncertaintyResult`. A component's models are its roles: its life
  (`"reliability"`), its repair (`"repairability"`), and the durations of
  its preventive maintenance and of its tests (`"preventive.duration"`,
  `"inspection.duration"`), named as `parameter_sensitivity`'s levers. Each
  may be uncertain (`{node: {role: uncertainty}}`, the uncertainty as
  `sf_uncertainty` takes it: `"fit"`, distributions over its parameters, or
  a list of models), and so may a common-cause group's model, keyed by the
  `CCFGroup`. By default every model that is a surpyval fit with a
  parameter covariance is drawn, the nodes holding the same fitted object
  sharing its draws. Each draw is the diagram rebuilt from its
  constructor's arguments with the drawn models, and its value worked out
  as the diagram's own (exactly or numerically), so what the diagram
  refuses, the draws do too. `uncertainty_importance(x, uncertainty, of=)`
  splits the variance of the long-run availability, the availability at
  `x` or over missions `x` (from new or from `state=`), or the cost rate
  among the inputs: by the delta method, `parameter_sensitivity`'s
  derivatives with the parameters' covariance, or by Sobol indices from
  draws. Checked against a repair rate known to a range (whose mean
  availability has a closed form), the delta method's variance against the
  draws', and its shares against the Sobol indices.
- **Quasi-random parameter draws (#200).** Every method that draws models
  from their uncertainty, on both diagram classes, takes
  `sampling="sobol"`: the draws are the points of a scrambled Sobol
  sequence (seeded by `seed`), each parameter or choice from a list one of
  its dimensions, rather than random numbers. They cover the parameters
  more evenly, so the mean, the percentiles and the Sobol indices settle
  with fewer draws: for a repair rate known to a range, 512 points put the
  mean availability within `1e-5` of its value, ten times closer than
  random draws. The default, `sampling="random"`, draws as before.
- **Joint importance: complements and substitutes (#194).**
  `joint_importance` (on `NonRepairableRBD`, `RepairableRBD` and
  `FaultTree`) gives the second-order Birnbaum measure of each pair,
  `∂²R/∂R_i ∂R_j = R(1_i, 1_j) − R(1_i, 0_j) − R(0_i, 1_j) + R(0_i, 0_j)`
  (Hong & Lie, 1993): positive where the two are complements (in series,
  improving one makes improving the other worth more), negative where
  they are substitutes (in parallel). Exact, as each node's Birnbaum
  importance with the other held working less with it held failed (twice
  as many evaluations as nodes, not as pairs), keyed by each pair once
  and found either way round. A
  `RepairableRBD`'s is long-run, or with `x`, `window` and `state`, each
  pair held in the crews' chain where there are crews; a `FaultTree`'s,
  `−∂²P/∂q_e ∂q_f`, is its diagram's. Refused with common-cause groups,
  whose members cannot be held.
- **Which component is moving the system, and which caused its failures
  (#195).** `RepairableRBD.availability_rate(x)` gives how fast the
  system's point availability is changing at each time (from new or from
  `state=`), split among the components: with independent components it is
  multilinear in theirs, so its rate is the sum of each one's Birnbaum
  importance times its own rate, and each term is what that component is
  doing to the system then. A component's rate is its point availability's,
  by differences on the grid it is solved on. Where a scheduled event makes
  an availability jump (a block replacement or test that takes a component
  off line), the system's jumps are reported apart, split among the
  components that jump together along the straight path between their
  values before and after, so that the parts add up. A `RateBreakdown`
  holds the rates and jumps. `NonRepairableRBD.reliability_rate(x)` splits
  the system's density the same way (from each node's own density; a
  common-cause group's part, under the tuple of its members, by
  differences). `barlow_proschan_importance` gives the probability that the
  system's failure is caused by each component's: on a `NonRepairableRBD`,
  over its whole life or given that it fails by `x` (its parts of the
  density, integrated by adaptive quadrature); on a `RepairableRBD`, each
  component's share of the system's failures in the long run (its terms of
  `system_failure_frequency`, from the crews' and common-cause groups'
  chains too) or over a window (its terms of `expected_failures`), the exact
  counterpart of the simulated `failure_criticality_index`.
- **Theta and Barlow–Proschan with repair crews and common-cause groups
  (#199).** `availability_rate` and `barlow_proschan_importance(window=)`
  refused a system whose components wait for crews or share common causes,
  as they do not fail and recover independently. Their parts now come from
  the crews' and the groups' Markov chains. The system's rate is `p(t) Q
  u`; each transition is one component's failure or repair (a crew taking
  the next job belongs to the repair that freed it), so the generator
  splits by component, and each part, `p(t) Q_i u`, is one more vector of
  the same uniformized chain: exact. A nested RBD, with crews of its own,
  takes its part as an independent component, its importance over the
  chain. In a common-cause group, a member's own cause and repairs are its
  part, and the causes that strike more than one member the group's, under
  the tuple of its members, each at the system's availability with the
  group in each of its states. A hidden group's tests change the members'
  joint states, so a jump with a test in it is split by the Shapley value
  of each test and node that changes then, worked out exactly (up to 12 at
  once). Over a window, the shares integrate the chains' failure rates by
  component and by cause. Checked against `expm` for a pair with one crew,
  the parts adding up to the system's rate and jumps, long windows reaching
  the long-run shares, and the simulated failure criticality with a crew.
- **Differential importance: shares that add up (#193).**
  `differential_importance` (on `NonRepairableRBD`, `RepairableRBD` and
  `FaultTree`) gives each node's (or basic event's) share of the change in
  the system when they all change together: the differential importance
  measure of Borgonovo & Apostolakis,
  `I_i dθ_i / Σ_j I_j dθ_j`. Unlike the other measures, the shares add up,
  so `groups` (`{name: keys}`) gives a group's share as the sum of its
  members': what share lies in the pumps, or in the repair times against
  the maintenance intervals. `change="uniform"` (every `dθ` equal) shares
  out the Birnbaum importance, `"proportional"` (every `dθ / θ` equal) the
  criticality importance (of either `kind`, the probabilities of failing or
  of working moved in proportion). `over="parameters"` shares out
  `parameter_sensitivity`'s derivatives instead, keyed `(node, parameter)`
  (a repairable diagram's continuous levers: one more standby unit or
  crew takes no part), and `improving=True` moves each the way that
  improves the system, so that every share is of a gain: by default the
  parameters move together, as the measure is defined, and opposing
  effects give shares of either sign, NaN where they cancel (an
  exponential unit's two rates, moved in proportion). A repairable
  diagram's shares are long-run, or over time with `x`, `window` and
  `state`.
- **Parameter sensitivity of a repairable diagram (#192).**
  `RepairableRBD.parameter_sensitivity()` gives the derivative of the
  long-run availability in each lever: each component's life and repair
  models' parameters (`"reliability.<name>"`, `"repairability.<name>"`), its
  preventive maintenance (`"preventive.interval"`, `"threshold"`,
  `"opportunity"`, its duration's parameters), its tests
  (`"inspection.interval"`, `"coverage"`, `"offset"`, their duration's), its
  standby group's (`"dormancy_factor"`, `"switching_probability"`, and one
  more unit), its imperfect repair's `"repair.q"`, a common-cause group's
  (its members' parameters together, under the tuple of their names, and
  `"ccf_beta"`, ...), and one more repair crew (under the key None). Each
  continuous lever is a central difference of the system's own value, the
  diagram rebuilt with the lever moved (one-sided at a bound, NaN where
  neither side is valid). `x` (times, from new or `state=`) and `window`
  give the sensitivities over time, where with independent components a
  component's lever is its Birnbaum importance times its own curve's
  difference, exact and a fraction of the cost; `of="cost_rate"` (or a
  tuple of both) the cost rate's; `unit_costs` ranks levers by
  availability per unit spent. The step defaults to `1e-5` in the long run
  and `1e-2` over time, whose curves are numerical. In the long run an
  interval of a component sharing a calendar with others' tests or block
  replacements would move it off their common calendar, where the value
  jumps: its derivative takes its schedule apart from theirs. As for the
  diagram's other measures, `working_nodes` and `broken_nodes` come first,
  and `x`, `window`, `state` and `rel_step` are keyword-only.
- **A repairable diagram's importance measures over time (#191).**
  `birnbaum_importance`, `improvement_potential`, `risk_achievement_worth`,
  `risk_reduction_worth`, `criticality_importance` and `fussell_vesely` of a
  `RepairableRBD` were long-run only, though from new, around a planned
  outage or from the components' states now the ranking can differ. Each
  now takes `x` (times from new), evaluating it at the nodes' point
  availabilities then, or `window` (a length), evaluating it over
  `[0, window)` as a ratio of the system's means over the window (as
  `mission_availability` is its mean availability), with `state=` to start
  from the components' current states. Without them the measures are the
  long-run ones, as before. With common-cause groups each time is split by
  the groups' joint states then; with limited repair crews the Birnbaum
  importance, improvement potential and risk worths hold each node in the
  crews' chain over time, and the criticality and Fussell–Vesely measures
  average over its states at each time (not yet around nested RBDs). The
  window's integrals are on the pieces `mission_availability` uses, and a
  window past the time the curves settle or repeat costs no more than one
  to it. `x`, `window` and `state` are keyword-only.
- **Conditional runs: simulate only what needs it (#189).** A system with
  one dependency (a standby group of other lives, a nested RBD sharing a
  crew, a unit repaired imperfectly, a maintenance group) was simulated
  whole, though the rest of it is independent components whose values over
  time are exact, and whose randomness is most of a run's error.
  `availability(conditional=True)` and `cost(conditional=True)` simulate
  only the *modules*, the nodes the exact methods over time do not take,
  and take every other node exactly given their joint states (worked out
  once per state met, on a grid, to about 1e-8 of the window): each
  simulation contributes its expected up time, failures, restorations,
  planned outages, curve and cost given its modules' histories. The
  estimates are unbiased, and vary less: twelve units in a line with a
  Weibull standby pair, 43 times less for the same simulations in the same
  time. The modules draw what they draw in a plain run with the seed, on
  either engine and any `n_jobs`, with their own costs from the same
  simulations (the tally now keeps each simulation's cost beside its
  histories). Each simulation's values are expected values, whose spread
  is less than a window's own: the cost's `percentile` and `std` refuse,
  `criticalities` is None, and `result.conditional` (a `ConditionalRun`)
  names the modules. `analysis_routes()` names them for `availability` and
  `cost` when a conditional run applies. Changes at one instant are taken
  as the event loop takes them: a module's before the other nodes' (a
  scheduled replacement shared with one, a unit dead on arrival), and a
  failure before the opportunistic stop it opens. Limited repair crews make
  every node they serve a module, simulated with the crews (a nested RBD,
  with crews of its own, stays exact). A run can start from the components'
  states (`state=`), follow capacities (each level's expected time and the
  delivered fraction, from the exact capacity over time with the modules
  held), run its modules as shards (`shard_map`, the run's result to the
  last bit), and be controlled (`control_variate=True`) by the exact twin's
  stand-ins for the modules, simulated alongside them with common random
  numbers. Refused when the modules would be every component (crews
  serving them all) or a maintenance group stops at every outage of the
  system (`system_down`). By default a plain run of such a system takes the
  same means from its own simulations (see Changed).
- **Common-cause groups in a repairable diagram over time, in the
  simulations and in the allocations (#158).** A `RepairableRBD` with
  `ccf_groups` had exact long-run values and importance, but refused the
  values over time, the simulations and the allocations.
  - Over time from new, each group's Markov chain is followed from every
    member up (by uniformization, or through the members' tests, after
    whose first period it repeats its long run), and each time is split by
    the groups' joint states: `point_availability`,
    `mission_availability`, `expected_failures`, `expected_events`,
    `expected_cost`, `point_capacity` and `mission_capacity` take the
    groups in, a nested RBD's too. Two pumps sharing a fifth of their
    failures are up 98.43% of their first 1,000 hours and the pair fails
    3.16 times, against 99.18% and 1.64 independent.
  - The simulations (`availability`, `cost`, `compare`, `simulate_chunk`,
    `shards`, `simulate_timelines`, event stepping and
    `spares_demand(method="simulate")`) draw each shared cause as a
    Poisson process with its own random stream, failing the members it
    names that are up at once, and a member's own failures at its own
    share of the rate. They run in Python (the compiled engine leaves the
    groups to it), and take in what the chains do not: tests and repairs
    that take time, and repairs of any distribution. A control variate's
    exact twin keeps the groups.
  - `allocate_redundancy` gives a `BetaFactor` group's member copies that
    join its group, each design scored exactly by chains that count how
    many of a member's copies are down rather than telling them apart, so
    a design with many copies is quick to score. Copies of an `MGL` group's
    member, or of a train holding one, are refused. The copies are repaired
    at once, so a shared failure ends with the first repaired, and a
    shared cause can make more copies worth buying, not fewer.
    `availability_allocation` and `mttf_mttr_allocation` keep the members'
    availability (their MTTF and MTTR are their group's) and score the
    system over the groups' joint states.

  Members of other lives, held working or broken, or started from a current
  state are refused with the reason, as are groups with limited repair
  crews; `analysis_routes()` says which.
- **Repair crews around nested RBDs, over time (#162).** With limited
  repair crews, the expected events and cost and the capacity over time
  refused a nested RBD, though its availability over time was worked out.
  A nested RBD has crews of its own, so it is independent of the crews'
  chain. Its failures now count as another node's would, at its
  importance over the chain and the other nested RBDs' patterns, beside
  the chain's own components' failures at their rates in each state.
  The capacity is worked out for each combination of the nested RBDs'
  levels, weighted by their own distributions. A crew RBD with nested
  RBDs gives its events to an RBD it is nested in, and one with
  capacities its capacity. With a crew for every component, the chain
  gives the independent values (to 1e-7); otherwise they agree with the
  simulation.
- **Replacement on condition over time (#161).** The availability over
  time and the expected events, cost and capacity of a window refused a
  component replaced on condition, simulated only, though its long run was
  numerical. They now follow the long run's recursion from new over every
  inspection interval, rather than over one cycle: each interval starts
  with what the inspection at its start replaced, the repairs carried into
  it and the units it kept, by age, and after some intervals it repeats
  from one to the next, its long-run cycle. From a state, the unit in
  service is decided on at each inspection at its own age, and from its
  long-run state the cycle is shifted to its phase. A year of a weekly
  inspected pump costs 114,491 from new (114,442 ± 447 simulated), less
  than the long run's 117,139. A threshold of 0 gives block replacement's
  values to 1e-12; the control variate's twin keeps the policy, so such a
  system is its own twin, and its inspections are counted for their cost
  as the simulation counts them, at each one it is up at.
- **The stock of a block-replaced component (#160).** `spares_stock`
  refused a component under block replacement, whose demand in a lead time
  depends on where in the block interval the lead time falls. With its
  repairs and block replacements in no time, each interval starts with a
  new unit and the demand repeats every interval: from a random time it is
  averaged over the phase, and before a replacement over where the
  replacements fall (a failure, at the renewal density, or a block
  replacement), which by exchanging the order of the integrals takes 1-D
  sums on one grid of the interval, to about 1e-6. Twenty pumps swapped
  in no time every 1,000 hours need 52 on the shelf for a 95% fill rate
  with 12 weeks to restock, against 46 swapped at 1,000 hours of their
  age. A fleet's systems are taken as out of step; two block-replaced
  components in one part, whose block times keep step, are refused.

  With repairs or block replacements that take time, a unit down at a
  block time is not replaced there, and its work carries over into the
  next interval, which need not start with a new unit. The demand is then
  counted from a typical replacement in the long run (its Palm
  distribution): a failure at each phase of the interval or a block
  replacement, weighted as intervals followed one after another from new
  settle, each followed block interval by block interval, all phases at
  once on one grid. Before a replacement, the chance of `s` on order is
  that the `s`-th replacement after a typical one falls within the lead
  time; from a random time, Campbell's formula integrates those chances
  over the lead time at the long-run rate. Only the life is rounded: the
  repairs and block replacements are split between the grid points either
  side, keeping their mean (rounded, 8-hour repairs on a yearly interval
  were still 7e-6 out on the finest grid), and a lead time of whole
  intervals, on a jump in the replacement times' distribution, is read
  from each rounding on its own. The grids are extrapolated as the step
  squared, to about 1e-6, in a few seconds. The pumps above, repaired
  in about 8 hours and swapped in about 4, need the same 52, for a 96.7%
  fill rate. 58 million simulated replacements agree within their noise
  (fewer than two pumps on order at a demand: 6.05e-5 ± 1.0e-6, against
  5.99e-5). A unit dead on arrival while its repairs or block
  replacements may take no time is refused, as its replacements can then
  come several at one instant.
- **Smaller API additions (#179, #184).** `"paths"` and `"cuts"` name the
  structure methods wherever `"p"` and `"c"` do. A `Network` takes a number
  as a link's or node's probability of failing, as a `FaultTree` takes an
  event's. The demonstration functions answer for each element of arrays
  given for their numbers, and `time_to_reliability`, `bx_life` and
  `remaining_life` for each of several targets. `demonstrated_mtbf`,
  `mtbf_test_time` and `mtbf_pass_probability` take
  `failure_terminated=True` for a test that stops at its last failure
  (`2r` degrees of freedom). `PhasedMission` has `sf` and `ff`, the names
  the diagrams use, beside `reliability` and `unreliability`.
  `Timeline.from_outages(merge=True)` joins records that overlap or touch
  (two work orders on one outage) into one outage, which is otherwise
  refused, or counted as two failures when they touch. The uncertainty
  methods draw, when no `uncertainty` is given, every node whose model is
  a surpyval fit with a parameter covariance, those sharing a model object
  (or a common-cause group) together, where `None` was refused, and an
  `UncertaintyResult` shows a summary (the nominal value, the median, the
  90% interval) rather than its thousand samples.

### Changed

- **A capacity run's curve follows `curve_points` (#190).** The capacity
  curve kept every change of every simulation's expected capacity, millions
  for a large run, and sorting them took most of the run: 3.4 s of a
  compiled run of three pumps over 2,000 h, 5,000 simulations, whose loop
  took under half a second. With `curve_points` the changes are now summed
  in the grid's steps as they come, exactly (each step's total the same
  however the run is split), so `capacity_timeline` is the grid and the
  curve is the full one at its times: the same run takes 1.2 s. Without a
  grid, changes that come in order are no longer sorted.
- **A run's exact timelines are built in linear passes (#201).** Without
  `curve_points`, a capacity run spent most of its time after the
  simulations, putting their changes in time order: a stable `argsort`,
  the gathers after it, `np.unique` and two `searchsorted` over every
  change, and several full-size temporaries. Where numba is installed and
  a run has a million changes or more, they are now put in order by a
  stable radix sort of the times' bits, eleven bits a pass, in blocks on
  numba's threads; grouped by time in one pass; and the capacity's times,
  running totals and limits merged in one more, the curve worked out in
  place. The availability curve's changes are sorted the same way. The
  results are the same to the last bit (the same order, the totals added
  in `np.cumsum`'s order, the curve by numpy's own `maximum` and `where`),
  checked against numpy's path for whole runs and their chunks, and the
  sort with blocks of every size. Three pumps with capacities over
  2,000 h, 20,000 simulations (21.8 million changes): 16.5 s, of which
  12.1 s built the result, now 5.2 s, of which 1.3 s. Without numba, or
  for fewer changes, numpy's path is as before.

- **A run's expected values are exact, or taken given its modules, by
  default (#187, #189).** `availability()` and `cost()` estimated a
  window's mean availability and cost from the simulations' own values,
  even where the exact methods give them: for 12 components over 5,000 h,
  ±1e-6 took some 19 million simulations against seconds for
  `mission_availability`. Now, by default, where the exact methods work out
  a system's expected values over the window (independent components, and
  crews, standby groups and common-cause groups where their chains do),
  `mean_availability_interval` and the cost's `mean_interval` are those
  values, with no error and `method="exact"` (the run's `control_variate`
  is the system itself), and a run to a `tolerance` stops after its first
  `mc_samples`. Where a system has dependent modules (#189), the whole
  system is still simulated, and the intervals are those of each
  simulation's expected values given its modules' histories, which are
  simulated again alone, drawing what they drew, the rest exact given their
  states (`method="conditional"`; `result.conditional`, a `ConditionalRun`
  with `whole=True`, holds them): twelve units in a line with a Weibull
  standby pair, a standard error 6.6 times smaller for a quarter more time,
  and a run to a tolerance judged on them stops that much sooner. Everything
  else in a result (each simulation's values, the curve, the totals, the
  percentiles, the criticalities) is the simulations' own, and the
  simulations are as before. The exact part takes a few tenths of a second,
  more than a quick run of a few hundred simulations of a small system:
  `control_variate=False` keeps the simulations' own means and skips it
  (`conditional=False` keeps them where they would be taken given the
  modules).
  `control_variate=True` is the twin control, as before, and runs with
  `shard_map` where the twin is the system itself; merged chunks
  (`availability_from_chunks`) take the same means as the run. The
  `availability` and `cost` routes say which a system takes, and the
  simulation guide has a table of which questions are exact and which
  simulated.

- **The analyses over a window cost little more than the point curve
  (#164).** `mission_availability`, `mission_capacity`, `expected_failures`,
  `expected_events` and `expected_cost` summed their integrals between every
  point of every component's grid: two million pieces for 80 components over
  ten years, and four times the time the curves themselves take. They are now
  summed over pieces cut where the curves bend (a scheduled replacement, a
  test, a down time from a known instant) and a few steps long of the grid
  of the finest curve still changing, each halved until its 4-point
  Gauss-Legendre quadrature agrees with its halves' (`_quadrature`); a
  component's expected events, against the Birnbaum importance taken as a
  cubic on each piece. On 80 components over ten years,
  `mission_availability` takes 4.4 s rather than 20.5 s, about as long as
  `point_availability` at 200 times, and `expected_failures` 5.8 s rather
  than 35 s; on 36, 1.9 s and 2.5 s rather than 3.9 s and 6.9 s; and
  `mission_capacity` on six components over a year 0.07 s rather than
  0.48 s. A system that took a second or less takes about as long as
  before. The mission availability moves by a few parts in 10^9 at most,
  and the expected events within the curves' accuracy, but for the fixes
  below.
- **`availability_from_chunks` refuses chunks with simulations missing
  between or before them (#176).** Chunks of simulations 0 to 499 and 600
  to 999 gave a run of 900 simulations without a word, so a shard that never
  came back passed unnoticed. They must now hold simulations `0` to `N - 1`,
  none missing (with `mc_samples=N`, as before, also the last), and
  `allow_gaps=True` takes the result of whichever simulations they hold, as
  before.
- **`SparesDemand.mean` and `std` are properties (#184)**, as the other
  results' values are (`UncertaintyResult.mean`, `CostResult.mean`): what
  takes an argument is a method (`stock(probability)`), and a value a
  property. Calling them, `demand.mean()`, still gives the value, with a
  `FutureWarning`, and goes in 0.13 (`deprecation.NEXT_REMOVAL`).
- **A count given as `True` is refused by the demonstration functions
  (#179)**, as elsewhere (a fault tree's vote), where it was taken as 1.
- **A run controlled by the system itself is exact (#179, #185, #186).** With
  `control_variate=True`, a system whose exact twin is itself (nothing ties
  its components together, and the exact methods take all of it) gave an
  interval of width 1e-17 around its exact value;
  `mean_availability_interval` and the cost's `mean_interval` now give
  that value, with no error and `method="exact"`. Such a run simulated
  the system twice, as itself and as its twin, the same draws to the last
  bit; it now runs once (#186). And the twin's exact cost and
  availability build each component's curve once between them, not once
  each (#185), with the same values: 39 s instead of 68 for 24 maintained
  components over 4,000 simulations. A component minimally repaired in no
  time no longer makes the twin differ.
- **A meshed diagram's core is worked out in a fraction of the time
  (#172).** A core that does not reduce, decided by its binary decision
  diagram, knew each sub-problem by which of the decided nodes that still
  feed undecided ones had been reached; it is now known by how many reached
  inputs each node still to come has, up to its `k`, which makes one of the
  sub-problems that differ only in which inputs were reached, and gives the
  same diagram. A random mesh of 35 nodes and 129 links took 44 seconds to
  build, and one of 40 nodes did not finish; they take a twentieth and a
  tenth of a second, one of 50 nodes and 250 links a second, and one of 60
  nodes and 345 links two. The exact
  `fussell_vesely` no longer lists the core's minimal cut sets and works
  out, for each node, the union of those through it: it builds that union's
  decision diagram from the core's (the node's critical states, closed
  upwards), so a ladder of thirty bridges takes a fifth of a second rather
  than 19 seconds, and one of a hundred, which took more than a minute, 1.7.
  And the minimal cut and path sets are read off the core's plan with one
  lookup each, rather than each checked against all the others (the
  structure being coherent, a set with the pivot working that holds one
  with it failed is that one): a ladder of a hundred bridges' 40,000 cut
  sets take 0.7 seconds rather than three minutes. Every result is as it
  was.
- **A core too meshed to work out is simulated, where building the diagram
  ran on without end (#172).** Building a core's decision diagram stops
  after `repyability.rbd.bdd.STEP_LIMIT` steps (25 million, a few seconds:
  a random mesh of 70 nodes and 485 links needs more). The RBD is then
  still built, with `structure_check["is_too_meshed"]` set, and its
  simulations follow the graph itself (`modular.GraphStructure`: a node
  works while it has not failed and enough of its inputs work), giving what
  the structure worked out gives, to the last bit: a `NonRepairableRBD`'s
  `random`, `mean(method="simulate")` and the other simulations, and a
  `RepairableRBD`'s `availability`, `cost` and `simulate_timelines`, on the
  Python engine. The exact and numerical analyses refuse, saying why, as
  `analysis_routes()` reports, and so does the compiled engine. Raise the
  limit to try harder.
- **Large decision diagrams are built and replayed compiled, with numba
  (#202).** With numba installed, a meshed core whose search may be long
  (`bdd.COMPILED`, `"auto"`) has its decision diagram built by the same
  search compiled (`_bdd_kernel.build`), each state two integers: each
  undecided vertex's count of reached predecessors in a field of its own,
  laid out alike for every state at a step, and the values of the
  repeated components still to come in bits. A plan of 5,000 steps or more
  is replayed compiled for its probabilities and their gradient, 16
  columns at a time, into buffers kept with the decomposition
  (`modular.COMPILED_STEPS`). The plan is the same step for step, the
  steps counted against `STEP_LIMIT` are the same (so a core is too meshed
  on both paths or neither), and the values are the same to the last bit.
  A 12 × 24 grid of 288 nodes is built in 0.19 s rather than 0.9, its
  reliability at 200 times takes 0.03 s rather than 0.17, its Birnbaum
  importances 0.03 s rather than 0.65, and its mean time to failure 5.2 s
  rather than 53. Without numba nothing changes.
- **A network's decision diagram is worked out a decision at a time, so a
  10 × 10 grid is exact (#173).** The states before each decision (each a
  way the frontier can be joined up) were found one by one; they are now
  worked out together, as the rows of an array, equal ones merged, and the
  diagram is reduced from the last decision up. It is the same diagram,
  and its values are as they were, to the last bit (the importance to
  rounding). Its size was not a merging fault: a 10 × 10 grid, corner to
  corner, has 1.9 million states in all, though 42,000 at most before any
  one decision, so it passed the limit of a million and was refused after
  about ten seconds. It now takes a second and a half, a 9 × 9 grid 0.4
  seconds rather than 3.6, and an 8 × 8 one 0.12 rather than 0.9. The
  diagram is held, and evaluated, a decision at a time, so `sf` of the 10
  × 10 grid takes 0.02 seconds. The limit, `network.MAX_STATES`, is five
  million, which an 11 × 11 grid (7.7 million, eight seconds) passes; a
  network beyond it is refused in about five seconds.
- **A fault tree with shared events is built from its gates (#171).** The
  core that the repeated events tie together was given by its minimal path
  sets, listed as the tree was built, and they multiply with the shared
  events: an OR of fifty AND gates over twenty-five shared events took 18
  seconds to build and four more for `ff`, and one of 300 AND gates three
  and a half minutes. The core is now the binary decision diagram of the
  gates themselves, built in a twentieth of a second and 0.7 seconds, and
  the cut and path sets are found from it only when asked for.
  A tree whose diagram passes `repyability.fault_tree.DIAGRAM_LIMIT` (two
  million nodes) is refused, with the advice to simulate it as a diagram;
  `PATH_SET_LIMIT`, which limited the listing, is gone.
- **Requires surpyval 0.22** (was 0.21).
  - A distribution's parameters are read by surpyval 0.22's name for them,
    `parameter_names`, in `parameter_sensitivity` and in the uncertainty
    methods' parameter distributions. 0.11 reads `param_names`, which
    surpyval 0.23 removes: with it, 0.11's sensitivities would name the
    parameters `param0`, `param1`, ... and its parameter distributions
    would be refused.
  - The simulations' own copy of the Normal and LogNormal quantiles is
    gone, as surpyval 0.22 computes them directly
    ([SurPyval#469](https://github.com/derrynknife/SurPyval/issues/469)).
    Seeded results are the same, draw for draw, and take as long.
  - A `RegressionNode` with a proportional-odds model keeps the precision
    of a small `ff` along a covariate schedule too, as surpyval 0.22's
    `Hf_tvc` does
    ([SurPyval#528](https://github.com/derrynknife/SurPyval/issues/528)):
    0.21's was 6e-4 off at a probability near 1e-6.
  - The tests fail on a surpyval deprecation that RePyability or its tests
    run into (`filterwarnings` in `pyproject.toml`). The upstream workflow,
    which runs them on surpyval's development branch, then shows a name
    surpyval will remove while it still works.
  - The tests take surpyval's `success_run` bound with `alpha_ci`, the
    name surpyval 0.23 gives it, where the installed surpyval has it, and
    with `confidence` otherwise, so the installed tests also pass with
    surpyval's next release, which deprecates `confidence`
    ([SurPyval#580](https://github.com/derrynknife/SurPyval/issues/580)).
  - A model's limited-failure proportion is read by surpyval 0.23's name
    for it, `lfp_p`, where the model has it, and by `p` otherwise
    ([SurPyval#608](https://github.com/derrynknife/SurPyval/issues/608)).
    Under surpyval 0.23, which renames `p` (the argument, the attribute and
    the key of `extras`), the exact methods would otherwise take a
    limited-failure Exponential for a plain one, and the simulations read
    the proportion with a deprecation warning. A file saved before 0.10
    that holds `p` loads under either, and the tests build limited-failure
    models by the name the installed surpyval takes.


### Deprecated

- **`StandbyModel`'s and `LoadSharingModel`'s `mc_samples`, `lower` and
  `seed` (#149).** They set the fit to simulated lifetimes that 0.12
  removes, so they are ignored: passing them warns, with a `FutureWarning`,
  and 0.13 will refuse them. A simulated model's mean is estimated with
  `mean(mc_samples=..., seed=...)`.

### Removed

- **What 0.11 deprecated is gone (#149)**, after its release's notice:
  - The old simulation-count names: `N` and `max_N`
    (`RepairableRBD.availability()`, `cost()`, `compare()`), `n_sims`
    (`StandbyModel`, `LoadSharingModel`), `N` (the node models' `mean()`)
    and `n_simulations` (`Repairable`'s methods). Use `mc_samples` and
    `max_samples`: an old name raises `TypeError`.
  - Ignored arguments, which now raise `TypeError`: simulation options
    given to `NonRepairableRBD.mean()`, `mean_time_to_failure()` or
    `RepeatedNode.mean()` without `method="simulate"` (the answer is
    otherwise exact, and the message says so), `node_mttf()`'s
    `mc_samples` and `seed`, `RepeatedStandbyNode`'s `N` and `lower` (its
    `switching_probability` is now keyword-only), and
    `NonRepairable.find_optimal_replacement()`'s `options`.
  - The misspelt `fussel_vesely()` alias of `fussell_vesely()`.
  - **Non-parametric nodes.** A diagram of either kind with a surpyval
    `KaplanMeier`, `NelsonAalen` or other non-parametric fit as a node's
    life or repair time, directly or inside a standby, repeated or
    degrading node or a `NonRepairable`, is refused with a `ValueError`
    naming the nodes, and so is loading a saved one. Their curves end at
    the data, so the MTTF, B-lives and long-run values beyond it were
    artefacts. Fit a parametric distribution in surpyval instead. A
    standalone `NonRepairable`'s maintenance policies keep them.
  - **The fit to simulated lifetimes.** Warm standby with two or more units
    operating, cold standby with three or more different units operating
    (`StandbyModel`), and load sharing of different units
    (`LoadSharingModel`) have no exact or numerical reliability. A
    Kaplan–Meier fit to simulated lifetimes stood in for one, and every
    exact analysis of a system with such a node inherited its Monte-Carlo
    error. Their `sf`, `ff`, `cs` and `mean()` now raise
    `NotImplementedError`, as do the analyses of a diagram that need their
    reliability (its `sf`, importance measures and `node_mttf`, or a
    `RepairableRBD`'s long-run and over-time values), naming the
    simulations that take them: `random`, `mean(method="simulate")` and
    `unreliability_interval` of a `NonRepairableRBD`, or `availability`
    and `cost` of a `RepairableRBD`. `analysis_routes()` reports those
    analyses as refused, with the same reasons. Such a model draws its
    lifetimes as before, so seeded simulations are unchanged, and
    `mean(mc_samples=..., seed=...)` estimates its mean from new draws.
    `allocate_redundancy`, which scored cold standby that needs three or
    more copies working with such a fit when the copies are of different
    models, refuses those designs.

### Fixed

- **Asking a compiled engine for what it does not simulate says so,
  installed or not.** `engine="numba"` (or another package's engine) on a
  diagram that engine does not simulate (common-cause groups, imperfect
  repair, a run from a state, ...) asked for numba to be installed when it
  was not, though installing it would not have helped. The refusal, which
  names what is not simulated and that `engine="python"` or `"auto"` runs
  it, now comes first.
- **An age-replaced unit's later maintenance from new starts a piece of its
  integrals.** A unit replaced on age from new is maintained again, unit
  after unit, at nearly fixed times, which its curve follows on a grid of
  its own; the start of each such window, where the chance of being down
  for it begins to rise, was not among the curve's breaks, so a piece of a
  window's integral (or a difference for its rate, #195) could straddle the
  kink there.
- **Schedules that repeat together only after a very long time are refused
  rather than exhausting memory.** The long-run values with block
  replacements or tests average over their schedules' common period, on a
  grid of every block-replaced profile across it, whose size was checked
  only once it was built: a block interval of 99.999 against tests every 50
  asked for 7.5 GB. The grid's size is now worked out first, and such a
  calendar refused with the reason, as before for larger ones.
- **A junction is in no cut set or path set (#198).** A
  `NonRepairableRBD` keeps a node given `PerfectReliability` (a k-out-of-n
  vote point, or any junction drawn for the layout) as a node that never
  fails, and its minimal cut sets listed it: a 2-out-of-3 vote showed as a
  single-point cut set beside the controller it fed, and was in every path
  set, though `sf` held it perfect. The sets are now read from the
  structure with the junctions folded in as always working, as a
  `RepairableRBD`'s are and `FaultTree.from_rbd` already gave them: a cut
  set with a junction never happens, and a path set needs nothing of one.
  So the path-set Fussell–Vesely importance (`fv_type="p"`), which was 0
  for every node of a diagram with a junction (each path set needed the
  junction to fail), is now worked out on those path sets; and
  `minimum_effort_allocation` no longer refuses a series diagram drawn
  with a junction in it.
- **Long renewal sums no longer wait on BLAS threads.** OpenBLAS splits a
  dot product of more than about 10,000 terms across its threads, which
  here cost about 5 milliseconds a call against 2 microseconds on one, and
  several loops make thousands of them: the from-new curve of a component
  tested often against its life (#144), the stock of one under block
  replacement with a long interval (#160) and the long run of replacement
  on condition. They now sum their products in numpy's own loop
  (`repyability.utils.vectors.dot`): a weekly test of a 20-year life went
  from about a minute to 10 seconds, a block-replaced stock from about 10
  to 2, and the test suite from 310 seconds to 240. The values agree to
  rounding.
- **`FaultTree.from_rbd` of a diagram with events the logic absorbs
  (#170).** A module of nodes that cannot affect the system (in an AND of
  `e4`, `e6` and a vote that, given them, needs only `e5`, the `e1 AND e2`
  input) became a gate that nothing used, and the tree it made was refused
  (`'G1', 'e1', 'e2' are not below the top event`), so such a tree did not
  convert back from its own diagram: two in a thousand random trees of
  seven events and six gates. Only the gates below the top event are kept,
  numbered in turn.
- **A phased mission with an equal standby group in each phase (#179).**
  A component must keep one model through a mission, and two separately
  built but equal `StandbyModel`s (or other node models of RePyability's)
  were taken as different, so the mission was refused; models that save
  the same way are now the same model, as equal surpyval distributions
  were.
- **A simulation over a window that is not positive and finite is refused
  (#174).** `availability`, `cost`, `simulate_timelines`, `simulate_chunk`,
  `shards` and `compare` took a negative window (and gave negative uptimes),
  a zero one (and an availability of nan), and an infinite one; they now
  raise a `ValueError`, as the exact analyses over a window do. A simulated
  `spares_demand` over no time is no spares, as the exact one says.
- **Bad counts and structures are refused with a message that says what to
  give (#168, #169, #178).** A `RepeatedNode` (and `RepeatedStandbyNode`)
  takes a whole number of copies, at least 1: -1 gave a reliability of
  -0.58, and 2.5 two and a half units. A repeated node that repeats another
  repeat (`{"a": W, "b": "a", "c": "b"}`) is refused when the diagram is
  built, naming the component to repeat, where `sf` crashed with a
  `KeyError`. A node's `k` and a `StandbyModel`'s `k` must be whole numbers
  from 1, rather than failing inside the evaluation (`k=1.5`, `"2"`, `-1`;
  `StandbyModel(k=0)` divided by zero). An empty diagram says it has no
  edges, a diagram with no input or output node says so, and a diagram with
  a cycle built with `on_infeasible_rbd="ignore"` says it has a cycle when
  evaluated, rather than recursing until Python stopped it.
- **A system of models fitted in surpyval runs with `n_jobs` (#181).** A
  surpyval fit (Weibull, Gamma, Gumbel, Logistic, LogLogistic, ExpoWeibull,
  Beta) holds a closure, so pickle cannot send it to a worker process
  (SurPyval#573), and `random`, `mean(method="simulate")`, `availability`,
  `cost` and `simulate_timelines` with `n_jobs` failed with an error from
  inside surpyval. A model that pickle refuses is now sent in its saved
  form (`to_dict`) and rebuilt in the worker, so the results are those of a
  run in one process, to the last bit; whatever else cannot be sent is
  refused with a message that says to run without `n_jobs` or with
  `shard_map`.
- **The tests run from an installed copy (#167).** The wheel holds the tests
  but not the recorded results 13 of their modules read, which errored on
  collection: they are package data now, and `test_packaging` checks that
  every data file in the package is listed as such. The tests that check the
  repository's docs, README or `pyproject.toml` skip in an installed copy,
  where they had read another package's `docs` folder in site-packages.
- **The package's licence metadata (#177).** `LICENSE` named the holder of
  the sample project it was copied from; it is Derryn Knife's. The licence
  is given as an SPDX expression (`license = "MIT"`, `license-files`, PEP
  639), which building needs setuptools 77 for, and the wheel is marked as
  typed (`py.typed`). SciPy's floor is 1.13, the first built for NumPy 2,
  which RePyability already required.
- **Planned outages after age replacement were overcounted, by about one
  in 10^4 (#164).** The chained maintenance of units that each reach their
  age, when it takes a random time, was counted from running sums that
  overshot below 0 where the time's density jumps (at 0, for an exponential
  time), and from a cubic between them that undershot there too: the counts
  dipped just before each maintenance and rose again. The window's sums,
  which clipped each piece's count at 0, counted each dip's rise again: 3.9e-4
  too many of 3.44 planned outages by 1,000 hours in the tests. The running
  sums and the cubic are held within 0 and their total, and a piece's count
  is no longer clipped, so that the totals no longer depend on the pieces.
  `expected_events`' `system_planned_outages` are about 1e-4 lower for such
  components; the costs, which count each component's own maintenance, are
  as they were.
- **The expected system failures of components with hidden failures of any
  life were off by up to about 2 in 10^4 (#164).** Each piece's failures
  were weighed by the components' mean importance over it, which is exact
  only to the square of the pieces' length, and their tests' pieces are
  long: two tested pumps' 1.8242 failures in 500 hours are 1.8238, which
  the old sum reaches as its pieces are cut finer. The importance is now
  taken as a cubic on each piece (see above).
- **A block-replaced component's spares to a horizon on a block time
  (#160).** `spares_demand` read the count there as at any time, half a
  step on, taking in part of the first step of the unit put in at that
  block time, which fails in it often for a falling hazard: a unit with a
  Weibull shape of 0.5 was counted 0.6379 failures in a block interval of
  30 hours where it has 0.6371, and the error shrank only as the square
  root of the step (as the step for other lives). It is now read just
  before the block time.

## [0.11] - 2026-10-02

How much a system can deliver, and exact answers where there were estimates.
System capacity gives the exact distribution of what a diagram can deliver
from its components' capacities (#97), with components that work at several
levels (#98), and the simulation follows the capacity delivered over a
window: the production availability (#99), which is exact over time from new
too (#124). A repairable system's availability over time and over a mission
is exact from new (#117), and so are its expected failures, outages,
downtime and cost over a window (#123), and a system's mean time to failure
(#122); all of them, and the simulation, can start from the components'
current states rather than new (#125). `analysis_routes()` says, without running anything, how each
analysis will be computed: exactly, numerically, by simulation or not at all
(#127). Availability simulations run faster, and about ten times as fast
again when compiled with numba (#119, #120), which now also runs
maintenance, inspections, repair crews, standby groups, nested RBDs and
capacities (#155), and `import repyability` is quicker (#121). Components can share a limited number of repair crews (#89),
with exact long-run values from a Markov chain when their lives and repairs
are exponential (#90); a duty unit and its spares can be a standby group,
repaired one unit at a time (#91); `spares_demand` and `spares_stock` count
the spares each component uses and the stock to hold for a lead time (#95),
block-replaced and proof-tested components' too (#147);
a component can be replaced on condition at periodic inspections (#96),
with numerical long-run values (#145), or
early at a stop of its maintenance group, sharing its set-up (opportunistic
maintenance, #108), and repaired imperfectly, by Kijima's virtual age, or
replaced at the N-th failure (#109); a simulation run can be split across
machines and merged, to the last bit (#114, #151), through any executor
(#152), and controlled by the system's exact twin, worth up to a hundred
times as many simulations (#154); and small failure probabilities are estimated by
rare-event simulation (#115), and keep their full precision where they are
exact (#148); phased missions are new, exact and simulated (#100, #101), as
are the two-terminal reliability of undirected networks (#104), both
decided by decision diagrams that keep meshed ones exact (#142, #143), and
demonstration test planning (#129). A safety function's PFDavg takes in
the terms SIL verification asks for: common-cause groups in repairable
diagrams, staggered tests, and proof tests that miss failures (#136).
Common-cause groups enter the importance measures, parameter sensitivity
and uncertainty, and redundancy allocation (#140). Hidden failures are
numerical for any life, not only a constant failure rate, when tests and
repairs take no time (#144). With repair crews, and for standby groups, the
values over time come from the same Markov chains, and the importance
measures with crews from their definitions (#146).
Meshed diagrams are decided by a binary
decision diagram, in milliseconds where their path sets took minutes (#102,
#103). Timelines are new: up/down histories, from outage logs or kept
whole from the simulations, merged as a diagram's structure into a
system's, with the component behind each of its failures (#157). Non-parametric nodes, and the fits to simulated lifetimes behind some
standby and load-sharing models, are deprecated; everything deprecated goes
in 0.12, and warns with a `FutureWarning`.

Behaviour changes: seeded repairable simulations give different numbers,
once, as each random quantity now has a stream of its own (#119);
`mean()` and `mean_time_to_failure()` are exact, the old estimate is
behind `method="simulate"`, and the exact MTTF refuses common-cause groups
(#122); the number of simulations is `mc_samples` everywhere, and its cap
`max_samples`, with the old names deprecated until 0.12 (#105);
`is_analytically_solvable()` flags only simulated nodes (#127); a
simulation's totals are rounded once from their exact sums, rather than
added in order, so seeded totals move in their last bit (#151);
cold-standby
reliabilities are more accurate, so they move slightly (#128); a cost
breakdown has a seventh category, `"setup"` (#108); perfect junction
nodes are left out of the importance measures and allocations, and a
`RegressionNode` gives a float for a scalar time (#134); a common-cause
group that splits a probability warns once its members' probability of
failing passes 0.1 (#132); hot standby, warm standby with one unit
operating, cold standby of identical units and load sharing of identical
units, and cold standby of different units with two operating, are no
longer fits to simulated lifetimes, so their reliabilities lose their
Monte-Carlo error (#135, #138, #139); `fussell_vesely` is exact, with the
rare-event sum behind `method="rare_event"` (#137); and surpyval 0.21
is required.

### Added

- **Common cause, staggered tests and test coverage in repairable
  diagrams** (#136), the three terms an IEC 61508/61511 PFDavg needs beyond
  independent channels tested together:
  - `RepairableRBD(..., ccf_groups=[CCFGroup(members, BetaFactor(β))])`
    (or `MGL`): the model splits the members' failure rate between their
    own causes and shared ones, each failing the members it names that are
    up at once. The long-run values (`mean_availability`,
    `mean_unavailability`, `system_failure_frequency`, MTBF, MUT, MDT, the
    cost rate, `capacity_distribution` and the interval choices) are exact,
    from a Markov chain of which members are down together, for
    exponential lives either tested or repaired at exponential rates: a
    tested 1oo2 pair with a β of 5% has a PFDavg of 5.29e-4, against
    1.01e-4 without. Each member's own values are unchanged. The importance
    measures take the groups in too (#140); the allocations, values over
    time from new and the simulations refuse a diagram with groups, as yet
    (#158), and say so in `analysis_routes()`.
  - An inspection's `"offset"` (the time of the first test) staggers the
    tests of redundant components: half an interval apart, a 1oo2 pair's
    PFDavg falls from about `(λτ)²/3` to `5(λτ)²/24`, and a shared cause's
    term halves.
  - An inspection's `"coverage"` (the chance that a test finds a failure)
    with a `"full_test"` interval (a whole multiple of the interval, whose
    tests find every failure): a failure a test misses stays hidden until
    a full test, about `(1 − c)λT/2` more. Exact in the long run and from
    new; simulated in Python, where a stream of its own decides whether a
    test finds each failure, and each test that misses one is charged. A
    unit whose tests can miss failures starts new (its state is not
    taken), and `optimal_inspection_intervals` does not choose its
    interval.
- **Common-cause groups in importance, sensitivity, uncertainty and
  allocation** (#140). With a `NonRepairableRBD`'s `ccf_groups`:
  - The importance measures (Birnbaum, improvement potential, RAW, RRW,
    criticality, Fussell–Vesely) are exact with the groups. A member's
    measures condition on its state through the groups' shock outcomes:
    the system's reliability given that it works and given that it has
    failed. A node outside the groups is held working and failed, as
    before, and Fussell–Vesely sums each outcome's probability that a
    minimal cut set containing the node has failed. Each is a sum of
    products, so a small probability keeps its precision, and `beta = 0`
    gives the measures without the group. A member cannot be held working
    or broken.
  - `parameter_sensitivity` reports a group's parameters once, under the
    tuple of its members: the derivative as the parameter moves for all of
    them, by differences of the exact system reliability. The parameters of
    the group's own model come with them, as `ccf_beta` (and `ccf_gamma`,
    ... for MGL).
  - The parameter-uncertainty methods (`sf_uncertainty`,
    `mean_uncertainty`, `time_to_reliability_uncertainty`,
    `bx_life_uncertainty`) work out each draw with the groups. A group's
    members are given together, in one tuple, and its own model can be
    uncertain too: `{group: {"beta": distribution}}`, or a list of models.
    `mean_uncertainty` refuses a group splitting a probability, as `mean`
    does.
  - In `allocate_redundancy` and `redundancy_front`, a copy of a
    `BetaFactor` group's member joins its group, so the shared cause fails
    it too: active copies of the member's own model, any number of them
    required. Copies of an `MGL` group's member (whose letters are for its
    group's size), and options or cold spares for a member, are refused.
    `allocate_reliability_redundancy` takes the groups in, and refuses to
    choose a member's reliability, which is the group's.
  - A `RepairableRBD`'s importance measures take its groups in, a member's
    conditioned on its state at each long-run time, then averaged over the
    times as every node's are.
- **Hidden failures with any life** (#144). A component with an
  `"inspection"` and a life that is not exponential, tested and repaired in
  no time, has numerical values, exact to rounding, where it had only
  simulated ones. A failed unit is found and renewed at the next test, so
  renewals fall on the tests: a cycle lasts `S = 1 + Σ R(mτ)` intervals,
  and the unit is up `u` after a test with probability `(R(u) + Σ R(mτ +
  u)) / S`. That gives the long-run values (`mean_availability`,
  `mean_unavailability` (the PFDavg), `system_failure_frequency`, MTBF,
  MUT, MDT, the importance measures, the cost rate and
  `capacity_distribution`) and `optimal_inspection_intervals`. Over time,
  a renewal equation over the tests gives `point_availability`,
  `mission_availability`, `expected_events`, `expected_cost` and the
  capacities, from new, from a state (its age and the time since its last
  test) or from its long run. A wearing valve's PFD over its first ten
  years is a third of its long-run PFDavg. Within an interval, the units
  renewed before the last test are interpolated from Chebyshev points, and
  summed directly where the life bends (at a threshold), so a curve costs
  little more at many times than at one, and a life of tens of thousands
  of intervals takes under a second. `analysis_routes()` reports these
  diagrams as `numerical` rather than refused. Tests or repairs that take
  time, and tests that miss failures of a life that is not exponential,
  are still simulated (#159).
- **Age and block replacement compiled** (#155). The compiled engine
  simulates scheduled preventive maintenance under the age and block
  policies, in zero time (a working unit renewed in place) or taking time
  (a planned outage, from the maintenance time's stream), with fixed or
  drawn preventive costs: the Python loop's events and arithmetic, in the
  same order, so the engines agree to the last bit (checked on maintained
  systems of every policy, with costs, ties from fixed lives on the
  schedule, held nodes, antithetic pairs, threads and tolerances, and on
  one too large for the table of states). It ran 9 to 12 times as fast as
  Python on one thread, and 18 to 29 times on four, on 3, 12 and 70
  components. Replacement on condition, opportunistic groups and a
  maintenance time that cannot be streamed stay in Python. An engine another package adds is still given only plain
  components (its interface, ``engines.API``, is unchanged): a maintained
  system runs on numba's own loop, which ``engine="auto"`` chooses.
- **Inspections compiled** (#155). The compiled engine also simulates
  hidden failures found by periodic tests: tests in zero time (the unit
  found working, or its failure found and its repair started) or taking
  time (a planned outage, from the test time's stream), staggered by an
  offset, and with a coverage below 1 (a test that misses a failure, from
  the detection stream, leaves it to the next full test), with fixed or
  drawn inspection costs, and repair and replace costs charged when a test
  finds the failure. The engines agree to the last bit (checked on
  inspected systems of every kind, with costs, ties from fixed lives that
  fail on a test, inspections beside age and block replacement, held
  nodes, antithetic pairs, threads and tolerances, and on one too large for
  the table of states). With every unit tested, it ran 17 to 27 times as
  fast as Python on one thread, and 32 to 63 times on four, on 3, 12 and 70
  components. A run from the components' states keeps a maintained or
  inspected system in Python (a state's phase shifts its calendar), as
  does a test time that cannot be streamed; and, as for maintenance, an
  engine another package adds is not given inspected systems.
- **Repair crews compiled** (#155). With fewer repair crews than
  components, a job that falls due (a repair, maintenance that takes time,
  or a test that takes time) waits for a crew in the compiled engine as in
  Python: the next crew free starts the waiting job of highest priority,
  then the one due first, then the one queued first, and the job ends as
  late as it waited (a unit off line for a test does not age meanwhile).
  The engines agree to the last bit on crewed systems with priorities and
  without, maintenance and tests waiting for crews, jobs falling due
  together, and one too large for the table of states. With one, two and
  four crews it ran 13, 9 and 5 times as fast as Python on one thread, and
  19, 25 and 8 times on four, on 3, 12 and 70 components (on 70, drawing
  the numbers and adding up the results take most of the time). An engine
  another package adds is still not given crewed systems.
- **Standby groups compiled** (#155). The compiled engine simulates
  standby groups as the Python loop does: each unit's life used up at the
  dormant rate while it waits and at rate 1 while it operates, the spare
  that has waited longest switched in (a switch that fails, from the
  group's switch stream, leaving the position empty), failed units
  repaired by the RBD's crews, and the group's next event in the heap,
  superseded ones skipped as Python skips them. The engines agree to the
  last bit on cold, warm and hot groups, switches that fail, groups sharing
  crews with each other and with maintained and tested components, events
  falling together, and a system too large for the table of states. With
  half the nodes groups of three units, it ran 6 to 8 times as fast as
  Python on one thread, and 7 to 19 times on four, on 1, 12 and 70 nodes.
  An engine another package adds is still not given them.
- **Nested RBDs compiled** (#155). The compiled engine simulates nested
  RBDs of up to 20 components (with their own maintenance, tests, crews
  and standby groups, nested as deep as they go): each is a level of its
  own, with its own heap and crews, stepped to its next change as
  ``RepairableRBD.next_event`` steps it, its levels on the way down
  waiting on a stack. The engines agree to the last bit on nested RBDs
  maintained (their planned outages planned outages of the system), tested,
  with crews inside and out, with standby groups, three deep, and with
  events falling together across levels. With every node a nested pair it
  ran 6 times as fast as Python on one thread, and 17 to 18 times on four.
  A run from the components' states keeps a system with nested RBDs in
  Python, as do a nested RBD of more than 20 components and what Python
  alone simulates anywhere inside one.
- **Capacities compiled** (#155). The compiled engine follows a system's
  capacity over time too, on systems of up to 63 components: the loop
  records each change of a component's state and the components up after
  it (as the bits of an integer), and a second compiled pass turns the
  records into the Python trace's changes of the expected capacity, time at
  each level and fraction of the demand delivered, with its arithmetic in
  its order. The engines agree to the last bit on capacities of one level
  and of several, unlimited nodes, a demand given and the design
  capacity's, maintenance, tests, crews and standby groups, a nested RBD's
  capacity, and a system too large for the table of states. It ran 10, 13
  and 6 times as fast as Python on one thread, and 11, 16 and 6 times on
  four, on 3, 12 and 62 components (on 62, working out the capacity of the
  90 000 sets of components down that 500 simulations met takes most of
  the time).
- **Faster capacity simulations** (#155). The capacity of each set of
  components down that a run meets is worked out once, and now those a
  simulation meets first (a batch of simulations, compiled) are worked out
  together when every node works at one level: each probability is then 0
  or 1, so each comes out exactly as on its own (with a node of several
  levels, each is still worked out on its own). On those 62 components the
  Python engine took 16 s rather than 11 minutes. Both engines also keep a
  run's changes of capacity in arrays rather than one entry per time: on a
  million changes, a fifth of the memory, and the result built four times
  as fast. The results are the same, to the last bit, and saved chunks are
  unchanged.
- **The compiled engine's threads are Python's** (#155). With ``n_jobs``
  the compiled loop runs on a pool of threads, releasing the GIL, rather
  than on numba's ``prange``, which compiled the whole loop a second time:
  numba now compiles it once, in about a minute and a half the first time
  ever (it took that long again the first time a run used threads), and as
  fast on four threads as before. numba's own thread count is no longer
  touched.
- **Faster compiled simulations of large systems** (#150). Above 20
  components (where the compiled loop has no table of every state), the
  compiled engine keeps whether the system works up to date as components
  fail and are repaired: each series, parallel or k-out-of-n part keeps how
  many of its members work, and a change goes up the structure only as far
  as it changes something (a core's path sets keep how many members are
  down). An event costs the depth of the structure at most, rather than
  the size of it: 70 components in redundant pairs ran 1.7 times as fast on
  one core and 1.5 times on four. The results are the same, to the last
  bit.
- **Simulation engines from other packages.** A package can register a
  compiled engine for `RepairableRBD` simulations under the
  `repyability.engines` entry point group (the interface is in
  `repyability.rbd.engines`). `availability`, `cost` and `compare` then take
  its name as `engine`, and `engine="auto"` prefers it to numba when its
  priority is higher, on what the compiled engine simulates; if it cannot
  load, `"auto"` warns and runs on the next engine. `analysis_routes()`
  reports it as the engine `"auto"` runs.
- **System capacity** (#97): how much a system can deliver, not just
  whether it works. Every RBD class takes `capacity={node: throughput}`,
  each node's throughput while it works. The system's capacity is the
  diagram's maximum flow: a series chain carries the least of its nodes'
  capacities and a parallel group the sum. A node given no capacity limits
  nothing, and a k-out-of-n node passes flow only while at least `k` of its
  inputs are reached, so the capacity is positive exactly when the system
  works. `NonRepairableRBD.capacity_distribution(x)` gives the exact
  distribution of the capacity at time/s `x` (honouring common-cause
  groups), `RepairableRBD.capacity_distribution()` in the long run, and
  `RBD.system_capacity(node_probabilities)` from given node
  probabilities. They return a `CapacityDistribution`: its `levels` and
  their `probabilities`, with `meets(demand)` (the probability of meeting a
  demand), `mean()` (the expected capacity) and `delivered_fraction(demand)`
  (the expected fraction of a demand delivered: in the long run, the
  production availability). Series-parallel parts reduce in closed form
  (the universal generating function), and the rest (e.g. a bridge) by
  conditioning on its parts' capacities, keeping each cut's running total,
  so the analysis costs about what the system reliability does. The
  capacities are saved with the RBD. A new guide page, System capacity,
  covers it.
- **Multi-state components** (#98) in the capacity analysis: a component
  can work at several levels, a pump at full or half output. A capacity can
  be a dict `{level: probability}` of the levels a node works at and the
  probability of each while it works. A `DegradingNode` runs through stages,
  each at its own capacity for a time from its own lifetime model, and has
  failed once the last ends: its stage at a time comes from the
  convolution of its stages' times, and in the long run, renewed after each
  failure, it spends its up time in each stage in proportion to the stage's
  mean. It is a `StandbyModel` of its stages (its lifetime is their sum), so
  it is a node model like any other. A nested RBD with capacities brings its
  own distribution. Binary nodes are the special case of each, and the
  distributions combine through series (least) and parallel (sum) as
  before.
- **Delivered capacity over time** (#99): when nodes have capacities,
  `RepairableRBD.availability()` also follows what the system can deliver.
  The result gains the mean capacity curve (`capacity_timeline`,
  `capacity`), the time spent at each capacity (`capacity_time`,
  `mean_capacity`), and each simulation's fraction of the demand delivered
  (`delivered`, `delivered_fraction`, `delivered_fraction_interval()`): the
  production availability over the window. `availability(demand=...)`
  sets the demand, by default the design capacity. The capacity is worked
  out after every component failure and repair, from the exact
  distribution given which components are up, so a node working at several
  levels counts at each in proportion, and the simulated failures and
  repairs are the same as without capacities. Over a long window the
  averages approach the exact long-run values.
- **Exact availability over time** (#117): `RepairableRBD.point_availability(x)`
  gives the probability that the system is up at each time `x`, every
  component new at 0, and `mission_availability(t)` its mean over `[0, t]`:
  what `availability()` estimates by simulation, exactly and in a fraction
  of a second. Each component alternates up and down periods, and its point
  availability solves the renewal equation, solved numerically on a grid of
  2,000 steps over its typical up time (an error of about 1e-7); the
  components are independent, so the system's is the exact system
  computation at theirs, at each time. Down periods that start at a known
  time (the repair of a unit dead on arrival, the first failure of an exact
  lifetime, the first age replacement, every block replacement) are kept
  out of the grid, exact however short they are, and so are the later age
  replacements of units that each reach their age, which fall at nearly
  fixed times: two units in parallel replaced at the same age are down
  together as often as they should be. Age and block replacement, nested
  RBDs and hidden failures with a constant failure rate are covered, as in
  `mean_availability`. A mission of decades costs no more than one of
  hours: once the components have settled, at their long-run values or
  repeating with their calendar, the integral is extended exactly. The
  curves settle at `mean_availability()`, and a long mission's average
  exceeds it by the start-up term renewal theory predicts; on the benchmark
  diagrams they agree with the simulation.
- **Exact expected failures, outages and cost over a window** (#123).
  `RepairableRBD.expected_failures(t)` gives the expected number of system
  failures in `[0, t)`, every component new at 0;
  `expected_events(t)` an `ExpectedEvents`: the system's expected failures,
  planned outages and downtime, and each component's failures, corrective
  and preventive actions, tests and downtime; and `expected_cost(t)` an
  `ExpectedCost`: the expected cost of the window by the same categories
  and components as `cost()`, with the acquisition cost beside it
  (`total`). They are the means `availability()` and `cost()` estimate,
  exactly and with no simulation, where `total_cost()` assumes the
  long-run rate from the start. A component's failure takes the system
  down if it is critical then, which, the components being independent,
  it is with probability its Birnbaum importance at their availabilities
  then: the system's failures are the time-dependent Birnbaum/Vesely
  formula, integrated over the window, with each component's expected
  failures from its renewal equation on the grid of its availability (to
  about 1e-7). Events at exact times are counted exactly and together: a
  replacement due at the window's end falls after it, as in the
  simulation, and components replaced at the same age or block times take
  the system down once, and make one stop of their maintenance group.
  Past the time the components settle, the counts grow at their long-run
  rates, so a window of decades costs no more than one of a few years.
  They cover what the availability over time covers (age and block
  replacement, nested RBDs, hidden failures with a constant failure rate
  and instant tests and repair) and refuse the rest with the reason, as
  `analysis_routes()` reports. Checked against the alternating renewal
  process's closed forms, the formula integrated by quadrature, tests of
  hidden failures, timelines worked by hand, the long-run rates they
  settle at, and the simulation's means.
- **Exact capacity over time from new** (#124).
  `RepairableRBD.point_capacity(x)` gives the distribution of the system's
  capacity at each time `x`, every component new at 0, and
  `mission_capacity(t)` the expected fraction of a window spent at each
  level, so its `delivered_fraction(demand)` is the production
  availability of the window, which `availability(demand=...)` estimated
  by simulation: both `CapacityDistribution`s, as `capacity_distribution()`
  gives in the long run, which they settle at. Each component is up at
  `t` with its point availability (#117), at its levels while up in
  proportion, and the system's distribution is the same exact computation
  at those. A degrading component (`DegradingNode`) is in each stage with
  the probability its first unit is, by its age, or a later unit is, by
  its renewals, solved on the grid of its availability, and a nested RBD
  with capacities brings its own distribution over time: neither of which
  the simulation follows. The window's mean is integrated as
  `mission_availability` integrates the availability. Checked against
  binomial pumps at their availabilities, a degrading pump's Markov chain,
  the long run, a nested skid drawn flat, and the simulation's delivered
  fraction.
- **Repairable analyses from the plant as it is now** (#125). The exact
  analyses over time (`point_availability`, `mission_availability`,
  `expected_failures`, `expected_events`, `expected_cost`,
  `point_capacity`, `mission_capacity`) and the simulation
  (`availability`, `cost`, `compare`, `simulate_chunk`,
  `initialize_event_queue`) take `state={node: NodeState(...)}`: a
  component up at an age, down part way through a repair or its
  maintenance, or, on a calendar (block replacement, tests), at a phase,
  and a nested RBD a dict of its components' states; a component left out
  starts new. `NodeState` gains `down_for`, `maintenance`, `phase` and
  `stationary`, and the exact methods take `state="stationary"`, every
  component in its long-run state, for a plant long in service whose
  state is not known. Exactly, only each component's first period
  changes: a first life with survival `R(a + s) / R(a)` and a replacement
  due when it reaches its age (at once if it has), or what is left of a
  repair, `G(r + s) / G(r)`, after which its units are new; under block
  replacement its own curve to the first block time, which starts the
  intervals' recursion; a unit with hidden failures last known up at its
  last test. In the simulation, the component draws what is left from one
  uniform of a stream of its own (the inverse transform of the
  conditional distribution, through the cumulative hazard), so seeded
  runs stay reproducible and runs from new are unchanged; a run from a
  state is simulated in Python, a component down at the start holds a
  repair crew, and a system that starts down shows so in the
  availability over time. Standby groups and imperfectly repaired
  components take no state, and the simulation no long-run start: both
  refuse with the reason. Checked against the memoryless exponential
  unit, one down recovering as its two-state chain, the remaining life of
  a Weibull unit, timelines worked by hand, the long run a stationary
  start stays in, and the simulation from the same states.
- **A compiled simulation engine** (#119). With numba installed, an
  optional dependency (`pip install "repyability[fast]"`),
  `RepairableRBD.availability()`, `cost()` and `compare()` can run their
  simulations compiled: about ten times as fast as in Python on one core,
  and faster still on several (`n_jobs` runs it on that many threads). A new
  argument, `engine`, chooses: `"auto"` (the default) compiles when numba is
  installed, the engine simulates the system and the run is long enough to
  repay loading it (a third of a second from numba's cache; some seconds
  the first time ever, while numba compiles it); `"numba"` asks for it, and
  `"python"` keeps to Python. The two give the same results, to the last
  bit: the compiled loop is the Python one over arrays, reading the same
  random streams, and CI checks them against each other. It simulates plain
  components (surpyval parametric models) in any structure, with nodes held
  working or broken, costs, antithetic pairs, tolerances and common random
  numbers; preventive maintenance, inspections, nested RBDs, capacities and
  other models run in Python, which `"auto"` chooses by itself.

- **Know in advance how each analysis will be computed** (#127).
  `NonRepairableRBD.analysis_routes()` and `RepairableRBD.analysis_routes()`
  say, without running anything, how each analysis of the diagram would be
  computed: exactly, numerically (deterministic, to a small stated error),
  by simulation, or not at all. Each comes with the reason and the nodes that
  decide it, in an `AnalysisRoute`.
  - A refusal's reason is the message the method would raise, found by the
    same check the method runs.
  - For a repairable simulation, it also gives the engine `engine="auto"`
    would use, and why.
  - The saving guide's table of exact and simulated analyses is tested
    against it.
  - `StandbyModel` gains `is_simulated`, as `LoadSharingModel` has.
- **The exact system MTTF** (#122). `NonRepairableRBD.mean()` and
  `mean_time_to_failure()` integrate the exact system reliability,
  `MTTF = ∫ R(t) dt`, by adaptive Gauss-Legendre quadrature to about `1e-10`,
  relative, instead of averaging 100 000 simulated lifetimes (a standard
  error of about 0.3%). The integral splits at the node models' quantiles,
  the steps of non-parametric fits and the grids of numerical curves, and
  follows heavy tails until what is left is negligible. A system that may
  never fail, or whose tail falls too slowly for a finite mean, has an
  infinite MTTF. The MTTF is as exact as the node reliabilities it is made
  of, and `analysis_routes()` says which nodes limit it. Nested RBDs and
  `RepeatedNode`s bring their exact MTTFs too (`node_mttf`, `mean`).
- **Shared repair crews** (#89). `RepairableRBD(..., repair_crews=n)`
  lets at most `n` repairs proceed at once. A component whose job (a repair
  or replacement, maintenance that takes time, or a test that takes time)
  finds every crew busy waits, down, until one is free: the next crew takes
  the waiting job of the highest `"priority"` (a new component spec key),
  and of those the one that fell due first, and stays with it until it is
  done. A test that waits keeps its component off-line, not ageing. A
  nested RBD has crews of its own. The simulations (`availability`, `cost`,
  `compare`) follow the queue, in Python, with the same streams, so seeded
  runs stay reproducible and paired; the exact methods refuse while a job
  can wait (but see #90), and `analysis_routes()` says so. With the default
  (None), or at least as many crews as components, nothing waits and every
  result is the same as before. The crews and priorities are saved with the
  RBD. Checked against the machine-repair model's closed form (identical
  exponential units in parallel or k-out-of-n, with one or more crews).
- **Exact long-run values with shared repair crews** (#90). When the
  components the crews work on have exponential lives and exponential (or
  instant) repairs, with no scheduled maintenance or inspection, the system
  is a Markov chain: its state is which components are under repair and
  which wait, in the order the crews will take them. `mean_availability`,
  `node_availability`, `system_failure_frequency`, `mean_up_time`,
  `mean_down_time`, `mean_time_between_failures`, `expected_cost_rate`,
  `total_cost` and `capacity_distribution` solve it exactly, for up to
  15,000 states (seven components first come, first served, or more with
  priorities, which fix the queue's order); a component held working or
  broken needs no crew. Beyond that, or with other lives, repairs,
  maintenance or inspections, the exact values refuse with the reason; the
  importance measures, the availability over time and the allocations,
  which assume independent components, refuse whenever a job can wait.
  `analysis_routes()` reports each. The chain is solved directly, keeping
  every state's probability to its relative precision however small.
  Checked against the machine-repair model's closed forms (to 1e-12), a
  chain worked by hand (an instant repair), and the simulation of #89 on a
  bridge with priorities.
  - **Over time and importance with crews** (#146). From new, or from the
    components' states (each up, or down in a repair, no more than there
    are crews; or all in the long run), the same chain is followed over
    time by uniformization, to about 1e-13: `point_availability`,
    `mission_availability`, `expected_failures`, `expected_events`,
    `expected_cost`, `point_capacity` and `mission_capacity` are
    numerical. A nested RBD, with crews of its own, enters the availability
    over time through its own, the system worked out for each pattern of
    the nested RBDs up and down; the expected events and the capacity over
    time refuse a nested RBD, as yet (#162). The importance measures are
    exact, from their definitions: Birnbaum's is the system's long-run
    availability with the node held working less that with it held failed,
    each from the chain solved without it, and the improvement potential,
    RAW and RRW are built on the same values; the criticality and
    Fussell-Vesely measures are probabilities over the chain's states.
    Only the allocations still refuse while a job can wait. A chain whose
    rates are too far apart to follow in reasonable time is refused, with
    the simulation to run instead. Checked against the closed forms with a
    crew for each component (to 1e-13), chains written out by hand and the
    machine-repair model over time (against the matrix exponential), the
    long-run values, and the simulation.
- **Repairable standby groups** (#91). A component spec's `"standby"` makes
  the node a group of identical units, `"k"` operating and the rest waiting
  as spares, cold, warm or hot (`"dormancy_factor"`). When an operating
  unit fails, the spare that has waited longest is switched in, with
  `"switching_probability"`; a failed switch leaves the position empty
  until a repaired unit fills it. Each failed unit is repaired on its own, a
  job for the RBD's repair crews (#89) at the group's priority, and returns
  to fill an empty position or wait as a spare. Repair costs are charged at
  each unit's failure. The simulations follow the group, in Python, with
  each unit's draws from streams of its own. With exponential units the
  group is a small Markov chain, so its long-run availability, failure
  frequency and costs are exact and enter the RBD's exact values and
  importance measures, also with a crew limit while the group's units are
  the crews' only jobs (the "one repairman" case); crews shared with other
  components are simulated. The groups are saved with the RBD. Checked against the textbook chains (two-unit cold
  and warm standby with one or two repairers, imperfect switching), a
  switch that always fails leaving a single unit, timelines worked by hand
  with a shared crew, and the simulation.
  - **Over time** (#146). With exponential units, the group's chain is
    followed over time by uniformization from every unit ready, or from its
    long-run state (`NodeState(stationary=True)`): its availability over
    time and over a mission, and its expected failures and repairs (and so
    their costs) over a window, are numerical, to about 1e-13, and enter
    the system's like any component's. Checked against the matrix
    exponential of the group's chain, a cold pair written out by hand, and
    the simulation.
- **Spares demand and stock** (#95). `RepairableRBD.spares_demand(horizon)`
  gives the distribution of each component's replacements (its failures
  and preventive replacements) over a horizon from new, for a system or a
  `fleet`: a `SparesDemand`, with `mean()`, `std()`, `covered(s)` and
  `stock(p)`, the fewest spares that last the horizon with probability
  `p`. `RepairableRBD.spares_stock(lead_time, fill_rate=...,
  stockout_probability=...)` gives the fewest to hold when each spare used
  is reordered at once and arrives a lead time later (one-for-one
  replenishment), in the long run: a `SparesStock`, with the fill rate and
  stock-out probability it achieves and the distributions of the spares on
  order, at a random time and as a demand finds them. A component's
  replacements are a renewal process (an up time, the smaller of its life
  and its replacement age, then a repair or maintenance time), counted for
  any life and repair models on a grid refined to about 1e-6, with their
  atoms (a replacement age, work in no time) exact, over `[0, horizon)` as
  the simulation counts them (a replacement at the horizon itself falls
  after it); a fleet's systems add up independently. Standby groups and
  waiting for repair crews are not renewal processes: the counts refuse
  them, and `spares_demand(method="simulate")` counts every component's
  replacements in simulations of the whole system. `analysis_routes()`
  reports both.
  - Block-replaced and proof-tested components are counted too (#147).
    Under block replacement, a unit's next replacement is at its failure
    or at the next block time, whichever comes first, and a unit down then
    skips it. That is counted block interval by block interval on a grid
    with the block times on it, repairs and replacements taking any time.
    A tested component (tests and repairs in no time, any life) is
    replaced at the tests that find it failed, and is counted there
    exactly: from new, from a random time (the next replacement `j` tests
    on with probability `R((j - 1) T) / S`), and before a replacement. So
    `spares_demand` takes both, and `spares_stock` the tested ones. A
    block-replaced component's stock (#160), and tests or repairs that take
    time (#159), still refuse. Checked against the plain renewal count of
    each block interval, binomial counts for a constant failure rate, a
    Monte Carlo of the replacements, and the RBD's simulation. Checked against Poisson closed forms (constant failure
  rates, instant replacement), a direct simulation of the renewal process
  (Weibull lives, lognormal repairs and age replacement: from new, from a
  random time and before a replacement) and the RBD's simulation. A new
  guide page, Spares, covers them.
- **Replacement on condition** (#96). A `"preventive"` schedule with
  `"policy": "condition"` inspects the unit at every multiple of its
  `"interval"`, while it is up, and replaces it only if it is then more
  likely than `"threshold"` to fail before the next inspection, given its
  age (`1 - R(a + T) / R(a)`, the conditional survival `sf_given_state`
  uses). Each inspection is charged `"inspection_cost"`, and a replacement
  takes the schedule's `"duration"` and costs its `"cost"`, as under the
  other policies. A threshold of 0 is block replacement at the interval,
  draw for draw, and a threshold of 1 is run to failure; a constant failure
  rate is replaced at every inspection or at none. The simulations
  (`availability`, `cost`, `compare`, the event-stepping API) follow it, in
  Python, deciding each unit's replacement once when it is put into
  service. The threshold and inspection cost are saved with the RBD.
  Checked against a timeline worked by hand, block replacement and run to
  failure (identical results), constant failure rates, and a direct
  simulation of the policy.
  - Its long-run values are numerical (#145). The inspections that replace
    the unit are regeneration points, and a cycle between two is followed
    one inspection interval at a time. As under block replacement, the
    units put into service in an interval are an alternating renewal
    process of lives and repairs. The units an inspection keeps on carry
    into the next interval by age, failing as their ages say. That gives
    the long-run availability, failure frequency, MTBF, MUT, MDT, the cost
    rate (each inspection charged at the unit's availability just before
    it), the importance measures, and the calendar profile that units
    inspected at the same times share. A cycle in which the unit fails
    many times before an inspection replaces it is summed as a geometric
    series once it falls at a steady rate. A threshold of 0 gives block
    replacement's values to every digit, and one no age reaches gives run
    to failure. Over time it still refuses, with the reason (#161).
- **Small failure probabilities** (#115).
  `NonRepairableRBD.unreliability_interval(x)` estimates `P(T <= x)` by
  simulation to a relative precision (`relative_tolerance`, by default
  0.1), for the diagrams whose far tail has no exact value (a simulated
  standby or load-sharing node), drawing each lifetime from a row of
  uniforms as `random` does. Its methods: plain sampling, Latin hypercube
  samples and scrambled Sobol points (randomised quasi-Monte Carlo) in
  replicates, importance sampling from a mixture of Gaussians fitted by the
  cross-entropy method, and subset simulation with adaptive conditional
  sampling (`repyability/rbd/rare_event.py`). `method="auto"` chooses by
  rules: plain sampling if a pilot sees enough failures, the cross-entropy
  method if the system fails in at most eight ways of plain components,
  subset simulation otherwise. The sample sizes of subset simulation and
  the cross-entropy method are planned from pilots, not stopped as soon as
  a skewed estimate looks precise. On a benchmark suite (to 1e-8, against
  exact values) subset simulation was worth 20 000 to 40 000 plain
  lifetimes each at 1e-8, the cross-entropy method nearly two million
  where it applies (and wrong where a system fails in more ways than its
  mixture follows, which "auto" avoids), and "auto" was within 9 % of
  every exact value; the simulation guide gives the table.
  `ConfidenceInterval` gains a `method` field, set where the method
  chooses.
- **Runs split across machines** (#114). `RepairableRBD.simulate_chunk(
  t_simulation, start, stop, seed=...)` runs simulations `start` to
  `stop - 1` of the run `availability(t_simulation, mc_samples=N,
  seed=...)` makes (each simulation draws from streams seeded by the seed
  and its position alone, so it is the same wherever it runs) and returns
  a `SimulationChunk`: their totals, which save to JSON
  (`to_json`/`from_json`, `to_dict`/`from_dict`) and merge
  (`SimulationChunk.merge`). `availability_from_chunks` turns chunks into
  the run's `AvailabilityResult`: chunks of simulations `0` to `N - 1` give
  the same per-simulation values and timeline as the run, and its totals
  to the last bit (#151). Chunks carry their run's settings and a hash of the
  system, and only chunks of one run merge. `NonRepairableRBD.
  random_block(block, seed)` draws one 10 000-lifetime block of the
  lifetimes `random(size, seed=seed, n_jobs=...)` draws. The simulation
  guide gives the engines' throughput on one machine, in a table.
  - **The curve on a grid** (#153). `availability(..., curve_points=G)`
    keeps the availability over time on `G` steps of the window instead of
    at every change of every simulation: the simulations count their
    changes in the steps, so the curve costs `G` counts however many run,
    and its values at the grid's times are the full curve's there,
    exactly. Everything else in the result is the same. `simulate_chunk`
    takes it too, and a chunk then carries the counts rather than every
    change (chunks counted on different grids are of different runs).
    The default, None, keeps the full curve. A compiled run of 40 960
    simulations whose full curve had 3 million points ran 16% faster with
    1 000 steps. `cost()`, whose result has no curve, now counts the
    changes on a one-step grid rather than keeping them.
  - **Exact totals** (#151). Every total a simulation run adds up (the
    system's and each node's up and down times, the times each node is up
    and down with the system, the costs by category and by component, the
    capacity curve and the time at each capacity) is kept exactly, as
    floats whose exact sum it is, and rounded once, correctly, when the
    result is built (`repyability/rbd/_exact.py`). Chunks merged in any
    grouping then give the run's totals to the last bit, and the totals are
    slightly more accurate than sums in order. An array of values is
    summed exactly at once by error-free extraction (Rump, Ogita and
    Oishi's AccSum), so it costs about 5% of a compiled run of a small
    system, and less in Python. Checked by sums of 5 000 values of 24
    orders of magnitude cut into 2, 7 and 64 pieces in any order, and by
    runs cut into uneven pieces (with antithetic pairs, a node held broken
    and costs, on both engines), against the whole run, field by field.
  - **Shards** (#152). `RepairableRBD.shards(t_simulation, mc_samples,
    seed=...)` cuts a run into shards: ranges of its simulations as plain
    data (JSON holding the system as `to_dict` saves it, the run's settings
    and the number its seed gives the streams), each a whole number of the
    run's widest block of draws. `repyability.run_shard(shard)` runs one
    anywhere, on any engine, and gives back its partial: its totals, as the
    bytes of a NumPy `.npz` file read without pickle
    (`SimulationChunk.to_npz` and `from_npz`); so does `python -m
    repyability.rbd.shards < shard.json > partial.npz`, for batch systems.
    `availability_from_chunks(partials, mc_samples=N)` puts them together
    in any order, and refuses a missing one. `availability(...,
    shard_map=...)` and `cost` do it all through any map
    (`concurrent.futures`, Ray, Dask, ...), in rounds for a `tolerance`,
    with the same result to the last bit. A worker refuses a shard of
    another RePyability version, and the result partials of other shards.
    A system whose models would not load back as themselves from JSON (a
    subclass of a surpyval model) is refused, as a worker would simulate
    another system, and `analysis_routes()` says so. `n_jobs`' processes now
    get the system once, when they start, and send back each block's totals
    rather than every simulation, which the parent merges: on four cores,
    `n_jobs=4` ran a 12-component system over 5 000 h 1.5 times as fast as
    before (2.6 times its one-process speed, from 2.0) and a 70-component
    one over 2 000 h 1.6 times (3.1, from 1.9), as the parent's share of a
    250-simulation block fell from 12 to 0.6 ms and from 29 to 2.2 ms.
- **Control variates from an exact twin** (#154). `availability(...,
  control_variate=True)` and `cost` simulate the system alongside its exact
  twin: the same diagram, components and models, failing and repaired
  independently, without a limit on repair crews or maintenance groups
  and, component by component, without what the exact methods over time
  do not take (a standby group's switching, its units then operating
  together; imperfect repair; replacement on condition; inspections they
  do not take). The twin's mean availability and cost over the window are
  exact (`mission_availability`, `expected_cost`), and it draws the
  system's random numbers (common random numbers, as `compare` does), so
  its error against its exact value is taken off the system's mean, with
  the coefficient that leaves the least variance: unbiased, with `1 -
  corr**2` times the variance. `mean_availability_interval` and the cost's
  `mean_interval` give the controlled estimates, a `tolerance` is judged
  on them, and the new `ControlVariate` (the results' `control_variate`)
  holds the twin's values, its exact value and the coefficient; everything
  else in the result is the simulations' own. A system that is its own
  twin gets its exact value, with a standard error of 0.
  `analysis_routes()` says, in the new `AnalysisRoute.twin`, what the twin
  leaves out, or why there is none. On 4 000 simulations over 1 000 hours
  the mean availability's variance fell 7 times with one repair crew for
  three pumps, 109 times when their failures are rare, 11 times with two
  crews for four, 81 times for a cold-standby group of three Weibull units,
  15 times for an opportunistic maintenance group, and 1.4 times with
  imperfect repair (antithetic pairs: 1.3 to 2.4 times); the cost's, 1.2 to
  189 times. Each controlled estimate was within 1.8 standard errors of a
  plain run of 100 000 simulations. It is an option, as its gain depends on
  how close the twin is (the simulation guide gives the table).
- **Timelines** (#157): up/down histories, and a system's from its
  components'.
  - `Timeline(changes, end, up=True, planned=None, name=None)` is a unit's
    history over `[0, end]`: the times it changes state, each change down
    a failure or, `planned`, maintenance. `Timeline.from_outages` takes an
    outage log, `Timeline.from_durations` the durations up and down in
    turn. Its measures: `uptime`, `downtime`, `availability`, `failures`,
    `planned_outages`, `restorations`, `first_failure`, `up_intervals`,
    `down_intervals` and `state(t)`. `Timelines` holds many histories of
    one unit (one per simulation, say) and works out each measure for all
    of them at once, with `availability_curve()` and
    `point_availability(t)`.
  - `repyability.timelines.series`, `parallel` and `k_out_of_n` (and `a &
    b`, `a | b`, `~a`) merge timelines as a diagram's structure does, in
    one sweep over their changes, every history at once. Each change of a
    merged timeline keeps its cause, the input whose change made it, so
    `failures_by_cause()` says which component took the system down each
    time. Changes at the same time are taken one after another in the
    order of the inputs, so an instant repair takes the system down and
    back up at that instant.
  - `RBD.system_timeline({node: timeline})` merges the components'
    timelines up the diagram's modules and core (path set by path set, or
    decided at each change for a large core), with repeated nodes and
    junctions: from outage logs, a what-if edit of one, or simulated
    histories.
  - `RepairableRBD.simulate_timelines(t_simulation, mc_samples, seed,
    ..., engine="auto", n_jobs=None, start=0)` keeps each simulation's
    histories whole, every component's and the system's, in a new
    `TimelineSimulation`: the simulations `availability` runs with the
    same seed, and their histories the event loop's, every change with the
    component it is credited to, whichever engine makes them (each
    simulation's uptime is `availability`'s to the last bit). So any
    measure of a history can be read off them: the first system failure,
    the longest outage. Both event loops record them as they run, numba's
    for every system it simulates (`engine` chooses as for
    `availability`), at 3% to 32% more time than `availability`'s run of
    the same simulations, 5 to 16 times as fast as the Python loop on
    systems with repair crews, standby groups and maintenance. On the
    Python engine, independent components' histories are drawn straight
    from their streams instead, a batch at once, several times as fast as
    its loop, with a simulation in which components change at the same
    instant run in the loop. `n_jobs` runs on threads (numba, the streams)
    or processes (the Python loop), with the same histories; `start` makes
    a part of a run, and `TimelineSimulation.join` joins parts made apart
    (as `Timelines([a, b])` joins a unit's). A nested RBD's history is its
    own system's. Refused, as the simulations are, with common-cause
    groups; `analysis_routes()` says which engine records a long run. The
    timelines guide shows them all.
- **Imperfect repair** (#109). A component spec's `"repair": {"model":
  "kijima1" | "kijima2", "q": q}` makes its repairs imperfect: a repair
  after the unit has operated `x` since the last takes its virtual age from
  `v` to `v + q x` (Kijima I) or `q (v + x)` (Kijima II), and each life is
  drawn given it (`H(v + X) = H(v) + E`, as surpyval's virtual-age models
  draw it; in closed form for Exponential and Weibull lives, by surpyval's
  `conditional_gaps` otherwise), from a stream of its own. `q = 0` renews
  the unit at every repair, as before, and `q = 1` is minimal repair.
  `"replace_after": N` replaces the unit, as new, at the N-th failure since
  it was renewed. A repair is charged its `"repair_cost"`; a replacement its
  `"repair_cost"` and `"replace_cost"`, and it uses a spare. A preventive
  replacement renews the unit, and age replacement counts its operating
  time since it was renewed; hidden failures are repaired imperfectly too.
  The simulations (`availability`, `cost`, `compare`, the event-stepping
  API, nested diagrams) follow it, in Python; the exact long-run values,
  the availability over time and the spares counts refuse it with the
  reason, and `analysis_routes()` says so. Saved with the RBD. Checked
  against timelines worked by hand (with replacement at the third failure,
  and age replacement), the cumulative hazard under minimal repair (the
  power law), availability falling and failures rising with `q`, `q = 0`
  and `replace_after=1` against the renewed component (identical draws,
  with age replacement and hidden failures too), and the closed-form lives
  against surpyval's.
- **Opportunistic maintenance** (#108). Components with the same `"group"`
  form a maintenance group: each failure of a member, and each scheduled
  replacement, opens a *stop* of the group, at which every other member
  that is working and at least its `"opportunity"` age (a new key of an
  age-replacement `"preventive"` schedule) is replaced too, taking its own
  maintenance time and cost. `RepairableRBD(...,
  maintenance_groups={group: {"setup_cost": c, "system_down": b}})` prices
  each stop's set-up, charged once per stop (all the work started at one
  instant), and with `system_down` makes every system outage a stop as
  well. A member due at the stop's instant keeps its own replacement, so
  units on one schedule are replaced together, on schedule. The
  simulations (`availability`, `cost`, `compare`, the event-stepping API,
  nested diagrams, repair crews) follow it, in Python; the results count
  each component's early renewals (`opportunistic_renewals`) and the costs
  have a `"setup"` category. A component that can be renewed early is
  refused by the exact long-run values, the availability over time and
  the spares counts; with none, `expected_cost_rate` charges a set-up at
  each failure and preventive replacement of a member (refusing two
  members replaced on a clock, which share stops). Groups and
  opportunities are saved with the RBD. Checked against timelines worked
  by hand, plain age replacement (an opportunity at the interval gives the
  same draws), the exact cost rate, and a two-unit train with a large
  set-up cost, whose cost rate grouping lowers.
- **Phased missions** (#100, #101). `PhasedMission([(name, duration, rbd),
  ...])` is a mission through phases (take-off, cruise, landing), each with
  its own duration and `NonRepairableRBD` over the same components: a node
  name is one component, with one model, whose life runs through the whole
  mission, so a component lost in one phase stays lost in the later ones.
  `reliability()`, `unreliability()` (to its own precision when small) and
  `phase_failure_probabilities()` (the chance of getting through the
  earlier phases and failing in each) are exact: each component's life is a
  chain of independent segments, one per phase (Esary and Ziehms), and the
  phases' structures over the segments are combined in one binary decision
  diagram (#142, after Zang, Sun and Trivedi), each phase's built from its
  diagram's modules and core with no path set listed, and a component's
  segments decided together, in phase order (`_ordered_bdd.py`, a reduced
  ordered decision diagram with a unique and a computed table). Eight
  bridges in a chain, 65,536 path sets a phase, take a fraction of a
  second, where the decomposition of the path sets (still there, as
  `phased_mission.METHOD = "paths"`) took 1.5 seconds at four and minutes
  beyond; a diagram of more than a million nodes refuses, pointing to the
  simulation.
  `method="simulate"` draws each component's life once per mission, and
  `reliability_interval` gives the simulated reliability with a confidence
  interval, to a `tolerance`, with antithetic pairs if asked. Checked
  against one phase (the diagram's `sf` at its duration), phases of one
  diagram (its `sf` at their total), series and parallel phases in closed
  form, missions worked out by enumerating the phase each component fails
  in (repeated nodes, nested RBDs, fixed probabilities and a phase of no
  duration among them), and the simulation.
  A new guide page, Phased missions, covers it.
- **A decision diagram for meshed diagrams** (#102, #103). The part of a
  diagram that the reduction to modules leaves (the core) is decided by a
  binary decision diagram built from its graph (`bdd.py`) when it may have
  more than a hundred minimal path sets (a bound found in one pass over the
  core), and by the Shannon decomposition of its path sets, as before,
  when it has fewer. The core's vertices are decided in a topological
  order chosen to keep the frontier narrow (the better of a greedy and a
  breadth-first order), and each state (the frontier's reached vertices,
  and any repeated component decided for a later appearance) is solved
  once; a component drawn in several places is decided where it first
  appears, so the diagram is ordered and, reduced, canonical. Its size
  grows with the mesh's width rather than its number of paths: six bridges
  in series take 0.06 seconds against 9, fifty bridges or a 10 × 10 grid,
  which the path sets do not finish, a fraction of a second, and a long
  mesh no longer reaches Python's recursion limit. The diagram has the
  plan's format, so the probabilities, their complements, the gradients
  behind the importance measures and the minimal cut sets replay it
  unchanged; the structure function walks it, the simulated lifetimes come
  from it, and the path sets are listed from it only when asked for.
  `repyability.rbd.modular.CORE_METHOD` (`"auto"`, `"paths"` or `"bdd"`)
  forces either route. Checked against the path-set route on 400 random
  diagrams with k-out-of-n nodes and repeated components (path and cut
  sets, relevant nodes, probabilities, gradients, structure function,
  lifetimes), through the public methods, against the closed form of forty
  bridges in series, and by the whole test suite run with each route
  forced.
- **Networks** (#104). `Network(links, source, target, nodes=None)` is
  an undirected network whose links (each a name mapped to its two nodes
  and a lifetime model or probability), and optionally nodes, fail. `sf`,
  `ff` (to its own precision) and `mean` give the reliability of the
  connection between the two terminals, exactly, by a binary decision
  diagram built from the network link by link (#143, after Hardy, Lucet and
  Limnios): after each link, what is left depends only on how the nodes
  with links still to come are joined up, and which groups hold the
  terminals, so equal states are solved once and the diagram grows with the
  network's width rather than its paths. A 6 × 6 grid (over a million
  paths) takes a tenth of a second and an 8 × 8 one about a second, where
  the paths' decomposition (still there, as `network.METHOD = "paths"`)
  did not finish a 5 × 5 one; a diagram of more than a million states
  refuses, pointing to the simulation. `cut_sets` comes from the same
  diagram, `birnbaum_importance` gives every element's at once from its
  gradient (from whichever of the reliability and unreliability is the
  smaller, so a small one keeps its precision), and `path_sets` lists the
  simple paths, up to 100,000. `method="simulate"` and `random(size)` draw each
  element's lifetime and find each sample's longest-lasting path, adding
  links longest-lived first until the terminals join. Checked against the
  bridge network's closed form, enumeration of link and node states on
  random small networks, series and parallel networks against their
  diagrams, means in closed form, and the simulation; the decision diagram
  against enumeration and the paths' decomposition on ladders, grids,
  failing nodes and terminals and parallel links, and a 7 × 7 grid against
  the simulation. A new guide page, Networks.
- **Demonstration test planning** (#129): how many units, or how long a
  test, demonstrates a reliability at a confidence level, and what a
  finished test demonstrated. `demonstration_sample_size` (the success run,
  and binomial tests that allow failures), `demonstrated_reliability` (the
  Clopper-Pearson bound, surpyval's `success_run` with no failures), and
  Weibayes plans that test each unit for several missions when the Weibull
  shape is known (`test_multiple`, `shape`, `demonstration_test_multiple`).
  For a constant failure rate, `mtbf_test_time` and `demonstrated_mtbf`
  (chi-squared). `demonstration_pass_probability` and
  `mtbf_pass_probability` give a plan's operating characteristic: the
  chance a design passes, for its consumer's and producer's risks. A new
  guide page, Demonstration testing, covers them.
- **When is a simulation needed?** The README says, by what you ask, the
  components and the maintenance, what is computed exactly, what is
  simulated, and which of those simulations must be and which could be made
  exact (with the issues that would do it). A test keeps it in line with
  `analysis_routes()`.
- **Standby and load sharing without simulation** (#135, #138, #139).
  Arrangements that were Kaplan–Meier fits to simulated lifetimes are
  worked out instead, deterministically:
  - hot standby of any units, exactly: it is k-out-of-n, the number of
    failed units a Poisson-binomial count of the units' own probabilities
    (each tail to full precision);
  - warm standby with one unit operating, of any units: a recursion over
    the spares' switch-ins on a time grid (a spare switched in at `τ` has
    aged `dormancy_factor · τ`), accurate to about 1e-5;
  - cold standby of identical units with several operating: each operating
    position runs a renewal process of the units' lives, so the failures by
    `t` are a sum of renewal counts, from the cold-standby convolution;
  - cold standby of different units with two operating: a recursion over
    the switch-ins on the time and the other operating unit's start (the
    newcomer starts new), whose steps are convolutions, accurate to about
    1e-4 (1e-3 for lives with a steep start);
  - load sharing of identical units: they age alike, so they fail in the
    order of their exposures to failure, and a recursion over the failures
    on a grid of exposure and time gives the lifetime, to about 1e-4.
  Their routes are exact or numerical, `is_simulated` is `False`, and they
  no longer warn. Cold standby takes imperfect switching with several units
  operating too (one probability for all, or one per spare), in its
  numerical reliability and its simulations alike. Still simulated (and
  deprecated): warm standby with several operating, cold standby of
  different units with three or more operating, and load sharing of
  different units. Checked against parallel and k-out-of-n units, Erlang and
  hypoexponential lives, the two-unit warm integral, the expected order
  statistics of a load-sharing group, and a million simulated lifetimes of
  each.
- **Uncertainty intervals on the MTTF and lifetimes** (#133):
  `mean_uncertainty`, `bx_life_uncertainty` and
  `time_to_reliability_uncertainty` carry the uncertainty of fitted
  component models to the MTTF, a B*X* life and the time to a reliability,
  as `sf_uncertainty` does to the reliability: the same `uncertainty`
  argument and draws (`"fit"`, parameter distributions, or lists of models,
  shared by the nodes given together), each draw's value worked out
  exactly (the area under its reliability, or by root-finding on it), and
  an `UncertaintyResult`. On fitted data the MTTF's interval is many times
  wider than the simulation error `mean_time_to_failure_interval`
  reports, which is all an interval on the MTTF said before. Checked
  against each drawn model's own mean and quantiles, the diagram rebuilt
  with each drawn model, and the known distribution of a shared rate's
  MTTF and B10.
- **Common-cause groups over a lifetime** (#132): `BetaFactor(beta,
  basis="rate")` and `MGL(..., basis="rate")` split each member's failure
  *rate* rather than its probability. The shared cause is a shock that has
  not struck by `t` with probability `R(t)^β`, and each member survives its
  own causes with `R(t)^(1 − β)`; under MGL each specific set of members
  has a cause of its own, striking independently. Every member keeps its
  own life distribution, whatever it is, and the model holds over the
  whole life, so the system's reliability falls to 0 with its members'
  (the probability split leaves a parallel pair at 0.288 for ever with
  `β = 0.2`). The exact `mean` includes such a group, and `random`,
  `mean(method="simulate")`, `mean_time_to_failure_interval`, `compare`
  and `unreliability_interval` draw its shared shocks (through the
  members' quantile function; members whose model has none are refused).
  To first order in `Q` the two splits agree, so over a mission or a
  proof-test interval they give about the same. Small probabilities and
  long-life survivals keep their precision. The basis is saved with the
  diagram (only when it is `"rate"`, so files are unchanged). Checked
  against the closed forms, enumeration of the MGL causes, and simulation.

### Changed

- **`fussell_vesely` is exact** (#137). The Fussell–Vesely importance was
  the rare-event sum of the probabilities of the minimal cut sets
  containing a node, over the system's unreliability: the only importance
  measure that was not exact, and once failures stop being rare it passes
  1 (nearly 2 on a bridge near failure). It is now the probability that
  some minimal cut set containing the node has failed, from the exact
  engine, so it is between 0 and 1 and keeps its precision however small:
  down the module tree it is a product of the modules' factors, and the
  part that is not series-parallel takes one Shannon decomposition of the
  cut sets through each of its nodes, kept for later calls. Values change
  where a node is in more than one minimal cut set (a bridge, a vote,
  parallel chains), most where failures are likely. `method="rare_event"`
  gives the sum, as many PRA tools report it, on `NonRepairableRBD`,
  `RepairableRBD` and `FaultTree`; with `fv_type="p"`, the measure takes
  the union of the minimal path sets' failures (or, with `"rare_event"`,
  their sum) as before.
- **A diagram that is not one says what is wrong** (#131). Building an RBD
  that is not a valid diagram raised `ValueError: RBD not correctly
  structured` and nothing more; the message (and the warning, with
  `on_infeasible_rbd="warn"`) now lists each finding on a line of its own:
  a node in the edges with no model, a model for a name in no edge (with
  the node it was likely meant for: "did you mean 'pump'?"), a cycle, more
  than one node with no incoming or no outgoing edges, a `k` of 0, above the
  node's inputs, or for no node. A model for a name in no edge is reported
  as such, and left out of the diagram, rather than added as an isolated
  node, which hid the input and output nodes and reported them as missing
  models; `structure_check` gains `nodes_with_no_model` and
  `nodes_in_no_edge`. `on_infeasible_rbd="ignore"` now builds a diagram
  with k-out-of-n errors (it raised that no path reached the output), so
  its `structure_check` can be read. A `RepairableRBD` component with no
  `"repairability"` raises a ValueError that says so, not a KeyError.
- **Perfect junction nodes are no components to rank or allocate** (#134).
  A `PerfectReliability` node, such as the vote of a k-out-of-n
  arrangement, is a drawing device: the importance measures (Birnbaum,
  improvement potential, risk worths, criticality, Fussell–Vesely,
  `importances_given_state` and the structural importance) leave it out,
  the structural importance takes it as always working (so the other nodes'
  values change: each pump of a 2-out-of-3 vote now has 0.5, not 0.25), and
  the allocations hold it at 1 and leave it out of their results, where
  `equal_allocation` and `simple_allocation` gave it a value below 1.
- **A common-cause group that splits a probability warns beyond its
  range** (#132). The default split is a rare-event model, and over a
  lifetime it gives impossible results: at the members' MTTF a beta-factor
  pair came out more reliable than an independent one, and 29% of systems
  never failed. A diagram now warns, once for each group, when its
  members' probability of failing passes 0.1 (where it is about 3.5% off
  the rate-based split), naming the group, the `Q` reached and the
  rate-based model to use. `MGL`'s repr shows one letter as `MGL(0.1)`
  rather than `MGL(0.1,)`, and a model's repr shows its basis when it is
  `"rate"`.
- **`RegressionNode.sf` and `ff` give a float for a scalar time** (#134),
  as every other node does (and surpyval's models), rather than a
  one-element array.
- **Versions have two parts**, major.minor: this release is 0.11, not
  0.11.0, and the next, whether it adds or fixes, will be 0.12. From 1.0,
  only a release that breaks compatibility raises the major number.
- **Cost breakdowns have a seventh category** (#108):
  `CostResult.by_category` (and so `cost()` and `availability().cost`)
  gains `"setup"`, a maintenance group's set-up costs, 0.0 without groups.
  Code that compares the whole dict needs the new key.
- **`mean()` is exact** (#122). `NonRepairableRBD.mean()` and
  `mean_time_to_failure()` return the exact MTTF (see Added), so they give
  different numbers than in 0.10, within the old estimate's sampling error.
  `method="simulate"` gives the Monte-Carlo estimate as before, with the
  same seeded numbers; a simulation option (`mc_samples`, `seed`,
  `tolerance`, ...) given without it is ignored, with a
  `DeprecationWarning`. The exact MTTF refuses common-cause groups (their
  models split a failure probability they assume is small, and over a
  whole lifetime it runs to 1), where the simulated one left them out
  without a warning; `method="simulate"` still does. `node_mttf()` no
  longer simulates: a nested RBD's and a repeated node's MTTF are exact,
  and a simulated standby or load-sharing node's is the mean of the
  lifetimes it was built from; its `mc_samples` and `seed` are ignored and
  deprecated. `RepeatedNode.mean()` is exact too, and simulates with
  `method="simulate"`.
- **One name for the number of simulations** (#105): `mc_samples`, and
  `max_samples` for its cap, everywhere. `RepairableRBD.availability()`,
  `cost()` and `compare()` took `N` and `max_N`; `StandbyModel` and
  `LoadSharingModel` took `n_sims` (now the attribute `mc_samples`); the
  node models' `mean()` took `N`; and `Repairable`'s simulated policies
  took `n_simulations`. The old names still work, with a
  `FutureWarning`, until 0.12. Saved files store `mc_samples`; files
  that store `n_sims` still load. (A result's `n_simulations`, the number
  of simulations it was made from, keeps its name.)

- **`is_analytically_solvable()` and `get_non_analytic_nodes()` flag only
  simulated nodes** (#127). They counted every standby, repeated-standby and
  load-sharing node as simulation-backed, even one with a closed form or a
  numerical convolution. They now flag a node only when its reliability is
  fitted to simulated lifetimes (see `is_simulated`), and so does
  `structure_check`. A diagram with a cold spare for one unit, say, is now
  solvable.
- **Seeded repairable simulations give new numbers, once** (#119). Every
  random quantity a `RepairableRBD` simulation draws now comes from a
  stream of its own: each component's times to failure, its repair times,
  its maintenance or test times, and each cost given as a distribution,
  named by the component's place and the quantity and seeded from the
  run's seed. The results are as correct as before, but a seeded run of
  `availability()`, `cost()` or `compare()` gives different numbers than in
  0.10, within their sampling error. In exchange:
  - a simulation is the same however the run is split up: a run with
    `n_jobs` gives the same results as one without (before, a parallel run
    differed from a serial one), a run to a tolerance that stops after `n`
    simulations is the run of `mc_samples=n`, and the first `n`
    simulations of any run are a run of `n`;
  - one component's draws never depend on another's, and each simulation's
    `k`-th draw of each stream is fixed, so antithetic pairs pair every
    quantity (costs too, which were unpaired) and `compare` matches every
    one (costs too);
  - a model whose draws cannot be streamed no longer sends every other
    component back to drawing one number at a time: it draws from numpy's
    global RNG, seeded afresh for each simulation, and the rest stream;
  - without a seed, a run takes one number from numpy's global RNG as its
    seed (so `np.random.seed(s)` beforehand gives the run `seed=s` gives)
    and otherwise leaves it as it was, where it used to consume as many
    numbers as the simulations drew.
  Stepping a system through its events by hand (`initialize_event_queue`,
  `next_event`) still draws from the global RNG, as before.
- **Faster availability simulation** (#120, #119). Even without the
  compiled engine, `RepairableRBD.availability()` and `cost()` run 3.8–5.9×
  faster per core than in 0.10.
  - The loop works the event queue's heap directly, comparing times as
    floats.
  - The structure function is evaluated only when an event could change
    the system (a repair can't take a coherent system down, nor a failure
    bring it up), and it is called directly.
  - Normal and lognormal quantiles skip scipy.stats' argument checks
    (surpyval [#469](https://github.com/derrynknife/SurPyval/issues/469)).
  - A component with no maintenance or inspection takes its next draw
    directly.
  - Each simulation adds up its components' up times, and their overlaps
    with the system's, as it goes, instead of working them out from their
    timelines at the end.
- **Faster large lifetime draws** (#114). `NonRepairableRBD.random` takes
  a large vectorised draw's uniforms about a million at a time, from the
  same stream, so its arrays stay in cache: the same lifetimes, up to
  about three times as fast on a wide diagram.
- **Faster start-up** (#121). `import repyability` no longer loads
  scipy.signal, tqdm or the process-pool machinery until a call needs them
  (about 0.2 s less here; surpyval's share is
  [surpyval #470](https://github.com/derrynknife/SurPyval/issues/470)).
  - A parallel run (`n_jobs`) under the forkserver start method (Linux's
    default from Python 3.14) has the server load RePyability once, so its
    processes start with it loaded: from the second run on, they start at
    once rather than taking a second or more each.
  - `n_jobs=-1` counts the CPUs this process may run on, which in a
    container can be fewer than the machine has.
  - CI also tests Python 3.14.
- **More accurate cold standby** (#128). The numerical convolution behind a
  `StandbyModel` (cold, one operating unit), a `RepeatedStandbyNode` and a
  `DegradingNode` now adds up the units' cumulative probabilities rather
  than their densities: the probability that the sum so far ends in each
  cell of its time grid, against the next unit's CDF half a cell back.
  - Early-life units, whose density is infinite at 0 (a Weibull or gamma
    with shape below 1), lost the probability near 0. Two Weibull(100, 0.8)
    units in cold standby had an MTTF of 227.31, not 226.60; three gamma
    units of shape 1/3 one of 108.5, not 100. They now come to 226.6007 and
    100.001, with reliabilities within about `1e-6` (`1e-5` for gamma
    shapes of 0.5 or less).
  - Units whose density is positive at 0, such as Exponential ones, were
    about `1e-4` off, and are now within `1e-7`: two exponential units with
    a 90% switch have an MTTF of 190.000002, the formula's 190, where they
    had 189.9. Units whose density starts at 0 move by less than `1e-6`.
  - It needs only each unit's CDF (or survival function), not its density.
    Building one takes about as long as before; twice as long for gamma
    units, whose CDF costs more to evaluate than their density.
- **Requires surpyval 0.21** (was 0.20), and drops the code that worked
  around surpyval 0.20 (#86). surpyval 0.21 draws the lifetimes of
  limited-failure-population and zero-inflated models, gives their mean and
  the continuous part of their density, rebuilds a model with new parameters
  keeping its offset, `p` and `f0` (`with_params`), and keeps a
  non-parametric estimate's answers in the shape of the query; RePyability
  now relies on these. Results are the same: every replaced workaround
  computed what surpyval 0.21 now does, draw for draw.
- `Repairable` passes its seed to a generalized-renewal model's simulations
  as `random_state`, surpyval 0.21's name; a model whose simulations take
  only `seed` is no longer supported.
- CI also runs the tests on the oldest surpyval `pyproject.toml` allows, so
  the declared minimum stays tested after surpyval releases.

### Deprecated

- `N` and `max_N` (`RepairableRBD.availability()`, `cost()`, `compare()`),
  `n_sims` (`StandbyModel`, `LoadSharingModel`), `N` (the node models'
  `mean()`) and `n_simulations` (`Repairable`): use `mc_samples` and
  `max_samples` (#105). They go in 0.12.
- Simulation options passed to `NonRepairableRBD.mean()` or
  `mean_time_to_failure()` without `method="simulate"`, and `node_mttf()`'s
  `mc_samples` and `seed`: they are ignored (#122).
- `RepeatedStandbyNode`'s `N` and `lower`, which it has ignored since its
  reliability became a numerical convolution: passing them now warns.
- The `fussel_vesely()` alias and `NonRepairable.find_optimal_replacement()`'s
  `options`, deprecated earlier, go in 0.12 too, with the ignored arguments
  above (#149).
- **Every deprecation now warns with a `FutureWarning`**, which Python
  always shows, rather than a `DeprecationWarning`, which it hides outside
  scripts and notebooks: each gives one minor release's notice and goes in
  the next.
- **Non-parametric nodes** (a surpyval `KaplanMeier`, `NelsonAalen` or
  other non-parametric fit as a node's life or repair time, directly or
  inside a standby, repeated or degrading node or a `NonRepairable`): an
  RBD built with one warns, with a `FutureWarning`, and 0.12 will refuse
  it (#149). Their curves end at the data, so the MTTF, B-lives and long-run
  values beyond it are artefacts, and their draws cannot be paired or
  streamed. Fit a parametric distribution in surpyval instead. The
  standalone `NonRepairable` maintenance policies keep them.
- **The fit to simulated lifetimes** that stands in for a reliability with
  no exact or numerical form: warm and hot standby, and cold standby with
  two or more units operating, of units that are not identical
  Exponentials (`StandbyModel`), and load sharing of units that are not
  identical with an Exponential baseline (`LoadSharingModel`). Such a
  model warns when built, with a `FutureWarning`. In 0.12 it will still
  draw lifetimes for simulations, but have no `sf`: the analyses that
  need one will refuse, and point to the system's simulations (#149). #135, #138
  and #139 would make most of these cases exact or numerical. Hot
  standby is *k*-out-of-*n*: its units as parallel nodes are exact now.
  `allocate_redundancy`'s scoring of cold standby that needs two copies
  working uses such a model internally, without the warning.

### Fixed

- A run left its interim state in the nested RBDs of the system it
  simulated (only the system's own was cleared), so a parallel run after
  one, of a system with a standby group inside a nested RBD, could not
  pickle the system for its processes (#155).
- `parameter_sensitivity` left a model's offset, limited-failure-population
  and zero-inflation parameters out of the unperturbed value of a one-sided
  difference (taken where one side of a parameter is not valid), so such a
  difference was of two different models (#140).
- **New users' first stumbles** (#134):
  - `repr()` of an RBD summarises it: its nodes, input and output, k-out-of-n
    nodes and, for a `NonRepairableRBD`, repeated nodes, junctions and
    common-cause groups, or for a `RepairableRBD`, its maintained, tested,
    standby and nested components and repair crews.
  - A number given as a `NonRepairableRBD` node's model raised an
    `AttributeError` at the first analysis; it is refused at construction,
    with what to give instead (`FixedEventProbability.from_params(q)`, q the
    probability of failing). A number as a `RepairableRBD` component's
    `"reliability"` or `"repairability"` says the same, with the
    exponential of that mean and the fixed time as the alternatives.
  - `remaining_life(state)`, with the state where the target goes, raised a
    `TypeError` about comparing a float and a dict; it says which argument
    is which, and checks the target is in (0, 1). A state may give a plain
    number as a node's age.
  - `to_json(fp)` writes to a path or a file and `from_json` reads one, as
    surpyval's do, for RBDs, fault trees and simulation chunks; without a
    path `to_json` returns the text, as before.
  - A `FaultTree` has an RBD's `ff` and `sf` (the latter in its own right,
    to its full precision), and `get_min_cut_sets` and `get_min_path_sets`
    (sets); an RBD has a fault tree's `minimal_cut_sets` and
    `minimal_path_sets` (lists, smallest first), so the same code runs on
    either.
  - `NonRepairable`'s `time_to_replace` defaults to None (an instant
    replacement), so `help()` no longer prints a surpyval model inside the
    signature.
  - A `RegressionNode` with a covariate vector of the wrong width says how
    many covariates the model was fitted with.
- **Risk achievement and reduction worth keep their precision** when the
  system's unreliability is small: they divide unreliabilities, which were
  computed as one less a reliability close to 1, losing digits (for a
  system failing with probability 1e-12 given a component works, all but
  four). They are now worked out as failure probabilities in their own
  right, to full precision; values move slightly, most for very reliable
  systems.
- **Small failure probabilities keep their precision** (#148).
  `NonRepairableRBD.ff` and `unreliability` were one less the reliability,
  and `RepairableRBD.mean_unavailability` one less the availability, which
  keeps only about 1e-16 of absolute precision: a 2-out-of-3 system
  failing with probability 3e-15 was 0.08 % off, and below about 1e-16 it
  got 0. They are now worked out in their own right, as sums of products
  of each component's own probability of being failed (its model's `ff`;
  `MTTR / (MTTF + MTTR)`; `1 - exp(-λu)` between tests; or its Markov
  chain's down states, with repair crews or in a standby group), honouring
  common-cause groups and working or broken nodes, to full relative
  precision. `Hf` and `df` (so `hf`) keep it too, the mean down time and
  the downtime cost rate take the precise unavailability, and
  `NonRepairable.mean_unavailability`, a series `RepeatedNode`'s `ff` and
  a `RegressionNode`'s `ff` are worked out directly (along a covariate
  schedule, a proportional-odds model's still loses it: surpyval #528).
  Ordinary values move only by rounding.
- **Importance measures and failure frequencies keep their precision**
  (#148). Birnbaum importance was `R(i works) - R(i failed)`, a difference
  of two values near 1 in a reliable system: in a parallel pair of units
  down 1e-12 of the time it was 2e-5 off, and below about 1e-16 it was 0.
  So were the measures built on it and the system failure frequency
  (`sum_i I_B(i) * omega_i`), and with it `mean_time_between_failures`,
  `mean_up_time` and `mean_down_time`, the quantities a high-demand safety
  function's failure rate (PFH) comes from. Birnbaum importance is now
  every node's derivative of the system's probability of working, from one
  pass of the decomposition: products through the modules, and in a
  meshed core a difference of the smaller conditional probabilities. Every
  importance measure (Birnbaum, improvement potential, criticality, the
  risk worths and Fussell–Vesely) takes each node's probability of failing
  from its model's `ff` (or, for a repairable component, its unavailability
  worked out in its own right), and the planned outages at block
  replacements are the rise in the system's unavailability. An
  age-replaced component's failures per cycle come from its model's `ff`.
  All keep full relative precision; ordinary values move only by
  rounding. Birnbaum importance is also faster: one pass for every node,
  not two system evaluations per node (30 times as fast for 300 nodes).
- A repairable component whose reliability is a cold `StandbyModel` with a
  unit that may never fail (a surpyval model with `p < 1`) had a long-run
  availability of NaN. It is now 1, as for any component some of whose
  units never fail: sooner or later it gets one, and is up for good.
- **Exact values that changed from call to call.** A simulated
  `StandbyModel` or `LoadSharingModel` (one with no closed form or
  convolution) drew fresh lifetimes from numpy's global RNG for its
  `mean()` at every call. So the exact long-run values of a repairable RBD
  with such a node changed slightly each time they were asked for: its
  `mean_availability`, failure frequency, costs and importance measures.
  `mean()` is now the mean of the lifetimes simulated when the node was
  built, which its Kaplan-Meier `sf` is fitted to. It is the same on every
  call, consistent with `sf`, and reproducible with the node's `seed`.
  `mean(mc_samples=..., seed=...)` still makes a fresh estimate.
- A `RepairableRBD` accepted a component of any type, so a `Repairable` (a
  model of imperfect repair, which cannot be a node) or a bare surpyval
  model failed only at the first analysis, with an `AttributeError`. The
  constructor now raises a `TypeError` that says what a component can be.

## [0.10.1] - 2026-09-29

Works with surpyval 0.21 without deprecation warnings, as well as with
0.20. No behaviour changes: results are the same under either version.

### Fixed

- **Works with surpyval 0.21 without deprecation warnings.** surpyval 0.21
  renames its simulations' `seed` to `random_state` (the old name warns
  until surpyval 0.22 removes it). `Repairable` passed `seed=` to a
  generalized-renewal model's `mcf` and `count_terminated_simulation`, so
  every simulated overhaul or failure-limit calculation warned under 0.21,
  and would fail under 0.22. The seed now goes by the name the model's method
  takes, so surpyval 0.20, 0.21 and models exposing the same methods all
  work, with the same results.

## [0.10.0] - 2026-09-28

Meet a repairable system's availability and cost targets. Choose the
age-replacement intervals of its components together
(`optimal_replacement_intervals`), the proof-test intervals that keep a
safety function's PFDavg within its target (`optimal_inspection_intervals`),
and the availability, MTTF and MTTR each component needs
(`availability_allocation`, `mttf_mttr_allocation`). Block replacement now
has exact long-run values, like age replacement and inspection, averaged
over the schedules of components maintained or tested together. Node models
are saved in surpyval's own format, and RePyability works with surpyval's
next release as well as with 0.20.

Behaviour changes: node models are saved in surpyval's format, which earlier
versions cannot load (files they saved still load); a `RegressionNode` on a
Cox model raises from `mean()` and `random()`, as documented, instead of
returning a number; one with a proportional-odds model and a covariate
schedule follows surpyval (see Fixed); and a simulated `StandbyModel` or
`LoadSharingModel` gives a float for a single time, as the others do, where
it gave a 1-element array.

### Added

- **Availability allocation** (#107):
  `RepairableRBD.availability_allocation(target, method=...)` runs a
  reliability allocation method (`"cost_based"`, `"improvement"`,
  `"minimum_effort"` or `"equal"`) on the components' long-run
  availabilities, scoring the system as `mean_availability` does, and gives
  for each component the MTTF that meets its share at the current MTTR and
  the MTTR that meets it at the current MTTF.
  `RepairableRBD.mttf_mttr_allocation(target)` chooses the cheapest MTTFs
  and MTTRs together: Mettas's cost-based allocation with both levers, each
  with its own feasibility and limit; `levers="mttr"` holds the failure
  behaviour (maintainability allocation). Only components with corrective
  repair alone are allocated; those with preventive maintenance or
  inspection keep their availability, and enter over their calendar, so the
  allocation meets the target exactly. The results are
  `AvailabilityAllocation`s.
- **Choosing proof-test intervals**:
  `RepairableRBD.optimal_inspection_intervals()` chooses the inspection
  interval of components with hidden failures for the lowest cost rate, the
  lowest that keeps the system availability to a target (for a safety
  function, a PFDavg of at most `1 - min_availability`), or the highest
  availability within a cost rate (#94). Components tested at the same times
  are down together, so the intervals are chosen from a calendar
  (`allowed`): every combination when there are at most 2000, a local search
  otherwise. One inspected component's interval can be chosen freely. A
  1oo2 pair of shutdown valves meets a PFDavg of `1e-3` with tests every two
  years, where one valve needs them monthly.
- **Choosing maintenance intervals for the system**:
  `RepairableRBD.optimal_replacement_intervals()` chooses the age-replacement
  interval of every component (or of those named) together, for the lowest
  long-run cost rate, the lowest that keeps the system availability to a
  target (`min_availability`), or the highest availability within a cost
  rate (`max_cost_rate`) (#93). The long-run values are exact, and the search
  is a gradient search from several starting points; it returns a
  `MaintenancePlan`. A component alone in the line comes out replaced later
  than the same component with a standby, whose replacements cost the plant
  nothing.
- **Exact long-run values for block replacement** (#92). A `RepairableRBD`
  with components under block replacement now has an exact
  `mean_availability`, `system_failure_frequency`, MUT, MDT, MTBF,
  `expected_cost_rate`, `total_cost`, importance measures and
  `allocate_redundancy`, which used to raise `NotImplementedError`. A
  component's renewals are the block times at which it is up; between two of
  them it is an alternating renewal process of lives and repairs, and a
  repair can run over a block time. The renewal equations are solved on a
  grid, to about one part in a million. Components replaced at the same
  block times go down together, so the system's values average over the
  block interval (over the time the schedules take to repeat together, with
  different intervals) instead of combining each component's own average: a
  pair of pumps in parallel, both replaced at the same block times, is down
  for every replacement, which the per-component average misses entirely.
  The exact values need a surpyval parametric lifetime with a density and
  repairs that always end; the simulation covers the rest.
- **Non-parametric node models can be saved** (#85): Kaplan–Meier,
  Nelson–Aalen and the other surpyval non-parametric fits, which used to
  raise `NotImplementedError`.
- An `upstream` workflow runs the tests against surpyval's development
  branch on pull requests, on pushes to dev and master, and daily, so a
  surpyval change that breaks RePyability shows before surpyval releases it.

### Changed

- A simulated `StandbyModel` or `LoadSharingModel` (a Kaplan–Meier fit to
  simulated lifetimes) answers `sf` and `ff` in the shape of the query, a
  float for a single time, as the closed forms do. It gave a 1-element array
  on surpyval 0.20 and a float on surpyval's next release, which returns
  every model's values in the shape of the query (surpyval#381); now it
  gives the same on both, and a 2-D query keeps its shape.
- **Node models are saved in surpyval's own format** (#85):
  `{"kind": "surpyval", "model": model.to_dict()}`, loaded with
  `surpyval.from_dict`, instead of RePyability's name-and-parameters format.
  Everything surpyval keeps round-trips, including a fit's covariance, so
  parameter uncertainty can still be propagated after loading. Files saved
  by earlier versions still load, but files saved by 0.10.0 do not load in
  earlier versions.
- The simulated numbers of imperfect repair in the maintenance guide and the
  `Repairable` examples are quoted as approximate: surpyval's next release
  simulates recurrent events differently, so the same seed gives slightly
  different estimates.

### Fixed

- **Works with surpyval's next release** (#106). surpyval's development
  branch makes `mean()` infinite when some units never fail (`p < 1`),
  refuses infinite observations, and fixes a Cox model's survival before its
  first event. RePyability relied on the old behaviour in three places,
  which now work on surpyval 0.20 and on its next release alike:
  - a cold standby (and a `RepeatedStandbyNode`) of units that may never fail
    gave `nan`: its grid is now sized by the mean lifetime of the units
    that fail;
  - a warm standby, or a simulated k-out-of-n standby, of such units raised
    `ValueError`: the arrangements that never fail are now right-censored in
    the Kaplan-Meier fit;
  - a `RegressionNode`'s `mean()` and `random()` on a Cox model returned a
    number instead of raising as documented: a semiparametric model is now
    recognised by its type, not by the shape of its curve.
- `NonRepairable.find_optimal_replacement()` returns `inf` at once for a
  model some of whose units never fail, instead of reaching it by a search
  that started from `log(mean())`.
- A `RegressionNode` with a proportional-odds model and a covariate
  `schedule` follows surpyval: refused where surpyval cannot evaluate it
  (0.20), and surpyval's survival along the path where it can.

## [0.9.0] - 2026-09-28

The **Design and Maintenance** milestone. Choose redundancy and component
reliability for the most reliability under several resources, or the least
cost (`allocate_redundancy`, `redundancy_front`, reliability-redundancy
allocation), and a repairable system's redundancy for the lowest total cost
of ownership. Price and simulate scheduled preventive maintenance and the
proof tests that find hidden failures. Analyse fault trees, carry the
uncertainty in fitted component models to the system reliability, and
simulate to a tolerance, in antithetic pairs, in parallel, or two designs
with common random numbers. The exact engine reduces series-parallel parts
of a diagram to closed-form modules, so large diagrams stay fast, and the
documentation is rewritten, tested, and joined by a nine-lesson Learn
course.

Behaviour changes: `criticality_importance` defaults to the failure-oriented
form (`kind="success"` gives the old values); `simple_allocation` finds the
smallest change in the node log-odds; a repeated node no longer changes a
diagram's logic, which changes results wherever joining its appearances
added paths; and limited-failure-population and zero-inflated models are
handled throughout (see Fixed).

### Added
- **Monte-Carlo precision and speed (closes #35).** The simulations of both
  kinds of RBD can now run to a tolerance, reduce their variance and run in
  parallel, and two designs can be compared with common random numbers.
  - *Simulating to a tolerance.* `RepairableRBD.availability` and `cost`,
    and `NonRepairableRBD.mean`, `mean_time_to_failure` and
    `mean_time_to_failure_interval`, take `tolerance` and `confidence`:
    after the first `N` (`mc_samples`), and each further batch of that
    size, the run stops once the half-width of the mean's confidence
    interval (the mean availability over the window, the mean cost, or the
    MTTF) is at most the tolerance, or at `max_N` (`max_samples`, by default
    100 times the first batch) with a `RuntimeWarning`. Without `n_jobs`, a
    run that stops after `n` gives exactly the result of a run of `n`.
  - *Antithetic pairs* (`antithetic=True`, on the same methods and
    `NonRepairableRBD.random`): the second of each pair uses `1 - u` for
    every uniform `u` of the first. In a `RepairableRBD` each component
    draws from a stream of its own, so its `k`-th draw is paired whatever
    the order of the events. Intervals are worked out from the pairs' means.
    On the examples, pairing cuts the standard error of an MTTF by a quarter
    and of a window's availability and cost by a fifth to a third.
  - *Parallel runs* (`n_jobs`, -1 for one process per CPU): the simulations
    run in blocks (250 availability simulations, 10 000 lifetimes), seeded
    in turn from one `SeedSequence`, so the results depend on the seed and
    not on the number of processes.
  - *Common random numbers.* `RepairableRBD.compare(other, t_simulation,
    ...)` (availability or cost) and `NonRepairableRBD.compare(other, ...)`
    (MTTF) simulate both designs with each component drawing the same
    numbers in both (by name, and by place in nested RBDs), and return a
    `ConfidenceInterval` of the difference: seven times smaller a standard
    error than two separate runs when two plants differ only in their pumps'
    repair times.
  - `AvailabilityResult` gains `uptimes` (each simulation's up time),
    `antithetic` and `mean_availability_interval(confidence)`, the interval
    of the mean availability over the window; `CostResult` gains
    `antithetic`.

  Tests (66): runs to a tolerance against runs of their size, the
  non-convergence warning, antithetic pairs sample by sample (each
  component's draws add to one) and against exact values (the transient
  availability of exponential components, averaged over the window, a
  window's expected cost, and MTTFs as integrals of the reliability),
  parallel results across numbers of processes, comparisons against the
  exact differences and sample-path dominance (a spare pump never leaves the
  system up for less time, in any simulation), and validation. Mutation
  testing catches all 32 mutations. Docs: a Simulation precision and speed
  guide page, a Lesson 6 section with an exercise, concepts, glossary and
  overview pages.
- **Parameter (epistemic) uncertainty (`NonRepairableRBD.sf_uncertainty`,
  closes #43).** A node's model is estimated from data, so its parameters
  are uncertain; `sf_uncertainty(x, uncertainty, n_draws, seed)` carries
  that to the system reliability. Each draw gives every uncertain node a
  plausible model and the system is computed exactly, all draws at once by
  the vectorised exact engine; an `UncertaintyResult` holds the draws, the
  nominal value, and their mean, median, spread, percentiles and
  equal-tailed intervals, per time for an array of times. RePyability fits
  nothing: a node's uncertainty is `"fit"` (its parameters drawn from the
  normal approximation of its surpyval maximum-likelihood fit, `hess_inv`,
  on the log or logit scale so that every draw is valid, keeping any
  offset, zero-inflation or LFP parameter), distributions over named
  parameters (anything with `qf` or `ppf`), or a list of models (e.g.
  bootstrap refits or posterior draws made in surpyval). A tuple of nodes
  (units of one population) shares one draw; drawing them independently
  would understate the uncertainty. Tests check the draws against their
  known distributions (the log-normal rate of an exponential fit, uniform
  and normal priors, a beta prior on a fixed probability, surpyval's own
  confidence bounds), every draw against the diagram rebuilt with the drawn
  models, shared against independent draws, reproducibility and
  validation; mutation testing catches all 14 mutations. Docs: a guide
  section, a Lesson 2 section on aleatory and epistemic uncertainty with an
  exercise, concepts and glossary.
- **Fault tree analysis (`FaultTree`, closes #39).** Static fault trees:
  OR, AND and VOTE (k-out-of-n) gates over basic events, each a probability
  or a lifetime model, with events and gates that feed several gates
  (repeated events). The tree is evaluated exactly by the diagrams' engine:
  every gate below which nothing is shared is a closed-form module, and what
  the repeated events tie together is solved by the Shannon decomposition,
  with no rare-event or min-cut approximation. `top_event_probability(t)`,
  `minimal_cut_sets()`, `ranked_cut_sets(t)`, `minimal_path_sets()`,
  `occurs(events)`, and the Birnbaum, criticality, Fussell–Vesely, RAW and
  RRW importance measures (the diagrams' definitions). `FaultTree.from_rbd`
  turns a `NonRepairableRBD` into the tree of its failure (series blocks OR
  gates, parallel blocks AND gates, k-out-of-n blocks VOTE gates, a bridge an
  OR over its cut sets; perfect junctions drop out), and `to_rbd` turns any
  tree into a diagram with the same logic (repeated events as repeated
  nodes, votes through perfect junctions). Trees are saved as JSON. Tests
  check 150 random trees with repeated events and shared gates against the
  enumerated definition (probability, cut and path sets, every state, every
  importance measure), conversion both ways (every random tree, random
  diagrams, a bridge round trip), validation and saving; mutation testing
  catches all 21 mutations of the logic. Docs: a Fault trees guide page, a
  Lesson 3 section with worked examples and an exercise, concepts and
  glossary.
- **Acquisition cost, total cost of ownership, and the redundancy that
  minimises it (`RepairableRBD`, closes #71).** A component spec's new
  `"acquisition_cost"` is the one-off price of the unit: `acquisition_cost`
  sums them, and `total_cost(horizon)` gives the undiscounted cost of owning
  the system, `acquisition_cost + expected_cost_rate() * horizon`. Buying is
  not a running cost, so it stays out of `has_costs`, `expected_cost_rate`
  and the simulated samples, and `CostResult` reports it separately, as
  `acquisition_cost`. `allocate_redundancy(horizon)` chooses how many
  identical, independently repaired, active copies of each component (by
  default, each with an acquisition cost) give the lowest total cost over
  the horizon, optionally with a `min_availability`: each copy costs its
  price plus its running cost over the horizon and saves system downtime
  cost, and every design is scored exactly (`n` copies down `(1 - A) ** n`
  of the time, inspected components' copies tested together), so the result
  is `total_cost`, `expected_cost_rate` and `mean_availability` of the
  design drawn out. The total is not monotone in the copies; the exact
  search is bounded because the `k+1`-th copy of a component of
  unavailability `U` saves at most `H * downtime_cost_rate * U**k * (1 - U)`,
  and a design no worse than the greedy one spends no more on copies than
  its total. Components in series with the rest (and without hidden
  failures) are allocated by #40's dynamic program, for any number of them;
  other structures by branch and bound. The result is a typed
  `TotalCostAllocation`. Tests check a hand calculation (one pump against
  two, and the break-even horizon), the exact search against every design on
  random priced bridges (with and without a minimum availability), the
  dynamic program against the branch and bound, every scored design against
  the RBD with the copies drawn out (mixing preventive maintenance and
  inspection), and the chosen design's simulated running cost against its
  closed-form rate; mutation testing confirms each bound and rule is needed.
- **Hidden failures and periodic inspection in `RepairableRBD` (closes
  #70).** A component spec's new `"inspection"` key (`interval`, and
  optional `duration` and `cost`) makes its failures *hidden*: a failure
  takes the component down, but nobody knows until an inspection (a proof
  test) at a multiple of the interval finds it, and only then does its
  repair start. A test that takes time takes a working component off-line
  (a planned outage, during which it does not age); a failure found is
  repaired once the test is done, and its repair and replace costs are
  charged then; an inspection due during a repair is skipped. Hidden time
  counts as downtime in every simulated output, and `CostResult.by_category`
  gains `"inspection"`. The exact long-run methods cover hidden failures
  with a constant failure rate, instant tests and instant repair: a
  component is up `(1 - e^(-λτ)) / (λτ)` of the time, and because
  components inspected at the same times go down together, the system's
  availability, failure frequency, MUT/MDT, cost rate and importance
  measures are averaged over one period of the inspection schedules (the
  least common multiple of the intervals), by quadrature exact to rounding.
  So `mean_unavailability` gives a safety function's PFDavg: `≈ λτ/2` for
  one channel and `(1/τ)∫(1 - e^(-λt))² dt ≈ (λτ)²/3` for 1oo2 tested
  together, not the product of the channels' averages. Other cases raise
  `NotImplementedError` and are simulated. Tests check every event on
  deterministic lifetimes, the exact values against the issue's closed
  forms (one channel, 1oo2, 2oo3, mixed intervals, the cost trade-off
  `c_i/τ + c_d·U(τ)` and its optimum near `√(2c_i/(λc_d))`) and the
  simulation against them; an inspected system joins the fixtures that
  prove batched and one-at-a-time draws identical. Inspection schedules
  are saved with the RBD.
- **Redundancy allocation (`NonRepairableRBD.allocate_redundancy`, closes
  #40).** Solves the Redundancy Allocation Problem: given a per-copy cost for
  the nodes that may be duplicated, choose how many identical, independent,
  active copies of each to fit, either to **maximise system reliability
  within a budget** or to **minimise cost while meeting a reliability
  target**. `n` copies of a node with reliability `p` are scored as
  `1 - (1 - p) ** n` inside the exact system computation, so any RBD
  structure works, not only series-of-subsystems. `method="exact"` (the
  default) returns a proven optimum — for a budget it only scores designs
  that cannot afford another copy, since adding a copy never lowers a
  coherent system's reliability — and stops with guidance if a problem is too
  large to search; `method="greedy"` (best log-reliability gain per unit
  cost) is fast at any size but not guaranteed optimal. `max_units` caps
  copies per node, the "cost" can be any additive resource (money, weight,
  volume), and the result is a typed `RedundancyAllocation` (`units`,
  `reliability`, `cost`, `method`). Tests check both forms against an
  independent brute force on a (non-series-parallel) bridge network, and the
  `1 - (1 - p) ** n` model against an RBD with the copies drawn out
  explicitly. RBDs with CCF groups are not yet supported.
- **Redundancy allocation with several resources, and by dynamic programming
  (closes #76).** What one copy of each node uses may now be a dict of
  resources (e.g. `{"cost": 4000, "weight": 30}`) with `budget` a dict of
  limits on any of them — the multi-constraint problem of Fyffe, Hines & Lee
  (1968) — and a `target` may be combined with a `budget` (the cheapest design
  that meets the target within the limits). `minimise` names the resource a
  target minimises, and the result's new `resources` field totals every
  resource (`cost` is the total of the minimised one). When every costed node
  is in series with the rest of the system, `method="exact"` now solves the
  problem by a dominance-based dynamic program over the nodes (Kettelle-style,
  with any number of resources), so a series of many subsystems — fourteen
  with two limits, far beyond the exhaustive search — is solved exactly in a
  fraction of a second; other structures keep the exhaustive search. The
  greedy heuristic measures a copy by its total share of the limits when there
  are several. Tests check the dynamic program's final front against every
  design, and each form against an independent brute force with one, two and
  three resources, on series systems and on a bridge network.
- **Redundancy allocation with a choice of component types (closes #77).** A
  node in `allocate_redundancy`'s `costs` may be given a list of
  `ComponentOption(name, reliability, cost)` — candidate component types, each
  with its own reliability (a model evaluated at the mission time, or a fixed
  probability) and cost (a number or a dict of resources). Its copies are then
  any mixture of types (`mixing=True`, the default; Coit & Smith, 1996) or all
  of one type (`mixing=False`; Fyffe, Hines & Lee, 1968), `max_units` caps
  them all together, and the result's new `mix` field gives the number of each
  type per node. Both exact methods now work on each node's list of designs,
  less those another design of the node beats (no more of any resource and at
  least as reliable), and the dynamic program is vectorised; the greedy
  heuristic can also change the type of a copy. The exact search returns the
  best published reliabilities of the classic 14-subsystem benchmark with
  mixing (0.986811, 0.986416, 0.985922 and 0.954565 at weight limits 191, 190,
  189 and 159), in about two seconds each; tests also check both forms, with
  and without mixing, against an independent brute force on series systems and
  on a bridge network.
- **Redundancy allocation with k-out-of-n nodes and standby spares (closes
  #78).** `allocate_redundancy` gains `required` (how many of a node's copies
  must work; Coit & Liu, 2000), `strategy` (`"active"`, the default; `"cold"`
  standby, where spares wait unpowered and are switched in as units fail —
  Coit, 2001; or `"choose"`, letting the optimiser pick for each node — Coit,
  2003) and `switching_probability` (for cold standby), each for every node or
  per node. Active k-out-of-n nodes are exact (binomial tails, or their
  mixed-type generalisation); cold-standby nodes are `StandbyModel`s of their
  copies (exact for identical Exponential units, numerical convolution for one
  unit required, seeded simulation otherwise). The result's new `strategy`
  field gives each node's strategy, and the documented "active copies only"
  limit is gone. Tests check the node reliabilities against binomial tails and
  Erlang and Poisson sums, and the allocations — including a choice that keeps
  some nodes active and gives others cold spares under imperfect switching —
  against an independent brute force.
- **The cost-reliability trade-off (`NonRepairableRBD.redundancy_front`,
  closes #80).** Returns every design that no other beats by using no more of
  every resource while being at least as reliable (the Pareto front of
  multi-objective redundancy allocation; Taboada et al., 2007), as a list of
  `RedundancyAllocation` by increasing cost, taking the same arguments as
  `allocate_redundancy` except `target`. Exact: from the dynamic program when
  the costed nodes are in series, by evaluating every design within the budget
  otherwise (`redundancy_allocation.exact_front`). Tests check it against the
  non-dominated set of every allocation, with one and two resources and with
  types and strategies, on series systems and bridge networks, and every point
  against `allocate_redundancy` in both forms.
- **Reliability-redundancy allocation
  (`NonRepairableRBD.allocate_reliability_redundancy`, closes #79).** Chooses
  each node's component reliability, within `bounds`, and its number of
  copies together, to maximise system reliability when what the copies use is
  a function of both (`uses[node](r, n)`, a number or a dict of resources,
  within a `budget`; Tillman, Hwang & Kuo, 1977). Any structure works. It is
  solved exactly over the copies by branch and bound — each copy vector that
  fits at the lowest reliabilities is bounded by the system reliability with
  every node at the most reliable component it could afford alone, and solved
  in decreasing order of that bound until none beats the best found — with the
  reliabilities for each vector found by SLSQP with the exact gradient (a local
  optimum; global for a series system with convex costs). The result is a new
  `ReliabilityRedundancyAllocation`. It returns the best published solutions
  of the four classic benchmarks — series (0.931682), series–parallel
  (0.99997665), bridge (0.99988964) and overspeed protection (0.99995467) —
  which the tests check, along with plain redundancy allocation when the
  reliabilities are fixed and a closed form for one node.
- **Cost of a repairable system (`expected_cost_rate`).** `RepairableRBD`
  components may now carry `repair_cost` and `replace_cost` (charged per
  corrective action) and an optional `downtime_cost` rate, alongside a
  system-level `downtime_cost_rate` for production lost while the system is
  down. `expected_cost_rate()` returns the long-run cost per unit time in
  closed form — no simulation — as
  `downtime_cost_rate·(1 − A_sys) + Σ ωᵢ·(repair + replace) + Σ (1 − Aᵢ)·downtime`,
  reusing the existing availability and failure-frequency machinery, and it
  accepts the usual `working_nodes`/`broken_nodes` conditioning. Every cost is
  optional and defaults to 0, so any subset can be priced; when nothing is
  priced `has_costs` is `False` and the method short-circuits without doing the
  work. Costs are corrective-only and undiscounted, and they persist through
  serialisation. Unknown keys in a component spec are now rejected at
  construction, so a mistyped cost key can no longer be silently priced at zero.
- **Simulated cost distribution (`RepairableRBD.cost`, closes #54).** The
  availability simulation now accumulates costs (only when some cost is
  declared): each replication yields the window's total cost, and
  `cost(t_simulation, N, seed)` — or `availability(...).cost` from the same
  replications — returns a `CostResult` with the `samples`, `mean`, `std`,
  `percentile(q)` (a P90 planning budget, which the exact mean cannot give),
  `mean_se` and `mean_interval(confidence)` (a confidence interval for the
  expected cost, to judge whether `N` was enough), a per-category breakdown
  (repair / replace / component-downtime / system-downtime) and the mean
  attributable cost per component. `result.cost_rate` converges to the exact
  `expected_cost_rate()`, and the test suite asserts that identity. With
  nothing priced, `cost()` returns `None` and no cost work is done.
- **Costs drawn from distributions.** `repair_cost` and `replace_cost` may be
  a distribution of the cost (e.g. a surpyval model fitted to past invoices)
  instead of a number: the simulation draws a fresh cost at every failure,
  and the closed form uses the mean. The draws come from their own random
  stream, so seeded runs stay reproducible and pricing never changes the
  failure/repair simulation or any availability output. A cost distribution
  must have a finite mean and no appreciable probability of a negative cost,
  and it persists through serialisation; the downtime costs stay numbers.
- **Instantly repaired components.** A `RepairableRBD` component may declare
  `"repairability": "instant"` — repaired in zero time. It still *fails*
  (failure events fire and repair/replace costs are charged) but every outage
  has zero length, so it contributes no downtime and its availability is
  exactly 1: the modelling shorthand for parts swapped much faster than the
  timescale under study, or with no repair-time data.
- **Warm and hot standby (`StandbyModel(dormancy_factor=...)`, closes #41).**
  `dormancy_factor` is the dormant-to-operating aging ratio: `0` is the
  existing cold standby (default, unchanged), values in between are **warm**
  (a dormant spare ages at that fraction of the operating rate — the
  cumulative-exposure / virtual-age model shared with `LoadSharingModel` —
  and can fail *latent*, dead before it is needed), and `1` is **hot**,
  which is exactly k-out-of-n parallel. Identical Exponential units get an
  exact hypoexponential closed form for any `dormancy_factor` (Erlang and
  the parallel order-statistic as the cold/hot endpoints); other lifetimes
  are simulated. Spares are promoted in list order; the factor persists
  through serialisation. Imperfect switching remains cold-`k=1`-only.

- **Named reliability-allocation methods.**
  `minimum_effort_allocation(target, node_probabilities)` is Albert's (1958)
  minimization-of-effort algorithm (MIL-HDBK-338B). For a series system it
  raises the least reliable nodes to one common level, the least total
  effort for any effort function meeting Albert's conditions, in closed form.
  `cost_based_allocation(target, node_probabilities, max_probabilities=None,
  feasibility=None)` is Mettas's (2000) cost-based allocation, for any
  structure: the cheapest node probabilities meeting the target, with each
  node's cost `exp((1 − f)(R − R_min)/(R_max − R))` rising from its current
  probability towards its maximum, faster for a lower feasibility `f`. It
  works on the log-odds scale from both ends of the exact engine, with exact
  gradients, so it stays exact at any size (100 nodes in series or 30 in
  parallel, say). Tests hold the first to
  a direct minimisation of two different effort functions, and the second to
  a direct minimisation of Mettas's problem and to the optimality conditions.
  The design guide now maps each allocation helper to its named method:
  `equal_allocation` is equal apportionment, `improvement_allocation`
  ARINC-style proportional apportionment, and `simple_allocation`, which is
  not a named method, the smallest change in the node log-odds (see below).
- **Failure-oriented criticality importance (closes #72).**
  `criticality_importance` on `NonRepairableRBD` and `RepairableRBD`, and
  `NonRepairableRBD.importances_given_state`, take `kind="failure"` (the
  default) or `kind="success"`. The failure-oriented form (Rausand & Høyland),
  `I_B(i) · (1 − p_i) / (1 − P_sys)`, is the probability that node *i* has
  failed and is critical given that the system has failed: its share of the
  system failures, or of the downtime at long-run availabilities. It is
  computed from the node unreliabilities through the minimal cut sets, so it
  keeps its precision for a highly reliable system where `1 − P_sys` would
  cancel. Either form is `nan` (without a warning) where it is undefined: a
  system that cannot fail, or cannot work. Tests check both forms against a
  brute-force enumeration of a bridge network (non-repairable and
  repairable), and the failure form against exact rational arithmetic on a
  bridge that fails with probability ~1e-12.

- **Scheduled preventive maintenance in `RepairableRBD` (closes #69).** A
  component's dict takes `"preventive": {"interval": T, "policy": "age" |
  "block", "duration": model | "instant", "cost": c_p}`. Under age
  replacement the unit is replaced `T` after it was last put into service as
  new (a failure restarts the clock); under block replacement at `T, 2T, …`
  whatever its age (skipped while it is down). A replacement renews the unit,
  so the failure it was heading for never happens; with a duration the unit
  is down meanwhile, a planned outage, which counts as downtime in every
  availability output but not as a failure (the result's new
  `system_planned_outages` counts them); `"instant"` renews it in place.
  `CostResult.by_category` gains `"preventive"`. The exact long-run methods
  (`expected_cost_rate`, `mean_availability`, `node_availability`, the
  frequencies, MUT/MDT and the importance measures) price an age-replaced
  component through its renewal-reward cycle; block replacement has no exact
  long-run values, so they raise `NotImplementedError` for it and the
  simulation prices it. Nested RBDs report their planned outages to their
  parent. Tests list the events of deterministic lifetimes by hand, hold
  the exact cost rate of age replacement to `NonRepairable.cost_rate(T)`
  and a long simulation to every exact value, check block replacement of an
  exponential unit against `λ·c_u + c_p/T`, that an infinite interval gives
  results identical to no maintenance, and that the batched and one-draw
  simulations still agree. `NonRepairable.avg_replacement_time` now also
  integrates models whose `sf` returns an array for a scalar age (such as
  `ExactEventTime`).

### Changed
- **Series–parallel (modular) reduction before exact evaluation, so large
  redundant diagrams stay fast (closes #83).** The exact engine used to work
  from every minimal path set, which multiply with redundancy: `n`
  duplicated stages in series have `2 ** n`. On construction the diagram is
  now reduced to modules, each with a closed form, until nothing more
  reduces: series chains, parallel groups (nodes sharing their predecessors,
  successors and `k`), k-out-of-n groups (all the inputs of a voting node,
  when they share their own inputs) and nodes that a direct edge bypasses
  (irrelevant, so left out). Only what is left, the part that is not
  series-parallel (a bridge, a cross-tie), is evaluated from its minimal
  path sets by the Shannon decomposition, over modules and nodes, and a
  series-parallel diagram reduces to a single module and never needs its
  path sets. Fourteen duplicated Weibull stages in series (16,384 path sets)
  took 19 s to build, 11 s for the first `sf` over 400 times and 2 s for
  the six importance measures at one time; each now takes a few
  milliseconds, the six measures over all 400 times about 0.03 s, and
  thirty stages (over 10^9 path sets) evaluate exactly just as fast.
  Everything built on the engine benefits: `sf`/`ff`, the repairable
  closed forms, every importance measure (still per original component),
  redundancy and reliability allocation, `random`/`mean` (a module's
  lifetime is the min, max or k-th longest of its members'), and
  `get_min_cut_sets`, now built from the modules. The structure function
  that simulations evaluate at every event is compiled to straight-line
  Python, about twice as fast on small diagrams too (a pumps-and-valve
  availability simulation runs 15% faster). Every probability is computed
  with its complement as sums of products, so both keep their full relative
  precision; `method="c"` now computes the unreliability by the same
  decomposition rather than over the minimal cut sets. `get_min_path_sets`
  expands the modules on first use instead of searching on construction, so
  a long chain in series no longer reaches Python's recursion limit.
  Diagrams with nothing to reduce (a bridge) are evaluated as before, and
  structures that are not valid RBDs are not reduced. Results match the
  unreduced engine to rounding: tests compare them with enumeration of every
  state on 600 random diagrams (bridges, k-out-of-n nodes, bypasses, direct
  edges), with the unreduced engine on nested series, parallel,
  k-out-of-n and bridge compositions and through every public method, and
  mutation testing confirms each reduction rule's conditions are needed.
- **`criticality_importance` now defaults to the failure-oriented form
  (#72).** The success-oriented form it returned, `I_B(i) · p_i / P_sys`, is
  exactly 1 for every node in series with the rest of the system, however
  unreliable, so it could not rank the nodes in series. Pass
  `kind="success"` for the old values; the `"criticality"` of
  `importances_given_state` follows the same default.
- **`simple_allocation` now finds the smallest change in the node log-odds.**
  It used to minimise the squared shortfall from the target with BFGS,
  starting every node at 0.5, and return wherever the optimiser stopped. On
  asymmetric systems other optimisers met the target with quite different
  allocations; a target out of reach (a node with weight 0 stays at 0.5) came
  back as the closest miss, without an error; and on large systems the search
  could not move at all: 30 nodes in parallel at 0.5 are within 1e-9 of
  certain success, so a target of 0.5 returned every node at 0.5. It now
  minimises the weighted change in log-odds, `sum(s_i ** 2 / w_i)`, subject
  to meeting the target: a well-defined answer, in which nodes that matter
  more and more heavily weighted nodes move further, exact at any size (it
  is solved with `trust-constr` on the log-odds scale from both ends of the
  exact engine, and tests hold it to its optimality conditions and to a
  direct minimisation). A node's weight now scales its change directly: at
  equal sensitivity, twice the weight moves it twice as far. Symmetric
  allocations are unchanged; others differ (the docstring's example moves
  from a, b = 0.911 and c = 0.998 to 0.940 and 0.994). An unreachable target
  raises `ValueError` with the reachable range, a negative weight raises
  `ValueError`, and `res.x` now holds the nodes' log-odds.
- Require **surpyval >= 0.20**, and the requirement is now **uncapped** (was
  `>=0.16,<0.17`). 0.20 adds a first-class `Hypoexponential` distribution, so
  RePyability's private `_HypoexponentialSurvival` (the closed-form group
  lifetime behind identical-Exponential `LoadSharingModel` and warm/hot
  `StandbyModel`) is deleted in favour of it — the same maths, now with
  `random`, `qf`, `var` and serialisation through `surpyval.from_dict` for
  free, per the rule that univariate distributions live in surpyval. Where
  the stage rates are not distinct (surpyval rejects them; the old private
  class silently produced nonsense there) both nodes now fall back to
  simulation. Verified against surpyval 0.19.0 and 0.20.0: the whole test
  suite, the type checks and the strict docs build pass unchanged — no
  RePyability API depended on anything that moved, and the `sf_tvc` /
  `StepSchedule` time-varying-load path is unaffected. RePyability consumes
  a small, stable surface of surpyval, and the one-minor-wide caps used
  until now meant every surpyval minor release made `pip` refuse to
  co-install the two packages until a RePyability release followed; new
  surpyval minors are now picked up without one.
- Python **3.13** is now supported and tested in CI (classifiers and test
  matrix; surpyval declares 3.11–3.13, so 3.14 waits on upstream).
- Maintenance: CI actions moved off the deprecated Node 20 runtime
  (`actions/checkout@v5`, `actions/setup-python@v6`); the docs stack is held
  on MkDocs 1.x / mkdocs-material 9.x (MkDocs 2.0 removes the plugin system
  with no migration path); black's `target-version` is pinned to the minimum
  supported Python so formatting no longer depends on the interpreter it
  runs under.
- **Performance, with identical results.** The simulations used to draw one
  surpyval sample per call (tens of microseconds of overhead each) inside
  Python loops. For plain parametric models a surpyval draw is `qf(u)` of one
  uniform from numpy's global RNG, so the samplers now take the *same*
  uniforms in one block, in the order the old loops consumed them, and apply
  `qf` to the block. Per-sample loops that do deterministic work run for all
  samples at once, the exact engine records its Shannon decomposition once per
  RBD and replays it, and the repairable simulation's event queue drops
  `queue.PriorityQueue`'s thread locking (it is the same heap). Composite
  nodes -- standby, repeated, repeated-standby, load-sharing, regression and
  nested-RBD nodes -- describe how their `random(1)` consumes the RNG, so an
  RBD containing them is batched the same way, and a `RepairableRBD` nested
  in another draws its components' failure and repair times from the outer
  simulation's block of uniforms too. Minimal cut sets are read off
  the exact engine's decomposition (a node's cut sets either spare its pivot
  component or contain it with a cut set of the failed branch) instead of
  Berge's algorithm, whose intermediate families could grow far beyond the
  answer, and they are computed once per RBD; the decomposition also runs on
  an explicit stack, so `sf()` and cut sets now work on wide systems of more
  than about a thousand components (1 100 units in parallel, say), where they
  used to hit Python's recursion limit. (Finding the path sets is still
  recursive, so a single chain of about a thousand nodes in series still
  exceeds the limit when the RBD is built.) Seeded results are unchanged,
  and unseeded runs leave the global RNG in the same state. Models whose
  sampling cannot be reproduced exactly this way (fixed-probability,
  limited-failure-population or zero-inflated models) keep their original
  code path. Measured at default settings:

  | Workload | Before | After |
  |---|---|---|
  | `NonRepairableRBD.mean()`, 5-node bridge (100k samples) | 26.4 s | 24 ms |
  | `NonRepairableRBD.mean()`, 12-node system | 66.2 s | 125 ms |
  | `mean()`, RBD with a standby / repeated / nested-RBD node | 18–32 s | 16–38 ms |
  | `RepairableRBD.availability(t=1000, N=300)`, 4 components | 1.81 s | 0.16 s |
  | `RepairableRBD.availability(t=1000, N=200)`, with nested `RepairableRBD`s | 0.92–2.4 s | 97–175 ms |
  | `StandbyModel` cold, k=2 of 4 Weibull units (build) | 1.81 s | 6 ms |
  | `StandbyModel` warm, 4 Weibull units (build) | 0.52 s | 13 ms |
  | `LoadSharingModel`, 3 Weibull-AFT units (build) | 0.29 s | 7 ms |
  | Six importance measures, 12-node system | 126 ms | 20 ms |
  | `get_min_cut_sets()`, 6 stages of 3 in parallel (729 path sets) | 6.8 s | 52 ms |
  | `fussell_vesely()`, same system | 6.9 s | 140 ms |

  The one trade-off is flat systems, whose cut sets Berge found almost
  instantly: a first `get_min_cut_sets()` on 500 components in plain series
  or parallel now takes tens of milliseconds instead of a few (later calls
  are cached).

  `test_performance_equivalence.py` holds each fast path to the code it
  replaced (kept as the fallback, or for the exact engine and the cut sets a
  verbatim copy of the original algorithm): same samples, same simulation
  outputs, same final RNG state, exactly the same exact-engine probabilities,
  and the same minimal cut sets.

### Deprecated
- The `options` argument of `NonRepairable.find_optimal_replacement()` was
  never used. Passing it now issues a `DeprecationWarning`; it will be
  removed in a future release.

### Fixed
- **Limited-failure-population and zero-inflated node models.** A surpyval
  model with `p < 1` (a fraction `1 - p` of units never fail) or `f0 > 0` (a
  fraction dead on arrival) was mishandled in several places:
  - every simulation crashed on a limited-failure-population model
    (`NonRepairableRBD.random`/`mean`, `RepairableRBD.availability`/`cost`,
    and the standby, repeated and load-sharing nodes' own draws), because
    surpyval's `random` returns survival data for it, not lifetimes. Its
    lifetimes (and a zero-inflated model's) are now drawn by its quantile
    function, one uniform each: infinite for a unit that never fails, 0 for
    one dead on arrival. They are drawn in blocks like any parametric
    model's, so they also support antithetic pairs and `compare`;
  - `NonRepairable.mean_availability` and `failure_frequency`, and through
    them `RepairableRBD`'s long-run values, used surpyval's *defective*
    mean (0.9 of the failing units' mean, for `p = 0.9`) as the MTTF: a
    unit that may never fail got an availability of 0.988 instead of 1 (it
    ends up with a replacement that never fails) and a failure frequency of
    0.012 instead of 0. With replacements that may never finish too, the
    availability is now the probability of ending up for good;
  - `node_mttf` reported the defective mean (79.8 for a Weibull(100, 2)
    with `p = 0.9`) instead of an infinite MTTF;
  - a cold-standby arrangement of such units (`StandbyModel`,
    `RepeatedStandbyNode`) had `sf = 1.0` everywhere: the numerical
    convolution's grid search never ended, as the survival never falls
    below `1 - p`. The convolution now carries each unit's mass at 0 and at
    infinity. Identical exponential units with an offset, `p` or `f0` no
    longer take the plain exponentials' closed form either (whose rate,
    `1 / mean`, was wrong for them);
  - warm standby of such units produced NaN lifetimes (`inf - inf`);
  - saving a diagram dropped the offset, `p` and `f0` (the model reloaded as
    a plain one), and parameter sensitivity rebuilt the model without them.

  Seeded simulations of zero-inflated models draw different (equally
  valid) numbers than before. Tests (37) hold the draws to the fractions
  that never fail or are dead on arrival, cold-standby sums of such
  exponentials to their closed forms (with imperfect switching too), the
  never-failing probabilities of warm, k-out-of-n and repeated nodes, a
  repaired unit's geometric number of failures and its absorption
  probabilities, and saving and sensitivity to the models themselves.
- **A repeated node could change a diagram's logic.** `NonRepairableRBD`
  joined a repeated node (one component drawn in several places) into the
  node it repeats, redirecting its edges. That can add paths the diagram does
  not have: with `X` drawn before `A` and again after `Y` on the way to `B`,
  the joined node gave the path `{X, B}`, leaving `Y` out, and a reliability
  of 0.891 instead of 0.8829, silently. Joining could also create a loop and
  reject a valid diagram, or drop a repeated voting node's own `k`. A repeated
  node now stays where it is drawn, and every calculation treats its
  appearances as the one component: the exact engine keeps them out of the
  closed-form modules and solves them together in the core, and the
  structure function, path and cut sets, importance measures and simulated
  lifetimes follow. Diagrams whose repeats joining left unchanged give the
  same results; seeded simulations of diagrams with repeated nodes may draw
  in a different order. Tests check 200 random diagrams with repeated nodes
  against the enumerated structure function (probability, path and cut
  sets, every state, Birnbaum importance, irrelevant components) and the
  simulated lifetimes against the exact reliability; mutation testing
  confirms each part of the fix is needed.
- **A deserialised `ExactEventTime` can be saved again.** Its parameter
  came back as `[[T]]`, so saving an RBD read from a file failed on it.
- **`find_optimal_replacement` returned a spurious finite age (closes #68).**
  For a lifetime without wear-out that the quick check does not recognise — a
  Weibull of shape 1 or less with an offset, zero-inflation or a limited
  failure population, or a Gamma with shape below 1 — the search ran along a
  cost rate that only falls towards the run-to-failure rate, and returned
  wherever it stopped (745,244 hours for a unit with a mean life of 2,001).
  The best age found must now beat running to failure, or `inf` is returned.
  Running to failure costs nothing in the long run when some units never fail
  (a limited failure population), and `optimal_replacement_policy` now reports
  that rate as 0 rather than `cu` over the failing units' mean life. With an
  offset, replacing at the offset itself — the end of the failure-free period,
  where the cost rate `cp / t` is lowest — is also considered; the search used
  to stop short of it (986 against 1000 in the test). surpyval's spurious
  `RuntimeWarning` when evaluating an offset model below its offset is
  silenced in the cycle-length integral.
- **Nested `RepairableRBD` simulations put the nested RBD's state changes at
  the wrong times.** A nested RBD's `next_event()` returns the time *of* its
  next state change, but the outer simulation added it to the current time as
  if it were the time *to* it (as a component's is). Every nested failure and
  restoration after the first therefore landed late, by more the longer the
  run, so `availability()` and `cost()` of any RBD containing a nested
  `RepairableRBD` were wrong: a single unit with MTTF 10 and MTTR 1, nested,
  simulated at 0.51 availability instead of 0.91. The outer simulation now
  takes a nested RBD's times as they are, and a nested RBD simulates exactly
  as it does on its own. The exact methods (`mean_availability()` and the
  failure-frequency family) were not affected; seeded simulations of RBDs
  without nested `RepairableRBD`s are unchanged.
- **A `NonRepairable` object given for several nodes shared one simulation
  state.** The object records whether it fails or is repaired next, so when
  the same object was given for two nodes of a `RepairableRBD` (or for a node
  and a node of a nested RBD, or nodes of two nested RBDs), one node's failure
  could be followed by another failure instead of a repair, and the simulated
  availability and costs were wrong. Each node now gets its own copy of the
  object, so one object can stand for several identical parts: it simulates
  exactly as separate objects would. (`rbd.components[node]` is that copy.
  Models given as `{"reliability": ..., "repairability": ...}` dicts always
  made a new object per node and are unchanged.)
- **`random()` hung on a diagram with an edge straight from the input to the
  output node.** Such a system never fails. The batched sampler returned
  `inf` for it, but the one-at-a-time sampler (used when a node's model
  cannot be sampled in blocks, e.g. a zero-inflated one) kept waiting for a
  system failure after every node had failed, so `random()`, `mean()` and the
  MTTF methods never returned. It now returns `inf` too.
- **`NonRepairable` failed with a `StandbyModel` lifetime.** A closed-form
  standby arrangement (identical Exponential units, or cold standby with
  `k = 1`) made the constructor raise `AttributeError`, and for any
  `StandbyModel` the cost methods (`avg_replacement_time`, `cost_rate`,
  `find_optimal_replacement`, `optimal_replacement_policy`) raised
  `AttributeError` too. Every form (closed form, convolution or simulation)
  now works through the arrangement's survival function. The cycle length is
  integrated by the trapezoidal rule on a fine grid (a simulated
  arrangement's survival is a step function), and the optimal age is found
  on a grid and refined; an arrangement that may never fail is never
  replaced (`inf`).
- **An `input_node` or `output_node` that is not the diagram's source or
  sink was accepted.** Naming, say, a node in the middle of a series chain
  silently analysed a different system (the nodes before it dropped out).
  Both RBD classes now raise `ValueError` unless the named node has no
  incoming (input) or no outgoing (output) edges.
- **`improvement_allocation` could return invalid probabilities or miss its
  target silently.** A target below the current system probability pushed
  node probabilities below 0, and a target the free nodes could not reach
  (because `fixed` nodes cap the system) returned the closest miss with no
  error. The failure probabilities are now capped at 1, so a lower target
  gives the lowest valid probabilities that meet it; the common factor is
  found by a bracketed root search, which meets every reachable target
  (including a target of 1, which `equal_allocation` used to meet only
  approximately); an unreachable target raises `ValueError` giving the
  reachable range; and each node probability must be a single value in
  [0, 1]. `rbd.res` still holds the common exponent in `x`.
- **Tuple node names did not survive JSON.** JSON writes a tuple as a list,
  and loading used the list as the node name, which is not hashable, so
  `from_json(to_json())` failed for an RBD with tuple node names. Loading
  now turns lists in node names (edges, models, `k`, repeated nodes,
  common-cause groups, input and output nodes) back into tuples.
- **The simulated overhaul search returned its horizon as a false optimum
  for near-minimal repair.** For a `Repairable` with imperfect repair and `q`
  close to 1, the unit's virtual age reaches ages where the baseline
  survival underflows; surpyval then ends those simulated histories early,
  the estimated `E[N(t)]` stops growing, and the cost rate appeared to keep
  falling to the end of the search. A Weibull(100, 2) with minimal repair
  and costs 10 and 50 returned 1329 (the default horizon) instead of the
  closed-form 224. When the simulation is cut short, the search now halves
  its horizon until it is not, down to no less than the age at which the
  baseline survival is 1e-10, and that example finds 219 (seed 0, the
  default 1000 simulations). The warnings of
  the discarded simulations are dropped, and an optimum on the horizon now
  warns that the cost rate is still falling there (and whether raising
  `max_interval` could help), where the horizon used to be returned in
  silence.
- **`NonRepairable` got the cycle length and survival of a non-parametric
  lifetime wrong.** `avg_replacement_time` integrated from the estimate's
  first time point instead of age 0 and stopped at the last time point below
  `t`, and the survival function was linearly extrapolated beyond the data,
  where it went negative. For a Kaplan-Meier fit to failures at 10, 20, 30
  and 40, the cycle length to age 25 came out as 5 instead of 17.19, and the
  search returned 21.6 with a policy cost rate of 0.63, where the optimum is
  20 at 0.2. The survival function is now linear between the estimate's time
  points, from 1 at age 0, and held at its last value beyond them (as
  surpyval's own step function is); the cycle length is its exact integral,
  and the search uses the same exact integral from age 0, so the policy's
  cost rate agrees with it.
- **Missing costs raised different errors in `NonRepairable`.** `cost_rate`
  and `find_optimal_replacement()` raised `AttributeError` and
  `optimal_replacement_policy()` `ValueError`; all three now raise
  `ValueError` ("costs not set"). `find_optimal_replacement()` still returns
  `inf` without costs when preventive replacement never pays.
- **Negative and non-finite costs were accepted.**
  `NonRepairable.set_costs_planned_and_unplanned` accepted a negative planned
  cost and NaN or infinite costs, and `Repairable.set_repair_and_overhaul_costs`
  NaN or infinite ones; both now raise `ValueError`. (`RepairableRBD`
  already rejected them.)
- **`system_probability` took any `method` other than `"p"` as cut sets.** It
  now raises `ValueError` unless `method` is `"p"` or `"c"`, as
  `is_system_working` does, and so do the methods that pass their `method`
  on to it (`sf`, `mean_availability`, ...).
- **An invalid `on_infeasible_rbd` passed unnoticed on a valid diagram.**
  `RBD` and `RepairableRBD` checked the value only when the structure was
  invalid; every RBD class now checks it on construction. The structure
  warning's "Strucutral" typo is corrected.
- **`find_optimal_replacement()` ran its search twice.** A helper meant to
  minimise the log of the cost rate duplicated the plain one, so for a
  parametric lifetime the same search ran twice and the second result could
  never be chosen. It now runs once, with bit-identical results (checked on
  200 lifetime and cost combinations). `PerfectUnreliability.random`'s first
  parameter is renamed `cls`, as it is a class method.
- `test_non_parametric_optimal_replacement` drew its data from the unseeded
  global RNG and failed about one run in 150; it is now seeded.
- `test_weibull_no_optimal_replacement` no longer asserts that a warning is
  emitted for an offset (3-parameter) Weibull. The warning was an incidental
  numerical `RuntimeWarning` raised inside surpyval while evaluating the
  model's mean, not a contract of `find_optimal_replacement()`; surpyval 0.19
  evaluates that mean cleanly, so the assertion no longer held. The behaviour
  under test — a finite (non-`inf`) replacement age for an offset Weibull — is
  unchanged and still asserted.

### Documentation
- **Hidden failures and proof tests.** A new Costs section covers
  `"inspection"`: a shutdown valve's PFDavg alone and in 1oo2, the test
  interval, simultaneous testing and choosing an interval by cost. Lesson 8
  of the Learn course derives `λτ/2`, the 1oo2 result and the best test
  interval by hand, with a new exercise, and the glossary defines hidden
  failure, proof test and PFDavg.
- **How the exact engine reduces a diagram.** Lesson 3 of the Learn course
  now explains the two stages of the engine (reduce the series, parallel and
  k-out-of-n parts, then pivot on what is left) with a thirty-stage plant
  that has over a billion path sets yet is evaluated instantly, and Lesson 2
  no longer says the library does not reduce diagrams. The concepts page,
  the performance notes (the recursion limit now applies only to the part of
  a diagram that does not reduce), the building and guide index pages and
  the glossary describe the reduction.
- **Learn: a short course in system reliability engineering.** A new
  section of nine lessons teaches the ideas behind the library from first
  principles: lifetimes (reliability, hazard, MTTF, the exponential and the
  Weibull, the bathtub curve); series, parallel and k-out-of-n systems; path
  and cut sets and how the exact engine works; importance measures, built
  from the idea of a critical component, including both forms of criticality
  importance; standby, load sharing and common-cause failures; repair and
  availability; costs; preventive maintenance (age and block replacement,
  when replacing early cannot pay, and why the best interval changes inside
  a system); and reliability and redundancy allocation. Each lesson poses a
  concrete question, works it out by hand with small numbers, repeats it with
  RePyability, lists the usual pitfalls, and ends with a summary and
  exercises with worked answers. Every code block runs in the documentation
  tests and every number quoted in them is checked. The site now renders
  formulas (MathJax) and diagrams and charts (Mermaid), and has collapsible
  answers and tabs; each user-guide page links to the lessons behind it, and
  a glossary defines every term with the lesson that teaches it.
- **Reliability allocation has a full guide section.** The design guide now
  covers every allocation method: a table of what each needs and how it
  picks among the allocations that meet a target, how to choose between
  them, what they share (one mission time, independent nodes, a node as a
  block, requirements rather than designs), and each method's uses and
  limits, with the methods compared side by side on a series system and on a
  redundant one. It explains why `simple_allocation` is a structural
  allocation: it uses no component data, and with every node at 0.5 the
  Birnbaum importance is the structural importance, so small changes follow
  each node's weight times its structural importance.
- **Long chains in series are a documented known limit.** Finding the path
  sets is recursive, so building an RBD with a chain of about a thousand or
  more nodes in series exceeds Python's default recursion limit; the
  performance section now says so, with the workaround
  (`sys.setrecursionlimit(10_000)` handles chains of several thousand nodes).
- **The documentation is rewritten for complete coverage.**
  - **The user guide** is now eleven pages, one per task: building an RBD,
    reliability, importance measures, condition-based evaluation, redundancy
    models, common-cause failures, repairable systems, costs, design and
    allocation, maintenance policies, and saving/reproducibility/performance.
    Every public capability is covered, with the arguments it takes, what it
    returns and its limits, including ones the old guide never mentioned:
    - repeated components (one component drawn in several places);
    - the structure check, irrelevant nodes and all path sets;
    - density, hazard and per-node values;
    - the simulated criticality measures;
    - nested repairable RBDs, and stepping a simulation by hand;
    - the reliability-allocation helpers.
  - **Concepts** gains the theory of lifetimes by simulation, standby and
    repeated nodes, availability (renewal, the frequency formula, MUT/MDT,
    the simulation and its criticality measures), costs, allocation, and the
    maintenance models.
  - **The tutorial** now runs end to end, including the fits, and adds steps
    on pricing redundancy and on the cost of the repairable skid. The home
    page maps every capability to its guide page.
  - **The API reference** now includes `FailureLimitPolicy` and
    `minimal_repair_time_to_nth_failure`.
- **Every public class, method and property has a complete numpy-style
  docstring**, with parameters, returns, errors and examples, run as
  doctests.
- **The docs are now tested.** `test_docs_examples.py` runs every code block
  on every page and checks each number quoted in a `# -> value` comment
  against the code. `test_api_docstrings.py` requires every public member to
  have a docstring that documents each of its parameters. The strict docs
  build now also fails on broken links and anchors.
- **Stale statements are corrected.** The tutorial's field-data snippets did
  not run, and several guide examples used undefined names. The
  performance entry above overstated which systems no longer hit the
  recursion limit.
- The common-cause (CCF) docs now state the models' assumption: they are the
  PRA basic-event models, which split each member's failure *probability*, and
  hold while that probability is small (a mission or proof-test interval, not
  a whole life). They also say that `random()`, `mean()` and the MTTF interval
  sample members independently and do not include CCF, since an MTTF spans the
  whole life. No behaviour changed.

## [0.8.0] - 2026-07-22

The **Dependent Failures** milestone: model redundant components that fail
*together* or *drive each other's aging*, rather than independently — load-
sharing groups whose survivors carry more and age faster as siblings fail
(`LoadSharingModel`), common-cause failures through the beta-factor and Multiple
Greek Letter models (`CCFGroup`), and covariate loads that vary over a
component's life (`RegressionNode` schedules, built on surpyval 0.16's
`sf_tvc`).

### Added
- **Time-varying load for `RegressionNode` (load-dependent aging, #37).**
  `RegressionNode` now accepts a `schedule=` (a surpyval `StepSchedule`) as an
  alternative to a fixed covariate vector: the load the component runs under
  varies over its life, and reliability is the exact survival along that
  covariate path (`model.sf_tvc`). Conditioning on `age` gives the go-forward
  reliability from the component's current life under the schedule — the
  digital-twin / load-dependent-aging node — with no change to the
  condition-based layer, since `sf_tvc(age+x)/sf_tvc(age)` is exactly surpyval's
  `sf_tvc(..., given=age)`. Works for accelerated-failure-time and
  proportional-/additive-hazards families (not proportional-odds). The schedule
  persists through serialisation. (Uses surpyval's `sf_tvc`, which is why the
  minimum surpyval is now 0.16 — see below.)
- **`LoadSharingModel`: load-sharing dynamic node (dependent failure).** A
  sibling to `StandbyModel` where *n* coupled units share a total load and the
  survivors carry more (and so age faster) as siblings fail — the group works
  while ≥ `k` survive. Each unit is a fitted AFT model, and a cumulative-exposure
  event loop advances every unit's baseline clock at rate `phi(L / survivors)`.
  Identical Exponential-baseline units get an exact hypoexponential closed form;
  otherwise the survival function is a Kaplan-Meier fit to simulated lifetimes
  (`is_simulated` reports which). With no load effect (`phi == 1`) the group
  reduces exactly to the ordinary k-out-of-n parallel result. Plugs into an RBD
  as a single simulation-backed node and serialises with it. (#38)
- **Common-cause failures (CCF) — beta-factor and Multiple Greek Letter.**
  `NonRepairableRBD` gains a `ccf_groups` argument taking
  `CCFGroup(members, model)`, where the model couples a symmetric redundant
  group through a shared failure cause. `BetaFactor(beta)` is the all-or-nothing
  model (a fraction `beta` of failures fail the whole group at once, the rest
  are independent); `MGL(beta, gamma, ...)` is the Multiple Greek Letter model,
  which also captures *partial* common causes (a cause failing some but not all
  of the group) — `MGL(beta)` on two members is exactly `BetaFactor(beta)`.
  System reliability is computed **exactly** by conditioning on each group's
  mutually-exclusive shock outcomes and reusing the ordinary independent engine
  per branch, so `beta = 0` reproduces the independent result. Honoured by
  `sf()`/`ff()` (and quantities derived from them) and persisted through
  serialisation; the probability-dependent importance/sensitivity and
  condition-based methods raise a clear error on a CCF RBD for now
  (`structural_importance`, being probability-free, is unaffected).
  Alpha-factor is a planned extension. (#44)

### Changed
- Require **surpyval >= 0.16** (was >= 0.15): the time-varying-load
  `RegressionNode` schedule mode is built on surpyval's `sf_tvc`, added in 0.16.

### Documentation
- Concepts gains theory sections for covariate/time-varying reliability, load
  sharing, and common-cause failures; the tutorial gains a worked
  dependent-failures step exercising all three. (#37, #38, #44)

## [0.7.0] - 2026-07-20

The **Maintenance & Covariates** milestone: price imperfect-repair (generalized
renewal / Kijima) and replace-at-N-th-failure maintenance policies on
`Repairable`, and drive component reliability from operating covariates with
fitted surpyval regression models — alongside a harmonised RBD constructor
signature.

### Added
- **Imperfect repair (generalized renewal / Kijima) in `Repairable`.** The
  `Repairable` component now spans the whole repair-effectiveness spectrum
  rather than only minimal repair: it sources the expected number of failures
  `E[N(t)]` from the model it is given — analytic `cif` for minimal repair
  (unchanged; e.g. a surpyval Crow-AMSAA) or a seeded `mcf` for imperfect
  repair (a fitted `GeneralizedRenewal`, Kijima I/II). Minimal repair is the
  `q = 1` special case; perfect repair (`q = 0`) is the `NonRepairable`
  boundary. The overhaul/replacement-interval policy is unchanged in form
  `(cr·E[N(t)] + co)/t`; for a simulation-backed model `optimal_overhaul_policy`
  / `find_optimal_overhaul_interval` take `seed`, `n_simulations` and
  `max_interval` for a reproducible, bounded search, and `is_simulated` reports
  which path a `Repairable` uses.
- **Replace-at-N-th-failure policy on `Repairable`.** As an alternative to
  renewing at a fixed age, `optimal_failure_limit_policy` /
  `find_optimal_replacement_failure_count` price repairing on each failure and
  replacing at the N-th, minimising `(cr·(n-1) + co) / E[T_n]`, and return a new
  typed `FailureLimitPolicy(failure_count, cost_rate)`. `E[T_n]` comes from a
  seeded simulation (`expected_time_to_nth_failure`); for the minimal-repair
  (power-law) limit the exact closed form is exposed as
  `minimal_repair_time_to_nth_failure(alpha, beta, n)`.
- **`RegressionNode`: covariate-dependent components in an RBD.** A new node
  wraps a fitted surpyval **regression** survival model (accelerated-failure-
  time, proportional-hazards/Cox, proportional-odds, ...) together with a fixed
  covariate vector `Z` — the component's operating conditions — so its
  reliability is `model.sf(x, Z)`. It is an ordinary univariate node: system
  reliability, importance, MTTF and the condition-based (`age`) layer all work
  with no special handling, because at fixed covariates
  `R(x | age) = sf(age + x, Z) / sf(age, Z)` holds for every regression family.
  The fitted model serialises with the RBD via `surpyval.from_dict`. Simulation-
  based `mean`/`random` require a proper parametric lifetime (AFT/PO/parametric);
  a semiparametric Cox baseline has no defined MTTF and says so clearly. (#37)

### Changed
- **Bumped the surpyval pin to `>=0.15,<0.16`** (from `>=0.13,<0.14`), for the
  regression-model serialisation (`to_dict`/`surpyval.from_dict`) that
  `RegressionNode` relies on. No change to existing behaviour.
- **Harmonised the RBD constructor signatures.** The base ``RBD`` now takes
  ``(edges, nodes, k, ...)`` instead of ``(edges, k, nodes, ...)``, so all
  three classes share the same positional order: the structure first (``edges``
  then the node definition -- ``nodes``/``reliabilities``/``components``), then
  the optional ``k`` (k-out-of-n) modifier. ``NonRepairableRBD`` and
  ``RepairableRBD`` are unchanged. This only affects code that constructed the
  base ``RBD`` with a *positional* ``k`` (``RBD(edges, k_dict)``); pass ``k`` by
  keyword (``RBD(edges, k=k_dict)``) or as the third argument.

## [0.6.0] - 2026-07-19

The **Condition-Based Reliability** milestone: evaluate a system from the
current, sensor-known state of each component (a "digital twin"), and round out
the importance suite with design-time and data-targeting measures.

### Added
- **`structural_importance()`** on every RBD: the Birnbaum importance with all
  node reliabilities at 1/2 — a probability-free, design-time ranking of where
  each node is pivotal in the structure. It depends only on the diagram, so it
  is identical for a `NonRepairableRBD` and a `RepairableRBD` on the same
  layout, and honours the usual `working_nodes`/`broken_nodes` conditioning.
- **`parameter_sensitivity(t)`** on `NonRepairableRBD`: the sensitivity of
  system reliability to each node's distribution parameters,
  `dR_sys/d_theta = birnbaum_importance(node) * d sf_node/d_theta`. The
  parameter derivative is computed numerically (via surpyval's `from_params`),
  so it applies to any parametric model without per-distribution formulae.
  Composite and non-parametric nodes are omitted; forced nodes report zero.
- **Condition-based ("digital twin") evaluation** on `NonRepairableRBD`, driven
  by a new public `NodeState(age, alive)` per node. Each component conditions on
  its own current life `R_i(x | X_i) = R_i(X_i + x) / R_i(X_i)` and that
  propagates exactly through the system:
  - `sf_given_state(x, state)` — system reliability a further `x` from now given
    each node's state (the conditional generalisation of `sf`; an empty state
    reproduces `sf`).
  - `remaining_life(target, state)` — remaining useful life (RUL): the further
    time until system reliability falls to `target`.
  - `importances_given_state(x, state)` — the Birnbaum and criticality
    importances re-evaluated at the conditioned reliabilities.

  Supports ordinary distribution components; dynamic (standby) and composite
  nodes raise if given a state. State is transient input — the structure still
  persists via serialisation.

### Documentation
- **Doctest-backed examples** on the primary public methods (`sf`/`ff`, the
  importance measures, `time_to_reliability`/`bx_life`, the condition-based
  methods, `mean_availability`, and serialisation). They run in CI via
  `--doctest-modules`, so the documented examples cannot silently rot. Examples
  use deterministic (non-simulated) quantities so they need no seeding.
- **Expanded documentation site**: a start-to-finish
  [Tutorial](https://derrynknife.github.io/RePyability/tutorial/) and a
  [Concepts](https://derrynknife.github.io/RePyability/concepts/) reference
  (path/cut sets, exact computation, choosing an importance measure, and
  condition-based conditioning).

## [0.5.1] - 2026-07-18

### Fixed
- **Clean installs of 0.5.0 could not `import repyability`.** Importing
  `surpyval` (which RePyability does at load time) failed with
  `ModuleNotFoundError: No module named 'joblib'`: surpyval 0.11 imported
  joblib unconditionally without declaring it as a dependency, and
  RePyability listed joblib only in its `dev` extra, so a plain
  `pip install repyability` never pulled it in. Fixed by requiring
  `surpyval >= 0.13`, which declares `joblib` as a dependency — a plain
  install now imports cleanly.

### Changed
- Bumped the `surpyval` requirement from `>=0.11.1,<0.12` to `>=0.13,<0.14`.
  surpyval 0.13 relocated its recurrent-event models
  (`surpyval.CrowAMSAA` → `surpyval.recurrent.CrowAMSAA`, and likewise
  `Duane`); `Repairable` is unaffected (it only needs an object exposing
  `cif`), and the docs and tests were updated to the new import path.
- Dropped the now-redundant `joblib` entry from the `dev` extra (surpyval
  provides it transitively).

## [0.5.0] - 2026-07-18

This release focuses on packaging, tooling, correctness and API-consistency
foundations (Phases 0 and 1 of the project's development plan; forward-looking
work is tracked as issues in the GitHub repository).

### Added
- **Installable packaging.** `pyproject.toml` now declares a PEP 621
  `[project]` table and a `[build-system]`, so the package builds and installs
  from source (`pip install .`) with correct name, version and dependencies.
  Version is sourced from `repyability/_version.py`.
- **`scipy` dependency** is now declared (it was used directly but undeclared).
  `joblib` is declared in the `dev` extra only — it is a testing requirement
  (the suite imports surpyval's RandomSurvivalForest), not a runtime
  dependency.
- **Optional dependency groups**: `.[dev]` (pinned tooling) and `.[docs]`.
- **Seedable Monte-Carlo.** Simulation entry points accept a `seed=`
  argument (`NonRepairableRBD.random/mean/mean_time_to_failure/node_mttf`,
  `RepairableRBD.availability`, `StandbyModel`, `RepeatedNode`,
  `RepeatedStandbyNode`). Seeding is reproducible and restores the caller's
  global RNG state afterwards.
- **System-level `df` (failure density), `hf` (hazard rate) and `Hf`
  (cumulative hazard)** on `NonRepairableRBD`.
- **Curated public API.** Common classes are re-exported from the top-level
  package (`from repyability import NonRepairableRBD, StandbyModel, ...`) and
  listed in `__all__`. `repyability.__version__` is available.
- **`NonRepairableRBD.is_fixed`** property.
- CI now runs a lint/type gate and a test matrix (Python 3.11–3.12) with a
  coverage `fail_under` gate; a release workflow publishes to PyPI via trusted
  publishing.
- `CHANGELOG.md`, `CONTRIBUTING.md`, and issue/PR templates.
- **Typed result objects** for `RepairableRBD.availability()`
  (`AvailabilityResult`, `Criticalities`, `UpDownImportance`,
  `FailureCriticalityIndex`, `RestorationCriticalityIndex`), exported from the
  top-level package. They give documented, IDE-discoverable attribute access
  (`result.criticalities.iou.up`) while remaining backwards compatible with the
  old nested-dict API (subscript, `keys`/`items`/`values`, `in`, `dict()`).
- **Documentation site** (MkDocs + mkdocstrings): overview/quickstart, a user
  guide, and an auto-generated API reference. A CI job builds it with
  `--strict`, and it is published to GitHub Pages
  (https://derrynknife.github.io/RePyability/) on every push to `master`.
- **Serialisation.** RBDs round-trip to/from a JSON-friendly structure via
  `to_dict`/`from_dict`/`to_json`/`from_json`, so a diagram can be saved,
  loaded, shared and version-controlled. The structure (edges, k-out-of-n,
  repeated nodes, nested RBDs) and node models (surpyval parametric
  distributions, and the standby/repeated/`NonRepairable` wrappers) are
  reconstructed faithfully; integer and string node names both survive JSON.
  `RBD.from_dict`/`from_json` dispatch on the document's declared type. Fitted
  non-parametric models raise a clear `NotImplementedError` (no reconstruction
  API upstream).
- **Inverse-reliability queries** on `NonRepairableRBD`:
  `time_to_reliability(target)` (solves ``R(t) = target``) and `bx_life(x)`
  (the B\ :sub:`X` life, e.g. `bx_life(10)` is the B10 life). Both accept the
  usual `working_nodes`/`broken_nodes`/`method` arguments.
- **Exact steady-state repairable metrics** on `RepairableRBD` via the
  Birnbaum/Vesely frequency formula: `system_failure_frequency()`,
  `mean_up_time()` (MUT), `mean_down_time()` (MDT) and
  `mean_time_between_failures()` (MTBF), all supporting
  `working_nodes`/`broken_nodes` conditioning; `NonRepairable` gains
  `failure_frequency()`. `AvailabilityResult` gains `system_downtime`,
  `system_failures`, `system_restorations` and `n_simulations` fields plus
  simulation-estimate properties `mean_up_time`, `mean_down_time` and
  `failure_frequency` to cross-check against the exact values.
- Fixed `NonRepairable.mean_availability()` crashing with the default
  (instant) replacement time — surpyval's `ExactEventTime.mean()` raises
  `AttributeError`; a workaround computes its mean from its parameter.
- **Simulation uncertainty quantification and validation.**
  `AvailabilityResult` gains `availability_se` (pointwise standard error) and
  `availability_interval(confidence)` (pointwise Wilson confidence band);
  `NonRepairableRBD` gains `mean_time_to_failure_interval()` returning a new
  `ConfidenceInterval` result type (estimate, bounds, standard error). The
  simulator's transient availability is now validated in the test suite
  against exact Markov closed forms (single-component, series and parallel
  exponential systems) within Monte-Carlo sampling error, and the
  finite-window censoring bias of the simulation MUT/MDT estimates is
  documented.
- **Component maintenance-policy layer.** The vestigial `Repairable` class
  is now a real minimal-repair ("as bad as old") economics tool: it takes a
  surpyval recurrence model (anything exposing `cif`, e.g. Crow-AMSAA,
  Duane) and finds the optimal overhaul interval minimising
  `(cr*Lambda(t) + co)/t` (the Barlow-Hunter policy), returning `inf` when
  the unit does not wear out (HPP-like, `beta <= 1`) — validated against
  the power-law closed form. New typed result `MaintenancePolicy`
  (`interval`, `cost_rate`), returned by
  `Repairable.optimal_overhaul_policy()` and the new
  `NonRepairable.optimal_replacement_policy()`.
  `NonRepairable.find_optimal_replacement()` now returns `inf` for an
  exponential lifetime (memoryless — preventive replacement never pays),
  matching the existing Weibull shape <= 1 behaviour. A user-guide section
  explains renewal ("as good as new", `NonRepairable` — also the component
  representation inside `RepairableRBD`) vs minimal repair (`Repairable` —
  standalone; not a valid RBD node model, since RBD repairs are assumed to
  renew).

### Changed
- **API standardised across `RBD`/`NonRepairableRBD`/`RepairableRBD`**
  (breaking):
  - **Numpy-style return contract**: scalar time in → `float` out; array in →
    `numpy.ndarray` out. Applies to `sf`/`ff`/`reliability`/`unreliability`/
    `df`/`hf`/`Hf`/`cs`, the per-node accessors, and the importance measures
    (dicts of floats for scalar input). Previously everything returned
    length-1 arrays for scalar input. `mean_availability` and friends return
    plain `float`.
  - `x=None` on a time-varying RBD now raises a clear `ValueError` (it
    previously failed cryptically); fixed-probability RBDs broadcast over an
    array `x` instead of collapsing it to one value.
  - **Renames**: `sf_by_node`/`ff_by_node` → `node_sf`/`node_ff`;
    `get_nodes_names()` → `node_names()`; `time_varying_rbd()` → property
    `is_time_varying`; `initialize_event_queue(working_components,
    broken_components)` → `(working_nodes, broken_nodes)`;
    `AvailabilityResult.components_uptime`/`components_downtime` →
    `node_uptime`/`node_downtime`.
  - **Constructor parity**: `RepairableRBD` now accepts `input_node`,
    `output_node` and `on_infeasible_rbd` like `NonRepairableRBD`, validates
    its node list, and raises a clear error for graph nodes with no component
    definition (previously a `KeyError` mid-simulation).
  - **Importance measures unified**: explicit signatures on both classes,
    typed returns, and all measures now accept `working_nodes`/`broken_nodes`
    to condition the analysis. `RepairableRBD` importances return floats
    (steady state has no time dimension).
  - The `check_x`/`check_probability` decorators now use `functools.wraps`,
    so `help()`, IDE hovers and `inspect` see the real names, docstrings and
    signatures (they previously reported `wrap` with no docstring).
- **`fussel_vesely` → `fussell_vesely`** (corrected Fussell-Vesely spelling).
  The old name remains as a deprecated alias that emits a `DeprecationWarning`.
- Reliability-model dispatch no longer branches on surpyval `dist.name` string
  literals scattered across modules; it goes through capability helpers
  (`repyability/rbd/_model_utils.py`), covered by a surpyval-compatibility
  test.
- `requirements.txt` / `requirements_dev.txt` now install the package and its
  (pinned) extras from `pyproject.toml`, removing the previous mismatch where
  dev pulled surpyval from git HEAD while runtime pinned a release.
- Coverage now measures the library only (tests omitted) and enforces a
  `fail_under` threshold.
- `RepairableRBD.availability()` now returns a typed `AvailabilityResult`
  instead of a plain `dict`. It is a `collections.abc.Mapping` (not a `dict`
  subclass), so dict-style access is preserved but `isinstance(result, dict)`
  is now False (use `isinstance(result, Mapping)`).
- Requires Python >= 3.11 (raised from 3.10: `surpyval` >= 0.11.1, the core
  dependency, itself requires Python >= 3.11, so the declared 3.10 support could
  not actually be installed).

### Fixed
- Removed a stray debug `print()` in `RBD.improvement_allocation`.
- Replaced `type(x) == Cls` checks with `isinstance` in `NonRepairable`.
- Replaced mutable default arguments (`{}`, `[]`) with `None` sentinels.
- Removed cross-instance access to a name-mangled attribute (`__fixed_probs`).
- **`working_nodes`/`broken_nodes` ("force node working/failed") logic:**
  - `RepairableRBD.availability()` no longer crashes with `ZeroDivisionError`
    (and the operational/IOU criticality indices no longer return `NaN`) when
    a simulation records zero system failures/restorations — e.g. when a
    redundant node is forced working. Zero-exposure measures return 0.
  - A component forced broken in `availability()` is now accounted as **down**
    from t=0 (its uptime and the initial system state were previously assumed
    "up", so a broken component reported full uptime and a system it kept down
    was over-counted as available at the start).
  - `working_nodes`/`broken_nodes` now **raise** on invalid input instead of
    silently ignoring it: unknown node names, the input/output node, or the
    same node in both sets. Previously a typo silently returned a
    plausible-but-wrong result.
  - Setting a repeated node broken now raises the same error as setting it
    working (previously it was silently ignored — an asymmetry).
- **`RepairableRBD.availability()` component downtime accounting.**
  `components_downtime` was accumulated against the *running cumulative*
  component uptime instead of the current simulation's uptime, giving wrong
  (often negative) totals after the first simulation. Each component's
  uptime + downtime now correctly sums to `N * t_simulation`. (`sf`/`ff` and
  the derived `reliability`/`unreliability`/`cs` paths were audited for the
  working/broken overrides and found correct; regression tests added.)
- `Repairable.find_optimal_overhaul_interval()` returned a raw
  `scipy.optimize` result object instead of the interval, performed an
  unbounded search from an arbitrary starting point, and the class
  docstring described the wrong class ("stores the non-repairable
  information"). All fixed in the rebuild; the previously commented-out
  `test_repairable.py` is resurrected with closed-form validation.

### Removed
- Dead/unused `repyability/rbd/rbd_args_check.py` module and the never-
  implemented `working_components`/`broken_components` parameters that its
  (commented-out) check referenced in `sf()`'s docstring.

### Deprecated
- `NonRepairableRBD.fussel_vesely` / `RepairableRBD.fussel_vesely` (use
  `fussell_vesely`).
