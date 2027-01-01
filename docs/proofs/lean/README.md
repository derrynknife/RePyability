# Machine-checked proofs

[Lean](https://lean-lang.org) checks every step of the proofs in this folder. What is left to a reader is whether a
theorem says what it should: its statement and the definitions in it.

There are eleven things here:

1. **A proof of the method.** The reliability that RePyability works out for a diagram is always what adding up every
   combination of working and failed parts gives.
2. **A calculator and a check.** A proof covers the method, not our Python. So there is also a small program, proven right,
   and a script that runs it beside RePyability on many random diagrams.

   Both are for parts at one moment: series, parallel, votes, any mesh of these, and parts drawn in more than one place. The parts
   are independent, but for the common causes of point 11.
3. **A proof about spares over time.** Several units run and alike spares wait, cold or warm. Its reliability can be worked out one
   running place at a time. See [Spares that wait](#spares-that-wait).
4. **A proof about repairs that undo part of the wear.** Such a unit can be followed with one number, and for a Weibull life its
   mean time between failures has a closed form. See [Repairs that undo part of the wear](#repairs-that-undo-part-of-the-wear).
5. **A proof about a load that changes with the clock.** Units run one after another, and how long each lasts depends on when it goes
   in. The failures and the repairs over time follow from three equations. See [A load that changes](#a-load-that-changes).
6. **A proof about maintenance that restores only partly.** The chance that a unit lasts is a product, one factor for each task. See
   [Maintenance that restores only partly](#maintenance-that-restores-only-partly).
7. **A proof about groups of units that all differ**: units that share a load, and units with spares. What the group does is an
   integral over when its units fail, of a sum that can be taken one unit at a time. See
   [Groups by when each unit has failed](#groups-by-when-each-unit-has-failed).
8. **A proof about lives written as sums of exponentials.** Any lives can be followed by such sums as closely as is wanted, and the
   group's answer with them. See [Lives as sums of exponentials](#lives-as-sums-of-exponentials).
9. **A proof about how long a diagram lasts.** Its reliability over time, its mean life and its failure rate follow from the
   reliability at one moment, also where a part is a group with spares or a diagram itself. See
   [How long a diagram lasts](#how-long-a-diagram-lasts).
10. **A proof about the lists of path sets and cut sets.** None is missing, none holds a part that it could do without, and the counts
    made without listing them are exact. See [Path sets and cut sets](#path-sets-and-cut-sets).
11. **A proof about common causes.** Parts that one cause can fail together are worked out right: each group within its own part of the
    diagram, with the causes as parts of their own, or by counting how many of a large group are struck. See
    [Common causes](#common-causes).

## What a diagram means

`RepyabilityProofs/Definitions.lean` says it, and everything else rests on it. It is the file to compare with RePyability's guide.

A diagram has an input, an output and vertices between them, with no cycles. Each vertex stands for a part, and several may stand
for the same one. Given which parts work, the input is reached; a vertex is reached if its part works and at least `k` of its
predecessors are reached; and the system works if at least the output's `k` of its predecessors are.

The *right reliability* is the sum, over every combination of parts working or failed in which the system works, of the product of
each part's chance: `p` if it works, `q` if not. The *right unreliability* is the same sum over the other combinations. A *valid*
diagram is one that RePyability accepts: every `k` is from 1 to the number of predecessors, every vertex feeds something, and there
are no cycles.

## What is proven, in plain words

| In one sentence | For which diagrams | Theorem | File |
| --- | --- | --- | --- |
| **All together** | | | |
| The reliability worked out is the right one, and so is the unreliability. | Every valid diagram; any rules in any order; steps from the path sets or from the graph; `p + q = 1` | `values_eq` (`values_eq_real` for real numbers and `q = 1 - p`) | `MethodProof.lean` |
| What `decompose` gives works in exactly the same combinations as the diagram, and never meets a part twice. | The same | `decomposes_right` | `MethodProof.lean` |
| This is not empty talk. The rules can be used until none applies, and what is left then ends in the way meant for it: with no vertex, the system always works; with one, it is that vertex's term; with more, there are both path sets and steps from the graph. | Every valid diagram | `exists_decomposes` (and `exists_pivots`: there is a choice of pivots) | `MethodProof.lean` |
| After the parts that always work have been folded out, the answers are still right. | The same as `values_eq`, with `p = 1` and `q = 0` for those parts | `fold_values_eq` | `FoldProof.lean` |
| A folded term names none of those parts. | Any term | `fold_parts` | `FoldProof.lean` |
| **Its pieces** | | | |
| The four rules change nothing: what is left works in exactly the same combinations, is valid, and has terms that share no part unless they are the same term. | Every valid diagram; any rules, on any vertices that meet the condition, in any order, any number of times | `rules_change_nothing` | `RulesProof.lean` |
| The formulas for groups in series, in parallel and `k` out of `n` are right, for working and for failing. | Any nesting of groups in which no part appears twice | `Term.values_eq` | `Groups.lean` |
| The replay of a decision diagram gives the chance of what its steps decide, and with its ends swapped the chance of the opposite. | Any steps on no route through which a part is met twice | `Plan.values_eq` | `Plan.lean` |
| The steps made from the path sets decide the diagram, and meet no part twice. | Every valid diagram with such terms; any choice of pivots | `planOfSets_decides` | `FromPaths.lean` |
| The steps made from the graph do too. | The same; any topological order | `planOfGraph_decides` | `FromGraph.lean` |
| **The calculator** | | | |
| It gives the right reliability and unreliability. | Every diagram, valid or not, with a topological order; any weights `p` and `q` in any commutative semiring, so also whole numbers | `calculate_eq` | `Calculate.lean` |
| The order that the program accepts is topological. | Every diagram | `topological_of_isOrdered` | `Calculate.lean` |
| With common causes it gives the right reliability and unreliability. | The same; any groups; weights with `p + q` the same for every part | `calculateWith_eq` | `CausesCalculator.lean` |
| Its own lists of path sets and cut sets are the minimal ones and all of them, each once. | Every diagram with a topological order | `listSets_eq`, `listSets_nodup` | `ListSets.lean` |

There is no `sorry`, no axiom of our own and no `native_decide`. `Axioms.lean` makes the build fail if one of these theorems rests on
anything but Lean's three standard axioms.

**Worked examples** (`Examples.lean`), so that no way of ending is one that never happens:

| Diagram | How it ends | Its value |
| --- | --- | --- |
| Two in series, two in parallel, 2 out of 3 | one group | the formula, for any chances |
| The input feeds the output and a part, and the output needs one of the two | always works | 1 and 0 |
| The same, but the output needs both | that part | `p` and `q` |
| A bridge | no rule applies; path sets, and steps from the graph | 0.97848 and 0.02152 with every part at 0.9 |
| A part drawn twice, before each of two others in parallel | no rule applies; path sets, and steps from the graph | 0.891 and 0.109 with every part at 0.9 |

## Which Python each definition stands for

| Python | Lean |
| --- | --- |
| The graph that `modular.decompose` is given, with each vertex's `k` and the `aliases` | `Diagram`; two vertices with the same `part` are one part drawn twice |
| `modular._Reduction._bypass`, `_series`, `_parallel`, `_koon` | `Rule`, one case each |
| `_Reduction.run`: which rule is tried where | not modelled: `Rules` is any rules in any order |
| `_Reduction._replace` | `Diagram.replace` |
| `_Reduction._module`, which merges series into series and parallel into parallel | `opened` |
| `_Reduction.pinned` | `Diagram.Alone` |
| `modular._tree`, which makes a vote that needs all its members a series group | `Term.tidy` |
| `Decomposition._forward` | `Term.values`, `Kind.values` |
| `Decomposition` and `Decomposition.probabilities` | `Decomposition` and `Decomposition.values` |
| `shannon.replay` | `Plan.replay` |
| `bdd.walk` | `Plan.Decides` |
| `min_path_sets.min_path_sets` | `PathSets`, `SystemPathSets` |
| `modular._from_path_sets` | `named` |
| `shannon._shannon_plan` | `planOfSets`: `lookAtSets` with `solve` |
| `bdd.build` and `bdd.search` | `planOfGraph`: `Search` with `solve` |
| `modular.decompose` | `Decomposes` |
| `modular.fold` | `Term.fold`, `foldSteps`, `Decomposition.fold` |

Some of the Lean differs in form. The Python runs its searches on a stack, and the Lean recurses. The Python reports a system whose
path sets or steps come to "always works" as such; in the Lean it is a plan without steps, whose value is 1. A part drawn twice is
kept out of the groups in the Python from the start, and in the Lean only while two of its places are left, so the Lean allows more.
The Python makes a voting group only for a vertex that needs two or more; the Lean allows one.

## How long a diagram lasts

Each part has a life: a time, or never. Nothing is repaired. The diagram lasts until the first moment at which the parts still alive do
not make it work. `RepyabilityProofs/LifeOverTime.lean` says this. All that is above is about one moment, and this carries it over time:

| In one sentence | For which parts | Theorem |
| --- | --- | --- |
| The life that a simulation puts together from the parts' drawn lives, by shortest and longest, is how long the diagram lasts. | Any lives, some of them never ending; every valid diagram, by any decomposition | `life_eq` |
| What is worked out at a time `t` is the chance that the diagram lasts past `t`, and the chance that it has failed by then. | Independent, of any lives | `values_over_time` |
| The mean life is the area under the reliability. | The same | `mean_life` |
| The failure density is a sum over the parts: each one's own density, times how much hangs on it. | Any with a density at that time | `density_eq` |
| The failure rate is that sum over the reliability. | The same | `failure_rate_eq` |
| A part may be a group of units, a group with spares, or a diagram. The reliability is the diagram's, at each one's own chance of lasting. | Independent of each other | `groups_in_a_diagram`, `spares_in_a_diagram`, `diagram_in_a_diagram` |

The first is in `LifeOverTime.lean` and the others are in `LifeChance.lean`. How much hangs on a part is what the diagram's reliability
is with the part working, less what it is with it failed: its Birnbaum importance.

| Python | Lean |
| --- | --- |
| `Decomposition.lifetime` | `Decomposition.life` |
| `NonRepairableRBD.sf` and `ff` at a time | `values_over_time` |
| `NonRepairableRBD.mean` | `mean_life`; the integral is worked out numerically, and that is not proven |
| `_measures.rate_parts` and `system_density` | `density_eq` |

## Path sets and cut sets

A path set makes the diagram work all by itself, and a cut set stops it all by itself. They are minimal when no smaller one within them
does. `RepyabilityProofs/CutSets.lean` says this, and how the package lists them.

| In one sentence | For which diagrams | Theorem |
| --- | --- | --- |
| The sets listed are the minimal path sets and the minimal cut sets: all of them, and nothing else. | Every valid diagram, by any decomposition | `sets_eq` |
| So the diagram works when all of some path set does, and fails when all of some cut set has. | The same | `works_iff_path_set`, `fails_iff_cut_set` |
| With the parts that always work folded out, the lists are those of the diagram in which these work whatever happens. | The same; any such parts | `fold_sets_eq` |
| The counts made without listing the sets are exact, also where a part is drawn in several places. | The same | `count_eq`, `fold_count_eq` |

All are in `CutSetsProof.lean`. The last corrected the package: it had said that its counts were no more than an upper bound for a
diagram with a part drawn in several places.

| Python | Lean |
| --- | --- |
| `modular._joint` | `joint` |
| `Decomposition._families` | `Term.sets` |
| `bdd.path_sets` and `shannon._minimal_cut_sets` | `Plan.sets` |
| `Decomposition.path_sets` and `cut_sets` | `Decomposition.sets` |
| `Decomposition.count_sets` | `Term.count` and `Decomposition.count` |

`cut_sets(max_order)` leaves sets out on the way that would come to too many parts. That is not in the Lean, but the check compares it.

## Common causes

A common-cause group is a few parts that one cause can fail together. `RepyabilityProofs/CommonCause.lean` says what that means: one of
several outcomes happens to the group, each with its chance, and fails the parts in its set; and each part may fail on its own as well.

> The right answer is the sum, over every combination of what the groups' causes do, of its chance times the diagram's reliability with
> the parts that it fails held failed.

With many groups there are too many combinations, so the package does not do that. It takes each group only within the smallest group of
the diagram that holds its members. The causes of a `Shocks` group it writes out as parts of their own, in series with each part that
they strike. And where the groups of one part of the diagram have many outcomes between them, it counts how many members the causes
strike, and not which (`_ccf_counted.py`). The causes treat a group's members alike, so a group of 16 needs 17 chances, not 65,536.

| In one sentence | For which groups | Theorem |
| --- | --- | --- |
| Each group taken within the smallest group of the diagram that holds its members gives the right answer. | Any number of them, with any outcomes and chances; every valid diagram, by any decomposition | `common_causes_eq` |
| The outcomes worked out for independent causes are what these do between them. | Any causes | `unions_mean` (and `unions_none`: no cause at all has struck) |
| Writing the causes out gives the right answer, for all the groups or for some of them, with the rest taken as in the first line. | Any whose causes do what independent ones do | `written_out_eq` |
| So it does with the parts that always work folded out. | The same; for causes written out, none that strikes such a part | `fold_common_causes_eq`, `fold_written_out_eq` |
| **Counting gives the right answer**: the parts decided one after another, going only by how many of each group's members still to come are not struck. | Any number of groups, whose causes treat their members alike; any event, and any order of the parts | `byNumber_eq` |
| The chance of each number struck, worked out one member after another, is what independent causes come to between them. | One cause for each set of the members, all those of one size as likely | `struckJust_alike`, `SharedCause.ofIndependent_alike` (and `SharedCause.ofEach_alike`, for causes that exclude each other) |

They are in `CommonCauseProof.lean`, `UnionsProof.lean`, `WrittenProof.lean` and `ByNumberProof.lean`. The count is proven for the parts
decided one by one. That the package works out once what two ways of deciding the first parts leave the same is the decision diagram of
`Plan.lean`, and that it shares the work between the times asked for is not in the Lean.

| Python | Lean |
| --- | --- |
| `CCFGroup`, and `_ccf_modules._Table` | `SharedCause` |
| `Conditioned._smallest` | `Owns`, `SystemOwns` |
| `Evaluation._combinations` and `_mix` | `conditioned` |
| `Evaluation._pass` and `system` | `Term.valuesWith`, `Decomposition.valuesWith` |
| `ccf._union_outcomes` | `unions` |
| `shocks.written_shocks` | `Diagram.written` |
| `_ccf_counted.struck_counts` and `_covers` | `struckJust`, `covers` |
| `_ccf_counted.Layers.back` and `_steps` | `byNumber` |

What share of a part's failures each cause has (`BetaFactor`, `MGL`, `AlphaFactor`) is a definition, not a theorem. The check works it
out from the guide's words. A fault tree's groups are worked out by the same Python, but its gates are not in these theorems.

## Spares that wait

`k` places each run a unit, and spares wait in line. When a unit fails, the next spare takes its place, and the group ends at the
first failure that no spare is left for. A waiting spare may age, at `κ` times the rate of a running one (`dormancy_factor`), so it may
be dead when it is called. `RepyabilityProofs/WarmSpares.lean` says this, and is the file to compare with the guide.

This looks as if it had to be simulated: which spare goes where, and how old everything is, depends on the order of the failures. But a
spare called at time `c` has used up `κ c` of its life, whichever place calls it. So what happens at a place depends on when it calls,
and not on the other places. With spares that are alike it does not matter which goes where either. So each place can be followed all by
itself, as if every spare were its own, and only the number of spares taken links them:

> the chance that the group runs at `t` with `s` spares is the sum, over every way in which the places can have taken `s` spares or
> fewer between them, of the product of each place's chance of running at `t` having taken just that many.

And a place's chance of running having taken just `n` spares is its reliability with `n` spares less its reliability with `n - 1`.

| In one sentence | For which spares | Theorem |
| --- | --- | --- |
| The reliability of the group is that sum. | Alike and independent, of any life, ageing at any rate; first units of any lives, alike or not | `warm_spares` |
| It still is where a switch may fail, which ends the group, or a spare may not start, when the next is called. | The same, with the same chances for every spare | `warm_spares_or_not` |
| It is so of any rule for taking over, as long as what a place becomes depends on the place and the spare alone and never ends earlier. | Alike and independent | `group_is_its_places` |
| A place without a spare ends with its first unit. With one spare more, it has ended by `t` with the chance `∫ F(t - (1 - κ) c) dG(c)` over `c ≤ t`: `F` is the spare's life, and `G` says when the place calls on that spare. | Alike and independent, of any life | `endsAt_zero`, `endsAt_succ` (and `lasts_one`) |

All are in `WarmSparesProof.lean`. Lives are any probability distributions: with densities or without, with units dead on arrival or
that never fail (a life past any time that is asked about).

| Python | Lean |
| --- | --- |
| `StandbyModel`'s draws (`_played`, `_random_warm`) | `life`, with `warm`, or with `warmOrNot` where a switch or a start may fail |
| `AlikeSparesSurvival._chances`: the counts of spares taken | the sum over `shares` |
| `InTurnSurvival.ends_with` (`calls`, where every switch and start is sure) | `endsAt`, as `lasts` with one place |

The integral itself is worked out numerically, and that is not proven: the package's tests compare it with exact chains, with closed
forms and with a million draws.

**Spares that differ.** Then it matters which goes where, and the places cannot be taken apart. But all that is to come depends on
when each running unit will end, and on nothing else of the past. Round each of those times to a grid as it is made and there are
only so many of them, so that the group's reliability is worked out by adding up. The rounding is an error, but one with a side:

| In one sentence | For which spares | Theorem |
| --- | --- | --- |
| Round every end down, and the group's reliability is no more than it is. Round every end up, and it is no less. | Independent, of any lives, each its own, ageing at up to the rate of a running unit, with switches and starts that may fail | `reliability_between` |

It is not as plain as it sounds. A warm spare called later may be dead by then, so that the next is called: a group whose units all
last longer can use up its spares sooner. The proof shows that it still ends no sooner. It is in `RoundedEndsProof.lean`, about the
group of `RoundedEnds.lean`.

`RoundedEndsSurvival` works out the two rounded groups in this way. What it gives is closer than either: each end shared between the
two times beside it, on three grids, extrapolated. That it is as close as it is said to be is not proven, but tested. That the
answer is between the two is a check that needs no other method, and the package's tests make it.

## Groups by when each unit has failed

Several units run at once, each with a life of its own. If they share a load they age faster the fewer are left, each by its own answer
to the load. If there are spares, each failure calls on the next in line, which may have aged as it waited, whose switch may fail and
which may not start. `RepyabilityProofs/ByFailures.lean` says this as the simulation draws it, and is the file to compare with the
guide.

Nothing here can be taken apart unit by unit, as how old each is depends on when the others failed. But it depends on nothing else. So
fix the times at which the units fail, up to the last, which ends the group. At those times every age is known, and the units are
independent again:

> the chance that a group ends about a time `t` is the integral, over the times of the failures before it, of a sum over which unit
> fails at which of them, of the product of the units' densities at the ages they have come to and of their chances of lasting beyond
> `t`.

With `r` failures that is a sum over every order in which units can fail. It need not be written out. Take the units one at a time, and
keep only what they come to for each set of the failures that are theirs: the next unit lasts, or one of the failures in the set is its
own. A spare is passed over, or answers a call and then lasts or fails.

| In one sentence | For which units | Theorem |
| --- | --- | --- |
| Where units share a load, what the group comes to on average, as it is drawn, is that integral of that sum, taken a unit at a time. | Any number of them, each with a life and an answer to the load of its own; any number lost before the group ends | `shared_load` |
| The same with spares. | Any number running and any number of spares, all different, ageing at any rate as they wait, with switches and starts that may fail | `standby` |

Both are in `ByFailuresProof.lean`. "On average" is of any amount that goes by when the group ends, so it says all there is to say of
that time: with 1 up to `t` and 0 after, it is the chance that the group has ended by `t`. The lives are any that have a density and
end some time after 0.

| Python (`repyability/rbd/`) | Lean |
| --- | --- |
| `StandbyModel`'s draws (`_played`) | `drawn`, with `call` |
| `_by_failures.with_unit` | `withUnit` |
| `UnlikeLoadSurvival.sums` | `withAll` with the ages `aged`, over all the failures |
| `UnlikeSparesSurvival.sums` | `withSpares`; its `_called` is `passed` and `stuck` |
| `ByFailuresSurvival`: the integral for a time | `times`, with the last of them held |

The integral is worked out numerically, and that is not proven: the package's tests compare it with exact chains, with closed forms, with
integrals worked out another way and with draws. Units that can be dead on arrival, or that never fail, are not in these theorems
either. The Python counts the units that were dead at 0 beside the sets, and such units are among those the tests draw.

## Lives as sums of exponentials

An exponential life has no memory. However old such a unit is, it goes on as a new one does, with a smaller chance of having come so
far. So a group of exponential units is followed by numbers alone, without a word about ages: a Markov chain. Other lives are not
exponential, but they can be followed by sums of exponentials, and that is enough:

| In one sentence | For which lives and groups | Theorem |
| --- | --- | --- |
| If each unit's life is a sum of terms, the group's answer is the sum of its answers with one term for each unit, over all the ways to choose them. | Any terms, with shares of either sign; any rule by which the group goes on | `superposition` |
| The group's answer is as near the true one as the sums are to the lives: by no more than `∏ (1 + off) - 1`, `off` how far each life's sum is from it. | Any lives with a density, and any rule | `near_as_the_lives` |
| If each sum is within a share `ε` of its life at every age that matters, the answer is within `(1 + ε) ^ n - 1` of itself for `n` units, however small it is. | The same | `share_of_itself` |
| There are sums of exponentials as near to a life as is wanted. | Any life with a density | `followed` |
| So there are sums with which every answer is as near as is wanted, at every time. | Any lives with densities, and any chances of switches and starts | `converges` |

They are in `Formula.lean`. A group is there any rule at all by which the units' lives give an answer from 0 to 1, so standby with
its switches and starts, and a shared load, are such rules.

| Python (`repyability/rbd/_by_exponentials.py`) | Lean |
| --- | --- |
| `_Fit`: a unit's life as a sum | what `followed` says exists |
| `_March`: a number for each way of taking a term from each running unit | the sum over `chosen` in `superposition` |
| `_LEVELS`: the same with closer sums, until two agree | `converges` |

The Lean says that such sums exist and what follows if they are near. It does not say that the ones the Python finds are, nor how the
equations are followed in time. The Python measures how far each sum is from its life, works each stretch of time out again with
closer sums and more points, and warns if two do not come to agree. The package's tests compare it with exact chains, with closed
forms, with the integral above, with the rounded ends and with draws. (The Python's terms are complex, in pairs that add up to real
ones, which are the terms of the theorem.)

## Repairs that undo part of the wear

A unit fails and is repaired, again and again, and each repair leaves it as good as a unit of some age, its virtual age. Under Kijima's
first model a repair takes away a share `1 - q` of the age added since the last repair, and under his second the same share of all of it.
`RepyabilityProofs/ImperfectRepair.lean` says this, and is the file to compare with the guide.

How long the unit runs next depends on its virtual age, and that on every run before it. So this too looks as if it had to be
simulated. But one number is enough to go on with. Under the first model it is the time `s` that the unit has run since it was new, as
its virtual age is `q s`. Under the second it is the age `e` at which it last failed, as its virtual age is `q e`.

Under the second model that number settles. For a Weibull life of scale `α` and shape `β`, count the wear in units of its cumulative
hazard, and write `r = q ^ β`: a repair leaves a share `r` of it, and the unit uses up an exponential amount before it fails again. That
gives the mean age at each failure, and in the long run the mean time from a failure to the next:

> `α Γ(1 + 1/β) ∏ (1 - q r^j) / (1 - r^(j+1))` over `j = 0, 1, 2, …`

The first part is the mean life of a new unit, and the product says what the repairs leave of it.

| In one sentence | For which units | Theorem |
| --- | --- | --- |
| Under the first model the virtual age after a repair is `q` times the time run since new. | Any runs, so any life | `ageOne_eq` |
| Under the second it is `q` times the age at the last failure. | Any runs, so any life | `ageTwo_eq` |
| Under the second the time run by a failure is the age at it and `1 - q` times the ages at all those before. | Any runs, so any life | `ran_eq` |
| A unit of virtual age `v` runs for longer than `x` with the chance `R(v + x) / R(v)`: that of a new unit which has reached the age `v`. | A Weibull life | `lasts_tail` |
| The mean age at the failure `n + 1` is `α Γ(1 + 1/β) ∏ (1 - q r^j) / (1 - r^j)` over `j = 1, …, n`. | A Weibull life; `0 < q < 1`; second model | `mean_failsAt` |
| The mean time run by then follows from those ages. | The same | `mean_ran` |
| Divided by the number of failures, it settles at the product above. | The same | `long_run` |

All are in `ImperfectRepairProof.lean`.

| Python | Lean |
| --- | --- |
| `_virtual_age.FailureTimes`: followed in the time run | `ran`, by `ageOne_eq` |
| `_virtual_age.AgesAtFailure`: followed in the age at failure | `failsAt`, by `ageTwo_eq` and `ran_eq` |
| `_virtual_age.power_law_ages` | `meanAge` |
| `_virtual_age.power_law_long_run`, times `1 - q` | the limit in `long_run` |

The numbers that `FailureTimes` gives, and `AgesAtFailure` for other lives than a Weibull, are worked out on a grid. That is not proven:
the package's tests compare them with closed forms, with quadrature by hand and with histories played out.

## A load that changes

One unit runs at a time. When it fails it is repaired, and then a new one goes in. The load changes with the clock (a season, a shift, a
date from which the plant runs harder), so how long a unit lasts depends on when it goes in.
`RepyabilityProofs/ClockLives.lean` says this first, and then proves what follows.

The plain equations for renewals do not hold here, as they need every unit to last as long as any other. But a unit put in at `s` does
not care how the units before it did: what happens from `s` on depends on `s` alone. So the units need not be followed one by one:

| In one sentence | Theorem |
| --- | --- |
| Whatever is known of the units before, when the next goes in depends on when this one did, and on nothing else. | `next_depends_on_last` |
| The expected failures by `t` are the chance that the first unit has failed, plus, for each unit put in later, at `s`, the chance that one put in at `s` has failed: `N(t) = F(0, t) + ∫ F(s, t) dV(s)`. | `expected_failures` |
| The chance of being in repair at `t` is, for each failure by then, at `v`, the chance that a repair takes longer than `t - v`: `D(t) = ∫ P(R > t - v) dN(v)`. | `expected_in_repair` |
| Each failure is still being repaired, or the next unit is in: `N(t) = V(t) + D(t)`. | `failures_are_repairs` |

All they ask is that the units' lives and repairs are independent, that one put in at the same time has the same chances, and that no
repair takes less than no time. Lives and repairs are any probability distributions, and the load may change in any way.

| Python (`repyability/rbd/_clock_renewal.py`) | Lean |
| --- | --- |
| `ClockLife.failed(s, t)`: `F` | `failedBy` |
| `ClockCurve.events`: the expected failures, `N` | `failuresBy`, on average (`expectedFailures`, `expectedFailures_Iic`) |
| `ClockCurve.down_at`: the chance of being in repair, `D` | `inRepair`, on average |

The equations are solved numerically, a step of the clock at a time, and that is not proven: the package's tests compare the answers
with exact chains and with closed forms.

## Maintenance that restores only partly

A unit is maintained each time that it has worked `I` hours. A task does not make it new: it leaves it at some *virtual age*, and
what is left of its life then is what is left to a unit of that age. A failure is repaired with a new unit.
`RepyabilityProofs/PartialMaintenance.lean` says this, drawn as the simulation draws it, in its first part, which is the one to compare
with the guide.

How old a unit is looks as if it depended on chance. It does not: one that has come through `n` tasks has worked exactly `I` hours
before each. So its age `v(n)` after them is known, and with `R` the life's reliability:

> the chance that a new unit comes through `n` tasks, and works for more than `x` hours after them, is the product of
> `R(v(j) + I) / R(v(j))` over the phases `j` before, times `R(v(n) + x) / R(v(n))`.

| In one sentence | For which units | Theorem |
| --- | --- | --- |
| The chance that it lasts is that product. | Any life; any rule for what a task does to an age; each so many-th task a replacement, or none | `works_chance` (`comes_chance` for the next task) |
| The hours it works on average in a phase are the chance of coming to it, times the mean time that a unit of that age works within `I` hours. | The same | `mean_hours` |
| It has failed for the first time by `t`, the time of the tasks before it among it, with the sum of its chances in each phase. So it is a plain unit of that life, put in new at each failure. | The same; tasks that take any times, as long as these do not depend on the lives | `first_failure` |
| After `n` tasks its age is `n q I` by Kijima's first rule, `(q + q² + … + qⁿ) I` by his second, and the age given where a task restores it to one. | Any `q` and `I` | `kijima1_ages`, `kijima2_ages`, `restoredTo_ages` |
| With each `N`-th task a replacement, the ages repeat. | Any rule | `virtualAge_mod` |

| Python | Lean |
| --- | --- |
| The simulation's units (`_ImperfectComponent`, with `_events._Restoration`) | `Works` and `Fails`, with `Unit.maintained` |
| `Tasks.virtual_ages` and `reached`, in `_partial_maintenance` | `virtualAge` and `reaches` |
| `cycle`, a mean time up and a mean number of tasks | the sums of `mean_hours` and of `comes_chance` over the phases |
| `InPhases.cdf`, the life that `Served` is followed with | `first_failure` |

The sums and the integrals are worked out numerically, and that is not proven: the package's tests compare them with closed forms, with
other units that they must agree with, and with equations solved another way.

## How to check it

[Install Lean](https://lean-lang.org/install/) (`elan`). Then, in this folder:

```
lake exe cache get     # Mathlib, already built: about a minute
lake build             # every proof, and the calculator: about two minutes
```

And at the top of the repository, by hand before each release:

```
python scripts/check_against_lean.py            # about ten minutes on four cores
python scripts/check_against_lean.py --quick    # a tenth of the diagrams, in a minute
```

Lean is needed for this check alone, not for the package or its tests. The script ends with an error if Lean is missing, if any two
answers differ by more than 1e-12 of the right one, if two lists or counts differ at all, or if a diagram was not compared.

## What the check does

It draws 9,600 random diagrams from fixed seeds: small ones of any shape, long meshes, layers with bridges and votes, and nested
groups, large and small. Nearly half have a part drawn in several places, and some have an edge from the input straight to the output.
Python goes through `NonRepairableRBD`, with the steps made from the graph, from the path sets where there are few enough, and
each of these again compiled where numba is installed. It compares three things:

- **The reliability and the unreliability** (`sf` and `ff`). Every chance is a multiple of `2^-52`, which a float holds exactly
  together with its complement. So both programs are given the same numbers, some within a billionth of 0 or 1. Each time some parts are
  also taken to always work and folded out of the structure, and that answer is compared too.
- **The minimal path sets and cut sets**: the lists, the counts that are made without listing, the cut sets of up to a few parts, and
  the lists and the counts with some parts folded out. A diagram with too many sets for the calculator to list is left out, and counted.
- **Common causes**, on a third of the diagrams, as they take the package longer: up to four groups of two to four parts, with every
  model (`BetaFactor`, `MGL` and `AlphaFactor`, with causes that exclude each other, independent ones and shares of the rate, and
  `Shocks`). Each is worked out in the way that the package chooses, with every group's outcomes gone through, and with every group's
  members counted. What each cause does and how often is worked out by the script itself, to more digits than a float has.

The run of 1 January 2027, shortened:

```
The reliability and the unreliability
9,600 of 9,600 diagrams compared, each by:
   9,600  graph
   5,957  path sets
   9,600  graph, compiled
   5,957  path sets, compiled
with, among them:
   5,321  a series group
   2,981  a parallel group
   1,784  a voting group
   9,006  a core
   2,115  a core of 100 steps or more
   4,579  a part drawn in several places
     392  an edge from input to output
   6,658  more than 9 parts
   2,209  more than 50 parts
The largest: 310 vertices, 306 different parts.
The worst difference within 1e-12: 2.2e-15 (in nested 475).

The minimal path sets and cut sets
6,476 of 9,600 diagrams compared, each by:
   6,476  graph
   5,669  path sets
   6,476  graph, compiled
   5,669  path sets, compiled
3,124 left out, with too many sets to list.
with, among them:
   2,436  a series group
   1,219  a parallel group
     499  a voting group
   5,923  a core
   3,116  a part drawn in several places
     219  an edge from input to output
   3,534  more than 9 parts
     529  more than 100 path sets or cut sets
   2,097  a cut set of 5 parts or more
      16  a core of 100 steps or more
       1  more than 50 parts
The largest: 53 vertices, 51 different parts.

Common causes
2,132 of 3,200 diagrams compared, each by:
   2,132  graph
   1,744  path sets
   2,132  graph, compiled
   1,744  path sets, compiled
1,027 left out, with too few parts, or too many vertices.
41 left out, as the causes' chances add up to more than 1.
with, among them:
     260  groups counted by its own choice
     345  a group within a group of the diagram
   1,721  a group that only the core joins
     859  several groups with one owner
     564  shocks from outside
   1,921  groups counted
     722  a cause that fails its whole group alone
     886  several groups counted together
The largest: 40 vertices, 40 different parts.
The worst difference within 1e-12: 9.5e-15 (in small 3369).

Every answer agrees.
```

RePyability refuses a diagram that is too meshed to work out exactly, and then there is no answer to compare. It refuses none of
these, and the script fails if it does. (The first run found it refusing 18 of them, of 152 to 305 vertices, which it has worked out since
it tries one more order for a core's vertices.)

**It found a fault.** Two causes that exclude each other never fail three parts together, and two independent ones now and then do. Where a
model leaves the three out, then, no independent causes do the same. The package saw that for parts that fail now and then, but not for
parts that next to never do (a chance below about 1e-8), as it took a slightly negative rate for 0. That gave three trains 1.2 times their
chance of failing, of about 1e-17. In the first run it was no more than the largest difference, 7.4e-13, and we asked where that came from.
The check now draws many more parts that next to never fail. On the code as it was, it finds 2 diagrams wrong.

Causes that exclude each other can be given chances that add up to more than 1, where each part fails often. Then there is no right answer.
Such groups are left out here, and the script makes sure that the package refuses them.

The proof takes one thing as given of the order in which the Python uses its rules: that no rule is left to use once a single vertex
is. The script makes sure that none is left whatever the number of vertices. (In 4 of the diagrams of the first run a voting group
could still have been made. That changes no answer, as the theorems hold for any rules used, but leaves the core larger than it need
be. It has been put right.)

**It notices faults.** We broke a copy of the Python in 24 ways, one at a time, and ran the short check (`--quick`) on each. It noticed
all 24. In 22 of them some answer was a wrong number. In the two marked with a star none was: there it noticed an error that the engine
raised, or a rule left to use. A reviewer then broke it in seven other ways, and it noticed all seven.

| Part of the engine | What was broken |
| --- | --- |
| Bypass | what the vertex feeds may need more than one; its predecessor need not feed the same; it may have several predecessors * |
| Series | the earlier vertex may feed others; the later one may have other predecessors; a repeated part let in |
| Parallel | what the group feeds may need several; the members may feed different things; they may differ in `k`; a repeated part let in |
| Votes | a repeated part let in; a member may feed others; the members may differ in `k`; they may differ in predecessors |
| The formula of a vote | one working member too few counts as enough |
| The replay | the two branches swapped |
| The steps from the graph | a count stops one short of `k`; a repeated part's value is forgotten |
| The steps from the path sets | a repeated part counts as several; a failed part's sets are kept |
| Which rule is next | vertices are not looked at again * |
| Folding out | a vote needs as many as before; a series group needs one fewer; a step on a part that always works takes the wrong branch |

Only the steps from the graph show the two faults in making them and the last of the three in folding out; only those from the path sets
show the two faults in making those. So the check needs both.

For the lists, the counts and the common causes we broke it in 39 more ways, and compared some 50 to 320 of the diagrams each time. It
noticed all 39, the one marked with a star not among the diagrams with common causes but in the 960 others of the short check.

| Part of the engine | What was broken |
| --- | --- |
| The lists and the counts | a vote's cut sets, or their count, take one member too few; the sets of a group that any one member stops joined, not added; a core's count adds and does not multiply; a set that is not minimal is kept, among the path sets or the cut sets; the cut sets up to a size stop one short, in three places |
| Each group within the diagram | a group given to a part of the diagram that does not hold all of it; the chance of an earlier group's outcome forgotten; a part of the diagram with a group of its own not worked out again, in the core or below; the chance that no cause strikes |
| What causes do between them | a set that two causes can fail counted for one of them; the chance that a cause does not strike left out |
| How many of a group are struck | two causes that share members counted as one that does not; the causes that hold a member to come forgotten; a next member struck by none; the number of sets of a size forgotten; for causes that exclude each other, the chance that none strikes left out, a member's own counted twice, or the sets of a size counted once |
| The parts decided by that count | struck and not struck swapped; one not struck that leaves as many to come; its chance out of one too many; a member's working and failing swapped; a group of a part within the diagram not counted with it; a cause that fails one member of its group, not all, or its two chances swapped; a vote that takes one too few |
| Causes joined to the parts that they fail | which parts have failed forgotten; a cause's two ways swapped; a cause that fails only one of its parts; a part drawn elsewhere without it taken to fail with it\* |
| Causes written out | a member goes on failing of every cause; a cause's two chances swapped |
| The models | a set's share divided among one set too many; the shocks that fail every member forgotten |

**What it cannot notice.** A fault in both programs alike, which is why the calculator goes about it in another way. A fault that needs
a shape, a size or a chance that none of these diagrams has: a chance of exactly 0 or 1 (but in the parts folded out), a vertex that
needs many of a great number of predecessors, a common-cause group of more than four, or a core so large that the search gives up. And a
fault outside what it calls: it takes one moment, one number at a time, and diagrams that are valid.

## What is not in Lean

- **The Python itself.** That it does what the definitions here say is for a reader to compare, and for the check to test.
- **Rounding.** The proofs are about exact numbers. The Python works with floats, and the check measures how far off that leaves it.
- **Which rule is used next** (the list of vertices to look at again in `_Reduction.run`), **which element is pivoted on, and which
  order is chosen.** The proofs hold for any. What they take as given is above, and the check makes sure of it.
- **How a state is packed into words, and the stacks** that stand for recursion in the two searches; and that the compiled functions do
  what the Python ones do.
- **When RePyability gives up**: `bdd.STEP_LIMIT` and `_ccf_counted.MOST_VALUES`, and the simulation that takes over.
- **How `RBD` reads a diagram** and checks that it is valid, and how the script writes one for the calculator.
- **The calculator's reading and writing.** `Calculator.lean` reads the text, builds the diagram and prints the answer. That part is
  short and not proven.
- **Lean itself**: its kernel, which checks the proofs, and its compiler and its library of whole numbers, on which the calculator runs.
- **Everything else RePyability does with a diagram**: importances as answers of their own, capacities, allocations, and anything over
  time but [how long a diagram lasts](#how-long-a-diagram-lasts), [spares that wait](#spares-that-wait),
  [groups by when each unit has failed](#groups-by-when-each-unit-has-failed) or
  [with lives that are sums of exponentials](#lives-as-sums-of-exponentials),
  [repairs that undo part of the wear](#repairs-that-undo-part-of-the-wear), [a load that changes](#a-load-that-changes) and
  [one unit's partial maintenance](#maintenance-that-restores-only-partly). Any dependence between parts but
  [common causes](#common-causes) is outside these theorems, and so are the rates and the slopes of diagrams with common causes.
- **What share of its failures a part has from each cause**, by each common-cause model. That is a definition, which the check works out
  by itself from the guide.
- **How close the answer is for spares that differ**, but for the two that it lies between, and for how near it is with sums of
  exponentials that are near their lives, **and the integral for one place where a
  switch or a start may fail.** For the second the Lean shows what the place's chances have to be, but not the formula that the Python
  integrates.

## The files

- `RepyabilityProofs/Definitions.lean`: what a diagram and its reliability mean.
- `RepyabilityProofs/Reached.lean`: what is reached, as counts, and what a pass through a topological order keeps.
- `RepyabilityProofs/Total.lean`: sums over every combination: one part at a time, and independent events.
- `RepyabilityProofs/Calculate.lean`: the calculator and its proof. `Calculator.lean` is the program around it.
- `RepyabilityProofs/Groups.lean`: groups of parts and their formulas.
- `RepyabilityProofs/Rules.lean`: the four rules. `RulesProof.lean`: that they change nothing.
- `RepyabilityProofs/Plan.lean`: decision diagrams and their replay.
- `RepyabilityProofs/Solve.lean`: the search that solves each state once, which both ways of making the steps share.
- `RepyabilityProofs/FromPaths.lean`, `FromGraph.lean`: the two ways.
- `RepyabilityProofs/Method.lean`: the whole method. `MethodProof.lean` and `FoldProof.lean`: that it is right.
- `RepyabilityProofs/Law.lean`: what a chance has to do for the formulas of the groups and the replay to hold, which
  common causes need as well.
- `RepyabilityProofs/LifeOverTime.lean`: how long a diagram lasts. `LifeChance.lean`: its chances, its mean life, its density and its
  failure rate, and groups within a diagram. `Coherent.lean`: that a diagram never works worse with one more part working.
- `RepyabilityProofs/CutSets.lean`: minimal path sets and cut sets, their lists and their counts. `CutSetsProof.lean`: that they are
  right. `ListSets.lean`: the calculator's own lists, and their proof.
- `RepyabilityProofs/CommonCause.lean`: what common causes mean, and two ways to work them out. `CommonCauseProof.lean`,
  `UnionsProof.lean` and `WrittenProof.lean`: that both are right. `ByNumber.lean`: how many members of a large group are struck.
  `ByNumberProof.lean`: that counting them is right. `CausesCalculator.lean`: the calculator's own way, and its proof.
- `RepyabilityProofs/WarmSpares.lean`: what spares that wait mean. `WarmSparesProof.lean`: that the places can be taken one at a time.
- `RepyabilityProofs/RoundedEnds.lean`: spares that differ, their ends rounded. `RoundedEndsProof.lean`: that the answer is between
  the two ways to round.
- `RepyabilityProofs/ByFailures.lean`: units that differ and share a load, or have spares, and what is integrated for them.
  `ByFailuresProof.lean`: that it is what the group does.
- `RepyabilityProofs/Formula.lean`: lives as sums of exponentials, and how near the answers with them are.
- `RepyabilityProofs/ImperfectRepair.lean`: what repairs that undo part of the wear mean. `ImperfectRepairProof.lean`: how such a unit
  can be followed, and its mean times.
- `RepyabilityProofs/ClockLives.lean`: units run one after another under a load that changes, and the equations for them.
- `RepyabilityProofs/PartialMaintenance.lean`: a unit that its maintenance restores only partly, and its chances phase by phase.
- `RepyabilityProofs/Examples.lean`: small diagrams, worked through.
- `RepyabilityProofs/Axioms.lean`: what the theorems rest on.
