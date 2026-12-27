# Machine-checked proofs

[Lean](https://lean-lang.org) checks every step of the proofs in this folder. What is left to a reader is whether a
theorem says what it should: its statement and the definitions in it.

There are two things here:

1. **A proof of the method.** The reliability that RePyability works out for a diagram is always what adding up every
   combination of working and failed parts gives.
2. **A calculator and a check.** A proof covers the method, not our Python. So there is also a small program, proven right,
   and a script that runs it beside RePyability on many random diagrams.

Both are for independent parts at one moment: series, parallel, votes, any mesh of these, and parts drawn in more than one place.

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

## How to check it

[Install Lean](https://lean-lang.org/install/) (`elan`). Then, in this folder:

```
lake exe cache get     # Mathlib, already built: about a minute
lake build             # every proof, and the calculator: about two minutes
```

And at the top of the repository, by hand before each release:

```
python scripts/check_against_lean.py            # a minute or two on four cores
python scripts/check_against_lean.py --quick    # a tenth of the diagrams
```

Lean is needed for this check alone, not for the package or its tests. The script ends with an error if Lean is missing, if any two
answers differ by more than 1e-12 of the right one, or if a diagram was not compared (but for the 18 below).

## What the check does

It draws 7,200 random diagrams from fixed seeds: small ones of any shape, long meshes, layers with bridges and votes, and nested
groups. Nearly half have a part drawn in several places, and some have an edge from the input straight to the output. Every chance
is a multiple of `2^-52`, which a float holds exactly together with its complement. So both programs are given the same numbers,
some within a billionth of 0 or 1. Python goes through `NonRepairableRBD`, its `sf` and its `ff`, with the steps
made from the graph, from the path sets where there are few enough, and each of these again compiled where numba is installed.
Each time some parts are also taken to always work and folded out of the structure, and that answer is compared too.

The run of 27 December 2026:

```
7,182 of 7,200 diagrams compared, each by:
   7,182  graph
   4,076  path sets
   7,182  graph, compiled
   4,076  path sets, compiled
with, among them:
   3,537  a series group
   1,913  a parallel group
   1,149  a voting group
   6,838  a core
   2,169  a core of 100 steps or more
   3,363  a part drawn in several places
     391  an edge from input to output
   4,743  more than 9 parts
   2,191  more than 50 parts
       4  a rule left that changes no answer
The largest: 310 vertices, 306 different parts.
The worst difference within 1e-12: 2.1e-15 (in nested 409).
88 s (Lean 82 s, graph 157 s, path sets 15 s, graph, compiled 56 s, path sets, compiled 15 s, over all cores).
Every answer agrees. 7,182 of 7,200 diagrams compared; 18 refused by RePyability as too meshed, as it is known to (REFUSED).
```

So 7,182 of the 7,200 were compared. RePyability refuses the other 18, of 152 to 305 vertices, as too meshed to work out exactly,
and there is no answer to compare. The script names them (`REFUSED`), counts them, and fails if any other diagram is refused.

The proof takes one thing as given of the order in which the Python uses its rules: that no rule is left to use once a single vertex
is. The script makes sure of that, and that no bypass is left anywhere. In 4 of the diagrams the Python stopped with a voting group
that it could still have made. This changes no answer, as the theorems hold for any rules used, but the core is larger than it need be.

**It notices faults.** We broke a copy of the Python in 24 ways, one at a time, and ran the short check (`--quick`) on each. It noticed
all 24. In 22 of them some answer was a wrong number. In the two marked with a star none was: there it noticed an error that the engine
raised, or a rule left to use.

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

**What it cannot notice.** A fault in both programs alike, which is why the calculator goes about it in another way. A fault that needs
a shape, a size or a chance that none of these diagrams has: a chance of exactly 0 or 1 (but in the parts folded out), a vertex that
needs many of a great number of predecessors, or a core so large that the search gives up. And a fault outside what it calls: it takes
one moment, one number at a time, and diagrams that are valid.

## What is not in Lean

- **The Python itself.** That it does what the definitions here say is for a reader to compare, and for the check to test.
- **Rounding.** The proofs are about exact numbers. The Python works with floats, and the check measures how far off that leaves it.
- **Which rule is used next** (the list of vertices to look at again in `_Reduction.run`), **which element is pivoted on, and which
  order is chosen.** The proofs hold for any. What they take as given is above, and the check makes sure of it.
- **How a state is packed into words, and the stacks** that stand for recursion in the two searches; and that the compiled functions do
  what the Python ones do.
- **When RePyability gives up**: `bdd.STEP_LIMIT`, and the simulation that takes over.
- **How `RBD` reads a diagram** and checks that it is valid, and how the script writes one for the calculator.
- **The calculator's reading and writing.** `Calculator.lean` reads the text, builds the diagram and prints the answer. That part is
  short and not proven.
- **Lean itself**: its kernel, which checks the proofs, and its compiler and its library of whole numbers, on which the calculator runs.
- **Everything else RePyability does with a diagram**: path and cut sets as answers of their own, importances, lifetimes, common-cause
  failures, capacities, and anything over time. A dependence between parts is outside these theorems.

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
- `RepyabilityProofs/Examples.lean`: small diagrams, worked through.
- `RepyabilityProofs/Axioms.lean`: what the theorems rest on.
