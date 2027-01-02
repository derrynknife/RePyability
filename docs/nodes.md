# How each node is worked out

Which nodes are worked out, and which are simulated? Each row below is a kind
of node, and each cell one of these:

- **Exact**: analytical. A formula, or a finite calculation such as a Markov
  chain, right to about the computer's rounding.
- **Numerical**: worked out too, by an integral or an equation that is solved in
  steps. It uses no random numbers, gives the same answer every time, and is held
  to the [accuracy standard](accuracy.md): within 0.1% over the range it states,
  or it warns or refuses.
- **Simulated**: only from random draws, so the answer has a standard error.
- **—**: there is no such value, or no analysis gives it.

A diagram is as good as its weakest node: one simulated node makes the whole
diagram's answer simulated, and one numerical node makes it numerical. To ask
about a diagram of your own, call `rbd.analysis_routes()`, which says the same
for every analysis, with the reason and the node behind it; for a diagram that
is not repaired, `rbd.is_analytically_solvable()` answers yes or no.

Some things are simulated whatever the nodes, as the answer is itself random: a
sampled history, or the spread of an outcome (the 90th percentile of next year's
downtime, say).

The tables are made from the package itself, and a test keeps them so. A fault
tree, a network and a phased mission have an `analysis_routes()` of their own.

<!-- nodes:start -->

## Diagrams that are not repaired

| Node | Reliability at a time | Mean life | How |
|---|---|---|---|
| **A single part** | | | |
| A life from surpyval (Weibull, lognormal, exponential, ...) | Exact | Numerical | The distribution's own formula |
| A life with units dead on arrival, or that never fail | Exact | Numerical | The same, with those shares |
| A mixture of lives (`MixtureModel`) | Exact | Numerical | The sum of its parts' formulas |
| A Royston-Parmar fit | Exact | Numerical | The spline's own formula |
| A degradation process, as the time to its threshold | Exact | Numerical | The process's own formula |
| A Bayesian fit (`PosteriorPredictive`) | Exact | Numerical | The formula, averaged over the fit's own draws of its parameters (which are the same every time) |
| A regression at fixed covariates, or in steps (`RegressionNode`) | Exact | Numerical | The regression's own formula |
| A regression along a covariate path (`RegressionNode`) | Numerical | Numerical | Its hazard, integrated along the path |
| A joint model's unit, given its readings (`JointNode`) | Numerical | Numerical | An integral over where its marker may go |
| A probability of failing (on demand) | Exact | — | The probability itself |
| `PerfectReliability`, `PerfectUnreliability` | Exact | — | 1 and 0 |
| A Markov component that is not repaired (`MarkovComponent`) | Exact | Numerical | A Markov chain of its states |
| A degrading part, exponential stages (`DegradingNode`) | Exact | Numerical | A Markov chain of its stages |
| A degrading part, any other stages (`DegradingNode`) | Numerical | Numerical | An integral over when each stage ends |
| **Standby (`StandbyModel`), cold or warm, with switches and starts that may fail** | | | |
| Every unit exponential | Exact | Numerical | A Markov chain of its units (a formula where they are alike) |
| Hot spares that always switch in, any lives | Exact | Numerical | *k*-out-of-*n* of the units' own lives |
| One unit running, any lives | Numerical | Numerical | An integral over when each unit is called on |
| Several running, spares alike, any lives | Numerical | Numerical | An integral over the units' lives, one place at a time |
| Several running, up to five spares that differ, any lives | Numerical | Numerical | An integral over when each unit that has failed did |
| Two or three running, more spares that differ (up to 16 with three) | Numerical | Numerical | Each life written as a sum of exponentials, or an integral |
| Four or more running, over five spares that differ | **Simulated** | **Simulated** | No exact or numerical method yet |
| Three or more running, spares that differ, one with a life that starts or stops all at once (a uniform's) | **Simulated** | **Simulated** | No exact or numerical method yet |
| Copies of one part on standby (`RepeatedStandbyNode`) | Numerical | Numerical | As the standby it stands for |
| **Load sharing (`LoadSharingModel`)** | | | |
| Every unit exponential | Exact | Numerical | A Markov chain of its units (a formula where they are alike) |
| Units alike, any lives | Numerical | Numerical | An integral over the ages at which its units fail |
| Units that differ, up to five of which can be lost | Numerical | Numerical | An integral over when each unit that has failed did |
| Units that differ, more than five of which can be lost | **Simulated** | **Simulated** | No exact or numerical method yet |
| **Structure** | | | |
| Series, parallel, bridges, any mesh, with capacities or none | Exact | Numerical | The diagram's logic, evaluated exactly |
| A junction, *k*-out-of-*n* or plain | Exact | Numerical | The diagram's logic, evaluated exactly |
| Copies of one part in series or parallel (`RepeatedNode`) | Exact | Numerical | Its part's reliability, to the power of the copies |
| A diagram inside a diagram (`NonRepairableRBD`) | Exact | Numerical | As its own parts are |
| A diagram inside a diagram, with a part that is simulated | **Simulated** | **Simulated** | As that part is |
| Common-cause groups (`BetaFactor`, `MGL`, `AlphaFactor`) | Exact | — | Summed over what each group's causes may do |
| Common shocks (`Shocks`) | Exact | Numerical | The shocks written into the diagram |
| Parts that need others (`FunctionalDependency`) | Exact | Numerical | What each needs written into the diagram |
| A diagram too cross-linked to work out | **Simulated** | **Simulated** | Rare: its logic has more steps than the limit |

## Repairable diagrams

| Component | Long run | Over time | First failure | How |
|---|---|---|---|---|
| **Life and repair** | | | | |
| Any life, any repair time (as a spec, a `UnitPlan` or a `NonRepairable`) | Exact | Numerical | Numerical | Long run from the mean times; over time a renewal equation (the textbook formula, where both rates are constant) |
| A fitted life, a mixture, a Bayesian or Royston-Parmar fit, or a degradation process | Exact | Numerical | Numerical | The same |
| A life at a regression's covariates | Exact | Numerical | Numerical | The same |
| A standby or load-sharing life that is worked out | Numerical | Numerical | Numerical | The same, of the life above |
| A standby or load-sharing life that is only simulated | **Simulated** | **Simulated** | **Simulated** | As the life is |
| A delay before the repair | Numerical | Numerical | Numerical | The same, the delay and the repair as one time |
| A Markov component (`MarkovComponent`) | Exact | Numerical | Numerical | A Markov chain of its states |
| A degrading part (`DegradingNode`) | Exact | Numerical | Numerical | As any life and repair |
| **Called on** | | | | |
| Fails on demand, at a rate of demands | Exact | Numerical | Numerical | As an exponential life, beside its own life if it has one |
| Fails on demand, at set times | — | Numerical | **Simulated** | Demand by demand; no long run, as the demands end |
| Fails on demand, on a plan that changes | **Simulated** | Numerical | **Simulated** | A renewal equation on the plan's own clock |
| Fails at once or never, with no demands given | **Simulated** | **Simulated** | **Simulated** | Give it a rate of demands, and it is worked out |
| **Repairs that do not make it new** | | | | |
| Minimal repair, in no time (Crow-AMSAA too) | — | Numerical | **Simulated** | Its life's hazard; no long run, as it goes on wearing |
| Minimal repair that takes time | — | Numerical | **Simulated** | Its age followed; no long run, as it goes on wearing |
| Imperfect repair, Kijima I | — | Numerical | **Simulated** | Its age followed; no long run, as it goes on wearing |
| Minimal repair, replaced at a set number of failures | Exact | **Simulated** | **Simulated** | One cycle, from new to its replacement: a formula for a Weibull life, numerical for any other |
| Kijima I, replaced at a set number of failures | Numerical | **Simulated** | **Simulated** | One cycle, from new to its replacement |
| Imperfect repair, Kijima II | Exact | **Simulated** | **Simulated** | Its age after many repairs: a formula for a Weibull life, numerical for any other |
| A fitted G1, ARA or ARI process | **Simulated** | **Simulated** | **Simulated** | Stepped by surpyval, one failure after another |
| **Planned replacement and service** | | | | |
| Replaced at an age | Numerical | Numerical | Numerical | One cycle; over time a renewal equation |
| Replaced on fixed dates (block) | Numerical | Numerical | Numerical | Followed from one date to the next |
| Replaced at given times | — | Numerical | Numerical | Followed from one time to the next; no long run, as they end |
| Replaced on condition, by age or by level | Numerical | Numerical | **Simulated** | Followed from one inspection to the next |
| Serviced at an age, which restores it partly | Numerical | Numerical | **Simulated** | Its age after each service is known: one cycle |
| Serviced on dates, which restores it partly | **Simulated** | **Simulated** | **Simulated** | No exact or numerical method yet |
| Replaced on a calendar policy | **Simulated** | **Simulated** | **Simulated** | No exact or numerical method yet |
| Replaced early when others stop (opportunistic) | **Simulated** | **Simulated** | **Simulated** | No exact or numerical method yet |
| Planned work done together (a maintenance group) | Numerical | Numerical | **Simulated** | Followed from one date to the next |
| Shutdowns of the system, or of a block | Numerical | Numerical | — | Followed from one shutdown to the next (no first failure with them yet) |
| **Hidden failures** | | | | |
| Tested, constant failure rate, tests in no time | Exact | Numerical | Numerical | The textbook formula |
| Tested, any life | Numerical | Numerical | Numerical | Followed from one test to the next |
| Tests that take time, or may miss a failure | Numerical | Numerical | Numerical | Followed from one test to the next |
| Tests that may last as long as the interval between them | **Simulated** | **Simulated** | Numerical | No exact or numerical method yet, but for the first failure |
| **Upgrades** | | | | |
| Another life from a set time | Exact | Numerical | **Simulated** | The old life up to then, and the new one from then on |
| The same, with planned replacement or tests, or the unit in service kept until it fails | Numerical | Numerical | **Simulated** | The same |
| **Standby and shared load, with repair** | | | | |
| A standby group, exponential units | Exact | Numerical | Numerical | A Markov chain of its units |
| A standby group, any lives | Numerical | Numerical | Numerical | For a pair, integrals over its cycles; for more units, a chain of stages |
| A load-sharing group, exponential units | Exact | Numerical | Numerical | A Markov chain of its units |
| A load-sharing group, any lives | Numerical | Numerical | Numerical | A chain of stages |
| Identical units given as one block, exponential | Exact | Numerical | Numerical | A Markov chain of its units |
| Identical units given as one block, that wear | **Simulated** | **Simulated** | Numerical | Draw them as components of their own, and they are worked out |
| **Parts that affect each other** | | | | |
| Common-cause groups, exponential members | Exact | Numerical | Numerical | A Markov chain of the group |
| Common-cause groups, exponential members, tests or repairs of any length | Numerical | Numerical | Numerical | The same chain, followed from one test to the next |
| Common-cause groups, exponential members, revealed failures, repairs of any length | Numerical | Numerical | Numerical | The same chain, with how far each life and repair has gone: for a few parts, else simulated |
| Common-cause groups, members that wear | — | — | — | Refused, as a rate cannot be split between causes then: use `Shocks` |
| Common shocks (`Shocks`), exponential members | Exact | Numerical | Numerical | A Markov chain of the group |
| Common shocks (`Shocks`), members that wear | Numerical | Numerical | Numerical | The same chain, with how far each life and repair has gone: for a few parts, else simulated |
| Parts that stop, fail or run on without others (`FunctionalDependency`), exponential | Exact | Numerical | Numerical | A Markov chain of the parts tied together |
| Parts that fail with others, that wear | Numerical | Numerical | Numerical | The same chain, with how far each life and repair has gone: for a few parts, else simulated |
| Parts loaded by others' failures (`Cascade`), exponential | Exact | Numerical | Numerical | A Markov chain of the parts tied together |
| Parts loaded by others' failures (`Cascade`), that wear | Numerical | Numerical | Numerical | The same chain, with how far each life and repair has gone: for a few parts, else simulated |
| **Crews and spares** | | | | |
| Fewer crews than jobs, exponential lives and repairs | Exact | Numerical | Numerical | A Markov chain of the parts and the queue |
| Fewer crews than jobs, more than 200,000 states (nine parts or more) | Numerical | Numerical | **Simulated** | The same chain without its longest queues, where that leaves next to nothing out; else simulated |
| Fewer crews than jobs, parts that wear, repairs all at one rate | Exact | Numerical | Numerical | In the long run only the mean of each life counts |
| Fewer crews than jobs, parts that wear | Numerical | Numerical | Numerical | The same chain, with how far each life and repair has gone: for a few parts, else simulated |
| Crews that take time to come | Exact | Numerical | Numerical | The same chain, with the delay in it |
| Fewer crews than jobs, asked for only after a delay | **Simulated** | **Simulated** | **Simulated** | No exact or numerical method yet |
| Crews that work shifts | **Simulated** | **Simulated** | **Simulated** | No exact or numerical method yet |
| A shelf of spares that may be empty | **Simulated** | **Simulated** | **Simulated** | No exact or numerical method yet |
| **Load and duty that change with time** | | | | |
| Runs part of the time, on a pattern that repeats | Numerical | Numerical | Numerical | Its running time as its clock |
| A duty plan that changes | **Simulated** | Numerical | **Simulated** | A renewal equation on the plan's own clock |
| A load or covariates that change | **Simulated** | Numerical | **Simulated** | A renewal equation, each unit's life by when it is put in |
| Any of those with planned replacement | **Simulated** | **Simulated** | **Simulated** | No exact or numerical method yet |
| **Structure** | | | | |
| Series, parallel, *k*-out-of-*n*, bridges, any mesh, with capacities or none | Exact | Numerical | Numerical | The diagram's logic, evaluated exactly on the parts' values |
| A diagram inside a diagram (`NonRepairableRBD`, `RepairableRBD`) | Exact | Numerical | Numerical | As its own parts are |
| A junction (`PerfectReliability`) | Exact | Numerical | Numerical | It never fails |
| A diagram too cross-linked to work out | **Simulated** | **Simulated** | **Simulated** | Rare: its logic has more steps than the limit |

<!-- nodes:end -->

In the first table, the *mean life* is the reliability summed over all time, so
it is numerical even where the reliability itself is a formula.

In the second table, the *long run* is the average availability and how often
the system fails; *over time* is the availability at a time, and the failures,
downtime and costs expected over a window; and the *first failure* is the chance
of getting to a time with none. The [README's table](https://github.com/derrynknife/RePyability#when-is-a-simulation-needed)
goes through the simulated cases one by one, and says which could be worked out
one day.
