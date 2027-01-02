# RePyability — project notes for Claude

Setup, branches, the checks a change needs, where tests go, pull requests,
deprecations and releases are in [CONTRIBUTING.md](CONTRIBUTING.md); read it
first. This file adds the internals and conventions it does not cover.

**Versions:** `repyability/_version.py` holds the version `dev` will
release; the latest published release is on PyPI
(`https://pypi.org/pypi/repyability/json`) and the CHANGELOG's newest
dated section. New work goes under the CHANGELOG's `[Unreleased]`. The
minimum surpyval is in `pyproject.toml` (0.36, the release it is built
and tested against).

## Architecture & scope

- **Distribution/lifetime fitting stays in surpyval, not RePyability.** surpyval
  (same maintainer) owns fitting failure/event data to distributions.
  RePyability *consumes* already-fitted surpyval models (and equivalents) as
  RBD node inputs; it does not implement its own data-fitting APIs. When a
  "from data to system reliability" workflow is wanted, do the fitting in
  surpyval and pass the resulting models in — do not add fitting logic here.

- **Visualization stays out of RePyability.** The Reliafy app (separate)
  handles plotting/dashboards/reporting. RePyability is the
  computational reliability engine; keep it free of plotting dependencies.

- **RePyability computes; Reliafy records.** RePyability's models work
  in model time (the models' own unit, from 0 or from a state: ages,
  phases and meter readings as numbers), and `repyability.schedule`
  connects model time to the calendar: recurrence rules (which dates),
  duty plans (how many operating hours by when), and forecasts through
  them (tasks on dates; failures and costs by calendar period). It takes
  dates, rules, plans, readings and a time zone as plain data and returns
  plain data; it never reads the clock, stores anything or knows a
  workspace. Reliafy (or any caller) holds the records (tasks, plans,
  readings as recorded, fitments, work orders, the asset hierarchy, RCM's
  records and workflow), decides what "today" and the time zone are,
  works out the state from the history (ages, last done, the recent
  rate), and turns the answers into screens and work orders. When Reliafy
  needs calendar or model-time maths, it calls RePyability. RePyability
  keeps the quantitative questions: RCM's per failure mode (run to
  failure, scheduled replacement, failure finding, on-condition, the
  options at a planned replacement), a failure's consequences at system
  level, and the probabilities a forecast is made of (expected failures
  and costs over a window from a state, and their distribution).

- **Maintenance and money are layered.** Each question has one home,
  and the layers above call the ones below rather than repeat them:
  - `repyability.value`: money. Discounting (one convention, continuous
    at a rate per unit of the clock the money falls on; a yearly rate
    converted in one place), escalation and real rates,
    `ValueSchedule`, the cost categories and the cash-flow table.
  - `repyability.maintenance`: a unit's plan and the single part's
    maths. `UnitPlan` (its life, repairs, tasks, `Prices`, and its own
    `salvage`, `escalation` and `retire_at`; a spec dict is its
    shorthand), the policies, and `NonRepairable`'s methods. The
    age-replacement EAC has one definition (`_options.cycle_eac`),
    which a diagram's component takes too. A plan is valued alone
    through its one-node diagram (`UnitPlan.diagram()`): there is no
    second single-unit route.
  - `repyability.schedule`: the calendar. Rules, duty plans and
    `CalendarContext`, which gives an analysis its calendar and each
    unit its duty plan. The duty plan belongs to the analysis, not to
    the plan or the diagram. What a task does to a part on its dates
    (`_on_dates`, for `failures_by_period`) is worked out in model time
    by `repyability.maintenance`, at given times (`_at_times`): a part
    inspected (`_inspection_counts`) and a unit serviced
    (`_serviced_counts`) are both one chain of renewals
    (`_renewal_chain`), whose counts live there alone.
  - `RepairableRBD`: only what belongs to the system. Its structure,
    system downtime and value, crews, spares, the site's shutdowns and
    common-cause groups. A node takes a `UnitPlan` (or its spec), and a
    life can be any model with a life's functions, a `NonRepairableRBD`
    included.

  What is still duplicated is listed in the maintenance README's
  "Layers" section, so that it goes rather than spreads.

- **Model behaviour belongs in surpyval too.** When a surpyval model
  misbehaves (its draws, means, densities or save format), raise an issue in
  derrynknife/surpyval rather than only working around it here. Keep any
  RePyability workaround small and list it below with its issue, so it can go
  once RePyability's minimum surpyval version (`pyproject.toml`) has the fix.

- **surpyval releases reach RePyability users at once.** surpyval is
  required with no upper bound, so its next release is what a fresh install
  gets. No automated run tests surpyval's `dev` (there is one automated
  test run, on the release pull request): before surpyval releases, run
  RePyability's tests against its `dev` by hand (`pip install
  "surpyval @ git+https://github.com/derrynknife/SurPyval@dev"`), and
  when they fail, fix RePyability (working with both the released surpyval
  and `dev`) and release that first. CI's `test (minimum dependencies)`
  job tests the oldest surpyval `pyproject.toml` allows (and every other
  dependency at its floor); raise that minimum,
  rather than keep code for older versions, once RePyability needs what a
  newer surpyval does.

## Code

- **Clean, simple implementations (#204).** Optimise through algorithms
  and data structures (complexity, exact methods, work not done, numpy,
  numba compiling the same plain algorithm), not machine-level tricks: no
  logic written out twice for speed, no second design of a computation
  that must agree with the first, no fast path that hands rare cases
  back, no speed constant that changes results. A compiled version
  follows the plain one's algorithm and shape; a better algorithm goes
  into both. If code needs a "keep in sync with X" note, simplify it
  instead.

- **Correct answers first, speed-ups second** (the maintainer, 10 Dec
  2026, on #670/#673). Work a value out by the textbook method, each
  value carrying only its own rounding, before making it fast; a
  speed-up is separate work and must give the same answers. No cap,
  clip or tolerance that changes a result is taken for speed.

- **`RepairableRBD`'s code lives in modules by analysis.** The class
  (`repairable_rbd.py`) keeps its constructor, its public methods (their
  signatures, decorators and docstrings, each calling a function of the
  same name), the hooks `RBD` calls, and the methods a test overrides on
  one diagram (`_crews_couple`, `_conditional_modules`). The work is done
  by functions taking the diagram, in `repyability/rbd/`: `_event_loop`
  (the Python loop and its streams), `_runs` (availability and cost runs,
  the twin, conditional runs, chunks and shards), `_curves` (each node's
  curve, the start states, `_settling`), `_windows` (values over time),
  `_long_run`, `_costs`, `_repairable_capacity`, `_repairable_importance`,
  `_ccf_groups`, `_crews`, `_intervals`, `_repairable_allocation`,
  `_spares`, `_repairable_uncertainty`, `_sensitivity`,
  `_repairable_routes`, `_requirements` (the `_require_*` checks) and
  `_common` (small helpers they share). A new analysis goes into the
  module of its kind, and its public method onto the class. Modules low in
  the imports (`_compiled`, `_tally`, `_timeline_runs`, ...) import these
  inside the functions that use them, as they import the modules above
  them.

- **Maintenance (#319) and schedules are built one use case at a
  time.** `repyability/maintenance/README.md` records the use cases in
  model time (`NonRepairable.failures`, the choice at a planned
  replacement, ...), and `repyability/schedule/README.md` those on the
  calendar (tasks on dates, rules, duty plans), each with who asks, what
  they know and want back, how it is solved, the hand-worked answer with
  today's methods, the checks and what was learned, before it is built.
  Add a use case there before the code that answers it, and add nothing
  no use case needs; the maintainer chooses which is next. The schedule
  module takes no clock reads (the caller passes dates), stores nothing,
  works in whole local dates for rules (time zones only for duty plans),
  and rests on python-dateutil's `rrule` behind its own types. Duty
  plans, rules and tasks are held to a reference of their own,
  `test_schedule_walked.py`: random ones, walked a minute at a time by the
  guide's words and not the code's. A new kind of duty, rule or limit goes
  into it.
- **When a task is due is worked out in one place**
  (`schedule/_task._Clock`, for tasks and packages alike), from when it was
  last due and last done. How far a visit may move and how long it may be
  left are `schedule/_windows.py`'s (each limit's window, and `past_limit`),
  and what has been put off, left out or started again `_changes.py`'s. The
  order in which the rules meet is in the guide ("Where several rules
  meet, the first of these decides").
  What lies past a forecast is `_beyond.py`'s: a duty that keeps a steady
  pace (`Duty`, by when the plan's own runs fall), and dates that repeat
  (`_Coming`). `test_schedule_walked.py` and
  `test_schedule_walked_packages.py` walk them visit by visit.

## Simulation engines and seeded results

- **A `RepairableRBD` simulation has two engines that must agree to the last
  bit**: the Python event loop (`_event_loop._replicate`) and the compiled
  one (`repyability/rbd/_kernel.py`, numba, the optional `fast` extra). A
  change to the loop's events, arithmetic or order goes into both;
  `test_simulation_engines.py` checks them against each other (run by CI's
  `test (with numba, ...)` jobs) and the Python loop against a reference
  written from the streams' definition. What the compiled engine does not
  simulate, `_compiled.unsupported` sends to Python: numba's own loop takes
  `numba=True`, as it also runs maintenance, inspections, repair crews,
  standby groups, nested RBDs, capacities (#155) and the shelves of spares
  of the system's own plain units (`_kernel._take` is `_shelves._Stock.take`,
  and the put-off task `_event_loop._put_off`: a change to either goes into
  both), while engines from
  other packages keep the plain-components contract. Inside `_kernel`, one
  loop (`_simulate`) takes every level's events, the system's and its
  nested RBDs' (#206), and keeps whether each level works up to date in
  one structure over every level (`_compiled._kept`; no table of states,
  #255). Per-event helpers there take few arrays: each array
  a call binds costs reference counting that numba cannot prune in a
  function this size, and passing the run's tuples to a function per
  simulation cost several times the loop (measured in #206).
- **A life on the diagram's clock** (`_covariate_schedule.ClockLife`: a
  covariate schedule's `ScheduledLife`, and a duty plan that changes
  over time, `_duty.PlannedLife`): what is left of a unit's life depends
  on when it is put into service (`life_left(t0, age, u)`, the loop's
  `_ScheduledComponent`), so it has no long run, and its values over
  time are `_clock_renewal`'s (below). A covariate schedule, and a virtual
  age on a plan, are the Python loop's alone (`_compiled.unsupported`
  hands them over); a plan's unit that keeps no virtual age draws its
  lives in operating time from its stream (`_duty.lives_streamed`), and
  numba's loop takes it, with `D` and `D⁻¹` at every draw site
  (`_kernel._operating`, `_inverse`, `_after`, written as
  `PlannedLife`'s arithmetic so the engines agree to the bit). A task counted in
  operating time on such a plan carries it as its `_Preventive.clock`
  (due in operating time, mapped back through the plan's inverse), and
  a test as its `_Inspection.clock`; a task at a shutdown keeps the
  stop's dates, and carries the plan as its `age_clock` for its
  `older_than` alone (UC-113); every age the loop keeps for such a
  unit (a virtual age, `operated`, a stop's opportunity, a state's) is
  in operating time (`ClockLife.operated_for`/`operated_between`, the
  identity but for `PlannedLife`, whose `D(t)` is `t` before 0). The
  engine always runs on calendar time; an analysis's
  `schedule.CalendarContext` gives each unit its plan. One exception: a
  duty plan's unit whose repairs and tasks take no time (a task counted
  in operating time) is its operating-time process seen through `D`, so
  the values over time take it as the curve of its one-node diagram with
  no duty, at `D(t)` (`_duty.time_change_blocker`,
  `_point_availability.TimeChangedCurve`). Any other such unit repaired as
  new, with nothing done to it but repairs, is `_clock_renewal.ClockCurve`'s
  from new: a renewal equation in when each unit goes in, whose kernel
  (`ClockLife.failed(since, to)`) depends on both times. A kind of life says
  there when it changes (`changes`, where its hazard may jump, `bends`, where
  it only turns), what repeats (`cycle`), what it is like at a time (`laws`,
  which size the cells) and what is not followed (`unfollowed`): a time at
  which the rate of failing jumps must be in one of them, or a cell spans it.
  Anything new that such a unit can have goes in `_clock_renewal.blocker`
  until the equation takes it (`on_clock` says whether one is left to the
  simulations).
- **A life along a covariate path** (`PathLife`) hands surpyval each unit's
  path with its points, or the breakpoints it was given, moved to the
  unit's ages (`on_ages`), and its lives are where `Hf_tvc` along it
  reaches `-log(1 - u)` to `PATH_RTOL` (1e-10), found by RePyability's own
  search (`lives_left`: many ages in one call, which surpyval's `qf_tvc`
  does not do for additive hazards). A jump or a kink with no breakpoint
  (`from_callable`) only surpyval can find: it is about 1e-10 out at the
  one and up to a few 1e-9 at the other (SurPyval #1918).
- **What falls at an operating time falls at the first moment the meter
  reads it**: a task, a test, a planned replacement or a fixed life due at
  40 h of running falls as the week's run stops, on Friday, not as the next
  starts. So a count of runs' starts is what the meter reads just before
  (`UsageForecast._since_start`), and a clock's reading is taken on the
  side of each date that the event is on (`TimeChangedCurve._own`). Two
  readings within `utils.vectors.ROUNDED` of themselves are one, running
  totals are summed by `vectors.running`, and a plan's time that only
  rounding tells from a whole second is that second
  (`_duty._on_the_second`, `_kernel`'s the same), so that ties are exact in
  both engines. A part dead on arrival fails on the day it is put in,
  whether or not the plant runs then (`_on_dates.dead_first`).
  `test_due_as_a_run_stops.py` holds these to dates worked out by hand.
- **Simulations take turns across threads (#216).** The event loop keeps
  a run's state on the diagram (`_run_state`, an `_events._Run`) and draws that cannot be
  streamed come from numpy's global RNG, so a run holds
  `repyability.utils.wrappers.SIMULATIONS`, a process-wide `RLock`:
  `_event_loop._run` (but a sharded run's parent, whose shards take it
  where they run, so a `shard_map` on threads cannot wait on it)
  and `numpy_seed`. New code that runs the loop or seeds the global RNG
  goes through one of these; threads that work for a run (numba's) must
  not take it.
  `test_threads.py` checks seeded calls on threads give their serial
  results.
- **`engine="auto"` loads the compiled loop, and never compiles it.**
  Compiling takes minutes the first time on a machine, so
  `_compiled.worthwhile` runs a long run compiled only when the loop is
  ready in the process (`compiled`) or in numba's cache on disk
  (`cached`, which reads numba's dispatchers' caches by names that are
  not public, for all three functions a run compiles: False whatever
  goes wrong in reading them); otherwise the run stays
  in Python and `_not_compiled` warns, once in a process.
  `repyability.warm_up()` and `engine="numba"` compile it. A test of
  what `"auto"` chooses sets `_compiled.cached` (and `compiled`) itself:
  a fresh checkout's cache is empty (CI's numba jobs fill it with
  `warm_up()` before pytest).
- **CI's plain test jobs have no numba.** A test that asks for
  `engine="numba"` skips without it (`pytest.importorskip("numba")`, or
  `needs_numba`), unless what it checks comes before numba is needed: a
  compiled engine refuses what it does not simulate first. A machine with
  numba installed runs neither way, so run such tests with numba hidden
  too, `importlib.util.find_spec("numba")` returning None and `import
  numba` raising `ModuleNotFoundError` (which `importorskip` needs).
- **`simulate_timelines`' histories are the event loop's, on every
  engine.** Both loops record them as they run (`_event_loop._replicate` with
  `_Context.history`; `_kernel._simulate` when given room to record, the
  system's own level only): each top-level
  component's changes, and each of the system's with the component that
  made it (#205: there is no other path to them), and each component's
  events as the loop counts them (`_events.TALLY_*`: failures,
  corrective actions, tasks and tests, those that change no state
  included; `Records.counted`, which `events_by_period` bins on a plan
  that changes). A change to what the
  loops record goes into both: `test_timelines.py` checks every engine's
  histories against each other and against `availability`. Each unit's
  age at the end (for a salvage by age in the runs) is the Python
  loop's `Block.ages`, and on numba's loop is worked out from the
  histories (`_timeline_runs._ages_at_end`: the last change up, or the
  last task in zero time; a tested unit's tests off line not ageing it;
  a duty plan's operating time): a change to what renews or ages a unit
  in the loop (`_event_loop._end_ages`) goes into it, and
  `test_end_ages.py` checks it against the Python loop's own, and
  numba's against Python's, to the bit. A virtual age is the loop's
  stand-in's (`_ImperfectComponent.age_at`), and a standby group's units'
  ages (`_StandbyGroup.ages`, laid out by `age_slots`) are the Python
  loop's alone (`_timeline_runs._python_ages`).
- **Capacity states are worked out in batches**
  (`_tally._CapacityRecorder.evaluate`): a simulation's in Python, a batch's
  compiled, so a state's capacity must not depend on what is worked out
  with it. It does not while every node works at one level (each
  probability is then 0 or 1, and every sum exact); with several levels
  each state is worked out on its own. Keep to that if the batching
  changes: `test_states_worked_out_together_are_each_on_its_own` checks it.
- **Engines from other packages** (`repyability/rbd/engines.py`) run what
  `_compiled.unsupported` allows and are handed the run's own objects (the
  `_compiled.Runner` arguments), so they may build on `_compiled`'s
  `_System`, `_Store` and `_structure` and on `_streams`' blocks. Keep those
  compatible, or raise `engines.API` (with a CHANGELOG entry) when an engine
  would have to change with them.
- **A conditional run (#189, `repyability/rbd/_conditional.py`, and
  `RepairableRBD._conditional_modules` and `_runs._modules_rbd`) simulates
  the modules alone** (`_conditional_modules`: the nodes
  `_curves._node_over_time` refuses, with their maintenance groups), as a diagram
  of their own (`_runs._modules_rbd`) whose streams are named as in the system,
  so its simulations are a plain run's; its tally keeps each simulation's
  cost beside its histories, on both engines. Given each joint state of
  the modules, the rest comes from `_windows._window` and `point_availability`
  with the modules held. A change to what makes a node need simulating
  goes into `_curves._node_over_time`, and anything that ties a module to the
  other nodes (crews, a group's `system_down`) must refuse in
  `_conditional_modules`. Changes at one instant are ordered as the loop
  orders them (`_conditional.paths`: failures, the stops they open, then
  restorations; a module's before the other nodes'): a change to that
  order in the loop goes into `paths` too. `test_conditional.py` checks
  each simulation's values against closed forms from its module's
  history, and the estimates against plain runs.
- **A run's means are exact or conditional by default (#187, #189).**
  `availability()` and `cost()` take the exact methods' expected values
  where they work them out (`_runs._exact_means`, as the controls of the system
  itself), and otherwise, where a conditional run applies, each
  simulation's expected values given its modules' histories
  (`_runs._conditioned_run`, the modules simulated again from the run's
  entropy); `availability_from_chunks` gives merged chunks the same
  (`_runs._default_means`). The simulations are a plain run's either way. A test
  that checks the simulation against the exact methods must run plainly
  (`control_variate=False`), or it compares the exact values with
  themselves.
- **A run's changes are put in time order by numpy alone (#201, #208)**
  in `repyability/rbd/_time_order.py`: `_net_by_time` nets the +1 and -1
  changes of state with one sort of integers, each time's bits above the change's
  sign (a time is never negative); `_by_time` sorts the capacity's (time,
  change) pairs, and the changes in how many systems can carry an
  unlimited amount, as complex numbers; `_capacity_totals` merges the two
  the first way. What is
  made of a time's changes is exact (whole counts, exact sums), so their
  order within a time does not matter. `test_time_order.py` checks each
  against its definition written out plainly.
- **A core's decision diagram has one search and one replay** (#202,
  #207): `bdd.search` and `shannon.replay`/`replay_gradient`, which numba
  compiles as written (`_bdd_kernel`) where it is installed and a core is
  large. Keep them to what numba compiles. Their plans and values are
  recorded (`tests/bdd_records.json`, by `tests/_bdd_cases.py`), and
  `test_bdd_records.py` checks both modes against the records; re-record
  only after a deliberate change of the plans.
- **Events at one instant are taken in a stated order
  (`_events._EventQueue`)**: by class (failures, then planned stops, then
  restorations: `_events.tie_class`, a group's event its unit's), then a
  shared cause's or a shutdown's before the nodes' (in the order first
  queued), then by the node's place in `components`. The Python queue
  keys its heap by `(time, rank, event)`, `rank` one integer; the
  compiled heap (`_kernel._push`, `_pop`) compares by the same key from
  an entry's node and kind (`_kernel._tie_class`), with no array more. A
  new kind of event takes a class in both; a node has one event in the
  queue that is taken, so the key orders every tie that matters. What
  copies the loop copies this order (`_conditional.paths`, the crews'
  chain's strikes, and `_windows._atom_groups`, the one place where the
  exact methods count what happens at an exact time: over a window, and in
  the long run through `_long_run._exact_terms`); `test_event_order.py`
  checks both heaps against the rule written out plainly, and the exact
  counts against closed forms. A standby group's own queue takes its
  units' events by the same classes (`_events._unit_tie`,
  `_kernel._group_next`). A unit put into service dead on arrival
  fails before the next is in, and one put in at a test waits for the next
  test (`Atoms.arriving`). So a curve that can fail at an exact time (0,
  for a unit dead on arrival, or a fixed length) gives that failure in its
  `atoms`, and its `events(x)` counts what comes before `x` alone: one
  that says nothing of 0 leaves the dead units out of its system's
  failures. **Times that only rounding tells apart are one instant**
  (`vectors.ROUNDED`): as the first event of an instant is taken, both
  loops put every other within it at one time, the last of theirs
  (`_EventQueue.at_one_time`, `_kernel._at_one_time`; a group's units,
  `_StandbyGroup._at_one_time`), and a schedule's `due` and `finds` look
  past, or from, the instant they are given. A change to the rule changes seeded results
  where events tie, and `engines.API`.
- **The random streams (`repyability/rbd/_streams.py`) define every seeded
  result** (#209): uniform `k` of simulation `r` is numpy's Philox's with
  the stream's key (from the entropy and the stream's name) and the counter
  `(0, r, 0, 0)` (`_philox`). Changing a stream's name, key or that
  definition changes seeded results: a behaviour change for the CHANGELOG,
  with `seeded_event_loop.json` re-recorded and the docs' quoted numbers
  updated. The layout (`first_rows`, `block_width`, `BLOCK_DRAWS`,
  `MAX_WIDTH`, a chunk's rows) only affects speed: `test_streams.py`
  checks it changes nothing.
- **The crews' chain is enumerated once and solved by sweeps**
  (`_crew_chain.Moves`, `_sweeps.Sweeps`): which transitions there are turns
  on no rate, so a diagram with a rate moved takes them over
  (`_sensitivity`'s `_REUSED`), and no probability is a difference. Past
  `MOST_STATES` its longest queues are left out (`_crews._cut_chain`): what
  that may put a probability off by is `CrewChain.missed` (the argument is in
  `_crew_chain`'s text), held to `_MAY_MISS` of the rarest event that a value
  turns on (`_crews._rarest`), times how far a start other than the long run
  is from it. What asks for each state by itself (`crew_states`, a capacity)
  calls `_require_whole_chain`. The long-run slopes in every rate come from
  one more solution (`CrewChain.slopes`, `_sensitivity._Waiting`). A life that
  wears is taken by its mean where `_crews._by_their_means` allows it, in the
  long run alone. `test_sweeps.py` and `test_crews_longest_queues.py` check
  these against whole chains and closed forms.
- **Parts that wear and affect one another have one chain, the first
  failure's, carried on through the system's failures** (`_worn_chain`, on
  `_any_lives`): components that share crews (`WornChain.of`, a `CrewChain` of
  the long run to all that asks for one) and those tied together or struck
  together (`_tied_chain.built_here`). An analysis never asks it for a rate: it
  gives what each state counts for and what each move counts for (`Columns`),
  and a member fails as often as the moves that fail it are made
  (`_ccf_chain.Moves`). A value is the second of the first two levels that
  agree to `RTOL`; over a sum, `paces` takes the level that the sum needs. The
  long run is judged by the chances that the members of a minimal cut set are
  down together, and state by state only for what asks for each (`each=True`).
  What is refused before anything is solved is in `require`; what does not
  settle is a `NotSettled`, and every such route says `may_refuse`
  (`_curves.worn_together`). What simulates by default does not take it over
  time (`slow_over_time`). `test_worn_chain.py` checks it against chains
  written out, integrals and the simulation, and the accuracy problems
  `parts_that_wear_and_need_others` and `crews_and_shocks_of_any_lives` against
  every state followed.
- **The values of one slope in such a chain are all followed alike**, or what
  each is off by would pass for a slope: from a diagram that follows the wear as
  the moved ones do (`_sensitivity._followed_alike`), at one level
  (`_worn_chain._SLOPED`), in the spans and steps of the first of them (`Ways`,
  `_any_lives.Paces`), and the life that is moved by as many exponentials, on
  the same pieces (`_exponentials._for_slopes`, `_Laid`). A new choice made on
  the way to a value (a size, a number of terms, a place to cut) goes in there.
  The directions that exponentials are made of come of roots found with nothing
  squared (`_exponentials._root`): of a square, the lesser ones are rounding's,
  other ones each time. Of those as large as what the pieces of ages are off
  by, others are kept each time too, so a slope's pieces are closer (`_SMOOTH`)
  and the directions cut where the next is far smaller; and the exponentials'
  mean is made the time's own, as the long run goes by it. The slopes are right
  to `_STAGED` of the value, and one that is less than a tenth of it says how
  close it is (`_warn_small`): `pairs_that_share_a_crew_moved` holds them to a
  closed form.
- **The repair crews' Markov chain (`repyability/rbd/_crew_chain.py`)
  copies the simulation's queue (`_events._Crews`)**: which waiting job a free crew
  takes, and how instant jobs pass through, and when a call-out crew
  (`call_out`) comes and goes: it is engaged exactly while a job more than
  the crews is under repair, so the chain's state needs nothing more. A
  change to one goes into the other; `test_crew_chain.py` and
  `test_call_out_crew.py` check the chain's exact values against the
  simulation. It takes common-cause groups in too (#251,
  `_crews._crew_causes`): a shared cause's strike is its members' failures
  one after another in the diagram's order, each as a failure of its own
  (`_crew_chain._enumerate`'s `failed`), which is the order the event
  queue takes failures at one instant in (see "Events at one instant"
  below), however many a cause strikes; `test_crews_ccf.py` checks it
  against the simulation. The chain can count a component's alike copies
  (`copies`: a state says how many are under repair and waiting, not
  which), for the redundancy allocation with crews
  (`_crew_allocation.py`, each design worked out whole from its chain,
  the search bounded by the unavailability with a crew for every job and
  the copies' prices); `test_crew_allocation.py` checks the counted chain
  against the chain of every copy, and each design against the diagram
  with its copies drawn out. Likewise a standby group's chain (`_standby_chain.py`) copies
  `_events._StandbyGroup`'s rules (switching, spares, repairs), checked by
  `test_repairable_standby.py`.
- **What waits for a spare has one set of rules** (`_shelves`' text): a
  failure waits down, work that is due waits with the unit running
  (`_event_loop._put_off`), an early renewal is not made without one
  (`_spare_for`), and a crew leaves a test whose spare is not in
  (`_test_over`). `_replicate` and the sub-systems' `next_event` both take
  them from there. A sub-system that shares a shelf with what is outside it
  goes in step with its parent (`_events._Step`); any other runs ahead to its
  next change. `test_spares_shelf_walked.py` walks the rules and
  `test_spares_shelf_levels.py` holds a nested system to the flat one.
- **Whether a job can wait for a crew is asked of the design's copies too**
  (`_crews._with_copies`): an allocation of spare units gives more jobs for
  the same crews, so an allocation asks `_crews_couple` of the diagram as it
  would find it, not of the one it was given.
- **A repair may wait for three things, each stated once**: its
  component's own delay (a spec's `"repair_delay"`), over before the job
  asks for a crew (`_events._Asks`, `_Crews.asks_at`); a free crew; and
  that crew's delay (`crew_delay`, a `call_out`'s `"delay"`), through which
  it is held (`_events._CrewDelays`). Where every job has a crew, the first
  and the repair are one time (`_repair_delay.time_down`), for the exact
  methods. The crews' chain follows an exponential or whole-shape Gamma
  crew delay as phases of the job (`_crew_chain.Job`). Working hours
  (`crew_hours`, `_events._Hours`: a shift's start is an event of the
  crews' own, for which the loop calls `_Crews.open`) are simulated, and
  delays and hours are the Python loop's alone. `test_crew_delay.py`,
  `test_crew_hours.py` and `test_repair_delay.py` check them. The named
  availabilities (`_availability_kinds`) are each the long run of a
  diagram with what the kind leaves out taking no time: a new thing to
  wait for goes into `_nothing_waits`.
- **What is delivered against a demand (`delivery`, `rbd/_delivery.py`) has
  one measure of a capacity against a demand** (`_measured`, by
  `results._meeting`, which `CapacityDistribution` takes too), weighed by the
  time spent at each capacity in each of the demand's steps: from
  `mission_capacity` at the steps' ends, so it is exact, numerical or refused
  as that is; from `capacity_distribution` in the long run; and else from the
  histories of `simulate_timelines` (`_run_totals`), each state's capacity
  from `_tally._CapacityRecorder`. It adds no event to either loop. The
  demand runs on the diagram's clock, so in the long run one that repeats is
  refused where the outages repeat too (`_repeats`): a new kind of schedule
  goes in there. `test_delivery.py` checks each against the others and by
  hand.
- **A storage is `delivery`'s and no part of the diagram**
  (`rbd/_storage.py`): a component's history does not depend on the tank, so
  one seed's histories do for every size, and nothing in the loops, the
  streams or a saved diagram knows of it. Each stage is the diagram from one
  end of it to the tank (`_Stage`), so that what both need (a
  `FunctionalDependency`'s trigger) is in both. `followed` takes many
  histories at once, from one change to the next (a component's, the
  demand's, the tank's running empty or full); the level is a straight line
  between them. With `"idle_ageing": False` a component's own history runs
  slower than the clock while its stage waits (`pace`, `reached`), which
  holds only where the history is the component's alone: a new thing that
  ties components together, or to the calendar, is refused in
  `_require_own_histories`. `test_storage.py` checks it against a line
  followed by hand in fractions, a published two-machine line and Gershwin's
  equations.
- **A planned replacement that a state has moved** (`NodeState(due_in=)`)
  is due when the state says, and the calendar's own dates follow
  (`_events.moved_dates`; `_events.due_on` makes a calendar's date one
  number however it is come to). One due now and not done yet (`due_in=0`,
  or a `since_scheduled` of the whole interval) is done at 0, unless the
  unit is down: the loop looks for it from before 0
  (`_event_loop._looked_from`), the curves start at it
  (`_curves._to_the_first`). A state's calendar is the Python loop's alone;
  `test_moved_replacement.py` and `test_due_now.py` check the curves
  against it.
- **The first failure's chain is the crews' chain, with how far each life and
  repair has gone beside it** (`_first_failure`, on `_crew_chain._enumerate`):
  a time with stages of its own (exponential, Erlang) is its
  `_phase_type.Phases`, and a diagram of these alone is solved in one matrix
  (`_first_failure._Absorbing`). Any other life or repair is followed over
  time by `_any_lives.AnyLives`: one under way at 0 by its own distribution,
  each later one as a sum of a few exponentials (`_exponentials.exponentials`,
  which nothing else takes), alike units counted (`_any_lives.places`). There
  is one builder of the states, and what the queue does (`failed`, `taken`) is
  the same for both, so a change to the simulation's queue still goes into it
  once. Values are worked out at one of `_any_lives.LEVELS` after another
  until two agree to `rtol` of the lesser of failing and not
  (`_any_lives.settled`). A tiny chance of lasting may be that of a few long
  lives, which their exponentials follow only so far: `AnyLives.tail` works
  out how far off that leaves it, which must be within half of `rtol`, and
  the level before is allowed what it is known to be off by.
  `test_first_failure_phases.py` and `test_first_failure_any_lives.py` check
  them against chains written out, integrals, the bracket and the simulation.
  Repairs of which a share takes no time are the time of the others
  (`_exponentials.begun`) and that share (`_crew_chain.Job.at_once`), by
  which the chain's moves divide; a unit given as down is in one of the
  others. `test_first_failure_at_once.py` checks them by hand. Common-cause
  groups go into it as into the crews' chain (`_crews._crew_causes`, given
  the members' rates), and a standby group's own chain (`_standby_chain`)
  beside it (`_any_lives.beside`, or the generators added over pairs of
  states);
  `test_first_failure_groups.py` checks both against the simulation.
- **The first failure with dates** (tests, block and age replacement) **is
  a chain followed from one date to the next** (`_first_failure_dates`, on
  `_joint_stages`): a component's part (`_Build`) copies the simulation's
  `_maintained_follow_up` and `_inspected_follow_up`, and a change to either
  goes into it. Its lives and repairs are in *stages* (`_exponentials.stages`,
  real matrices of the same reduction as `exponentials`), and one ended at an
  age has a second way out of them. A unit that has not failed since the start
  keeps its own dates (the kind `"dated"`), later ones come to their age at
  random (`"life"`). Planned work that takes the system down is no failure,
  and what fails meanwhile neither, so work that takes time joins every series
  factor in one chain (`Factors`). The levels raise the order of the
  polynomials rather than the number of pieces: what is seen of an age is an
  integral, which a high order gives in few states. `Joint` counts alike parts
  by keeping one state of each set that changing them places makes.
  `test_first_failure_dates.py` and `accuracy/first_failures_on_dates.py`
  check them; the latter's `InTurn` writes out what happens on a date, unit by
  unit.
- **A standby or load-sharing group of any lives and repairs is the group's
  chain with stages in it** (`_standby_stages`: `Staged`, whose places and
  steps copy `_events._StandbyGroup`'s rules as `_standby_chain` does, each
  life and repair in `_exponentials.stages`). It takes what the pairs' own
  methods (below) do not, which are asked first, so that their answers stay as
  they are; and it is a part (`part`) of the first failure's chain, for pairs
  too. Over time a small chance is right to a share of itself only if the
  lives are followed no further than the time asked for, so a curve is cut
  into spans of time (`_Span`), each worked out by itself at one of the
  `LEVELS` after another until two agree, all within one budget of work.
  That may take a minute, so what simulates by default does not take it
  (`_curves.slow_over_time`: a run's means, `compare`, `delivery`,
  `maintenance_effect`, costs and events by window), and a new default that
  prefers worked-out values asks there too. A
  block of identical units with a crew each is left to its units drawn out,
  whose own curves are closer. `test_standby_stages.py` holds it to the chain
  of exponential units, the pairs' methods, a chain with every unit told apart
  and the simulation; `accuracy/standby_groups_that_wear.py` to every state
  followed.
- **Units of a group that differ are worked out by when each has failed**
  (`_by_failures.ByFailuresSurvival`, for a `LoadSharingModel` and for a
  `StandbyModel`'s spares, `_unlike_groups`; up to `Points.most` failures
  before the last, by when more would take hours): how old each unit is
  follows from those times alone, whichever units they were. A group gives
  its units' ages at given times of failing (`_Bound`, `Ages`) and nothing
  else; the sum over who fails when (`with_unit`), the points
  (`_by_failures_places`) and the curve over time (`_by_failures_curve`) are
  every group's. A density that starts all at once is what goes wrong: a
  unit's guaranteed period is bound by the failure that it makes possible
  (`Case`), its age since it may fail is given as itself (`since`,
  `since_first`: a difference of two ages has no digits there), and a new
  kind of group must give those exactly. That the density adds up to 1 is a
  check of the whole, and what tells how close it is is that two orders of
  points agree. `test_unlike_groups.py` holds it to chains, independent
  units, integrals written out and the draws.
- **A cold standby pair of lives or repairs that are not exponential
  copies the same rules** (`_events._StandbyGroup`: a cold spare does not
  age and is switched in as new, a repaired unit fills the empty position
  or waits, and after a failed switch the spare waits on while the failed
  unit is repaired and operates again): with one repair at a time it regenerates whenever a unit
  fails with the other ready (`_standby_cycle.py`: the long run from one
  cycle, and from new a renewal equation on a grid, a `PairCurve`, two
  equations solved together with a switch that can fail); with
  both repaired at once it is a Markov renewal process on the other
  unit's elapsed repair in the long run (`_standby_both.py`), and over
  time on what it has left (`_standby_both_cycle.py`, UC-205). A
  change to the group's rules goes into each: `test_standby_cycle.py`,
  `test_standby_window.py`, `test_standby_both.py` and
  `test_standby_both_window.py` check them against the chain of
  exponential units, closed forms and the simulation.
  A warm pair (a spare ageing at `dormancy_factor`, failing in standby,
  switched in with the life it has used) with one repair at a time is a
  Markov renewal process on the operating unit's used life each time a
  repair starts (`_standby_warm.py`, the long run); with a switch
  that can fail it has a second family of states, a unit starting to
  operate with the spare waiting on at the life it has used (after a
  failed switch the spare goes on ageing through the repair):
  `test_standby_warm.py` checks it the same way. With both repaired at
  once (`_standby_warm_both.py`, the long run) the second family is
  a unit starting to operate, new, with the other some time from the
  end of its repair (a repair's time is drawn when it starts, as the
  loop draws it), followed on a finer grid of the repair's range, and a
  switch that can fail adds the first's third (UC-207):
  `test_standby_warm_both.py`. Over time, with one repair at a time and
  a sure switch, a warm pair goes from one run of its operating unit to
  the next by how long each lasts (`_standby_warm_window.py`, UC-206:
  `test_standby_warm_window.py`). What pairs over time share is in
  `_lagged.py`: renewal equations whose starts are of many kinds, each a
  time apart. A new arrangement gives its kinds of start and the chance of
  each after each, and no grid of its own.
- **A `MarkovComponent` (`repyability/rbd/markov_node.py`) rides the
  standby groups' rails in a `RepairableRBD`**: it is in `rbd._standby`
  as `_events.MARKOV` (key `"markov"`, one unit), so whatever handles or
  refuses a group of units handles or refuses it; where a group's chain
  is built from its units' rates, `_long_run._group_chain` gives the
  component's own (its generator, long-run distribution, up states and
  failure rates), and `_curves._standby_curve` follows it from its
  `start` with a vector more for its down states (#237) and one for each
  working state (its capacities, as a `DegradingNode`'s stages). The
  loop's `_events._MarkovUnit` draws what the chain states: an
  exponential time in each state at its total rate out (`SOJOURN`), the
  next state by the rates' shares (`MOVE`), the state at 0
  (`MARKOV_START`); a failure is a move from a working state to a failed
  one. A change to one goes into the other: `test_markov_component.py`
  checks the chain against closed forms and a matrix exponential, and
  the simulation against the chain. A site that reads a group's units
  (`arrangement.units`, its life's rate) must branch on the key. Where it
  is at 0 is `_starting(now)`'s to say, for the chain and the loop alike:
  its own `start`, its long run, or the state that a `NodeState(state=)`
  names (`_placed` checks it). numba's loop takes one too
  (`_compiled._chains`, `_kernel._next_move`), its state in bits of the
  capacity trace (`_state_bits`, which count towards `MAX_TRACED`), but
  for one that may start failed or whose state is named; so what the
  Python loop draws of it, and in which order, goes into both. As the
  `"reliability"` of a spec it is a life with stages, as a
  `DegradingNode` is (`stage_probabilities`, `stage_fractions`).
  `_markov_chain.py` is what it shares with a whole system given as one
  chain (`MarkovModel`): the checks of what is given, the long run and the
  mean times by taking a state away at a time, which subtracts nothing,
  and each value's slope in a rate, as a derivative and not a difference.
- **A phased mission's Markov chain (`repyability/rbd/_mission_chain.py`)
  copies the simulation's take-overs** (`_mission_runs._take_over`,
  `_call_on`, `_after_standby`, `draw_switches`): spares called on in the phase's
  order, each starting if alive and it starts on demand (one outcome per
  spare and phase, so a spare stood down after starting starts again),
  the ones not needed stood down latest first, idle spares failing at
  their dormancy, every live spare idle again at a phase's start. A
  change to one goes into the other: `test_mission_standby_chain.py`
  checks the chain against closed forms, the decision diagram and the
  simulation.
- **A phased mission's chain copies the simulation's repairs too**
  (`repyability/rbd/_mission_repairs.py`, `PhasedMission`'s
  `repairability`): a repaired block is under repair from its failure
  and then new, whatever the phase; the mission fails at the first
  instant the phase's diagram is down, and at a phase's start if it is
  down then; at one instant failures come first, then a phase's start,
  then restorations (`Repairs.restore`: strictly before the failure and
  the phase's end). With blocks on standby too (UC-150), one back from
  its repair is idle again with a new chance of starting; any other runs
  again, unless a spare is running in its place, when it waits, the first
  to be called on; a spare that fails idle is repaired from when it is
  found (`_mission_repairs`' docstring states the rules, and both loops
  are `_mission_runs.play`). The chain (`_mission_chain._Phase.moves`'
  repair moves, `entered`, `resolve`, the `UNSEEN` state) follows the
  same rules: a change to one goes into the other. A repaired member of a
  group is refused. `test_mission_repairs.py` checks the chain against
  chains written out and `first_failure_sf`, the simulation against the
  chain, the order at one instant, and that missions without repairs play
  as they did (recorded); `test_mission_standby_repairs.py` holds the
  simulation to the guide's words played one mission at a time, and the
  chain to closed forms.
- **A mission's and a campaign's ranges draw their models as a
  diagram's do** (`_mission_uncertainty`, UC-151, through
  `_repairable_uncertainty`'s functions, which read its `Models`), and
  work each draw out exactly as the mission's own value is: a value that
  would be simulated is refused.
- **How much a phase uses a block is its running clock's to say**
  (`repyability/rbd/_mission_settings.py`'s `Clock`, and `DemandClock`
  for a block some phase calls on so many times, `MissionPhase.demands`):
  the exact values, the standby chain, the repairs, the groups and the
  simulation all read a block's age through it, so a rule about ageing in
  a phase goes there alone. A probability of failing called on so many
  times is written as an exponential life counted in demands
  (`on_demand`). `test_mission_demands.py` checks it against missions
  worked by hand, every outcome enumerated and the simulation.
- **A block may be dead on arrival until a phase has run it.** The first
  phase to run it finds that out, on that phase's model, unless the phase
  guarantees it, which spares it (`PhasedLife`'s base is 0 at that phase
  alone, `Life.outcomes` says it has not failed before it). The simulation
  (`_mission_runs.State.fresh`) says the same, and draws one more uniform
  for a block whose units share an end (`Life.shared`: dead on arrival, a
  probability, a fixed time, never), which says how much of the hazard each
  had left there. `test_mission_phase_states.py` holds every way of playing
  a mission to closed forms.
- **A phased mission's common-cause groups are written into its
  phases' diagrams (`repyability/rbd/_mission_ccf.py`)**: each shared
  cause a component `("cause", members)` after every place of each
  member it fails, in every phase that uses the member, its life an
  exponential (`Shocks`) or the members' model at the cause's share of
  its hazard (surpyval's `hr`, a rate split; a probability split is
  refused). From there the mission is the one written out, for every
  analysis; it keeps the components as given (`_given`) for its levers
  and saves the phases as given. `test_mission_ccf.py` checks it against
  the diagram with the group and closed forms.
- **A campaign's rules are stated once, in
  `repyability/rbd/_campaign_play.py`** (#628, UC-77): nothing feeds
  back (every mission of every leg is flown whatever has failed, so one
  operating clock serves every member), a failed unit stays failed until
  swapped or repaired, a leg that draws on the stock swaps before its
  first mission and after each, the places served in the campaign's
  order, and a leg with a `repair_time` (UC-83) then repairs in the
  window before the next mission, each member's crew one job at a time.
  A new unit (of age 0 at the start, or fitted since) may be dead on
  arrival: a failure of the leg that fits it, which gives way at the next
  swap or repair, not at the one that fitted it.
  `play` takes many campaigns at once, each place's unit as when it was
  new and when it fails; `Campaign.hand_off` is `play` on one campaign
  whose failures are given. Whatever else plays or works out a campaign
  goes through it or is checked against it. `test_campaign.py` checks
  the hand-off. The exact values (`_campaign_exact.py`) hold only where
  nothing they work out feeds back: the completion where nothing is
  swapped (each leg its last mission with the others' time before it,
  the legs one `PhasedMission` of lives `FromAge`), and the failures,
  states and stock a place at a time (`_line`, which copies `play`'s
  swaps and repairs for one place: a change to when a leg swaps or
  repairs goes into both; repairs only where `alone` finds none can
  overrun, by the same subtraction `play` makes). The expected missions
  completed (`missions_completed`, UC-86) walk the same lines
  (`_walk`, of which `_line` is the whole walk) mission by mission, the
  places together: each place's units at a mission's start, ages and
  chances, a `Mixed` life, and the mission a `PhasedMission` of those
  lives, so it copies `play`'s swaps and repairs through `_line` and is
  exact where `failures` is.
  `test_campaign_exact.py` checks them against closed forms, the
  mission of every phase of every flight, UC-77's hand-worked numbers
  and a simulation written out there; the routes are held to the
  methods on `catalogue.campaign_kinds()` (`CAMPAIGN_CALLS`), and a new
  method needs a row in the capability matrix as `Campaign.method`.
  The simulation (`_campaign_runs.py`, `method="simulate"`) draws each
  place's life given its age and each new unit's (`_sampling.lives_left`)
  from one generator of the seed, in `play`'s order, so a change to that
  order changes seeded results. It keeps nothing on the campaign: the
  same seed draws the same campaigns for each of the three methods, and
  a campaign's legs, members and stock can be changed between calls.
  `test_campaign_simulation.py` checks it against every exact value,
  closed forms for a kit two places share and UC-77's plain simulation.
- **A mission programme's rules are stated once, in the text of
  `repyability/rbd/_programme_play.py`** (UC-153 to UC-155), which plays
  many programmes at once, each flight by the phased missions' own player
  (`_mission_runs.play_from`). `_programme_exact.py` counts the parts used
  where every mission is flown (`spares_demand`), each place a renewal
  process on its own missions, and copies the landings' swaps and tasks.
  `test_programme_walked.py` plays random programmes one thing at a time by
  the rules' words, and holds both to that.
- **A fault tree's dynamic gates over repaired events have one statement
  of their rules, `_ft_repairs.Rules`** (UC-160 to UC-163), which the
  Markov chain of exponential events (`PartChain`) and the simulation of
  any others (`histories`) both ask; where nothing is repaired the gates
  are `_ft_dynamic`'s, worked out from when their inputs occur. Repair
  crews are a `RepairableRBD`'s (`_events._Crews`): a change to that queue
  goes into `Rules`. `test_fault_tree_repairs.py` checks both.
- **A component at several levels is steps in a fault tree**
  (`_ft_levels.py`, UC-164): being at a level or worse is the AND of being
  at each level above it given the one before, each step an independent
  event. `FaultTree.events` is what was given, and `_leaves` what is
  evaluated: whatever works a tree out reads the second.
- **A `StandbyModel`'s rules are stated in its draws (`_played`, and
  `_random_warm` and the cold samplers where no spare may fail on
  demand)**: the first `k` units left operate, a waiting spare ages at
  `dormancy_factor` and is passed over once dead, and a spare reached
  alive is switched in (a failed switch ends the arrangement) and then
  starts (or is lost, and the next is tried). The exact and numerical
  methods copy them: the Markov chain of exponential units
  (`_markov_standby.py`), one unit operating at a time
  (`_dependent_lifetimes.InTurnSurvival`), spares all alike, cold or
  warm (`AlikeSparesSurvival`: one place at a time, which
  `docs/proofs/lean`'s `WarmSpares` proves; `served_probabilities` for
  cold spares of different chances), and spares that differ: two or three
  operating, of lives that end evenly
  (`_by_exponentials.ByExponentialsSurvival`, each unit's life as a sum of
  exponentials of its own, which `Formula` proves can come as near as is
  wanted; how near it came is told by the next closer level, and
  `test_by_exponentials.py` holds it to the others), any others with up to
  five spares (`_unlike_groups.UnlikeSparesSurvival`, by when each unit has
  failed), and two operating with more (`_rounded_ends.RoundedEndsSurvival`:
  when the running units end, rounded to a grid; `RoundedEnds` proves the truth
  lies between the ends rounded down and up, which its test holds it to). A
  change to one goes into the others (and the draws' rules into
  `WarmSpares.lean`, `RoundedEnds.lean` and `ByFailures.lean`):
  `test_standby_cases.py` checks the chain against closed forms, the
  numerical methods against the chain, and each against the draws (#339).
- **A common-cause group's chains (`repyability/rbd/_ccf_chain.py`) copy
  the simulation's causes** (`_events._Cause`, `_event_loop._strike`, #158): each cause, a
  member's own or a shared one, strikes at its share of the failure rate
  and fails the members it names that are up, at once; with tests that can
  miss, one coin for all the failures it makes. A change to one goes into
  the other: `test_ccf_over_time.py` checks the simulation against the
  chains over time. A chain counts how many of each *kind* of its members are
  down (`_ccf_states.Kinds`, `_ccf_groups._kinds`: those alike in all that it
  goes by, their rates, tests and start), and not which, as the causes treat
  them alike: so anything new that tells two members apart goes into what
  `_kinds` is given, or they would be taken as one. A group of one kind is read
  as the chance of each number of them down (`NumbersDown`), any other as that
  of each combination (`GroupStates`). `test_counted_ccf_groups.py` holds them
  to closed forms and to members told apart. An allocation's copies of a member
  are counted by the same class (`copies`), which holds for a `BetaFactor`'s one
  shared cause: `test_ccf_allocations.py` checks them against the chain of
  every copy.
- **A `Shocks` group's causes are the simulation's shared causes at
  rates of their own** (`_ccf_groups._shared_causes`, from
  `Shocks.causes`): every set of members a shock can fail, a single
  member's too, each a `_Cause` on the cause streams, while a member's
  own life is its own model's (`_own_rate` is None). A cause names its
  members in the group's order; a strike's failures are then taken in the
  diagram's order, as every failure at one instant is. For exponential
  members the chains copy them (`_ccf_chain.causes` given each member's
  own rate, `_ccf_rates` giving a tuple of them, and of repair rates): a
  member's own cause is its life's and the shocks' that fail it alone,
  the shared ones the shocks' at their own rates, so a rate-split group
  stays the special case, bit for bit. A member's own values
  (`node_availability`, its spares, its frequencies) are those of a unit
  of the exponential life at its total rate
  (`_requirements._own_failures`, a view of the diagram with the group
  left out); members of other lives are simulated. A strike fails a
  member before its own failure or task, cancelling what it had pending
  (`_pending_event` too, for a maintenance group's stops), and tells a
  member that keeps a virtual age the operating time it ran
  (`_ImperfectComponent.struck`, from when its life started, which
  `_clock` records): so scheduled maintenance, imperfect repair and
  maintenance groups on members are simulated. From a state, a member of
  a life of its own takes the strikes `_past_strikes` draws, as one of a
  split rate does. A `NonRepairableRBD` writes the same causes into its structure
  (`shocks.written_shocks`) and is from then on the diagram written out;
  it saves the diagram as given (`_given_args`). `test_shock_nodes.py`
  and `test_repairable_shocks.py` check both.
- **What needs what is stated in one place** (`rbd/dependencies.py`,
  UC-181: `FunctionalDependency`, and the rules in the module's text). A
  dependent is in series with what it needs, wherever it is drawn
  (`written`), so a dependent that `"runs"` on is structure alone. One that
  `"stops"` or `"fails"` is not independent of its trigger: each set of
  components tied together is a group with a chain of its own
  (`_tied_chain.TiedGroup`, built as the crews' is). So ask
  `rbd._joint_groups` (the common-cause groups and the tied sets) wherever
  the question is whether components are independent, never
  `rbd.ccf_groups`. `test_dependencies.py` checks it.
- **A common-cause group's chain with tests and repairs that take time
  (`_ccf_chain.Tested`, #220) copies the simulation's inspections** too
  (`_event_loop._inspected_follow_up`, `_event_loop._inspected_next`, `_event_loop._strike`): a working member
  is off line for its test, unaged and not struck; a failure found is
  repaired once the test is over; a test in a member's own test or repair
  is not done. A change to one goes into the other: `test_ccf_timed.py`
  checks the chain against the simulation, and against the members' own
  model (`_hidden_tests`) where no cause is shared. Over a window, a
  member's test that takes time is a planned outage of the system at an
  exact time (`OverTime.jump_times`, which `_windows._atom_groups` counts
  from the chain just before and at it, as a node's scheduled outages),
  and the chain's bends (`OverTime._bends`: the tests, the fixed ends,
  geometric offsets at an exponential length's scale, and the ends of a
  general length's pieces, `_Episode.knots`) are the integrals' pieces'
  edges. A test or repair of any other
  length (#106) ends at a rate that varies with the time since the
  member's test (`_ccf_chain._Episode`): the chain is followed on pieces
  of that time (`_Hidden.advance`), each at constant rates that keep the
  member's own chance of being in its test or repair exact at the knots,
  the knots halved until a constant rate follows it within each piece
  (`_refined`); it needs each test and repair over by the next test (but
  for `TAIL`). What is known of a group's members before 0 is said in one
  place (`_ccf_groups._past`: put into service, last known up, found failed),
  and a group started from their states is the causes followed from the
  earliest time one was last known up, keeping at each test what agrees with
  its finding (`_Hidden.started`): what was found of one says how likely the
  others have failed. The simulation draws each member's own cause's life
  from when it was last known up, and which members the shared causes have
  struck from the same function on a chain of those causes alone
  (`_ccf_groups._struck_before`, one draw a group of the `CAUSE_START`
  stream). `test_ccf_findings.py` checks both against the causes counted out,
  and `test_ccf_general.py` what follows from there. The long run is
  the period between tests repeated until its largest relative change stops
  falling (`OverTime._until_it_repeats`): settled if that is under 1e-9, and
  refused by name if it is not, never a period taken as the last. The step
  matrices' rows are kept as shares that add up to 1 each time they are
  squared (`_shares`), or what the squaring rounds off grows with the
  periods.
- **A tested unit's numerical model (`repyability/rbd/_hidden_tests.py`,
  #159) copies the simulation's inspections** (`_event_loop._inspected_follow_up`,
  `_event_loop._inspected_next`): a test takes a working unit off line without ageing
  it, a failure is repaired once its test is over, the tests in a repair
  are not done, and a failure a test misses waits for the next full test.
  A change to one goes into the other; `test_hidden_failures_timed.py`
  checks the model against the simulation. A unit is up, failed (down
  unplanned: unseen, in the test that finds it or in its repair) or,
  working, under test (planned), and the model gives each of the three as
  itself (`_values_at`, `failed_profile`), so that a small chance of the
  second is never what is left of the third. A unit's failures are one
  curve between the grid's points as on them (`_failed_at`): its
  long-run means are that curve's means (three Gauss points between the
  times it bends at, `_within`) and its rate of failing is the curve's
  rate of change, so a change to how the failures are read between the
  points goes into all three at once. The first unit is followed on its own
  life, as its guaranteed time may end anywhere in an interval: exactly where
  its tests take a known time (`_OfAge`), by tables where they vary
  (`_OfTests`), and every such curve gives that time as a break. Units put in
  later are followed by their age too, where tests and repairs both take a
  known time (`_PutInLater`, which takes out of the walk's table exactly what
  the walk put there); where either varies, what they do just after theirs is
  warned of (`_near_a_guarantee.checked`: the one warning for chances, rates
  and slopes, wherever in a diagram the unit is). A unit's age at a time is
  worked out from the time since the test, and one date by one sum
  (`_put_in`), or it falls on the wrong side of the date. New units' failures
  on the grid, and those of them that still work, come from `_Restart.failed`
  and
  `_Restart.lasting` alone, for the walk and the exponential chain both
  (`_Setup.put_in`: a density quadratic across each cell, which keeps its
  probability, mean and spread, against the life's CDF, or its survival
  function, integrated over each cell of ages; exact ages from a fixed
  time; a finer grid over the first cells from where they start), and the
  walk takes the same units on to the tests after (`_Restart.spread`):
  `test_a_weibull_unit_in_its_repair_against_its_series`
  and its neighbours check them against a Weibull unit's series written
  out. How long a test and the repair after it take together is worked out
  as itself (`_two_times`, right to 2e-5 of itself in both tails), never
  read off the interval's grid; a test's random time taken as masses on
  the grid is spread too much, which `_Setup.failed_after` takes off
  (`_shares`' `bend`); and the grid resolves an early first test
  (`_STEPS_TO_FIRST`). `test_two_times.py` checks the first against closed
  forms.
- **Replacement on condition by level's numerical model
  (`repyability/rbd/_level_replacement.py`, #271) copies the simulation's
  inspections** (`_event_loop._condition_next`): a working unit's level is
  measured at every multiple of the interval, a unit at or past the level
  is replaced (taking the replacement's time), an inspection in a repair
  or replacement is not done, and a unit put into service starts at `y0`.
  Started from a state, the unit up at 0 is at its measured level (`y0`
  if new), which `LevelModel._head_levels` takes to the first inspection.
  The level's law between inspections is surpyval's
  (`level_at(..., given_survival=True)`), which the simulation draws by
  its quantile function; the grid of levels takes differences of
  `_degradation.level_below`, the same law broadcast over arrays, and
  `test_level_replacement.py` checks the draws invert it and the model
  against the simulation.

## How each analysis is computed

- **Whether a number is wrong is settled by `docs/accuracy.md` alone**
  (the maintainer, 23 Dec 2026: every review found wrong numbers because
  each one moved the standard). A result in its range is a fault when it
  is further from the right answer than the standard allows (0.1%) and
  RePyability said nothing. A review runs `python -m
  repyability.tests.accuracy --drawn N --seed S` over seeds of its own and
  adds problems to `repyability/tests/accuracy/` for what it does not
  reach; it reports misses of the standard, and never something closer as
  a fault. A new result comes with its problems (`coverage.py` lists every
  result; its `NOT_YET` only shrinks), whose right answers never come from
  RePyability's own code: `chain.py` follows every state of a system of
  exponential stages, `transform.py` a repaired unit of any life,
  `by_age.py` a unit replaced at an age, `on_a_lattice.py` one whose times
  are of any kind. CONTRIBUTING's "The accuracy
  standard" has the rules.

- **A `RepairableRBD`'s junctions are folded out of its structure.** A node
  given `PerfectReliability`, or a spec whose life never fails
  (`_model_utils.always_works`: that, or a probability of failing of 0), is
  no component: `RBD._decomposition()` folds
  it in as always working (`modular.fold`), so whatever evaluates the
  structure (the curves, the long-run values, both simulation engines, the
  timelines, the path and cut sets) never sees it. Evaluate the structure
  through `_decomposition()`, not the graph, so that this holds; only the
  capacity analysis's reduced diagram (`flow`) keeps the junctions, and
  `_capacity_arrays` passes them as working. `test_junctions.py` checks
  every public method against the same system drawn without a junction.

- **Identical components share one curve** (`_curves._availability_curves`,
  `_curves._curve_twin`): a unit's curve follows from its state at 0 and what
  `_curves._rests_on` lists, its life and repair models, its schedule, its
  tests and its upgrade, field by field, so that a new field counts at once.
  Anything new that makes a unit's curve depend on more (a group, a
  coupling, a calendar) must leave it out there or in `_curves._plain_unit`,
  or two units would be given one curve that is only one's:
  `test_identical_components_share_one_curve` checks the shared curves
  against a curve each. The analyses that rebuild a diagram with a lever
  moved or models drawn rest on the same rule: within
  `_keeping_curves`, a rebuilt diagram is handed the curves of the plain
  units it has with the very same models (`_curves._kept_for`), each
  standing only for building the same curve again, so the values do not
  change (`test_a_unit_left_as_it_is_has_its_curve_built_once`, and on
  every catalogue diagram
  `test_every_diagram_s_tornado_over_time_is_the_same_kept`). A diagram
  handed curves keeps them for as long as it lives: it must be one the
  analysis rebuilds and drops, never one handed back to the caller.
  Two models are the same by `NonRepairableRBD._same_model`, which goes by a
  distribution's name and its parameters: a model of its own class that has a
  name and no `params` (a `_repair_delay.DelayedRepair`) is compared there by
  its parts, or two units that differ in them would share a curve.

- **Whether components keep in step for ever is asked in one place**
  (`rbd/_in_step.py`). The long-run values take the components as
  independent, which chance makes them unless their cycles are of fixed times
  alone. The long run's grid (`_long_run._long_run_cells`) asks there, and a
  public call warns once: a new kind of cycle goes into `_keeps_step`, a new
  calendar into `_on_calendar`. Over a window the events of a unit whose every
  cycle lasts the same come at exact times
  (`_point_availability.FixedCycleCurve`), counted with every other's.

- **A plain unit's curve is its closed form, or its renewal grid with
  early grids.** A component with an exponential life and an exponential
  or instant repair, and nothing else (new at 0, or up at any age; no
  maintenance, tests or stages), has an
  `ExponentialCurve` (`_curves._closed_form_curve`, from
  `_closed_form_rates`): its probability of being down the closed form,
  its availability one less it, and its expected failures exact, whatever
  times are asked.
  Anything new that makes a unit more than its two rates must make
  `_closed_form_rates` leave it out. Every other unit goes through
  `_point_availability.unit_curve`: a grid whose step follows the life
  and the last time asked for (`_curves._unit_curve`), and, from when the
  unit can first fail (0, or its life's offset: `_guaranteed`),
  *early grids*, each a quarter of the step of the one before, down to
  a step at which a repair is followed as it starts and ends, to
  `_EARLY_ERROR` and to as small a part of itself as the reading between
  the points follows it (`_fine`), and at which the life first bends
  (`_bend`), each the curve up to its own end
  (`GridCurve.early`); a fixed repair time is on the grid's points
  (`on_grid`). All are `_grid_curve`, the one set of equations, so a
  change to them is a change to every grid; a new method of `GridCurve`
  takes its early grid's values up to its end (`_early`). A unit repaired as
  it was, or by Kijima I, in repairs that take time, is a `GridCurve` too
  (`_minimal_repair.py`: one sum over its failures, from an object that says
  when they come in the time it runs, `PoissonFailures` or
  `_virtual_age.FailureTimes`).
  `test_point_availability.py` checks the closed form against its
  formulas and the grids against one grid of an 8,192nd of an hour
  (`test_a_short_repair_is_resolved_from_the_start`).

- **A unit's expected failures and down probability are worked out as
  themselves (#237, #670)**, so a tiny value keeps its digits. The first
  unit's failures are the life's own CDF (`_common._cdf_values`, its
  `ff`), and from an age `(F(a + s) - F(a)) / R(a)` from `F` where it is
  under a half, from `R` above (`_common._cdf_from`); a window so short
  that it moves `F(a)` only in its last digits keeps the digits that
  difference keeps. The renewals after 0 are `c * (1 - c)^-1`, never
  `(1 - c)^-1` less its 1, and
  a `GridCurve` keeps its probability of being down (`down`, read by
  `down_at`), never one less it: each FFT
  product's rounding is then of the series in it (of its largest term),
  not of 1, and a
  product of series that start at their terms `p` and `q` starts at
  `p + q`, zeros before (`_Spectra.convolve`). The later units' failures
  (`later_lived`, `_direct`) are each to the rounding of their own terms,
  `k` ulps of term `k` as a direct sum, not of the largest count: by FFTs
  of the series tilted by `exp(-t k / m)` (`_TILTS`: 0 and the powers of
  two while `exp(-t)` is a normal float; `m` the terms still wanted),
  each term taken from the first tilt whose FFT error bound (`eps
  log2(L) |a~| |b~|`, tilted back) is within its own rounding, and the
  few no tilt keeps to it (the first, tiny counts) summed directly. No
  threshold is chosen: each term's own bound decides. A cycle's atom at 0 (a
  unit dead on arrival, replaced in no time, #673) is no renewal of the
  grid's: each start is `1 / (1 - a0)` units at that instant, and the
  rest of the cycle `(c - a0 delta_0) / (1 - a0)`; from new, the units at
  0 are the first unit's at that weight (`weight`), at 0 exactly.
  `test_count_precision.py` checks a lognormal's and a Weibull's counts
  against mpmath's values and an exponential with a fixed repair against
  its exact renewal sum; `test_renewal_grid.py` each term of `_direct`
  against its direct sum on real and 300,000-step grids, an exponential unit's
  down probability of 1e-12 and counts against their closed forms, units
  dead on arrival against closed forms, mpmath and a simulation, and the
  instrument air diagram's votes against their hazard.

- **A renewal grid has one reading between its points (#677)**, so that a
  value, its integral over a window and one less it agree, and a system's
  window values, integrated from its nodes' curves, are its nodes' own. A
  value there is a parabola between the points either side (`_read`): the
  counts', the one with the rate the renewals' lattice has at its end
  (`_bends`), or the nearest that never falls; the probability of being
  down's (`GridCurve._grid_down`, which `down_at`, `at` and `failed_at`
  take), the one with the cell's own integral. Where that parabola would
  fall to 0 or below (what is down at a replacement age is back well
  within the step), the value falls from the end as a square, over the
  width that keeps the integral: never clip it, or a system's downtime is
  no longer its nodes'. The first unit's failures
  are known at any time: the counts take its life's CDF itself, and in the
  probability they take the place, at that CDF, of the linear density the
  grid gives them in the cell, taken out before what is left is read. In
  the cell the unit can first fail in (`_opens`) the units down are those
  that have failed in it
  (`first_failures`), for the share of them still down (`_opening`, which
  falls across the first cell as repairs end, `_back`), so a
  probability that rises as any power of the time keeps its digits from the
  first instant, and is 0 before a unit can fail. Each time is read from
  the finest grid there alone (`_early`). A unit's downtime
  (`GridCurve.downtime`, `failed_time`) is the integral of that reading:
  over whole cells the grid's own (`_cell_downtime`, product integration,
  #685: each `_Term` of `down`, which `_grid_curve` adds once by its
  `add`, against the down time's survival function, each point's later
  failures spread over its hat, the first unit's at a linear density in
  each cell, by FFT with the cells' kernels, `_lag_kernels`, from the
  moments `_sf_moments` that `_survival_weights` takes too), and over the
  part of a cell a window ends in by quadrature of the reading (`_part`).
  Its dips, exact at any time, are integrated by
  `_mean_lifetime._integrate`'s Gauss-Kronrod halving (`_integral_to`), its
  chain exactly against its reading (`ChainDips.integral`).
  `_window_counts` (and `_unplanned.window_split`, for the failed time)
  report a `GridCurve` node's downtime from it, the integral of what they
  read on the pieces, whose refinement it still sets. Read a grid no other
  way: a time's own sum over the whole grid (Nyström's, which this
  replaced) is as close at each time, but costs a sum a time and agrees
  with no integral of the values around it. What is left is the grid's own
  error at its points, the square of the step.
  `test_grid_reading.py` checks the reading against closed forms and
  mpmath's values between the points and near 0, and that a system's
  window values are its nodes'; `test_product_integration.py` the cells'
  integrals against the representation written out for a uniform repair,
  for which the quadrature is exact. A degrading unit's shares of its
  stages (`StageCurves.shares`) are still read on a line.

- **What a plan is worth now (`value_now`, `rbd/_value_now.py`, UC-132) is
  `expected_npv` from the states that a history comes to**
  (`_plan_actual.the_rest`), before and after each event, so every effect is
  the difference of two values and they add up. What an event does to a
  component is `_value_now._Component`'s to say, by the simulation's rules (a
  date that falls while it is down is missed): a new kind of planned work, or
  of state, goes there or is refused in `_require_followed`.
- **`analysis_routes()` (both RBD classes) must agree with the methods.** It
  says, without running anything, whether each public analysis is exact,
  numerical, simulated or refused. Refusals go through checks the report
  calls too (`_requirements._require_*` helpers, `_requirements._inspected_rate`, ...), so its reasons
  are the methods' own messages. A refusal is a `NotImplementedError` (what
  an analysis cannot work out) or a `routes.Refused` (a `ValueError`: the
  diagram has nothing the analysis works on); `routes.refusal` raises any
  other error, as a fault. When a method is added, or gains a refusal
  or changes how it computes, update `analysis_routes`:
  `test_analysis_routes.py` checks that it covers every public method, that
  each method does what it says on diagrams of every kind, and that the
  saving guide's table agrees with it. It calls every method the report
  lists (a new one needs its call in `NONREPAIRABLE_CALLS` or
  `REPAIRABLE_CALLS`) on every diagram of `tests/catalogue.py`, the one
  registry of diagram kinds, which the engines' agreement and the
  exact-against-simulated checks (`test_catalogue.py`) share. A new node
  class, spec key, policy or diagram option needs a diagram there:
  `test_the_catalogue_has_every_kind` names what no diagram uses.
  `FaultTree.analysis_routes()` (#314), `Network.analysis_routes()`
  (#315) and `PhasedMission.analysis_routes()` (#316) are held to the
  same: their calls in `FAULT_TREE_CALLS` (on the trees of
  `catalogue.fault_tree_kinds()`), `NETWORK_CALLS` and `PHASED_CALLS`.
  A single part, a repaired unit and a life have theirs too
  (`maintenance/_part_routes.py`, `rbd/_life_routes.py`), held to the
  methods by `test_part_routes.py`. Every refusal says what to do instead,
  which `test_refusals_say_what_to_do.py` checks of the messages in the
  source.
- **The README's "When is a simulation needed?" table follows the routes.**
  It says, by what is asked, the components and the maintenance, what is
  simulated and whether it must be (or could be exact, with the issue).
  `test_the_readme_says_what_is_simulated` checks each row against
  `analysis_routes()`: when an analysis is made exact, update its row.
- **The README's capability matrices are generated** by
  `repyability/tests/capabilities.py` (`python -m
  repyability.tests.capabilities` writes them between its markers): which
  analyses each model type has, and, from `analysis_routes()` on the
  catalogue's diagrams, how each family is worked out for each kind of
  node. `test_readme_capabilities.py` checks they are current and that
  every public method is in a row (or in `NOT_ANALYSES`): a new method
  goes into a row of `CAPABILITIES`, and a new catalogue kind worth a
  row of its own into `NODES`.
- **The tables of `docs/nodes.md`** (every kind of node: exact, numerical or
  simulated) are generated too, by `python -m repyability.tests.node_table`,
  from `analysis_routes()` on the catalogue's diagrams; only the words of the
  "How" column are written by hand, there. A row speaks for the diagrams it
  names, which must agree. `test_node_table.py` checks that they are current,
  that every node class is named and that every kind of the README's matrices
  has a row.
- **`MODEL_ATLAS.md` maps the landscape** (axes, every public class
  placed on them, gaps, out of scope; a reference, not a plan). Its
  counts of exact, numerical, simulated and refused cells are made by
  `python -m repyability.tests.atlas` from `analysis_routes()` on the
  catalogue; `test_model_atlas.py` checks every public class is named.
- **A cause of a `Shocks` group is a component of the diagram** (its shocks are
  nodes, `shocks.written_shocks`), drawn in line with each member that it
  strikes. A component drawn in several places, each in line with one drawn
  there alone, is taken out of the core's graph (`modular._Drawn.causes`), and
  the core's decision diagram is built without them and then joined to them
  (`bdd.joined`): over 1,023 causes of ten members the states of the graph
  would else be all that is still to come of each. What is worked out with the
  plan is the same as ever. `test_components_joined_to_what_they_fail` checks it
  against every state.
- **A diagram too meshed to work out keeps only its graph (#172).** When a
  core's decision diagram passes `bdd.STEP_LIMIT`, `RBD._decomposition()`
  is a `modular.GraphStructure`, which works out a state and a lifetime
  from the graph, for the simulations, and refuses the rest with the
  reason. Both classes' `analysis_routes` end with `_meshed_routes(out,
  free, drawn)`, which refuses every exact or numerical analysis but those
  in `free`, which need no structure, and the simulated ones in `drawn`,
  which work the structure out for each draw of parameters: a new method
  that needs none (a node's own values) goes in `free`. The compiled
  engine (`_compiled.unsupported`) leaves such a diagram to the Python
  loop. `test_meshed_structures.py` checks the
  stand-in against the structure worked out, and `test_analysis_routes.py`
  the routes of diagrams too meshed.
- **A non-repairable structure's common-cause groups are worked out
  module by module (#219, `repyability/rbd/_ccf_modules.py`)**: each group
  conditioned on within the smallest module holding its members (its owner), and
  where an owner's groups have more than `COMBINATIONS` outcomes between them,
  their members *counted* (`_ccf_counted.py`): a group's causes treat its
  members alike, so the decision diagram that the members are decided in
  (`Layers`) keeps, beside each state, how many of each group's members still to
  come are not struck, and the chance of each number struck is
  `struck_counts`. Nothing is subtracted in either. A group of one shared cause
  (a `BetaFactor`'s) is a leaf of its own there (`Cause`), and `back` and
  `slopes` are one set of steps taken both ways (`_steps`, `_onward`).
  `docs/proofs/lean`'s `ByNumber.lean` copies `struck_counts` and `_steps`, and
  `ByNumberProof.lean` proves them: a change to either goes into it. The
  limits that keep time and memory bounded: `ccf.MAX_TOLD_APART` members of a
  group, checked when it is given; `_ccf_counted.MOST_VALUES` and `MOST_NODES`,
  past which an owner's groups are conditioned on after all, up to
  `MOST_COMBINATIONS` (`Plan.require_few`, which `analysis_routes` asks by
  `_too_many_outcomes`). Either way the values must be those of conditioning on
  every combination of every group's outcomes (`ccf.shock_outcomes`), which
  `test_ccf_modules.py` checks them against, and `test_large_ccf_groups.py`
  holds large groups to closed forms.
  A `RepairableRBD`'s groups are worked out module by module too
  (#218, `_ccf_modules.Tabled`): conditioned on, by their chains' combinations
  of the members up or down, an owner's laid out as a last axis of the arrays,
  or, past `COMBINATIONS`, counted by the same code (`_ccf_counted.Numbers`)
  where their members are alike (`_ccf_groups._all_alike`, which a structure's
  plan is given: it must say so of the very groups whose states come as
  `NumbersDown`);
  `test_ccf_repairable_modules.py` checks every long-run value, measure
  and the groups' system over time against the times split by every
  combination (`_ccf_groups._with_ccf_groups`, which the redundancy
  allocations still take, behind `_ccf_chain.check_split`).
- **A capacity distribution carries how many of each group are spared beside
  each level** (`capacity._Counting`): a code of bit fields, one for each
  counted group, in place of a diagram for each combination. A group whose
  members stand or fall together (`Spared.together`) has one bit, and two parts
  that both hold some of them are joined on it, so that pairs across lines cost
  what they did. Each group's chances are taken once, where the last of its
  members is in. `MOST_NUMBERS` refuses, before anything is worked out, what
  would keep too many. `test_counted_ccf_groups.py` checks it against every
  state written out.
- **The integrals over a window are summed on coarse pieces**
  (`repyability/rbd/_quadrature.py`, #164): the curves' breaks, cut to a
  few steps of the finest grid still changing, and halved until their
  quadrature agrees with their halves'. A curve class that is linear on a
  grid says so with `grids()`, and where else it bends with `breaks()`;
  one that has neither has every knot taken as a break, which is right but
  makes every knot a piece. Never clip a piece's integral: a count that
  dips integrates out, where clipping made the total depend on the pieces.
  `test_quadrature.py` checks the pieces against summing between every
  knot.
- **Unavailability over time is worked out as itself (#237, #686,
  #689)**, not as one less the availability, which rounds to 0 below
  about 1e-16. Every curve class has a `down_at`, made of its parts' own
  (a wrapped curve's, the repairs and replacements a solver finds under
  way, a nested RBD's curves, a chain's down states), and its `at` is one
  less it or is worked out beside it: never write `1 - curve.at(x)`.
  `_curves._curves_down_at` takes the nodes', and `_windows._system_at(...,
  down=True)` puts them together, the crews' and common-cause groups'
  chains giving theirs. What takes the nodes' probabilities of working
  takes their probabilities of being down beside them, or a tiny one is
  lost on the way (`rbd._importances(p, q)`, `_system_unreliability`, the
  chains' `evaluate`; `_windows._filled_pair` makes the two). The system's
  downtime over a window (`_window_counts`' `"down"`,
  `mission_unavailability`, `_unplanned.window_split`) is the integral of
  that, halved until each piece meets its tolerance relative to itself,
  however short (`_quadrature.refined`'s `relative`; a count's, `counts`,
  stop at the grid's step, as its curve is a line between the points),
  while a node's own is its curve's `downtime` where it has one. A change
  to how `point_availability` works out a kind of component goes into the
  down side too: `test_unavailability.py` checks both against closed forms
  and each other.
- **A replacement solver follows what began at an exact time apart from
  its grid** (`_block_replacement.Begun`; block, condition, level and given
  times alike): the repair or replacement a unit started in, and the
  replacements at each block time, each with its chance, when it began and
  what it takes, read at any time from the durations' own distribution
  (`BlockCurve._begun`). So a fixed length's end is exact, a replacement
  past the next one due stays planned downtime, and at one instant the
  stop due comes before the restoration, as in the simulation
  (`_Duration.lasts` is the chance of a duration of at least `x`, not more
  than `x`: a unit back just as a stop falls due misses it). The repairs
  begun between the block times are on the grid (`wait`). The intervals
  have settled into repeating once what is carried into one is what was
  carried into the last (`_unchanged`, to 1e-12 of the largest value; on
  condition, the units kept too, by age or by level), never on the first
  two alone, into which nothing may be carried. `test_event_order.py`,
  `test_planned_split.py` and `test_condition_over_time.py` check these by
  hand and against the simulation.
- **A replacement solver has one set of steps** (`_followed`, in
  `_block_replacement`, `_condition_replacement` and
  `_level_replacement`), from one block time to the next: over time
  (`_over_time`), at a plan's times (`_stretches`) and in the long run. The
  long run is kept as the interval that repeats (`BlockCycle.settled`, a
  `BlockAvailability` of one interval), which the long-run values, a
  calendar's grid and a start in the long run read through `BlockCurve` as
  any other interval is read: under block replacement and on condition the
  sum of the intervals of one regeneration cycle over their mean number
  (`cycle=True`, `_over_a_cycle`), by level the interval that a unit new at
  0 settles into. So a change to the steps changes the long run with them:
  write no second version of either. A cycle is followed until an interval
  adds next to nothing to any value, relative to that value (never to a
  fixed chance, which lost a tiny unavailability).
- **What only rounding tells apart is one instant, and what falls as a
  window ends is outside it**, in the exact methods as in the simulation.
  A diagram's windows enter at `_windows._window`, where an end that is a
  rounding after a date is put on it (`_counted_to`, `vectors.outside`:
  the curves' breaks and atoms, the shutdowns and the upgrades say when)
  and any other is left as it was asked, so that no digit of a small count
  is lost and a window in which nothing runs counts 0; so a curve lists
  its dates as the very floats that it counts them at. A priced event is
  put in its period by `vectors.just_after` (`value/_flows.Ledger`); a
  new analysis over windows goes through `_window`. Below it an event's
  time and an end are compared as floats, once: a curve's `atoms` give its
  events' times and its `events` count them, on the same side of each
  (`StartedBlockCurve._since`), and an end past the time everything has
  settled is folded into the first period on the side of each event that
  it is on in its own (`_windows._in_the_period`). A value at a time is the
  one just after what happens then: `_windows.at_instants` puts a time a
  rounding before a date at which a curve may jump at it. It is only ever
  moved on, never back, as dates are listed by sums of their own, some a
  rounding before the one that the values go by; and a curve gives as such
  dates only those that units may end at together (`may_jump`,
  `_point_availability.ending_together`), not its quantiles. A curve that
  starts a clock of its own (after an upgrade, or back from a repair) keeps
  each time on the side of its dates that it is on here (`since_start`):
  the difference, rounded, may not be. So a test that
  wants the value just before a date asks for `date * (1 - 2**-40)`, not
  for the float before it. `test_event_order.py` checks each in five units
  of time.
- **A time asked for is placed by comparing it with the dates, never by
  dividing by the interval**: `floor(t / T)` puts `3 * 0.7` before the
  third date of every 0.7. The dates are worked out as they are scheduled
  (`offset + k * interval`), and `_point_availability.since_block`,
  `block_place`, `last_test` and `chain_due`, `_hidden_tests._tests_by`, and
  for a common-cause group's tests and the ends of those of a fixed length
  `_ccf_chain._Calendar`, say where a time falls among them. A new solver on
  dates takes these.
  `test_event_order.py` asks for the dates of each kind themselves.
- **The long run of tested units is summed over cells that close in on each
  test**, and on where a new unit's life then starts or ends
  (`_long_run._long_run_cells`, `_closing_in`, `_measures.life_edges`), and a
  tested unit's failures are integrated as themselves, never as a rate: a
  density may have no bound just after a test, so the importance's polynomial
  over each cell is integrated against the unit's failures in it
  (`_tested_failures`, in groups with shared causes too). A new kind of date
  in the long run closes in on its own.
- **A part's own windows say when its replacements fall due in one place**
  (`maintenance/_window_cost.Due`): how many come before each of the
  windows' edges, and when. What falls due at an edge is in the window that
  starts there, unless the part's clock has stood there since before it (it
  is not run then), which makes it the one that ends there
  (`_Plan.stood`). The counts from there (`_window_cycles`, a unit under
  minimal repair, the simulation's `_Within`) take `Due`'s times and edges,
  and add none of their own.
- **Spares used in a lead time are followed one replacement after another**,
  in steps of time and with nothing taken from 1 (`rbd/_durations.py`):
  units that are replaced as they fail, or at an age, in `_renewals.py`; a
  fleet's that are block-replaced or tested on the same dates in
  `_on_dates.py`, where a date's demands come at one instant and the first
  finds the shelf as it was. A grid that is spent before every chance has
  settled warns, naming the components (`_durations.refined`). `_spares.py`
  says which one a component takes.
- **Just after each moment at which many units start to fail together** (the
  end of a guaranteed life, a replacement age, the end of a replacement, or of
  a repair that always takes the same time) the second and later failures are
  followed on finer grids of their own (`_moments.py`), each extrapolated from
  the one before. They take the place of what the unit's own grid has of them,
  which they work out as that grid does: a change to how `_grid_curve` places
  its masses, or to how its counts, rates and down times are read between its
  points, goes into `_Grid` too. A failure is a life by its law less what would
  come after the age, so the ways to one number of failures take from one
  another: about a start that matters, all of them are followed, or none. The
  law goes on past the age only a little way (`_to_an_age`), so that little
  cancels. Units dead on arrival after a repair of a fixed time are told apart
  by how many there have been (`Repeated`, `_parts`): each number is the unit
  without any, so many repairs later. A first failure's return after such a
  repair is in closed form (`_on_schedule.own`), its tables closing in after
  each such time; and the grid has that time on its points where it has no age
  on them. `GridCurve.moments` is these; a curve's `soon` is the function
  `_rates` asks for its rate just after 0.
- **A unit's first cells are put right by one closed form** (`_first_cells.py`,
  `GridCurve.put_right`). Soon after a unit is put in, its life ends, and a
  repair, with a chance that goes as a power of the time, and what a unit of
  just those powers does is known (gamma functions): over as many cells as
  each law goes as that power (`_Time.holds`), and with none, still for the
  rate at the very start. It is less what the grid
  makes of the very same unit, which `_grid_curve` itself works out, so that a
  change to how a grid is built or read needs nothing there. It is added to the
  finest grid alone, in all that is read off it: the chance of being down, its
  integral and rate, the counts and theirs. `tests/accuracy/of_one_rate.py`
  has all that a unit of gamma times of one rate does in closed form, from any
  start, and `test_first_moments.py` holds the corners of the promised range
  to it: check there any change to how a unit is followed soon after a start.
- **A unit that its tasks restore only partly, by age, is a plain unit of
  another life** (`_partial_maintenance.py`, UC-250): its virtual age after its
  tasks is known (`Tasks.virtual_ages`), so from new to its first failure it goes
  through phases, whose chances multiply (`docs/proofs/lean`'s
  `PartialMaintenance`). The long run is one cycle's sums (`cycle`), and over time
  `Served` gives `_grid_curve` what `_on_schedule` gives it under age replacement:
  there is no second grid. The rules are the simulation's
  (`_events._Restoration`, `_ImperfectComponent`): a change to how a task leaves a
  unit, or to which one replaces it, goes into `Tasks`, and into the Lean's
  `Unit.maintained`. What takes such a unit asks `_requirements._require_served`
  first, which says what is worked out. A task that replaces it is counted apart
  (`GridCurve.replacing`), for its price and its spare.
- **Tables of what follows a start that varies are held to their values and to
  their rates** (`_on_schedule.sampled`, `_CLOSE`, `_RATE`), and begin where
  next to none has failed, or where failures come evenly and next to none of
  the repairs is over. A law of starts is cut into parts across which its
  density changes evenly (`_Nested.parts`), and summed so (`Late`), at a level
  for each time scale since anything could follow. The cells are halved until
  they agree or have no digits left: a floor taken from the law of starts
  grows with how far ahead is asked, and no value may depend on the other
  times it is asked for with.
- **A chance of being over, and that of not being, are each kept as itself**
  all the way: a survival function made of numbers has the other beside it
  (`Survival`, `_ended`; `_curves._taking`), and a sum of times works from
  whichever is small (`_Passing`). What is not over by a table's last cell is
  over in it.
- **A rate at the very instant of a date is the one just after it.** A time
  asked for is put on the grid's own bend (`vectors.on_dates` in
  `_own_derivative`), as the two may be a rounding apart: code that wants the
  value just before a date asks for a time further before it than that. The
  rate as a law starts is its power's (`_first_cells._starts`; `Tables.steep`
  keeps one without bound), read on a grid whose first steps have digits
  (`_Nested._told`). What takes from one another there is made of the same
  tables (`Counted.begun`), so that it cancels to the last digit; and a sum
  that is no number at an instant, as its parts have no bound, is settled by
  its values just after it, or is `nan`, in one place
  (`_rates.limit_after`, `settled`). `test_rate_at_a_date.py` checks each kind
  of date.
- **Block replacement's failure rate over the interval** follows the units
  that are still under repair as it starts by themselves
  (`BlockCycle._soon_back`): on the grid they come back evenly across each
  cell.
- **Units dead on arrival are followed by themselves where the live ones start
  late** (`rbd/_dead_on_arrival.py`, `_point_availability._starts_late`): the
  live ones alone are on the grid, and each dead one puts off the next live
  one (`UntilLive`). Their finest grids follow the dead ones as they are
  where repairs vary (`unit_curve`'s `alike`): until one is maintained, or a
  live one put in since can first fail. The two ways must agree, to the last
  digit where nothing is maintained yet.
- **Parts dead on arrival come before each that works**
  (`maintenance/_dead_on_arrival.py`): what follows a part from when it is put
  in is worked out for those that work (`working`, `hazard_in`), and the
  dead ones, a geometric number of them, are added wherever a part is put in
  (`with_dead`, a simulation's `put_in`). A new policy or count goes through
  it.
- **A life made of other lives is a table of when it ends**
  (`_tabulated.Tabulated`: a standby arrangement's, a degrading part's,
  units' that share a load, a delay and then a repair's). A table keeps the
  chance that it has ended and the chance that it has not each to its own
  digits, as their log-odds against the log of the time since the last
  break (a jump, or a bend: `_mean_lifetime.model_breaks` gives a model's),
  and is made finer until it gives what is worked out between its points;
  the next is worked out from it by one integral of positive terms
  (`_tabulated.over`), or, for units that share a load, by tables in two
  times (`_two_way_tables`). One that does not settle warns
  (`TabulatedLife.life`). There is no even grid of times: a new such life
  is a `TabulatedLife` and gives `never_fails` and `_ends`.
  `test_units_in_turn.py` and `test_dependent_lifetimes.py` check them.
- **Units under age replacement that run to plan are followed apart from
  their grid** (`_on_schedule.py`), as each is put in at a time all but
  known: one unit's own curve from then (`Own`), summed over all of them
  (`Following`), until each has failed and been repaired once. So are those
  put in late of a guaranteed life that no task replaces (`_starts_late`),
  and a life that is surely over at an age is one replaced at it, in a
  repair's time, whose events are failures (`_failing_at_age`). A unit down
  at 0 for a known time is a `BackCurve`: down for that long, and then a
  new unit's curve. A curve that may change at once says when
  (`may_jump`, `_point_availability.curve_jumps`): a rate of change is
  taken from one side of it (`_rates`).
- **A unit that its repairs do not renew is followed by one number**
  (`_virtual_age.py`; UC-252, UC-253; proven in `ImperfectRepair.lean`):
  under Kijima I its age after a repair is `q` times the time it has run, so
  its failures are a chain in that time (`FailureTimes`), and under Kijima II
  one in the age it fails at (`AgesAtFailure`). Repairs' lengths are added
  after, in the one sum that minimal repair has
  (`_minimal_repair.later_failures`). The lines a chain is on are laid where
  its chances change (`_laid`): a new kind of kink in a life goes there.
  Neither tells the other's number, so what needs both (Kijima II over time
  or replaced at an age) is refused (`_requirements`). `test_virtual_age.py`
  checks them by quadrature, closed forms and the simulation.

- **An MTTF is integrated on pieces that start at its models' kinks**
  (`repyability/rbd/_mean_lifetime.py`, #229): every kink
  (`model_kinks`: a numerical curve's grid, where a support starts)
  starts a piece, the other knots (quantiles) are thinned to
  `_PER_DECADE` a decade, and each piece is integrated by the
  Gauss-Kronrod (7, 15) rule and halved until `|K15 - G7|` is within
  `RTOL`. A new numerical model class gives its grid to `_collect`'s
  kinks: without them its bends fall inside pieces, which then take many
  halvings (right, but slow). `test_evaluation_costs.py` checks the
  points an MTTF takes and its accuracy.

- **A plan's intervals are searched over the whole of each component's
  range** (`_intervals._Search`), as a cost may dip more than once along
  it: from the longest to the first so short that no shorter one can be the
  best, whatever it saves (`limit`: the least that acting so often can
  cost, from `acts`), then downhill from every dip. A new kind of plan
  gives its `acts`, or None, and is then looked at along all its range.

- **What a rule of replacements at opportunities costs has one home**
  (`maintenance/_rule_cost.py`): the cost from when each part is put in, the
  opportunities at their own times and the parts of their own ages. The two
  ways to look for the best rule (a grid of ages, `_replacement`; quadrature,
  `_integration`) only decide the ages, and every rule is priced there, by
  parts of a mean life and never by the shortest gap between opportunities.
  `test_rule_cost.py` holds it to chains written out and to a plain sweep
  (`tests/_swept.py`).
- **A `SafetyFunction` (`repyability/rbd/safety_function.py`) is a
  builder with no mathematics of its own.** It draws the dangerous
  diagram (each channel its undetected failures, tested, in series with
  its detected ones, voted) and the safe one (the dual vote), and takes
  the PFDavg, the PFH and the spurious-trip rate from their
  `mean_unavailability` and `system_failure_frequency`: a new result is
  a `RepairableRBD` method first. Its routes are the diagrams' own;
  `test_safety_function.py` checks its values against a multi-phase
  Markov chain written out there and holds its routes to its methods on
  `catalogue.safety_function_kinds()` (a new method needs its call in
  `SAFETY_CALLS`, and a row in the capability matrix as
  `SafetyFunction.method`). Its structure is a tree (`_Stage`, a vote
  of channels; `_Voted`, a vote of parts; `_Series`), drawn by one
  recursion into both diagrams: a vote's safe dual is `N - k + 1` of its
  parts not tripped, a series' every part. `simplified_formulas()` is
  IEC 61508-6 Annex B's, kept only to compare;
  `test_safety_function.py` checks it against a published worked
  example (`DECK`).

- **An `EventTree` (`repyability/event_tree.py`) has no evaluation of
  its own.** Each sequence is one `FaultTree` (`sequence_tree`): the AND
  of each failed heading's top and the NOT of each succeeded one's, over
  the headings' gates named `(heading, gate)` and their events, one event
  to a name. Its values and importances are those trees'
  `top_event_probability` and `conditional_probabilities`, its routes
  their routes. `test_event_tree.py` checks it against every state of the
  events enumerated in `Fraction`s and holds its routes to its methods on
  `catalogue.event_tree_kinds()` (a new method needs its call in
  `EVENT_TREE_CALLS`).

- **Spares over echelons (`repyability/rbd/_echelons.py`, UC-74) have
  one statement of a base's pipeline** (`_base_pipeline`: its mean, and
  its variance, which METRIC sets to the mean), and one distribution
  from a mean and variance (`_pipeline`). The front is marginal analysis
  on each part's lower convex hull of backorders against the count held
  (`_Curve`, a step given only once no count further on can change it),
  so each point has the fewest backorders at its spend or less. A
  base's availability is the diagram's at each part's chance of a hole
  (`_up`: the product where every part is needed, kept as it was to the
  last bit, and a component the system needs on its own everywhere; a
  part's components the system can do without taken together, UC-75:
  `_together` names them, `_holes` gives the chance of each number of
  holes among a system's such places from the pipeline, the base's
  backorders in places drawn evenly, and `_given_holes` the diagram's
  chance of working given each number, from the diagram at the chances
  `k / z`, exact to its condition number times the rounding, so up to
  `MOST_TOGETHER` places), and its demand (UC-230), repair fraction, repair time
  and ship time may be its own (UC-76). The front by availability
  (`_Fleet.losses`) uses the same hull on a loss that depends on the
  other parts' stocks, so every hull is drawn again from the count
  reached after each step; it is exact for one part and a heuristic for
  several. Each hull rests on the best split of each count
  between the bases (`_spread`), found a spare at a time only where each
  removes less than the one before: a base that is never up gains nothing
  from its first. Where a base is never up whatever one part it has
  (`_Fleet.stuck`), `_several`
  takes a step of several at once (UC-231; the cheaper steps of one part are
  listed on the way there, or the spends between are worse off), along the sum of the
  logarithms of the parts' own availabilities (`_Fleet.logs`), which is
  also the loss of `objective="log-availability"` (UC-234): sure at one
  base, and refused wherever it is not a sum over the parts. A front's
  points do not depend on its budget; `spares_allocation` goes on from it
  with what is left (UC-238, the same loop with every step `within` it). A
  diagram's sub-systems are taken apart in one place (`_echelons._Apart`): what asks
  for its components, their rates, its path sets or its probability here
  asks that, never the `rbd`.
  `test_spares_echelons.py` checks it against the model written out term
  by term, a search of every stock vector, every placing of a base's
  holes counted, `spares_stock` for one site, and a simulation of the
  two echelons written in the test (exact where resupply times are
  independent; VARI-METRIC closer elsewhere).
- **What a base waits for is a pipeline, and what sends for a part
  instead is a loss system** (UC-140 to UC-143). Every pipeline's mean and
  variance is `_echelons._delayed`'s: its own work, and its share of what
  each source owes it (the depot, and for a unit repaired by changing a
  module in it, the module's shelves: `_Family`, whose modules are parts of
  their own). Where a base with an empty shelf sends for a part instead
  (an emergency order, another base of its pool), what one base waits for
  depends on every other's stock, so its curve is a `_Joint`, by
  `_supply.met`: both approximations are the published ones that the result
  names (`models`), and are held to those and to simulations, not to a
  closer answer. At one site an emergency order is exact, or the
  simulation's shelf (`_shelves._Stock`). Holes gathered into few systems
  (`cannibalise`) are `_Fleet.gathered`'s.
- **What a system that waits goes on asking for** (UC-232,
  `_echelons._Slowed`): `_thinned` is the one statement of a pipeline whose
  demand falls with the places that wait. A base's own demand is the full
  one there, and the slowed one only as the other bases see it at the depot;
  slowed in both it is slowed twice. `_settle` takes the parts together where
  a grounded system asks for nothing. `test_spares_waiting_demand.py` holds
  them to closed forms, whole chains and a simulated fleet.
- **A repair-level analysis (`_repair_levels.py`, UC-144) stocks nothing of
  its own**: each way to handle a part is a part as `spares_front` has it
  (`_stocked_as`), and its spares are that model's, held while they save more
  waiting than they cost. What it adds is the choice of levels where parts
  share equipment (`_cheapest`), which is a branch and bound, exact or
  refused. `test_repair_levels.py` checks it against every choice.

- **A measure that is a function of the system's values lives once, in
  `repyability/rbd/_measures.py`** (#314, #315): the ratios (improvement
  potential, the risk worths, criticality, Fussell-Vesely from numerators),
  an element's density, the finite-difference steps, the cumulative
  hazard, the rate parts and the inversion of a reliability for a B-life.
  A diagram, a fault tree and a network differ in how they work out the
  system with an element held (a decomposition, the top event conditioned,
  a decision diagram replayed), not in the measures: a new measure goes
  there, and each class calls it with its own values (`SystemValues`).
- **A system's failure density is a sum over its elements** (and one part
  for each common-cause group): each one's own density times how fast the
  system's probability of failing rises with its own (`_measures.rate_parts`,
  `system_density`), for a diagram, a tree, a network and a mission alike.
  No difference of the system's values is taken, which loses the digits of
  a small part beside a large one. An element's density is its model's own
  `df` (`_own_density`), differenced only where it has none
  (`differenced` names those, for the routes).
- **The view of a diagram from now is one class** (`_from_now.FromNow`,
  whose parts are `LifeLeft`): `mean`, `qf`, the condition-based methods
  and each draw of the ones over uncertain lives read it, so parts held or
  of a known age are taken alike by all of them.
- **The Barlow-Proschan importance is integrated against each element's
  own failures** (`_barlow_proschan.shares`), never against a density: a
  life may start with an infinite one, end at a fixed time or go in steps,
  and what is dead on arrival takes no part. A diagram, a fault tree and a
  network give it their `SystemValues`, and a phased mission its phases' in
  turn (`shares_in_turn`, a `Stretch` each); `test_rates.py` checks it
  against closed forms.

## API conventions

- **One name for the number of simulations**: `mc_samples`, and `max_samples`
  for its cap in a run to a `tolerance`, in every method and constructor
  that simulates; `seed` seeds it (#105). The old names (`N`, `max_N`,
  `n_sims`, `n_simulations`) went in 0.12, and are refused naming their
  replacement (#232): `deprecation.refuse_removed_names` wraps every
  public function of the classes that simulate (an `RBD` subclass gets it
  from `RBD.__init_subclass__`); a new class whose methods take
  `mc_samples` gets `@refuse_removed_names`. A seed goes through
  `checks.seed` where it is taken. `n_draws` is kept, deliberately, for
  the number of draws of uncertain models' parameters (the
  `*_uncertainty` methods, `uncertainty_importance`,
  `optimal_replacement_intervals`), each draw worked out without
  simulating it: a method that takes `n_draws` but not `mc_samples`
  refuses `mc_samples=` (and the removed names), naming `n_draws`, through
  the same wrapper (a class with such methods gets `@refuse_removed_names`
  too).
- **Inputs are checked where they are given (#233)**: numbers through
  `checks.is_number`/`number_or_nan` (not `bool`, not text), times through
  `checks.real_array`, a choice of option through `checks.one_of`, and
  models through `checks.no_distribution`, which refuses surpyval's
  distribution itself (`surv.Weibull`) for a model of it. A new argument
  that takes a number, a time, an option or a model uses them.
- **A model is probed with `_model_utils.MODEL_ERRORS`** (and saved with
  `SAVE_ERRORS`): code that asks a model what it can do (a quantile, a
  mean, a saved form) catches what a model that cannot do it raises, never
  `Exception`, so a fault in a model or in RePyability is raised.
- **Whatever takes models holds copies of its own**
  (`utils/own_models.py`): a class or function that takes them is decorated
  with `owns_models`, outermost, which gives it each model in its arguments
  (in dicts, lists and tuples of any depth) as a copy, the same one until the
  model changes. So the tables kept by a model object (`_CONSTANT_RATES`,
  `_LIVES`, ...) never see one change, and need no check of their own. A new
  class or function that takes models gets the decorator, and a row in
  `test_models_changed_in_place.py`, which names every public one without
  it; a model that RePyability makes and hands
  on by the object is marked by `as_own`. Compare a diagram's model with the
  diagram's (`own(life)`), never with the object that was given.
- **A closed form reads a life's rate or scale through
  `_model_utils.life_parameters`**, not `model.params`: a surpyval
  model may carry a hazard ratio (`hr`, its survival `R(t) ** hr`),
  which it folds into an Exponential's rate and a Weibull's scale and
  for which it gives any other distribution none, so that the model
  takes the general route; what a plain model is (no offset, limited
  failure population, zero inflation or ratio) is `has_none_of`, which
  `is_exponential` and `_sampling.inverse_sampler` call too.
  `test_hazard_ratio.py` checks each closed form against the life
  written without the ratio.
- **Warnings point outside the package (#232)**: `warnings.warn(...,
  stacklevel=outside_level())` (`repyability/utils/wrappers.py`), never a
  counted level, which goes stale as calls are wrapped. A message never
  puts `'s` after a quoted name (`{node!r}'s` reads `'a''s`): write "the
  life of component {node!r}"; `test_messages.py` scans for it.
- **Docstrings serve the web pages and `help()` (#238).** Cross-reference
  as ``[`name`][repyability.Class.name]``: mkdocstrings links it from the
  source, and `repyability/__init__.py` rewrites it at import, for the
  classes and functions in `__all__`, to ````name```` (`utils.docs`), so a
  new public class goes in `__all__`. Long explanations belong in the
  guide, linked, not in a parameter's description; `test_help.py` checks
  `help()`.
- **Every result is a `results._ResultMapping` dataclass (#235)**, so it
  has `to_dict()` (through `results.plain`, ready for `json.dumps`); a
  result holding arrays of a run's length gets a summary `__repr__`.
  `test_result_objects.py` sends each kind through JSON. An
  `UncertaintyResult` says what its band is (`band`, from
  `uncertainty.band`: confidence, credible, given or mixed); a new method
  that returns one sets it.
- **A diagram's levers are listed in one place (#244)**:
  `_sensitivity._levers` (repairable) and `_nonrepairable_levers`, each
  lever with the range its constructor checks. `RepairableRBD`'s
  `parameter_sensitivity`, both classes' `levers()` and `with_levers`
  take them from there (`NonRepairableRBD.parameter_sensitivity` walks its
  nodes itself). A new lever (a spec option, a kind of model) goes there
  with its bounds: `test_levers.py` checks, on every catalogue diagram,
  that `levers()` lists what `parameter_sensitivity` reports, in its
  order, that each value lies in its range, and that `with_levers`
  refuses a value past it.
- **A long-run lever of one component is worked out from that
  component alone** (`_sensitivity._Apart`: its Birnbaum importance
  times the slope of its own unavailability, from a one-node diagram)
  where the system's unavailability is linear in the component's own:
  for the components `_sensitivity._constant` names, the set of those
  that are independent and constant in time (nothing of their own on a
  calendar, and in no maintenance group; none at all with crews
  coupling, `_joint_groups` (common causes, components tied by what
  they need), a shutdown or a structure too meshed to work out). A
  calendar lever's goes the same way by design, and so does every lever
  of independent components at times, and over a window but for one that
  moves the times a curve breaks at (`_moves_breaks`: an interval, an
  offset, a threshold, a fixed length of time), whose quadrature must
  follow it. Anything new that couples components in the long run, or
  makes them vary over a calendar, must leave them out of `_constant`,
  and a new lever of a time goes in `_moves_breaks`:
  `test_a_lever_of_one_component_against_the_diagram_rebuilt` checks
  the route against the whole diagram rebuilt on every catalogue
  diagram.
- **A slope in a lever is taken in one place** (`rbd/_slopes.py`):
  `settled_slope`, differences at smaller and smaller steps until they
  settle, by Ridders' method on the value's log; and for a curve at
  several times `slopes_at`, which asks for the times that do not settle
  again without the others (a curve is followed to the last time asked
  for, and a small chance long before it carries the rounding of the
  larger ones). No class differences a value of its own: `_sensitivity`
  takes the slopes for every `parameter_sensitivity` (`_element_slopes`,
  an element's importance times the slope of its own probability, from
  its model alone; `_group_slopes`, a common-cause group's members' one
  model moved together; `_change`, a system rebuilt), and what is made of
  slopes (`uncertainty_importance(method="delta")`,
  `differential_importance`) takes them from there. What is differenced is
  the smaller of working and failed, worked out as itself. A derivative
  that has a closed form (a `MarkovModel`'s, a share's) takes no step, and
  a density in time is `_measures.difference_steps`' own.
  A slope that settles takes four evaluations of the value; one that does
  not goes on to the smallest step, sixteen, as the value may jump or turn
  a corner a little way off, and is then nan with `warn_undefined`'s one
  warning: never return the last difference instead. At a corner of the
  value there is no slope (two units kept on the same dates: `test_accuracy`'s
  `test_a_kink_has_no_slope`).
- **A value's own error must not move with a lever.** An error that ripples
  as the lever moves, by 1e-6 of the value or more, can be taken for a
  slope at the smaller steps. So while a slope is taken
  (`_model_utils.nudging`) the grid a life is followed on is sized by the
  life as it was (`before_nudge`, read by `_curves._up_scale` and
  `_block_replacement._steps`; `nudged` keeps which model was which): a new
  solver that sizes a grid by a life asks `before_nudge` for the life to
  size it by. `with_levers` and `tornado` are no nudges: what they build is
  sized by itself. `test_slopes.py` checks the method, and every class's
  slopes against its systems with their levers set; the accuracy problems
  `*_moved` check them against the right ones.
- **Deprecations** follow CONTRIBUTING (one minor release's notice, a
  `FutureWarning` through `repyability/utils/deprecation.py`). Each
  release's removals stay gone through `test_removed_in_0_12.py`,
  `_0_13.py`, `_0_14.py` and `_0_15.py` (`NodeState`'s `phase`, #350):
  a removed argument raises `TypeError`. 0.15 and 0.16 deprecated
  nothing, so 0.16 and 0.17 remove nothing. 0.17 deprecated
  `repyability.demonstration`'s nine functions for
  `surpyval.test_planning`'s, and 0.18 removed them with
  `DemonstrationPlan` (`test_removed_in_0_18.py`). 0.18 and 0.19
  deprecate nothing, so 0.19 removes nothing (nor does 0.19.1, which
  only adds the life at a usage rate as a block), and 0.20 removes
  nothing. 0.20 deprecated, and 0.21 removed (`test_removed_in_0_21.py`),
  `Calendar`, `Shutdown`, `Shutdowns`, prices on opportunities
  (`Opportunity(name, cost, ...)`, `cost=`, `any_day=<price>`, and the
  saved forms of them, refused) and
  `optimal_calendar_policy`/`calendar_policy_cost` (UC-45; the prices
  come with the part), and `method="auto"` sampling a calendar too long
  to sweep, which now refuses with a ready horizon (UC-44,
  `test_auto_refuses_a_cycle_too_long_with_a_ready_horizon` in
  `test_exact_or_horizon.py`). Tests written in the removed forms
  check the solvers' numbers through `tests/_priced.py`, which lays them
  on the public forms. 0.21 deprecated nothing, so 0.22 removes
  nothing. 0.22 deprecated, and 0.23 refuses (`test_removed_in_0_23.py`),
  a life's times taken as hours at stops on dates where it names no unit
  of time and no plan runs it (`_shutdowns._Layout`), and a forecast's
  `calendar=` timed from another day or plan than the forecast
  (`_site_policy.on_a_forecast`). 0.23 deprecates nothing, so 0.24
  removes nothing (`test_nothing_is_deprecated_for_0_24_to_remove` in
  `test_api_consistency.py`). A new deprecation warns
  through `deprecation.renamed`, `renamed_attribute`, `called`,
  `ignored`, `moved`, `replaced` or `refuses_from`, with a test that
  fails once the version reaches its removal.
- **A life starts at 0.** surpyval keeps what a model puts below 0 (a
  negative offset, a Normal), and draws and averages it as it is; a unit
  cannot fail before it is put in, so that share is dead on arrival, and
  a repair or a task of such a time takes none. `rbd/_from_zero.py` cuts
  the model there where it is given (`as_life`, and the entries that do
  not go through it): a new entry that takes a model of a time calls
  `from_zero`, and nothing after it looks at a negative `gamma`. A solver
  that takes no unit dead on arrival asks `some_dead`, not `f0`.
  `test_before_zero.py` holds every catalogue diagram with exponential
  lives of offset -0.3 to the same lives written with `f0`, which are
  equal to the draw.
- **No result depends on the unit of time (or of a covariate).** A step,
  grid or probe is sized from the models (a typical life,
  `failure_time_scale`), never in absolute time, and a proportional
  change of a lever is of its scale (`_sensitivity._proportional_scale`:
  1 for a log-scale parameter, none for a covariate). `test_units.py`
  checks results scale with the unit, from 1e-6 to 1e6. A model's unit
  is surpyval's to carry (`model.unit`, a label as typed, SurPyval#845),
  and RePyability converts nothing: `rbd/_units.py` reads the labels of
  a diagram's models (and of the models a node is built from), compares
  them by surpyval's `same_unit`, warns, naming the nodes and their
  units, where they are in different units, and keeps the one unit on
  the diagram (`unit`) and its results (`model_unit`); models with no
  unit say nothing.
- **The longest value within a limit is `utils.roots.last_within`**:
  bisection on the numbers' bits, the low end kept within, ended on
  neighbouring numbers, so the answer meets the limit with no step back,
  margin or nudge. A window, age or interval found against a limit goes
  through it (`NonRepairable.failures`, `scheduled_replacement`'s and
  the failure-finding and on-condition targets), as does a target an
  optimiser meets only to its own tolerance (`_intervals`: the last
  point within on the way from a start that meets it).
- **Exact by default, simulation on request.** Where an analysis can be
  computed exactly or numerically, that is the default, and the Monte-Carlo
  estimate is a `method="simulate"` away (as for `NonRepairableRBD.mean`).

## Performance

- **A model's constant failure rate is kept while the model lives**
  (`_common._constant_rate`, a `WeakKeyDictionary` by model): the checks
  and the chains ask for it tens of times per diagram, and a search over
  intervals builds hundreds of diagrams around the same models.
- **In a loop, a dot product of long vectors goes through
  `repyability.utils.vectors.dot`, not `@`.** OpenBLAS threads one of more
  than about 10,000 terms, at milliseconds a call; a loop of thousands of
  them (a renewal sum, a band of a grid) then runs hundreds of times
  slower. Matrix products are left to BLAS.

## Testing and releasing

The checks, the one automated test run and the release steps are in
CONTRIBUTING.md. What it leaves to the maintainer's say:

- Do not start, re-run or add automated test runs, and run the full suite
  locally only when the maintainer asks. Work going into `dev` is checked
  locally by the tests of what it changes (`scripts/check.sh <tests>`) and
  merged without waiting for CI.
- Every release needs the maintainer's go-ahead. Pull requests into `dev` for work the maintainer asked for may be merged once their targeted tests and checks pass (and any CI on the PR is green); the `dev` → `main` release PR, tags and publishes always need the go-ahead. Merge the
  release pull request with a merge commit (`release.yml` finds CI's pass
  on the merged `dev` commit), run `release.yml` with `dry_run` first, and afterwards check the run, the tag
  `vX.Y`, the GitHub Release and `https://pypi.org/pypi/repyability/X.Y/json`.

## surpyval workarounds to remove

surpyval 0.36 is the minimum: its renewal models work out their expected
failures (`mcf(t, method="exact")`), which `Repairable` takes. 0.35 was
0.22's (and 0.31 0.21's): a joint model's prediction is right where the marker acts strongly on the life (#2234),
the density of a gamma process's life and of a destructive test's keeps
its digits to the end (#2276), and so do the quantiles of a small hazard
ratio (#1910). 0.34 gave `conditional_gaps` a model's hazard ratio
(#1904), and 0.33 an offset fit's case bootstrap, whose refits are its
draws. What stood in for these is gone. 0.32 gave a joint model's
prediction `with_params`, which "fit" on a `JointNode` takes, and 0.28
a life at a usage rate (`at_usage`): the conditionals for a surpyval
without them are gone. Earlier releases gave what workarounds stood in
for, and they are gone too: 0.29 a mixture's life left at a virtual age
(`conditional_gaps`, #295, which `_event_loop._aged_life` takes), a
degradation process's level given that the unit has not failed
(`level_at(..., given_survival=True)`, which `_degradation.level_after`
draws, #271; its statement over arrays, `_degradation.level_below`,
stays for the tests to check the draws against), a model's own
`rescale_time` (`_duty.on_calendar`) and each fitted model's
`parameter_bounds` (`uncertainty._Rebuilt._bounds`); 0.28 a Bayesian
fit's `qf(0)` with an offset or shares (#1242) and `same_unit`; 0.27
`MixtureModel.qf` (#821) and `BayesianParametric`'s `ff`, `Hf` and
`qf`, which replaced RePyability's own in 0.17 with the same values;
0.24 a mixture's precise tail (#671) and `lfp_p` in `conditional_gaps`
(#626); 0.23 fits that pickle (#573), `lfp_p` (#608) and `success_run`'s
`alpha_ci` (#580). RePyability used none of the names surpyval has
removed since.

**surpyval's public interface only.** RePyability imports from the names
surpyval's deprecation policy calls public (the top level, its listed
subpackages' `__all__`, `surpyval.univariate.regression.kinds`) and reads
no underscored attribute; `test_public_surpyval_api.py` fails on anything
else (checked against 0.31's list, which has `surpyval.torch` too).
Take a model class from its subpackage, not the top level
(`surpyval.univariate.joint`'s `JointModel` and `DynamicPrediction`,
`surpyval.univariate.regression`'s `SemiParametricRegressionModel`,
`surpyval.recurrent`'s `conditional_gaps`): from 0.29 surpyval keeps
only what users call at its top level, and the rest warn there. A name
with no public home yet goes in `NO_PUBLIC_HOME` there, with why (empty
from 0.29).

What remains:

- **A model's mean after its parameters change** (SurPyval #2404): `mean()`
  keeps its first answer when `params` or `gamma` changes in place. A copy
  that RePyability takes of a model goes without the attributes that hold
  such answers (`utils/own_models._answers`, which finds them by asking a
  model, and the two lines of `_own` that leave them out). Drop these once
  the minimum surpyval has the fix.

- **A share of a model's hazard** (no surpyval issue known yet: a hazard
  ratio as a model option, with `isf`). A common-cause group splitting
  the failure rate gives each cause a share `c` of its members' hazard,
  survival `R(t)^c`, which surpyval gives only for a parametric
  distribution (`hr`). `ccf._hazard` and
  `ccf._rate_causes` work it out from the members' own model as
  `exp(-c H)` and `-expm1(-c H)` (`H` from whichever of `ff` and `sf`
  keeps its digits), and `NonRepairableRBD._group_sampler` draws it
  through the members' quantile function at `-expm1(-e)`, `e` the first
  of the causes' exponential times. Build each cause's life with
  surpyval's hazard ratio (`from_params(..., hr=c)`) once the minimum
  surpyval has it. (0.29 has it, and a phased mission's groups take it,
  `_mission_ccf._share`. The diagrams' own split stays: it takes members
  of any life model a diagram takes, mixtures, Bayesian fits and
  diagrams included, where surpyval's `hr` is a parametric
  distribution's alone: a mixture, the non-parametric fits,
  `ExactEventTime` and `FixedEventProbability` refuse it, and a
  Bayesian fit and a regression have none. Checked against surpyval
  0.35 on 25 Dec 2026.)

- **A joint frailty model's own integration in `RepairOrReplace`**
  (`maintenance/_repair_or_replace.py`). surpyval 0.27's
  `JointFrailtyModel.mcf` fell towards 0 far past the write-off ages;
  0.28 fixes it (21.67 from 4e4 to 4e8 for
  `JointFrailty.from_params((100, 2), (400, 1.5), 0.5, 1.0)`).
  `RepairOrReplace` still integrates each frailty's `iif`, `hf` and `Hf`
  itself, as its policies need each frailty's cycle under replacement,
  discounted, which `mcf` does not give (it is the expected count by an
  age, marginal or at one frailty, on the calendar scale alone); use
  `mcf` where a value is the marginal count with no policy. (Checked
  against surpyval 0.35 on 25 Dec 2026.)

An ARA, ARI or G1 renewal model is no longer refused (surpyval #833 is
in 0.27): the Python simulation steps the fitted model itself with its
`states`, `next_failure_qf` and `advance` (`rbd/_processes.py`), and the
exact methods refuse it.

List each new workaround here with its surpyval issue and where it lives,
so it can go once the minimum surpyval in `pyproject.toml` includes the
fix.

## scipy workaround to remove

**Its threads after a fork** (scipy/scipy#23686, OpenMathLib/OpenBLAS#5520).
In scipy 1.16.2 to 1.17.1 (the newest for Python 3.11) an LU factorisation by
scipy (`lu_factor`, `inv`, `solve`, `det`, `lu`) of a matrix of 200 by 200 or
more waits for ever where it is the first call after a fork to use OpenBLAS's
threads. Each in the package that may be so large takes its matrix through
`utils.vectors.to_factorise`, which starts them first
(`_rule_cost._solved`, `_exponentials._reduced`), and so does a new one.
(numpy 2.3.3 to 2.4.0 has the same in `np.linalg.inv`, 2.4.6 has not; those
of the package are small.) `test_after_a_fork.py` gets stuck without it on
those versions of scipy, where nothing but a program's own clock ends it: a
test's time limit does not. It goes once the minimum scipy is 1.18, which
needs Python 3.12.
