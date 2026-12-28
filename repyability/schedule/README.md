# Schedules: use cases

The working record of `repyability.schedule`, built **one use case at a
time**, as `repyability/maintenance/README.md` is: each use case is a
question someone actually asks, written down before any code, with who
asks, what they know, the answer worked by hand, how it is solved, and the
checks.

**RePyability computes; Reliafy records** (the scope note in `CLAUDE.md`).
RePyability's models work in model time, and this module connects model
time to the calendar: recurrence rules (which dates), duty plans (how many
operating hours by when) and forecasts through them. It takes dates, rules,
plans and readings as plain data and returns plain data; it never reads the
clock, stores anything or knows a workspace. The caller (the Reliafy app,
or anyone) holds the records, decides what "today" is, works out the state
from its history (when a task was last done, a meter's reading), and turns
the answers into screens and work orders.

Use cases UC-2, UC-3, UC-4 and UC-10 were first answered for this package,
moved out with the calendar side in October 2026, and return here under
their own numbers with the answers recorded for them. The use cases in
model time (UC-1, UC-5 to UC-27) stay in `repyability/maintenance/README.md`.

## Layers

This module is the calendar layer (`CLAUDE.md`, Architecture). It turns
dates into model time and back, and it says what each unit's duty is.
It leaves money to `repyability.value`, a unit's plan to
`repyability.maintenance` and the system to `RepairableRBD`:

| Question | Where | Use cases |
|---|---|---|
| Which dates does a rule give? | `Recurrence` (its `dates`) | UC-2, UC-3, UC-4 |
| How many operating hours by when? | `DutyPlan`, `UsageForecast` | UC-10 |
| The calendar an analysis runs on, and each unit's duty plan | `CalendarContext` (taken by `events_by_period` and by `UnitPlan`'s methods as `calendar=`) | UC-64 |
| A part's failures and costs by month | `failures_by_period` (a `NonRepairable`), or `UnitPlan.failures_by_period` (the diagram's engine) | UC-48 |
| A system's events and costs by month | `events_by_period` (a `RepairableRBD`) | UC-39, UC-64 |

The duty plan belongs to the analysis: the same diagram or plan runs on
another site's calendar with other plans.

## Conventions

- **Dates are whole local dates** (a `datetime.date`, or ISO text such as
  `"2026-11-14"`). A rule such as "the first Saturday" has no time of day,
  so no time zone or daylight saving can move it; which day "today" is
  belongs to the caller.
- **A period includes both of its ends.** People say "through 31
  December" and mean the day included; `dates("2026-10-11",
  "2026-12-31")` includes both.
- **python-dateutil's `rrule` does the date arithmetic** (the iCalendar
  standard's recurrence, RFC 5545, tested for twenty years), behind
  RePyability's own types, which are what is saved. Two choices differ from
  iCalendar on purpose: a day a short month lacks (the 30th in February)
  falls on its last day by default (`short_months="last"`; `"skip"` is
  iCalendar's), and months or years counted from an anchor keep the
  anchor's day (31 January, 28 February, 31 March).
- **Results are plain data** (`_ResultMapping`s with `to_dict()`, dates as
  ISO text); rules and tasks have `to_dict()` and `from_dict()` with a
  `"kind"` and a `"version"`.
- **What falls due at a meter reading falls at the first moment the meter
  reads it**: at one a run ends on, as the run ends (Friday at 22:00), not as
  the next one starts, so it is in the month, and priced from the moment, it
  is due. Totals that only rounding tells apart (closer than half a part in a
  million million, `utils.vectors.ROUNDED`) are one. What a period, or a part, uses is
  what the meter reads just before its end less what it read just before its
  start, so a run that starts as a month does, or as a part is put in, is that
  month's and that part's. An event at a period's end is the next period's.
- **`discount=` is the effective yearly rate** (0.07 is 7% a year), the
  one convention of the dated replacement policies
  (`repyability.maintenance`): an amount `y` years after the date it is
  discounted to is worth `(1 + discount)^(-y)`, a year being 365.25
  days; the continuous rate a year is `ln(1 + discount)`. Money is
  discounted to the forecast's first date (the caller's "today"). Every
  present value here goes through `_discount.py`, whose arithmetic is
  the money module's (`repyability.value`): the one convention of
  RePyability, continuous discounting at a rate per unit of the clock
  the money falls on, with a yearly rate converted to it there and
  nowhere else. With no `discount` nothing is discounted and every result is
  as it was.

## The use cases, by number

| # | The question | State |
|---|---|---|
| UC-2 | A weekly task first done on 15 July: how many times through the rest of the year? | **Built**: `Recurrence.every`, `Task.due` |
| UC-3 | What does it cost? | **Built**: `Task(cost=)`, `TaskDue.cost` |
| UC-4 | The first Tuesday of the month, and the 30th | **Built**: `Recurrence.monthly` |
| UC-10 | A pump on weekday shifts, serviced every 500 running hours: when is each service due, and with 9 runs in 10 going ahead? | **Built**: `DutyPlan`, `Usage`, `Task.due(usage=)`; `DutyPlan(lost="runs")` for the median date and its 5th to 95th percentiles |
| UC-28 | The first Tuesday of November every year | **Built**: `Recurrence.yearly` |
| UC-29 | The first, or the fifth, Saturday of each month, and the months without one | **Built**: `Recurrence.monthly(nth=)`, `Recurrence.notes` |
| UC-99 | The last working day of each quarter, round the holidays and the shut; the 15th, or the next working day | **Built**: `Recurrence.monthly(workday=)`, and days of the week in `excluding=` with `moved=` |
| UC-108 | A new gearbox: checked every Monday for three months, then on the first Monday of each month | **Built**: `until=` on a `Recurrence`, two rules in one `Task` |
| UC-109 | Every 10 working days, round the holidays; a report due 5 working days after the inspection | **Built**: `Recurrence.every(n, "working days", anchor)` |
| UC-30 | Two limits, whichever comes first, and a task waiting for the crew's visit | **Built**: `Task(also=, visits=, tolerance=, last_done=)` |
| UC-31 | The work in each month: how many tasks, hours and cost | **Built**: `work_by_period` |
| UC-101 | The work in each month for several assets, each running its own hours | **Built**: `work_by_period(usage={task: forecast})` |
| UC-78 | The work and costs by financial year and quarter, the year from 1 July | **Built**: `year_start=` on `work_by_period`, `failures_by_period`, `events_by_period`, `task_value` and `UsageForecast.by_period` |
| UC-47 | $250 every 30 days at 7% a year: what is it worth this year, and for ever? | **Built**: `Task.due(discount=)`, `work_by_period(discount=)`, `Task.long_run_value` |
| UC-48 | The wear ring's expected failure costs by month, as present values | **Built**: `failures_by_period(discount=)` (to a stated precision; a window, not the long run) |
| UC-84 | The 5th and 95th percentiles of the wear ring's costs as present values | **Built**: `failures_by_period(discount=)`'s `npv_low` and `npv_high` (simulated runs, weighted by the exact chances of each number of failures; any policy) |
| UC-49 | A system's expected costs by month, as present values | **Built**: `events_by_period(cost=True, discount=)` (exact) |
| UC-87 | What is the wear ring worth for ever? | **Built**: `failures_by_period(discount=, for_ever=True)`: the dated window, then the discounted long run where the duty keeps a steady pace |
| UC-88 | And the 6-monthly ring replacement, for ever? | **Built**: `task_value(Replaces(...), discount=, for_ever=True)`: the window, then the task going on by its dates at the duty's steady pace; with no discount, a year's cost in the long run (`eac_for_ever`) |
| UC-121 | And the half-yearly trip test, for ever, and a year? | **Built**: `task_value(Finds(...), for_ever=True)`: the forecast taken further until its dates repeat |
| UC-122 | And the round that looks for a warning? | **Built**: `task_value(Inspects(...), for_ever=True)` |
| UC-123 | And an overhaul that takes back half the pump's age? | **Built**: `task_value(Services(...), for_ever=True)`, where the failures are worked out |
| UC-50 | Is replacing the wear ring at every 6-monthly service worth it, at 7% a year? | **Built**: `task_value(task, Replaces(part), usage, discount=)` |
| UC-54 | Is the 6-monthly trip test worth it, at 7% a year? | **Built**: `task_value` with `Finds(device, demand_rate=, consequence_cost=, repair_cost=)` |
| UC-89 | The trip test misses 1 failure in 10 and takes the trip off line for 2 hours: still worth it? | **Built**: `Finds(coverage=, duration=)` |
| UC-90 | Is the monthly vibration round worth it? | **Built**: `task_value` with `Inspects(part, pf_interval=, detection_probability=)` |
| UC-104 | How many fan bearings will the round have us change each month, how many will still fail, and how sure is that? | **Built**: `failures_by_period(Inspects(...), usage, task=)`; in model time, `InspectionRounds` |
| UC-105 | The seal is replaced at every 6-monthly service. How many will still fail in between, month by month, and what should I budget, with a range? | **Built**: `failures_by_period(Replaces(part), usage, task=)`; in model time, `replace_at=` |
| UC-106 | The gearbox is serviced every 3 months, and a service takes 40% off its age. How many failures will still come, month by month, and what should I budget, with a range? | **Built**: `failures_by_period(Services(plan, effect), usage, task=)`; what it cannot work out, `task_value` simulates |
| UC-67 | The gearbox is serviced every 3 months: what is the service worth at 7%, with no effect on its life (the default), as new, or with the fit's restoration factor? | **Built**: `task_value` with `Services(plan, effect=)`: no effect exact; a `Restoration` worked out where it can be (UC-112); a fitted `Condition`, or a restoration of any other plan, simulated on common random numbers with a 90% interval |
| UC-112 | A service takes 40% off the gearbox's age: should it be every month, every 2, 3, 4 or 6? And if a failure is repaired where it stands? | **Built**: `task_value` works the value out, and simulates it when asked (`mc_samples=` or `seed=`) |
| UC-111 | The gearbox's oil is changed every 3 months. What does it cost to stretch that to 6, or to stop, and what is an oil change worth? | **Built**: `HazardRatio(ratio, overdue_after=)`, an effect of `Services`, in `failures_by_period` and `task_value` (worked out, not simulated) |
| UC-57 | The same present values with costs escalating at a yearly rate | **Built**: `escalation=` beside `discount=` (the maintenance README's UC-57; the costs by period stay at today's prices) |
| UC-32 | A pump on weekday shifts: its hours by month, and its 2,000-hour service on dates | **Built**: `DutyPlan`, `UsageForecast` |
| UC-33 | A concrete run: when is the 500-hour check due? | **Built**: `Runs`, a crossing's stops |
| UC-102 | Two pumps that take turns, a week each, day and night: when is each one's next service? | **Built**: `Roster` and `Shifts` with a stop at the start's time |
| UC-107 | A site that runs weekdays and the first Saturday of the month, and shuts on public holidays and for two weeks every July: when is the pump serviced over three years? | **Built**: a `Recurrence` in `Shifts` and in `outages=` |
| UC-34 | About 3 h a day, or 2 to 4: when are the 250-hour inspections? | **Built**: `Rate`, ranges |
| UC-35 | 250 hours or 12 months at 15 h a month: which limit sets the date? | **Built**: `Task(every=Usage(...), also=Recurrence...)` |
| UC-100 | A service due by hours or by starts, each with its own reading when last done; and by hours, starts or months, whichever comes first | **Built**: `Task(also=[...], last_done_reading={"hours": ..., "starts": ...})`, and the same on a `Package` |
| UC-103 | A new machine's first oil change at 50 hours, then every 250; a first inspection at 3,000 hours or 3 years, then every 500 hours or 6 months | **Built**: `Usage(first=)` |
| UC-110 | A run-in service at 50 hours or a month, once, with a price of its own; warranty inspections at 500 and 2,000 hours | **Built**: `Usage.at(readings, by=dates)` |
| UC-36 | Exact runs for now, a rate after, with no duty made at the handover | **Built**: `background`, `specific`, `fill` |
| UC-37 | A night shift the nights the clocks change | **Built**: `time_zone=` |
| UC-38 | The wear ring on the weekday pump: expected failures and cost by month, and the range | **Built**: `failures_by_period` |
| UC-39 | A system's events by calendar month | **Built**: `events_by_period` |
| UC-40 | Shuts on dates as opportunities on the part's clock | **Built**: `Opportunity.from_recurrence` |
| UC-41 | The annual overhaul on the first Tuesday of November, as a diagram's shutdown | **Built**: `shutdown_spec` (worked out over a horizon where the blocks worked on are renewed, and simulated; no long run) |
| UC-70 | At each quarterly stop we change a seal if it is older than 4,000 hours: how many fail, and how many do we change, each month? | **Built**: `{"shutdown": name, "older_than": X}` on a block, and `events_by_period` |
| UC-113 | The pump runs weekday shifts, and at each quarterly stop we change its seal if it has run more than 1,000 hours: how many changes? | **Built**: `"basis": "operating"` beside `"older_than"` |
| UC-43 | A site's shuts on real dates, one record for policies and diagrams | **Built** in `repyability.maintenance` (`Opportunities` since UC-45, 0.19's `Shutdowns` until 0.21; its README's UC-43), laid on the part's clock through this module's rules, plans and forecasts |
| UC-42 | Starts per operating hour for a life on two clocks | **Built**: `UsageForecast.life_at_usage` |
| UC-91 | The annual overhaul covers the quarterly service due that month: which visits happen, and when is the service next due? | **Built**: `Package`, `PackageTask`, `Strategy.visits` (`covers=`, `window=`, `resets=`) |
| UC-92 | The oil change needs the shutdown, and the lubrication round goes with the inspection when they fall close: when is each done, and how early? | **Built**: `Package(joins=, needs=)`; known stops as a package with no tasks |
| UC-93 | The service is every 250 running hours, or 6 months, whichever comes first; the overhaul is by the calendar: when do they meet? | **Built**: `Package(every=Usage(...), also=Recurrence...)`, `Strategy.visits(usage=)` |
| UC-94 | What does the strategy cost, and how long is the asset out of use, against each package on its own, month by month? | **Built**: `StrategyVisits.totals`, `separate`, `packages`, `by_period` |
| UC-95 | Do these intervals nest? How often do the monthly and the 4-weekly visits meet, and what is the nearest miss? | **Built**: `Strategy.alignment` |
| UC-124 | What present value will the line's costs stay under in 95 years of 100, quarter by quarter and over the year? | **Built**: `events_by_period(cost=True, discount=)`'s `npv_low`, `npv_high` and `present` |
| UC-120 | We grease every 6 weeks at most, check the belt every 2 months at most and change the oil every quarter at most, and each visit costs a call-out: which should we do together, and how often? | **Built**: `best_packages(tasks, packages, start, end)`, a `TaskChoice` for each task; `PackageTask(downtime=)` |
| UC-190 | The first overhaul at 5,000 hours, then every 1,000, four in all; a first visit on an agreed date, then the first Monday of each month | **Built**: `Task(first_due=)` and `Package(first_due=)`, `count=` on a rule, `until=` on `Usage` |
| UC-191 | 500 hours or 6 months, whichever comes last | **Built**: `which="last"` |
| UC-192 | The 15th, or the nearest working day | **Built**: `Recurrence(moved="nearest")` |
| UC-193 | Every 100 hours, 10 early to 30 late: what does the next one count from? And by law, whenever it was done? | **Built**: `Task(tolerance=)` by days, use or a share, `resets="window"` and `"due"` |
| UC-194 | A 250-hour check, 60 hours either side, and the service that covers it | **Built**: `Package(window=Usage(60, "hours"))` |
| UC-195 | Never more than 600 hours or 13 months since the last | **Built**: `limit=` on `Task` and `Package`, `past_limit` |
| UC-196 | One visit put off, one left out, and a rhythm started again: what is due now? | **Built**: `deferred=`, `skipped=` and `restarted=` on `Task.due` and `Strategy.visits` |
| UC-197 | A look every Saturday, and a load test on the first Saturday of the month | **Built**: `PackageTask(on=)` |
| UC-198 | An engine serviced by its hours and a winch by its cycles, in one plan | **Built**: `Strategy.visits(usage={package: forecast})` |

## Use cases

### UC-2: "I've got a weekly task, started 15 July 2026. How many times will it happen through the rest of 2026?"

- **Status:** built: `Recurrence.every(1, "weeks", "2026-07-15")`, and
  `Task(...).due(start, end)` returning a `TaskDue`.
- **Who asks, and why:** anyone with a recurring task on a fixed calendar
  (an inspection, a lubrication round, a test), planning the rest of the
  year.
- **What they know:** the first date (Wednesday 15 July 2026), the
  interval (a week), and the period: from today (Sunday 11 October 2026)
  to 31 December 2026, both days included.
- **The answer, by hand:** **12 times**: every Wednesday from 14 October
  to 30 December (14, 21, 28 Oct; 4, 11, 18, 25 Nov; 2, 9, 16, 23, 30
  Dec). With the 13 done since 15 July, 25 in 2026.
- **How it is solved:** no probability: a calendar task happens on its
  dates whatever the equipment does, so its dates are the first date plus
  whole intervals, kept to the period. Exact.
- **Checks:** the dates by hand; every rule against its definition walked
  a day at a time, on random rules and periods; a weekly task from 1
  January gives 53 in 2026 (52 weeks and a day).

  ```python
  from repyability.schedule import Recurrence, Task

  conveyor = Task("inspect conveyor", every=Recurrence.every(1, "weeks", "2026-07-15"))
  due = conveyor.due("2026-10-11", "2026-12-31")
  due.count     # 12
  due.dates     # 2026-10-14, 2026-10-21, ..., 2026-12-30
  ```

- **Learned:** a task is not a component (nothing fails), so it is its own
  type; dates are new to RePyability and stay at the edge: nothing in the
  model-time methods depends on them.

### UC-3: "How much will this cost?" (the weekly task of UC-2)

- **Status:** built: `Task(cost=)` and `TaskDue.cost`.
- **Who asks:** the same planner, budgeting the rest of the year.
- **What they know:** $250 each time, the same every time.
- **The answer, by hand:** **$3,000**: 12 times at $250.
- **How it is solved:** the cost each time times the count, exact. A cost
  never given is `None`, so it is not taken for a free task.
- **Checks:** the cost is the count times the cost each time, for any
  period; `None` and 0 kept apart.

### UC-4: "What about the first Tuesday of the month? And on the 30th of every month?"

- **Status:** built: `Recurrence.monthly(weekday="Tuesday", nth=1)` and
  `Recurrence.monthly(day=30)`.
- **What they know:** the rule and the period, from 11 October to 31
  December 2026.
- **The answer, by hand:** the first Tuesday: **3 November and 1
  December** (October's, the 6th, is past); the 30th: **30 October, 30
  November and 30 December**.
- **Decisions (the maintainer's, recorded with UC-4):**
  - A short month falls on its last day by default (28 February, or the
    29th in a leap year); `short_months="skip"` leaves it without one.
  - python-dateutil does the arithmetic, behind readable rules. It came
    with every install already (through surpyval's pandas) and is now a
    dependency of its own (2.8.2 or later).
- **Checks:** February under each option, a leap year, the 31st (12 times
  a year, or the 7 long months), and random rules against the calendar
  walked a day at a time.

### UC-10: "My pump runs 06:00 to 22:00 on weekdays and is serviced every 500 running hours. When is each service due?"

- **Status:** built: `DutyPlan(Shifts(...))`, `Usage(500, "hours")` and
  `Task.due(usage=)` reproduce the three dates with every run going
  ahead (`test_uc10_pump_every_500_hours`); with only some runs going
  ahead, `DutyPlan(..., utilisation=0.9, lost="runs")` gives each date's
  median, with its 5th and 95th percentiles as `earliest` and `latest`
  (`test_schedule_lost_runs.py`). `utilisation=` alone still counts each
  planned hour as its share, an expected value (see UC-32 to UC-37).
- **Who asks:** a planner whose maintenance is set by use (running hours,
  starts), with an operating schedule, and who knows that not every
  planned run goes ahead ("only 9 runs in 10 go ahead: when is the
  500-hour service due, and how early or late could it be?").
- **What they know:** the pump runs Monday to Friday 06:00 to 22:00 (16
  hours a run); its meter read 12,340 hours before Monday 12 October
  2026's start; the service is every 500 hours, last done at 12,000; 9
  runs in 10 go ahead, each by chance, whatever the others do.
- **The answer, by hand (every run going ahead):** 12,500 h at **Fri 23
  Oct 22:00** (the stop); 13,000 h at **Tue 8 Dec 10:00** (mid-run);
  13,500 h at **Wed 20 Jan 2027 14:00**. Two in the rest of 2026; at a
  flat 16 hours every day it would have been three (21 Oct, 22 Nov, 23
  Dec), so the schedule matters.
- **The answer, by hand (9 runs in 10):** a reading `16 m + x` hours on
  (`0 < x <= 16`) is reached `x` hours into the run that is the `(m +
  1)`th to go ahead, which is the `n`th planned run with the chance
  `P(N <= n) = P(Binomial(n, 0.9) >= m + 1)` (the negative binomial). So
  the date at chance `q` is the first planned run `n` with that chance
  at least `q`, at `06:00 + x`:
  - 12,500 h is 160 h on, ten runs (`x = 16`, at 22:00): all of the
    first ten go ahead with chance 0.9^10 = 0.349, so the 5th percentile
    is **Fri 23 Oct** (the 10th run); the median the 11th run, **Mon 26
    Oct** (0.697); the 95th the 13th, **Wed 28 Oct** (0.966), all 22:00.
  - 13,000 h is 660 h on, 41 runs and 4 h (10:00 of the 42nd run to go
    ahead): **Wed 9 Dec** (the 43rd planned run, 0.062), **Mon 14 Dec**
    (the 46th, 0.507) and **Mon 21 Dec** (the 51st, 0.972); the 10% and
    90% dates are Thu 10 Dec (the 44th, 0.170) and Fri 18 Dec (the
    50th, 0.942).
  - 13,500 h is 1,160 h on, 72 runs and 8 h (14:00 of the 73rd): **Tue
    26 Jan** (the 77th, 0.106), **Mon 1 Feb** (the 81st, 0.578) and
    **Mon 8 Feb 2027** (the 86th, 0.954).
  The median is not the expected readings' date: counting 0.9 of each
  planned hour, 45 runs give 648 h and the last 12 h take 13 h 20 min
  of the 46th, **Mon 14 Dec 19:20**, where the median is 10:00.
- **How it is solved:** exact. The planned runs from when the meters
  were read each go ahead with their part's `utilisation` (a run cut by
  an outage goes ahead or not as a whole; the parts of a run either side
  of a specific part's span are runs of their own); what a `Rate` or
  `Continuous` part gives is sure. Run by run, the distribution of the
  hours the runs gone ahead add up to is worked out (each run a
  two-point mixture, equal totals merged); the chance the reading is
  reached by a moment is then a sum over that distribution, a step
  function between the runs' starts and ends, and each percentile is the
  first moment it reaches its chance. Where the runs are alike this is
  the negative binomial above.
- **Decisions recorded:** with no time zone, clock times with no daylight
  saving; the forecast reports when the meter crosses (and the stops
  either side).
  - `lost="hours"` (the default) keeps `utilisation` an expected value,
    and every result as it was; `lost="runs"` loses whole runs, each
    independently. Either way the readings, the months' hours and model
    time are the expected values (the same under both).
  - With `lost="runs"`, `moment` is the median moment, and `earliest`
    and `latest` the 5th and 95th percentiles (90% of outcomes,
    two-sided, as the forecasts' ranges are). A task by use falls due at
    its median, and counts again from its due reading (it met that
    reading at its median moment) plus the hours expected between then
    and when it was done (at a later visit); any due reached by when it
    was done (by `when`'s rule) it met, so on fixed readings the next is
    the first not reached, and reset it is an interval on from the most
    it had reached then (the largest of the totals the runs may have
    made by then that the same rule takes as reached, found by halving
    them); with every run going ahead its dates are the plain ones.
  - The runs go ahead or not from when the hours were read (from the
    start where they were not read, counted from 0 there): a reading
    taken after the start is refused, and one taken before it counts
    the runs since. A percentile that falls before where the search
    starts (the forecast's start, or `due`'s `start`) is that start: the
    reading may have been reached by then: it is reached already where
    its chance by then is at least a half (its median at or before it),
    and a task by use overdue then, on fixed readings, passes every due
    reached by then (by the same rule) to the first that is not; reset,
    it counts on from the most it had reached. `fill="top_up"` with
    specific parts is refused (its budget would rest on which of their
    runs go ahead). `due` searches on past the expected readings' last,
    since a median can be beyond it.
  - The runs are folded in once, on the first reading asked for. The
    total of the runs over is kept whole only at a few run ends (once
    the runs since the last would add up to more totals than its square
    root), with each total's chance at or above it, and each interval
    between the runs' starts and ends keeps the small distribution of
    the runs since (#665): the chance a reading is reached is a sum over
    it, each term found by halving the kept totals. Each reading is
    answered by halving the intervals: five years of shifts every day
    take 1.4 s and 60 MiB (by `tracemalloc`) for the first, where every
    run end's distribution took 3.5 s and 657 MiB.
  - Only the hours are worked out so: another meter that moves with the
    runs (starts, a meter per hour or per run) is refused there, saying
    so (even a reading reached already, as `starts=0`), and a meter of a
    sure `Rate` of its own is read plainly; a range
    of rates of hours with whole runs lost is refused (an assumption and
    a chance: give one).
- **Checks:** `test_uc10_dates_with_nine_runs_in_ten` (the dates above,
  and each against the binomial worked out in the test),
  `test_against_every_outcome_enumerated` (five runs of different
  lengths at 0.6, one split by an outage, a sure rate after them: every
  one of the 32 outcomes worked out as the plan with the runs not going
  ahead as outages, the percentiles to the second),
  `test_a_specific_run_inside_a_shift`,
  `test_a_reading_at_a_run_s_end_stays_reached`,
  `test_counted_from_when_the_meters_were_read`,
  `test_tasks_at_every_run_are_the_plain_ones` (with visits, resets and
  overdue), `test_due_goes_on_past_the_expected_readings`,
  `test_a_reading_before_the_start_counts_its_runs_from_then`,
  `test_unread_hours_count_their_runs_from_the_start`,
  `test_due_from_a_later_start_never_before_it`,
  `test_many_readings_in_one_pass`, `test_a_sure_meter_of_its_own_is_plain`,
  `test_uc10_ten_fifty_and_ninety_percent`,
  `test_runs_of_two_lengths_and_an_outage_against_a_simulation` (weekday
  and Saturday runs at 0.7, a run split by an outage, 200,000 seeded
  plans laid out by hand: each percentile within four standard errors),
  `test_every_run_going_ahead_is_the_plain_date`,
  `test_readings_are_the_expected_values_either_way`,
  `test_a_task_by_use_takes_the_median`, `test_a_rate_is_sure`,
  `test_reached_already_by_its_chance_not_by_the_expected_reading`,
  `test_an_overdue_task_by_use_moves_past_what_it_met` (two runs of a
  chance near a half, against the chances by hand),
  `test_an_overdue_task_by_use_at_a_chance_of_exactly_a_half`,
  `test_an_overdue_task_by_use_a_bit_off_a_multiple` (each against
  `usage.due`), `test_a_reset_task_counts_on_from_the_reading_it_met`,
  `test_a_task_by_use_at_visits_passes_what_it_met`,
  `test_a_reset_task_met_a_total_the_runs_made` (a run of 10 h 0 min
  17 s before the start, readings to 1e8 h, exactly),
  `test_a_reset_task_done_in_a_run_at_a_large_reading` (a run going on
  at the start, readings to 1e8 h), saving and the refusals.

### UC-28: "Our shutdown overhaul is on the first Tuesday of November, every year. When are the next three?"

- **Status:** built: `Recurrence.yearly(month=11, weekday="Tuesday",
  nth=1)`.
- **Who asks, and why:** a planner booking an annual shut on a weekday
  pattern; a yearly rule kept to the anchor's day of the month cannot say
  it.
- **What they know:** the rule, and today, 14 November 2026.
- **The answer, by hand:** **2 November 2027, 7 November 2028, 6 November
  2029** (1 November 2027 is a Monday; 1 November 2028 a Wednesday, so the
  first Tuesday is the 7th; 1 November 2029 a Thursday, so the 6th). The
  2026 one, 3 November, is past.
- **How it is solved:** dateutil's yearly rule with the month and the
  weekday's position in it (`BYMONTH=11;BYDAY=+1TU`). Exact.
- **Checks:** the dates; the gaps are 364 or 371 days, never a fixed
  period (so routes that need a period take these as given times); the
  rule's `describe()` says "the first Tuesday of November, every year";
  its iCalendar text, read back by dateutil, gives the same dates.

### UC-29: "Our weekend crew works the first Saturday of each month. And the fifth Saturday, when there is one?"

- **Status:** built: `Recurrence.monthly(weekday="Saturday", nth=1)` and
  `nth=5`, with `Recurrence.notes` listing the months without one.
- **Who asks:** a planner whose crew rosters on weekday patterns.
- **What they know:** the rule; from today, 14 November 2026.
- **The answer, by hand:** the first Saturday: **5 December, 2 January, 6
  February, 6 March** (to 31 March 2027; 7 November is past). The fifth
  Saturdays of 2027: **30 January, 29 May, 31 July, 30 October**, four;
  the other **eight months have none** and are skipped (a month has a
  fifth Saturday only when it has 29 or more days and starts close enough
  before a Saturday: 1 January 2027 is a Friday, so January's Saturdays
  are the 2nd, 9th, 16th, 23rd and 30th).
- **Decisions:** a fifth weekday is allowed (it was refused before), and
  the only sensible meaning for a month without one is to skip it; the
  result says how many and which (`notes(...).missing_months`, and a line
  in `TaskDue.notes`). The same for the 31st with `short_months="skip"`.
- **Checks:** the dates; the missing months are exactly the months on the
  rule's cycle with no date, on random rules.

### UC-99: "The lifting gear is inspected on the last working day of each quarter, and the meters are read on the 15th, or the next working day. When is that, round our holidays and the Christmas shut?"

- **Status:** built: `Recurrence.monthly(workday=-1, ...)` (and
  `yearly(month=, workday=)`), and days of the week in `excluding=`, which
  `moved=` steps over with the dates.
- **Who asks:** a planner whose tasks are fixed to the working calendar: a
  statutory inspection by the last working day of the quarter, a reading,
  a return or a payment that waits for the next working day (the Reliafy
  app's "which day" picker).
- **What they know:** the rule; which days of the week are worked (Monday
  to Friday, or a Sunday to Thursday week); the site's own holidays and
  shuts, as dates.
- **The answer, by hand:**
  - *The last working day of each quarter*, Monday to Friday, the plant
    shut from 24 December 2027 to 2 January 2028 and from 23 December 2028
    to 1 January 2029: 2027's quarters end on a Wednesday, a Wednesday, a
    Thursday and a Friday inside the shut, so **31 March, 30 June, 30
    September and Thursday 23 December 2027**; 2028's end on a Friday, a
    Friday, a Saturday and a Sunday inside the shut, so **31 March, 30
    June, Friday 29 September and Friday 22 December 2028**. With no shut
    the two Decembers are the 31st and the 29th.
  - *The first working day of each month*, with 1 January, 26 and 29
    March, 3 May and 31 May 2027 holidays: **4 January, 1 February, 1
    March, 1 April, 4 May and 1 June 2027** (1 May is a Saturday and
    Monday the 3rd a holiday). The fifth: 8 January, 5 February, 5 March,
    7 April, 10 May, 7 June.
  - *The 15th, or the next working day*, in 2027: the 15th itself but in
    May (a Saturday: **Monday 17 May**) and August (a Sunday: **Monday 16
    August**).
  - *A Sunday to Thursday week:* the last working days of 2027's quarters
    are 31 March, 30 June, 30 September and **Thursday 30 December**.
- **How it is solved:** exact. A working day is a day that is not
  excluded, and nothing else is needed: `excluding=` takes days of the
  week beside its dates and ranges, so a move steps over weekends and
  holidays alike, however they fall together. `workday=n` is the `n`-th
  day of the month that is not excluded, counted from the month's days
  one by one.
- **Decisions (defaults):**
  - With `workday=` and no day of the week excluded, the working days are
    Monday to Friday, which `describe()` says.
  - RePyability ships no holidays: the caller passes the dates.
  - A month with no such working day (the 23rd in most months, or a month
    shut throughout) has no date that month, and `notes()` says which; a
    *moved* date, such as the 31st moved to the day before, goes out of
    the month instead.
  - Refused, saying what to do: `moved=` with `workday=` (a working day is
    never excluded); every day of the week excluded; a rule that falls
    only on days of the week it excludes (every other Saturday, with no
    weekends), which would have no dates.
  - `to_rrule()` writes a working day of the month where only days of the
    week are excluded (iCalendar's `BYDAY` with `BYSETPOS`); with dates
    excluded too, iCalendar has no words for it, and the refusal says to
    give the dates.
- **Found on the way:** `to_rrule()` wrote a yearly rule in a season of
  months on every month of the season (1 June, in April to September, came
  out as the 1st of all six); its month is in its season, so the season
  has nothing to add.
- **Checks:** the dates above; random rules with days off, holidays and
  each move against their definition walked a day at a time; the last
  working day against the 31st moved to the day before, and the first
  against the 1st moved after, wherever each month has a working day; the
  months without one; the words, the saved form and the iCalendar text
  read back; the refusals.

### UC-108: "The new gearbox is checked every Monday for its first three months, then on the first Monday of each month. Its oil is sampled every 2 weeks for those three months, then every 3. On which dates, this year and next?"

- **Status:** built: `until=` on `Recurrence.every`, `weekly`, `monthly`
  and `yearly`, the last date the rule may fall on. The job is one `Task`
  with two rules, `every=` the one that ends and `also=` the one after.
- **Who asks, and why:** whoever puts a machine into service, or back
  into it: checks are close together while it beds in and thin out once
  it has. The same words cover a temporary check until a modification is
  made, and a contract's visits until it runs out. (By running hours, a
  first service at its own reading is UC-103.)
- **What they know:** the date it goes into service, Monday 4 January
  2027; how long the close checks go on, to 31 March; the two rules.
- **Today:** the weekly dates typed in one by one, or
  `Recurrence.on(rule.dates("2027-01-01", "2027-03-31"))`, which keeps
  the dates and not the rule.
- **The answer, by hand:**
  - *The checks.* Mondays 4, 11, 18 and 25 January, 1, 8, 15 and 22
    February, 1, 8, 15, 22 and 29 March: **13**. Then the first Mondays:
    5 April, 3 May, 7 June, 5 July, 2 August, 6 September, 4 October, 1
    November and 6 December: **9**. So 22 in 2027, and 12 in 2028.
  - *The samples*, from 4 January: 18 January, 1 and 15 February, 1, 15
    and 29 March; then 3 months from the last one, **29 June, 29
    September and 29 December**.
- **How it is solved:** exact. The rule's own dates stop at the last one
  it may fall on, as they start at its anchor. For the samples the longer
  interval needs no start of its own: "whichever comes first" is the
  shorter one while it lasts, and the longer one counts from when the job
  was last done.
- **Decisions (defaults):**
  - The last date is included, as iCalendar's `UNTIL` is and as every
    period here includes its ends.
  - It is the rule's own dates that it ends, before a move: the 31st kept
    to working days (`moved="after"`) until 31 January may still fall on
    1 February.
  - An interval counted from when the job was last done keeps its end: a
    sample taken late moves the next one, and not the end.
  - Given dates (`Recurrence.on`) end by themselves and take no `until=`.
  - An end before the rule's first date is refused: it would give no
    dates.
  - A task whose every rule ends has no value for ever, and the refusal
    says which period has the whole of it. Beside a rule that goes on, it
    has.
  - A shut given to a replacement policy goes on for ever, so a rule that
    ends is refused there, saying to give its dates.
  - It is saved as version 2, which an earlier release refuses, saying to
    upgrade: it would have read a rule that goes on. The first reading of
    UC-103 is saved so too, which one would have passed over.
- **Learned:** a task that fell due after its last visit was left out
  without a word (visits on given dates end as well): `Task.due` and
  `work_by_period` now say so.
- **Checks** (`test_schedule_rules_that_end.py`): the dates above; random
  rules, holidays and moves cut at a last date, each walked a day at a
  time, and their iCalendar text read back; a job last done late, or
  overdue once its rule is over; visits, packages, a duty plan's extra
  runs and a replaced part on rules that end; the value for ever against
  the two rules' own. And rules that end in the random walk
  (`test_schedule_walked.py`).

### UC-109: "The crane's brakes are checked every 10 working days, first on Monday 4 January 2027. When, round our holidays? And the report is due 5 working days after an inspection: when is that, over the Christmas shut?"

- **Status:** built: `"working days"` as the unit of `Recurrence.every`.
- **Who asks, and why:** a crew whose equipment, or whose own time, is
  counted in days worked: a plain fortnight brings the check a day early
  after a holiday, and lands on the next one. And whoever has a
  deadline in working days, as contracts and procedures give them.
- **What they know:** the first date, the site's holidays and shuts, and
  which days of the week are worked if not Monday to Friday.
- **Today:** a two-weekly rule moved off the holidays, which is right only
  until the first one.
- **The answer, by hand**, with 26 January, 26 March and 29 March
  holidays:
  - *The checks.* 4 January; ten on, Monday 18 January; then 19 to 22, 25,
    27 to 29 January, 1 and 2 February, so **Tuesday 2 February**; 16
    February, 2 and 16 March; then 17 to 19, 22 to 25, 30 and 31 March and
    1 April, so **Thursday 1 April**; 15 and 29 April. With no holidays,
    every other Monday. Done on Wednesday 20 January, two days late, the
    next is ten working days from then: **Thursday 4 February**.
  - *The report.* Inspected on Wednesday 22 December 2027, with the plant
    shut from the 24th to 2 January: the 23rd, then 3, 4, 5 and 6 January,
    so **Thursday 6 January 2028**. Inspected on a Saturday, the 11th: the
    following Friday, the 17th.
- **How it is solved:** exact, by numpy's own count of working days
  (`busday_count`, `busday_offset`), given the days of the week worked and
  the excluded dates. Each date is reached from the anchor at once, so one
  far on costs no more than one near.
- **Decisions (defaults):**
  - A working day is what it is for `workday=` (UC-99): a day that
    `excluding=` leaves in, Monday to Friday where it names no day of the
    week.
  - The anchor is the first date, if it is a working day. If it is not (a
    task last done on a Saturday), the first is the `n`-th after it.
  - A date never needs moving, so `moved=` is refused, and out of season
    the count goes on, as every other interval's does.
  - iCalendar has no words for it (`INTERVAL` with `BYDAY` counts
    calendar days), so `to_rrule()` refuses, saying to give the dates.
- **Checks** (`test_schedule_working_days.py`): the dates above; random
  intervals, weeks, holidays and seasons counted a day at a time; the
  words, the saved form and the refusals. And intervals in working days in
  the random walk, tasks done late among them (`test_schedule_walked.py`).

### UC-30: "The oil change is every 12 months or on the 5-monthly service, whichever comes first, and the crew only visits on Tuesdays. When is it done, and how late?"

- **Status:** built: `Task(every=, also=, last_done=, visits=,
  tolerance=, resets=)`.
- **Who asks:** a planner with tasks set by two limits (the usual one is
  "250 hours or 12 months"; the hours limit plugs in with tasks by use),
  and work done only on crew visits.
- **What they know:** each limit; when the task was last done; when the
  crew visits; how many days late still counts as on time.
- **The answer, by hand:**
  - *Two limits:* every 30 days or on the 1st of the month, last done on
    10 January 2027: due 1 Feb (the 1st, before 9 Feb), 1 Mar (before 3
    Mar), 31 Mar (30 days from 1 Mar, before 1 Apr), 1 Apr; the result
    says which limit set each.
  - *Visits:* every 3 months, last done 20 September 2026, visits on
    Tuesdays, 3 days' tolerance: due 20 Dec, done Tue 22 Dec (2 days late,
    on time); counting again from the visit, due 22 Mar 2027, done Tue 23
    Mar (1 day); due 23 Jun, done Tue 29 Jun (6 days, late); due 29 Sep,
    done Tue 5 Oct (6 days, late).
  - *Overdue:* every month, last done 10 March, asked from 1 June: it was
    due on 10 April, so it is overdue, assumed done on 1 June, and then due
    on 1 July and 1 August.
- **Decisions (each said in the result):**
  - A forecast assumes each time is done on its due date, or at the first
    visit on or after it (never early). Due on a visit's day, it is done
    when it falls due, as with no visits; due before a visit, it is done
    at the visit's start (a task by use then met the reading there).
  - An interval (`Recurrence.every`) counts again from when the task is
    done; a pattern (weekly, monthly, yearly, given dates) keeps its own
    dates, its next being the first after the task was done. `resets=`
    overrides both, and `TaskDue.resets` says which applied. Done on its
    own due date, an interval keeps its anchor's day (31 January, 28
    February, 31 March), rather than drifting to the 28th.
  - Once a task is done, a resetting limit counts again from then, whichever
    limit set the date.
  - An overdue task appears once, with its first missed due date, done at
    the period's start; the later missed dates are not listed (it is done
    once).
  - A visit that does the task covers any of a fixed rule's dates before
    it (a weekly task with monthly visits is done monthly).
- **Checks:** the dates above; with no last done and no visits, a task's
  dates are its rule's, on random rules; the task through JSON and back;
  a stand-in limit by use through the hook, mixed with a calendar limit.

### UC-31: "How much work is coming each month: how many tasks, how many hours, what cost?"

- **Status:** built: `work_by_period(tasks, period, start, end)` returning
  a `WorkByPeriod`.
- **Who asks:** a planner building next year's labour plan and budget
  (UC-1's table, without the probabilities).
- **What they know:** the tasks, each with its hours and cost where known;
  the periods (day, week, month, quarter, year); the dates.
- **The answer, by hand:** from 16 November 2026 to 15 November 2027, an
  inspection every Monday (1.5 h, $120), a service every 3 months from 20
  December (4 h, $480) and the overhaul on the first Tuesday of November
  (40 h, no cost given): **53 inspections** (3 in the rest of November,
  then 4, 4, 4, 5, 4, 5, 4, 4, 5, 4, 4, and 3 in 1 to 15 November 2027),
  **4 services** (December, March, June, September) and the overhaul on 2
  November 2027. December's work: 4 inspections and a service, 10 hours,
  $960.
- **Decisions:** each task counts in the period it is done in (after its
  visit); the first and last periods are cut to the dates asked; weeks run
  Monday to Sunday; tasks with no hours or no cost are named
  (`no_hours`, `no_cost`) rather than counted as 0. Financial years are
  UC-78's.
- **Checks:** the counts above; the periods add up to each task's whole;
  the periods cover the dates asked with no gap.

### UC-101: "Pump A runs on weekday shifts and pump B round the clock. Both are serviced every 500 hours, and there is a lubrication round on the first Monday of the month. How much work is that in each month?"

- **Status:** built: `usage=` of `work_by_period` takes each task's
  forecast by its name, `{"Pump A service": usage_a, "Pump B service":
  usage_b}`, beside one forecast for all.
- **Who asks:** the planner of UC-31, once the site has more than one
  machine: each asset has its own duty and its own meter.
- **What they know:** each asset's duty plan and meter readings now; each
  task, its limit, and the reading when it was last done; the calendar
  tasks.
- **The answer, by hand**, January to June 2027:
  - *Pump A* runs Monday to Friday, 07:00 to 17:00, and shows 12,000 h at
    the start of Friday 1 January; last serviced at 11,800 h, it is due at
    12,300 h, the end of the 30th day: **Thursday 11 February**; then 50
    days on, **Thursday 22 April** (and 1 July).
  - *Pump B* runs all the time and shows 8,000 h; last serviced at 7,900
    h, it is due at 8,400 h, 16 days and 16 hours on: **17 January**; then
    every 20 days and 20 hours: 7 and 28 February, 21 March, 11 April
    (at midnight), 1 and 22 May, 12 June.
  - *The round* is on 4 January, 1 February, 1 March, 5 April, 3 May and 7
    June.
  - So **2, 4, 2, 3, 3 and 2** jobs in the six months, 16 in all: 10
    services and 6 rounds. At 6 hours a service and 2 a round: 8, 20, 8,
    14, 14 and 8 hours.
- **How it is solved:** each task's dates on its own forecast (UC-2,
  UC-32), counted by period as UC-31's.
- **Decisions (defaults):**
  - A task by use with no forecast of its own is refused by name, as is a
    forecast for a name that is no task's. A calendar task needs none.
  - The forecasts may be of different meters, zones and lengths.
- **Found on the way:** a forecast that ends before the dates asked for do
  left out what falls due by use after it, with no word: a year's plan on
  a forecast of three months showed nothing from April. `Task.due`,
  `work_by_period` and `Strategy.visits` now say so in their `notes`, with
  the date to forecast to (a forecast to 31 December ends as that day
  starts).
- **Checks:** the dates and the counts above; each task's dates against
  `Task.due` on its own forecast; the notes; the refusals.

### UC-47: "I have a $250 task every 30 days from today. At 7% a year, what is it worth this year, and if it goes on for ever?"

- **Status:** built: `Task.due(start, end, discount=)` (`TaskDue.npv`,
  `eac`), `work_by_period(..., discount=)` (`WorkByPeriod.npv`,
  `total_npv`, `eac`) and `Task.long_run_value(start, discount)`
  returning a `LongRunValue`.
- **Who asks:** the owner of a maintenance budget comparing a recurring
  task with a one-off spend (a modification that removes the task), who
  has the NPV of replacement policies in model time and asks whether the
  scheduled work ties into it.
- **What they know:** the task, its rule and its cost each time; today's
  date (20 November 2026 here); the yearly discount rate.
- **The answer, by hand:** from 20 November 2026 to 19 November 2027 the
  task is done on days 0, 30, 60, ..., 360: **13 times, $3,250**. Each is
  worth `250 / 1.07^(days / 365.25)` today: 250.00, 248.61, 247.24,
  245.87, 244.50, 243.15, 241.80, 240.46, 239.13, 237.80, 236.49, 235.18
  and 233.87, **$3,144.10** in all. By quarter (the first and last cut to
  the dates): 2, 3, 3, 3 and 2 tasks; $498.61, $737.61, $725.41, $713.42
  and $469.05. Repeating for ever it is a geometric sum, `250 / (1 -
  1.07^(-30 / 365.25))` = `250 / 0.0055417` = **$45,112**. The equivalent
  annual cost of the perpetuity is `45,112 × ln(1.07)` = $3,052 a year
  (a little more than 12.175 tasks a year at $250, $3,044, because each
  interval's task is paid at its start).
- **How it is solved:** the dates a task is done on are known, so a
  period's present value is a finite sum, each cost discounted from the
  date the task is done (after its visit), in the period it is counted
  in. For ever: a plain interval of days or weeks (no second limit,
  visits, season or excluded dates) repeats exactly from the second time
  it is done, so the first is discounted on its own and the rest are the
  geometric sum above (`method="closed form"`). Any other task (the first
  Tuesday of the month, every 3 months, a task waiting for visits, two
  limits) is summed date by date (`method="summed"`): a task is done at
  most once a day, so the dates after day `T` are worth less than `cost ×
  v^(T+1) / (1 - v)` with `v = 1.07^(-1 / 365.25)`, and the sum stops
  where that bound is under `precision` (1e-9 by default) of what is
  summed, reporting the bound. At 7% that is some 360 years of dates. The
  first Tuesday of every month at $250 is worth **$44,350.51** (12 a
  year, the first on 1 December).
- **Decisions (defaults):**
  - `discount` is the yearly effective rate, discounted to `start`.
  - `eac` is the steady cost **a year** over the period (both dates
    included) worth the present value, as the dated policies' `eac`; at a
    discount of 0 it is the cost over the period's years.
  - Tasks with no cost stay named in `no_cost`, and a note says the
    present values leave them out; a task with no cost has no `npv`.
  - **Refused, saying what to run:** a long-run value at `discount=0`
    (the costs add up without end); a task on given dates, or done at
    visits on given dates (they end: `due` to the last date is the whole
    value); a limit by use (`Usage` follows a usage forecast, which
    ends); a rate so low that the sum does not settle to `precision` by
    the year 9999, where dates stop (under about 0.3% a year at 1e-9).
  - A date far from a rule's anchor is now found without walking to it
    from the anchor (`Recurrence._counted_from`): the same dates, in a
    time that no longer grows with the distance.
- **Checks:** `test_uc47_thirty_day_task_this_year_and_for_ever` (the
  numbers above to the cent), `test_long_run_against_100000_dates`,
  `test_a_pattern_for_ever_against_2000_years_of_dates` (the first
  Tuesdays worked out without `Recurrence`),
  `test_no_discount_leaves_results_as_they_were`,
  `test_discount_of_zero_is_the_plain_total`,
  `test_periods_present_values_add_up`,
  `test_long_run_with_visits_and_overdue`,
  `test_what_has_no_long_run_value_is_refused` and
  `test_far_dates_are_the_anchors_own`.

### UC-78: "Our financial year starts 1 July. Give me the work and costs by financial year and quarter."

- **Status:** built: `year_start=` (a month, 1 to 12 or a name) on
  `work_by_period`, `failures_by_period`, `events_by_period`,
  `task_value` and `UsageForecast.by_period` (and so on `UnitPlan`'s
  `events_by_period` and `failures_by_period`, which pass it on).
- **Who asks:** UC-31's budget holder, whose budget runs by financial
  year and is reported by its quarters, not January to December.
- **What they know:** UC-31's tasks (an inspection every Monday, 1.5 h
  and $120; a service every 3 months from 20 December, 4 h and $480; the
  overhaul on the first Tuesday of November, 40 h, no cost given);
  UC-38's wear ring on the weekday pump; UC-39's pump failing at a
  constant rate; the year's first month (July).
- **What they want back:** the same tables as UC-31, UC-38 and UC-39,
  cut at the financial year's edges.
- **The answer, by hand:**
  - *The work*, from Monday 16 November 2026 to 30 June 2028: the
    financial year to 30 June 2027 has **33 inspections** (3, 4, 4, 4,
    5, 4, 5 and 4 Mondays from November to June) and **3 services** (20
    December, 20 March, 20 June): 36 tasks, **61.5 h, $5,400**. The year
    to 30 June 2028 has **52 inspections** (366 days from Thursday 1
    July 2027: 52 weeks and a Thursday and Friday), **4 services** and
    the overhaul (2 November 2027): 57 tasks, 78 + 16 + 40 = **134 h**,
    $6,240 + $1,920 = **$8,160** (the overhaul has no cost). A year
    from July has the calendar's quarters (July, October, January,
    April), so its quarters are UC-31's; a retailer's year from 1
    February has quarters from February, May, August and November: the
    first, 16 November 2026 to 31 January 2027, holds 11 inspections and
    a service, **$1,800**.
  - *The ring* (UC-38, from 16 November 2026 to 1 December 2027): the
    pump runs 176 + 368 + 336 + 320 + 368 + 352 + 336 + 352 = **2,608
    h** to 30 June 2027, and 1,744 h after. The chance the ring fails in
    the first financial year is `1 - R(5,200 + 2,608) / R(5,200)`:
    (7,808 / 9,000)^2.5 = 0.70104, so `1 - exp(-(0.70104 - 0.25375))` =
    **36.06%**; counting the new ring's failures too, **0.365**
    failures, then **0.257** in the five months of the next year (UC-38's
    first eight months added, and its last five).
  - *The system* (UC-39's pump, a failure per 2,000 h, repaired at
    once, through 2027): January to June has 181 days, 4,344 h:
    **2.172 failures**; July to December 184 days, 4,416 h: **2.208**.
- **How it is solved:** exact, as before: only the periods' edges move.
  One function gives a period's first day (`_meters.period_start`): a
  quarter or year starts in the month `year_start`, and the next is a
  whole number of months on. `work_by_period` counts each task in the
  period it is done in, and the forecasts put each period's end on the
  model's clock as they did; nothing else changes.
- **Decisions (defaults):**
  - **A month, not a day:** a financial year starts on the 1st of the
    month given (1 July, 1 April, 1 October, 1 February). A year from 6
    April, or a 4-4-5 calendar of weeks, is not built.
  - Quarters are counted from the year's first month; days, weeks and
    months are the calendar's whatever `year_start` is.
  - **A financial year is named by the year it ends in** (the
    maintainer's, 8 December 2026): July 2026 to June 2027 is 2027, and
    its quarters belong to that year (July to September 2026 is its
    first quarter). The results name each period by its first and last
    dates, which say it without a label.
  - `year_start=1` (the default) is the calendar year, and every result
    is as it was.
- **Checks** (`test_schedule_financial_periods.py`): the work above,
  by year and by quarter, and each period against the tasks' dates
  counted by hand; a February start's quarters; the ring's first-failure
  chance against the closed form and its years against the months
  added; the system's years against the rate times the hours; every
  start month's periods covering the span with no gap, starting in the
  right month and adding up to the calendar's; a name and a number
  alike; the refusals.

## Duty plans and the date ↔ usage map

These use cases are answered by `DutyPlan`, `UsageForecast` and the
`Usage` limit on a `Task`. Every answer was worked by hand from the
clock times and the calendar before the code, and each is a test in
`test_schedule_usage.py` or `test_schedule_duty.py`. UC-10 (tasks by use
on an operating schedule) is answered by the same code: its three dates
(Fri 23 Oct 22:00, Tue 8 Dec 10:00, Wed 20 Jan 2027 14:00) are
`test_uc10_pump_every_500_hours`.

### UC-32: "My pump runs Monday to Friday, 06:00 to 22:00. Its meter read 12,340 h at the start of Monday 16 November 2026. How many hours will it run each month, and when does its 2,000-hour service fall due?"

- **Status:** built: `DutyPlan(Shifts(...)).forecast(...)`, its `at`,
  `when`, `by_period` and `due`, and `Task(every=Usage(2000, "hours"))`.
- **Who asks, and why:** a planner putting a task counted in running
  hours on the calendar, and budgeting hours by month.
- **What they know:** the shift pattern, one meter reading and when it
  was taken, and the reading when the service was last done (12,000 h).
- **The answer:** 176 h in the rest of November (11 weekdays × 16 h),
  then 368, 336, 320, 368, 352, 336, 352, 352, 352, 352, 336 and 352 h
  (each month's weekdays × 16 h); the meter reads 16,692 h on 1 December
  2027. The service is due at 14,000 h, **Thu 8 April 2027 18:00**
  (1,660 h on: 20 weeks to Mon 5 April, then 16 + 16 + 16 h and 12 h into
  Thursday's run), and at 16,000 h, **Thu 30 September 2027 18:00** (25
  weeks later). The pump stops at 22:00 those days, when the work is
  done. At a flat 80 h a week the first date would show as Saturday 10
  April, a day the pump does not run.
- **How it is solved:** exact. The plan's runs are laid out between real
  instants, and each meter is a running total: straight lines while it
  runs, flat while it doesn't, stepping up at a run's start for
  `"starts"`. A crossing is found by searching the totals; the inverse,
  `model_time` and `moment`, is operating time since the start, the
  model's clock.
- **Checks:** `test_pump_hours_by_date_and_month`,
  `test_pump_service_due_mid_run`, `test_map_both_ways`,
  `test_task_by_use`.

### UC-33: "The generator is booked to run from 12:31 on Saturday to 03:27 on Sunday. Its meter reads 486.2 h. When is its 500-hour check due?"

- **Status:** built: `Runs`, and a crossing's stops.
- **The answer:** the run is 14 h 56 min; the meter reads 501.13 h after
  it. 500 h is 13.8 h (13 h 48 min) into the run: **02:19 on Sunday 15
  November**, with the stop after it at 03:27.
- **Checks:** `test_generator_concrete_run`.

### UC-102: "Our two pumps take turns, a week each, day and night, changing over on Mondays at 08:00. Each is serviced every 1,000 running hours. When is each one next due?"

- **Status:** built: a `Roster` whose stop is its start's time runs day
  and night through its days on, `Roster((7, 7), "2027-01-04", "08:00",
  "08:00")`; so does a `Shifts`, `Shifts("Mon-Fri", "06:00", "06:00")`.
- **Who asks, and why:** anyone with a duty and a standby unit. Each
  runs half of the time, but a week at a time, so its services come in
  its own weeks.
- **What they know:** when the pumps change over, and each one's meter
  now and when last serviced: on 1 January 2027 pump A shows 12,000 h,
  last at 11,500 h; pump B 9,000 h, last at 8,900 h. A's turn starts on
  Monday 4 January.
- **The answer, by hand:**
  - *Pump A* is due at 12,500 h, 500 h on: two turns (336 h), then 164 h
    into the third, which starts on 1 February: **Monday 8 February
    04:00**, four hours before it hands over. Then at 13,500 h: eight
    turns (1,344 h) and 156 h into the ninth, from 26 April: **Sunday 2
    May 20:00**.
  - *Pump B* is in a turn on 1 January, with 80 h of it left. It is due at
    9,900 h, 900 h on: those 80, four turns (672 h) and 148 h into the
    one from 8 March: **Sunday 14 March 12:00**. Then at 10,900 h: 80 h,
    ten turns and 140 h into the one from 31 May: **Sunday 6 June
    04:00**.
  - At a flat 84 h a week, A's first would show as Thursday 11 February,
    in B's week.
  - Each turn is one start: 26 a year for each pump.
- **How it is solved:** exact, as any shifts are: each day on is 24
  hours from its start, and a day's 24 hours go on into the run that
  starts as they end, so a turn is one run, with one start and one stop.
  At a site whose clocks change the turn those nights fall in is 167 or
  169 h.
- **Decisions (defaults):**
  - A stop at the start's time says "24 hours", as rosters are written
    (08:00 to 08:00). Leaving the stop out is still refused: a stop
    forgotten should not double the hours.
  - 24 hours go on into whatever starts as they end, a shorter shift
    included: Monday 06:00 to Friday 22:00 is `[("Mon-Thu", "06:00",
    "06:00"), ("Fri", "06:00", "22:00")]`, one run of 112 h. Two shifts
    that meet stay two runs, each with its start, as before.
  - Every day of the week, day and night, is refused: that is
    `Continuous()`.
  - In a season, each 24 hours counts by the day they start.
- **Learned:** a roster is a cycle with no first turn: before its anchor
  it runs back, so B is on duty on 1 January.
- **Checks:** the dates above; the two pumps together run every hour of
  the year; every answer against the turns written out as `Runs`, with an
  outage and with Sydney's clock changes; a forecast that starts or ends
  inside a turn; random plans against the duty walked a minute at a time
  (`test_schedule_walked.py`).

### UC-107: "We run weekdays, and the first Saturday of the month to 14:00. We shut on public holidays, and for two weeks from the second Monday of July. The pump is serviced every 1,000 running hours. When, over the next three years?"

- **Status:** built: the days of a `Shifts` may be a `Recurrence`, and
  each of `outages=` may be days and times as `Shifts` takes them, or a
  `Recurrence` alone for the whole of its days.
- **Who asks, and why:** a planner whose site is described by rules, not
  dates, and whatever keeps the plan for them: it should answer for any
  year, with nothing to type in again each January.
- **What they know:** weekdays 06:00 to 22:00; 06:00 to 14:00 on the first
  Saturday of each month; shut all day on 1 January and on 25 and 26
  December, and from 06:00 on the second Monday of July for 14 days. The
  pump's meter reads 0 h on 1 January 2027.
- **What they want back:** each service's date, and the hours each year.
- **Today:** every run and every shut typed out as dates, worked out from
  the rules by hand (`Recurrence.dates`), and again whenever the forecast
  goes further. The saved plan holds the dates, not the rules.
- **The answer, by hand:**
  - *Hours.* 2027 has 261 weekdays and 12 first Saturdays: 4,176 + 96 =
    4,272 h. The July shut (Monday 12 July 06:00 to Monday 26 July 06:00)
    takes 10 weekdays, 160 h, and New Year's Day, a Friday, 16 h; Christmas
    falls on a weekend. **4,096 h.** 2028: 4,160 + 96, less 160 for July
    (from the 10th), 32 for Christmas, and 8 for 1 January, which is the
    first Saturday: **4,056 h**. 2029: 4,176 + 96, less 160 (from 9 July),
    16 and 32: **4,064 h**.
  - *Services.* January 2027 gives 328 h (20 weekdays from the 4th, and
    Saturday the 2nd), February 328, March 376: 1,032 h, so 1,000 h came two
    weekdays before the end of March, **Monday 29 March at 22:00**. April
    360, May 344, June 360: 2,096 h, so 2,000 h is six weekdays before the
    end of June, **Tuesday 22 June at 22:00**. July is left with 200 h,
    August has 360, September 360: 3,016 h, so **Wednesday 29 September at
    22:00**. Then **Thursday 23 December at 22:00**. With no shut and no
    holidays, that last one would have been 11 weekdays earlier.
- **How it is solved:** exact. The rule gives the dates it falls on in the
  forecast's span (`Recurrence.dates`), looked for back to where a run or
  a shut that is still going on could have started, and each is laid out
  by the clock as a day of the week is. The outages are then put together,
  and each run cut by those that reach it.
- **Decisions (defaults):**
  - One kind of rule, the one tasks take.
  - The stop may be a number of hours, for what lasts longer than a day:
    14 × 24. It is by the clock, so two weeks from 06:00 end at 06:00
    whether or not the clocks have changed.
  - Outages may overlap (a holiday inside a shut) and count once. Two runs
    of one part may not, as before: with days of the week that is seen as
    the plan is made, with a rule only on the dates, so the forecast
    refuses it, naming the first. `excluding=["Mon-Fri"]` keeps a rule off
    the days already worked.
  - Hours a week have no meaning with a rule: read them from a forecast.
  - Past a forecast's end (`for_ever=True`) rules go on. One that names a
    date after the end (given dates, an exclusion, an anchor) is not the
    same year after year, and is refused as an outage there is.
- **Learned:** the walk below found a start left out, with dates typed in
  too, since outages were first built: a shut that ends exactly as one
  part of a plan hands over to another, inside a run of the second. The
  handover itself is no start, but coming back from the shut is.
- **Checks** (`test_schedule_site_rules.py`): the work above, by year; each
  hour's reading over three years against every date typed out, with no
  zone and in Sydney; a length over London's clock change; a forecast that
  begins inside the shut; outages that overlap or meet against one; the
  same duty written four ways, valued for ever; the saved form; the
  refusals. And random rules in random plans against the duty walked a
  minute at a time (`test_schedule_walked.py`).

### UC-34: "The conveyor runs about 3 hours a day, between 2 and 4 if I'm honest. The meter read 1,180 h on 1 December 2026 and its idlers are inspected every 250 h, last at 1,000 h. When are the next inspections?"

- **Status:** built: `Rate`, a range of rates, and `earliest`/`latest`.
- **The answer:** at 1,250 h, 70/3 = 23⅓ days on: **24 December 2026
  08:00**; at 1,500 h, 106⅔ days on: **17 March 2027 16:00**; then every
  83⅓ days. At 2 to 4 h a day the first is between **18 December 12:00**
  (4 h a day) and **5 January 2027 00:00** (2 h a day).
- **How it is solved:** each calendar period (here each day) gets the
  rate's amount spread evenly over its real length; a range gives a low,
  a middle and a high map, the middle answering, the others beside it.
  A rate is an assumption, and every answer from it says so (`exact` is
  False).
- **Checks:** `test_conveyor_general_rate_and_range`.

### UC-35: "Our standby generator runs about 15 hours a month on test runs. Its oil change is every 250 hours or 12 months, whichever comes first. Which limit actually sets the date?"

- **Status:** built: a `Task` with `every=Usage(250)` and
  `also=Recurrence.every(12, "months", ...)`; `TaskDue.notes` says when
  a limit set none of the dates, and how far behind it was.
- **The answer:** 250 h at 15 h a month takes 16⅔ months, so **the
  12-month limit sets every date** (14 November 2027, 14 November 2028;
  `limits` says `"also"` for each); the hours would not be reached until
  4 April 2028, about 4.7 months after the first calendar date. The
  hours limit is doing nothing, and the result says so in `notes`: "The
  limit "every 250 hours" set none of the dates: when the task was first
  due (2027-11-14, by the other limit), it would not have been reached
  until 2028-04-04, about 4.7 months later." (A month here is 30.44
  days; a gap under 60 days is given in days; a forecast too short to
  reach it says it would not be reached within the forecast.)
- **Checks:** `test_two_limits_the_calendar_first`, and
  `test_two_limits_the_hours_first` for the reverse on the pump (there
  the 12-month limit sets nothing, 6.3 months behind).

### UC-100: "The compressor's oil is due every 250 hours or 30 starts. It was last done at 11,990 hours and 922 starts. When is it due? And the standby generator: 250 hours, 50 starts or 12 months?"

- **Status:** built: `last_done_reading=` takes each meter's reading
  (`{"hours": 11_990, "starts": 922}`), and `also=` takes a list of
  limits, whichever comes first; on a `Task` and on a `Package`.
- **Who asks:** a planner with a maker's interval on two counters or more,
  as engines, compressors and gas turbines have ("every 4,000 hours, 200
  starts or 2 years").
- **What they know:** each limit; each counter's reading when the service
  was last done, or the date it was; the readings now and how the
  equipment runs.
- **The answer, by hand.** *The compressor* runs Monday to Friday, 07:00 to
  17:00, and shows 12,000 h and 950 starts at the start of Friday 1
  January 2027:
  - Its starts are due at 922 + 30 = 952, the second run from then:
    **Monday 4 January, 07:00**. Its hours are due at 11,990 + 250 =
    12,240, the end of the 24th day: Wednesday 3 February. So the starts
    set the date.
  - Done on 4 January at 12,010 h and 952 starts, it is next due at 12,260
    h, the end of the 25th working day from the 4th, **Friday 5 February,
    17:00**, or 982 starts, Monday 15 February: now the hours set it. Then
    12,510 h: **Friday 12 March**.

  *The generator* is started every Monday at 10:00 for half an hour, and
  shows 325 h and 431 starts at the start of 1 January 2027; its oil was
  last done on 14 June 2026, at 310 h and 402 starts. It is due at 452
  starts, the 21st Monday from 4 January, **24 May 2027**, three weeks
  before the year is out on 14 June, and at 560 h not for years. Then at 502
  starts, 50 Mondays on: **8 May 2028**.
- **How it is solved:** each limit counts on its own meter from its own
  reading, and the first to be reached sets the date; done, each counts on
  from its own meter then. Exact, as each limit by use is.
- **What was wrong:** one `last_done_reading` was taken as the reading of
  whichever meter a limit went by. With `last_done_reading=11_990` the
  compressor's starts were due at 12,020 starts, years off, and its first
  date came out as 3 February, with no word of it (0.18 to 0.21).
- **Decisions (defaults):**
  - One number is the reading of the one meter the limits go by. With
    limits on two meters it is refused, asking for each meter's; but 0,
    which is every meter's reading when new, stands for them all.
  - A meter left out of the readings is read from the usage forecast at
    `last_done=`; with neither, it is refused by name. So is a reading of a
    meter no limit goes by.
  - The limits of `also=` are named `"also"`, `"also 2"`, `"also 3"` in
    the results (`limits`, a visit's `limit`), in the order given; at one
    moment the first given sets the date, `every=` before them.
  - `resets=` still speaks for all of a task's limits.
- **Checks:** the dates above; two limits given in a list against
  `every=` and `also=` as before; random duties and limits (hours, starts
  or dates, one to four of them, each with its reading) against the duty
  and the rules walked a minute at a time (`test_schedule_walked.py`); the
  saved form; the refusals.

### UC-103: "The compressor is new. Its first oil change is at 50 hours, then every 250. The crane's first crack inspection is at 3,000 hours or 3 years, then every 500 hours or 6 months. When are they due?"

- **Status:** built: `Usage(250, "hours", first=50)`, on a `Task`, on a
  `Package` and in `UsageForecast.due`.
- **Who asks:** anyone with new or rebuilt equipment. Makers ask for an
  early first service (the run-in), and frames, cranes and airframes have
  a first inspection at a threshold and shorter intervals after it.
- **What they know:** the first reading and the interval; that the task
  has never been done; the meter now, and how the equipment runs.
- **The answer, by hand.** Both run Monday to Friday, 07:00 to 17:00, 50 h
  a week, from Monday 4 January 2027.
  - *The compressor*, at 0 h, reaches 50 h as its first week ends, **Friday
    8 January, 17:00**, and 300 h five weeks on, **12 February**; then
    every fifth Friday: 19 March, 23 April, 28 May. Every 250 h from new
    would first come on 5 February.
  - *With a crew on Tuesdays* the first is done on 12 January, at 60 h, and
    the next falls due at 310 h, Monday 15 February (done on the 16th).
  - *The crane*, bought on 1 March 2024, shows 2,000 h. It would reach
    3,000 h on 21 May, but is 3 years old on **1 March**, at 2,400 h.
    Inspected then, it is next due at 2,900 h, ten weeks on, **7 May**;
    then 16 July, 24 September and 3 December.
- **How it is solved:** a limit by use counts its readings from the one
  when the task was last done, an interval on at a time; a task never
  done, from `first` itself. A calendar limit's first date is already its
  own to give, the date its rule starts from (`Recurrence.every(6,
  "months", "2027-03-01")`).
- **Decisions (defaults):**
  - `first` is a reading of the meter, not an amount from now: after a
    rebuild at 12,000 h, a run-in service 50 h later is `first=12_050`.
  - Never done is what a task is with neither `last_done=` nor a reading
    above 0. Once it has either, the run-in is over and the interval
    counts, so the task stays as it is written.
  - A task done sooner by another limit has had its first (the crane);
    with `resets=False` the readings stay 50, 300, 550.
  - Readings given for the other meters and not for this one are refused,
    as before: the task was done, and this meter's reading then is missing.
  - A shut by use refuses it: it falls at each whole number of intervals.
- **Since built:** a run-in job done once, with a price of its own
  (UC-110).
- **Learned:** the note on an overdue task known by its meter alone read
  "after it was last done (None)". It gives the reading now, or says that
  the task was never done.
- **Checks:** the dates above; the first date against
  `UsageForecast.when`, with whole runs lost too; the interval alone once
  done; random tasks with a first reading walked a minute at a time
  (`test_schedule_walked.py`); the saved form; the refusals.

### UC-110: "The new compressor's run-in service is at 50 hours or a month, whichever comes first: its own job, once, at $900. The dealer inspects it at 500 hours or 3 months, and at 2,000 hours or a year, for $600. Then it is serviced every 250 hours for $450. When is each, and what does the first year cost?"

- **Status:** built: `Usage.at(readings, meter, by=dates)`, on a `Task`
  and a `Package`, and in `UsageForecast.due`.
- **Who asks:** anyone with new or rebuilt equipment under its maker's
  schedule: a first service with a kit and a price of its own, warranty
  inspections, and inspections of an ageing frame whose intervals shrink
  (at 30,000, 45,000, 55,000 and 60,000 cycles).
- **What they know:** the readings, and the date each is due by if the
  machine runs little; what each job costs; how it runs.
- **Today** (UC-103): one task, `Usage(250, first=50)`, with one price for
  the run-in and every service after it.
- **The answer, by hand**, from new on Monday 4 January 2027:
  - *The main set* runs Monday to Friday, 07:00 to 17:00, 50 h a week. The
    run-in is at the first week's end, **Friday 8 January**; the
    inspections after 10 weeks, **Friday 12 March** (3 months is 4 April),
    and 40, **Friday 8 October** (a year is 4 January). The services come
    at 300 h, 12 February, and every fifth Friday to 24 December: ten.
    **900 + 2 x 600 + 10 x 450 = $6,600** in 2027.
  - *The standby* runs for 5 h on Mondays: 25 h by 4 February and 65 h by
    4 April. Its dates come first: **4 February**, **4 April** and **4
    January 2028**.
- **How it is solved:** the moment the meter gets to each reading is
  `UsageForecast.when`'s; each job is due then, or at the start of its date
  if that is sooner.
- **Decisions (defaults):**
  - Each reading is a job, done once. What is done at a reading, or on a
    date, has done the jobs whose readings or dates it is at or past, and
    no other: a visit at 750 h does the jobs at 500 and 700 h.
  - The date is each job's own (`by=`), not a second limit of the task: a
    second limit (`also=Recurrence.on(...)`) keeps its own dates, and would
    bring the run-in service twice.
  - A job by its date, done at 25 h, is done: after it, the caller gives
    the date it was last done (`last_done=`), as the reading alone, short
    of 50 h, cannot say. A reading alone is refused where a date has passed
    that it leaves open.
  - Never done, readings and dates before the forecast are overdue, as a
    `first=` reading is.
  - The service after the run-in keeps the maker's readings (300 h, not 250
    h from when the run-in was done): `Usage(250, first=300)`.
  - A shut by use refuses given readings: it falls every so much of its
    meter, and takes given dates.
- **Checks** (`test_schedule_given_readings.py`): the dates and costs
  above; jobs done late, by their date, overdue and beside another limit;
  whole runs lost; a package; a part replaced at the readings against the
  same dates given; the saved form; the refusals. And jobs at given
  readings in the random walk (`test_schedule_walked.py`).

### UC-36: "I know exactly when it runs today and tomorrow; after that, about 3 hours a day. Can the forecast use both, and not count the handover twice?"

- **Status:** built: a plan's `background` and `specific` parts, and
  `fill`.
- **The answer:** "exact runs to 16 Nov 03:30, then about 3 h a day".
  The runs are used where they cover and the background the moment they
  run out. **No duty is made at the handover:** the background applies
  only to the time the specific parts leave. On Monday 16 November the
  runs give 3.5 h to 03:30 and the background 3 × 20.5/24 = 2.5625 h
  for the rest of the day, 6.06 h in all, never 3.5 + 3 h. A shift or
  roster background starts again at its next clock time, counting only
  the part of a run no specific part covers. For a rate that is a
  budget ("15 h a month"), `fill="top_up"` gives the month in which the
  runs end what they left of its 15 h (never less than nothing); the
  months after get 15 h.
- **Rules:** two parts of one layer that would count the same time on a
  meter are refused, naming both; a background part with no end ends
  where the next starts; a specific part covers from its `from_` to its
  `until` (runs: their first start to their last stop by default).
- **Checks:** `test_layers_say_where_the_hours_come_from`,
  `test_pro_rata_handover_adds_no_duty`,
  `test_aligned_handovers_stay_within_the_parts`,
  `test_a_shift_partly_covered_counts_only_its_uncovered_part`,
  `test_handover_across_daylight_saving`,
  `test_top_up_fills_the_budget_and_never_adds`,
  `test_top_up_across_a_month_end`, and
  `test_days_add_up_and_never_pass_24_hours` (every kind of background
  and both fills: the days add up to the change in the reading to 1e-9,
  and no day passes its own length).

### UC-37: "Our Sydney plant runs a night shift, 22:00 to 06:00. How long is it the nights the clocks change?"

- **Status:** built: `time_zone=` on a plan.
- **The answer:** **7 hours** over the night of 3–4 October 2026 (the
  clocks go forward at 02:00) and **9 hours** over 3–4 April 2027 (back
  at 03:00); 8 hours both nights in Brisbane, and with no zone. A run
  starting at 02:30 on 4 October 2026, a time that does not exist,
  starts at 03:00, and the notes say so; a time that happens twice means
  the first.
- **How it is solved:** wall-clock times at the site are turned into
  real instants (the standard library's `zoneinfo`), and every hour is
  counted between real instants; answers come back as the site's
  wall-clock times with the zone. With no zone, clock times are taken as
  they are.
- **Checks:** `test_a_night_shift_across_daylight_saving`,
  `test_times_that_do_not_exist_or_happen_twice`.

## Failures, events and shuts on the calendar

These use cases ask RePyability's model-time methods from dates and label
their answers with dates (`_forecast.py`). **No probability is new
here**: each turns dates into model time (operating time through the
`UsageForecast`, or calendar time since a start), calls an existing
method, and puts the dates back. Ranges are the 5th to 95th percentile:
90% of outcomes, two-sided, stated on every result. Each answer is a test
in `test_schedule_forecast.py`.

### UC-38: "The pump's wear ring has a fitted life in operating hours. On the pump's weekday shifts, how many failures should I expect each month, what will they cost, and how far could that be out?"

- **Status:** built: `failures_by_period(part, usage, period, age=)`
  returning a `FailuresByPeriod`.
- **Who asks:** a planner or reliability engineer budgeting one position
  by month (and, summed over many positions, a site).
- **What they know:** the pump of UC-32 (Mon–Fri 06:00–22:00, from Monday
  16 November 2026, forecast to 1 December 2027); the ring's life
  (Weibull, scale 9,000 h, shape 2.5) and its age now (5,200 h); it is
  replaced when it fails, at $4,800.
- **The answer, by hand:** the operating hours by month are UC-32's (176,
  368, 336, 320, 368, 352, 336, 352, 352, 352, 352, 336, 352; 4,352 h in
  all). The chance the ring fails by 1 December 2027 is
  `1 - R(5,200 + 4,352) / R(5,200)`, with `R(t) = exp(-(t / 9,000)^2.5)`:
  (5,200 / 9,000)^2.5 = 0.25375 and (9,552 / 9,000)^2.5 = 1.16046, so
  `1 - exp(-0.90671)` = **59.6%**. Counting the replacement ring's own
  failures too (a renewal count, `NonRepairable.failures`), **0.622
  failures are expected, $2,988**. By month: 0.022, 0.047, 0.045, 0.045,
  0.053, 0.051, 0.050, 0.053, 0.053, 0.053, 0.052, 0.049, 0.051 failures
  ($105, $227, $217, $214, $252, $247, $239, $252, $253, $252, $250, $236,
  $244). The chance of no failure is 40.4%, of one 57.0%, of two or more
  2.6%, so the range over the whole span is **0 to 1 failure, $0 to
  $4,800** (90% of outcomes). In a single month the 95th percentile is
  $4,800 where that month's chance of a failure is 5% or more, else $0.
- **How it is solved:** each period's end becomes operating time since
  the forecast's start (`usage.model_time`); the chance of at least one
  failure by each end is `NonRepairable.failures`' at those times (exact,
  run to failure); each period's expected failures, cost and range, and
  any policy (`every=` with `resets=`, or a `calendar=` from UC-40), come
  from `NonRepairable.cost_by_window` (numerical, to about 1e-6), which
  works each window out through the earlier ones (a failure in one renews
  the ring for the next). Periods with no running (a weekend, by day)
  have nothing in them. A part with no cost, or one that takes time to
  replace (which `cost_by_window` refuses), gets `NonRepairable.failures`'
  exact expected failures and no ranges, with the method's own reason in
  the notes; for the second, the dates take the replacement as taking no
  calendar time.
- **Decisions (defaults):**
  - The part's `age` is at the forecast's start.
  - The model's unit is read from its label (surpyval's `unit`: `"h"`,
    `"hrs"`, `"days"`, ...), else given as `unit=`, else hours, with a
    note. A label that is a unit of use (`"km"`) is read from the
    plan's meter of it (UC-69); a `unit=` that contradicts the label is
    refused.
  - The range is fixed at the 5th to 95th percentile (90%, two-sided),
    in counts and in cost.
- **Checks:** `test_uc38_wear_ring_by_month` (the numbers above, each
  month against `NonRepairable.failures` at the operating-hour ends, the
  months adding up to the whole), `test_uc38_against_a_plain_simulation`
  (200,000 rings renewed plainly),
  `test_periods_with_no_running_have_nothing`,
  `test_the_unit_is_read_from_the_model_or_given` (the same answers with
  the life in days), `test_a_policy_by_period` (age replacement against
  `cost_distribution`), and
  `test_a_part_with_no_cost_or_a_replacement_taking_time`.

### UC-69: "Our haul-truck tyres' life is fitted in km, and the trucks run about 400 km a day. How many tyres fail each month?"

- **Status:** built: a life in a unit of use (`"km"`, `"miles"`,
  `"cycles"`, `"starts"`, or any meter of the plan's own) is read from
  the duty plan's meter of it (`UsageForecast.reading(unit)`), in
  `model_time`, `moment`, `failures_by_period` and `task_value` with
  `Replaces` or `Finds`; on a diagram, through
  `CalendarContext(usage, duty={node: plan}, use={node: "km"})`, whose
  block's duty is then that use's rate per unit of the diagram's clock
  (`UsageForecast.schedule(unit, use="km")`, a `DutySchedule` with
  `use`), in `events_by_period` and `task_value` with `Services`.
- **Who asks:** a planner whose lives count distance or uses, not hours
  (tyres in km, valves in cycles, engines in starts).
- **What they know:** the tyre's life (Weibull, scale 60,000 km, shape
  2), the truck's duty (400 km a day, `Rate(400, per="day",
  meter="km")`, or 500 km each weekday, `per_hour={"km": 500 / 16}` on
  Mon–Fri 06:00–22:00 shifts).
- **The answer, by hand:** at 400 km a day 60,000 km is 150 days, so the
  tyre is the same Weibull with a scale of 150 days, run every day:
  January 2027 expects **0.0421** failures (the first failure's chance,
  `1 - R(31)` = 0.0418 with `R(t) = exp(-(t / 150)^2)`, and the
  replacements' own failures the rest), February 0.105, March 0.174. On the weekday duty, January has 21 weekdays, **10,500 km**,
  and by each month's end the km are 500 times the weekdays since 1
  January (20,500 by February's, 32,000 by March's).
- **How it is solved:** the duty plan already drives any meter (a
  `Rate`'s `meter=`, `per_hour=` and `per_run=`, and `"starts"` from every
  run), so a life in a unit of use is read from that meter as a life in
  hours is read from the hours: its model time at a moment is the
  meter's reading since the forecast's start. Units of one kind convert
  (a life in miles on a plan in km reads km over 1.609344); a unit of
  another kind (a life in km on a plan with hours alone, or in cycles on
  one with km) is refused, saying which meters the plan has and how to
  give it the one it needs. A varying duty, seasons and layered plans
  (exact runs over a general rate) come with the meter, as for hours.
  Present values discount each cost from the date it falls, read through
  the same meter.
- **Decisions (defaults):** the kinds that convert are distance (km,
  miles); cycles and starts are each their own; any other name is a
  meter of the plan's own, read as it is. The notes say which meter was
  read. On a diagram, whose clock is calendar time, a block's duty is a
  share of the time in (0, 1] for a life in operating hours, or a rate
  of its use (any number from 0) given as a plan of that use: a rate
  above 1 is taken only with the unit of use it is a rate of, so a
  share given wrongly is still refused. A task counted in operating
  time (`"basis": "operating"`) is then counted in that use (a tyre
  replaced at 40,000 km). A state's age is in the life's unit (km), put
  on the clock through the rate.
- **Checks:** `test_schedule_use_units.py`: the km life at 400 km a day
  against the life in days run continuously (to 1e-12, present values
  too); the weekday duty against its hand count of km and
  `NonRepairable.failures` there (to 1e-12); miles on a km plan (to
  1e-6); the refusals; starts; a replacement task's model times in km.
  `test_duty_rates.py`: on a diagram, the km life at 400 km a day
  against the life in days (to 1e-12, the NPV too); the rate and the
  weekday duty against `failures_by_period` (to 1e-6); a task at
  40,000 km on the weekday duty, exact against its simulation (four
  standard errors); a service by km as new against the replacement's
  exact value (four standard errors), at a rate and on weekdays; saving;
  the refusals.

### UC-39: "What is coming on this system each calendar month?"

- **Status:** built: `events_by_period(rbd, usage, period, state=)`
  returning an `EventsByPeriod`.
- **Who asks:** UC-1's planner, who asked month by month and was given
  windows of 730 hours.
- **What they know:** a `RepairableRBD` and its state now; the months.
- **The answer, by hand:** a pump whose failures come at a constant rate
  (one per 2,000 h), repaired at once: **0.372 failures in January 2027**
  (744 h), 0.336 in February (672 h), 4.38 in the year (8,760 h). In
  Sydney, October 2026 has **743 hours** (the clocks go forward on the
  4th): 0.3715. UC-1's diagram (pump and valve) by the months of 2027
  adds up to `expected_events(8760)`, and the valve's block replacement,
  1,760 h on, falls in March (1,416 h to the end of February, 2,160 h to
  the end of March).
- **How it is solved:** a diagram's clock is calendar time (blocks'
  `"duty"` and `"basis"` put running hours on it), so each period's end
  is the real time from the forecast's start, in the diagram's unit;
  `expected_events_by_window` answers (exact), and `cost=True` adds
  `cost_by_window` (each period's mean exact, its range simulated, said
  in the notes). A diagram whose events have no exact value (a service that
  restores a unit only partly, say) was refused; its events, its mean cost
  and its present values are now the simulations', as those of a unit on a
  duty plan that changes are (UC-64), and a note says so (found with
  UC-106).
- **Decisions (defaults):** the diagram's unit is read from its models'
  label where the diagram carries one, else `unit=`, else hours with a
  note; cost is off by default (its range is simulated).
- **Checks:** `test_uc39_constant_rate_by_calendar_month`,
  `test_calendar_months_in_a_zone_are_real_hours`,
  `test_cost_by_month_is_exact_on_average`,
  `test_uc1_diagram_by_calendar_month_sums_to_the_year`. Simulated
  (`test_schedule_events_simulated.py`):
  `test_a_unit_restored_partly_round_the_clock` (against its hazard, by
  hand), `test_a_period_s_present_value_is_its_costs_alone`,
  `test_a_standby_pair_beside_a_unit_on_shifts` (against its exact counts
  round the clock).

### UC-48: "What are the wear ring's expected failure costs worth today, month by month?"

- **Status:** built: `failures_by_period(..., discount=, npv_tolerance=)`
  (`FailuresByPeriod.expected_npv`, `npv`, `npv_precision`, `eac`).
- **Who asks:** UC-38's planner, whose budget is in present values.
- **What they know:** UC-38's ring and pump; 7% a year.
- **The answer, by hand:** UC-38's months cost $105, $227, $217, $214,
  $252, $247, $239, $252, $253, $252, $250, $236 and $244, $2,988 in
  all. A month's cost falls somewhere inside it, so it is worth at most
  its cost discounted from the month's start and at least from its end
  (the months end 0.041, 0.126, 0.211, 0.287, 0.372, 0.455, 0.539,
  0.622, 0.706, 0.791, 0.873, 0.958 and 1.040 years on): **between
  $2,874.75 and $2,890.71**, so $2,882.73 give or take $7.98. Each
  failure's cost discounted from when it is expected to fall (the
  integral below), the value is **$2,882.74**, to within $0.016 at the
  default tolerance (and $2,882.741 to within $0.0007 at
  `npv_tolerance=1e-5`); by month $104.40, $226.20, $214.53, $210.05,
  $246.83, $239.74, $230.71, $242.24, $241.48, $239.51, $236.52,
  $222.18 and $228.36. The equivalent annual cost over the 1.04 years
  is $2,869.51. (Until #604, short windows each discounted at their
  middle gave $2,882.77 give or take $2.47, and an EAC of $2,869.53.)
- **How it is solved:** an expected cost accrues as the part runs, so
  discounting it needs the dates inside each period. With `C(s)` the
  expected cost by the calendar time `s` (the part's expected cost to
  the operating time the duty plan has run by `s`), the present value
  of what falls from `a` to `b` is `exp(-r b) (C(b) - C(a)) + r ∫ exp(-r
  s) (C(s) - C(a)) ds`, each cost discounted from when it is expected to
  fall. It is the diagram's own discounting (`_common._discounted_accrual`,
  the one design of an accrued cost's present value): the integral by the
  Gauss-Kronrod (7, 15) rule on pieces from the start (32 equal ones, cut
  again at the periods' ends), the pieces of a period whose two rules
  differ most cut in two until the differences, times `r`, are within
  `npv_tolerance` of what the period is worth. A policy's `C` jumps at its
  planned replacements, whose times are known: a piece with some inside is
  taken to be as far out as they can put it (the two rules can agree on a
  wrong value there), and is cut at one of them.
  `npv_precision` is that error estimate plus what the error of `C`
  itself can move the value: run to failure, `failures`' count is
  worked out at a grid's points and taken linearly between them, off
  by at most an eighth of the grid's largest second difference, and at
  most that times `exp(-r T) + |1 - exp(-r T)|` in the present value.
  `C` comes from `failures` run to failure, and from `cost_by_window`'s means under a policy
  (every policy it takes, with no new renewal maths). Days with no
  running add nothing.
- **Decisions (defaults):**
  - `npv_tolerance` is 1e-3 (ten cents in a hundred dollars), of each
    period's value: a small one is worked out as closely as a large one.
    The rules' difference is a cautious estimate: the ring's value at 1e-3
    is within $0.002 of the one at 1e-5. A duty plan's shifts bend `C`
    at every start and stop, which the halving closes in on; at most
    60 rounds are worked out, and a forecast that falls short of the
    tolerance says so in its notes, with what it reached.
  - The ranges (5th to 95th percentile) of the costs stay undiscounted,
    and the notes say so; the present values' own ranges are UC-84's.
  - At `discount=0` the present values are the expected costs
    themselves, with a precision of 0.
  - A part with no cost has no present value (a note); a part whose
    replacement takes time (run to failure with `NonRepairable.failures`)
    is discounted the same way from `failures`' expected counts.
  - A window only; the value for ever is UC-87's
    (`failures_by_period(..., for_ever=True)`).
- **Checks:** `test_uc48_wear_ring_present_value_by_month` (the numbers
  above, inside the hand bracket by month),
  `test_constant_rate_in_calendar_time_against_the_closed_form` (rate ×
  cost × the integral of the discount factor, inside the bracket),
  `test_the_bracket_narrows_and_holds_a_simulation` (tolerances from 5e-3 to 1e-4;
  400,000 seeded rings on the duty plan, within four standard errors
  and the bracket), `test_nothing_accrues_while_idle`,
  `test_a_policy_as_a_present_value`,
  `test_a_part_with_no_cost_has_no_present_value`,
  `test_a_forecast_short_of_the_tolerance_says_so`.

### UC-124: "What present value will the line's costs stay under, 95 times in 100?"

- **Status:** built: `events_by_period(..., cost=True, discount=,
  mc_samples=, seed=)` gives `npv_low` and `npv_high` by period, and
  `present`, the runs' present values (a `CostByWindow`:
  `present.total_percentile(95)` for the whole forecast).
- **Who asks:** the planner of UC-39 and UC-84, whose budget is for a
  line and not for one part. The expected present value of each period
  is exact, but the range beside it was only of the costs on the day
  they fall.
- **What they know:** the line's diagram, each unit's life, repairs,
  tasks and prices, the calendar the forecast covers, and the yearly
  rate.
- **What they want back:** for each period and for the whole forecast,
  the present value that 5% of outcomes stay under and that 5% go over.
- **The answer, by hand:** two pumps in series, each failing once in ten
  years on average (exponential), $12,000 a failure, put right at once;
  2027 (365 days, 0.99932 years) at 7%. The line has no failure with
  chance `exp(-0.2 × 0.99932)` = **81.884%**, one with **16.366%** and
  two or more with **1.750%**. Two failures are worth at least
  $24,000 × 1.07^(-0.99932) = $22,430.95, more than any one, so the 95th
  percentile is one failure at the time `t` before which a single failure
  has the chance 5% − 1.750% = **3.250%**: a failure is as likely at any
  time of the year, so `t` = 0.0325 / (0.2 × 0.81884) = **0.19845
  years**, day 72.48: $12,000 × 1.07^(-0.19845) = **$11,839.96**. The 5th
  is $0, the mean $2,319.07, and the undiscounted 95th percentile
  $12,000. A quarter has a failure with a chance of 4.9%, so each
  quarter's range is $0 to $0.
- **How it is solved:** simulated, in the runs behind `cost`'s ranges
  (`mc_samples`, `seed`): the same histories, priced by
  `npv_distribution`'s pricing (`_npv_runs.priced_chunk`), each cost
  discounted from when it falls in its run and put into its period. The
  mean of each period (`expected_npv`) stays the exact one.
- **Decisions (defaults):**
  - **The events the loop counted price what a history does not show.** A
    unit's failure in a standby group, a task or a test in no time, the
    test that finds a hidden failure: none changes a history of up and
    down, so `npv_distribution` refuses them. The loop counts each with
    its time (`Counted`), and they are charged there
    (`_npv_runs.at_events`). `npv_distribution` itself is as it was.
  - **No range rather than a wrong one.** Where the runs do not have the
    costs' whole spread, `npv_low`, `npv_high` and `present` are None and
    a note says why: a cost drawn from a distribution (the runs take its
    mean), a call-out crew's fee, a set-up cost, a calendar policy's
    prices, a replacement at every so many failures or tasks.
  - **A percentile has a standard error** (`CostByWindow.percentile_error`,
    `total_percentile_error`), from the runs beside it.
  - What an owner's salvage or retirement brings in stays out of the
    periods, as it is out of `cost` and `expected_npv`.
- **Checks** (`test_schedule_system_ranges.py`): the hand example within
  four standard errors ($11,827.62 with seed 1, $9.20 the standard
  error); a line of three units against the exact distribution of a
  discounted sum of random failures (its transform inverted), the 5th,
  50th and 95th percentiles, by year and over two; on eight of the
  catalogue's diagrams, run by run, the present values at no discount are
  the costs, and at 60% a year lie between the costs discounted from the
  period's start and from its end; tasks on dates with no failures, the
  range at the sum itself.
- **Learned:** every diagram of the catalogue whose range is given has
  its runs' present values at no discount equal to its runs' costs, to
  rounding. That comparison is the one to repeat when a new kind of cost
  is added.

### UC-84: "What are the 5th and 95th percentiles of the wear ring's costs as present values?"

- **Status:** built: `failures_by_period(..., discount=, mc_samples=,
  seed=)` gives `npv_low` and `npv_high` by period, and
  `total["npv_low"]` and `total["npv_high"]`, run to failure or under a
  replacement policy.
- **Who asks:** UC-48's planner, whose budget is in present values and
  who has been given each month's expected present value, but the range
  only as costs on the day they fall.
- **What they know:** UC-38's ring and pump (Weibull, scale 9,000 h,
  shape 2.5, 5,200 h old on 16 November 2026, $4,800 a failure; Mon–Fri
  06:00–22:00 to 1 December 2027); 7% a year.
- **What they want back:** for each month and for the whole forecast,
  the present value of the ring's failure costs that 5% of outcomes stay
  under and 5% go over.
- **The answer, by hand:** the count of failures over the forecast is 0
  with chance `R(9,552) / R(5,200)` = **40.39%**, 1 with **57.01%**
  (the first failure at `s`, `f(5,200 + s) / R(5,200)`, and the new
  ring then surviving the `4,352 - s` h left) and 2 or more with
  **2.60%**. So the 5th percentile is **$0**. Two failures are worth at
  least $9,600 × 1.07^(-380/365.25) = $8,947.48, more than one ever is,
  so the
  95th percentile is one failure's $4,800 discounted from the moment
  `t` for which a single failure before `t` has the chance 5% − 2.60% =
  **2.397%**: `∫_0^t f(5,200 + s) / R(5,200) · R(4,352 - s) ds =
  0.02397` gives `t` = **224.70 operating hours**, 14 runs and 0.70 h,
  **Fri 4 December 2026 06:42**, 0.0500 years on: **$4,783.77**. The
  undiscounted range is $0 to $4,800 (UC-38). A month's present value
  lies between its cost discounted from the month's end and from its
  start, so each month's percentile is $0 where its cost's is (its
  chance of a failure is under 5%: November to February, May and
  October), and otherwise one failure's $4,800 discounted from inside
  the month: March (105 to 136 days on) between $4,800 ×
  1.07^(-136/365.25) = $4,680.59 and $4,800 × 1.07^(-105/365.25) =
  $4,707.54.
- **How it is solved:** the expected present values stay UC-48's (exact
  to their precision). The ranges are simulated: 10,000 runs of the ring
  by default (seeded, the seed kept), drawn by `cost_by_window`'s own
  simulation (`_window_cost._simulate`: the first life given its age,
  any policy it takes), which also prices each failure and planned
  replacement at the moment the pump reaches its operating time
  (`UsageForecast`'s map: as the run stops, for one it stops at, as
  UC-48's expected present values take a cost, so a cost that is certain
  has its range at its mean) and discounts it from then; a
  period's present value in a run is the sum of its events'. The runs are not
  taken as they come: each is weighted by the exact chance of its number
  of failures in the period (`cost_by_window`'s, which the undiscounted
  ranges are read from) shared among the runs with that number, and the
  percentile is the least value whose weight reaches 5% (95%). Where a
  period's chance of a failure is under 5%, its 95th percentile is then
  exactly $0, as `cost_high` has it, instead of whatever the runs' share
  happens to be. Run to failure, no failure is worth exactly $0 with
  its exact chance even where few runs drew none; a number of failures
  no run drew is left out of the weights, and the notes say how much
  chance that was (over 0.1%).
- **Decisions (defaults):**
  - **Any policy `cost_by_window` takes** (`every=` with `resets`,
    `calendar=` opportunities): its planned replacements, at the part's
    price for that opportunity (its `opportunity_cost(s)`, or
    `planned_cost` on any other day; since 0.21 the prices come with the
    part, not the opportunity), are priced and discounted in the runs
    too, the runs weighted by their
    number of failures.
  - `mc_samples=` and `seed=` without a discount, or where there are no
    ranges, are not used, and a note says so.
  - Where the undiscounted ranges are not given (a part whose
    replacement takes time), neither are these.
  - 10,000 runs by default (`mc_samples=`); a seed is drawn and kept when
    none is given.
- **Checks** (`test_schedule_npv_ranges.py`): the forecast's 95th
  percentile against the integral above (the chance it is exceeded,
  worked out exactly at the simulated value, within four standard
  errors of 5%), its 5th $0; each month between its cost's percentile
  discounted from the month's end and its start; at a discount of 0
  the present values' ranges are the costs' exactly; a cost that is
  certain (block replacement of a part that does not fail, due when
  the pump stops for the weekend) has its range at its mean, discounted
  from when it stops; under age
  replacement each month inside its bracket too, the replacement due at
  once falling as the forecast starts; two runs keep no failure at $0; a life in days the
  same as in hours; seeded runs repeat; `mc_samples` and `seed` checked
  where given.

### UC-49: "And the system's expected costs, month by month, as present values?"

- **Status:** built: `events_by_period(..., cost=True, discount=)`
  (`EventsByPeriod.expected_npv`, `npv`, `eac`).
- **Who asks:** UC-39's planner.
- **What they know:** UC-39's pump (a failure per 2,000 h on average,
  repaired at once), $1,000 a repair; the months of 2027; 7% a year.
- **The answer, by hand:** costs come at $0.50 an hour, so a span to `T`
  hours is worth `0.5 × (1 - e^(-r T)) / r` with `r = ln(1.07) / 8,766`
  an hour: January (744 h) **$370.93**, to the end of February (1,416 h)
  $704.15, so February $333.21, and the year (8,760 h) **$4,235.21**
  against $4,380 undiscounted. The equivalent annual cost is $4,383 a
  year of 365.25 days: the cost rate itself, as it should be for costs
  at a constant rate.
- **How it is solved:** a diagram's clock is calendar time, so the
  yearly rate is one continuous rate per unit of it (`ln(1 + discount)`
  over the units in a year of 365.25 days), which
  `RepairableRBD.expected_cost(t, discount_rate=)` takes: each period's
  present value is its difference at the period's ends. Exact, as
  `expected_cost` is, with each event discounted at its own time (a
  block replacement at its instant, not the middle of a month).
- **Decisions (defaults):** `discount=` needs `cost=True` (refused
  otherwise, saying so); the range stays undiscounted (a diagram's
  discounted spread is `npv_distribution`'s, in model time); an
  acquisition cost, paid at the start, is not in the periods, as it is
  not in `cost_by_window`'s.
- **Checks:** `test_uc49_constant_rate_by_month_as_present_values`,
  `test_events_present_value_is_expected_npvs_cost`,
  `test_events_discount_needs_cost`.

### UC-87: "What is the wear ring worth for ever?"

- **Status:** built: `failures_by_period(..., discount=, for_ever=True)`
  adds `total["npv_beyond"]`, `total["npv_for_ever"]` (with its
  `"npv_precision_for_ever"`) and `total["eac_for_ever"]`, for a part
  run to failure. The task's value for ever (UC-50's ring at every
  6-monthly service) is UC-88's (built).
- **Who asks:** UC-48's planner, comparing the ring as it is with a
  change that removes it (a different seal design): a budget's window is
  not the whole of what the ring will cost.
- **What they know:** UC-38's ring and pump (Weibull, scale 9,000 h,
  shape 2.5, 5,200 h old on 16 November 2026, $4,800 a failure; Mon–Fri
  06:00–22:00, forecast to 1 December 2027), and that the pump goes on
  running those shifts; 7% a year.
- **What they want back:** the present value of all the ring's failure
  costs from today, for ever, and how sure that is.
- **The answer, by hand:** the window to 1 December 2027 is UC-48's
  **$2,882.74**. Past it the pump runs 80 h a week, 80 × 365.25 / 7 =
  **4,174.29 h a year** (its average over 28 years of the plan, a whole
  number of weeks and leap years), so 7% a year is `r = ln 1.07 /
  4,174.29` an operating hour. With today's methods a *new* ring at that
  pace is worth `discounted_run_to_failure`'s equivalent annual cost
  over `r`: 0.570187 an hour / `r` = **$35,178.43** for ever. The ring
  the window leaves on 1 December 2027 is still the original, 9,552 h
  old, with chance R(9,552) / R(5,200) = 40.4%, or a younger one, so
  its next failure comes sooner: worth **$37,126.84** on 1 December 2027,
  `cu E[exp(-r W)] / (1 - L)` (below), and 1.07^(-380 / 365.25) =
  0.93203 of that today, **$34,603.31** at the average pace. But the
  running falls in the week's first days: from Wednesday 1 December on
  it is worth 1.0000216 times as much, **$34,604.06**. For ever, then,
  **$37,486.80**, within **$0.02**. An exponential part on a plan that
  runs all the time has no such factor: `cu λ / r`, $64,781.08 for one
  failure in 2,000 h at $1,000 and 7%, exactly. On a roster of 28 days on
  and 28 off, 12 h a day, forecast from its first day for a year at 19%,
  $100 a failure, it is worth **$634.09** for ever (its runs' discounted
  hours, a sum over one cycle), and $636.40 at the average pace.
- **How it is solved:** the window is UC-48's integral. Past it, a part
  run to failure is the first failure after the window's end, then a
  renewal from new: with `W` the operating time from the end `Y` to
  the next failure, the expected discounted cost at the end is `cu
  E[exp(-r W)] / (1 - L)`, `L = 1 - r G(0)` the discounted chance of a
  new part's life, and `E[exp(-r W)] = 1 - r [G(age + Y) / R(age) +
  ∫_0^Y G(Y - u) dM(u)]`, `G(b) = ∫_0^∞ exp(-r x) R(b + x) dx`, `M` the
  window's expected failures (`NonRepairable.failures`): the part in at
  `Y` is the first one (from `age`) or one renewed at `u`. `G` is
  Gauss-Legendre on the cells between the ages needed and a quadrature
  past them; the integral against `dM` is summed on 2,048 cells and
  again on 1,024, the difference its error estimate, with twice `cu`
  times `failures`' own error. That is at the average pace. When the
  running falls (`_beyond.Duty`) comes in as one factor, `∫ exp(-r_s t)
  dy` over the plan's cycle against the same at the average pace
  (`Duty.factor`), which is all of it for failures that come evenly; what
  the first 60 lives have over the long run's rate is summed over the
  plan's own runs (`Duty.uneven`).
- **Decisions (defaults):**
  - **A steady pace or nothing:** the plan past the window must be one
    part with no end and no season, with no part starting, and no
    specific part or outage, past the window; otherwise refused, saying
    which. It is followed for a whole number of its rosters' and its
    rules' own cycles, 28 years or more (and of 28 years, where a rule
    goes by the month or the year), up to 224 years (`_beyond._cycle`):
    28 years are not a whole number of 56-day cycles, and at 1% a year
    that alone was 0.16% off. Where they come round together later than
    that, the precision says how far it may be out, and a warning if that
    is over 0.1%.
  - `G` is each age's discounted length (`_options._discounted_length`,
    to where the discount has fallen to `exp(-REACH)`) times its
    survival, never a difference: an old part of a falling hazard keeps
    its long wait.
  - **A replacement in no time:** the long run renews the part at each
    failure at once; a part whose replacement takes time
    (`time_to_replace`) is refused for ever (`NotImplementedError`).
  - **Run to failure only:** a policy's value for ever is the dated
    policies' (`repyability.maintenance`); refused here, saying so.
  - A discount above 0 is needed, net of any escalation (otherwise the
    costs add up without end); `for_ever` must be True or False; `eac_for_ever` is the present value times the
    continuous yearly rate, the steady cost a year for ever.
- **Checks** (`test_schedule_for_ever.py`, and `test_schedule_uneven_duty.py`
  against sums over rosters' and night shifts' own runs): the exponential on a plan of
  all the time against `cu λ / r` (to 1e-6, its precision 0 but the
  grid's); the ring against a seeded simulation on the real shifts over
  300 years (within the precision and four standard errors); the
  long run's `E[exp(-r W)]` for an exponential against `λ / (λ + r)`;
  a falling hazard at a great age against its integral worked out
  directly; the refusals (a season, an outage after, a plan that ends, a
  part that starts after the window, a policy, no discount or a net rate
  at or below 0, `for_ever` not a bool).

### UC-88: "And is the 6-monthly ring replacement worth it, for ever?"

- **Status:** built: `task_value(task, Replaces(part), usage, age=,
  discount=, for_ever=True)` adds `total["with_task_for_ever"]`,
  `"without_task_for_ever"`, `"value_for_ever"` and
  `"npv_precision_for_ever"`.
- **Who asks:** UC-50's planner: the window to 1 December 2027 says the
  service saves $1,357 to $1,374, but the decision is for as long as the
  pump runs.
- **What they know:** UC-50's ring, pump and service (a new ring at
  $600 on 1 December and 1 June, `Recurrence.every(6, "months",
  "2026-12-01")`); 7% a year; the pump keeps its shifts.
- **The answer, by hand:** without the task it is UC-87's ring for
  ever, **$37,486.80**. With it: the window's $1,516.22 to $1,517.84
  (UC-50), then, past 1 December 2027, a new ring at each 1 June and 1
  December for ever, $600 discounted from its date (a geometric-like sum
  over the dates, as `Task.long_run_value` sums them), and between two
  of them a new ring running 2,080 to 2,100 h at the pump's 4,174.29 h
  a year, `(2,086 / 9,000)^2.5 = 0.0259` failures each, $124 a stretch
  undiscounted: about $724 every six months, some $21,700 for ever.
  Worked out (below): **$21,693.38** with the task, against UC-87's
  **$37,486.80** without, so the task is worth **$15,793.42** for ever,
  within **$0.16**. An exponential part gains
  nothing from a replacement, so its task is worth minus its own cost
  for ever: `-250 / (1 - 1.07^(-30 / 365.25))` = -$45,112 for $250 every
  30 days.
- **How it is solved:** the window is UC-50's. Past it the task goes on
  by its own dates (`Task.due` to the date the discount has fallen to
  1e-12; the rest bounded by a replacement a day, in the precision),
  each laid on the part's clock from the window's end through the plan's
  own cycle (UC-87's), so each
  stretch is as long as the plan runs it (a stretch over a weekend of a
  weekday plan runs nothing). A planned replacement is discounted from
  its date's instant, exactly, as the window's are: `Task.due`'s dates
  carry the task's history in the window on (its last time done,
  visits, second limit), where `Task.long_run_value` would start it
  afresh at the window's end, on other dates (found in review: up to
  $579 apart with a second limit). Failures: the stretch the window's
  end falls in goes on from where the window left it (new after its last
  replacement, or from `age` with none) to the first date past it; each
  later stretch is from new; each stretch's failure cost discounted
  from its start at the operating-time rate by
  `maintenance._options._failure_costs` (the one statement of a part's
  discounted failure cost over a span, `expected_cost` of its one-node
  diagram), within `failures`' own error. Without the task it is UC-87's
  long run.
- **Decisions (defaults):**
  - **A part replaced in no time** (as UC-87). A test's, an
    inspection's or a service's value for ever is UC-121's to UC-123's.
  - **With no discount the costs for ever add up without end, so what is
    given is a year's cost in the long run** (`eac_for_ever`, added with
    UC-121; with a discount it is the steady amount a year worth the
    present value). Each stretch starts with a new part, so its cost is
    that of its length alone, and a year's the mean over as many dates as
    repeat (found as UC-121's are). Run to
    failure, it is `run_to_failure`'s cost rate at the duty's pace. The
    ring: $1,446.03 a year replaced every 6 months, $1,263.24 every 12,
    $2,509.16 run to failure.
  - The task must go on for ever: a task on given dates that end, or by
    use, is refused before any work, as `Task.long_run_value` refuses
    it; and the duty must keep a steady
    pace, as UC-87. A task with no cost takes the part's
    `planned_cost`, as over the window (`Task.long_run_value`, which
    has no part, still asks for the task's `cost=`).
  - The task's dates are laid out to where the discount has fallen to
    1e-12, within `Task.due`'s million: one estimated (from a year from
    the task's first date) at more than 900,000, 90% of it, is refused
    before any work, naming `discount=` (a task done daily at 1%, some
    1.01 million; found in review: it ran 48 s and then failed in
    `Task.due`). A daily task at 7% (some 144,000 dates) takes some 7 to
    9 s, one at 1.2% (846,000) some 20 s.
- **Checks** (`test_schedule_task_for_ever.py`): an exponential part,
  where the task is worth minus its own cost for ever (the geometric
  sum) and without it `cu λ / r`; the ring's numbers above; the ring
  against a seeded simulation of 20,000 rings on the real shifts over
  300 years (within the precision and four standard errors); a task on
  Saturdays and Mondays on weekday shifts against a direct sum on the
  real shifts (the stretches the plan's, not its average's); the
  planned replacements on the task's own dates, with its last time
  done, visits or a second limit (an exponential part, against a sum
  over `Task.due`'s dates); a task with no cost, priced at the part's
  `planned_cost` (the totals of one at `cost=` that price, to the bit;
  refused where neither is given); the refusals (a daily task at 1%, at
  once, starting in the forecast or after it).

### UC-121: "And is the half-yearly trip test worth it, for ever? What does it cost a year?"

- **Status:** built: `task_value(task, Finds(...), usage, discount=,
  for_ever=True)` adds what UC-88 adds for a replacement, and `eac_for_ever`,
  the steady amounts a year; with no discount, `eac_for_ever` is what each
  side costs a year in the long run.
- **Who asks:** UC-54's engineer, who tests the trip for as long as the plant
  runs, not for the forecast's three years, and who sets the interval by what
  it costs a year.
- **What they know:** UC-54's trip (fails hidden at 0.1 a year; the event it
  protects against comes at 0.5 a year, $250,000 when the trip is failed; a
  repair $3,000, a test $400, every 1 January and 1 July); 7% a year.
- **The answer, by hand:** just after a test the trip works, whatever went
  before, so each stretch is worked out alone. A time `s` after a test it is
  failed with chance `U(s) = λ/(λ+d) (1 - e^(-(λ+d) s))` (a demand shows the
  failure, repaired then), so a stretch of `T` costs, discounted to its start
  at `ρ = ln 1.07`, `d (C + r) ∫ e^(-ρs) U(s) ds`, and at its end the test and
  `r U(T)`. Summed over the half years from 16 November 2026 (181 and 184
  days; the first 46): **$57,603.28**. Never tested, `d (C + r) λ / (ρ (ρ + λ
  + d))` = **$280,035.27**. The test is worth **$222,431.99** for ever. A
  year: over the four years that repeat, `d (C + r) λ/(λ+d) [T - (1 -
  e^(-(λ+d) T))/(λ+d)] + 400 + r U(T)` a stretch, **$3,927.93**, against
  `d (C + r) λ/(λ+d)` = **$21,083.33**; every quarter **$3,383.74**.
- **How it is solved:** the state does not start afresh at a date in general
  (the device ages; a test misses failures), so no stretch stands alone. But
  the dates repeat, and a device forgets its start: in the end the same
  number of dates in a row costs the same a year, wherever they are taken.
  `_beyond.repeated` takes the forecast further, the duty plan and the task
  going on as they are (by the dates `Task.due` gives them), and works out
  each side as the window is (`_finding_window._tested`): no second pricing.
  What the last dates cost a year is then paid for ever: with a discount
  their present value over the discounted years they take, times those left.
- **How many dates, and how far is far enough,** are shown, not assumed. Every
  number of dates in a row is tried, to a quarter of those there are, and set
  against the same number started at each date before (the later half of
  them); the one that differs least is taken. That finds the cycle, whatever
  the rule (a week, 210 days for one every 30 days on weekday shifts, 4 years,
  28 years for a first Monday), and says how far from settled the cost is. So
  does a device that started at another age (that half of those of `age`
  reach), and one never tested, whose long run is known: what a failure costs
  over the time from new to found. Where these are all within 1e-4 of what a
  side costs in all, that is the answer, and they are in its precision.
  Otherwise twice as far. First tried: eight times what half the units live,
  or where the discount leaves 1e-5. At most 2,000 dates are followed (what
  the models of dates take): settled to 0.1% by then, or refused.
- **Decisions (defaults):**
  - **No discount gives a year's cost**, and no `*_for_ever` present values.
  - What UC-88 refuses is refused: dates that end, a limit by use, a duty with
    no steady pace.
- **Checks** (`test_schedule_dates_that_repeat.py`): the trip above; a test
  that sees 8 failures in 10, whose unseen ones wait for a demand, one that
  takes the device off line, and one that puts in 2 devices in 10 dead on
  arrival, which lie failed until the next, each by closed forms between the
  dates; a device that wears out against a forecast at 60% a year so long that
  nothing is left past it, from two ends of the forecast, and its year against
  a late year of a long forecast, from two ages.
- **Learned:** with coverage 1 and an exponential life one stretch is all, so
  a check on the trip alone would have shown nothing. A wearing device's first
  years are far from its long run (a new one costs nothing), and the interval
  that costs least a year is not the one a three-year window favours. The
  stretch was first a whole number of years, set against one before it: a
  monthly round on weekday shifts then looked settled 6e-4 out, both
  stretches being a week shorter than most. Set against every stretch, it
  does not. Nor is every stretch followed enough: a first Monday of January
  comes 364 days after the last for up to six years together, so a test on the
  first Monday of a quarter looked settled after six or seven years, 0.17% out
  at 8% a year and said to be within 2e-7 (the accuracy check found it). So the
  dates ahead are laid out, by `Task.due` alone, and each stretch of them costs
  what one of its length does (`_Coming`). Nor do 28 years repeat for ever:
  2100 has no 29 February, and a fifth Tuesday of January comes 5, 6 or 11 years
  after the last. With 28 years laid out and an average from there on, a test on
  it at 3% was 0.37% out. Where the dates are few they are now laid out to where
  1e-7 of the discount is left (400 years at most), and a stretch is measured in
  discounted years, by which a test at its end costs an even amount more.

### UC-122: "And the round that looks for a warning, for ever?"

- **Status:** built: `task_value(task, Inspects(...), usage, for_ever=True)`,
  with a discount or without.
- **Who asks:** UC-90's planner, once the round is part of the site's year.
- **What they know:** a bearing that fails at random once in 3 years, $12,000;
  its vibration rises 61 days before; a round every 30 days ($150) finds any
  rise that is there, and a planned change costs $2,000; it runs round the
  clock; 7% a year.
- **The answer, by hand:** the interval `T` (30 days) is within the P-F
  interval `X` (61), so a round never leaves a bearing that fails before the
  next: at a round a bearing is **new** (changed then), or **clear** (it will
  not fail for `X`). From new it fails at `λ` until the next round, which finds
  a warning with chance `p = 1 - e^(-λX)` = 0.05415; from clear it cannot fail,
  and the next round finds one with chance `q = 1 - e^(-λT)` = 0.02701. With
  `v = 1.07^(-T)`: `N = cu λ (1 - v)/ρ + v [150 + p (2,000 + N) + (1 - p) K]`
  and `K = v [150 + q (2,000 + N) + (1 - q) K]`, so for ever from new
  **$38,902.86**, against `cu λ/ρ` = **$59,120.31**: worth **$20,217.44**. A
  year: the share of rounds that leave a new bearing is `q / (q + 1 - p)` =
  0.0278, so **$2,613.26** against **$4,000.00**. The first year alone is worth
  $997.32.
- **How it is solved:** as UC-121, each longer forecast by UC-90's model
  (`_inspection_window._inspected`).
- **Checks:** the round above with the P-F interval longer than the rounds'
  and shorter (then a clear bearing can fail before the next); a bearing that
  wears out and a round that can miss, as UC-121's device.

### UC-123: "And an overhaul that takes back half the pump's age, for ever?"

- **Status:** built: `task_value(task, Services(plan, effect), usage,
  for_ever=True)` for a `Restoration` or a `HazardRatio` whose failures are
  worked out, and for a service with no effect (its cost for ever).
- **Who asks:** the planner of a pump repaired in place, whose first year says
  the overhaul loses money.
- **What they know:** the pump fails as a Weibull of shape 2 and scale 4
  years, and a repair ($5,000) leaves it as old as it was; an overhaul every 91
  days ($300) leaves it half its age; 7% a year; it is new.
- **The answer, by hand:** just after the overhauls the pump is 45.5, 68.2,
  79.6, 85.3 ... days old, which settles at 91. From an age `w` its hazard is
  `2 (w + s)/16` a year, so a stretch costs `5,000/8 [w (1-v)/ρ + ((1-v)/ρ -
  T v)/ρ]`. The ages less 91 days halve each time, so the sum is two geometric
  ones: repairs $3,373.32 and overhauls $17,647.42, **$21,020.74** for ever.
  Never overhauled its hazard rises for ever: `5,000/8 / ρ²` =
  **$136,531.66**. The overhaul is worth **$115,510.93**, though in the first
  year alone it loses $1,006.34. A year with no discount: the overhauled pump
  settles, the other fails more and more often and has no cost a year in the
  long run, so it is refused, saying so.
- **How it is solved:** as UC-121, by UC-112's model
  (`_serviced_counts.expected_serviced`). A unit repaired in place is a sum
  with no grid, so with a discount up to 20,000 of its dates are followed.
- **Decisions (defaults):**
  - A service whose failures are simulated (a `Condition`, a restoration of a
    unit whose repairs take time or restore it partly, a plan with a salvage,
    or runs asked for) is refused for ever, before any run.
- **Checks:** the pump above from an age, summed service by service; a constant
  hazard that is higher while the service is overdue, by hand, for ever and a
  year; a service with no effect against its geometric sum; a unit its failures
  renew, as UC-121's device.

### UC-50: "Is replacing the wear ring at every 6-monthly service worth it, at 7% a year?"

- **Status:** built: `task_value(task, Replaces(part), usage, age=,
  discount=, period=)` returning a `TaskValue`.
- **Who asks:** UC-48's planner, who has the ring's failure costs as
  present values and a task that costs money each time: does the task pay
  for itself?
- **What they know:** UC-38's ring (Weibull, scale 9,000 operating hours,
  shape 2.5), 5,200 h old on Monday 16 November 2026, $4,800 when it
  fails; the pump of UC-32 (Mon–Fri 06:00–22:00, forecast to 1 December
  2027); the 6-monthly service (`Recurrence.every(6, "months",
  "2026-12-01")`), at which a new ring costs $600; 7% a year.
- **The answer, by hand:** the service is done on 1 December 2026 and 1
  June 2027 (1 December 2027 is the forecast's end, not in it). At
  midnight those are **176 h and 2,256 h** of running from the start
  (UC-32's months), and the forecast is 4,352 h. *With the task* the ring
  is new at each, whatever its age, and a failure in between is replaced
  too without moving the dates: the old ring runs 176 h from 5,200 h
  (renewal count 0.02178), a new one 2,080 h (0.02541) and another 2,096
  h (0.02590), **0.0731 failures, $350.82**, and two planned rings,
  $1,200: **$1,550.82**. *Without the task* (run to failure from the same
  age over the same dates) it is UC-38's **0.6224 failures, $2,987.56**.
  The task saves **$1,436.74** and avoids **0.549 failures**. By month,
  with the task: 0.0218 failures in November (the old ring's 176 h), then
  0.0003, 0.0014, 0.0026, 0.0050, 0.0070 and 0.0090 (the new ring ageing),
  0.0003 again in June, ... At 7% a year, the planned rings are worth
  $600 × 1.07^(-15/365.25) + $600 × 1.07^(-197/365.25) = $598.34 +
  $578.50 = **$1,176.83**. Each month's failure cost discounted at its
  start and at its end brackets the rest, as in UC-48: with the task the
  failures are worth $339.39 to $341.00, so **$1,516.22 to $1,517.84** in
  all; without, UC-48's **$2,874.75 to $2,890.71**; the task's present
  value is **between $1,356.92 and $1,374.49**. The service pays, mostly
  by putting a new ring in for an old one at once.
- **How it is solved:** the task's dates come from `Task.due` over the
  forecast; each is done at midnight of its date (a limit by use: when the
  meter reaches its reading), which `usage.model_time` puts on the part's
  clock. Between two of them the ring is a renewal process from new (from
  `age` before the first), so its expected failures to any time are a
  sum of `NonRepairable.failures` over the stretches (its renewal
  count, to about 1e-6; no new renewal maths). Without the task they are `failures` from `age`. Each
  side's failure cost is discounted as UC-48's (from when it is
  expected to fall, the integral's error estimate the precision); a
  planned replacement is discounted from its own instant.
  `value = without − with`, by period and in all.
- **Decisions (defaults):**
  - **Block replacement on dates:** a failure between two services does
    not move the next; the task's dates are its own (`Task.due`, with its
    visits, second limit and `resets`).
  - **"Without" is run to failure** from the same age over the same
    dates, not the best other policy (`NonRepairable.renewal_forecast`
    and the optimal policies answer that in model time).
  - **One price:** the task's `cost` is the planned ring's. A task with
    no cost takes the part's `planned_cost`; given both, they must agree,
    or it refuses naming the two numbers. The part needs an
    `unplanned_cost` (without it the task saves nothing to set against its
    cost).
  - A planned replacement takes no time on the part's clock (its
    `time_to_replace` is a failure's, which `failures` counts).
  - Only a replacement is valued here (`Replaces`); a test of a hidden
    failure is UC-54's (`Finds`), and a service UC-67's (`Services`).
  - The `calendar=` of `cost_by_window` is an optimised policy's
    thresholds, so it does not say "replace at every date, whatever the
    age"; `every=` says it only for even gaps in model time, which
    months on a duty plan are not. The stretches between the dates say
    it for any dates.
- **Checks:** `test_uc50_wear_ring_six_monthly_service` (the numbers
  above, inside the hand bracket by month),
  `test_even_dates_match_renewal_forecast` (a discount of 0 against
  `renewal_forecast`'s plan and run-to-failure costs),
  `test_constant_rate_task_only_costs` (exponential: the value is minus
  the task's own present value), `test_wear_out_against_a_simulation`
  (both plans simulated from a seed, within four standard errors),
  `test_periods_add_up`, `test_one_price`,
  `test_what_is_not_a_replacement_is_refused`,
  `test_a_task_by_use_matches_block_replacement_in_model_time`.

### UC-54: "Is the 6-monthly trip test worth it, at 7% a year?"

- **Status:** built: `task_value(task, Finds(device, demand_rate=,
  consequence_cost=, repair_cost=), usage, age=, discount=, period=)`
  returning a `TaskValue`.
- **Who asks:** UC-50's planner, about a task that replaces nothing: a
  test of a protective device (a trip, a relief valve, a standby pump's
  start). A test prevents no failure; what it is worth is the time the
  device would otherwise sit failed with nobody knowing.
- **What they know:** a trip failing hidden at a constant 0.1 a year,
  working on Monday 16 November 2026; a test on 1 January and 1 July
  (`Recurrence.every(6, "months", "2027-01-01")`), $400 each; a failure
  repaired as new for $3,000; the protected event once in 2 years (0.5 a
  year), which costs $250,000 if it meets the trip failed and shows the
  failure, repaired then; three years, to 16 November 2029; 7% a year.
- **The answer, by hand:** the trip's life is in calendar time, so its
  clock is the calendar's: the six tests are 46, 227, 411, 593, 777 and
  958 days from the start (0.126, 0.621, 1.125, 1.624, 2.127 and 2.623
  years), and the forecast 1,096 days (3.0007 years). As UC-53 of the
  maintenance README: from a test (or the start) the chance the trip is
  failed after `s` years is `0.1 / 0.6 (1 - exp(-0.6 s))`. *With the
  task* the tests find it failed with chances 0.0121, 0.0429, 0.0435,
  0.0431, 0.0435 and 0.0429 (**0.2279 failures found**); it is failed
  for 0.0640 years (a mean unavailability of **0.0213**), so **0.0320
  demands** meet it failed: tests $2,400, repairs $3,000 x (0.2279 +
  0.0320) = $779.60, consequences $250,000 x 0.0320 = $7,995.30:
  **$11,174.90**. *Without the task* (never tested; a failure stays
  until a demand shows it) it is failed for 0.2682 years (**0.0894**),
  **0.1341 demands** meet it failed: $253,000 x 0.1341 = **$33,931.58**.
  The tests save **$22,756.68**. At 7% a year (the calendar's clock is
  the trip's, so the closed form discounts exactly, at `ln 1.07` a
  year): the tests are worth $400 x sum 1.07^(-t) = $2,190.54, with the
  task **$10,087.23**, without **$29,936.76**: the task's present value
  is **$19,849.53**.
- **How it is solved:** the task's dates come from `Task.due` and are
  laid on the device's clock as UC-50's are. With them as the tests'
  times, the device's chance of being failed over time is UC-53's
  (`maintenance._finding_window`), from `age`, working at the start;
  without the task it is the same with no tests. Each side's demands on
  a failed device accrue with the device's operating time (the demand
  rate times the failed time), so they go by period and are discounted
  exactly as UC-50's failures are (`_accrued_npv`'s integral, its error
  estimate in `precision`, with the grid's own error, and a period's in
  `period_precision`);
  a test's cost and the repair of what it finds are discounted from the
  instant the task is done. `value = without - with`. The result is
  UC-50's `TaskValue`: its "failures" are the demands that meet the
  device failed, and it adds `found` (the failures the tests find) and
  `unavailability_with` and `unavailability_without` (the device's mean
  unavailability in each period, and over the forecast in `total`).
- **Decisions (defaults):**
  - **A demand that meets the device failed shows the failure**, which
    is repaired then at `repair_cost`, with the task and without it
    (`demands_reveal=False` on `Finds` turns it off on both sides: only
    a test finds a failure, as `failure_finding` has it, and never
    tested a failure is for good).
  - **By default, tests and repairs take no time and a test never
    misses**, as `failure_finding` assumes (UC-89's `Finds(coverage=,
    duration=)` takes both).
  - **The caller gives the demand rate and the consequence's cost**; a
    `Task` does not carry them, and a diagram's system-level consequence
    is not worked out here. The demand rate is per unit of the device's
    own time, so demands come only while it runs.
  - The task's `cost` is one test's; a task with no cost is refused
    (0.0 for a free test). The device's own costs are not used.
  - Tests at one time on the device's clock (two dates with no running
    between them) are one test of the device: each costs, and the first
    finds what there is to find.
  - "Without" is never tested, not the best other interval
    (`optimal_failure_finding_interval` answers that in the long run).
- **Checks** (`test_schedule_finds.py`):
  `test_uc54_six_monthly_trip_test` (the numbers above, undiscounted to
  1e-9 and discounted within `precision`),
  `test_only_tests_find_a_failure`,
  `test_matches_the_model_time_calculation` (a Weibull device 1,000 h
  old tested every 30 days against `failure_finding_window`, with and
  without a discount), `test_uneven_dates_under_a_duty_plan` (the first
  Tuesday of each month on a pump on weekday shifts, against the closed
  form on the pump's clock, each day's cost discounted at its start and
  its end by hand), `test_tests_while_the_device_does_not_run`,
  `test_the_value_follows_the_prices` (rising with the consequence,
  falling with the test's cost, zero at the break-even price),
  `test_periods_add_up`, `test_refusals`.

### UC-89: "The trip test misses 1 failure in 10 and takes the trip off line for 2 hours. Is it still worth it?"

- **Status:** built: `Finds(device, ..., coverage=0.9, duration=)`, in
  `task_value` as UC-54's.
- **Who asks:** UC-54's planner, whose test is not the perfect one
  `failure_finding` assumes: it sees most failure modes, not all, and
  the trip is bypassed while it runs.
- **What they know:** UC-54's trip, tests and prices; a test sees 9
  failures in 10 (the rest are of a kind no test finds, and wait for a
  demand to show them); a test takes 2 hours, 2 / 8,766 of a year, in
  which the trip does not protect.
- **The answer, by hand:** the trip is a chain of three states in
  years: working, failed where a test sees it (entered at 0.9 × 0.1),
  failed where none does (0.1 × 0.1); a demand (0.5 a year) shows
  either and has it repaired; a test makes the seen kind new; during a
  test nothing moves. Stretch by stretch (matrix exponentials): the
  tests find **0.2037** failures (0.2279 with a perfect test), the trip
  is failed for 0.08524 years outside its tests, so **0.0426 demands**
  meet it failed (0.0320), and the six tests keep it off line 12 hours,
  0.001369 years, in which 0.000684 demands cost $171.12. With the task:
  $2,400 + $3,000 × 0.2037 + $253,000 × 0.0426 + $171.13 =
  **$13,965.08** (UC-54's $11,174.90); without it UC-54's $33,931.58:
  the test is worth **$19,966.49** (against $22,756.68), and at 7% a
  year **$17,401.14** (against $19,849.53). Still worth it, by $2,790
  less.
- **How it is solved:** UC-53's dated model (`_finding_window`) with a
  test's coverage: each failure is of the kind a test sees with the
  chance `coverage`, a demand shows either kind, a test makes the seen
  kind new. The chance of being failed is the same equation; the seen
  share of it is followed through each stretch (the failures in a step
  less what demands showed, by the trapezoid rule on the same grid,
  Richardson's step and precision as before), and a test finds that.
  With a coverage of 1 every failure is seen: the seen chance is the
  chance of being failed itself (not followed again), so nothing
  changes, to the last bit. A
  test's duration is taken off the device's clock (it does not age
  then): the tests are laid on that clock, the failed time is read
  through it, and the time in tests is added to the unavailability,
  each demand then costing the consequence (as it comes; in the costs
  and the unavailability, not in the demands that meet it failed). A
  test at the start finds nothing but is off line all the
  same; one that runs past the window counts its time inside it.
- **Decisions (defaults):**
  - **Coverage as a diagram's inspection has it:** the share of
    failures a test can see; what it cannot see waits for a demand (or,
    with `demands_reveal=False`, stays), there being no full test on
    dates. A coverage of 0 is refused (no test at all is "without").
  - A test's duration is in the device's unit, on its clock; two tests
    closer than it are refused. On a duty plan a test dated while the
    plant stands takes its duration from the first hours it next runs.
    A failure found is repaired as new (in no time) when its test is
    over.
- **Checks** (`test_schedule_tests_that_miss.py`): the found failures,
  the demands that meet the trip failed, its unavailability and each
  side's cost against the chain above, for coverages of 1, 0.9 and 0.5
  and a 2-hour test (to 1e-5); a test at the start and one running past
  the window, their time off line by hand; the numbers above; a coverage near 0 the
  same as never testing; the refusals; a coverage of 1 and no duration
  against dev's values before them, to the last digits
  (`test_full_coverage_and_no_duration_are_dev_s_model`, and
  on dates). `test_schedule_finds.py` as it was: a coverage of 1 changes
  nothing. Not fixed here: the tests' `found` runs some 0.1% high
  against a large simulation (1 to 2 standard errors), as on dev.

### UC-90: "Is the monthly vibration round worth it?"

- **Status:** built: `task_value(task, Inspects(part, pf_interval=,
  detection_probability=, found_cost=), usage, age=, discount=,
  period=)` returning a `TaskValue` (with `found`, the warnings found
  in each period).
- **Who asks:** UC-18's planner, who has chosen on-condition for a
  failure mode and has the round's dates: a vibration round on the
  first Monday of each month, not one even interval from a random phase
  in the long run.
- **What they know:** the fan bearing's life on the pump's clock (it
  fails at random, once in 10,000 running hours: an exponential life;
  or a fitted Weibull); its warning, a rise in vibration 240 running
  hours (the P-F interval) before it fails; the round finds a warning
  that is there with chance 0.8; a round costs $150, a bearing changed
  on a warning $2,000 (the part's planned cost), a failure $12,000 (its
  unplanned cost: the damage and the lost output); the pump of UC-32
  (Mon–Fri 06:00–22:00) from Monday 16 November 2026 for three years,
  to 16 November 2029; the round
  `Recurrence.monthly(weekday="Mon", nth=1)`; 7% a year.
- **What they want back:** what the round is worth against running the
  bearing to failure, by period and in all, as present values; the
  failures it avoids, the warnings it finds (each a planned change),
  and how far the value can be out.
- **Today:** UC-18's `on_condition(240, 348.4, onset_rate=1e-4,
  detection_probability=0.8)` takes one even interval (a month of the
  pump's running, 348.4 h) at a random phase, in the long run, and a
  warning's rate as given: it finds 0.551 of the warnings, so the rate
  of failures falls from 1e-4 to 0.449e-4 an hour. It knows no dates, no
  window, no age, and not that a bearing changed on a warning starts a
  new life (which may itself end inside the next 240 hours).
- **The answer, by hand:** the 36 rounds (7 December 2026 to 5 November
  2029) are at midnight, so on the pump's clock they are 240 h from the
  start and then 320 or 400 h apart (four or five weeks of shifts), the
  last 144 h before the forecast's end at 12,544 h. Every gap is at
  least the P-F interval `X = 240`, and the life is exponential
  (`λ = 1e-4`), so each round starts afresh: whatever happened before,
  the bearing in at a round has an exponential life left, so a round
  finds a warning with chance `c = p (1 - exp(-λ X)) = 0.8 x 0.023714 =
  0.018971`, and in the `u` hours after a round the expected failures are
  `λ u (1 - p exp(-λ X))` while `u <= X` and `λ u - p λ X exp(-λ X)`
  after (a warning missed or found, the bearing put in then failing at
  random). So each round with a whole gap after it avoids `p λ X
  exp(-λ X) = 0.018745` failures, the last one `0.8 x 1e-4 x 144 x
  0.976286 = 0.011247`. *Without the round* the bearing fails 1.2544
  times (`λ` x 12,544 h): **$15,052.80**. *With it:* 36 rounds find
  **0.68297** warnings; failures 1.2544 - 35 x 0.018745 - 0.011247 =
  **0.58709**. Rounds $5,400, changes on a warning $1,365.94, failures
  $7,045.07: **$13,811.01**. The round is worth **$1,241.79** over the
  three years, undiscounted (at 7%, **$1,118.33**: worked out, and
  checked by discounting the closed form's rate of failures over each
  shift by hand). A round finds slightly more warnings than
  it avoids failures (0.683 against 0.667): a bearing changed on a
  warning starts a new random life.
- **How it is solved (numerical, model time):** the bearing is renewed
  at a failure (at its unplanned cost) and at the round that finds its
  warning (its planned cost, or `found_cost`), and starts new. A
  bearing put in at `s`, of life `L`, shows its warning from `s + L - X`
  (from `s` if `L < X`) to its failure at `s + L`; each round after `s`
  in that time finds it with chance `p`, the first that does renewing
  it; the bearing in at the start is `age` old (put in at `-age`, its
  life conditioned on reaching `age`), and a round at the start can find
  its warning. With the rounds at fixed times on the part's clock this
  is no renewal process (what a bearing meets depends on when it was put
  in), so it is worked out forward in time, as UC-53's tested device is
  (`maintenance._finding_window`), on a grid whose cells start and end at
  the rounds and at each round plus `X`: then, for a bearing put in at
  any `s` in an earlier cell, the rounds that could have found its
  warning before it fails in a cell are the same throughout the cell,
  and its chance of failing in the cell is exactly `q^n (R(a - s) -
  R(b - s))`, `q = 1 - p`, `n` those rounds; its chance of being found
  at a round is `p` times a sum of such terms over the rounds before it
  within `X`. The bearings put in by failures within a cell are taken at
  its middle, those put in at a round at the round, and each cell's
  failures and each round's finds are summed from all earlier ones (a
  cell's own failures from its middle on, solved for). Taking a cell's
  new bearings at its middle is right to the square of the step, so the
  whole is worked out on a grid and on one twice as fine, each number
  taken from the two by Richardson's step, and the grid halved until the
  two agree to 1e-6 of the window's failures and of its finds, or as
  close as the work limit allows. A period may end inside a cell: the
  failures by then are worked out as those by a cell's end are, the cell
  cut short there, not read off a line across it, which gave one period
  some of the next one's (so before the first round they are run to
  failure's, and the round is worth nothing). Where many new bearings fail
  soon after they are put in (a Weibull shape well under 1), the grid is
  cut soon after each round too, at times that grow from it. The two
  grids' difference, in money, is in
  `precision`, for the window's totals. Inside the window the two may be
  further apart than at its end (the grids' errors largely cancel by
  then), so a period has its own, `period_precision`: the range of their
  differences over the finer grid's edges, which is also what a present
  value, weighing the periods, can add to `precision` (#681)
  (`maintenance._inspection_window`, on the grid driver it shares with
  UC-53's tested device, `maintenance._two_grids`). Without the round
  it is UC-50's run to failure (`NonRepairable.failures`). The failures
  accrue with the part's operating time and are discounted as UC-50's
  are (`_accrued_npv`); a round's cost and a change on a warning from the
  instant of the round. `value = without - with`.
- **Decisions (defaults):**
  - **The P-F interval is a number**, in the part's unit, on its clock
    (operating time): a fixed warning, as the use case has it. A
    distribution of it (which UC-18 takes) is not taken on dates until
    a use case asks.
  - **The detection chance is the same at every round** and for every
    warning, as UC-18 has it, by default 1.
  - **A round finds only a warning**: a bearing failed between rounds
    has failed (it is not hidden), and is replaced then.
  - **Changes take no time**, on a warning or at a failure (a part with
    a `time_to_replace` is refused: run to failure would count it).
  - Rounds at one time on the part's clock (two dates with no running
    between them) are one round of it: each costs, and the first finds
    what there is to find, as UC-54's tests.
  - A round does not move: a failure or a change does not reset the
    round's dates.
  - A part that can be dead on arrival (a life with `f0`) fails on the
    day it is put in: each that works comes after `f0 / (1 - f0)` that do
    not, on average, at the start (for a new one), at a failure and on a
    warning (`test_dead_on_arrival.py`).
  - The task's `cost` is one round's; a task with no cost is refused
    (0.0 for a free round). A part with no `unplanned_cost` is refused;
    with no `planned_cost` and no `found_cost`, too.
  - **The window only**: the round's value for ever on dates is not
    built, as for a test.
  - At most 2,000 rounds in a forecast, and at most some 1e9 survival
    values on the first two grids (half a minute's work or more: rounds
    closer together than `X` multiply it, each finding a warning summed
    over the rounds within `X` before it); past either, refused before
    any work, saying what to shorten (the forecast's end, or the
    task's every) and naming `on_condition` for the long run (found in
    review: 1,000 rounds within a P-F interval of 1e5 took 155 s; the
    finds are now summed over their pieces at once, 7.4 s down to 2.3 s
    for 200 rounds).
  - A part new at the start (`age` 0) can have its warning found by a
    round at the start (one whose life is shorter than `X` shows it at
    once); a part put in later meets only the rounds after it.
- **Checks** (`test_schedule_inspects.py`):
  `test_uc90_the_monthly_vibration_round` (the numbers above, against
  the closed form), `test_uc90_discounted_shift_by_shift` (at 7%, the
  closed form's rate of failures discounted over each shift, the rounds
  and changes from their midnights, within `precision`),
  `test_rounds_closer_than_the_warning_against_a_simulation` (an
  exponential life met two or three times in its warning, each round's
  finds and the failures within four standard errors of 20,000 seeded
  runs of the plan), `test_a_wearing_bearing_on_the_shifts_against_a_simulation`
  (Weibull 9,000 h, 2.5, 5,200 h old, a warning 600 h long found with
  0.7, on the real dates), `test_no_rounds_and_no_warning_are_run_to_failure`
  (no rounds, and a warning of 1e-6 h, against `NonRepairable.failures`),
  `test_a_round_at_the_start_can_find_the_warning`,
  `test_rounds_while_the_pump_stands_are_one_inspection`,
  `test_periods_add_up_and_the_result_goes_through_json`,
  `test_the_unit_of_time_does_not_matter`, `test_refusals`.
- **Learned / left:** the exponential life with every gap at least `X`
  has a closed form (each round starts afresh), which made the hand
  answer and an exact check; any other case (a wearing part, or rounds
  closer than the warning, where a missed warning is met again) needs
  the grid, as UC-53's tests do. Cutting the grid at each round plus `X`
  makes every failure's chance a difference of survivals, exact, so the
  only error is where in a cell its new parts are taken; the three-year
  monthly round takes some 0.1 s. The tolerance is of the window's
  totals: a count part way through is as close in absolute terms (5e-7
  of 1.6 failures at 1,000 h for the Weibull check), not relatively.
  A cell's edge at a round plus `X` must be compared with that very
  number (`rounds + X`), not with `b - X`, which can miss the round by a
  bit: the cell then lost the round, the grids converged only as the
  step, and the answer changed with the unit of time (found in review;
  `test_a_round_plus_the_warning_is_a_cell_s_edge_exactly`, and days in
  the units test). A Weibull shape under 1 converges more slowly than
  the square of the step; its precision says so. Rounds closer
  together than `X` are refused past some 1e9 survival values for 1.0:
  an inspection's finds take a value for each part and each earlier
  round within `X`. A recurrence over the rounds (each part's sum at
  the next round from its sum at this one, less the pieces that leave,
  plus the one that comes) would take a value or two each, but it
  subtracts and needs a study of its cancellation of its own: after
  1.0, and only if a use case asks. Left, until a use case asks: a P-F
  interval as a distribution (UC-18
  takes one), a detection chance that grows as the warning does, a
  change that takes time, and the value for ever.

### UC-104: "The round stays. How many fan bearings will it have us change each month, how many will still fail, and how sure is that?"

- **Status:** built: `failures_by_period(Inspects(part, pf_interval=,
  detection_probability=, found_cost=), usage, period, task=)`, whose
  `policy` is `"on condition"` and whose `expected_planned` are the
  changes on a warning; it and every other policy now give the planned
  replacements' range and the two together (`planned_low`,
  `replacements_low`, ...). In model time,
  `NonRepairable.cost_distribution`, `cost_by_window` and
  `counts_by_window` take `rounds=InspectionRounds(times, pf_interval=,
  detection_probability=, found_cost=)`.
- **Who asks:** UC-90's planner, who keeps the round and now plans the
  work it leaves. A change on a warning is booked: a stop in a day
  shift, a bearing from the store. A failure is not: a call-out and lost
  output. And the storekeeper, who holds bearings for both.
- **What they know:** UC-90's bearing, round and prices, and the pump of
  UC-32 from Monday 16 November 2026 for three years.
- **What they want back:** for each month, the expected changes on a
  warning, the expected failures and the bearings the two take, each
  with its range; what they cost, with its range; the chance of a
  failure by the month's end; and the same for the three years, with the
  chance of each number.
- **Today:** `task_value` gives each month's expected changes and
  failures, and no range: a range needs the chance of each number, and
  thinning a mean by the share the round finds gives none.
- **The answer, by hand:** the life is exponential (`λ = 1e-4`) and each
  round is at least `X = 240` h after the last, so at each round the
  bearing in starts afresh: with chance `c = p (1 - exp(-λX)) =
  0.018971` it shows a warning that is found, and is changed. In the `u`
  hours after a round (`u >= X`), with `Pois(n; m)` the chance of `n`
  from a Poisson count of mean `m`:

  - found, and then `n` failures: `c Pois(n; λu)`;
  - not found, and `n` failures: `Pois(n; λu)` less the share `p` of
    those whose first failure comes within `X`, `p (Pois(n; λu) -
    exp(-λX) Pois(n; λ(u - X)))`; for the last round, 144 h before the
    forecast's end (`u < X`), `(1 - p) Pois(n; λu)`, and `p exp(-λX)`
    more for `n = 0`.

  Before a month's round (at least `X` after the last), its failures are
  `Pois(n; λv)`, `v` the hours from the month's start. A month's two
  counts are the sum of the two stretches', and the months are
  independent. **December 2026:** 64 h, the round of Monday 7 December,
  then 304 h: **0.018971** changes and **0.018055** failures expected
  (0.0368 without the round); a failure with chance **1.78%**, and
  neither with chance `exp(-0.0368)` = **96.39%**. **The three years:**
  the changes are 36 rounds at chance `c` each, a binomial count: none
  **50.18%**, one **34.93%**, two **11.82%**; **0.68297** expected, 0 to
  2 (90% of outcomes). The failures: none **55.69%**, one **32.50%**, two
  **9.58%**; **0.58709** expected, 0 to 2. Together **1.27006** bearings,
  0 to 3. They cost **$8,411.01** expected ($1,365.94 of changes and
  $7,045.07 of failures, UC-90's), from $0 to **$26,000** (two failures
  and a change). The 36 rounds are $5,400 more, certain, and the task's.
- **How it is solved (numerical, model time):** UC-90's grid already has,
  for a bearing put in at any time, the chance that it next fails in each
  later cell and that it is found at each later round. Those are the links
  of a chain: from the event a bearing is put in at to the event it is
  renewed at, always later (a cell's own again, for a second failure
  within it). Its expected numbers follow the chain once. The counts in a
  window follow it with the numbers so far kept: the first event in the
  window, from every event before it, is one failure or one change; each
  step along the chain inside the window adds one to one of the two
  counts; and what a count does not pass on is the chance that the window
  ends with it (`maintenance._inspection_counts`). The grid is cut at the
  windows' edges too. Each window's chances, and the whole span's, are
  worked out on a grid and on one twice as fine, and each is taken from
  the two by Richardson's step, their difference the precision, as
  UC-90's numbers are. The prices come after, as UC-98's: the cost of `i`
  failures and `j` changes.
- **Decisions (defaults):**
  - **The task says when, and `Inspects` what it does,** as in
    `task_value(task, does, usage)`; the part is in `Inspects`. A task
    with no `Inspects`, or the other way round, is refused.
  - **An event belongs to the month of its date.** A round on a day the
    pump stands (the last Sunday of a month, a shut) finds what there is
    on its own date, in its own month, though the pump's clock reads the
    same as at the next month's start.
  - **The round's own cost is not in the forecast**: it is certain, and
    the task's (`work_by_period` adds it up). The notes say so.
  - UC-90's model otherwise, unchanged: a fixed P-F interval on the
    part's clock, one chance at every round, changes in no time, rounds
    at one time on the clock being one.
  - With a `discount` the present values are UC-48's (a failure's cost
    from when it is expected to fall, a change's from its round), and
    their ranges UC-84's. For ever is refused, as for the other policies.
  - The chain's links go with the square of its events (rounds and cells),
    at most some 6,300, and the counts with the renewals there can be:
    where the first two grids would take more, it is refused before it
    starts, saying what to shorten (a bearing renewed some 100 times over
    three years of weekly rounds takes half a minute; 400 are refused).
    `method="simulate"`, in model time, takes any.
  - Run to failure has no planned replacements, so it is given no range of
    them (`planned_low` is None), as it has no `expected_planned`.
- **Checks** (`test_schedule_inspected_months.py`):
  `test_uc104_the_round_s_changes_and_failures` (every month's chance of
  each pair of numbers, and the three years', against the closed form),
  `test_a_wearing_bearing_against_a_simulation` (Weibull lives, rounds
  closer than the warning, written out a part at a time),
  `test_two_rounds_by_quadrature` (a wearing part's chances over two
  rounds against integrals over its failure times),
  `test_the_expected_numbers_are_task_value_s`,
  `test_a_round_on_a_day_the_pump_stands_is_in_its_own_month`,
  `test_present_values_are_task_value_s`,
  `test_no_rounds_and_no_warning_are_run_to_failure`,
  `test_three_bearings_are_one_three_times`,
  `test_a_pump_that_never_runs_is_still_inspected`, `test_refusals`.
- **Learned:**
  - The two counts vary together (a bearing just changed on a warning
    fails less in the weeks after), so what the store needs is its own
    number, not the sum of the other two's ranges: 0 to 3, not 0 to 4.
  - Two faults in UC-90's `task_value`, found by asking it the same
    questions: a forecast in which the pump never runs left the rounds'
    cost undiscounted and a warning already showing unfound, and with
    `escalation` above `discount` its precision was too small. Both are
    put right with this use case.
- **Left:** UC-90's (a warning time that varies, a chance that grows, a
  change that takes time, for ever); another task on the part in the same
  forecast. (One that replaces it is UC-105's, one that services it
  UC-106's, each on its own.)

### UC-105: "The seal is replaced at every 6-monthly service. How many will still fail in between, month by month, and what should I budget, with a range?"

- **Status:** built: `failures_by_period(Replaces(part), usage, period,
  task=)`, whose `policy` is `"block replacement"` and whose
  `expected_planned` are the task's own replacements. In model time,
  `NonRepairable.cost_distribution`, `cost_by_window` and
  `counts_by_window` take `replace_at=`, the replacements' times.
- **Who asks:** UC-50's planner, who keeps the service. The seals it uses
  are certain and booked; those that fail in between are not, and it is
  those the budget's range and the spares on the shelf are for.
- **What they know:** the pump of UC-32 from Monday 16 November 2026 for
  three years. Its seal fails at the second of two wear events (a run dry,
  a thermal shock) that come at random, 1 in 3,000 h, so its life is a
  Gamma's of shape 2, 6,000 h on average. A new one is fitted at the
  service on the first Monday of every January and July, for $600; the
  last was on 6 July, 1,520 running hours ago. One that fails is replaced
  then, at $4,800, and the next service replaces it all the same.
- **What they want back:** for each month, the seals the service takes,
  the failures expected, the chance of one and what the two cost, with
  ranges; and the same for the three years, with the chance of each
  number.
- **Today:** `task_value(service, Replaces(seal), usage)` gives each
  month's expected failures, and no range. `failures_by_period(seal,
  usage, every=2080, resets=False)` gives ranges, but for replacements
  evenly apart in running hours, which a service's dates are not (a
  holiday, a visit, a limit by use besides).
- **The answer, by hand.** The services are on 4 January and 5 July 2027,
  3 January and 3 July 2028, and 1 January and 2 July 2029: 560 h from the
  start, then 2,080 h apart, with 1,584 h after the last. Each starts a
  new seal, so the stretches between them are independent. In `u` hours
  from new there are `K` wear events, a Poisson count of mean `m = u /
  3000`, and every second one is a failure: `n` failures with chance
  `Pois(2n; m) + Pois(2n + 1; m)`, `m / 2 - (1 - exp(-2m)) / 4` expected.
  The seal in now has had one already with chance `q = (1520 / 3000) / (1
  + 1520 / 3000) = 0.33628`, and then its stretch expects `m / 2 - (1 -
  2q)(1 - exp(-2m)) / 4`.
  - *The three years:* 0.06783 + 5 × 0.15914 + 0.10096 = **0.96451**
    failures expected (2.00883 with no service). None with chance 0.93252
    × 0.84651^5 × 0.90119 = **36.53%**, one 38.46%, two 18.44%, three
    5.35%: **0 to 3** (90% of outcomes). With the services' six, 6 to 9
    seals. They cost 6 × $600 + 0.96451 × $4,800 = **$8,229.63** expected,
    from $3,600 to **$18,000**.
  - *By month:* the failures climb from one service to the next, then
    start again. 0.0203 in what is left of November, 0.0455 in December,
    then **0.0074** in January 2027 (16 h before the service of the 4th,
    320 h after it), 0.0145, 0.0258, 0.0320, 0.0357, **0.0418** in June,
    and 0.0093 in July. January costs $600 + 0.0074 × $4,800 =
    **$635.36**, and June $200.57.
- **How it is solved (numerical, model time):** the replacements are at
  known times, so a month's number of them is known, and between two the
  seal runs to failure from new. A month's failures are the sum of its
  stretches', independent: the maintenance README's UC-8 for block
  replacement, whose times need no longer be evenly apart.
- **Decisions (defaults):**
  - **The task says when, and `Replaces` what it does,** as in UC-104 and
    `task_value`.
  - **A replacement belongs to the month of its date**, as UC-104's
    rounds do: on a Sunday the pump stands, the last of a month, it is in
    that month's seals and cost, and the new seal starts the next.
  - Every date it is done takes a seal and costs one, two with no running
    between them too.
  - **The service's cost is in this forecast**, unlike a round's: it is
    the part's planned replacement, as in UC-50 (the task's `cost`, or the
    part's `planned_cost`; one price, refused where the two differ).
    `work_by_period` adds up the same money, and the notes say so.
  - The seals of the service are certain, so their range is their number
    (`planned_low` is `planned_high`).
  - With a `discount` a failure's cost is discounted from when it is
    expected to fall and a service's from when it is done (UC-50's), and
    the ranges are UC-84's. For ever is `task_value`'s (UC-88).
- **Checks** (`test_schedule_replaced_months.py`):
  `test_uc105_the_seals_between_the_services` (every month's numbers,
  ranges and cost, and the three years', against the closed form above;
  the chance of a failure by each month's end to 1e-12),
  `test_a_wearing_part_against_a_simulation` (Weibull lives, services
  unevenly apart, one at once and two together, written out a part at a
  time), `test_times_evenly_apart_are_every` (against `every=`, seeded
  simulations too), `test_the_expected_numbers_are_task_value_s`,
  `test_a_service_on_a_day_the_pump_stands_is_in_its_own_month`,
  `test_a_service_as_the_forecast_starts_is_a_new_part`,
  `test_a_pump_that_never_runs_still_takes_its_seals`,
  `test_present_values`, `test_a_fleet_s_seals`, `test_refusals`.
- **Learned:** what is done on dates needs its period said, whatever it is:
  UC-104's inspections and these replacements are one kind of thing (times
  on the part's clock, each with its period and what its date makes it
  worth: `maintenance._at_times`, `schedule._on_dates`), and block
  replacement evenly apart is one case of the other.
- **Left:** a replacement that takes time; a task that counts from the last
  replacement, a failure's too (age replacement, on a visit's dates).

### UC-106: "The gearbox is serviced every 3 months, and a service takes 40% off its age. How many failures will still come, month by month, and what should I budget, with a range?"

- **Status:** built: `failures_by_period(Services(plan, effect), usage,
  period, task=)`, whose `policy` is `"serviced"`. A plan it cannot work
  out it refuses, naming what does: `task_value`, which simulates the
  service. With it, `events_by_period` and `cost_by_window` simulate a
  diagram whose events or costs have no exact value, such as this
  gearbox's (they did on a duty plan that changes, and refused the same
  unit round the clock).
- **Who asks:** UC-67's planner, who keeps the service. It is on the
  calendar and its cost is certain; the failures it does not prevent are
  not, and it is those the budget's range is for.
- **What they know:** UC-67's gearbox: its life a Weibull's (8,760 h, 3),
  4,000 h old on 1 January 2027 and running round the clock; serviced on 1
  April, 1 July and 1 October, each leaving 60% of its age; a failure costs
  $12,000 and takes no time to put right, either by a new gearbox (UC-67's)
  or by a repair in place, which leaves it as old as it was.
- **What they want back:** each month's expected failures, their cost and
  the ranges, and the year's, with the chance of each number.
- **Today:** `task_value` simulates the failures by period, with no range
  and no chances. `events_by_period` refuses the gearbox round the clock,
  and on weekday shifts takes half a minute for the means of 1,000 runs,
  each month's good to about half of itself.
- **The answer, by hand.** The age at any time is known until a failure:
  6,160 h at the service on 1 April, which leaves 3,696; 5,880 on 1 July,
  which leaves 3,528; 5,736 on 1 October, which leaves 3,441.6; and 5,649.6
  as the year ends. The hazard run through from age `a` to age `b` is `(b /
  8760)^3 - (a / 8760)^3`: 0.25251, 0.22732, 0.21542 and 0.20761 in the four
  stretches, **0.90286** in all.
  - *Repaired in place:* the failures come at random at the hazard of the
    gearbox's age, which they do not change: a Poisson count of mean
    **0.90286** over the year (2.99537 with no service), none with chance
    40.54%, one 36.60%, two 16.52%, three 4.97%: **0 to 3** (90% of
    outcomes). They cost **$10,834.37** expected, up to $36,000. By month:
    0.0636, 0.0775 and 0.1114 to the first service, then 0.0530, 0.0763,
    0.0980; 0.0507, 0.0718, 0.0930; 0.0484, 0.0665, 0.0926.
  - *Replaced by a new gearbox:* none with the same 40.54%; after one, the
    new gearbox runs on from its own date, serviced with the rest. No
    closed form: written out as a chain, by the half-day the gearbox in
    service was put in (its steps' own error taken out by Richardson's
    step), it expects **0.66486** failures: one 52.60%, two 6.70%, three
    0.16%: **0 to 2**, **$7,978.38** expected, up to $24,000. By month:
    0.0616, 0.0701, 0.0921; 0.0409, 0.0564, 0.0683; 0.0342, 0.0479, 0.0602;
    0.0311, 0.0431, 0.0590. Drawn one gearbox at a time, 200,000 of them:
    0.6631 ± 0.0026.
- **How it is solved (model time):**
  - A gearbox put in at any time has a known age ever after, so the chance
    that it has not failed by a later one is `exp` of minus the hazard it
    has run through, over the stretches between the services.
  - *Repaired in place*, a month's failures are Poisson's, exact.
  - *Replaced*, the failures are UC-104's chain with no inspections in it:
    from each time a gearbox is put in, the chance it fails in each later
    cell of a grid cut at the services and the months' ends.
- **Decisions (defaults):**
  - **What a service does to the age is the simulation's rule**, UC-67's:
    Kijima II takes its factor of the whole age, Kijima I of the age gained
    since the last action, and a virtual age to restore to is that age,
    whatever it was. The gearbox in at the start has had no action since
    new.
  - With no effect stated, the failures are those of the gearbox left
    alone, as in UC-67; the answer says so.
  - **The services' cost is not in this forecast**: it is certain and the
    task's (`work_by_period`), as a round's is.
  - Two services with no running between them are two (Kijima II takes its
    factor twice), as in the simulation.
  - **A failure costs what the diagram charges for one**: the plan's repair
    price, and its spare where the failure takes a new gearbox. The plan's
    purchase price and salvage are no failure's, and the notes say so.
  - **What it does not work out it refuses**, naming `task_value`: a repair
    that takes time or restores the unit partly, a fitted condition, a price
    drawn afresh, a gearbox replaced after so many repairs or services, and
    whatever else the plan holds (a duty, a spares shelf, a retirement). So
    is Kijima I with repairs in place: the age gained counts from the last
    repair, whose time is not known.
- **Checks** (`test_schedule_serviced_months.py`):
  `test_uc106_the_gearbox_repaired_in_place` (every month against the hazard
  by hand, to 1e-12, and the counts Poisson's),
  `test_uc106_the_gearbox_replaced_when_it_fails` (none, one and two
  failures against their integrals over when each falls),
  `test_failures_at_random_do_not_care_what_a_service_does`,
  `test_a_service_as_good_as_new_is_a_replacement` (UC-105's),
  `test_a_service_of_no_effect_leaves_the_unit_alone`,
  `test_each_effect_against_a_simulation` (Kijima I and II, an age restored
  to and a service that does harm, on dates unevenly apart, the gearboxes
  written out one at a time),
  `test_the_diagram_s_simulation_agrees` (`task_value`'s),
  `test_the_runs_the_present_values_ranges_come_from`,
  `test_what_a_failure_costs`,
  `test_a_fitted_process_restores_by_its_own_factor`,
  `test_a_service_on_a_day_the_gearbox_stands`,
  `test_a_life_counted_in_starts`, `test_present_values`, `test_refusals`.
- **Learned:**
  - A repair in place makes the sum simpler than a new gearbox does: its
    failures do not change its age, so the services alone say what it is,
    and the count is Poisson's. A machine that is serviced is often put
    right where it stands when it fails, and its forecast is then exact.
  - Asking the diagram for the same months found faults in what it answers
    by simulation, each put right here: `cost_by_window` refused such a
    diagram, naming itself as the way out; a period's present value held the
    unit's purchase price, its salvage at every period's end and its own
    escalation; `task_value` ignored a plan's own escalation; costs that
    grow faster than the discount were refused; and a standby group's
    repairs were counted only as the group failed.
- **Left:** a service that takes time; several tasks on one unit in the same
  forecast (a service and an inspection); for ever. (What such a service is
  worth is UC-112. A failure rate that is worse only while the service is
  overdue is UC-111.)

### UC-111: "The gearbox's oil is changed every 3 months. What does it cost us to stretch that to 6, or to stop, and what is an oil change worth?"

- **Status:** built: `HazardRatio(ratio, overdue_after=, since=)`, an effect
  of `Services(plan, effect)`, in `failures_by_period` and in `task_value`,
  neither of which simulates it.
- **Who asks:** UC-67's planner, about a task that makes the gearbox no
  younger: an oil change, a greasing, a clean screen. It keeps the gearbox
  on the life it was found to have. The question comes with every interval
  someone wants to stretch.
- **What they know:** UC-67's gearbox: its life a Weibull's (8,760 h, 3),
  4,000 h old on 1 January 2027 and running round the clock. That life is of
  gearboxes on new oil each quarter, 92 days (2,208 h) at the most; on older
  oil one fails 2.5 times as often. The oil was changed on 1 January and a
  change costs $800. A failure costs $12,000 and takes no time to put right,
  by a new gearbox or by a repair in place.
- **What they want back:** the failures by month and in all, with a range,
  for a change every 3 months, every 6 and none; what the changes are worth;
  and the most one is worth paying for.
- **Today:** a `Condition` takes a life fitted with a serviced-or-overdue
  covariate, which few have, and only simulates its value. As a step it also
  starts the forecast overdue, and a new gearbox does not set it back.
- **The answer, by hand.** `H(x) = (x / 8760)^3` is the hazard run through
  by age `x`, and the year takes the gearbox from 4,000 h to 12,760 h:
  `H(12760) - H(4000)` = 3.09058 - 0.09521 = 2.99537. While it is overdue
  it runs through 1.5 times as much again.
  - *Repaired in place* the failures are a Poisson count.
    - Every 3 months (1 April, 1 July, 1 October) it is never overdue:
      **2.99537** failures, 0 to 6 (90% of outcomes), $35,944.45.
    - Every 6 (1 July) it is overdue from 3 April (2,208 h) to 1 July
      (4,344 h) and from 1 October (6,552 h) to the year's end, at ages
      6,208 to 8,344 h and 10,552 to 12,760 h: 1.5 × (0.50828 + 1.34278) =
      2.77659 more, **5.77196**, 2 to 10, $69,263.49.
    - With none it is overdue from 3 April on: 1.5 × (3.09058 - 0.35591) =
      4.10200 more, **7.09737**, 3 to 12, $85,168.44.
    - So the three quarterly changes save $49,223.98 for $2,400: they are
      worth **$46,823.98** ($44,603.94 at 7%), and one pays up to
      $16,407.99. The one half-yearly change saves $15,904.95.
  - *Replaced by a new gearbox*, which comes on new oil, there is no closed
    form. The renewal equation, solved on Gauss's points between the times
    it bends at, gives **1.14899**, **1.43508** and **1.49021** failures.
    None, one, two and three have the chances 5.00, 75.65, 18.80 and 0.54%
    every 3 months; 0.31, 57.49, 40.58 and 1.60% every 6; and 0.08, 53.16,
    44.44 and 2.30% with none.
    - The quarterly changes save $4,094.67, and are worth **$1,694.67**
      ($1,646.52 at 7%); one pays up to $1,364.89.
    - The half-yearly change saves $661.58: it is worth **-$138.42**, and
      does not pay.
- **How it is solved (model time):** UC-106's sums, with the hazard counted
  `ratio` times from `overdue_after` after a service to the next. The
  services' times say when that is for a gearbox put in at any time, so the
  hazard it has run through by any later one is known, as before: a Poisson
  count in place (exact), UC-104's chain where a failure renews the unit,
  its grid cut where the gearbox in service is overdue too. `task_value`
  works out one side with the task's services and one with none, and
  discounts both as UC-50's.
- **Decisions (defaults):**
  - **The life is taken to be that of units serviced in time.** On time, the
    forecast is UC-38's of the unit left alone; a service sooner than
    `overdue_after` is credited with nothing, and the notes say so.
  - `overdue_after` is in the life's own running time, any grace included.
  - A new unit comes serviced. A repair in place is no service.
  - **When the last service was** is the task's to say: its last reading on
    the life's meter, or its last date with the duty plan run back to it; a
    task never done, since the unit was new. A unit younger than that has
    had none since it was put in. Where the task says nothing the service is
    taken as just done, and the notes ask for it; `since=` states it.
  - A ratio of 1 is no effect: UC-67's accepted cost. Below 1, the service
    does harm.
  - **What it does not work out it refuses**, in both functions, saying what
    plan it takes: no simulation follows a hazard ratio.
- **As JSON:** `{"kind": "hazard_ratio", "ratio": 2.5, "overdue_after":
  2208.0}` (and `"since"`), in UC-67's `"task_value"` request. Its route is
  `"numerical"`, and no seed is drawn.
- **Checks** (`test_schedule_overdue_service.py`):
  `test_uc111_the_gearbox_repaired_in_place` (every month against the hazard
  by hand, to 1e-12), `test_uc111_the_gearbox_replaced_when_it_fails` (none,
  one and two failures against their integrals over when each falls),
  `test_never_serviced_is_a_life_of_its_own` (the same life stated whole, as
  UC-38's part), `test_a_service_done_in_time_leaves_the_life_as_it_is`,
  `test_a_constant_failure_rate`, `test_each_against_a_simulation`
  (gearboxes drawn one at a time, on dates unevenly apart, overdue at the
  start or not, and with a ratio below 1),
  `test_the_runs_the_present_values_ranges_come_from`,
  `test_a_life_that_ends`, `test_the_error_it_states` (within it of the
  renewal equation solved by hand), `test_when_the_last_service_was`,
  `test_a_clock_change_since_the_last_service`,
  `test_a_run_that_starts_as_the_service_is_done`,
  `test_a_service_kept_waiting_for_a_visit`,
  `test_a_life_counted_in_starts`, `test_a_life_in_days`,
  `test_uc111_what_the_oil_change_is_worth`,
  `test_uc111_worth_to_a_gearbox_replaced`, `test_present_values`,
  `test_an_effect_as_plain_data`, `test_asked_as_json`,
  `test_what_a_hazard_ratio_takes`, `test_refusals`.
- **Learned:** what a service is worth depends as much on what a failure
  does as on the service. The same oil saves twelve times as much on a
  gearbox repaired in place as on one replaced: the new one is young, so old
  oil brings its failure forward more than it adds one.
  - Running the duty plan back to a service at midnight showed that a
    forecast did not count the run that starts just as it ends: one that
    the same moment has on a longer forecast. It does now.
- **Left:** several tasks on one unit, each with a ratio of its own; the
  interval that costs least, for a ratio; a ratio that grows with how late
  the service is; a repair that takes time; for ever.

### UC-67: "The gearbox is serviced every 3 months, and the fit says a service takes off 40% of its age. What is the service worth at 7%?"

- **Status:** built: `task_value(task, Services(plan, effect=), usage,
  age=, discount=, period=, mc_samples=, seed=, confidence=)` returning
  a `TaskValue` whose `method` says `"exact"` or `"simulated"`.
- **Who asks:** UC-50's planner, about a task that neither replaces
  nor tests: a service (lubricate, adjust, clean, overhaul). Most of a
  plan's recurring tasks are services, and what a service does to the
  failure rate is not known from the task.
- **What they know:** the gearbox's plan (`UnitPlan`): its life
  (Weibull, scale 8,760 h, shape 3), each failure repaired as new in no
  time at 12,000; it runs around the clock (`UsageForecast.calendar`),
  4,000 h old on 1 January 2027; the service every 3 months from 1 April
  (`Recurrence.every(3, "months", "2027-04-01")`), 800 each; a year, to
  1 January 2028; 7% a year. What a service does, if they say: the fit
  of the gearbox's history (surpyval's `GeneralizedRenewal`) gives a
  Kijima II factor of 0.6 (a service leaves 60% of its virtual age).
- **What they want back:** the service's value against not doing it,
  by quarter and in all, and how sure that is.
- **Decisions (the owner's, 21 Nov 2026):**
  - **By default a service has no effect on the life**: it is an
    accepted cost. RePyability never invents a benefit. Its value is
    then minus the present value of its own cost, exactly, and the
    answer says the effect was taken as none.
  - A benefit is credited only through an effect the caller states:
    a **restoration factor** (`maintenance.Restoration`, Kijima I or
    II, the factor from 0 up: 0 is as new under Kijima II, 1 no effect,
    above 1 a service that does harm, UC-62), a virtual age to restore
    to, a fitted surpyval process, or a **fitted condition**
    (`Condition(life, fresh=, stale=, lasts=)`: a regression life fitted
    with a "serviced or overdue" covariate, at `fresh` for `lasts` after
    each service and at `stale` otherwise, as a covariate schedule on
    the diagram's clock, UC-41's `ScheduledLife`), or a **ramp**
    (`Condition(life, since_service=True, fresh=, rate=, since=)`: a
    covariate of the time since the last service, `fresh + rate × (t -
    s)`, set back at each service), or, since UC-111, a **hazard ratio**
    while the service is overdue. A ramp is surpyval's
    `CovariatePath` (`SinceService.path()`), and each life is drawn
    where surpyval's `Hf_tvc` along it reaches `-log(1 - u)`, with no
    steps. A ramp of slope 0 is the step it stays at.
- **The answer, by hand:** the services are on 1 April, 1 July and 1
  October, 2,160, 4,344 and 6,552 h from the start (the forecast is
  8,760 h). Their present value is 800 × (1.07^(-90/365.25) +
  1.07^(-181/365.25) + 1.07^(-273/365.25)) = 786.77 + 773.62 + 760.55 =
  **2,320.95** (2,400 undiscounted).
  - *No effect (the default):* the value is **-2,320.95** (-786.77,
    -773.62 and -760.55 in the second, third and fourth quarters, 0 in
    the first), exactly. A factor of 1 (Kijima I or II) leaves the
    gearbox as old as it was, which is the same statement: -2,320.95,
    exactly.
  - *As new (Kijima II, factor 0):* each service renews the gearbox,
    and a failure in between is renewed too, so the plan is UC-50's
    block replacement on the dates: from `NonRepairable.failures`, 0.271
    failures with the service against 1.149 without (renewal from 4,000
    h), 0.878 avoided, a value of **8,135.54** undiscounted (with
    5,652.28 against without 13,787.83) and **7,794.48** at 7% (within
    15.81, UC-50's bracket).
  - *Factor 0.6:* no closed form: the simulation's value lies between
    the two (checked: the value falls as the factor rises). UC-112 works it
    out.
- **How it is solved:** the service's dates come from `Task.due` and
  are laid on the diagram's clock (real time from the forecast's start,
  in the plan's unit), as UC-50's are. With no effect, the value is the
  task's cost at each instant, discounted through `repyability.value`,
  and nothing else is worked out: the unit's own costs are the same with
  and without the service and are left out of both sides. With an
  effect that UC-112 does not work out (at first, with any), the plan's
  one-node diagram (`UnitPlan.diagram`, on a
  `CalendarContext` giving the node its duty) runs twice from one seed:
  with the service as a task of no duration at the dated times
  (`BlockPolicy(times=, restoration=)`, or the covariate schedule its
  dates give) and without it. The node is named alike in both, so it
  draws the same random numbers in both (`compare_npv`'s common random
  numbers) and each run's difference comes from the service. Each run's
  history is priced with the plan's own prices by
  `_npv_runs.priced_chunk` (the money module's `Ledger`), by calendar
  period, discounted at the yearly rate per unit of the diagram's
  clock; the service's own cost is the exact one of the default, added
  to the with side. The value by period and in all is the mean
  difference, with a two-sided interval (90% by default) from the runs'
  spread.
- **As JSON:** `value_plan`'s `"task_value"` analysis takes the task
  (`Task.to_dict()`), the forecast (its start, end and duty plan), the
  effect as plain data (none, `{"kind": "restoration", ...}` or
  `{"kind": "condition", ...}`, `schedule._service.effect_to_dict`) and
  the unit's plan as the diagram, so a caller that records the choice of
  effect per failure mode (RCM's) can send it as it is stored. A
  restoration by a fitted process has no plain form: its Kijima model
  and factor are sent instead. `test_value_plan_services` checks each
  answer equals `task_value` called directly.
- **Decisions (defaults):**
  - A service takes no time, as UC-50's replacement and UC-54's test.
  - A service due at the forecast's start is done then: its effect is
    the start's (the gearbox's age taken as having had no action since
    new, so a Kijima factor `q` leaves `q × age`), and the next service
    counts from it.
  - The plan holds no preventive task of its own (it holds one at most,
    which the service would be); a plan that does is refused, saying to
    value the service on the plan without it.
  - 4,000 runs by default; a seed is drawn and kept when none is given.
    Since UC-112, giving either asks for the simulation.
  - What the engine does not follow is refused with its own reason: a
    covariate schedule with a duty, a standby group on a duty plan that
    changes. A virtual age on a duty plan that changes (weekday shifts)
    is counted in operating time, `age=` the operating age.
- **Checks** (`test_schedule_services.py`): the default against the hand
  numbers to the cent; factor 1 equal to the default exactly; as new
  (factor 0) against UC-50's `Replaces` values within four standard
  errors (bound fixed before the run); as new with minimal repairs
  from new against the overhaul's closed form, the failures with
  services every `T` being `H(T)` a stretch; seeded runs repeat; the
  interval narrows with more runs; the value falls as the factor rises
  (0, 0.6, 1.2); an exponential life gains nothing at any factor (the
  interval holds minus the task's cost); a fitted condition's value
  follows its covariate's effect; refusals.
- **Learned:** valuing a service needed no new engine: a dated task
  with a restoration was already a plan's task, and the runs' pricing
  already the money module's. The default of no effect is the honest
  one: it states that the service is a cost until someone says what it
  does.

### UC-112: "A service takes 40% off the gearbox's age. Should we have one every month, every 2, 3, 4 or 6? And if we repair the gearbox where it stands?"

- **Status:** built: `task_value(task, Services(plan, Restoration(...)),
  usage)` works the value out wherever UC-106 works out the failures. It
  simulates what that refuses, and whatever it is asked to
  (`mc_samples=` or `seed=`).
- **Who asks:** UC-67's planner, choosing how often. Each interval is one
  value to compare, and a simulated value has an error of its own.
- **What they know:** UC-106's gearbox: a Weibull's life (8,760 h, 3), 4,000
  h old on 1 January 2027, round the clock; a service leaves 60% of its age
  and costs $800; a failure costs $12,000 and takes no time to put right, by
  a new gearbox or by a repair in place; the year, plain and at 7%.
- **What they want back:** what a service every so many months is worth
  against none, and the most one is worth paying for.
- **Today:** 4,000 runs put the quarterly service between $3,042 and $3,460
  at 7%. A repaired gearbox that is 4,000 h old at the start is refused, as
  the simulation takes no such state.
- **The answer, by hand.** UC-106's sums for the failures, each interval's
  and with none: 2.99537 repaired in place, 1.14899 with a new gearbox. A
  service every 2 months falls on 1 March, 1 May, ... and 1 November, at ages
  that the ones before it say: 5,416 h, which leaves 3,249.6, and so on. The
  hazard run through is 0.53393, so the five save 2.46144 failures, $29,537.26
  for $4,000: **$25,537.26**. At 7% each moment's hazard is discounted from
  then.

  | Every | Services | Failures, a new gearbox | Worth | At 7% | Failures, repaired in place | Worth | At 7% |
  |---|---|---|---|---|---|---|---|
  | month | 11 | 0.18524 | $2,764.91 | $2,628.52 | 0.19570 | $24,796.07 | $23,569.29 |
  | 2 months | 5 | 0.45006 | **$4,387.14** | **$4,195.94** | 0.53393 | **$25,537.26** | **$24,287.35** |
  | 3 months | 3 | 0.66486 | $3,409.45 | $3,260.02 | 0.90286 | $22,710.08 | $21,581.50 |
  | 4 months | 2 | 0.81298 | $2,432.04 | $2,324.40 | 1.24822 | $19,365.75 | $18,388.89 |
  | 6 months | 1 | 0.98333 | $1,187.86 | $1,133.71 | 1.82676 | $13,223.39 | $12,540.05 |

  Every 2 months is best either way. Of the quarterly services one is worth
  up to $1,936.48 where a failure takes a new gearbox, and $8,370.03 where it
  is repaired in place.
- **How it is solved (model time):** as UC-111's: one side is UC-106's
  failures with the services at the task's times, the other with none, each
  cost discounted from when it falls. A Poisson count in place is exact; a
  new gearbox's is the chain's, its error in `precision`.
- **Decisions (defaults):**
  - **Worked out by default, simulated when asked.** `mc_samples=` and
    `seed=` are what the simulation takes, so giving either asks for it, and
    a call or a stored request that gave one answers as it did.
  - **Still simulated:** a fitted condition; repairs that take time, restore
    the unit partly or replace it in the end; a price drawn afresh; a service
    that replaces the unit every so many; Kijima I with repairs in place; a
    plan with a salvage, a retirement, an escalation or a duty of its own;
    more than 2,000 services.
  - A plan's purchase price is in neither side, as in the simulation.
- **As JSON:** UC-67's request. Its route is `"numerical"`, with no seed
  drawn, or `"simulated"`, with the seed kept.
- **Checks** (`test_schedule_service_worth.py`):
  `test_uc112_repaired_in_place` (each interval against its hazard by hand,
  and at 7% its integral), `test_uc112_a_new_gearbox` (against the chain by
  hand), `test_as_new_is_a_replacement` (UC-50's), `test_against_the_runs`
  (the two answers to one question: Kijima I and II, an age restored to, a
  service that does harm; from new and part-worn; round the clock, on shifts
  and at 12 hours a day; from the first day or later),
  `test_a_service_on_the_first_day` and `test_and_none_after_it` (closed
  forms), `test_what_is_still_simulated`,
  `test_a_plan_that_is_sold_at_the_end`,
  `test_more_services_than_are_worked_out`, `test_asking_for_runs`,
  `test_a_unit_dead_on_arrival`, `test_what_the_first_day_cannot_say`;
  `test_value_plan_services.py`, `test_restore_to.py`.
- **Learned:** two answers to one question check each other. The same 192
  cases worked out and simulated showed three faults in the simulation, each
  put right here:
  - On a duty of one share of the time, an age that a task restores the unit
    to was read on the calendar, not in the unit's own running time.
  - With a service on the forecast's first day, the next one took part of
    what the first had left under Kijima I, and an age to restore to was
    ignored for a unit new at the start.
  - A service due on the first day alone failed, asking for the times of a
    replacement.
- **Left:** a service that takes time; the interval that costs least, found
  for you; for ever.

### UC-40: "Replacing the part is cheap at the annual overhaul, the first Tuesday of November. Can the calendar policy use the real dates?"

- **Status:** built: `Opportunity.from_recurrence(name, cost, rule,
  start, end, unit=, usage=, at=, time_zone=)`.
- **Who asks:** UC-13's engineer, whose shuts are on dates, not periods.
- **The answer, by hand:** for a life in days, from 14 November 2026:
  **353, 724 and 1,088 days** (2 November 2027, 7 November 2028, 6
  November 2029: 353 days, then 371 across a leap year, then 364). For
  the weekday pump's ring, in operating hours from 16 November 2026: the
  overhaul at 00:00 on 2 November 2027 is at **4,016 h** (4,000 h to the
  end of October and Monday 1 November's 16 h). Shuts on Saturday and
  Sunday fall at one operating time (80 h, 160 h, ...) and are one
  opportunity each weekend.
- **How it is solved:** the rule's dates, at a clock time (midnight by
  default), become `usage.model_time` (operating time) or the real time
  since `start` (calendar time): the opportunity's `dates`. The policy
  maths is untouched; "the first Tuesday of November" has no fixed
  period, so it goes in as given times.
- **Checks:** `test_uc40_opportunity_in_calendar_days`,
  `test_uc40_opportunity_in_operating_hours`.

### UC-41: "Put our annual overhaul (the first Tuesday of November, 48 hours from 06:00) on the system's diagram."

- **Status:** built: `shutdown_spec(rule, start, end, duration=, unit=,
  at=, time_zone=, cost=, scope=, idle_ageing=)`, the spec
  `RepairableRBD(shutdowns={name: spec})` takes.
- **The answer, by hand:** with time 0 at 14 November 2026: **8,478,
  17,382 and 26,118 hours** (353, 724 and 1,088 days, each plus 6 h). In
  Sydney the first is the same 8,478 h: both ends are in daylight saving.
- **How it is solved:** as UC-40, on the diagram's clock (calendar
  time), as the shutdown's `"times"`.
- **Over a horizon:** `expected_events`, `expected_cost` and
  `expected_npv` (and so `events_by_period`) take shuts at given times
  where the blocks worked on in them are renewed; the simulations
  (`cost()`, `availability()`) take any. They end, so the long-run
  methods refuse such a diagram with a message that says so.
- **Checks:** `test_uc41_shutdown_spec_on_dates`,
  `test_uc41_a_diagram_takes_the_dated_shuts` (two shuts in two years,
  $40,000, simulated).

### UC-70: "At each quarterly stop we change a seal if it is older than 4,000 hours, otherwise we leave it. How many seals fail, and how many do we change, each month?"

- **Status:** built, from what is there: the stops are the site's
  shutdowns on their dates (`shutdown_spec` from a rule, UC-41), each
  seal's task is `"preventive": {"shutdown": name, "older_than": X,
  "cost": ...}`, and `events_by_period(rbd, usage, state=...)` gives the
  failures (`node_failures`) and the planned changes
  (`node_preventive`) by period, each seal from its own age. With
  `cost=True` it adds the cost by period and its range.
- **Who asks:** a planner forecasting spares and work for the year,
  counting the planned changes at the stops in the demand.
- **What they know:** the stops' rule (the first of each quarter, 12
  hours), the threshold, each seal's life and its age now.
- **The answer, by hand:** with an exponential life (rate `λ`, no
  ageing) a seal is older than `X` at a stop exactly when it has not
  failed, nor been changed, in the `X` before it: **`exp(-λX)`** at each
  stop more than `X` into the forecast, whatever its age now. At
  `λ = 1/3,000` an hour and `X = 1,500` h that is **0.6065** a stop; a
  seal changed is off line for the stop's 12 hours, so the quarter from
  1 April expects `λ (2,184 - 12 × 0.6065)` = **0.7256** failures. Six
  Weibull seals (scale 8,000 h, shape 2.5) at 0 to 7,500 h, `X = 4,000`
  h, over 2027: 3.74 failures and 7.20 changes (2.50 on 1 April, 1.65 on
  1 July, 3.05 on 1 October), $5,185 at $1,000 a failure and $200 a
  change; a plain simulation of the same diagram (4,000 runs) gives
  $5,210 ± 24.
- **How it is solved:** the diagram's numerical route for replacement
  at a shutdown once older than `older_than` (the units followed from
  one stop to the next on a grid, kept by age), from each node's state.
  The threshold is on the diagram's clock (calendar time), as the stops
  are; `"basis": "operating"` counts it in the block's running hours
  (UC-113).
- **Decisions (defaults):**
  - A stop at the forecast's start is now, not ahead: it changes
    nothing (the forecast starts from each seal's state then), as a
    task due at the start is not taken as done. Give a seal its age
    after that stop.
  - A seal changed at a stop takes the stop's length (no ageing then).
  - Seals of different ages are nodes of their own, each with its
    state; a series diagram of them gives each its own counts.
- **Checks:** `test_schedule_older_than.py`: the stops' times; the
  exponential closed form for the changes and the failures (to 2e-4,
  the grid's), from three ages; the six seals against a plain
  simulation (within four standard errors) and `expected_cost`.

### UC-113: "The pump runs weekday shifts. At each quarterly stop we change its seal if it has run more than 1,000 hours. How many seals do we change?"

- **Status:** built: `AtShutdown(name, older_than=X, basis="operating")` (a
  `"preventive"` spec's `"shutdown"`, `"older_than"` and `"basis"`).
- **Who asks:** UC-70's planner, whose pump has an hour meter. The stops are
  on dates; how old the seal is at one is what the meter says.
- **What they know:** the stops (the first Saturday of each quarter, four
  hours from 06:00, when the pump is off), the threshold in running hours, the
  pump's duty plan (Monday to Friday, 06:00 to 22:00), and the seal's life in
  running hours.
- **What they want back:** the changes and the failures by period, as for
  UC-70.
- **Today:** the threshold is read on the calendar for a pump that runs a
  fixed share of the time, and, saying nothing, in running hours for one on
  shifts; asking for running hours is refused.
- **The answer, by hand:** with a life of constant rate `λ` (no ageing) a
  seal has run `X` hours at a stop exactly when it has neither failed nor been
  changed in the pump's last `X` running hours. The pump runs 1,056 hours to
  the stop on Saturday 3 April 2027, 1,040 from there to 3 July and 1,040 more
  to 2 October, each more than 1,000, so a change at one stop does not hinder
  the next: **`exp(-λX)`** at each. At `λ = 1/3,000` a running hour that is
  0.71653, and **2.14959** changes in the year. Counted on the calendar, the
  last 1,000 hours before each stop hold 480 running hours: 0.85214 a stop,
  2.55643 in the year. Nothing is due at the stop on 2 January, 16 running
  hours in. The pump runs 4,176 hours in 2027 and fails 1.392 times, whatever
  is changed.
- **How it is solved:** the stops stay on the calendar; the basis says what
  the seal's age is counted in, as it does for a task's own times. On a duty
  of one share `d` the threshold is `X / d` on the calendar, so every method
  that takes UC-70's takes it. On a duty plan that changes the simulation
  compares the operating time since the seal was put in
  (`_event_loop._replaced_at`), and the exact methods refuse such a block, as
  they did.
- **Decisions (defaults):**
  - The calendar is the default on every duty, as for any task. On a plan that
    changes that is a change (it was running hours, against what UC-70 says):
    `basis="operating"` is what it did.
  - A seal that has run exactly `X` hours is changed: at 1,040, one put in at
    the last stop is.
  - A seal's age at the start (`NodeState(age=)`) is what it was for UC-64: on
    a plan that changes, in running hours. Counted on the calendar those hours
    stand for its calendar age, which nothing else gives, so a part-worn seal
    is best counted in running hours.
  - Only the age is counted in running hours. A task at a stop with no
    `older_than`, or a test there, has nothing to count so, and is refused as
    it was.
- **Checks:** `test_schedule_older_than.py`: the numbers above, simulated on
  shifts, by both counts; the same share worked out, against the closed form
  and the threshold written on the calendar; a seal that wears against its
  diagram in running hours, the stops at the hours the pump has run by them;
  exactly the hours between two stops; a seal part-worn at the start; saving,
  the levers and the refusals.

### UC-42: "The pump's life was fitted on two clocks, running hours and starts. What rate do I give it?"

- **Status:** built: `UsageForecast.life_at_usage(model, meter="starts",
  per="hours")`, which hands `rate(meter, per=per)` to the model's
  `at_usage` (surpyval's `EquivalenceModel`). The block that takes the life is
  separate work.
- **The answer, by hand:** on the weekday pump, one start a run of 16 h:
  **0.0625 starts an operating hour**. For a life of Weibull scale 2,000,
  shape 2 on the combined clock `T = hours + 10 starts`, the life in
  hours is that of `T / 1.625`: Weibull scale 1,230.8 h, shape 2, mean
  1,090.7 h.
- **Checks:** `test_uc42_rate_for_a_life_on_two_clocks` (a stand-in
  model); `test_uc42_with_surpyval_equivalence`, skipped before surpyval
  0.28 (run by hand against surpyval's `dev`: it passes).

### UC-64: "Our line has two pumps in parallel: one runs weekday shifts, the other around the clock. The first has its seal changed every 4,000 running hours, the second at a check on the first Monday of each quarter. What failures, services and costs come each month?"

- **Status:** built: `CalendarContext(usage, duty={node: forecast or
  share}, unit=)`, taken by `events_by_period`; a block's `"duty"`
  takes a share or a `DutySchedule` (`UsageForecast.schedule()`); a
  task on a rule is replaced at `CalendarContext.rule_times(rule, at)`
  (its `"replace_at"`).
- **Who asks:** UC-39's planner, whose pumps do not run alike: one on
  Monday to Friday 06:00 to 22:00 (80 h a week), one 24/7.
- **What they know:** one diagram (the two pumps, each life in operating
  hours, Weibull scale 3,000 h and shape 2, repairs of about 8 h); the
  shift pump's 4-hour seal change every 4,000 operating hours, the 24/7
  pump's at the check on the first Monday of each quarter (06:00); each
  pump's duty plan; the months of 2027.
- **The answer, by hand:** each pump runs its own clock `D(t)`, the
  operating hours from 1 January to `t`. The shift pump runs 4,176 h in
  2027 and reaches 4,000 h at the end of the shift on **Thursday 16
  December, 22:00** (`usage.moment(4000)`), so its one seal change falls
  in December (the plan's hours, whatever repairs the pump has: the
  service is on the plan). The 24/7 pump's seal
  is changed on **4 January, 5 April, 5 July and 4 October** at 06:00
  (the rule's dates). With repairs in no time, a pump is its operating-time
  process seen through `D`: its expected failures by `t` are `M(D(t))`,
  `M` the renewal count (with its block service) in operating time, from
  the one-node diagram with no duty; the simulation on the calendar
  agrees within its error (`test_a_unit_is_its_operating_process_seen_through_its_plan`).
- **How it is solved:** the engine always runs on calendar time. The
  analysis, not the plan, says each unit's duty: `CalendarContext.diagram`
  gives each node its plan as its `"duty"`. A plan of one share is the
  constant share it always was (the model rescaled, exact). A plan that
  changes is a life on the diagram's clock (`_duty.PlannedLife`): a unit
  put in at `t0` fails at `D⁻¹(D(t0) + L)`, `L` drawn from the model's own
  quantile function in operating hours, and a task counted in operating
  time falls when `D` reaches it (`_Preventive.clock`). Its reliability
  from new, `R(D(t))`, is the model's own `sf`; a unit put in later has
  another, so it is no renewal process, and the Python simulation counts
  it (the compiled engine hands it over). Where its repairs take no time
  and its task, if any, is counted in operating time and takes no time,
  every event falls at an operating time, so the exact methods take it
  as its operating-time curve seen through `D`
  (`_point_availability.TimeChangedCurve`, on the one-node diagram with
  no duty): its value at `t` is the curve's at `D(t)`, an event at
  operating time `y` falls at `D⁻¹(y)`, and the plan's times are breaks.
  `events_by_period` is then exact, each cost discounted from when it
  falls as on any diagram. Otherwise (repairs or tasks that take time, a
  task counted in calendar time, tests, a maintenance group) it counts
  each month's events in the simulations' histories and takes the cost's
  mean and range from the same runs. Both engines record each
  component's events there as the loop counts them, those that change
  no state included (a task in zero time, a test that finds the unit
  working, a test that finds a hidden failure, which is then a
  corrective action), so every task, test and corrective action is
  counted; a shut's starts are planned, so exact, and its hold is not a
  task.
- **Decisions (defaults):** a plan belongs to the analysis
  (`CalendarContext.duty`), not to the unit's plan; a task in operating
  time on a block with no duty counts the diagram's clock as its
  operating time (as a model without a calendar runs from 0); a plan
  holds its last share past its end (the calendar refuses a forecast
  that ends first); on a plan that changes, every age is in operating
  time: a state's (its age, virtual age and time since its last task,
  given at 0, the time before 0 counted as running), a virtual age (a
  Kijima repair or restoring task: the operating time since the last
  action), a stop's opportunity age, and tests counted in operating time
  (each falls when `D` reaches it; a failure is found by the first test
  at or after it). Replacement on condition judges the risk to the
  next inspection through the operating time to it, `1 - R(a + D(next)
  - D(now)) / R(a)`, `a` the operating age (by a measured level it is
  refused). A repair by a fitted process's own rule draws the
  process's next failure in operating time, given its state, and runs
  it on through `D`. A standby group's units age on `D` too: at its
  pace while operating, at the `dormancy_factor` of it while waiting (a
  warm spare ages at its share of the duty, a cold one not at all;
  standing ready while the line runs is what ages it), their repairs on
  the calendar. Both engines take such a unit (numba puts `D` and `D⁻¹`
  at every draw), but one that keeps a virtual age, which Python takes.
- **Checks:** `test_duty_plans.py`: a plan of one share is the duty share
  to the bit; the simulation against `M(D(t))` for run to failure, block
  and age replacement, and against the one-node diagram's own
  simulation at `D(end)` for each age kept in operating time (Kijima I
  and II, a restoring task, an age replacement with Kijima repairs,
  tests at an interval, an offset and partly covering, starts at an age,
  a virtual age, an age replacement's age, a block's and the tests'
  phases, a maintenance group's opportunity, and replacement on
  condition inspected in operating time, exact to 1e-12 too, and a
  repair by G1's, ARA's and ARI's own rules), a standby group (cold,
  warm with imperfect switching, two of three warm) never repaired
  against `StandbyModel`'s first failure by `D(end)`, within
  four standard errors; replacement on condition inspected on the
  calendar replaces nothing while the plan runs nothing; minimal repair against `H(D(t))`; the exact methods against `M(D(t))` (to 1e-12 of
  the one-node diagram's count), an exponential life against its closed
  form (failures `λD(t)`, a present value of `cλ∫e^{-rs}s(s)ds`, to
  1e-7), and `events_by_period` against `failures_by_period` through the
  same shifts (to 1e-6, the present values within the part's
  `npv_precision`); `test_history_events.py`: the histories' counts
  against the exact counts on a duty of one share (tasks in zero time,
  tests in zero time, taking time and missing), the counts on dates by
  hand (a zero-time task in calendar time, tests in operating time, a
  shut), and the quarter's counts on shifts against the one-node
  diagram at `D(end)`, within four standard errors; a usage task's dates equal the forecast's
  `moment`s; a rule's dates; saving; the refusals. A rule as a spec of
  its own (resolved by the calendar) is not built: the diagram must
  stand without a calendar, and a rule's dates need one.

### What is not built yet

What is left for 1.0 and after, each with why (rewritten with row 1.11,
December 2026; the use cases built then are UC-78, UC-10's runs that
don't go ahead (`lost="runs"`), UC-84, UC-87, UC-88, UC-89 and UC-90):

- ~~An on-condition inspection on dates~~: built (UC-90,
  `task_value` with `Inspects(part, pf_interval=,
  detection_probability=)`).
- ~~A test's, an inspection's or a service's value for ever~~: built
  (UC-121 to UC-123).
- ~~Discounted ranges of a system~~: built (UC-124).
- ~~A search for the best packages of a strategy~~: built (UC-120).
- ~~`failure_finding_window` with a test's coverage and duration~~:
  built (UC-125 of the maintenance README, and UC-126 for the long run).
- ~~Exact values on a duty plan that changes, with time taken~~
  (struck for 1.0; since built for repairs that take time and no task,
  from new, UC-251 of the maintenance README): a unit on such a plan
  whose tasks take time, or whose repairs do beside a task, whose task is
  counted in calendar time, which is tested, or which is in a maintenance
  group (`_duty.time_change_blocker`) is worked out
  by simulation (UC-64): the simulated results say so in their notes and
  routes, and the exact methods refuse it, naming why. One whose repairs
  and tasks take no time is exact. Replacement on condition by a
  measured level is built only if a use case asks; the compiled engine
  leaving a virtual age on it to Python is speed, after 1.0.

### UC-71: "The seal is changed at the check on the first Monday of each quarter. Can that sit in the pump's plan, so it goes wherever the plan goes?"

- **Status:** built: the task `OnRule(rule, at=)` (a `"preventive"`
  spec's `"rule"` and `"at"`), which `CalendarContext.diagram(edges,
  components)` puts at `rule_times(rule, at)` (its `"replace_at"`), and
  which a diagram built without a calendar refuses, saying so.
- **Who asks:** UC-64's planner, who keeps each pump's plan as one
  record (`UnitPlan.to_dict()`) and wants the quarterly check in it
  rather than worked into times for each forecast.
- **What they know:** the rule (the first Monday of every third month,
  from 1 January 2027), the clock time (06:00), the task's price, the
  forecast's calendar.
- **The answer, by hand:** in 2027 the dates are 4 January, 5 April, 5
  July and 4 October, so the task falls at 78, 2,262, 4,446 and 6,630 h
  on the diagram's clock; a memoryless seal (MTTF 2,000 h, repairs in no
  time, 100 a repair) costs `50 + 100 * 744 / 2000 = 87.2` in January,
  and 37.2 in February.
- **How it is solved:** the plan holds the rule, not the times: the
  times are the calendar's, so the same plan gives other dates on
  another calendar. `CalendarContext.diagram` replaces each rule task by
  the times within it, after which the task is block replacement at
  given times, exact over a horizon. A rule with no date in the calendar
  leaves no task.
- **Decisions (defaults):** a diagram (not only a plan) is built through
  the calendar, from its edges and components, since a built diagram
  cannot hold a task with no times; the basis is the calendar's.
- **Checks:** `test_on_rule.py`: the dates against the hand-worked ones;
  every exact value equal to the same diagram given the times; the
  saved plan reloaded; the refusals.

### UC-91: "Our annual overhaul covers the quarterly service due that month. Which visits happen, and when is the service next due?"

- **Status:** built: `Package(name, every=, tasks=, visit_cost=,
  downtime=, window=, resets=, last_done=, covers=)`, `PackageTask(name,
  cost=, duration=, every_nth=, first=, covers=)`, and
  `Strategy(packages).visits(start, end)` returning a `StrategyVisits`
  (its `stops`, `visits`, `totals`, `separate` and `next_due`).
- **Who asks:** a planner with several packages of work on one asset (a
  conveyor drive: a monthly inspection, a quarterly service, an annual
  overhaul), each with its own interval, who wants the visits that
  really happen when they meet: the overhaul does everything the service
  does, so a service due within a few weeks of it is not done
  separately.
- **What they know:** each package's rule, how far each visit may move
  (its window: so many days early, so many late), what each visit costs
  (the call-out) and takes (labour hours, hours out of use), its tasks,
  and which package covers which.
- **The answer, by hand:** in 2027 (1 January to 31 December):

  | Package | When | Window (early, late) | Each visit | Covers |
  |---|---|---|---|---|
  | Monthly inspection | the first Monday of every month (a pattern) | 3, 3 | call-out 150, one task 80 and 1 h, not out of use | |
  | Quarterly service | every 3 months from 15 Feb 2027 (an interval) | 30, 14 | call-out 400, one task 900 and 6 h, 4 h out of use | |
  | Annual overhaul | the first Tuesday of November (a pattern) | 0, 0 | call-out 2,500, one task 12,000 and 60 h, 48 h out of use | both others |

  - The overhaul is on **Tue 2 November 2027** (1 November is a Monday).
  - The quarterly service is due 15 Feb, 15 May and 15 Aug: nothing
    covers them, held. Due Mon 15 Nov, its window is 16 Oct to 29 Nov;
    the overhaul on 2 Nov is in it, so it is **covered on 2 Nov, 13 days
    early**.
  - The monthly inspection is due on the first Mondays: 4 Jan, 1 Feb, 1
    Mar, 5 Apr, 3 May, 7 Jun, 5 Jul, 2 Aug, 6 Sep, 4 Oct, 1 Nov and 6
    Dec. Due 1 Nov, its window is 29 Oct to 4 Nov, so it is **covered on
    2 Nov, 1 day late**; the rest are held.

  | 2027 | Each package on its own | The strategy |
  |---|---|---|
  | Stops | 12 + 4 + 1 = **17** | 11 + 3 + 1 = **15** |
  | Cost | 12 × 230 + 4 × 1,300 + 14,500 = **22,460** | 11 × 230 + 3 × 1,300 + 14,500 = **20,930** |
  | Labour | 12 + 24 + 60 = **96 h** | 11 + 18 + 60 = **89 h** |
  | Out of use | 16 + 48 = **64 h** | 12 + 48 = **60 h** |

  *When is the service next due?* Counted again from the visit that
  covered it (an interval's default): **2 Feb 2028**, then 2 May, 2 Aug
  and 2 Nov 2028; the 2028 overhaul is Tue 7 Nov, in 2 Nov's window (to
  16 Nov), so that one is covered too, 5 days late. Keeping its own dates
  (`resets=False`): 15 Feb, 15 May and 15 Aug 2028 held, and 15 Nov 2028
  covered on 7 Nov, 8 days early. The monthly inspection is a pattern,
  so it keeps its dates either way: next on 6 Dec.

  *Every third visit, from the second:* a task with `every_nth=3,
  first=2` is on visits 2, 5, 8, ...: on the monthly inspection, 1 Feb,
  3 May, 2 Aug and 1 Nov, the last covered, so done three times in 2027.
  Visits are numbered by due date, covered ones included, so the rhythm
  holds.

  *A task covering a task:* the overhaul's "Replace the belt" covers the
  inspection's "Check belt tension"; when both are at one stop, the
  check is left off.
- **How it is solved:** no probability: dates. Packages are worked out
  biggest first (a package after those that cover it); the links may
  not loop. Each package's due dates come from its own clock (the
  `Task` machinery: its rule, the second limit, `last_done`). For each
  due date `d`, with a window of `e` days early and `l` late: if a
  package that covers it is held in `[d - e, d + l]`, the visit is
  covered at the nearest such date (the earlier on a tie), not held, its
  tasks not done; otherwise it is held on `d`. Its clock then counts on:
  a resetting limit from the date the visit was held or covered, a
  keeping one to its own next date after `d`.
- **Decisions (each said in the result's notes):**
  - The clock by default is `Task.resets`': an interval (and a limit by
    use) counts again from the date the visit was held or covered; a
    pattern keeps its own dates. `resets=` overrides it.
  - A covered visit covers nothing itself: the overhaul covers the
    inspection only because it says so.
  - On a clock that counts again from each visit, none moves back to the
    date of the last: a weekly check with a window of 7 days, covered by
    the monthly service on the 1st, is held on the 8th, not covered on
    the 1st again. (One due again on the 1st itself, by use, is.) Beside
    a pattern that keeps its dates, such a clock counts from the latest
    date the package was done, also when the pattern's visit is covered
    at an earlier one.
  - Visit numbers count every due date, covered ones included, from 1 at
    the first due date of the forecast (an overdue one included); to
    continue a rhythm from earlier visits, give `first=` counted from
    there.
  - Visits on the same date are one stop: one call-out (the largest of
    the packages held there), and out of use for the longest of them
    (`downtime="longest"`, the default) or their sum
    (`downtime="sum"`).
  - A task covering another (`PackageTask(covers=)`) names tasks of the
    strategy by name; at a stop where both are, the covered one is left
    off (not done). A name that several packages have is refused, as
    taking every one of them silently left tasks undone: a `(package,
    task)` pair says whose. A task left off covers nothing itself, and
    those links may not loop either.
  - Windows are whole days; `(0, 0)` means the same day only.
  - A visit belongs to the period by the date it happens (held, or
    covered at): a visit due in the period but covered just after it is
    next period's, and one due just after it but covered within it is
    this period's.
  - An overdue first visit (its due date before `start`, after
    `last_done`) is held on `start`, as a `Task` is done, unless the
    links place it: its window then runs from `start` to `d + l`, or is
    `start` alone where that has passed. So the inspection due on 1
    December and still not done is covered by an overhaul held on
    `start`, and is not done beside it.
  - What was never given is not counted as 0: a stop's or total's cost,
    hours or downtime is None when none of its packages or tasks gave
    one, and the totals name what is missing (`no_visit_cost`,
    `no_cost`, `no_hours`, `no_downtime`).
  - `separate` is every package on its own: each due date held on its
    date, each its own stop, nothing covered or moved, and no task
    covering another.
- **Checks:** `test_schedule_packages.py`: the dates, stops and totals
  above, both clocks through 2028; with no links every package's dates
  are its own `Task`'s and `totals == separate`; the every-Nth rhythm
  with a covered visit; a task covering a task; one stop for two visits
  on a date (the largest call-out, the longest or summed downtime);
  missing costs named; `to_dict`/`from_dict` round trips; the refusals
  (names that repeat, a link to no package, a loop, a negative window).

  ```python
  from repyability.schedule import Package, PackageTask, Recurrence, Strategy

  monthly = Package(
      "Monthly inspection",
      every=Recurrence.monthly(weekday="Mon", nth=1),
      tasks=[PackageTask("Inspect", cost=80.0, duration=1.0)],
      visit_cost=150.0, downtime=0.0, window=(3, 3),
  )
  quarterly = Package(
      "Quarterly service",
      every=Recurrence.every(3, "months", "2027-02-15"),
      tasks=[PackageTask("Service", cost=900.0, duration=6.0)],
      visit_cost=400.0, downtime=4.0, window=(30, 14),
  )
  overhaul = Package(
      "Annual overhaul",
      every=Recurrence.yearly(month="November", weekday="Tue", nth=1),
      tasks=[PackageTask("Overhaul", cost=12_000.0, duration=60.0)],
      visit_cost=2_500.0, downtime=48.0,
      covers=["Quarterly service", "Monthly inspection"],
  )
  plan = Strategy([monthly, quarterly, overhaul]).visits("2027-01-01", "2027-12-31")
  plan.totals.stops, plan.totals.cost      # (15, 20930.0)
  plan.separate.stops, plan.separate.cost  # (17, 22460.0)
  plan.next_due["Quarterly service"]       # 2028-02-02
  ```

### UC-92: "The oil change needs the shutdown, and the lubrication round goes with the inspection when they fall close. When is each done, and how early?"

- **Status:** built: `Package(joins=, needs=)`, through
  `Strategy.visits`; a dated list of known stops is a `Package` with no
  tasks and `every=Recurrence.on([...])`.
- **Who asks:** UC-91's planner, with two more links between packages:
  a package that is only ever done at another's visits (a gearbox oil
  change that needs the plant shut), and one that moves to another's
  visit when they fall close, to save a call-out (a lubrication round
  that goes with the inspection), or to a stop that happens anyway (a
  production stop known in advance).
- **What they know:** UC-91's, and which package joins or needs which.
- **The answer, by hand:**
  - *Needs.* The plant shuts on the first Tuesday of February, May,
    August and November: 2 Feb, 4 May, 3 Aug and 2 Nov 2027; 1 Feb, 2
    May, 1 Aug and 7 Nov 2028. The gearbox oil change is every 6
    months, last done 10 March 2027, needs the shutdown, no window
    (`(0, 0)`), and counts again from when it is done (an interval). Due
    10 Sep 2027, the last shutdown on or before it (and after 10 March)
    is **3 Aug: done there, 38 days early**. Counted from 3 Aug, due 3
    Feb 2028: the last shutdown before it is **1 Feb 2028, 2 days
    early**. Counted from 1 Feb, due 1 Aug 2028: the shutdown is **that
    day**. Counted from 1 Aug, due 1 Feb 2029: the February 2029
    shutdown is on 6 Feb, after it, so with no late window it is done
    at the last one before, **7 Nov 2028, 86 days early**: four oil
    changes in the two years. A late window of 5 days would take it to
    6 Feb 2029 instead.
  - *Joins.* The monthly inspection is on the first Monday (4 Jan, 1
    Feb, 1 Mar, 5 Apr, 3 May, 7 Jun, 5 Jul, 2 Aug, 6 Sep, 4 Oct, 1 Nov,
    6 Dec 2027), window (3, 3). The lubrication round is every 5 weeks
    from Wed 13 January 2027, window (7, 7), and joins the inspection.
    Due 13 Jan (window 6 to 20 Jan), 17 Feb (10 to 24 Feb) and 24 Mar
    (17 to 31 Mar): no inspection in the window, held on the day. Due
    28 Apr (21 Apr to 5 May): **joins the inspection on 3 May, 5 days
    late**. Counted from 3 May, due 7 Jun: the inspection is that day,
    joined on it. Then due 12 Jul, joins 5 Jul (7 days early); 9 Aug,
    joins 2 Aug (7 early); 6 Sep, on the day; 11 Oct, joins 4 Oct (7
    early); 8 Nov, joins 1 Nov (7 early); 6 Dec, on the day. **11
    rounds, 8 of them at an inspection: 15 stops**, against 12 + 11 =
    23 each on its own (the round alone is due 13 Jan, 17 Feb, 24 Mar,
    28 Apr, 2 Jun, 7 Jul, 11 Aug, 15 Sep, 20 Oct, 24 Nov and 29 Dec).
  - *Known stops.* Production stops are booked for 17 March and 22
    September 2027: a package with no tasks, `every=Recurrence.on(...)`.
    A belt check every 6 months from 1 March, window (21, 21), joins
    them: due 1 Mar (8 Feb to 22 Mar), **joined on 17 Mar, 16 days
    late**; counted from 17 Mar, due 17 Sep (27 Aug to 8 Oct), **joined
    on 22 Sep, 5 days late**; next due 22 Mar 2028, after the last
    booked stop, so it will be held on its own unless more are booked.
- **How it is solved:** UC-91's resolution, with two more rules before
  and after covering. For each due date `d` with a window of `e` days
  early and `l` late: (1) a package that needs another is done at that
  package's last held visit on or before `d + l`, and after it was last
  done; if there is none, it is held on `d` and marked `"unplaced"`;
  (2) otherwise, covered as in UC-91; (3) otherwise, if a package it
  joins has a held visit in `[d - e, d + l]`, it moves to the nearest
  (the earlier on a tie) and is done there, at the same stop; (4)
  otherwise held on `d`. A package is worked out after those that
  cover it, that it joins and that it needs; these links may not loop.
- **Decisions (each said in the result's notes):**
  - A held visit, for every link, is one that is done: held on its
    date, joined to another's, or done at a needed package's visit. A
    covered visit is not held.
  - `needs` comes first and alone: a package that needs another is
    never covered or joined; it is done at a needed visit or marked
    `"unplaced"`. Needing several packages means any of them (the
    latest of their visits).
  - "Since it was last done" for `needs` is the package's last visit in
    the forecast, or `last_done` before it; with neither, any visit of
    the needed package from the period's start counts.
  - A package with no tasks is a stop and nothing more: what it costs
    and takes is its `visit_cost` and `downtime` (give 0 for a stop
    that happens anyway and costs the asset nothing more), and the stop
    is one call-out, the largest, as any.
  - The clock counts on from the date the visit was done (joined or
    done at the needed visit) for a resetting limit, and from `d` for a
    keeping one, as in UC-91. With `needs` and a keeping clock, the
    oil change above stays due on 10 March and 10 September and is done
    at 3 Aug 2027, 1 Feb 2028 and 1 Aug 2028: 38, 38 and 40 days
    early.
- **Checks:** `test_schedule_packages.py`: the needed dates above and
  their days early; the round joining the inspection, its stops and
  each on its own; the known stops; an unplaced visit; needs before
  covers; a loop through `joins` and `needs` refused.

### UC-93: "The service is every 250 running hours, or 6 months, whichever comes first; the overhaul is by the calendar. When do they meet?"

- **Status:** built: a `Package` with `every=Usage(250, "hours")` (and
  `also=` a second limit, whichever comes first), worked out through
  `Strategy.visits(start, end, usage=)` with a `UsageForecast`.
- **Who asks:** a planner whose service goes by running hours (as UC-10
  and UC-35's tasks do) while the overhaul goes by the calendar, so the
  two drift past each other.
- **What they know:** UC-91's, the duty (a forecast of the meter), and
  the reading when the service was last done.
- **The answer, by hand:** a pump runs 7 h every day (a rate, spread
  evenly over each day); its meter reads 0 at the start of 1 January
  2027, when it was last serviced. Day `n` of the year begins at `7 (n
  - 1)` hours.
  - *The service*, every 250 h, window (10, 10), restarts (a limit by
    use's default): 250 h falls on day 36, **5 Feb**; 500 h on day 72,
    **13 Mar**; 750 h on day 108, **18 Apr**; 1,000 h on day 143, **23
    May**; 1,250 h on day 179, **28 Jun**.
  - *The overhaul* every 6 months from 1 Jul 2027 covers the service.
    The 28 Jun service's window is 18 Jun to 8 Jul, so it is **covered
    on 1 Jul, 3 days late**. The meter reads 181 × 7 = **1,267 h** at
    the start of 1 Jul, when the visit is taken as done (`Task`'s rule:
    a visit on a later date than its due is done at that date's start).
  - *Next:* restarting, due at 1,267 + 250 = **1,517 h, day 217, 5
    Aug**; keeping its readings (`resets=False`), at **1,500 h, day 215,
    3 Aug**. Restarting, the services after are at 1,767, 2,017 and
    2,267 h (10 Sep, 16 Oct, 20 Nov), and the one at 2,517 h, due 26
    Dec, is covered by the overhaul of 1 Jan 2028, 6 days late: in 2028,
    not 2027.
  - From 1 January to 31 August: five held and one covered, against
    six on their own.
  - *The second limit:* every 250 h or 6 months, whichever comes first.
    At 7 h a day the hours always come first, and the result says that
    the 6-month limit set none of the dates. On a standby pump running
    1 h a day (250 h takes 250 days), the 6 months come first: due **1
    Jul 2027 (181 h)**, on the overhaul's day, so covered there; counted
    again from 1 Jul, due **1 Jan 2028** (431 h would be 7 Mar 2028),
    covered again, and so on: the two meet every time.
- **How it is solved:** UC-91 and UC-92's rules, unchanged: the
  package's clock is the `Task` machinery's, whose limit by use maps a
  reading to a moment through the usage forecast and back; the due
  date is the date of that moment. A resetting limit by use counts on
  from the reading when the visit was done (held on its date: at its
  moment, the due reading itself; held, covered, joined or done on
  another date: at that date's start), a keeping one from the due
  reading to the next multiple.
- **Decisions:**
  - A window in whole days stays on the calendar, for a limit by use too (one
    in operating hours is UC-194).
  - The reading is the forecast's at the moment the visit is taken as
    done, so a visit covered on a later day counts from that day's
    start: 1,267 h on 1 July, not the 1,250 h it fell due at.
  - With two limits, a limit that set none of the due dates in the
    period is named in the notes.
  - `usage=` should cover the period and its windows past the end; a
    clock by use stops where the forecast ends.
- **Checks:** `test_schedule_packages.py`: the dates and readings
  above, restarting and keeping; the five held and one covered to 31
  August against six; the standby pump's 6-month limit meeting the
  overhaul; the note on a limit that set nothing; a package by use with
  no `usage=` refused, saying what to give.

### UC-94: "What does the strategy cost, and how long is the asset out of use, against each package on its own, month by month?"

- **Status:** built: `StrategyVisits.packages` (each package's counts,
  days early and late, and longest gap) and
  `StrategyVisits.by_period(period, year_start=)` (the strategy's and
  each-on-its-own totals in each day, week, month, quarter or year),
  beside UC-91's `totals` and `separate`.
- **Who asks:** the planner of UC-91, putting the strategy in a budget
  and an outage plan, and asking what covering and joining cost in
  coverage: how long the asset goes between visits of each package.
- **What they know:** UC-91's packages.
- **The answer, by hand:** UC-91's conveyor drive in 2027, by month
  (cost, labour hours, hours out of use):

  | Month | The strategy | Each on its own |
  |---|---|---|
  | Jan, Mar, Apr, Jun, Jul, Sep, Oct, Dec | 1 stop: 230, 1 h, 0 h | the same |
  | Feb, May, Aug | 2 stops: 1,530, 7 h, 4 h | the same |
  | Nov | 1 stop: 14,500, 60 h, 48 h | 3 stops: 16,030, 67 h, 52 h |
  | The year | 15 stops: 20,930, 89 h, 60 h | 17 stops: 22,460, 96 h, 64 h |

  Each package, in 2027: the quarterly service is due 4 times, held 3
  and covered 1, at most 13 days early and 0 late; the longest gap
  between its attended dates (held, joined or covered) is 92 days (15
  May to 15 Aug). The monthly inspection: 12 due, 11 held, 1 covered,
  1 day late at most; longest gap 35 days. Through 2028 the quarterly
  service's longest gap, restarting, is **97 days** (2 Aug 2028 to the
  overhaul of 7 Nov 2028 that covers it; 92 from 2 Nov 2027 to 2 Feb
  2028); keeping its dates, **105 days** (2 Nov 2027 to 15 Feb 2028),
  against an interval of about 91: the price of keeping, in view.
- **How it is solved:** sums over the stops of each period (a stop in
  the period its date falls in), the periods cut to the dates asked,
  as `work_by_period`'s; each package's counts and gaps from its
  visits.
- **Decisions:**
  - A gap is between consecutive attended dates of the package in the
    period, `last_done` counting as one when given; a covered visit is
    attended (the work that covers it is done then). None with fewer
    than two dates.
  - `held` counts visits held on their own date; `joined`, `needs` and
    `unplaced` the others done; the days early and late are the most
    of any visit.
  - Each period's totals follow UC-91's rule for what was not given:
    None only where the period has stops and none gave the value; 0 in
    a period with no stops.
- **Checks:** `test_schedule_packages.py`: the months above; the
  periods add up to the whole for every value, strategy and each on its
  own, on random strategies; financial years (`year_start=7`); each
  package's counts and gaps, both clocks.

### UC-120: "We grease the conveyor at least every 6 weeks, check its belt at least every 2 months and change its oil at least every quarter, and each visit costs a $400 call-out. Which should we do together, and how often?"

- **Status:** built: `best_packages(tasks, packages, start, end,
  usage=None, fixed=, least=, downtime_limit=, together=, apart=, most=,
  downtime=, tries=)`, which returns a `BestPackages`; a
  `TaskChoice(task, packages=, window=, needs=, does=, age=, unit=,
  failure_downtime=)` for what is known of a task; and the hours out of
  use of a task itself, `PackageTask(downtime=)`.
- **Who asks:** UC-91's planner, one step earlier: there is a list of
  tasks from a maintenance review, each with how often it has to be done,
  and no packages yet. The same planner asks it with a shorter outage in
  mind (the least hours out of use, or no more than so many), and for a
  task whose interval was never settled, where the life it acts on is
  known.
- **What they know:** each task's cost and hours, how often it is wanted
  (so which of the rounds it may go in), how far it may move, whether it
  waits for the shutdown, and which tasks go together or never at once;
  the rounds they would run, with what a visit costs and takes.
- **What they want back:** which round each task goes in; the strategy, to
  keep; what it costs and how long it takes; and whether another could be
  better.
- **The answer, by hand:** in 2027, all from Monday 4 January, there are 9
  visits 6 weeks apart (4 Jan, 15 Feb, 29 Mar, 10 May, 21 Jun, 2 Aug, 13
  Sep, 25 Oct, 6 Dec), 6 two months apart (the 4th of Jan, Mar, May, Jul,
  Sep and Nov) and 4 a quarter apart (the 4th of Jan, Apr, Jul and Oct).
  They meet on 4 January, and the last two on 4 July. Greasing costs $60
  and goes in the 6-weekly round; the belt check costs $90 and may go in
  that or the 2-monthly; the oil change costs $250 and may go in any:

  | The belt | The oil | Stops | Cost |
  |---|---|---|---|
  | 6-weekly | 6-weekly | 9 | 9 x (400 + 60 + 90 + 250) = $7,200 |
  | 6-weekly | 2-monthly | 14 | 9 x 550 + 6 x 250 + 5 x 400 = $8,450 |
  | 6-weekly | quarterly | 12 | 9 x 550 + 4 x 250 + 3 x 400 = **$7,150** |
  | 2-monthly | 6-weekly | 14 | 9 x 710 + 6 x 90 + 5 x 400 = $8,930 |
  | 2-monthly | 2-monthly | 14 | 9 x 460 + 6 x 340 + 5 x 400 = $8,180 |
  | 2-monthly | quarterly | 16 | 9 x 460 + 6 x 90 + 4 x 250 + 7 x 400 = $8,480 |

  With two weeks either way to join the greasing, the oil is changed on 4
  January, 29 March, 21 June, 13 September and 6 December: 5 changes at no
  visit of their own, 9 x 550 + 5 x 250 = **$6,200**.
  - *An interval that was never settled.* A gearbox repaired where it
    stands, at $3,600, fails `(t / 360)^2` times in the `t` days after an
    oil change ($100). Over 360 days, `n` changes evenly spaced leave `1 /
    (n + 1)` failures. On $300 visits of their own they cost `400 n + 3600
    / (n + 1)`: $2,200, **$2,000**, $2,100 and $2,600 for 1, 2, 3 and 5,
    so every 120 days. Where a greasing round goes out every 60 days
    already, the oil done with it adds 5 x 100 + 600 = **$1,100**, and
    every 120 days (at two of its stops) 2 x 100 + 1,200 = $1,400: every
    60 days, then. What is best alone is not what is best together.
- **How it is solved:** a strategy is each task in one of the packages
  offered. `Strategy.visits`' rules price it (its stops, their costs and
  their hours), and `task_value` what the failures cost that a task leaves
  on the dates it is done: neither is written a second time. No visit's
  date depends on the tasks, only on which packages are held. So with the
  same packages held, a task adds to the costs what it adds to its own
  package alone, wherever the others are, and the least the packages can
  come to is their bare visits and each task where it adds the least.
  - *A small problem* (no more strategies than `tries=`, 2,000): each is
    priced.
  - *A bigger one*: the sets of packages in the order of that least, until
    it is more than the best strategy found; in each, the tasks one at a
    time where the strategy is then the best, then one moved, or two
    changing places, while that improves it. The least of the first set is
    the `bound` that none can beat, and a strategy that comes to it is
    `proven`. By cost alone, with no limit, no tasks kept apart and no
    package that joins another, the first set's always does.
- **Decisions (defaults):**
  - *The packages are offered, not made up*: when a round may start and
    how often it may go out are the site's to say. A rule that suits no
    task is not held, and links to it fall away.
  - *A task goes in one package.* `together` puts tasks in one, `apart`
    keeps them from ever being done at one stop (two packages that meet
    count), `most` limits the packages held.
  - *`fixed` packages are held whatever is chosen*, with their own tasks;
    only they may be needed or cover (what covers an offered visit does
    the work of whatever tasks end up in it). A task that needs one goes
    in it, or in an offered package that needs it.
  - *A covered date is a date done*: the failures are worked out as if the
    task had been.
  - *What it costs* is the period's, undiscounted, as a strategy's visits
    are; the part starts at the age given. The least is by cost, or by the
    hours out of use at the stops and at the failures
    (`failure_downtime=`); of two as good, the better by the other.
  - *What the search adds up has to be given*: a price or hours left out
    are refused, naming the task or the package (0.0 if none). A service
    whose failures `task_value` simulates is refused: two strategies could
    not be told apart by their noise.
- **Checks:** `test_schedule_package_search.py`: the numbers above, by both
  searches; random assets (two or three packages that move and join, tasks
  that service, test or only cost, with limits, tasks tied and kept apart)
  against every strategy there is, each walked a day at a time by the
  guide's words (`accuracy/by_day.py`): the best in full, and by sets never
  below the bound nor called the best when it is not; covered visits,
  shutdowns, refusals. The accuracy standard's `packages_of_tasks` and
  `a_year_of_packages`.
- **Learned / left:** where the hours are the longest task's, the bound is
  loose: the search by sets may find the best and not be able to say so.
  Of 97 random assets like those above, searched by sets with only one
  strategy allowed (`tries=1`), 80 came to the best (70 of them proven), 6
  to one that was not, each within its bound, and 11 found none that kept
  to a limit where there was one. Not built: intervals searched for between
  those offered (`optimal_layered_visits` has two layers in model time),
  and work levelled between stops.

### UC-95: "Do these intervals nest? How often do the monthly and the 4-weekly visits meet, and what is the nearest miss?"

- **Status:** built: `Strategy.alignment(start, end, usage=None)`
  returning an `Alignment`, a `PairAlignment` for each pair of packages.
- **Who asks:** a planner choosing intervals and windows before linking
  packages: intervals that are multiples on one anchor (1, 3 and 12
  months) meet exactly; others (4 weeks and a month; 250 hours and a
  year) drift, and meet only within a window.
- **What they know:** the packages, each on its own clock.
- **The answer, by hand:** in 2027, a visit on the 1st of every month
  and one every 4 weeks from Fri 1 January 2027 (1 and 29 Jan, 26 Feb,
  26 Mar, 23 Apr, 21 May, 18 Jun, 16 Jul, 13 Aug, 10 Sep, 8 Oct, 5 Nov,
  3 Dec and 31 Dec: 14 visits), the 4-weekly with a window of (3, 3).
  The monthly has fewer visits (12), so it is the longer; from each of
  its dates to the nearest 4-weekly date: 1 Jan 0; 1 Feb −3 (29 Jan);
  1 Mar −3; 1 Apr −6; 1 May −8; 1 Jun −11; 1 Jul −13; 1 Aug +12 (13
  Aug); 1 Sep +9; 1 Oct +7; 1 Nov +4; 1 Dec +2. They meet **on the same
  day once** (1 Jan), **within the 4-weekly's window 4 times** (1 Jan, 1
  Feb, 1 Mar, 1 Dec), and the **nearest miss is 2 days** (1 Dec against
  3 Dec).
  - *Nesting:* a monthly and a quarterly on the 1st from 1 January meet
    on all 4 of the quarterly's dates.
  - *UC-91's near miss:* a quarterly service from 15 January and the
    overhaul on 2 November: the overhaul's one date meets none of the
    service's; the nearest is 15 October, **18 days** before, outside
    the service's window of 30 days early and 14 late (it would have
    to be 4 days later).
- **How it is solved:** each package's own due dates (every due date
  held on its date, as `separate`), and for each pair, each of the
  longer one's dates against the nearest of the shorter one's (the
  earlier on a tie).
- **Decisions:**
  - The longer of a pair is the one with fewer visits in the period
    (the first listed on a tie); its dates are counted, and the
    shorter's window says whether it could move to meet them: a date
    `t` is within it when `d - early <= t <= d + late` for a due date
    `d` of the shorter.
  - `offsets` are the shorter's nearest due date less each of the
    longer's dates, in days (negative when the shorter's is earlier);
    the nearest miss is the smallest that is not 0, None when every
    date meets.
  - The shorter's dates run past the period's end by a year (from its
    start), so a date near the end finds its nearest; none are known
    before the start.
  - The links are not applied: alignment is a check of the clocks,
    before any covering or joining moves them.
- **Checks:** `test_schedule_packages.py`: the offsets, meetings and
  nearest miss above; nesting; UC-91's near miss of 18 days; a pair
  with no dates; on random rules, the offsets against a search of every
  date.

### UC-190: "The engine's first overhaul is at 5,000 hours, then one every 1,000, four in all. The new crane is inspected on 10 March, then on the first Monday of each month. When is each due?"

- **Status:** built: `first_due=` on `Task` and `Package` (a date, or a
  meter reading), `count=` on `Recurrence` and `Usage`, and `until=` on
  `Usage` (a `Recurrence` had it, UC-108).
- **Who asks:** a planner setting up work whose first time does not follow
  from its rule: a maker's schedule that starts late, a commissioning visit on
  a date already agreed, a campaign of so many visits.
- **What they know:** the date or the reading of the first one, the rule after
  it, and how it ends. `Usage(1000, first=5000)` (UC-103) says the first case
  for one limit alone; it says nothing of a first *date* on a limit by use, of
  a first reading on a calendar's rule, or of a second limit that must wait
  for the first visit too.
- **The answer, by hand:**
  - *The engine* runs 20 h a day, spread evenly, and reads 4,010 h as 2027
    starts. 5,000 h is 990 h on, 49.5 days: **19 February**, at noon. Then
    1,000 h is 50 days: **10 April, 30 May** and **19 July**, and no more, as
    that is four.
  - *The crane*: **10 March**, then the pattern's own dates after it: **5
    April, 3 May, 7 June**.
  - *A first date, then hours:* the engine's oil, first on 1 February (4,010 +
    31 × 20 = 4,630 h at the start of the day), then every 500 h: 25 days on
    each, **1 February, 26 February, 23 March**.
  - *A period that starts after the first visit:* every 4 weeks, the first on
    15 December 2026, asked from 1 January 2027: 12 January (visit 2), 9
    February (visit 3). What was due before the period is taken as done when
    it fell due, as a rule's own dates are (`last_done=` says otherwise).
- **How it is solved:** the clock's first due point is the one given, whatever
  its limits say, and an interval counts from it; a pattern goes on with its
  own dates after it.
- **Decisions:**
  - It is for work not done yet: once `last_done=` or a `last_done_reading=`
    above 0 is given, the rule counts from that (as `Usage(first=)`).
  - A first *date* before the period follows the calendar's convention (the
    dates before the period are taken as done, and a package's visits are
    numbered from the first); a first *reading* passed by the period's start
    follows the meter's (never done, so overdue), as `Usage(first=)` does.
  - `count=` counts the dates the rule gives, from its anchor: one out of
    season or excluded is none. On an interval, the first visit is the first
    of them, and one that counts again from when the work is done counts the
    times it has fallen due. A pattern counts its own dates alone.
  - A rule ends one way: `until=` or `count=`.
- **Checks:** `test_schedule_first_and_last.py`: the dates above; random rules
  with a first date, a count and an end, walked a day at a time.

### UC-191: "The filter is changed at 500 hours or 6 months, whichever comes last."

- **Status:** built: `which="last"` on `Task` and `Package` (`"first"`, the
  default, is what `also=` always was).
- **Who asks:** a planner whose maker says both must have passed: a part that
  is worn neither by a month's standing nor by a week's hard running.
- **What they know:** both limits, and when it was last done.
- **The answer, by hand:** last changed on 1 January 2027 at 0 h. At 2 h a day
  500 h is 250 days: 8 September, after the 6 months (1 July): due **8
  September 2027**. At 5 h a day 500 h is 100 days, 11 April: due **1 July**,
  at 905 h; then, 1,405 h (9 October) coming before 1 January, **1 January
  2028**.
- **How it is solved:** the task falls due at the latest of its limits' due
  points, and not at all while one of them has none (one that has ended, or
  one the forecast does not reach). Once it is done, each counts on as it does
  under `"first"`.
- **Checks:** `test_schedule_first_and_last.py`, and the walked tasks of
  `test_schedule_walked.py`, which take either.

### UC-192: "The meters are read on the 15th. If that is a weekend or a holiday, on the nearest working day."

- **Status:** built: `moved="nearest"` on a `Recurrence`.
- **Who asks:** UC-99's planner, whose work may go either way.
- **The answer, by hand:** in 2027, 15 May is a Saturday: **Friday 14 May**. 15
  August is a Sunday: **Monday 16 August**. With Friday 14 May a holiday,
  Saturday 15 May is two days from Thursday 13 and two from Monday 17: the
  tie goes to the day before, **Thursday 13 May**.
- **How it is solved:** the nearest day not excluded on each side, and the
  nearer of the two. The dates never go backwards: of two dates in one run of
  excluded days, the earlier is no further from the run's start.
- **Checks:** `test_schedule_recurrence.py`'s random rules against a search
  of every day, and the dates above.

### UC-193: "The grease is due every 100 hours, 10 early to 30 late, and doing it early should not cost us hours. The yearly inspection is the law's: late or not, it is due on 1 June."

- **Status:** built: `tolerance=` on `Task` (and `window=` on `Package`)
  takes whole days, an amount of use (`Usage(30, "hours")`) or a share of the
  interval (`"10%"`), early and late given apart, and each limit's own;
  `resets="window"` and `resets="due"`; `last_due=` and `last_due_reading=`.
- **Who asks:** a planner whose work is allowed a window: a maker's hours, an
  operator's approved programme, an inspection required by law.
- **What they know:** the interval, the window, when it was last done and when
  it had been due then.
- **The answer, by hand.** Every 100 h, 10 h early to 30 h late, due at 100 h.
  Inside its window the next counts from where it was due, and outside it from
  where it was done:

  | Done at | In its window (90 to 130 h)? | `resets="window"` | `resets="due"` |
  |---|---|---|---|
  | 80 h | too early | 80 + 100 = **180** | **180** |
  | 95 h | yes | 100 + 100 = **200** | **200** |
  | 130 h | yes, just | **200** | **200** |
  | 135 h | too late | 135 + 100 = **235** | 100 + 100 = **200** |

  *The yearly inspection*, due 1 June 2027, 30 days early to none late, by law
  (`"due"`): done 15 May (17 days early), next **1 June 2028**; done 1 July,
  next **1 June 2028** too; done 1 March, 92 days early and so too early, next
  **1 March 2028**.

  *A share* is worked out and rounded down to a whole unit: 10% of 500 h is
  **50 h**; 15% of 250 h is 37.5, so **37 h**; 10% of the six months to 1 July
  2027 (181 days) is **18 days**.

  *Two limits*, 250 h or 6 months, due by the hours at 1,250 h, with windows of
  25 h and 14 days, done at 1,240 h on 1 June: the hours were in their window,
  so they are next due at 1,500; the months were due on 1 July, 30 days on, so
  they count from the day: 1 December.
- **How it is solved:** each limit has the due point it was coming to, and its
  own window. When the work is done, a limit whose window holds it goes on to
  its next point as one that keeps its dates does; any other counts again.
  Under `"due"` a limit done late keeps its points too: the first of them
  after the work was done. A window by use is read on the meter, one by the
  calendar in whole days.
- **Decisions:**
  - One value is either side; a pair is early and late. A plain number of days
    in `tolerance=` was the days late alone, and still gives what it did: a
    forecast does nothing early.
  - An amount of use is of the meter its limit goes by, and is refused for
    any other limit: give each its own, `{"every": Usage(25, "hours"),
    "also": 14}`, by the names the results use.
  - A share of a calendar interval is of the days in the interval that ends on
    the due date. Given dates, given readings and working days have none, and
    are refused.
  - The last time has to be judged as well, so with `resets="window"` or
    `"due"` a task that has been done says what it was due at then
    (`last_due=` for a calendar's limit, `last_due_reading=` for a meter's):
    refused without, as counting from when it was done would be a guess. A
    limit whose own is not given counts from when the work was done.
- **Checks:** `test_schedule_windows.py`: the table and the dates above; the
  walked tasks and packages, windows and all.

### UC-194: "The 250-hour check is due at 1,950 hours, 60 either side. The 1,000-hour service at 2,010 does the same work. Does it count?"

- **Status:** built: `Package(window=Usage(60, "hours"))`.
- **Who asks:** UC-91's planner, with packages that go by one meter, where a
  window in days is too wide in a busy week and too narrow in a quiet one.
- **The answer, by hand:** 1,950 + 60 = 2,010: the service at 2,010 h covers
  it. Counting again from there, the check is next due at **2,260 h**; keeping
  its own (`resets=False`), at **2,200 h**; and as it was in its window,
  `resets="window"` gives 2,200 too. The service at 2,040 h is 90 h on, and
  **does not cover it**: the check is held at 1,950 h.
- **How it is solved:** UC-91's rules, with the visits of the covering (or
  joined, or needed) package read on the check's own meter when each is done:
  a service by use, at its reading; a visit by the calendar, at the start of
  its day. What follows counts from that reading, exactly.
- **Checks:** `test_schedule_windows.py`; walked packages, by day and by
  reading.

### UC-195: "Never more than 600 hours or 13 months since the last one."

- **Status:** built: `limit=` on `Task` and `Package`: days, `(13, "months")`,
  an amount of use, or a list of them.
- **Who asks:** a planner with an interval to plan by and a limit that may not
  be passed: a warranty, a regulator, a lubricant's life.
- **The answer, by hand:** every 500 h, limit 600 h, last done at 1,000 h: due
  at 1,500. Waiting for a shutdown that comes at 1,590 h it is **late, not past
  its limit**; at 1,620 h it is **past it** (620 h since the last). With an
  overhaul at 1,620 h that would cover it in a window of 150 h, the limit comes
  first: it is **held at 1,500 h**, not covered.
- **How it is solved:** each time it is done, what has passed since the time
  before is compared with the limit, in dates or on the meter. Where several
  rules meet, they apply in this order: its limit, a shutdown it needs, a visit
  that covers it, one it joins, its own date, and the move off an excluded day
  (which is the rule's own, so a visit placed at a stop goes there whatever the
  day).
- **Decisions:** the limit never brings a visit forward, as no one asked for
  that: it stops a link from carrying one past it, and reports one that is
  (`past_limit`), which `on_time` and `late` do not. One that is past it when
  the period starts is done at the start, not left for a stop later in its
  window. Work never done has no last time, and so no limit, but where its last
  reading is given as 0.
- **Checks:** `test_schedule_windows.py`; the walked packages.

### UC-196: "June's inspection is put off to 10 July, we are leaving out the September round, and the engine came back from overhaul at 10,400 hours. What is due when now?"

- **Status:** built: `deferred=`, `skipped=` and `restarted=` on
  `Task.due(...)` and `Strategy.visits(...)`; `changes` in their results.
- **Who asks:** a planner whose plan has met the site: some visits were moved,
  some left out, and one machine started its rhythm again.
- **What they know:** which visit (by the date, or the reading, it was due
  at) and where it went; for a restart, the date or the reading it counts from
  and which visit of its rhythm comes next.
- **The answer, by hand:**
  - *Restarted on its rhythm:* a service every 500 h runs A, B, A, C: A on
    every 2nd visit from the 1st, B on every 4th from the 2nd, C on every 4th
    from the 4th. Restarted at 10,400 h at step 1: **A at 10,900 h, B at
    11,400, A at 11,900, C at 12,400**.
  - *Restarted on a date:* a six-monthly inspection due 23 June 2027,
    restarted 1 April 2027: next **1 October 2027**.
  - *Put off:* a monthly check on the 1st, window 5 days either side, is
    covered by the quarterly service of 1 June. Put the service off to 4 June
    and the check is still covered, on 4 June, 3 days late. Put it off to 10
    June, past the check's window: the check is **held on 1 June**, and the
    service on 10 June.
  - *Left out:* every 30 days from 1 June, the visit of 1 July skipped: 1
    June, **31 July**. It keeps its number, so the visit of 31 July is the
    third.
- **How it is solved:** the clock is told of each as it comes to it. A visit
  put off is done on its new date, and what follows counts from that by its own
  rule (`resets=`). One left out is not done: the limits that were due go on to
  their next points, and `limit=` still counts from the time before. A restart
  is applied at the first due point on or after it (or at once, where it is
  before the period): the limits count from it, and the next visit has the
  number given. The packages are then worked out as always, so a visit that no
  longer covers another uncovers it.
- **Decisions:**
  - They are arguments of the question, not of the package: what has happened
    is the caller's record. Each is plain data: `{"Service": {"2027-06-01":
    "2027-06-10"}}`, `{"Service": ["2027-09-01"]}`, `{"Service": ("2027-04-01",
    1)}`; a visit due by use may be named by its reading, and a pair in a list
    does where JSON has no number for a key.
  - A visit is put off to later, never sooner. On its new date it is done with
    a visit there that it needs, that covers it or that it joins; its window is
    not looked at, as someone chose the date.
  - A visit named that is not due in the period is an error, with the dates
    that are; one before or after the period is noted and left. After a
    restart, one named that the restart took away is noted too.
  - An interval restarted counts from there; a pattern keeps its own dates and
    takes the number.
  - `separate`, every package on its own, has the same changes where the visit
    named is due there.
- **Checks:** `test_schedule_changes.py`: the dates above; the walked packages
  and tasks with changes drawn at random.

### UC-197: "The winch is looked over every Saturday, and on the first Saturday of the month we load-test it too."

- **Status:** built: `PackageTask(on=Recurrence)`.
- **Who asks:** a planner whose task goes by the calendar while its package
  goes by the week: "every 4th visit" (`every_nth=4`) drifts off the month.
- **What they know:** the package's rule and the task's.
- **The answer, by hand:** from January to March 2027 there are 13 Saturdays, 2
  January to 27 March. The first of each month is **2 January, 6 February and 6
  March**: the load test is done three times, and the look 13. With the visit of
  6 February put off to Monday 8 February, the load test is done **on the
  8th**, with its visit.
- **How it is solved:** the task is on a visit whose due date is one of the
  rule's dates.
- **Decisions:** it goes by the date the visit was **due**, as `every_nth` goes
  by its number: a visit covered, joined or put off keeps its tasks, so none is
  lost, or done twice, because a visit moved. A rule date that no visit falls on
  gives nothing. It says which visits by itself, so it does not go with
  `every_nth` or `first`.
- **Checks:** `test_schedule_on_and_meters.py`: the dates above; random rules
  against the visits' due dates, read off the calendar.

### UC-198: "The crane's engine is serviced by its hours, and its winch by its cycles. Can one plan read both, and do them together where they fall close?"

- **Status:** built: `usage=` of `Strategy.visits` and `Strategy.alignment`
  takes a forecast for each package by its name, as `work_by_period` does for
  each task.
- **Who asks:** a planner of one asset with parts that run on their own: an
  engine that idles while the winch stands still, each with its own counter and
  its own duty.
- **What they know:** each counter's reading and how it runs.
- **The answer, by hand:** the engine runs 10 h a day and reads 4,905 h as 2027
  starts; it is serviced every 250 h, last at 4,750. Due at 5,000 h, 9.5 days
  on: **10 January**; then every 25 days, **4 February** and **1 March**. The
  winch makes 40 cycles a day and reads 9,000; it is inspected every 1,000,
  last at 8,620. On its own it is due at 9,620, 15.5 days on: 16 January, then
  10 February and 7 March: six stops for the two by 10 March. Joining
  the engine's service within 7 days either side, the inspection due 16 January
  is done on **10 January**, 6 days early, at 9,360 cycles; counted from there,
  10,360 is 25 days on, **4 February**, the engine's day, and then **1
  March**: three stops.
- **How it is solved:** each package's clock reads its own forecast; they meet
  on dates. A window by use is read on the package's own meter through its own
  forecast, whatever the other goes by. (Counters that run on one duty are
  meters of one plan, `DutyPlan(per_hour=)` or `per_run=`, and one forecast
  has them all.)
- **Decisions:** a package that goes by use and has no forecast in the dict is
  an error that names it; one by the calendar needs none. `best_packages` takes
  one forecast, as the lives of its tasks are read from it too.
- **Checks:** `test_schedule_on_and_meters.py`: the dates above; the walked
  packages, some on a duty of their own.

## Candidates

- ~~The dates when only some runs go ahead~~: built (UC-10,
  `DutyPlan(lost="runs")`).
- ~~Financial years and quarters as periods~~: built (UC-78,
  `year_start=`).
- ~~A calendar feed (.ics) from `to_rrule()`~~ (struck): a feed is of
  the records (which tasks, on which dates, for whom), which Reliafy
  holds; RePyability gives the rule (`to_rrule()`, iCalendar's own text)
  and the dates.
