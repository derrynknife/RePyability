# Schedules on the calendar

RePyability's models work in model time: a number of hours, days or cycles
from 0, or from a state. `repyability.schedule` connects that to the
calendar. This page covers **which dates a rule gives**
(`Recurrence`) and **when tasks fall due on them** (`Task`,
`work_by_period`); then **how equipment runs** (`DutyPlan`) and the
map between dates and operating hours it gives (`UsageForecast`), which
puts tasks counted in running hours on dates; and, through that map,
**failures, events and shuts on the calendar** (`failures_by_period`,
`events_by_period`, `shutdown_spec`, `Opportunity.from_recurrence`),
and what a task is worth against not doing it (`task_value`): a
replacement, a service, an inspection for a warning, or a test that finds
a hidden failure.

The module works out its answers and stores nothing. You pass it dates, rules and what
you know (when a task was last done); it never reads the clock. Dates are
whole dates, as `datetime.date` or ISO text such as `"2026-11-14"`, and
**every period includes both of its ends**: `dates("2026-10-11",
"2026-12-31")` means through 31 December.

## Which dates: `Recurrence`

One type, made with a named constructor for each kind of rule:

| Constructor | Means | Example |
|---|---|---|
| `Recurrence.every(n, unit, anchor)` | every n days, weeks, months, years or working days from a date | every 2 weeks from 15 Jul 2026 |
| `Recurrence.weekly(weekdays, every=1, anchor=None)` | named weekdays, every n weeks | every Saturday; `"Mon-Fri"` |
| `Recurrence.monthly(day= or weekday=, nth= or workday=, every=1, anchor=None)` | a day of the month, its nth weekday, or its nth working day | the 30th; the first Saturday; the last Friday of every 3rd month; the last working day |
| `Recurrence.yearly(month=, day= or weekday=, nth= or workday=, every=1)` | a date, weekday or working day in a named month | 1 July; the first Tuesday of November; the last working day of June |
| `Recurrence.on(dates)` | given dates | turnarounds on 3 Mar 2027 and 9 Sep 2028 |

```python
from repyability.schedule import Recurrence, Season, Task, work_by_period

first_saturday = Recurrence.monthly(weekday="Saturday", nth=1)
[str(d) for d in first_saturday.dates("2026-11-14", "2027-03-31")]
# ['2026-12-05', '2027-01-02', '2027-02-06', '2027-03-06']
first_saturday.describe()  # 'the first Saturday of every month'

overhaul = Recurrence.yearly(month="November", weekday="Tuesday", nth=1)
[str(d) for d in overhaul.dates("2026-11-14", "2029-12-31")]
# ['2027-11-02', '2028-11-07', '2029-11-06']
```

`describe()` says the rule in plain words, so you can check it is the rule
you meant before you save it.

### Short months, the fifth weekday, and anchors

A day the month doesn't have falls on the month's last day by default, or
is skipped with `short_months="skip"`. Months counted from an anchor keep
the anchor's day: they are not carried to the 28th after February.

```python
monthly = Recurrence.every(1, "months", "2027-01-31")
[str(d) for d in monthly.dates("2027-01-01", "2027-04-30")]
# ['2027-01-31', '2027-02-28', '2027-03-31', '2027-04-30']
```

`nth` runs from 1 to 5, and from -1 (the last) to -5. A fifth Saturday is
in only some months; the others are skipped, and `notes()` says which:

```python
fifth = Recurrence.monthly(weekday="Saturday", nth=5)
len(fifth.dates("2027-01-01", "2027-12-31"))  # -> 4
len(fifth.notes("2027-01-01", "2027-12-31").missing_months)  # -> 8
```

With `every` above 1, weeks, months or years are counted from the
anchor's, so it needs an `anchor`. Weeks start on Monday. No date comes
before an anchor.

### Seasons, excluded dates and moves

Every rule takes the same options:

- `season=`: a `Season` of months (`Season(months=[4, 5, 6, 7, 8, 9,
  10])`) or of days of the year (`Season(start="09-01", end="04-30")`,
  across the new year). Dates outside it don't count.
- `excluding=`: dates, `(first, last)` ranges, or days of the week
  (`"Sat-Sun"`), that don't count: holidays, a shut, weekends.
  RePyability ships no holiday calendar; you pass the dates.
- `moved=`: what an excluded date does: `"skip"` (the default),
  `"before"` (the nearest day before that is not excluded), `"after"`, or
  `"nearest"` of the two (the day before, where they are as near).

```python
month_end = Recurrence.monthly(
    weekday="Friday", nth=-1, excluding=["2026-12-25"], moved="before"
)
[str(d) for d in month_end.dates("2026-11-01", "2026-12-31")]
# ['2026-11-27', '2026-12-24']
month_end.notes("2026-11-01", "2026-12-31").text
# ('25 Dec 2026 is excluded: moved to 24 Dec 2026.',)
```

### A rule that ends

`until=` is the last date a rule may fall on, itself included. With a
second rule, one task is done often at first and seldom after: a new
gearbox is checked every Monday for three months, then on the first Monday
of each month.

```python
check = Task(
    "Check the new gearbox",
    every=Recurrence.weekly("Monday", anchor="2027-01-04", until="2027-03-31"),
    also=Recurrence.monthly(weekday="Monday", nth=1, anchor="2027-04-01"),
)
due = check.due("2027-01-01", "2027-12-31")
due.count  # -> 22
[str(d) for d in due.dates[11:15]]
# ['2027-03-22', '2027-03-29', '2027-04-05', '2027-05-03']
```

Two intervals need no second anchor. Every 2 weeks until the end of March,
or every 3 months, whichever comes first, is every 2 weeks while that
lasts, then 3 months from the last one done:

```python
oil = Task(
    "Sample the oil",
    every=Recurrence.every(2, "weeks", "2027-01-04", until="2027-03-31"),
    also=Recurrence.every(3, "months", "2027-01-04"),
    last_done="2027-01-04",
)
[str(d) for d in oil.due("2027-03-01", "2027-12-31").dates]
# ['2027-03-01', '2027-03-15', '2027-03-29', '2027-06-29', '2027-09-29', '2027-12-29']
```

`count=` ends a rule after so many of its dates instead, counted from its
anchor:

```python
visits = Recurrence.every(2, "weeks", "2027-01-04", count=4)
[str(d) for d in visits.dates("2027-01-01", "2027-12-31")]
# ['2027-01-04', '2027-01-18', '2027-02-01', '2027-02-15']
```

### Working days

`workday=` counts a month's working days: 1 is the first, -1 the last. A
working day is a day that `excluding=` leaves in, and where it names no day
of the week they are Monday to Friday. So the last working day of each
quarter, round a Christmas shut:

```python
quarter_end = Recurrence.monthly(
    workday=-1,
    every=3,
    anchor="2027-03-01",
    excluding=[("2027-12-24", "2028-01-02")],
)
[str(d) for d in quarter_end.dates("2027-01-01", "2027-12-31")]
# ['2027-03-31', '2027-06-30', '2027-09-30', '2027-12-23']
quarter_end.describe()
# 'the last working day (Monday to Friday, less 24 Dec 2027 to 2 Jan 2028) of every 3rd month, from 1 Mar 2027'
```

An interval can be counted in working days too: every 10, round the
holidays, or a report due 5 working days after an inspection.

```python
brakes = Recurrence.every(
    10, "working days", "2027-01-04", excluding=["2027-01-26"]
)
[str(d) for d in brakes.dates("2027-01-01", "2027-02-28")]
# ['2027-01-04', '2027-01-18', '2027-02-02', '2027-02-16']
report = Recurrence.every(
    5, "working days", "2027-12-22", excluding=[("2027-12-24", "2028-01-02")]
)
str(report.after("2027-12-22"))  # '2028-01-06'
```

For another week, name the days that are not worked:
`excluding=["Fri", "Sat"]` for Sunday to Thursday. Any other rule keeps to
working days with `moved=`, which steps over weekends and holidays
together: the 15th, or the next working day.

```python
reading = Recurrence.monthly(
    day=15, excluding=["Sat-Sun", "2027-05-17"], moved="after"
)
[str(d) for d in reading.dates("2027-04-01", "2027-06-30")]
# ['2027-04-15', '2027-05-18', '2027-06-15']
```

### Asking about one date

`on_or_after(day)` and `after(day)` give the next date (or `None`),
`includes(day)` whether the rule falls on it, and `number(day)` how many
dates there are from the anchor through it: a visit's number, for work
done every third visit.

```python
visits = Recurrence.monthly(weekday="Saturday", nth=1, anchor="2026-11-01")
str(visits.after("2026-11-07"))  # '2026-12-05'
visits.number("2027-01-02")  # -> 3
```

### Saving

`to_dict()` gives plain JSON with a `"kind"` and a `"version"`;
`from_dict()` reads it back, and also reads a work package's cadence
(`every`, `unit`, `anchor`, `pattern`) and a task's interval (`interval`,
`unit`, `start`) as earlier tools stored them. `to_rrule()` writes the
rule as iCalendar text, which python-dateutil (and calendar programs) read
back. iCalendar has no intervals in working days, no working days counted round
excluded dates and no moved dates: such a rule is refused, and the message says
what to do.

```python
Recurrence.from_dict(overhaul.to_dict()) == overhaul  # True
print(overhaul.to_rrule(start="2026-01-01"))
# DTSTART:20260101T000000
# RRULE:FREQ=YEARLY;BYMONTH=11;BYDAY=+1TU
```

## When tasks fall due: `Task`

A `Task` falls due by its rule (`every=`), and optionally by further limits
(`also=`, one or a list), whichever comes first.

```python
conveyor = Task(
    "inspect conveyor",
    every=Recurrence.every(1, "weeks", "2026-07-15"),
    cost=250.0,
)
due = conveyor.due("2026-10-11", "2026-12-31")
due.count  # -> 12
due.cost  # -> 3000
```

`due()` returns a `TaskDue`: the due `dates`, which limit set each
(`limits`), when each is assumed done (`done`), how many days late
(`late`) and whether that is within the task's `tolerance` (`on_time`),
the `count`, `cost` and `hours`, and plain-language `notes`.

### When it is done, and what counts again from then

A forecast has to assume when each time is done: on its due date, or with
`visits=` at the first visit on or after it. Then:

- an **interval** (`Recurrence.every`) counts again from when the task was
  done (`last_done=` for the last time before the period);
- a **pattern** (weekly, monthly, yearly, given dates) keeps its own
  dates.

`resets=True` or `False` overrides that for every limit, and
`TaskDue.resets` says which applied.

```python
service = Task(
    "service",
    every=Recurrence.every(3, "months", "2026-01-15"),
    last_done="2026-09-20",
    visits=Recurrence.weekly("Tue"),
    tolerance=3,
)
due = service.due("2026-11-01", "2027-12-31")
[str(d) for d in due.done]
# ['2026-12-22', '2027-03-23', '2027-06-29', '2027-10-05']
due.late  # (2, 1, 6, 6)
due.on_time  # (True, True, False, False)
```

Months counted from a **month's end** keep to it for as long as each is done
on the day it falls due: from 31 January that is 28 February, then 31 March.
Done on another day, the next counts from that day, and so on its day of the
month. The last one you give as `last_done=` is such a day, whichever it is:
28 February makes the next 28 March. For work that belongs at the month's end
however it goes, give the pattern, `Recurrence.monthly(day=31)`, or
`resets=False`.

```python
stocktake = Recurrence.every(1, "months", "2027-01-31")
count = Task("Count the stock", every=stocktake)
[str(d) for d in count.due("2027-02-01", "2027-05-31").dates]
# ['2027-02-28', '2027-03-31', '2027-04-30', '2027-05-31']
late = Task("Count the stock", every=stocktake, last_done="2027-03-02")
[str(d) for d in late.due("2027-03-03", "2027-05-31").dates]
# ['2027-04-02', '2027-05-02']
month_end = Recurrence.monthly(day=31)
late = Task("Count the stock", every=month_end, last_done="2027-03-02")
[str(d) for d in late.due("2027-03-03", "2027-05-31").dates]
# ['2027-03-31', '2027-04-30', '2027-05-31']
```

A task already due before the period starts (after `last_done`) is
**overdue**: it comes first, with its missed date, done at the period's
start (`due.overdue` is `True`).

### A window, and what the next one counts from

`tolerance=` is how far from its due point the work may be done and still be
on time: whole days, an amount of use (`Usage(10, "hours")`) or a share of the
interval (`"10%"`, rounded down), either side; or two of them, early and late.
With `resets="window"`, the next one then counts from where this one was
**due** if it was done inside its window, and from where it was **done**
outside it. Grease due every 100 hours, 10 early to 30 late, was done at 95:

```python
from repyability.schedule import Continuous, DutyPlan, Usage

def next_grease(done, resets):
    usage = DutyPlan(Continuous()).forecast(
        "2027-01-01", "2027-02-01", readings={"hours": done}
    )
    grease = Task(
        "Grease",
        every=Usage(100, "hours"),
        tolerance=(Usage(10, "hours"), Usage(30, "hours")),
        resets=resets,
        last_done_reading=done,
        last_due_reading=100,
    )
    return grease.due("2027-01-01", "2027-01-31", usage=usage).readings[0]

[next_grease(done, "window") for done in (80, 95, 130, 135)]
# [180.0, 200.0, 200.0, 235.0]
[next_grease(done, "due") for done in (80, 95, 130, 135)]
# [180.0, 200.0, 200.0, 200.0]
```

`resets="due"` is for work the law requires: done late, however late, the next
still counts from where it was due; only work done too early counts from when
it was done. Either way, say what the last one was due at: `last_due=` for a
limit by the calendar, `last_due_reading=` for one by use. A yearly inspection
due on 1 June, 30 days early to none late, and done on 1 July:

```python
inspection = Task(
    "Inspection",
    every=Recurrence.every(1, "years", "2027-06-01"),
    tolerance=(30, 0),
    resets="due",
    last_done="2027-07-01",
    last_due="2027-06-01",
)
[str(d) for d in inspection.due("2027-07-01", "2028-12-31").dates]
# ['2028-06-01']
```

`limit=` is the most there may be since it was last done (`400` days, `(13,
"months")`, `Usage(600, "hours")`, or a list of them). It moves nothing;
`due.past_limit` says which are done past it, late or not.

### Two limits or more

```python
oil = Task(
    "oil change",
    every=Recurrence.every(30, "days", "2027-01-01"),
    also=Recurrence.monthly(day=1),
    last_done="2027-01-10",
)
due = oil.due("2027-01-10", "2027-04-30")
[str(d) for d in due.dates]
# ['2027-02-01', '2027-03-01', '2027-03-31', '2027-04-01']
due.limits  # ('also', 'also', 'every', 'also')
```

Give `also=` a list for three limits or more; `limits` calls the further
ones `"also 2"`, `"also 3"` and so on. `which="last"` makes the task due by
whichever comes **last**: 500 hours and 6 months, once both are past. Each
may have a window of its own, by the names in `limits`:
`tolerance={"every": Usage(25, "hours"), "also": 14}`.

Limits by use (every so many operating hours, `Usage`) take the same
`every=` and `also=`, with a duty plan's forecast: see
[Duty plans](#duty-plans-operating-hours-on-dates).

## Work by period

`work_by_period(tasks, period, start, end)` counts the tasks done in each
day, week (Monday to Sunday), month, quarter or year, with their hours and
cost. The first and last periods are cut to the dates asked. Tasks with no
hours or no cost are listed in `no_hours` and `no_cost`, so a total isn't
read as all the work.

```python
tasks = [
    Task("inspect", every=Recurrence.weekly("Mon"), duration=1.5, cost=120.0),
    Task("service", every=Recurrence.every(3, "months", "2026-12-20"),
         duration=4.0, cost=480.0),
]
work = work_by_period(tasks, "month", "2026-11-16", "2027-02-28")
work.count  # (3, 5, 4, 4)
work.hours  # (4.5, 10.0, 6.0, 6.0)
work.cost  # (360.0, 960.0, 480.0, 480.0)
```

### Financial years and quarters

`year_start=` is the month your year starts in (a number or a name), for
years and quarters: `year_start=7` gives financial years from 1 July,
with quarters from July, October, January and April. A financial year
is named by the year it ends in (July 2026 to June 2027 is 2027), and
its quarters belong to that year; the results give each period's first
and last dates. The same keyword
works in `failures_by_period`, `events_by_period`, `task_value` and
`UsageForecast.by_period`.

```python
years = work_by_period(tasks, "year", "2026-11-16", "2028-06-30",
                       year_start="July")
[d.isoformat() for d in years.ends]  # ['2027-06-30', '2028-06-30']
years.count  # (36, 56)
years.cost  # (5400.0, 8160.0)
```

## Present values: `discount=`

Give a yearly discount rate and the forecasts return present values
beside the plain totals. `discount=0.07` is 7% a year, the effective
yearly rate (the convention of the dated replacement policies): an
amount `y` years after the first date is worth `1 / 1.07 ** y` of
itself, with a year of 365.25 days. Money is discounted to the
forecast's first date, which is your "today". With no `discount`,
nothing changes.

A $250 task every 30 days from 20 November 2026, over its first year:

```python
grease = Task("grease bearings",
              every=Recurrence.every(30, "days", "2026-11-20"), cost=250.0)
year = grease.due("2026-11-20", "2027-11-19", discount=0.07)
year.count  # -> 13
year.cost  # -> 3250
round(year.npv, 2)  # -> 3144.10
```

Each task is discounted from the date it is done (after its visit, if
it waits for one). `eac` is the equivalent annual cost: the steady cost
a year over the period that is worth the same. `work_by_period(...,
discount=0.07)` gives each period's `npv`, with `total_npv` and `eac`.

`long_run_value` is what the task is worth repeating for ever:

```python
value = grease.long_run_value("2026-11-20", 0.07)
round(value.npv)  # -> 45112
value.method  # 'closed form'
```

A plain interval of days or weeks is a geometric sum, `250 / (1 - 1.07
** (-30 / 365.25))`. Any other task (the first Tuesday of the month, a
task that waits for visits, two limits) is summed date by date until
what is left cannot matter: `precision` is the most the dates left out
could add, and `summed_to` the last date summed. It refuses, saying what
to run, where there is no such value: at `discount=0`, for given dates
(they end), and for a limit by use (its usage forecast ends).

## Packages and a strategy: visits that meet

A `Package` is tasks done together on one visit (a monthly inspection, a
quarterly service), on one clock: a `Recurrence`, a `Usage` limit or both,
whichever comes first, exactly as a `Task`'s. A `Strategy` reads the
packages of one asset together. When a bigger package **covers** a
smaller one, a visit of the smaller that falls due within its window
(`window=(days early, days late)`) of a held visit of the bigger is not
held: it is covered there, and its tasks are not done.

A conveyor drive has a monthly inspection on the first Monday, a
service every 3 months from 15 February, and an overhaul on the first
Tuesday of November that covers both:

```python
from repyability.schedule import Package, PackageTask, Strategy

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
strategy = Strategy([monthly, quarterly, overhaul])
plan = strategy.visits("2027-01-01", "2027-12-31")
last = plan.visits["Quarterly service"][-1]
last.status, str(last.due), str(last.date), last.moved  # ('covered', '2027-11-15', '2027-11-02', -13)
str(plan.next_due["Quarterly service"])  # '2028-02-02'
```

The service due 15 November is covered by the overhaul on 2 November,
13 days early, and so is the inspection due 1 November (1 day late).
Each stop is one date the asset is attended (`plan.stops`): one
call-out, the largest of the packages held there, and out of use for
the longest of them (`downtime="sum"` adds them). A task that keeps the
asset out of use itself (`PackageTask(downtime=)`) adds to the hours of
its visit: the longest of the tasks there, or their sum. `plan.totals` sums
the stops; `plan.separate` is every package on its own, each due date
held on its date and its own stop:

```python
t, s = plan.totals, plan.separate
t.stops, t.cost, t.hours, t.downtime  # (15, 20930.0, 89.0, 60.0)
s.stops, s.cost, s.hours, s.downtime  # (17, 22460.0, 96.0, 64.0)
```

A cost, labour hours or downtime that was never given is not counted
as 0: the totals name what is missing (`no_visit_cost`, `no_cost`,
`no_hours`, `no_downtime`).

**The clock after a covered visit** is the `Task` rule: an interval
(and a limit by use) counts again from the date the visit was held or
covered, so the service is next due 2 February 2028; a pattern keeps
its own dates. `resets=False` keeps the service on 15 February, May,
August and November; `resets=True` restarts a pattern too.

**An overdue first visit** (due before the forecast's start and not done
since) is done on the start, unless a visit that covers it is held there
or later in what is left of its window: it is then covered, not held
beside it.

**Tasks on some visits.** `PackageTask(every_nth=3, first=2)` is on
visits 2, 5, 8, ...; visits are numbered by due date, covered ones
included, so the rhythm holds. (A date that the rule's season leaves out
is no visit, and takes no number.) Or `on=` gives a rule of the task's own: it
is on the visits due on that rule's dates, such as the first Saturday of the
month in a weekly package. A task may cover other tasks by name
(`covers="Check belt tension"`): at a stop where both are, the covered
one is left off. Where more than one package has a task of that name, say
whose with a `(package, task)` pair, such as `covers=[("Weekly check",
"Inspect")]`; the name alone is refused. Covered visits, and tasks left
off, cover nothing themselves, and the links may not loop.

```python
weekly = Package(
    "Winch", every=Recurrence.weekly("Saturday"),
    tasks=[PackageTask("Look it over"),
           PackageTask("Load test", on=Recurrence.monthly(weekday="Sat", nth=1))],
)
year = Strategy([weekly]).visits("2027-01-01", "2027-03-31")
[str(s.date) for s in year.stops if ("Winch", "Load test") in s.tasks]
# ['2027-01-02', '2027-02-06', '2027-03-06']
```

A visit that is moved keeps its tasks, by the date it was due.

### Joining another visit, and needing a shutdown

Two more links. A package that **joins** another moves to the nearest
held visit of it within its window and is done there, at the same stop
(one call-out). A package that **needs** another is only done at its
visits: at the last one on or before its due date plus its late
window, after it was last done; with none, it is held on its due date
and marked `"unplaced"`. A dated list of known stops (production stops
booked ahead) is a package with no tasks on `Recurrence.on`, which
others join or need.

```python
shutdown = Package(
    "Shutdown",
    every=Recurrence.monthly(weekday="Tue", nth=1, every=3, anchor="2027-02-01"),
)
oil = Package(
    "Gearbox oil change",
    every=Recurrence.every(6, "months", "2027-03-10"),
    last_done="2027-03-10",
    needs="Shutdown",
)
plan = Strategy([shutdown, oil]).visits("2027-01-01", "2028-12-31")
[v.moved for v in plan.visits["Gearbox oil change"]]  # [-38, -2, 0, -86]
```

The oil change due 10 September 2027 is done at the shutdown on 3
August, 38 days early, and counted again from there. The one due 1
February 2029 comes just before that year's first shutdown (6
February), so with no late window it is done at the last one before,
on 7 November 2028; `window=(0, 5)` would take it to 6 February.

### A package by running hours

A package's clock may be a limit by use, `every=Usage(250, "hours")`,
with `also=` a calendar limit, whichever comes first, as a `Task`'s;
`visits(start, end, usage)` takes the forecast of the meter. A pump
running 7 hours a day, serviced every 250 hours, meets a half-yearly
overhaul that covers the service:

```python
from repyability.schedule import DutyPlan, Rate, Usage

hours = DutyPlan(Rate(7, per="day")).forecast(
    "2027-01-01", "2029-01-01", readings={"hours": 0}
)
service = Package("Service", every=Usage(250, "hours"), window=(10, 10),
                  last_done="2027-01-01", last_done_reading=0)
overhaul = Package("Overhaul", every=Recurrence.every(6, "months", "2027-07-01"),
                   covers="Service")
plan = Strategy([service, overhaul]).visits("2027-01-01", "2027-12-31", hours)
v = plan.visits["Service"][4]
str(v.due), str(v.date), v.status  # ('2027-06-28', '2027-07-01', 'covered')
str(plan.visits["Service"][5].due)  # '2027-08-05'
```

The service due at 1,250 hours on 28 June is covered by the overhaul
on 1 July, and counted again from the meter's reading then (1,267 h,
at the start of 1 July): next due at 1,517 h, on 5 August. With
`resets=False` it keeps to multiples of 250 h: 1,500 h, 3 August.

A window may be by use too, as a task's `tolerance=`, and is then read on the
package's own meter when the other's visit is done. A 250-hour check, 60 hours
either side, is covered by a service at 2,010 hours, and counts on from there:

```python
usage = DutyPlan(Rate(20, per="day")).forecast(
    "2027-01-01", "2027-07-01", readings={"hours": 1_800}
)
check = Package("Check", every=Usage(250, "hours"), last_done_reading=1_700,
                window=Usage(60, "hours"))
service = Package("Service", every=Usage(1_000, "hours", first=2_010),
                  covers="Check")
plan = Strategy([check, service]).visits("2027-01-01", "2027-03-01", usage)
[(v.reading, v.status) for v in plan.visits["Check"]]
# [(1950.0, 'covered'), (2260.0, 'held'), (2510.0, 'held'), (2760.0, 'held')]
```

At 2,040 hours it would be 90 past the check's 1,950, and would not cover it.

A package takes a `limit=` as a task does, and no link carries a visit past
it. Where several rules meet, the first of these decides: its limit, a
shutdown it needs, a visit that covers it, one it joins, its own date, and
last, the move of that date off an excluded day.

### Several counters in one plan

Where parts of an asset run on their own, `usage=` takes each package's
forecast by its name. A crane's engine is serviced by its hours, and its winch
is inspected by its cycles, with the engine's service where they fall within 7
days:

```python
engine = DutyPlan(Rate(10, per="day")).forecast(
    "2027-01-01", "2027-07-01", readings={"hours": 4_905}
)
winch = DutyPlan(Rate(40, per="day", meter="cycles")).forecast(
    "2027-01-01", "2027-07-01", readings={"cycles": 9_000}
)
crane = Strategy([
    Package("Engine service", every=Usage(250, "hours"), last_done_reading=4_750),
    Package("Winch check", every=Usage(1_000, "cycles"), last_done_reading=8_620,
            window=(7, 7), joins="Engine service"),
])
plan = crane.visits("2027-01-01", "2027-03-10",
                    {"Engine service": engine, "Winch check": winch})
[str(s.date) for s in plan.stops]  # ['2027-01-10', '2027-02-04', '2027-03-01']
plan.separate.stops  # 6
```

### What has happened: put off, left out, started again

`visits()` takes what has become of a plan's visits, by package: `deferred=`,
each to a later date or reading, by when it was due; `skipped=`; and
`restarted=`, a date or a reading a package counts from again, with the number
of the visit that comes next. A 500-hour service runs A, B, A, C, and starts
again from 10,400 hours at its first step:

```python
engine = DutyPlan(Rate(20, per="day")).forecast(
    "2027-01-01", "2028-01-01", readings={"hours": 10_200}
)
service = Package(
    "Service", every=Usage(500, "hours"), last_done_reading=9_900,
    tasks=[PackageTask("A", every_nth=2),
           PackageTask("B", every_nth=4, first=2),
           PackageTask("C", every_nth=4, first=4)],
)
plan = Strategy([service]).visits(
    "2027-01-01", "2027-04-30", engine, restarted={"Service": (10_400, 1)}
)
[(v.reading, v.tasks) for v in plan.visits["Service"]]
# [(10900.0, ('A',)), (11400.0, ('B',)), (11900.0, ('A',)), (12400.0, ('C',))]
```

A bigger visit put off past a smaller one's window no longer covers it, and
the smaller one is held on its own date again:

```python
check = Package("Check", every=Recurrence.monthly(day=1), window=(5, 5))
quarter = Package("Quarterly", covers="Check",
                  every=Recurrence.every(3, "months", "2027-03-01"))
plan = Strategy([check, quarter]).visits(
    "2027-06-01", "2027-06-30",
    deferred={"Quarterly": {"2027-06-01": "2027-06-10"}},
)
[(v.package, v.status, str(v.due), str(v.date)) for s in plan.stops for v in s.held]
# [('Check', 'held', '2027-06-01', '2027-06-01'), ('Quarterly', 'deferred', '2027-06-01', '2027-06-10')]
```

A visit left out has the status `"skipped"`, makes no stop, and keeps its
number. `plan.changes` lists what became of each: its status, when it was due
and the date it moved to. `Task.due` takes the same three for one task:
`deferred={"2027-06-23": "2027-07-10"}`, `skipped=["2027-09-23"]`,
`restarted="2027-04-01"`.

### By period, and each package counted

`plan.by_period("month")` sums the stops in each period, for the
strategy and for every package on its own (`year_start=` as
`work_by_period`'s), and `plan.packages` counts each package's visits,
with the most days any moved early or late and the longest gap between
its attended dates, so the cost of covering and keeping dates is in
view. For the conveyor drive in 2027:

```python
plan = strategy.visits("2027-01-01", "2027-12-31")
months = plan.by_period("month")
months.strategy[10].cost, months.separate[10].cost  # (14500.0, 16030.0)
q = plan.packages["Quarterly service"]
q.held, q.covered, q.most_early, q.longest_gap  # (3, 1, 13, 92)
```

### Do the intervals nest?

Before linking packages, `strategy.alignment(start, end)` checks how
their own clocks meet: for each pair, each of the longer one's dates
against the shorter one's nearest due date, how many meet on the same
day, how many fall within the shorter one's window, and the nearest
miss. A visit on the 1st of every month and one every 4 weeks drift
past each other:

```python
four = Package("4-weekly", every=Recurrence.every(4, "weeks", "2027-01-01"),
               window=(3, 3))
first = Package("Monthly", every=Recurrence.monthly(day=1))
(pair,) = Strategy([first, four]).alignment("2027-01-01", "2027-12-31").pairs
pair.offsets  # (0, -3, -3, -6, -8, -11, -13, 12, 9, 7, 4, 2)
pair.same_day, pair.within_window, pair.nearest_miss  # (1, 4, 2)
```

A lubrication round every 5 weeks with `window=(7, 7)` that joins the
monthly inspection is held on its own until one falls within a week of
it, and then, counted again from each inspection it joins, stays with
them:

```python
inspection = Package("Inspection", every=Recurrence.monthly(weekday="Mon", nth=1),
                     window=(3, 3))
lube = Package("Lubrication round", every=Recurrence.every(5, "weeks", "2027-01-13"),
               window=(7, 7), joins="Inspection")
plan = Strategy([inspection, lube]).visits("2027-01-01", "2027-12-31")
[v.status for v in plan.visits["Lubrication round"]].count("joined")  # -> 8
plan.totals.stops, plan.separate.stops  # (15, 23)
```

### Which tasks to do together, and how often

`best_packages` takes the tasks, the packages you offer and which of them
each task may go in, and finds the strategy that costs the least over a
period. Here a machine is greased at least every 6 weeks, its belt
checked at least every 2 months and its oil changed at least every
quarter, and a visit costs 400 whatever is done at it:

```python
from repyability.schedule import TaskChoice, best_packages

def visits(name, n, unit, **more):
    every = Recurrence.every(n, unit, "2027-01-04")
    return Package(name, every=every, visit_cost=400.0, **more)

offered = [
    visits("6-weekly", 6, "weeks"),
    visits("2-monthly", 2, "months"),
    visits("Quarterly", 3, "months"),
]
tasks = [
    TaskChoice(PackageTask("Grease", cost=60.0), "6-weekly"),
    TaskChoice(PackageTask("Check the belt", cost=90.0), ["6-weekly", "2-monthly"]),
    PackageTask("Change the oil", cost=250.0),  # in any of them
]
year = "2027-01-01", "2027-12-31"
best = best_packages(tasks, offered, *year)
best.packages["6-weekly"]  # ('Grease', 'Check the belt')
best.packages["Quarterly"]  # ('Change the oil',)
best.cost, best.visits.totals.stops, best.proven  # (7150.0, 12, True)
```

The belt is checked at the greasing: 9 times rather than 6, which costs 270
more and saves 4 visits, 1,600. The oil is not changed there: that would be 5 more
changes, 1,250, to save 3 visits, 1,200. Let the oil wait or come early by up
to two weeks to join the greasing, and it needs no visit of its own:

```python
offered[2] = visits("Quarterly", 3, "months", window=(14, 14), joins="6-weekly")
best = best_packages(tasks, offered, *year)
best.cost, best.visits.totals.stops  # (6200.0, 9)
```

`best.strategy` is the `Strategy` found, to keep, and `best.visits` its
visits in the period.

**How often is often enough?** Say what a task does to a life, as
[`task_value`](#is-a-replacement-task-worth-it) takes it, and what the failures
it leaves cost counts too. A gearbox repaired where it stands fails `(t /
360) ** 2` times in the `t` days after an oil change, at 3,600 a repair.
Offered visits every 30 to 180 days, the oil is best changed every 120; where
a round goes out every 60 days already, with that:

```python
from datetime import date, timedelta

import surpyval as surv

from repyability.maintenance import ImperfectRepair, Prices, Restoration, UnitPlan
from repyability.schedule import Services

gearbox = UnitPlan(
    surv.Weibull.from_params([360.0, 2.0]),
    "instant",
    imperfect_repair=ImperfectRepair(q=1.0),
    prices=Prices(repair=3600.0),
)
oil = TaskChoice(
    PackageTask("Change the oil", cost=100.0),
    does=Services(gearbox, Restoration(0.0)),
    unit="days",
)
rounds = [
    Package(
        f"{n} days",
        every=Recurrence.every(n, "days", date(2027, 1, 1) + timedelta(n)),
        visit_cost=300.0,
    )
    for n in (30, 60, 90, 120, 180)
]
days = "2027-01-01", "2027-12-26"  # 360 of them
alone = best_packages(oil, rounds, *days)
alone.packages, round(alone.cost, 2)  # ({'120 days': ('Change the oil',)}, 2000.0)
alone.failure_cost  # {'Change the oil': 1200.0}
grease = TaskChoice(PackageTask("Grease", cost=50.0), "60 days")
both = best_packages([grease, oil], rounds, *days)
both.packages  # {'60 days': ('Grease', 'Change the oil')}
```

**What else to ask.** `least="downtime"` finds the fewest hours out of use,
and `downtime_limit=` allows no more than so many. Tasks may go in one
package only (`together=[("Drain", "Refill")]`) or never be done at one stop
(`apart=`), and `most=` is the most packages to hold. The packages that are
held whatever is chosen, such as the site's shutdowns, go in `fixed=`, and a
task that waits for one says so: `TaskChoice(task, needs="Shutdown")`.

**Is it the best?** Up to `tries=` strategies (2,000) are all priced. Where
there are more, the sets of packages are taken from the most promising, the
tasks put in them one by one and then moved for as long as that improves the
strategy. `best.proven` says whether any other could be better, and
`best.bound` what none can be better than. Costs are the period's, not
discounted, and a service whose failures would have to be simulated is
refused.

## Duty plans: operating hours on dates

A life fitted in operating hours, or a task every 2,000 running hours,
needs to know how the equipment runs before it can say anything about
dates. A `DutyPlan` says how it runs; its `forecast` is the map between
moments and meter readings, both ways.

### A repeating week

A pump runs Monday to Friday, 06:00 to 22:00, and its hour meter read
12,340 h at the start of Monday 16 November 2026:

```python
from repyability.schedule import DutyPlan, Shifts, Task, Usage

pump = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
usage = pump.forecast("2026-11-16", "2027-12-01", readings={"hours": 12_340})
usage.at("2027-01-01")["hours"]  # -> 12884
```

Its service is every 2,000 operating hours and was last done at 12,000
h, so it is next due at 14,000 h. The meter reaches that at 18:00 on
Thursday 8 April 2027, in the middle of a run; the pump stops at 22:00
that day, which is when the service can be done:

```python
crossing = usage.when(hours=14_000)
str(crossing.moment)  # '2027-04-08 18:00:00'
str(crossing.next_stop_after)  # '2027-04-08 22:00:00'
```

At a flat 80 hours a week the date would have been Saturday 10 April, a
day the pump does not run: the shape of the week matters, not only its
total. A reading the meter gets to just as a run stops is reached then, on
the Friday, and not as the next run starts, on the Monday.

A `Task` with a limit by use takes the same forecast:

```python
service = Task("Service", every=Usage(2000, "hours"), last_done_reading=12_000)
due = service.due("2026-11-16", "2027-11-30", usage=usage)
[str(m) for m in due.moments]  # ['2027-04-08 18:00:00', '2027-09-30 18:00:00']
```

### Limits on several meters

Engines and compressors are often serviced by hours, starts or months,
whichever comes first. `last_done_reading=` then takes each meter's
reading, and a limit counts on its own:

```python
compressor = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
    "2027-01-01", "2028-01-01", readings={"hours": 12_000, "starts": 950}
)
oil = Task(
    "Change oil",
    every=Usage(250, "hours"),
    also=[Usage(30, "starts"), Recurrence.every(6, "months", "2026-12-01")],
    last_done="2026-12-01",
    last_done_reading={"hours": 11_990, "starts": 922},
)
due = oil.due("2027-01-01", "2027-03-31", usage=compressor)
[str(m) for m in due.moments]
# ['2027-01-04 07:00:00', '2027-02-05 17:00:00', '2027-03-12 17:00:00']
due.limits  # ('also', 'every', 'every')
```

The starts come first, on 4 January (922 + 30 = 952, the second run of the
year); done then at 12,010 h, it is next due at 12,260 h. A meter you
leave out is read from the forecast at `last_done=`. One number is taken
only where the limits go by one meter (or for `0`, new equipment).

### A first service at its own reading

New equipment often has an early first service, and a frame or a crane a
first inspection later than the interval after it. `first=` is the reading
at which a task never done falls due; from then on the interval counts:

```python
new = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
    "2027-01-04", "2027-07-01", readings={"hours": 0}
)
oil = Task("Change oil", every=Usage(250, "hours", first=50))
[str(d) for d in oil.due("2027-01-04", "2027-06-30", usage=new).dates]
# ['2027-01-08', '2027-02-12', '2027-03-19', '2027-04-23', '2027-05-28']
```

Once it has been done, say when (`last_done_reading=52`) and the run-in is
over: the next is due at 302 hours. A first date by the calendar is the one
its rule starts from: first at 3,000 hours or on 1 March, then every 500
hours or 6 months, is `every=Usage(500, "hours", first=3_000)` with
`also=Recurrence.every(6, "months", "2027-03-01")`.

### First due on a date, or at a reading, of its own

`first=` belongs to one limit. `first_due=` belongs to the task (or the
package): nothing falls due before it, whatever its limits say. It is a date
or a meter reading, and then the rule goes on: an interval counts from it, and
a pattern keeps its own dates. An engine that reads 4,010 hours and runs 20 a
day is overhauled at 5,000 hours, then every 1,000, four times in all; a crane
is first inspected on 10 March, then on the first Monday of each month:

```python
engine = DutyPlan(Rate(20, per="day")).forecast(
    "2027-01-01", "2028-01-01", readings={"hours": 4_010}
)
overhaul = Task(
    "Overhaul", every=Usage(1_000, "hours", count=4), first_due=5_000
)
[str(d) for d in overhaul.due("2027-01-01", "2027-12-31", usage=engine).dates]
# ['2027-02-19', '2027-04-10', '2027-05-30', '2027-07-19']
crane = Task(
    "Inspect the crane",
    every=Recurrence.monthly(weekday="Monday", nth=1),
    first_due="2027-03-10",
)
[str(d) for d in crane.due("2027-01-01", "2027-06-30").dates]
# ['2027-03-10', '2027-04-05', '2027-05-03', '2027-06-07']
```

It is for work not done yet: once you give `last_done=` (or a
`last_done_reading=` above 0), the rule counts from that. A first date before
the period you ask for is taken as done when it was due, and so is what fell
due from it to the period's start, and a package's visits are numbered from
it; a first reading the meter has already passed is overdue.

### Jobs done once, at given readings

A run-in service with work and a price of its own is a job of its own,
done once. `Usage.at` gives the readings a task falls due at, as
`Recurrence.on` gives dates, and `by=` the date each falls due on if the
meter has not got there: at 50 hours or a month, whichever comes first.

```python
run_in = Task(
    "Run-in service", every=Usage.at(50, by="2027-02-04"), cost=900
)
warranty = Task(
    "Warranty inspection",
    every=Usage.at([500, 2_000], by=["2027-04-04", "2028-01-04"]),
    cost=600,
)
service = Task("Service", every=Usage(250, first=300), cost=450)
[str(d) for d in run_in.due("2027-01-04", "2027-06-30", usage=new).dates]
# ['2027-01-08']
[str(d) for d in warranty.due("2027-01-04", "2027-06-30", usage=new).dates]
# ['2027-03-12']
jobs = [run_in, warranty, service]
work = work_by_period(jobs, "year", "2027-01-04", "2027-06-30", usage=new)
work.count, work.cost  # ((6,), (3300.0,))
```

Once a job is done, say when: `last_done_reading=512` leaves the one at
2,000 hours. With `by=`, give the date too (`last_done="2027-03-12"`), as
the job may have been done by its date.

### Several assets, each on its own duty

For the work plan of a site, give `work_by_period` each task's forecast by
the task's name:

```python
from repyability.schedule import Continuous

pump_a = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
    "2027-01-01", "2027-07-01", readings={"hours": 12_000}
)
pump_b = DutyPlan(Continuous()).forecast(
    "2027-01-01", "2027-07-01", readings={"hours": 8_000}
)
site = [
    Task("Pump A service", every=Usage(500, "hours"),
         last_done_reading=11_800, duration=6),
    Task("Pump B service", every=Usage(500, "hours"),
         last_done_reading=7_900, duration=6),
    Task("Lubrication round", every=Recurrence.monthly(weekday="Mon", nth=1),
         duration=2),
]
work = work_by_period(
    site, "month", "2027-01-01", "2027-06-30",
    usage={"Pump A service": pump_a, "Pump B service": pump_b},
)
work.count  # (2, 4, 2, 3, 3, 2)
work.hours  # (8.0, 20.0, 8.0, 14.0, 14.0, 8.0)
```

Forecast to the day after the last date you ask for: a period includes its
last day, and a forecast `"2027-07-01"` ends as that day starts. Where one
ends sooner, `notes` says so, as what falls due by use after it is not
counted.

The hours in each calendar month, and the reading at each month's end:

```python
months = usage.by_period("month")
months.usage["hours"][:3]  # (176.0, 368.0, 336.0)
months.at_end["hours"][-1]  # -> 16692
```

### Operating time, the model's clock

A life fitted in operating hours is reached from dates through
`model_time` (operating time since the forecast's start, in the model's
unit) and back through `moment`:

```python
usage.model_time("2026-11-23")  # -> 80
usage.moment(80.0) == usage.moment(usage.model_time("2026-11-20 22:00"))  # True
```

`duty()` is the share of the time running (what a `RepairableRBD`
block's `"duty"` takes) and `rate("starts", per="hours")` one meter per
unit of another:

```python
round(usage.duty(), 4)  # -> 0.4772
usage.rate("starts", per="hours")  # -> 0.0625
```

### The parts of a plan

| Part | Means | Example |
|---|---|---|
| `Runs([(on, off), ...])` | concrete runs | on 14 Nov 12:31, off 15 Nov 03:27 |
| `Shifts(days, start, stop)` | clock times on days of the week, or on the days a rule falls on; a stop before the start is the next day | `Shifts("Mon-Fri", "06:00", "22:00")`, `Shifts(first_saturday, "06:00", "14:00")` |
| the same, with the stop a number | a run that lasts that many hours, by the clock | `Shifts("Fri", "18:00", 60)`: Friday 18:00 to Monday 06:00 |
| `Roster(pattern, anchor, start, stop)` | days on and off in turn | `Roster((4, 4), "2026-11-02", "07:00", "19:00")` |
| either, with the stop at the start's time | day and night through those days, as one run | `Shifts("Mon-Fri", "06:00", "06:00")`: Monday 06:00 to Saturday 06:00 |
| `Rate(amount, per, meter="hours")` | a general rate, each calendar period's amount spread over it | `Rate(3, per="day")`, `Rate(15, per="month")`, `Rate((2, 4), per="day")` |
| `Continuous()` | all the time | a 24/7 process pump |

Options on each part: `from_`/`until`, the dates it holds between. On a part
or on the whole plan: `season="Apr-Oct"` and `utilisation=0.9` (each planned
hour and start counts 0.9, an expected value). On the plan:
`outages=[(start, end), ...]` (or by
[a rule](#extra-runs-and-shutdowns-by-a-rule)),
`time_zone="Australia/Sydney"`, and other meters: `per_hour={"tonnes": 40}`
and `per_run={"cycles": 1}`. A meter may also have a `Rate` of its own, as one
more part (`Rate(1200, per="week", meter="km")`). Every run adds one to
`"starts"`, in the period it starts in.

### When not every run goes ahead

`utilisation=0.9` alone is an expected value. When whole runs are lost
(9 runs in 10 go ahead, each by chance), say so with `lost="runs"`: the
readings stay the expected ones, and the moment the hours reach a
reading is uncertain, so `when` and `due` give its median as `moment`,
with the 5th and 95th percentiles as `earliest` and `latest` (exact: the
run a reading falls in is the nth to go ahead, a negative binomial).

```python
nine_in_ten = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"),
                       utilisation=0.9, lost="runs")
planned = nine_in_ten.forecast("2026-10-12", "2027-03-01",
                               readings={"hours": 12_340})
second = planned.when(hours=13_000)
str(second.earliest)  # '2026-12-09 10:00:00'
str(second.moment)  # '2026-12-14 10:00:00'
str(second.latest)  # '2026-12-21 10:00:00'
```

With every run going ahead the service would be due on Tuesday 8
December; counting 0.9 of each hour, on Monday 14 December at 19:20.

### Turns, day and night

Two pumps take turns, a week each, changing over on Mondays at 08:00.
With the stop at the start's time, a roster runs day and night through
its days on, and each turn is one start. Pump A shows 12,000 h on 1
January 2027, and was last serviced at 11,500 h; the service is every
1,000 h:

```python
from repyability.schedule import Roster

pump_a = DutyPlan(Roster((7, 7), "2027-01-04", "08:00", "08:00"))
pump_b = DutyPlan(Roster((7, 7), "2027-01-11", "08:00", "08:00"))
turns = pump_a.forecast("2027-01-01", "2028-01-01", readings={"hours": 12_000})
[str(m) for m in turns.due(Usage(1_000, "hours"), 11_500).moments][:2]
# ['2027-02-08 04:00:00', '2027-05-02 20:00:00']
turns.at("2028-01-01")["starts"]  # -> 26.0
```

A line that runs day and night but for the weekend is `Shifts("Mon-Fri",
"06:00", "06:00")`, or, to Friday 22:00, `Shifts([("Mon-Thu", "06:00",
"06:00"), ("Fri", "06:00", "22:00")])`: one run of 112 h a week.

### Extra runs and shutdowns by a rule

A site runs on weekdays, and on the first Saturday of the month to 14:00.
It is shut on public holidays, and for two weeks from the second Monday of
July. Given as rules (`Recurrence`), none of it is typed in as dates, and
the plan, saved, answers for any year. A pump there is serviced every 1,000
running hours, from 0 on 1 January 2027:

```python
from repyability.schedule import Recurrence, Shifts, Task, Usage

first_saturday = Recurrence.monthly(weekday="Saturday", nth=1)
july = Recurrence.yearly(month=7, weekday="Monday", nth=2)
holidays = [Recurrence.yearly(month=1, day=1),
            Recurrence.yearly(month=12, day=25),
            Recurrence.yearly(month=12, day=26)]
site = DutyPlan(
    Shifts([("Mon-Fri", "06:00", "22:00"),
            (first_saturday, "06:00", "14:00")]),
    outages=[*holidays, (july, "06:00", 14 * 24)],
)
runs = site.forecast("2027-01-01", "2030-01-01", readings={"hours": 0})
[runs.at(f"{year}-01-01")["hours"] for year in (2028, 2029, 2030)]
# [4096.0, 8152.0, 12216.0]
service = Task("service", every=Usage(1_000), last_done_reading=0)
[str(m) for m in service.due("2027-01-01", "2027-12-31", usage=runs).moments]
# ['2027-03-29 22:00:00', '2027-06-22 22:00:00', '2027-09-29 22:00:00', '2027-12-23 22:00:00']
```

An outage is one of three things:

- `(days, start, stop)`, as `Shifts` takes its runs: on days of the week or
  of a rule. The two weeks above are 14 × 24 hours; a line cleaned every
  Sunday morning is `("Sun", "06:00", "12:00")`.
- A rule alone, for the whole of each of its days: the holidays.
- Two moments, `("2027-03-02 08:00", "2027-03-04")`, for one with no rule.

Holidays that follow no rule (Easter) are `Recurrence.on([...])`. Outages
may overlap. The runs of one part may not: a rule that falls on a day
already worked is refused, naming the date, and `excluding=["Mon-Fri"]`
keeps it to the other days.

### A concrete run

A standby generator is booked to run from 12:31 on Saturday 14 November
to 03:27 on Sunday, 14 hours 56 minutes. Its meter read 486.2 h; its
500-hour check falls due 13.8 hours into the run, at 02:19:

```python
from repyability.schedule import Runs

generator = DutyPlan(Runs([("2026-11-14 12:31", "2026-11-15 03:27")]))
run = generator.forecast("2026-11-14", "2026-11-16", readings={"hours": 486.2})
str(run.when(hours=500).moment)  # '2026-11-15 02:19:00'
run.at("2026-11-16")["hours"]  # -> 501.13
```

### A general rate, and a range

A conveyor runs about 3 hours a day; its meter read 1,180 h on 1
December 2026 and its idlers are inspected every 250 h (last at 1,000
h). The next falls due at 1,250 h, 23⅓ days on:

```python
from repyability.schedule import Rate

conveyor = DutyPlan(Rate(3, per="day"))
belt = conveyor.forecast("2026-12-01", "2027-12-01", readings={"hours": 1_180})
str(belt.when(hours=1_250).moment)  # '2026-12-24 08:00:00'
```

If the rate is only known as "2 to 4 hours a day", the date is a range:
the middle at 3 h a day, the earliest at 4 and the latest at 2:

```python
ranged = DutyPlan(Rate((2, 4), per="day"))
c = ranged.forecast("2026-12-01", "2027-12-01", readings={"hours": 1_180}).when(hours=1_250)
str(c.earliest), str(c.latest)  # ('2026-12-18 12:00:00', '2027-01-05 00:00:00')
```

A rate is an assumption, and every answer from it says so (`exact` is
False); runs, shifts and rosters are exact.

### From specific to general

A plan is usually exact for the next day or two and rough after. Give
the rough part as the **background** and the exact runs as **specific**
parts on top: the forecast uses the runs where they cover, and the
background the moment they run out, and says which stretch came from
which:

```python
plan = DutyPlan(
    background=Rate(3, per="day"),
    specific=[Runs([("2026-11-14 12:31", "2026-11-15 03:27"),
                    ("2026-11-15 12:30", "2026-11-16 03:30")],
                   from_="2026-11-14")],
)
layered = plan.forecast("2026-11-14", "2027-11-14", readings={"hours": 4_820})
layered.describe()  # 'exact runs to 16 Nov 03:30, then about 3 h a day'
```

A specific part covers from its `from_` to its `until`; runs, by
default, from their first start to their last stop. As the days pass,
add the next runs; nothing else changes, and a new reading re-anchors the
forecast.

**No duty is made at the handover.** By default (`fill="pro_rata"`) the
background applies only to the time the specific parts leave, at its
rate spread by time: the runs above give Monday 16 November 3.5 hours
to 03:30, and the background the 20.5 hours left of the day 3 × 20.5/24
= 2.5625 hours, never a full 3 hours more:

```python
layered.by_period("day").usage["hours"][2]  # -> 6.0625
```

A shift or roster background simply starts again at its next clock time,
counting only the part of a run no specific part covers. For a rate that
is a budget ("15 hours a month"), `fill="top_up"` gives the period in
which the specific parts end what they left of its amount (never less
than nothing), spread over the rest of it; the periods after get the
whole amount. Either way the days add up to the change in the reading.

Two parts of one layer that would count the same time twice are
refused, with a message naming both; a background part with no end ends
where the next one starts (`Shifts(..., from_="2027-03-01")`).

### Time zones

With `time_zone=`, plans are in the site's wall-clock time and count
real hours: in Sydney, a 22:00 to 06:00 shift is 7 hours the night the
clocks go forward and 9 the night they go back. With no zone, clock
times are taken as they are.

```python
night = DutyPlan(Shifts("Sat", "22:00", "06:00"), time_zone="Australia/Sydney")
night.forecast("2026-10-03", "2026-10-05").at("2026-10-05")["hours"]  # -> 7
night.forecast("2027-04-03", "2027-04-05").at("2027-04-05")["hours"]  # -> 9
```

A time that does not exist (02:30 the night the clocks go forward) moves
to the end of the gap (03:00); one that happens twice means the first.
The forecast's `notes` say when either happened. On Windows, install the
`tzdata` package for the zones (RePyability requires it there).

### With no plan

`UsageForecast.calendar(start, end)` is the identity map: calendar time
is operating time, as for a life fitted in calendar days.

### Saving

Every part and plan has `to_dict()` and `from_dict()` (plain JSON, a
`"kind"` on each part, moments as ISO text, the zone by name, and a
`"version"`), and every answer is plain data with `to_dict()`.

## Failures and costs on the calendar

RePyability's models answer in model time. These functions ask them from
dates and label the answers with dates. They add no new probability:
each turns dates into model time, calls a method that already exists, and
puts the dates back. Every range is the 5th to 95th percentile: 90% of
outcomes, two-sided.

### A part, by month

The pump above has a wear ring with a fitted life in operating hours
(Weibull, scale 9,000 h, shape 2.5). The ring is 5,200 h old. It is
replaced when it fails, and a failure costs $4,800. The forecast runs to
1 December 2027:

```python
import surpyval as surv
from repyability import NonRepairable
from repyability.schedule import failures_by_period

ring = NonRepairable(surv.Weibull.from_params([9000.0, 2.5]), unplanned_cost=4800.0)
months = failures_by_period(ring, usage, "month", age=5200.0)
round(months.total["probability"], 3)  # -> 0.596
round(months.total["expected_failures"], 3)  # -> 0.622
round(months.total["expected_cost"])  # -> 2988
months.total["cost_low"], months.total["cost_high"]  # (0.0, 4800.0)
```

In words: there is a 60% chance the ring fails at least once by 1
December 2027. Expect 0.62 failures, which comes to about $2,990. The
likely range is no failure to one failure, so $0 to $4,800 (90% of
outcomes). Month by month the numbers are small, about 0.05 failures
(roughly $250) in a full month:

```python
[round(float(c)) for c in months.expected_cost[:3]]  # [105, 227, 217]
```

With `discount=`, each period also has its expected cost as a present
value. An expected cost accrues as the part runs, and each part of it is
discounted from when it is expected to fall: an integral over the
forecast, worked out until its error estimate is small. `npv_precision`
is that estimate plus how far the expected cost itself can be from the
true one (the expected failures are worked out on a grid).

```python
worth = failures_by_period(ring, usage, "month", age=5200.0, discount=0.07)
round(worth.npv)  # -> 2883
worth.npv_precision < 0.001 * worth.npv  # True
```

`npv_tolerance` (0.001 by default) sets how close each period's present
value is worked out, as a share of itself, and so how small
`npv_precision` is as a share of `npv`. `expected_cost` and its ranges
(`cost_low`, `cost_high`) stay undiscounted: the present values are
`expected_npv` and `npv`.

The present values have ranges of their own:
`npv_low` and `npv_high` by period, and `total["npv_low"]` and
`total["npv_high"]` for the whole forecast, the 5th and 95th
percentiles. They are simulated (10,000 runs by default, `mc_samples=`;
give a `seed=` to repeat them), each failure's cost discounted from the
moment it falls, and each run weighted by the exact chance of its number
of failures, so a month whose chance of a failure is under 5% has a 95th
percentile of exactly 0, as `cost_high` does.

```python
spread = failures_by_period(ring, usage, "month", age=5200.0,
                            discount=0.07, seed=1)
spread.total["npv_low"]  # -> 0
round(spread.total["npv_high"], -1)  # -> 4780
```

The 95th percentile is one failure early in December, discounted: two
failures (2.6%) are worth more than one ever is, and a single failure
before 4 December has the rest of the 5%.

`for_ever=True` adds what the part is worth for ever: the window, then
the discounted long run past it, where the duty plan keeps a steady pace
(one part with no end, no season, nothing specific after the window).
Past the window each failure is discounted from when the plan's own runs
bring it: a roster of four weeks on and four off runs sooner than its average
pace would, or later. A plan's cycles are followed until they come round
together. Where that takes centuries (a 200-day roster with a shut every
July), a stretch of them is taken to repeat, the precision says how far that
can move the answer, and a warning says so if it is over 0.1%.

```python
ever = failures_by_period(ring, usage, "month", age=5200.0, discount=0.07,
                          for_ever=True)
round(ever.total["npv_for_ever"])  # -> 37487
round(ever.total["npv_precision_for_ever"], 2)  # -> 0.02
```

One part rarely fails in a given month, so the monthly figures become
useful once you add them up over many positions. The expected values
add up; the ranges do not, so `total` gives the whole forecast's own
range.

How it is worked out: each period's end becomes operating time since the
forecast starts (`usage.model_time`). The part is then asked about those
windows: `NonRepairable.cost_by_window` gives the expected failures, cost
and range for each period, and `NonRepairable.failures` gives the chance
of at least one failure. A policy goes in as those methods take it:
`every=6000.0, resets=True` for age replacement, or a `calendar=` built
from dated shuts (below). The planned replacements then have a range as
the failures do (`planned_low`, `planned_high`), and so have the parts a
period takes, for both together (`replacements_low`, `replacements_high`:
not the sum of the other two). The part's `age` is its age when the forecast
starts. The model's unit comes from its label (`unit="h"` on the
surpyval model), or from `unit=`. With neither, it is taken as hours and
the notes say so.

### Is a replacement task worth it?

A task's cost is only worth paying for what it prevents. `task_value`
values a task against not doing it: the part's cost with the task, without
it, and the difference, by period. Say every 6-monthly service fits a new
wear ring for $600:

```python
from repyability.schedule import Recurrence, Replaces, Task, task_value

new_ring = Task("new wear ring",
                every=Recurrence.every(6, "months", "2026-12-01"), cost=600.0)
worth = task_value(new_ring, Replaces(ring), usage, age=5200.0, discount=0.07)
[str(d) for d in worth.dates]  # ['2026-12-01', '2027-06-01']
round(worth.total["with_task"])  # -> 1517
round(worth.total["without_task"])  # -> 2883
round(worth.total["value"])  # -> 1366
round(worth.total["failures_avoided"], 3)  # -> 0.549
```

`Replaces(ring)` says what the task does: it puts a new ring in every
time it is done, whatever the ring's age. A failure in between is
replaced too and does not move the service dates. Without the task, the
ring runs to failure from the same age over the same dates (`with_words`
and `without_words` say so). `value` is `without_task - with_task`, so a
positive value means the task pays. Here it does: the ring is old, and
the first service replaces it in two weeks. Each failure's cost is
discounted as `failures_by_period` discounts it, and `precision` is how
far the value can be from the true one; the task's own cost is
discounted from the day it is done. With no `discount` the numbers are
plain expected costs ($1,550.82 against $2,987.56).

A new part that can be dead on arrival (a life with `f0`) fails on the day
it is put in, whether or not the plant runs that day: one changed on a
Saturday is found, replaced and paid for on the Saturday. So it is with
`Inspects` and `Services` too, for `failures_by_period` and `task_value`
alike: each part put in comes after `f0 / (1 - f0)` that fail there and
then, on average, each a failure paid for.

The task's `cost` is the planned ring's price. A task with no cost takes
the part's `planned_cost`. If both are given and differ, the call is
refused, naming the two numbers. A task by use (`every=Usage(2000,
"hours")`) is done when the meter reaches its reading.

`for_ever=True` adds the replacement's value for ever, and what it costs a
year in the long run: see [below](#a-task-for-ever-and-its-cost-a-year).

### What still fails between the services, by month

A service that fits a new part leaves the failures in between, few just
after it and more as the next comes near. `failures_by_period` takes the
same `Replaces`, with the task for its dates:

```python
left = failures_by_period(Replaces(ring), usage, "month", task=new_ring, age=5200.0)
[round(float(n), 3) for n in left.expected_failures[:7]]  # [0.022, 0.0, 0.001, 0.003, 0.005, 0.007, 0.009]
[round(float(n)) for n in left.expected_planned[:7]]  # [0, 1, 0, 0, 0, 0, 0]
round(left.total["probability"], 3)  # -> 0.071
left.total["replacements_low"], left.total["replacements_high"]  # (2.0, 3.0)
round(left.total["expected_cost"], 2)  # -> 1550.82
left.total["cost_low"], left.total["cost_high"]  # (1200.0, 6000.0)
```

The two services take a ring each, for certain. One fails in between 7
times in 100, and a third ring in the store covers it. A service's ring is
in the month the service is dated in, and its price is in these costs: it
is the task's own, the money [`work_by_period`](#work-by-period) adds up,
so count it once. The expected numbers are those of `task_value`. The dates
are followed wherever the task's rule, its visits and a limit by use put
them; `every=5000.0, resets=False` is for replacements evenly apart in
running hours. In model time the same is
[`replace_at=`](maintenance.md#from-the-parts-state-options-delays-and-renewals-nonrepairable).

### Is a test of a hidden failure worth it?

A test of a protective device (a trip, a relief valve, a standby pump's
start) replaces nothing and prevents no failure. What it buys is time: a
device that has failed without anyone knowing is found and repaired at
the next test, instead of sitting failed until it is needed. `Finds`
says that is what the task does. Say a trip fails hidden at 0.1 a year
and is tested every 6 months at $400; a repair costs $3,000; the event
it protects against comes once in 2 years and costs $250,000 if the trip
is failed then:

```python
from repyability.schedule import Finds, UsageForecast

trip = NonRepairable(surv.Exponential.from_params([0.1]))  # per year
trip_test = Task("trip test",
                 every=Recurrence.every(6, "months", "2027-01-01"), cost=400.0)
years = UsageForecast.calendar("2026-11-16", "2029-11-16")
does = Finds(trip, demand_rate=0.5, consequence_cost=250_000.0,
             repair_cost=3_000.0)
tested = task_value(trip_test, does, years, unit="years", discount=0.07)
round(tested.total["found"], 3)  # -> 0.228
round(tested.total["unavailability_with"], 4)  # -> 0.0213
round(tested.total["unavailability_without"], 4)  # -> 0.0894
round(tested.total["failures_avoided"], 3)  # -> 0.102
round(tested.total["value"], -2)  # -> 19800.0
```

The trip's life is in calendar years, so the forecast is
`UsageForecast.calendar` and `unit="years"`; a device whose life is in
running hours takes a duty plan's forecast, and demands then come only
while it runs (`demand_rate` is per unit of the device's own time). With
the task, the cost is the tests, the repairs of what they find, and the
demands that meet the trip failed. Without it the trip is never tested.
The result's "failures" are those demands (and, where a test takes the
trip off line, the demands that come then): here the tests avoid about
0.1 of them over three years, and are worth about $19,800 today.
`found` is the failures the tests find, and `unavailability_with` and
`unavailability_without` are the trip's mean unavailability in each
period (and over the whole forecast in `total`).

By default, a demand that meets the device failed also shows the
failure, which is repaired then. That is what happens without the task,
too: a failure stays until a demand finds it. With
`demands_reveal=False`, only a test finds a failure, as
[`failure_finding`](maintenance.md) has it, so never tested, a failure
is for good. By default tests and repairs take no time and a test never
misses, and the device is taken to be working when the forecast starts.
The task's `cost` is one test's. `precision` includes the error of the
numerical solution, and `period_precision` is how far any one period's
value can be out. In model time, with the tests at any list of times,
`failure_finding_window` gives the same numbers.

A test that sees only some failures takes `coverage=` (0.9: the rest are
of a kind no test finds, and wait for a demand), and one that takes the
device off line `duration=` (in the device's unit; it does not age then,
and a demand then costs the consequence):

```python
partial = Finds(trip, demand_rate=0.5, consequence_cost=250_000.0,
                repair_cost=3_000.0, coverage=0.9, duration=2 / 8766)
worse = task_value(trip_test, partial, years, unit="years", discount=0.07)
round(worse.total["value"], 2)  # -> 17401.15
```

### Is an inspection for a warning worth it?

Many failures give a warning first: a rise in vibration, a hot spot, a
crack. If an inspection finds it, the part is changed at a planned
price before it fails; the time from the warning to the failure is the
P-F interval. `Inspects` says that is what the task does. Say a fan
bearing on the pump's weekday shifts fails at random about once in
10,000 running hours, at $12,000 (the damage and the lost output); its
vibration rises 240 running hours before it fails; the monthly round
($150) finds a rise that is there 8 times in 10, and changing the
bearing then costs $2,000:

```python
from repyability.schedule import DutyPlan, Inspects, Shifts

fan_bearing = NonRepairable(surv.Exponential.from_params([1e-4]),
                            planned_cost=2_000.0, unplanned_cost=12_000.0)
round_ = Task("vibration round",
              every=Recurrence.monthly(weekday="Mon", nth=1), cost=150.0)
shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
    "2026-11-16", "2029-11-16", readings={"hours": 0.0})
does = Inspects(fan_bearing, pf_interval=240.0, detection_probability=0.8)
worth = task_value(round_, does, shifts, unit="hours", discount=0.07)
round(worth.total["found"], 3)  # -> 0.683
round(worth.total["failures_avoided"], 3)  # -> 0.667
round(worth.total["value"], -1)  # -> 1120.0
```

Without the round the bearing runs to failure. With it, the cost is the
rounds, the bearings changed on a warning (`found`, by period and in
`total`) and the failures left: over three years the round avoids two
thirds of a failure and is worth about $1,120 today. A bearing changed
on a warning starts a new life, so the round finds a little more than
it avoids. The P-F interval is on the part's clock (its operating
time), a round finds a warning with the same chance each time, and a
change takes no time; rounds while the pump stands are one inspection of
it. The part's failures are worked out on a grid: `precision` includes
its error over the whole forecast, and `period_precision` is how far any
one period's value can be out. In the long run, for one even interval,
[`on_condition`](maintenance.md) gives the rates.

### What an inspection leaves to do, by month

Once the round stays, the work it leaves has to be planned. A bearing
changed on a warning is a booked job; one that fails is a call-out; and
both come out of the store. `failures_by_period` takes the same
`Inspects`, with the task for its dates:

```python
left = failures_by_period(does, shifts, "year", task=round_)
[str(d.date()) for d in left.starts]  # ['2026-11-16', '2027-01-01', '2028-01-01', '2029-01-01']
[round(float(n), 2) for n in left.expected_planned]  # [0.02, 0.23, 0.23, 0.21]
[round(float(n), 2) for n in left.expected_failures]  # [0.04, 0.19, 0.19, 0.17]
left.replacements_high.tolist()  # [1.0, 2.0, 2.0, 2.0]
```

A full year has 0.23 changes on a warning (`expected_planned`) and 0.19
failures, and takes at most two bearings (90% of outcomes, two-sided). For
the three years together, `total` has the chance of each number:

```python
[round(p, 3) for p in left.total["planned_probabilities"][:3]]  # [0.502, 0.349, 0.118]
[round(p, 3) for p in left.total["failure_probabilities"][:3]]  # [0.557, 0.325, 0.096]
round(sum(left.total["replacement_probabilities"][:4]), 3)  # -> 0.959
round(left.total["expected_cost"])  # -> 8411
left.total["cost_low"], left.total["cost_high"]  # (0.0, 26000.0)
```

So half the time no round ever finds a warning, and three bearings in the
store last the three years with a chance of 96%. A change belongs to the
month its round is dated in, a day the pump stands included. The rounds'
own cost is certain and is the task's, so it is not in these costs
([`work_by_period`](#work-by-period) adds it up). The expected numbers are
those of `task_value`, and `discount=` gives present values and their
ranges as above.

### Is a service worth it?

A service (lubricate, adjust, clean, overhaul) neither replaces the unit
nor tests it, and what it does to the failure rate is not known from the
task. By default `task_value` takes it as having **no effect**: the
service is an accepted cost, and its value is minus its cost's present
value, worked out exactly. Say a gearbox, 4,000 h old and running around
the clock, is serviced every 3 months for $800:

```python
from repyability.maintenance import Prices, Restoration, UnitPlan
from repyability.schedule import Services

gearbox = UnitPlan(surv.Weibull.from_params([8760.0, 3.0]), "instant",
                   prices=Prices(repair=12000.0))
service = Task("gearbox service",
               every=Recurrence.every(3, "months", "2027-04-01"), cost=800.0)
year = UsageForecast.calendar("2027-01-01", "2028-01-01")
cost_only = task_value(service, Services(gearbox), year, age=4000.0,
                       discount=0.07)
round(cost_only.total["value"], 2)  # -> -2320.95
```

A benefit is credited only when you state what a service does. If the
fit of the gearbox's history (surpyval's `GeneralizedRenewal`) says each
service leaves 60% of its virtual age, give that restoration:

```python
restored = Services(gearbox, Restoration(q=0.6))
fitted = task_value(service, restored, year, age=4000.0, discount=0.07)
round(fitted.total["value"], 2)  # -> 3260.02
```

The gearbox's age at any time says how likely it is to have failed, so the
value is worked out, and two plans can be compared to the dollar. A service
every two months is worth more than one every three, and one every month is
not:

```python
def worth(months):
    every = Recurrence.every(months, "months", "2027-01-01")
    task = Task("gearbox service", every=every, cost=800.0,
                last_done="2027-01-01")
    return task_value(task, restored, year, age=4000.0, discount=0.07)


[round(worth(months).total["value"]) for months in (1, 2, 3, 4, 6)]
# -> [2629, 4196, 3260, 2324, 1134]
```

The effect is the plan's own task effect, a `Restoration` (Kijima I or
II: 0 as new under Kijima II, 1 no effect, which is then valued exactly
as the default, above 1 a service that does harm; or a virtual age to
restore to, or a fitted process). A `Condition(life, fresh=, stale=,
lasts=)` instead takes a regression life fitted with a "serviced or
overdue" covariate, at `fresh` for `lasts` after each service. The plan
must hold no preventive task of its own. The unit's ages are in operating
time: `age=`, and an age to restore to.

The value is worked out for a unit put right in no time, by a new one or in
place (`ImperfectRepair(q=1)`). With a `Condition`, or with repairs that take
time or restore the unit partly, the plan's one-node diagram is simulated
instead, with the service on its dates and without it, from one seed, so
both see the same failures until a service changes them; each run is priced
with the plan's prices, by period. `method` is then `"simulated"`, and
`value_lower` and `value_upper` are the value's 90% interval
(`confidence=`), by period and in `total`. Giving `mc_samples=` or `seed=`
asks for the simulation of any of them:

```python
runs = task_value(service, restored, year, age=4000.0, discount=0.07,
                  mc_samples=1000, seed=4)
runs.method  # -> 'simulated'
round(runs.total["value_lower"], -1)  # -> 3240.0
round(runs.total["value_upper"], -1)  # -> 4080.0
```

The same question can be asked as one JSON document, with the effect as
plain data: `value_plan`'s `"task_value"` analysis (see
[One call, as JSON](costs.md#one-call-as-json)).

### A service that is overdue

Many services make a unit no younger. An oil change, a greasing or a clean
screen keeps it on the life it was found to have, as that life was fitted to
units looked after so; what costs money is to be late. A `HazardRatio` says
how much more often the unit fails while the service is overdue, and how
long after a service it is. The gearbox's life is that of gearboxes on new
oil each quarter, 2,208 h at the most, and on older oil one fails 2.5 times
as often. What does an oil change every 6 months save?

```python
from repyability.schedule import HazardRatio

oil = HazardRatio(2.5, overdue_after=2208.0)
half_yearly = Task("oil change", last_done="2027-01-01", cost=800.0,
                   every=Recurrence.every(6, "months", "2027-07-01"))
late = task_value(half_yearly, Services(gearbox, oil), year, age=4000.0)
round(late.total["failures_with"], 3)  # -> 1.435
round(late.total["failures_without"], 3)  # -> 1.49
round(late.total["value"], 0)  # -> -138.0
```

It does not pay: a gearbox that fails is replaced by one that comes on new
oil, so old oil brings a failure forward more than it adds one. Every
quarter it does:

```python
quarterly = Task("oil change", last_done="2027-01-01", cost=800.0,
                 every=Recurrence.every(3, "months", "2027-04-01"))
kept = task_value(quarterly, Services(gearbox, oil), year, age=4000.0).total
round(kept["value"], 0)  # -> 1695.0
most = (kept["value"] + kept["task_cost"]) / kept["count"]
round(most, 0)  # -> 1365.0
```

`most` is the most a change is worth paying for: what the changes save, over
their number. Nothing is simulated: the dates say when the gearbox is
overdue, so its failures are worked out as any part's are. By month, and
with ranges, they are [`failures_by_period`](#what-a-service-does-not-prevent-by-month)'s,
which takes the same `Services`.

- `overdue_after` is in the life's own running time, and holds any grace: a
  service every 500 h that may be 10% late is overdue after 550 h. Sooner
  than that, a service is credited with nothing.
- What the unit had run since its last service when the forecast starts is
  worked out from the task: its `last_done_reading`, or its `last_done` by
  the duty plan. Give `since=` where the task holds neither; with nothing
  given the service is taken as just done, and the notes say so.
- A unit put in new comes serviced. A repair in place is no service, and
  leaves the unit as overdue as it was.
- One task's effect is worked out at a time.

### A task for ever, and its cost a year

A window can end at a bad moment for a task: just after a new part went in,
or before an ageing one starts to fail. `for_ever=True` takes the task on
past the forecast, by its own dates and on the same duty. The trip test, at
7% a year:

```python
finds = Finds(trip, demand_rate=0.5, consequence_cost=250_000.0,
              repair_cost=3_000.0)
ever = task_value(trip_test, finds, years, unit="years", discount=0.07,
                  for_ever=True)
round(ever.total["with_task_for_ever"])  # -> 57603
round(ever.total["without_task_for_ever"])  # -> 280035
round(ever.eac_for_ever["with_task"])  # -> 3897
round(ever.eac_for_ever["without_task"])  # -> 18947
```

Tested, the trip costs $57,603 for ever in today's money, and never tested
$280,035. `eac_for_ever` has the steady amounts a year worth the two. Leave
the discount out, and it is what each costs a year in the long run, which
settles how often to do the task:

```python
def a_year(months):
    test = Task("trip test", cost=400.0,
                every=Recurrence.every(months, "months", "2027-01-01"))
    value = task_value(test, finds, years, unit="years", for_ever=True)
    return round(value.eac_for_ever["with_task"], -1)


[a_year(months) for months in (3, 6, 12)]  # [3380.0, 3930.0, 5850.0]
```

A test every quarter costs less than one every half year. For the pump's
ring it is the other way: every 6 months pays, and every 12 pays more.

```python
def ring_a_year(months):
    fit = Task("new wear ring", cost=600.0,
               every=Recurrence.every(months, "months", "2026-12-01"))
    value = task_value(fit, Replaces(ring), usage, age=5200.0, for_ever=True)
    return round(value.eac_for_ever["with_task"])


[ring_a_year(months) for months in (6, 12, 18)]  # [1446, 1263, 1506]
```

A replacement leaves a new part, so its value is a sum over its dates. After
a test, an inspection or a service, what a date costs depends on the ones
before it: the forecast is taken further, with the duty and the task going
on, until the dates cost the same a year wherever they are taken, and they
then go on without end. The last date reached is in the notes, and how
far the value can be out in `"npv_precision_for_ever"` (or
`eac_for_ever["precision"]`). Where that is more than 0.1% of what either side
costs, a warning says so. Nothing is simulated, so a service whose
failures have to be is refused.

The duty must keep a steady pace past the forecast (no season, no part of the
plan that ends), and the task must go on: one on dates that end, or by use,
is refused. A unit repaired in place that wears out fails more and more often
if it is never serviced, so it has no cost a year in the long run; at a
discount, its costs for ever still come to a sum.

### What a service does not prevent, by month

Once the service stays, its cost is certain. The failures it does not
prevent are not, and it is those the budget needs a range for.
`failures_by_period` takes the same `Services`, with the task for its
dates:

```python
left = failures_by_period(Services(gearbox, Restoration(q=0.6)), year, "quarter",
                          task=service, age=4000.0)
[round(float(n), 3) for n in left.expected_failures]  # [0.224, 0.166, 0.142, 0.133]
round(left.total["expected_failures"], 3)  # -> 0.665
[round(p, 3) for p in left.total["failure_probabilities"][:3]]  # [0.405, 0.526, 0.067]
round(left.total["expected_cost"])  # -> 7978
left.total["cost_low"], left.total["cost_high"]  # (0.0, 24000.0)
```

The year has no failure with a chance of 41%, and at most two (90% of
outcomes, two-sided), which cost $24,000. A failure here puts in a new
gearbox. One repaired in place stays as old as it was, and fails more
often:

```python
from dataclasses import replace

from repyability.maintenance import ImperfectRepair

in_place = replace(gearbox, imperfect_repair=ImperfectRepair(q=1.0))
year_in_place = failures_by_period(Services(in_place, Restoration(q=0.6)), year,
                                   "quarter", task=service, age=4000.0).total
round(year_in_place["expected_failures"], 3)  # -> 0.903
year_in_place["failures_low"], year_in_place["failures_high"]  # (0.0, 3.0)
```

A service that keeps the unit on its life is given as the
[`HazardRatio`](#a-service-that-is-overdue) above. The gearbox repaired in
place, with its oil changed every 6 months, is overdue in the second and the
last quarter:

```python
overdue = failures_by_period(Services(in_place, oil), year, "quarter",
                             task=half_yearly, age=4000.0)
[round(float(n), 3) for n in overdue.expected_failures]  # [0.253, 1.279, 0.884, 3.357]
overdue.total["failures_low"], overdue.total["failures_high"]  # (2.0, 10.0)
```

`age` is the unit's virtual age as the forecast starts: less than the
hours it has run, where past services took some of them away. With no
effect stated, the failures are those of the unit left alone, and a note
says so. The services' own cost is the task's, so it is not in these costs
([`work_by_period`](#work-by-period) adds it up), and `discount=` gives
present values and their ranges as above. Nothing here is simulated but
those ranges. What cannot be worked out this way, such as a repair that
takes time or that restores the unit only partly, is refused, and the
message names what does it by simulation.

### A system, by month

A `RepairableRBD` runs on calendar time: its blocks' `"duty"` puts
running hours onto that clock. So `events_by_period` turns each period's
end into the real time since the forecast starts. With a failure rate
of one per 2,000 hours, January 2027 (744 h) expects 0.372 failures:

```python
from repyability import RepairableRBD
from repyability.schedule import UsageForecast, events_by_period

rbd = RepairableRBD(
    [("s", "pump"), ("pump", "t")],
    {"pump": {"reliability": surv.Exponential.from_params([1 / 2000.0]),
              "repairability": "instant"}},
)
year = UsageForecast.calendar("2027-01-01", "2028-01-01")
by_month = events_by_period(rbd, year, unit="hours")
round(float(by_month.events.system_failures[0]), 3)  # -> 0.372
```

`events` holds `expected_events_by_window`'s answer, which is exact.
`cost=True` adds `cost_by_window`: each period's mean cost is exact, and
its range is simulated. With `cost=True, discount=0.07` each period also
has `expected_npv`, its expected cost as a present value, with `npv` and
`eac`; `cost` (its mean and range) stays the cost as it falls, not
discounted, as `failures_by_period`'s `expected_cost` does. This is exact
too: the diagram's clock is calendar time, so the yearly rate is one
continuous rate on it, which `RepairableRBD.expected_cost(discount_rate=)`
takes.

The present values' range is simulated, in the runs behind the costs'
range, with each cost discounted from when it falls in the run: `npv_low`
and `npv_high` are each period's 5th and 95th percentiles, and `present`
has the runs, for the whole forecast's. Take two pumps in series that each
fail once in ten years, at $12,000 a failure:

```python
pump = {"reliability": surv.Exponential.from_params([0.1]),
        "repairability": "instant", "replace_cost": 12_000.0}
line = RepairableRBD([("s", "a"), ("a", "b"), ("b", "t")],
                     {"a": pump, "b": pump})
budget = events_by_period(line, year, "quarter", unit="years",
                          cost=True, discount=0.07, seed=1)
round(budget.npv, 2)                       # -> 2319.07
budget.cost.total_percentile(95)           # -> 12000.0
high = budget.present.total_percentile(95)
error = budget.present.total_percentile_error(95)
abs(high - 11_839.96) < 4 * error          # -> True
```

The year has no failure with a chance of 81.9%, and two or more with
1.75%, so one year in twenty costs more than one early failure: $11,840 as
a present value, worked out by hand, where the simulation gives $11,828
with a standard error of $9. The periods' percentiles do not add up to the
forecast's: here each quarter's 95th percentile is $0, as 95.1% of
quarters see no failure.

A diagram the exact methods refuse, such as one with a unit whose services
restore it only partly, has its events, mean costs and present values from
the simulations instead, and `notes` says so. Where the runs do not have
the whole spread of the costs (a cost given as a distribution, which they
take the mean of, or a call-out crew's fee), there is no range of the
present values, and a note says why.

### Shuts on dates

The annual overhaul falls on the first Tuesday of November. The gap
between one and the next is 364 or 371 days, so it is not a fixed
period, and it goes in as given times. To use the dates as cheap
replacement opportunities for a part, lay them on the part's model
time. Pass `usage=` for a life in operating hours, or leave it out for a
life in calendar time:

```python
from repyability import Opportunity
from repyability.schedule import Recurrence

overhaul = Recurrence.yearly(month=11, weekday="Tuesday", nth=1)
shut = Opportunity.from_recurrence(
    "overhaul", overhaul, "2026-11-16", "2027-11-30", usage=usage
)
shut.dates  # (4016.0,)
```

To put the overhaul on a diagram as a shutdown, use `shutdown_spec`. Its
times are on the diagram's clock, which is the real time since the
start date's midnight:

```python
from repyability.schedule import shutdown_spec

spec = shutdown_spec(overhaul, "2026-11-14", "2029-12-31", duration=48.0, at="06:00")
spec["times"]  # [8478.0, 17382.0, 26118.0]
```

`RepairableRBD(..., shutdowns={"overhaul": spec})` takes it. Shuts at
given times are valued over a horizon, exactly where the blocks worked
on in them are renewed (`expected_npv`, `expected_cost`), and simulated
(`cost()`, `availability()`); they end, so the long-run methods refuse
such a diagram with a message that says so.

### Changed at a stop only if it has run enough

A line stops on the first Saturday of each quarter. Its pump runs weekday
shifts, and at a stop the pump's seal is changed if it has run 1,500 hours
by then; if not, it is left until the next. `"older_than"` is the age, and
`"basis"` says what it is counted in:

```python
import surpyval as surv
from repyability import RepairableRBD
from repyability.schedule import (
    CalendarContext, DutyPlan, Recurrence, Shifts, UsageForecast,
    events_by_period, shutdown_spec,
)

begins, ends = "2027-01-01", "2028-01-01"
first_saturday = Recurrence.monthly(weekday="Sat", nth=1, every=3, anchor=begins)
stops = shutdown_spec(first_saturday, begins, ends, duration=4.0, at="06:00")
on_shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(begins, ends)
the_year = CalendarContext(
    UsageForecast.calendar(begins, ends), duty={"pump": on_shifts}
)

def seals_changed(basis):
    pump = {
        "reliability": surv.Weibull.from_params([4000.0, 3.0]),  # running hours
        "repairability": "instant",
        "preventive": {"shutdown": "stop", "older_than": 1500.0, "basis": basis},
    }
    line = RepairableRBD(
        [("in", "pump"), ("pump", "out")], {"pump": pump}, shutdowns={"stop": stops}
    )
    quarters = events_by_period(
        line, the_year, period="quarter", mc_samples=1000, seed=1
    )
    return quarters.events.node_preventive["pump"].round(1).tolist()

seals_changed("operating")   # -> [0.0, 0.0, 0.9, 0.1]
seals_changed("calendar")    # -> [0.0, 1.0, 1.0, 1.0]
```

The seal has run 1,056 hours by the stop in April and stays, 2,096 by the
one in July and is changed (unless a failure on the way has put in a newer
one), and 1,040 more by October. Counted on the calendar, which is the
default, 1,500 hours are nine weeks: the seal is changed at every stop but
the one in the first week. On a duty plan the changes are simulated, as
here. For a pump that runs a fixed share of the time (`"duty": 0.48`) they
are worked out, by either count.

### Two clocks

Some lives are fitted on two clocks, such as running hours and starts
(surpyval's `EquivalenceModel`). The plan supplies the rate between
the two clocks: `usage.rate("starts", per="hours")` is 0.0625 for the
weekday pump (one start for each 16-hour run). `usage.life_at_usage(model)`
passes that rate to `model.at_usage` and returns a life in hours. A model
that is not a life on two clocks is refused.

### Two limits, and the one doing nothing

When a task has two limits and one of them never sets a date in the
period, `TaskDue.notes` says how far behind it was. For a generator
running 15 hours a month with an oil change every 250 hours or 12
months, the note reads: "The limit "every 250 hours" set none of the
dates: when the task was first due (2027-11-14, by the other limit), it
would not have been reached until 2028-04-04, about 4.7 months later."
