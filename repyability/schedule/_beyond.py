"""What lies past a forecast: the discounted long run of a part where its
duty keeps a steady pace (UC-87 of this package's ``README.md``).

A forecast values its dated window exactly (``failures_by_period``'s
present values). Past its end the duty plan goes on as it is, and where
it keeps a steady pace (one part with no end, no season, no specific part
or outage past the window) the part's clock runs at that pace's average:
``pace`` units of operating time a second, so a yearly rate is a rate
``r`` per unit of operating time. How far the plan's moments are from
that average (``lag``, the most a moment is ahead of or behind it over
four years of the plan) bounds what the average can move a cost's
present value by, ``exp(r_s lag) - 1`` of it.

Run to failure from the window's end, a part's discounted cost is that
of the first failure after it, then a renewal from new. With ``W`` the
time from the end ``Y`` (operating time) to the next failure, the
expected discounted cost is ``cu E[exp(-r W)] / (1 - L)``, ``L`` the
discounted chance of a new part's life (``1 - r G(0)``, Laplace's
transform of its life), and ``W`` survives ``x`` past ``Y`` when the
part in at ``Y`` (the first, from ``age``, or one renewed at ``u``)
survives to ``Y + x``::

    E[exp(-r W)] = 1 - r [G(age + Y) / R(age) + int_0^Y G(Y - u) dM(u)]

with ``G(b) = int_0^inf exp(-r x) R(b + x) dx`` and ``M`` the window's
expected failures (``NonRepairable.failures`` from ``age``).

A replacement on dates leaves a new part, so its value for ever is a sum
over the dates. A test, an inspection or a service leaves a unit at an age
(UC-121 to UC-123), and what a date costs depends on the ones before it.
But a unit forgets its start, and the dates and the duty repeat: in the
end so many dates in a row cost the same a year wherever they are taken.
``repeated`` takes the forecast further, the duty plan and the task going
on as they are, values it as the window is valued, and goes on for ever at
what its last dates cost a year. How many dates repeat, and how far is far
enough, are shown and not assumed: see ``_steady`` and ``_settling``. The
dates themselves are known however far on (``_Coming``).
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Callable, NamedTuple, Optional, Tuple

import numpy as np

from . import _discount
from ._does import done_instants
from ._on_dates import dead_first
from ._recurrence import Recurrence

#: The grid ``int G(Y - u) dM(u)`` is summed on, and again on half of it
#: for its error estimate.
GRID = 2048


#: What a cost for ever is worked out to, as a share of it: the forecast
#: is taken further until it is.
SETTLED = 1e-4
#: The most it may be out where the forecast can be taken no further.
CLOSE = 1e-3
#: The years after which weekdays fall on the same dates again.
CYCLE = 28.0
#: Stretches of dates no further apart than this, a tenth of a day in years,
#: are as long as each other: the clocks may change in one of them.
_SAME = 0.1 / _discount.DAYS_A_YEAR
#: The fewest of a task's dates past the forecast that say anything of its
#: long run.
FEWEST = 8

_YEAR = _discount.DAYS_A_YEAR * 86400.0


class Spent(NamedTuple):
    """What the two sides of a task's value, with the task and without it,
    cost on a longer forecast."""

    #: Each side's cost in each stretch between the dates, the task's own
    #: with it: as present values with a discount.
    costs: np.ndarray
    #: What the side without the task costs a year in the long run, where
    #: that is known.
    known: Optional[float] = None
    #: How far the present values may be out, in all.
    halved: float = 0.0
    #: How far what the two cost between any two dates may be out,
    #: undiscounted.
    off: float = 0.0


class Repeated(NamedTuple):
    """What the two sides of a task's value come to past the forecast's end
    (``repeated``)."""

    #: With the task, without it: all of it for ever as a present value, or
    #: with no discount what it costs a year in the long run.
    costs: np.ndarray
    #: How far the two may be out, in all.
    error: float
    #: The last date the forecast was taken to.
    to: date


def longer(usage, years: float):
    """``usage`` taken ``years`` past its end, its duty plan going on."""
    return usage.plan.forecast(
        usage.start,
        usage.end + timedelta(days=years * _discount.DAYS_A_YEAR),
        readings=usage.readings or None,
        read_at=usage.read_at,
    )


class _Coming(NamedTuple):
    """When a task's dates fall, in years: those a forecast is taken to
    (``since``), and from the last of them on (``ahead``), of which the
    first ``many`` are what repeats, ``CYCLE`` years of them."""

    since: np.ndarray
    ahead: np.ndarray
    many: int
    rate: float

    @classmethod
    def of(cls, since: np.ndarray, dates: np.ndarray, rate: float):
        ahead = np.append(since[-1], dates[dates > since[-1]])
        many = int(np.searchsorted(ahead, since[-1] + CYCLE - _SAME))
        return cls(since, ahead, many, rate)

    def a_year(self, a_year: np.ndarray, n: int) -> Tuple[float, float]:
        """What the dates ahead cost a year (a discounted year with a
        discount), and how far ``apart`` that is from sure: from
        ``a_year``, of each stretch of ``n`` dates so far.

        Its later half says what a stretch costs by how long it is, on a
        line: the first Mondays of four quarters take in 52 weeks or 53. The
        stretches ahead then cost what theirs do, the last one's distance
        from the line kept. One longer or shorter than any seen may cost
        anything in proportion."""
        if self.ahead.size < self.many + n:
            return 0.0, math.inf
        late = slice(a_year.size // 2, None)
        spans = (self.since[n:] - self.since[:-n])[late]
        rates = a_year[late]
        level, slope = float(rates[-1]), 0.0
        middle = float(spans.mean())
        if np.ptp(spans) > _SAME:
            costs, off = rates * spans, spans - middle
            slope = float(off @ costs / (off @ off))
            level = float(costs.mean())

            def line(x):
                return (level + slope * (x - middle)) / x

        else:

            def line(x):
                return np.full(np.shape(x), level)

        off_line = rates - line(spans)
        ahead = self.ahead[n:] - self.ahead[:-n]
        cycle = ahead[: self.many]
        beyond = np.maximum(cycle - spans.max(), spans.min() - cycle)
        beyond = np.where(beyond > _SAME, beyond, 0.0).sum() / cycle.sum()
        costs_ahead = line(ahead) + off_line[-1]
        long_run = float(costs_ahead[: self.many] @ cycle / cycle.sum())
        apart = float(np.ptp(off_line)) + abs(long_run) * float(beyond)
        if not self.rate:
            return long_run, apart
        # Each stretch in its turn, and then the average.
        left = np.exp(-self.rate * (self.ahead[::n] - self.ahead[0]))
        each = -np.diff(left)
        found = costs_ahead[::n][: each.size] @ each + long_run * left[-1]
        return float(found), apart


def _steady(
    by: np.ndarray, years: np.ndarray, off: np.ndarray, coming: _Coming
) -> Tuple[float, float, float]:
    """What a side comes to cost a year, ``by`` having been spent by each of
    the task's dates, ``years`` from the start (discounted years with a
    discount): ``(a year, apart, error)``.

    Where the dates and the duty repeat every ``n`` dates, any ``n`` of them
    in a row cost the same a year once the unit has forgotten its start, but
    for how long they take, and as many of the dates ahead cost as they do
    (``_Coming.a_year``). Which ``n``, and whether there are dates enough to
    see it, is found from what they cost: each ``n`` up to a quarter of the
    dates is tried, by how far ``apart`` the later half of the stretches of
    ``n`` dates are, and the one for which they are the least so is taken.
    (A quarter, so that what they are compared over is longer than what is
    left of the dates: a cost that goes on growing is then out by less than
    it has grown.) ``error`` is how far what is spent from its first date
    may be ``off``, a year, which is less over more dates and so counts in
    the choice.
    """
    best = (0.0, math.inf, 0.0)
    for n in range(1, by.size // 4 + 1):
        a_year, apart = coming.a_year(
            (by[n:] - by[:-n]) / (years[n:] - years[:-n]), n
        )
        error = float(off[-1 - n] / (years[-1] - years[-1 - n]))
        if apart + error < best[1] + best[2]:
            best = a_year, apart, error
    return best


def _settling(
    worth: Callable[[bool], Spent],
    edges: np.ndarray,
    rate: float,
    window: np.ndarray,
    dates: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """What each side costs past the first of ``edges`` for ever (a year, at
    no discount), how far the two may be out, and how far they are from
    settled, as a share of what a side costs in all.

    ``worth(other)`` is what they cost between ``edges`` (seconds), of a
    unit that starts at another age with ``other``; ``window`` what each
    cost before them; and ``dates`` the task's, taken a cycle and more past
    the last of ``edges``. A side has settled where its last dates cost the
    same a year as those before them (``_steady``), and as those of a unit that
    started at another age, or as it is known to in the long run.
    """
    since = edges / _YEAR
    factors = np.exp(-rate * since)
    years = -factors / rate if rate else since
    # (All the discounted years left after the last date.)
    left = -float(years[-1]) if rate else 1.0
    coming = _Coming.of(since, dates / _YEAR, rate)
    spent = worth(False)
    off = spent.off * factors
    by = np.cumsum(spent.costs, axis=1)
    a_year, apart, errors = np.array(
        [_steady(b, years, off, coming) for b in by]
    ).T
    if spent.known is not None:
        apart[1] = abs(a_year[1] - spent.known)
    if rate:
        costs = by[:, -1] - by[:, 0] + a_year * left
        whole = window + costs
    else:
        costs, whole = a_year.copy(), a_year.copy()
        if spent.known is not None:
            # Exact, however far its last dates are from it: that they come
            # to it says that the dates have settled.
            costs[1], errors[1], whole[1] = spent.known, 0.0, a_year.max()

    def share() -> float:
        return float(np.max(apart * left / np.maximum(whole, 1e-300)))

    if share() <= SETTLED:
        other = np.cumsum(worth(True).costs, axis=1)
        for i, side in enumerate(other):
            apart[i] += abs(_steady(side, years, off, coming)[0] - a_year[i])
    settled = share()
    if not rate and spent.known is not None:
        apart[1] = 0.0
    error = (float(apart.sum()) + float(errors.max())) * left
    if rate:
        error += spent.halved + float(off[0])
    return costs, error, settled


def repeated(
    task,
    usage,
    discount: Optional[float],
    worth: Callable[..., Spent],
    window: np.ndarray,
    most: int,
    years: float,
) -> Repeated:
    """What each side of ``task``'s value costs past ``usage``'s end, for
    ever: the forecast taken further until each has settled at what it costs
    a year (``_settling``), and that then going on.

    ``worth(longer, done, edges, other)`` is what the two cost on a longer
    forecast between ``edges``, the task done at ``done`` (both in seconds
    from the start), of a unit that starts at another age with ``other``;
    ``window`` is what each costs by ``usage``'s end. ``most`` is the most
    dates the models take, and ``years`` how far to go at first.
    """
    rate = _discount.continuous(discount) if discount else 0.0
    span = usage._end_s - usage._start_s
    found, share = None, math.inf
    while True:
        try:
            on = longer(usage, years)
            ahead = longer(usage, 1.25 * years + CYCLE + 2.0)
        except OverflowError:
            why = "the calendar ends"
            break
        done = done_instants(task, on, [])[2]
        cut = done.size > most
        done = done[: most + 1]
        edges = np.append(span, done[done > span])
        if edges.size > FEWEST:
            try:
                costs, error, share = _settling(
                    lambda other: worth(on, done[:-1], edges, other),
                    edges,
                    rate,
                    window,
                    done_instants(task, ahead, [])[2],
                )
            except NotImplementedError as refused:
                why = str(refused)
                break
            to = usage.start.date() + timedelta(seconds=float(done[-1]))
            found = Repeated(costs, error, to)
            if share <= SETTLED:
                return found
        if cut:
            why = f"{most:,} dates are the most worked out"
            break
        years *= 2.0
    if found is not None and share <= CLOSE:
        return found
    raise NotImplementedError(
        _unsettled(task, discount, None if found is None else found.to, why)
    )


def _unsettled(task, discount, to: Optional[date], why: str) -> str:
    """Why a cost for ever is not given: its dates followed to ``to``."""
    left = (
        "A unit that is never renewed may go on failing more and more often, "
        "and then has no long-run average: with a discount= its costs for "
        "ever come to a sum. Or value the window (for_ever=False)."
        if not discount
        else "Value the window (for_ever=False), or a task done less often, "
        "whose dates reach further."
    )
    return (
        f"for_ever=True needs task {task.name!r} to come to cost the same a "
        "year, and followed "
        + (f"to {to}" if to is not None else "past the forecast")
        + f" it does not yet, to 0.1% ({why}). {left}"
    )


def replaced_at_once(part) -> None:
    """Refuse a part whose replacement takes time, for ever: the long run
    renews it at once at each failure."""
    mean = float(np.ravel(part.time_to_replace.mean())[0])
    if mean != 0.0:
        raise NotImplementedError(
            "for_ever=True takes a part replaced in no time, and this "
            f"part's time_to_replace takes {mean:g} on average (in its "
            "life's unit): its long "
            "run would renew it at once at each failure. Drop "
            "for_ever=True to value the window, or give the part "
            "time_to_replace=None."
        )


def steady_pace(usage, meter: str, scale: float) -> Tuple[float, float]:
    """The duty past ``usage``'s end where it keeps a steady pace: its
    average (units of operating time, the meter's reading over ``scale``,
    a second) and the most a moment of the plan is ahead of or behind
    that average (seconds). Refused, saying why, where it does not."""
    pace, lag, _ = steady_cycle(usage, meter, scale)
    return pace, lag


def steady_cycle(usage, meter: str, scale: float):
    """``steady_pace``'s pace and lag, and the plan's own cycle past the
    end: ``(seconds, operating time)`` from the end over 28 years, which
    repeat (``operating_after``)."""
    plan = usage.plan
    clock_ = usage._clock
    end = clock_.instant(usage.end, "end")
    why = _unsteady(plan, clock_, end, meter)
    if why:
        raise ValueError(
            f"The duty past the forecast's end does not keep a steady pace "
            f"({why}): the discounted long run needs one. Forecast to "
            "where the plan settles, or value the window alone."
        )
    from repyability.maintenance._shutdowns import SPAN_YEARS

    local = clock_.local(end)
    # Over 28 years weekdays fall on the same dates again: a whole number
    # of weeks and of leap years, as the dated policies take a pace.
    ahead = plan.forecast(
        local, local + timedelta(days=round(SPAN_YEARS * 365.25))
    )
    knots, values = ahead._map(meter)
    t = knots - ahead._start_s
    y = (values[0] - float(ahead._at_s(meter, ahead._start_s))) / scale
    inside = (t >= 0.0) & (t <= t[-1])
    t, y = t[inside], y[inside]
    pace = float(y[-1] / t[-1])
    if not pace > 0.0:
        raise ValueError(
            "The duty past the forecast's end runs nothing: there is no "
            "long run to value."
        )
    lag = float(np.max(np.abs(y / pace - t)))
    return pace, lag, (t, y)


def operating_after(cycle, seconds: np.ndarray) -> np.ndarray:
    """The operating time from the end to each of ``seconds`` after it,
    through the plan's own cycle repeated."""
    t, y = cycle
    whole = np.floor(np.asarray(seconds, float) / t[-1])
    return whole * y[-1] + np.interp(seconds - whole * t[-1], t, y)


def _unsteady(plan, clock_, end, meter: str) -> str:
    """Why the plan does not keep a steady pace past ``end`` ('' if it
    does)."""
    if plan.season is not None:
        return "it has a season"
    if any(_changes(outage, clock_, end) for outage in plan.outages):
        return "its outages change after it"
    layers = plan._layers(clock_)
    back, spec = layers.get(meter, layers.get("hours", ([], [])))
    if any(b is None or b > end for _, b, _ in spec):
        return "a specific part reaches past it"
    if any(a is not None and a > end for a, _, _ in back):
        return "a part of the plan starts after it"
    going = [(a, b, p) for a, b, p in back if b is None or b > end]
    if not going:
        return "the plan's parts all end by then"
    if len(going) > 1:
        return "another part of the plan starts after it"
    a, b, part = going[0]
    if b is not None:
        return f"{part.describe()} ends"
    if part.season is not None:
        return f"{part.describe()} has a season"
    if any(_changes(w, clock_, end) for w in getattr(part, "windows", ())):
        return f"the days of {part.describe()} change after it"
    return ""


def _changes(window, clock_, end) -> bool:
    """Whether an outage (or a shift's days and times) names a moment past
    ``end``, or its rule a date whose run reaches past it (its end, for
    one): from there on it is not the same year after year."""
    from ._duty import _wall_run

    if len(window) == 2:
        return clock_.instant(window[1], "an outage end") > end
    rule, *times = window
    if not isinstance(rule, Recurrence):
        return False
    named = [*rule.given, *(last for _, last in rule.excluding)]
    if rule.until is not None:
        named.append(rule.until)
    reached = [_wall_run(day, *times)[1] for day in named]
    if rule.anchor is not None:
        reached.append(_wall_run(rule.anchor, *times)[0])
    return any(clock_.wall(moment) > end for moment in reached)


def _tail_g(part, rate: float, ages: np.ndarray) -> np.ndarray:
    """``G(b) = int_0^inf exp(-r x) R(b + x) dx`` at each of ``ages``: the
    part's discounted length from ``b`` (``_options._discounted_length``,
    to where the discount has fallen to ``exp(-REACH)``) times ``R(b)``,
    so nothing is taken as a difference (from new, the length is
    ``G(0)`` itself)."""
    from repyability.maintenance._options import REACH, _discounted_length
    from repyability.non_repairable import _from

    reach = REACH / rate
    out = np.zeros(np.size(ages))
    for i, b in enumerate(np.ravel(ages)):
        alive, _ = _from(part, float(b))
        if alive > 0.0:
            out[i] = alive * _discounted_length(part, float(b), reach, rate)
    return out


def run_to_failure_beyond(part, age: float, end: float, rate: float):
    """The expected cost of ``part`` (run to failure, from ``age`` at 0)
    past the operating time ``end``, discounted to ``end`` at ``rate`` a
    unit of operating time, and how far it may be from the true one:
    ``(value, error)``."""
    from repyability.non_repairable import _from

    cu = float(part.cu)
    R_age, _ = _from(part, age)

    def summed(n: int) -> float:
        u = np.linspace(0.0, end, n + 1)
        # Just after 0 it counts the failures at 0 itself: of a new unit
        # dead on arrival, and of those after it that are too.
        after = np.r_[np.nextafter(0.0, 1.0), u[1:]]
        M = np.asarray(part.failures(after, age=age).expected_failures, float)
        dM = np.diff(M)
        mid = end - (u[:-1] + u[1:]) / 2.0
        G = _tail_g(part, rate, np.r_[mid, age + end, 0.0])
        g_mid, g_end, g0 = G[:-2], G[-2], G[-1]
        kept = g_end / R_age + M[0] * g_end
        waits = 1.0 - rate * (kept + float(dM @ g_mid))
        return cu * waits / (rate * g0)

    fine, coarse = summed(GRID), summed(GRID // 2)
    # The count, off by at most dM anywhere, moves the integral of the
    # decreasing G against it by at most 2 dM G(0) (by parts), and the
    # value by cu r / (r G(0)) times that.
    error = abs(fine - coarse) + 2.0 * cu * part._failures_error(end, age)
    return fine, error


def replacement_beyond(
    part,
    age: float,
    window_times: np.ndarray,
    end: float,
    later: np.ndarray,
    rate: float,
):
    """The expected failure cost past the operating time ``end`` of
    ``part`` replaced at ``window_times`` (in the window) and at
    ``later`` (past it, increasing), and when it fails, discounted to
    ``end`` at ``rate`` a unit of operating time; and how far it may be
    from the true one: ``(value, error)``. The stretch the window's end
    falls in goes on from the window (from new after its last
    replacement, or from ``age`` with none); each later one is from
    new. (As the part runs: one put in on a date and dead on arrival fails
    on that date, ``_on_dates.Renewed``.)"""
    cu = float(part.cu)
    times = np.asarray(window_times, dtype=float)
    cuts = np.sort(times[(times > 0.0) & (times <= end)])
    begun = float(cuts[-1]) if cuts.size else 0.0
    # As ``_on_dates.Renewed``: new from the last replacement, or from 0
    # when one is done at once, else the part from ``age``.
    renewed = cuts.size > 0 or bool(np.any(times <= 0.0))
    first_age = 0.0 if renewed else age
    ends = np.r_[later, np.inf]
    first_end = float(ends[0])
    gaps = np.diff(later)

    from repyability.maintenance._options import _failure_costs

    dead = cu * dead_first(part)

    def running(age: float, lengths: np.ndarray) -> np.ndarray:
        """What it costs as it runs each of ``lengths`` from ``age``."""
        costs = _failure_costs(part, age, lengths, rate)
        if age == 0.0:
            costs[lengths > 0.0] -= dead
        return costs

    # The straddling stretch, from the window's end to the first
    # replacement past it: its failures' cost from ``begun`` (the part
    # from ``first_age``), the part after the window's end discounted to
    # it.
    a, b = end - begun, first_end - begun
    to = running(first_age, np.array([a, b]))
    value = math.exp(rate * a) * float(to[1] - to[0])
    if gaps.size:
        # Each later stretch from new, discounted to its start.
        each = running(0.0, gaps)
        value += float(np.exp(-rate * (later[:-1] - end)) @ each)

    # The counts' own error: each stretch's count is off by at most its
    # grid's, over the longest stretch from new and the straddling one.
    longest = float(gaps.max()) if gaps.size else 0.0
    weights = float(np.sum(np.exp(-rate * (later[:-1] - end))))
    counted = part._failures_error(first_end - begun, first_age) + (
        part._failures_error(longest, 0.0) * weights if longest else 0.0
    )
    return value, 2.0 * cu * counted
