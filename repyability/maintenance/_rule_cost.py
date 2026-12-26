"""What a rule of planned replacements costs, by when each part is put in.

A rule says from which age each opportunity replaces the part, and from
which age it is replaced on any other day. So a part put in at ``s`` is
next replaced as planned at a time the rule fixes, ``pi(s)``, unless it
fails first, and all that matters of a part is when it was put in. With
``G(s)`` the cost from ``s`` on of one put in then, ``F`` its life's CDF
and ``R`` its survival:

    G(s) = ∫_s^pi(s) [c_f + G(u)] dF(u - s)
           + R(pi(s) - s) [c(pi(s)) + G(pi(s))]

one equation in one unknown function of time. The opportunities are at
their own times and the parts of their own ages: nothing is laid on a grid
of ages.

**In pieces.** ``G`` is followed at nodes, and is a line between them: every
opportunity's time is a node, and every time put in at which ``pi(s)`` jumps
(an opportunity's time less its age), where ``G`` has a value just before, at,
and just after. A piece's failures are the life's own chance of failing over
it, and what follows them is the line where they fall on average. A life that
ends only at the times in its data (a Kaplan-Meier estimate's) fails at those
ages alone, so its parts are followed from one of them to the next, and where
they fall is exact. The error falls as the square of a piece, so each halving
of the pieces is taken on to where it leads, until that no longer moves by more
than ``AGREE`` of itself.

**To an end** (nothing is counted after it) the equations are solved from
the last node back. **In the long run** the opportunities repeat with a
cycle, ``G(s + L) = G(s) + g L``, and ``g``, the cost a unit of time, is
found with ``G``; discounted, ``G`` itself repeats. The number of each
kind of replacement is the same sum with 1 for the kind's price and 0 for
the others.

**The best rule** (``best_rule``): the values of a part of each age under
one rule say what is best at each opportunity while that rule follows, and
those decisions are the next rule (Howard's policy iteration). The solvers
(a grid of ages, ``_replacement``; by quadrature, ``_integration``) decide,
and each rule is priced here.
"""

import heapq
import itertools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from repyability.maintenance._dead_on_arrival import dead_first, working
from repyability.maintenance._life import (
    _age_where,
    _mean,
    _survival,
    dead_cost,
    never_failing,
)
from repyability.rbd._common import _cdf_values
from repyability.utils.vectors import to_factorise
from repyability.utils.wrappers import outside_level

#: The pieces are halved until the cost moves by no more than this share
#: of itself.
AGREE = 2e-6
#: And while the best rule is looked for, by no more than this.
NEAR = 1e-5
#: And one that has not settled to this is warned of.
ROUGH = 1e-3
#: Pieces of a mean life to start from.
PIECES = 16
#: The most halvings, and the most terms (a part's failures in a piece)
#: the equations of the last may have.
HALVINGS = 9
MOST_TERMS = 4_000_000
#: And about how many of them are worked out at once.
AT_ONCE = 1_000_000
#: Two ages this share of a mean life (or of themselves) apart are one.
SAME = 1e-5
#: The parts of a long time whose costs say how close its mean is.
BATCHES = 20
#: The most rules tried in turn for the best.
MOST_RULES = 50
#: Ages a mean life, and past it a doubling or so of the age, at which the
#: cost by age is worked out.
AGES = 400
#: The chance of failing past the last age looked at.
FAR = 1e-12
#: The most replacements on any day, one an age after another, that a jump
#: in the cost is followed back through.
ROUNDS = 200
#: The most times put in that the failures of a life by steps are followed
#: back to.
MOST_FOLLOWED = 1000


@dataclass
class AnyDay:
    """Replacement on any day, for ``price``, of a part ``age`` old."""

    price: float
    age: float


@dataclass
class Rule:
    """The opportunities (over one cycle, or to the end), each with the
    age from which it replaces the part (``inf``: never) and the one from
    which it no longer does (``until``; ``inf``, but where the ages that
    replace are not all those from the first: an opportunity is then given
    for each stretch of them), its price and its kind, a name; and the
    replacement on any day, if it allows one at an age.

    ``between`` marks those that stand for a time between opportunities (a
    step of a grid, where any day may do), at which nothing in itself
    changes."""

    times: np.ndarray
    ages: np.ndarray
    prices: np.ndarray
    kinds: List[str]
    until: np.ndarray
    between: np.ndarray
    any_day: Optional[AnyDay] = None
    any_day_kind: str = "anytime"

    @classmethod
    def of(cls, rows, any_day: Optional[AnyDay] = None) -> "Rule":
        """The rule of ``rows``: an opportunity's time, the ages from and
        until which it replaces, its price and kind, and whether it is
        between opportunities."""
        columns = list(zip(*rows)) or [()] * 6
        times, ages, until, prices = (
            np.array(column, dtype=float) for column in columns[:4]
        )
        between = np.array(columns[5], dtype=bool)
        kinds = list(columns[4])
        return cls(times, ages, prices, kinds, until, between, any_day)

    def names(self) -> List[str]:
        """The kinds of planned replacement."""
        any_day = [] if self.any_day is None else [self.any_day_kind]
        return sorted({*self.kinds, *any_day})

    def never(self) -> bool:
        """Whether nothing is ever replaced as planned."""
        on_any_day = self.any_day is not None and self.any_day.age < math.inf
        return not (on_any_day or np.isfinite(self.ages).any())

    def taken(self, which: np.ndarray, later=0.0) -> "Rule":
        """The rule at ``which`` of its opportunities, put off by
        ``later``."""
        return Rule(
            self.times[which] + later,
            self.ages[which],
            self.prices[which],
            [self.kinds[i] for i in which],
            self.until[which],
            self.between[which],
            self.any_day,
            self.any_day_kind,
        )

    def repeated(self, cycle: float) -> "Rule":
        """The opportunities of as many cycles as a part put in during the
        first may wait for one."""
        used = np.isfinite(self.ages)
        whole = self.ages[used & np.isinf(self.until)]
        if self.any_day is not None:
            whole = np.append(whole, self.any_day.age)
        if np.isfinite(whole).any():
            wait = whole.min()
        else:  # A part past every age that replaces waits for none.
            wait = self.until[used].max(initial=0.0)
        count = int(math.ceil(wait / cycle)) + 3
        every = np.tile(np.arange(self.times.size), count)
        shifts = np.repeat(np.arange(count) * cycle, self.times.size)
        return self.taken(every, shifts)


@dataclass
class RuleCost:
    """What a rule costs: to an end, or a unit of time in the long run.
    ``rates`` is each kind's replacements, with the failures as
    ``"failure"``, and ``costs`` what they cost, none discounted, whatever
    ``cost`` is. ``each`` is the replacements at each of the rule's
    opportunities, at ``times`` (in the long run, in a cycle), and those on
    any day fall at ``others``, ``chances`` of each. ``spent`` is when parts
    are put in, and what each time's cost."""

    cost: float
    rates: Dict[str, float]
    costs: Dict[str, float]
    times: np.ndarray
    each: np.ndarray
    others: np.ndarray
    chances: np.ndarray
    spent: Tuple[np.ndarray, np.ndarray]

    def at(self, step: float, n: int, repeats: bool = False) -> np.ndarray:
        """The chance of a planned replacement at each of ``n`` steps of a
        grid from 0 (which ``repeats`` after them)."""
        times = np.concatenate([self.times, self.others])
        index = np.rint(times / step).astype(np.int64)
        index = index % n if repeats else np.minimum(index, n - 1)
        chances = np.concatenate([self.each, self.chances])
        return np.bincount(index, chances, minlength=n)


class _Planned:
    """When a part put in at ``s`` is next replaced as planned."""

    def __init__(self, rule: Rule, tiny: float):
        self.tiny, self.any_day = tiny, rule.any_day
        used = np.flatnonzero(np.isfinite(rule.ages))
        # Of two at one time, the one that takes the younger parts, and
        # then the cheaper.
        order = used[
            np.lexsort((rule.prices[used], rule.ages[used], rule.times[used]))
        ]
        self.times = rule.times[order]
        self.ages = rule.ages[order]
        self.prices = rule.prices[order]
        self.kinds = [rule.kinds[i] for i in order]
        self.given = np.append(order, -1)  # the last for any day
        # Each replaces the parts put in after ``first`` and by ``last``
        # (one that takes any age, those put in before it alone).
        first = self.times - rule.until[order]
        last = self.times - self.ages - tiny * (self.ages <= tiny)
        on = ~rule.between[order]
        self.between = not on.all()
        self.stops = self.times[on]
        ends = on & (first > -np.inf)
        self.jumps = np.concatenate(
            [(self.times - self.ages)[on], first[ends]]
        )
        # Which is the first for the parts put in by each of ``bounds`` and
        # after the one before: each in turn takes those no sooner one has.
        self.bounds = np.unique(np.concatenate([last, first]))
        self.first = np.full(self.bounds.size, -1)
        ahead = list(range(self.bounds.size + 1))  # the next not taken
        low = np.searchsorted(self.bounds, first, side="right").tolist()
        high = np.searchsorted(self.bounds, last).tolist()
        for i, (a, b) in enumerate(zip(low, high)):
            while (free := ahead[a]) != a:  # (halving the way there)
                ahead[a] = ahead[free]
                a = ahead[a]
            while a <= b:
                self.first[a] = i
                ahead[a] = a + 1
                while (free := ahead[a]) != a:
                    ahead[a] = ahead[free]
                    a = ahead[a]

    def by_age(self) -> bool:
        """Whether a part is replaced on any day at an age."""
        return self.any_day is not None and self.any_day.age < math.inf

    def an_age_before(self, t: np.ndarray) -> np.ndarray:
        """The times put in at which the age for any day comes at ``t``."""
        if self.any_day is None or not self.by_age():
            return np.zeros(0)
        return t - self.any_day.age

    def on_any_day(self, put_in: np.ndarray) -> np.ndarray:
        """Whether parts put in just before or after each of ``put_in`` are
        next replaced on any day."""
        sides = [np.full(put_in.shape, side) for side in (-1, 1)]
        return np.any([self(put_in, side)[1] < 0 for side in sides], axis=0)

    def __call__(self, s: np.ndarray, side: np.ndarray, start: float = 0.0):
        """The time, and the place in ``prices`` and ``kinds`` (-1: any
        day), for parts put in at ``s``: just before (``side`` -1), then
        (0), or just after (1). ``start``: nothing is replaced before."""
        i = np.searchsorted(self.bounds, s + (side - 0.5) * self.tiny)
        found = i < self.first.size
        which = np.full(s.shape, -1)
        which[found] = self.first[i[found]]
        found = which >= 0
        time = np.full(s.shape, np.inf)
        time[found] = self.times[which[found]]
        if self.any_day is None:
            return time, which
        age = self.any_day.age
        other = np.maximum(s + age, start)
        # (Put in just before, it is of that age just before.)
        sooner = other + 2.0 * side * self.tiny < time - self.tiny
        if found.any():
            as_old = np.abs(self.ages[which] - age) <= self.tiny
            cheaper = self.any_day.price < self.prices[which]
            tied = (side == 0) & (np.abs(other - time) <= self.tiny)
            sooner |= found & tied & as_old & cheaper
        return np.where(sooner, other, time), np.where(sooner, -1, which)


@dataclass
class _Rows:
    """Parts put in at some times: the chance that the next goes in at each
    node (``moves``), what each is ``charged``, how long it lasts, and when
    it ends if it does not fail, with the chance that it is then replaced
    as ``planned`` or is ``still`` in; and how many pieces that took. (The
    ``moves`` are not kept once they are followed to an end.)"""

    moves: Any
    charged: np.ndarray
    lasts: np.ndarray
    ends: np.ndarray
    planned: np.ndarray
    which: np.ndarray
    still: np.ndarray
    terms: int

    @classmethod
    def joined(cls, parts: "List[_Rows]", moves) -> "_Rows":
        """Those of ``parts`` in turn, with the ``moves`` of them all."""
        return cls(
            moves,
            np.concatenate([part.charged for part in parts]),
            np.concatenate([part.lasts for part in parts]),
            np.concatenate([part.ends for part in parts]),
            np.concatenate([part.planned for part in parts]),
            np.concatenate([part.which for part in parts]),
            np.concatenate([part.still for part in parts]),
            sum(part.terms for part in parts),
        )


class _Equations:
    """The equations of the parts put in at each node."""

    def __init__(
        self,
        part,
        rule: Rule,
        failure: float,
        end: float,
        repeats: bool,
        level: int,
        worth: Callable[[np.ndarray], np.ndarray],
        kept: dict,
    ):
        self.life, self.sf = working(part.reliability), _survival(part)
        #: How many fail at once, on average, before a part put in works.
        self.dead_first = dead_first(part.reliability)
        self.mean = mean = _mean(part, self.sf)
        self.far = _age_where(self.sf, FAR, mean)
        #: The only ages a part can fail at, if there are such, and the
        #: chances that it has by none of them, the first, the first two, ...
        self.steps = _steps(part.reliability)
        if self.steps is not None:
            at = np.append(0.0, self.steps)
            self.stepped = _cdf_values(self.life, at), self.sf(at)
        self.failure, self.end = failure, end
        self.opportunities = rule.times.size
        self.repeats, self.worth = repeats, worth
        self.tiny = 1e-9 * max(end, mean)
        self.planned = _Planned(
            rule.repeated(end) if repeats else rule, self.tiny
        )
        self.names = rule.names()
        self.any_day_kind = rule.any_day_kind
        # (The same however often the pieces are halved: ``kept``.)
        if "marks" not in kept:
            kept["marks"] = self._marks()
        marks, jumps = kept["marks"]
        # Pieces of one width from each mark on, the last what is left (so
        # that they are the same whatever the end), each then halved.
        width = mean / PIECES
        counts = np.ceil(np.diff(marks) / width - 1e-9).astype(int)
        of = np.repeat(np.arange(counts.size), counts)
        first = np.cumsum(counts) - counts
        x = np.append(
            marks[of] + (np.arange(of.size) - first[of]) * width, end
        )
        halves = np.arange(2**level) / 2**level
        x = (x[:-1, None] + np.diff(x)[:, None] * halves).ravel()
        self.x = np.append(x, end)
        at_marks = np.append(first * 2**level, x.size)
        # The unknowns: where the cost jumps, just before, at and just after
        # it; elsewhere the three are one.
        marked = np.zeros(self.x.size, bool)
        marked[at_marks] = jumps
        several = np.where(marked, 3, 1)
        start = np.cumsum(several) - several
        self.before = start
        self.at = start + marked
        self.after = start + 2 * marked
        self.size = int(several.sum())
        self.put_in = np.repeat(self.x, several)
        self.side = np.where(
            np.repeat(marked, several),
            np.arange(self.size) - np.repeat(start, several) - 1,
            0,
        )
        if repeats:
            # The end is the start again.
            self.size = int(start[-1])
            self.put_in = self.put_in[: self.size]
            self.side = self.side[: self.size]
            for ids in (self.before, self.at, self.after):
                ids[-1] = ids[0]
        if repeats:
            self.rows = self._rows(self.put_in, self.side)

    def _marks(self) -> Tuple[np.ndarray, np.ndarray]:
        """The times between which the cost is smooth, from 0 to the end,
        and whether it may jump at each: the opportunities, where the
        planned time jumps, and where that is an age after one of these."""
        found = np.array([0.0, self.end])
        jumps = self._within(self.planned.jumps)
        new = np.concatenate([self.planned.stops, jumps[self._jumps(jumps)]])
        after = np.append(new, self.end)
        for _ in range(ROUNDS):
            before = self._within(self.planned.an_age_before(after))
            before = before[self.planned.on_any_day(before)]
            new = self._within(np.concatenate([new, before]))
            near = np.clip(np.searchsorted(found, new), 1, found.size - 1)
            apart = np.minimum(new - found[near - 1], found[near] - new)
            new = np.sort(new[apart > self.tiny])
            new = new[np.diff(new, prepend=-np.inf) > self.tiny]
            if not new.size:
                break
            found = np.sort(np.concatenate([found, new]))
            after, new = new, np.zeros(0)
        if self.steps is None or self.planned.between:
            # (Of a rule that has times between opportunities, with ages of
            # their own, the planned time itself changes all the way.)
            return found, self._jumps(found)
        found = self._followed_back(found)
        return found, np.ones(found.size, bool)

    def _followed_back(self, found: np.ndarray) -> np.ndarray:
        """``found``, and the times put in at which a part fails, at one of
        its ``steps``, or is replaced on any day, at one of these or of those
        so found: at each the cost may jump, by the chance of that times as
        much as there. Those of the greatest chances first, until there are
        ``MOST_FOLLOWED``. If that is all of them, the cost is a line between
        them and nothing is left to the halving."""
        assert self.steps is not None
        cdf, _ = self.stepped
        ages, chances = self.steps, np.diff(cdf)
        if self.planned.by_age():
            assert self.planned.any_day is not None
            age = self.planned.any_day.age
            young = ages < age
            left = 1.0 - chances[young].sum()
            ages = np.append(ages[young], age)
            chances = np.append(chances[young], left)
        ages, chances = ages[chances > 0.0], chances[chances > 0.0]
        wide = 4.0 * self.tiny

        def new(t: float) -> bool:
            """Whether ``t`` is none of those there are."""
            place = round(t / wide)
            return seen.isdisjoint((place - 1, place, place + 1))

        seen = {round(t / wide) for t in found.tolist()}
        times = found.tolist()
        first = [(-1.0, t) for t in times]
        heapq.heapify(first)
        while first and len(times) < MOST_FOLLOWED:
            much, at = heapq.heappop(first)
            if much > -1.0:
                if not new(at):
                    continue
                seen.add(round(at / wide))
                times.append(at)
            before = at - ages
            if self.repeats:
                before = before % self.end
            inside = (before > self.tiny) & (before < self.end - self.tiny)
            for t, chance in zip(
                before[inside].tolist(), chances[inside].tolist()
            ):
                if new(t):
                    heapq.heappush(first, (much * chance, t))
        return np.sort(times)

    def _jumps(self, t: np.ndarray) -> np.ndarray:
        """Whether the cost may jump at each of ``t``: the planned time
        does, or an age on any day after it may be where it does."""
        if self.planned.by_age():
            return np.ones(t.size, bool)
        (before, one), (at, other), (after, last) = (
            self.planned(t, np.full(t.shape, side)) for side in (-1, 0, 1)
        )
        same = (one == other) & (other == last) & (before == at)
        return ~(same & (at == after))

    def _within(self, t: np.ndarray) -> np.ndarray:
        """Those of ``t`` from 0 to the end, or all of them in the cycle
        that repeats."""
        if self.repeats:
            t = t % self.end
        return t[(t > self.tiny) & (t < self.end - self.tiny)]

    def _node(self, ids: np.ndarray, k: np.ndarray) -> np.ndarray:
        """The unknown of ``ids`` at node ``k``, counted on through the
        cycles."""
        if not self.repeats:
            return ids[k]
        return ids[k % (self.x.size - 1)]

    def _time(self, k: np.ndarray) -> np.ndarray:
        if not self.repeats:
            return self.x[k]
        n = self.x.size - 1
        return self.x[k % n] + (k // n) * self.end

    def _piece(self, t: np.ndarray) -> np.ndarray:
        """The piece that ``t`` is in or ends."""
        turn = np.zeros(t.shape)
        if self.repeats:
            turn = np.floor((t - self.tiny) / self.end)
        k = np.searchsorted(self.x, t - turn * self.end - self.tiny) - 1
        return k + (turn * (self.x.size - 1)).astype(np.int64)

    def _rows(self, put_in, side, start: float = 0.0, far=None) -> "_Rows":
        """The equations of the parts put in at ``put_in``, or working at
        ``start`` where that is later; each followed for no longer than
        ``far``."""
        from scipy import sparse

        parts = [some for _, some in self._in_turn(put_in, side, start, far)]
        if len(parts) == 1:
            return parts[0]
        moves = sparse.vstack([part.moves for part in parts], format="csr")
        return _Rows.joined(parts, moves)

    def _in_turn(self, put_in, side, start: float = 0.0, far=None):
        """The same, some of them at a time: each time, where in ``put_in``
        they are, and their equations."""
        planned, which = self.planned(put_in, side, start)
        most = np.minimum(
            planned, np.maximum(put_in, start) + (far or self.far)
        )
        if not self.repeats:
            most = np.minimum(most, self.end)
        pieces = np.maximum(self._piece(most) - self._piece(put_in), 0)
        group = np.cumsum(pieces + 1) // AT_ONCE
        for a, b in itertools.pairwise(
            [*np.unique(group, return_index=True)[1], put_in.size]
        ):
            these = slice(a, b)
            yield these, self._some_rows(
                put_in[these],
                side[these],
                planned[these],
                which[these],
                most[these],
                start,
            )

    def _some_rows(
        self, put_in, side, planned, which, stops, start
    ) -> "_Rows":
        from scipy import sparse

        begins = np.maximum(put_in, start)
        stops = np.maximum(stops, begins)
        rows = put_in.size
        low = self._piece(begins + 2 * self.tiny)
        high = self._piece(stops)
        going = stops > begins + self.tiny
        held = np.ones(rows)
        aged = begins > put_in
        held[aged] = self.sf(begins[aged] - put_in[aged])
        follow = self._over_pieces if self.steps is None else self._at_steps
        pieces = np.where(going, high - low + 1, 0)
        # (One put in just after another reaches a time the other does a
        # little younger; an age, no sooner.)
        young = (side > 0) & (which >= 0)
        row, k, failed, found, left_in = follow(
            put_in,
            begins,
            stops,
            low,
            pieces,
            young,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            chance = np.where(held[row] > 0.0, failed / held[row], 0.0)
            lasting = np.where(held > 0.0, left_in / held, 0.0)
        reached = lasting * (planned <= stops + self.tiny)
        if not self.repeats:
            # (An opportunity given at the end is before it; any day is not.)
            reached[(which < 0) & (planned >= self.end - self.tiny)] = 0.0
        lasts = np.bincount(row, chance * (found - begins[row]), rows)
        lasts = lasts + lasting * (stops - begins)
        # What a cost then is worth: to an end, now; and for ever, when the
        # part was put in, what follows it being worth less in turn.
        now = self.worth(begins) if self.repeats else np.zeros(rows)
        worth = np.exp(now[row] - self.worth(found))
        worth_then = np.exp(now - self.worth(stops))
        kept = reached.copy()
        falls = chance.copy()
        if self.repeats:
            falls, kept = falls * worth, kept * worth_then
        # What follows a failure: the line's value there.
        start_of, end_of = self._time(k), self._time(k + 1)
        high_end = (found - start_of) / (end_of - start_of)
        high_end = np.clip(high_end, 0.0, 1.0)
        # What follows a planned replacement: the value there.
        ends = high + 1
        here = np.where(
            going, np.abs(self._time(ends) - stops) <= self.tiny, True
        )
        ends = np.where(going, ends, low)
        part = np.ones(rows)
        part[~here] = (
            (stops - self._time(high)) / (self._time(ends) - self._time(high))
        )[~here]
        # (After an age on any day, just before or after it if put in so.)
        follows = self._node(self.at, ends)
        if self.planned.by_age():
            for one, ids in ((-1, self.before), (1, self.after)):
                so = (side == one) & (which < 0)
                follows[so] = self._node(ids, ends[so])
        index = np.arange(rows)
        by = self._node(self.before, k + 1)
        if self.steps is not None:
            # A failure at a node is just before or after it, or at it, as
            # the part was put in.
            on = end_of - found <= self.tiny
            for one, ids in ((0, self.at), (1, self.after)):
                so = on & (side[row] == one)
                by[so] = self._node(ids, k[so] + 1)
            high_end[on] = 1.0
        entries = [
            (row, self._node(self.after, k), falls * (1.0 - high_end)),
            (row, by, falls * high_end),
            (index[here], follows[here], kept[here]),
            (
                index[~here],
                self._node(self.after, high[~here]),
                (kept * (1.0 - part))[~here],
            ),
            (
                index[~here],
                self._node(self.before, ends[~here]),
                (kept * part)[~here],
            ),
        ]
        r, c, v = (np.concatenate(x) for x in zip(*entries))
        moves = sparse.csr_matrix((v, (r, c)), shape=(rows, self.size))
        # Charged: the cost, the failures, each kind's replacements and
        # what they cost.
        names = len(self.names)
        charged = np.zeros((rows, 2 + 2 * names))
        charged[:, 1] = np.bincount(row, chance, minlength=rows)
        charged[:, 0] = self.failure * np.bincount(
            row, chance * worth, minlength=rows
        )
        for name, price, these in self._by_kind(which):
            i = 2 + self.names.index(name)
            charged[:, i] = np.where(these, reached, 0.0)
            charged[:, i + names] = np.where(these, price * reached, 0.0)
            charged[:, 0] += charged[:, i + names] * worth_then
        # A part of an age none reaches fails at once.
        past = held <= 0.0
        if past.any():
            moves = moves.tolil()
            moves[index[past], self.at[0]] = 1.0
            moves = moves.tocsr()
            charged[past, 0], charged[past, 1] = self.failure, 1.0
            reached[past] = 0.0
        if self.dead_first:
            # Where one ends the next is put in, after those dead on arrival.
            put_in = reached * worth_then
            put_in += np.bincount(row, chance * worth, minlength=rows)
            put_in[past] = 1.0
            charged[:, 0] += self.failure * self.dead_first * put_in
            charged[:, 1] += self.dead_first * (charged[:, 1] + reached)
        return _Rows(
            moves,
            charged,
            lasts,
            stops,
            reached,
            self.planned.given[which],
            lasting - reached,
            int(pieces.sum()),
        )

    def _over_pieces(self, put_in, begins, stops, low, pieces, _):
        """The failures of parts put in at ``put_in`` and working at
        ``begins``, until ``stops``, over so many ``pieces`` each from the
        ``low``-th on: whose (``row``), in which piece (``k``), the chance,
        and when they fall on average; and the chance that each has not
        failed. (All of a new part, not of one that works at ``begins``.)"""
        rows = put_in.size
        first = np.cumsum(pieces) - pieces
        row = np.repeat(np.arange(rows), pieces)
        k = low[row] + np.arange(pieces.sum()) - first[row]
        left = np.maximum(self._time(k), begins[row])
        right = np.minimum(self._time(k + 1), stops[row])
        # Each piece's chance of failing, given working at the start, and
        # how far through it a part that does fails on average (Simpson's
        # rule over the piece).
        size, young = row.size, left - put_in[row]
        ages = [young, 0.5 * (young + right - put_in[row]), stops - put_in]
        cdf, sf = self._chances(np.concatenate(ages))
        begin, middle = np.arange(size), np.arange(size, 2 * size)
        later = begin + 1
        last = np.append(row[1:] != row[:-1], True)[:size]
        later[last] = 2 * size + row[last]

        def between(a, b):
            """The chance of failing between two ages, from the life's CDF
            where it is small, so that a small chance keeps its digits."""
            small = cdf[b] < 0.5
            found = np.where(small, cdf[b] - cdf[a], sf[a] - sf[b])
            return np.maximum(found, 0.0)

        failed = between(begin, later)
        with np.errstate(divide="ignore", invalid="ignore"):
            half = between(begin, middle) / failed
            power = -np.log2(half)
            power = power / (1.0 + power)
        through = np.where(failed > 0.0, (5.0 - 4.0 * half) / 6.0, 0.5)
        # (Of a new part, as if failures came as a power of its age.)
        first = (young <= 0.0) & (half > 0.0) & (half < 1.0)
        through[first] = power[first]
        return row, k, failed, left + through * (right - left), sf[2 * size :]

    def _at_steps(self, put_in, begins, stops, low, pieces, young):
        """The same of a life that ends only at its ``steps``: a failure for
        each of them that comes until then, or before it for those a little
        too ``young`` to have failed at it."""
        assert self.steps is not None
        cdf, sf = self.stepped
        first = np.searchsorted(self.steps, begins - put_in, side="right")
        # (One as old as that when it is replaced has failed.)
        old = stops - put_in + np.where(young, -1.0, 1.0) * self.tiny
        last = np.searchsorted(self.steps, old, side="right")
        last = np.where(pieces > 0, last, first)
        many = np.maximum(last - first, 0)
        row = np.repeat(np.arange(put_in.size), many)
        nth = np.arange(many.sum()) - (np.cumsum(many) - many)[row]
        nth += first[row]
        small = cdf[nth + 1] < 0.5
        failed = np.where(
            small, cdf[nth + 1] - cdf[nth], sf[nth] - sf[nth + 1]
        )
        found = np.minimum(put_in[row] + self.steps[nth], stops[row])
        k = np.maximum(self._piece(found), low[row])
        return row, k, np.maximum(failed, 0.0), found, sf[last]

    def _chances(self, ages: np.ndarray):
        """The chances that the life has ended by each of ``ages``, and that
        it has not."""
        return _cdf_values(self.life, ages), self.sf(ages)

    def _by_kind(self, which):
        kinds = np.array(self.planned.kinds + [self.any_day_kind], object)
        prices = self.planned.prices
        if self.planned.any_day is not None:
            prices = np.append(prices, self.planned.any_day.price)
        else:
            prices = np.append(prices, 0.0)
        for name in self.names:
            yield name, prices[which], kinds[which] == name

    def _less(self):
        from scipy import sparse

        return sparse.identity(self.size, format="csr") - self.rows.moves

    def _followed(self, often: np.ndarray) -> np.ndarray:
        """How often a part is put in at each node, to an end, where the
        first of all are as ``often``. A part's end is no sooner than its
        start, so the nodes are taken in turn, some at a time, and no more
        than theirs of the ``moves``, which may be hundreds of millions, are
        held at once."""
        from scipy import sparse
        from scipy.sparse.linalg import spsolve_triangular

        often, parts = often.copy(), []
        for these, some in self._in_turn(self.put_in, self.side):
            among = some.moves[:, these]
            less = sparse.identity(among.shape[0], format="csr") - among
            here = spsolve_triangular(less.T.tocsr(), often[these], lower=True)
            often += here @ some.moves
            often[these] = here
            some.moves = None
            parts.append(some)
        self.rows = _Rows.joined(parts, None)
        return often

    def to_the_end(self, age: float) -> np.ndarray:
        """What the part in now, ``age`` old, and those after it are
        charged to the end (``_charged``)."""
        now = self._rows(np.array([-age]), np.array([0]))
        often = self._followed(now.moves.toarray()[0])
        charged = self._charged((self.rows, often), (now, np.ones(1)))
        return self._put_in_new(charged) if age <= 0.0 else charged

    def of_those_put_in(self, start: float, end: float) -> np.ndarray:
        """What the parts put in from ``start`` to ``end`` are charged, a unit
        of the time that they serve (``_charged``), the first of all a new one
        at 0; and when each of them is put in, and what those then cost."""
        new = np.zeros(self.size)
        new[self.at[0]] = 1.0
        often = self._followed(new)
        inside = self.put_in >= start - self.tiny
        inside &= self.put_in < end - self.tiny
        often = np.where(inside, often, 0.0)
        return self._charged((self.rows, often / (often @ self.rows.lasts)))

    def for_ever(self) -> np.ndarray:
        """What a new part at 0 and those after it are charged for ever,
        discounted."""

        start = np.zeros(self.size)
        start[self.at[0]] = 1.0
        often = _solved(self._less())(start, True)
        return self._put_in_new(self._charged((self.rows, often)))

    def _put_in_new(self, charged: np.ndarray) -> np.ndarray:
        """``charged`` with those dead on arrival before the part put in at
        the start."""
        charged[0] += self.failure * self.dead_first
        charged[1] += self.dead_first
        return charged

    def a_unit_of_time(self) -> np.ndarray:
        """What is charged a unit of time in the long run, from a new part
        at 0."""
        # How often a part is put in at each node a unit of time: as often
        # as one is replaced there, one of them always in.
        met, system = self._long_run()
        one = np.zeros(met.size + 1)
        one[-1] = 1.0
        often = np.zeros(self.size)
        often[met] = system(one, True)[:-1]
        return self._charged((self.rows, often))

    def _charged(self, *parts) -> np.ndarray:
        """What parts put in so often are charged, each way in turn, and
        then the replacements at each opportunity (of a cycle, a unit of
        time). When those on any day fall is kept (``others``), and what the
        parts put in at each node cost (``spent``)."""
        charged = sum(often @ rows.charged for rows, often in parts)
        ends = np.concatenate([rows.ends for rows, _ in parts])
        which = np.concatenate([rows.which for rows, _ in parts])
        chances = np.concatenate([often * r.planned for r, often in parts])
        here = which >= 0
        each = np.zeros(self.opportunities)
        if each.size:
            np.add.at(each, which[here] % each.size, chances[here])
        other = ~here & (chances > 0.0)
        self.others = ends[other], chances[other]
        rows, often = parts[0]
        self.spent = self.put_in, often * rows.charged[:, 0]
        return np.concatenate([charged, each])

    def _long_run(self):
        """The nodes met from a new part at 0 on, and the equations there of
        the costs from each on, less a new part's at 0, and of the cost a
        unit of time, solved for any right-hand side."""
        from scipy import sparse
        from scipy.sparse.csgraph import breadth_first_order

        met = breadth_first_order(
            self.rows.moves, int(self.at[0]), return_predecessors=False
        )
        new = sparse.csr_matrix(
            (np.ones(1), (np.zeros(1, int), np.zeros(1, int))),
            shape=(1, met.size),
        )  # (The first met is the start.)
        lasts = self.rows.lasts[met][:, None]
        return met, _solved(
            sparse.bmat(
                [[self._less()[met][:, met], lasts], [new, None]],
                format="csc",
            )
        )

    def by_age(self, ages: np.ndarray) -> np.ndarray:
        """The cost from the cycle's start on of a part of each of ``ages``
        in then, and of those after it: discounted, or in the long run less
        a new part's and less what is usual for the time."""
        from scipy import sparse

        rows, usual = self.rows, 0.0
        charged = rows.charged[:, 0]
        if self.worth(np.array([self.end]))[0] > 0.0:
            new = _solved(self._less())(charged)
        else:
            met, system = self._long_run()
            found = system(np.append(charged[met], 0.0))
            usual = found[-1]
            new = np.zeros(self.size)
            new[met] = found[:-1]
            others = np.setdiff1d(np.arange(self.size), met)
            if others.size:
                # (Barely discounted, so that parts that never meet the
                # others have a value too.)
                moves = rows.moves[others]
                right = charged[others] - usual * rows.lasts[others]
                right += moves @ new
                less = sparse.identity(others.size) - moves[:, others] * (
                    1.0 - 1e-9
                )
                new[others] = _solved(less)(right)
        # At ages close enough to be read between, and either side of those
        # at which the planned time jumps.
        jumps = np.searchsorted(ages, self.planned.ages - self.planned.times)
        close = np.cumsum(np.diff(ages) / np.maximum(self.mean, ages[1:]))
        _, first = np.unique(
            np.floor(np.append(0.0, close) * AGES), return_index=True
        )
        some = np.concatenate([first, jumps - 1, jumps, [ages.size - 1]])
        some = np.unique(np.clip(some, 0, ages.size - 1))
        knots = ages[some]
        # Each is followed for about a mean life, to the end of a cycle,
        # where one still in is worth what one so old was at its start.
        for_ = math.ceil(self.mean / self.end) * self.end
        now = self._rows(-knots, np.zeros(knots.size, int), far=for_)
        fixed = now.charged[:, 0] + now.moves @ new - usual * now.lasts
        still = now.still * np.exp(-self.worth(np.array([for_])))
        at = np.minimum(knots + for_, knots[-1])
        above = np.clip(np.searchsorted(knots, at), 1, knots.size - 1)
        part = (at - knots[above - 1]) / (knots[above] - knots[above - 1])
        row = np.arange(knots.size)
        later = sparse.csr_matrix(
            (
                np.concatenate([still * (1.0 - part), still * part]),
                (np.tile(row, 2), np.concatenate([above - 1, above])),
            ),
            shape=(knots.size, knots.size),
        )
        found = _solved(sparse.identity(knots.size, format="csr") - later)(
            fixed
        )
        return np.interp(ages, knots, found)


#: The share of the time that a rule is given to settle in that is left for
#: the last parts to be over in (``over_many_lives``).
LAST_ONES = 1 / 3


def _steps(life) -> Optional[np.ndarray]:
    """The only ages at which a ``life`` can end, in order, if there are
    such: the times in the data of an estimate by steps. None for any
    other."""
    from surpyval import NonParametric

    if not isinstance(life, NonParametric):
        return None
    at = np.unique(np.asarray(life.x, dtype=float))
    at = at[(at > 0.0) & np.isfinite(at)]
    if not at.size:
        return None
    # (An estimate may be read between its times too: not one by steps.)
    between = 0.5 * (np.append(0.0, at[:-1]) + at)
    same = life.ff(np.append(between, 2.0 * at[-1]))
    return at if np.array_equal(same, life.ff(np.append(0.0, at))) else None


def _solved(equations):
    """What solves ``equations`` for a right-hand side, or turned about
    (``transposed``)."""
    from scipy.linalg import lu_factor, lu_solve
    from scipy.sparse.linalg import splu

    if equations.nnz > equations.shape[0] ** 2 / 50:  # hardly any are 0
        factors = lu_factor(to_factorise(equations.toarray()))
        return lambda right, transposed=False: lu_solve(
            factors, right, trans=int(transposed)
        )
    sparse = splu(equations.tocsc())
    return lambda right, transposed=False: sparse.solve(
        right, "T" if transposed else "N"
    )


def _undiscounted(t: np.ndarray) -> np.ndarray:
    return np.zeros(np.shape(t))


def _halved(equations, solve, agree: float = AGREE, says: bool = True):
    """``solve`` of the ``equations`` of pieces halved ``level`` times, and
    the last equations: values whose error falls as the square of a piece,
    each time taken on to where that leads (Richardson's extrapolation),
    until the first settles to ``agree`` of itself. If it has not to
    ``ROUGH`` where the work ends, a warning ``says`` so."""
    last = equations(0)
    moved = 0.0
    coarse, taken = solve(last), None
    for level in range(1, HALVINGS):
        if taken is not None and 4 * last.rows.terms > MOST_TERMS:
            break
        last, before = equations(level), taken
        fine = solve(last)
        taken = fine + (fine - coarse) / 3.0
        coarse = fine
        if before is None:
            continue
        moved = abs(taken[0] - before[0])
        if moved <= agree * abs(taken[0]):
            break
    if says and taken is not None and moved > ROUGH * abs(taken[0]):
        share = moved / abs(taken[0])
        warnings.warn(
            f"The cost of the rule has not settled: it moved by {share:.1%} "
            "as its last steps were halved, and may be as far out. A life "
            "read off its records ends at certain ages alone, which steps of "
            "a rule for any day may fall either side of: allow replacement "
            "at the opportunities only (any_day=False), or give a life "
            "fitted to a distribution.",
            stacklevel=outside_level(),
        )
    return taken, last


def _counted(
    rule: Rule, failure, charged, others, spent, time: float = 1.0
) -> RuleCost:
    """The result from what is charged (``_Equations._charged``) and when
    the replacements on any day fall, their chances over ``time``, and
    what is ``spent`` when."""
    names = rule.names()
    k = len(names)
    rates = dict(zip(names, map(float, charged[2 : 2 + k])))
    costs = dict(zip(names, map(float, charged[2 + k : 2 + 2 * k])))
    rates["failure"] = float(charged[1])
    costs["failure"] = float(failure * charged[1])
    each = time * charged[2 + 2 * k :]
    return RuleCost(
        float(charged[0]),
        rates,
        costs,
        rule.times,
        each,
        others[0],
        time * others[1],
        spent,
    )


def cost_to(
    part,
    rule: Rule,
    failure: float,
    end: float,
    *,
    age: float = 0.0,
    exponent: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> RuleCost:
    """What the part in now, ``age`` old, and those after it cost under
    ``rule`` to ``end``: each failure at ``failure`` and each planned
    replacement at its price, worth ``exp(-exponent(t))`` of it at time
    ``t`` (all of it, by default)."""

    kept: dict = {}
    worth = exponent or _undiscounted
    charged, last = _halved(
        lambda level: _Equations(
            part, rule, failure, end, False, level, worth, kept
        ),
        lambda equations: equations.to_the_end(age),
    )
    found = _counted(rule, failure, charged, last.others, last.spent)
    return found


def over_a_window(
    part, rule: Rule, failure: float, start: float, end: float
) -> RuleCost:
    """What ``rule`` costs from ``start`` to ``end``, a new part put in at
    0."""
    whole = cost_to(part, rule, failure, end)
    if start <= 0.0:
        return whole
    before = cost_to(
        part, rule.taken(np.flatnonzero(rule.times < start)), failure, start
    )
    here, others = rule.times >= start, whole.others >= start
    return RuleCost(
        whole.cost - before.cost,
        {k: v - before.rates.get(k, 0.0) for k, v in whole.rates.items()},
        {k: v - before.costs.get(k, 0.0) for k, v in whole.costs.items()},
        whole.times[here],
        whole.each[here],
        whole.others[others],
        whole.chances[others],
        whole.spent,
    )


def over_many_lives(
    part, rule: Rule, failure: float, start: float, end: float, whole: bool
) -> Tuple[RuleCost, float]:
    """What ``rule`` costs a unit of time from ``start``, long after the
    first part was put in, to ``end``, and that cost's standard error: none
    where that is a ``whole`` cycle of its opportunities, else by the means of
    ``BATCHES`` equal parts of it, which say how much depends on how the
    opportunities happen to fall there.

    It is what the parts put in over as long a time cost, over the time that
    they serve: a rule may replace parts as regularly as a clock, and a whole
    number of them need not fill the time from ``start`` to ``end``, nor the
    one in at either be as likely to fail as another. That time is a little
    sooner, so that the last of them are over by the end."""
    sooner = start * LAST_ONES
    first, last = start - sooner, end - sooner
    kept: dict = {}
    charged, equations = _halved(
        lambda level: _Equations(
            part, rule, failure, end, False, level, _undiscounted, kept
        ),
        lambda equations: equations.of_those_put_in(first, last),
    )
    time = end - start
    found = _counted(
        rule, failure, charged, equations.others, equations.spent, time
    )
    if whole:
        return found, 0.0
    put_in, costs = found.spent
    edges = np.linspace(first, last, BATCHES + 1)
    batches, _ = np.histogram(put_in, edges, weights=costs)
    spread = float(np.std(batches * BATCHES, ddof=1))
    return found, spread / math.sqrt(BATCHES)


def run_to_failure(part, failure: float, rate: float, ages=None):
    """Running to failure for ever: its cost a unit of time, or a new
    part's discounted at ``rate``; and that of a part of each of ``ages``,
    as ``_Equations.by_age`` has it."""
    from repyability.maintenance._options import discounted_run_to_failure

    sf = _survival(part)
    mean = _mean(part, sf)
    if rate > 0.0:
        cost = discounted_run_to_failure(part, rate, failure) / rate
        next_costs, usual = failure + cost, 0.0
    else:
        each = failure + dead_cost(part, failure)
        cost = 0.0 if never_failing(sf) else each / mean
        next_costs, usual = each, cost
    if ages is None:
        return cost, None
    far = max(_age_where(sf, FAR, mean), float(ages[-1]))
    knots = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, min(4.0 * mean, far), 10 * AGES),
                np.geomspace(min(4.0 * mean, far), far, 10 * AGES),
            ]
        )
    )
    # How long is left at an age, each moment worth less by ``rate``.
    worth = np.exp(-rate * knots) * sf(knots)
    parts = 0.5 * np.diff(knots) * (worth[1:] + worth[:-1])
    left = np.append(np.cumsum(parts[::-1])[::-1], 0.0)
    left = np.interp(ages, knots, left)
    held = np.exp(-rate * ages) * sf(ages)
    left = np.where(held > 0.0, left / np.where(held > 0.0, held, 1.0), 0.0)
    return cost, next_costs - (rate * next_costs + usual) * left


def long_run_cost(part, rule: Rule, failure: float, cycle: float) -> RuleCost:
    """What ``rule`` costs a unit of time in the long run, its
    opportunities falling again every ``cycle``; ``chances`` is of a cycle.
    """
    if rule.never():
        cost, _ = run_to_failure(part, failure, 0.0)
        charged = np.zeros(2 + 2 * len(rule.names()) + rule.times.size)
        charged[:2] = cost, run_to_failure(part, 1.0, 0.0)[0]
        none = np.zeros(0), np.zeros(0)
        return _counted(rule, failure, charged, none, none)
    charged, last = _halved(
        _repeating(part, rule, failure, cycle, 0.0),
        _Equations.a_unit_of_time,
    )
    return _counted(rule, failure, charged, last.others, last.spent, cycle)


def discounted_cost(
    part, rule: Rule, failure: float, cycle: float, rate: float
) -> float:
    """What a new part at 0 and those after it cost under ``rule`` for
    ever, its opportunities falling again every ``cycle``, discounted
    continuously at ``rate``."""
    if rule.never():
        return run_to_failure(part, failure, rate)[0]
    charged, _ = _halved(
        _repeating(part, rule, failure, cycle, rate), _Equations.for_ever
    )
    return float(charged[0])


def _repeating(part, rule, failure, cycle, rate):
    """The equations of a rule that repeats every ``cycle``, by the level
    of their pieces."""

    def worth(t):
        return rate * np.asarray(t)

    kept: dict = {}
    return lambda level: _Equations(
        part, rule, failure, cycle, True, level, worth, kept
    )


def best_rule(
    decide,
    rule_of,
    part,
    failure: float,
    cycle: float,
    rate: float,
    ages: np.ndarray,
):
    """The decisions that cost least in the long run (discounted at
    ``rate``, for ever), and how often they were improved.

    ``decide(after)`` gives the best decisions over one cycle where a part
    of each of ``ages`` is worth ``after`` at its end, the ages at which they
    start to replace, and what a part of each age is then worth at the
    cycle's start; ``rule_of(decided)`` is the rule they are. Each rule's
    own values, a mean life on, are what the next is decided by (Howard's
    policy iteration); one that costs more is decided again from further on
    (value iteration), until the ages are those of one priced before, to
    ``SAME`` of a mean life."""

    def priced(rule):
        if rule.never():
            return run_to_failure(part, failure, rate, ages)
        charged, equations = _halved(
            _repeating(part, rule, failure, cycle, rate),
            _Equations.for_ever if rate > 0.0 else _Equations.a_unit_of_time,
            NEAR,
            says=False,
        )
        return charged[0], equations

    mean = _mean(part, _survival(part))
    ahead = max(1, math.ceil(mean / cycle))
    best, limits, least = None, None, math.inf
    tried: List[np.ndarray] = []

    def one(given, other) -> bool:
        return np.allclose(given, other, rtol=SAME, atol=SAME * mean)

    after = np.zeros(ages.size)
    for improved in range(MOST_RULES):
        for _ in range(ahead):
            decided, found, after = decide(after)
        if limits is not None and one(found, limits):
            return decided, improved  # by the best rule's own values
        if any(one(found, then) for then in tried):
            break
        tried.append(found)
        cost, valued = priced(rule_of(decided))
        if cost < least:
            best, limits, least = decided, found, cost
            if isinstance(valued, _Equations):
                valued = valued.by_age(ages)
            after = valued
    return best, improved
