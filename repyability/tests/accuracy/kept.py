"""A unit kept on a plant's calendar, followed from state to state
(``chain.Chain``) through each run and each stop of the plant: it ages while
the plant runs, and is repaired, replaced and tested at all hours.
"""

import copy
import math
from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Dict, Hashable, Optional

import numpy as np

from repyability.tests.accuracy.chain import Chain, exponential
from repyability.tests.accuracy.systems import Stages, Unit, is_planned


def lasted(rng, time: Stages, past: float = 0.0) -> float:
    """How long a time lasts, drawn by chance; or how much longer, of one
    that has lasted ``past`` already."""
    if not past and rng.random() < time.at_once:
        return 0.0
    chance = rng.random()
    for share, stage in time.begins(past):
        chance -= share
        if chance <= 0:
            break
    if stage[0] is None:
        return math.inf
    return float(rng.standard_gamma(stage[1])) / time.rate(stage)


class Played:
    """Runs of a unit: ``(run, what, time)`` of each repair and each planned
    work, and ``(run, from, to)`` of each time down, in quarters."""

    def __init__(self, runs: int, until: float, events: list, downs: list):
        self.runs, self.until = runs, until
        self.events = [e for e in events if e[2] < until]
        self.downs = np.array(downs, float).reshape(-1, 3)
        self.downs[:, 1:] = np.minimum(self.downs[:, 1:], until)

    def paid(self, ends, prices: Dict[str, float], worth) -> np.ndarray:
        """What each run (a column) pays for its events in each period up
        to ``ends`` (a row), money at a time being ``worth`` so much."""
        found = np.zeros((len(ends), self.runs))
        for what, price in prices.items():
            these = [
                (run, at) for run, kind, at in self.events if kind == what
            ]
            if these and price:
                run, at = np.array(these).T
                k = np.searchsorted(ends, at, "right")
                np.add.at(found, (k, run.astype(int)), price * worth(at))
        return found

    def lost(self, ends, added) -> np.ndarray:
        """What each run loses while it is down, ``added`` up by a time."""
        found = np.zeros((len(ends), self.runs))
        run, a, b = self.downs.T
        for k, (low, high) in enumerate(zip(np.r_[0.0, ends[:-1]], ends)):
            lost = added(np.clip(b, low, high)) - added(np.clip(a, low, high))
            np.add.at(found[k], run.astype(int), lost)
        return found


@dataclass
class Kept:
    """A ``unit`` from the start of a forecast, for as many quarters of an
    hour as ``running`` has: the share of each that it runs. Its
    replacement, or its test, is done as each of the quarters ``done``
    starts. A quarter of an hour is a ``step`` of the unit's clock."""

    unit: Unit
    running: np.ndarray
    done: np.ndarray
    step: float
    #: How many quarters before the start it was last known to work, at the
    #: unit's age then.
    before: int = 0
    #: What it is doing at the start (``Unit``'s states, by their chance)
    #: where that is not up at its age.
    state: Optional[Dict[Hashable, float]] = None

    def _rule(self):
        """What happens at a quarter of ``done``, with the stops planned
        work makes."""
        unit = self.unit
        if unit.tested:
            rule = partial(unit.test, full=True)
        else:
            rule = partial(unit.replacement, time=unit.replaced[1])

        def task(state):
            for chance, after, counts in rule(state):
                stops = float(state[0] == "up" and is_planned(after))
                yield chance, after, {**counts, "planned outages": stops}

        return task

    def chain(self) -> Chain:
        """Its states, and what they count, as it runs all the time."""
        start: Counter = Counter()
        begun: Counter = Counter()
        up = self.unit.new(self.unit.age)
        if self.state:
            up = [(chance, state, {}) for state, chance in self.state.items()]
        for chance, state, counts in up:
            start[state] += chance
            for count, amount in counts.items():
                begun[count] += chance * amount

        def gains(state):
            if state[0] == "up":
                return {}
            planned = float(is_planned(state))
            return {"downtime": 1.0, "planned downtime": planned}

        tasks = {"task": self._rule()} if self.done.size else {}
        chain = Chain(start, self.unit.moves, gains, tasks, begun)
        if self.before:
            n, rates = len(chain.states), chain.rates.copy()
            ages = [state[0] == "up" for state in chain.states]
            rates[np.flatnonzero(ages)] *= self.running[0]
            ran = exponential(rates, self.before * self.step)
            chain.start = np.r_[(chain.start @ ran)[:n], 0 * chain.start[n:]]
        return chain

    def by_period(self, ends, rate: float = 0.0) -> Dict[str, np.ndarray]:
        """What each count comes to in each period, up to the quarters
        ``ends``, in the money of the start at ``rate`` a quarter."""
        chain = self.chain()
        ages = [state[0] == "up" for state in chain.states]
        return self._followed(chain, ages, ends, rate)

    def squares(self, ends, count: str) -> np.ndarray:
        """The mean square of a ``count`` in each period. A second set of
        states takes in, at each thing counted, all who are there; what it
        then counts is every pair of them."""
        # (A time is counted for as long as the unit is in one of its states.)
        lasts = {
            "downtime": lambda state: state[0] != "up",
            "planned downtime": is_planned,
        }.get(count, lambda state: False)

        def marked(rule, moves=True):
            def both(state):
                now, met = state
                for size, after, counts in rule(now):
                    many = counts.get(count, 0.0)
                    yield size, (after, met), {"pairs": many * met}
                    if many and not met:
                        yield size * many, (after, 1), {}
                if moves and lasts(now) and not met:
                    yield 1.0, (now, 1), {}

            return both

        def gains(state):
            now, met = state
            return {"pairs": float(lasts(now) and met)}

        once = self.chain()
        start = {(s, 0): once.start[i] for i, s in enumerate(once.states)}
        tasks = {}
        if self.done.size:
            tasks["task"] = marked(self._rule(), moves=False)
        chain = Chain(start, marked(self.unit.moves), gains, tasks)
        # (Those taken in stay where they were too.)
        second = np.array([met == 1 for _, met in chain.states])
        for i in np.flatnonzero(~second):
            chain.rates[i, i] += chain.rates[i, : second.size][second].sum()
        ages = [now[0] == "up" for now, _ in chain.states]
        pairs = self._followed(chain, ages, ends, 0.0, second)["pairs"]
        # (An event is a pair with itself; a moment is no time.)
        alone = 0.0 if "downtime" in count else self.by_period(ends)[count]
        return 2 * pairs + alone

    def played(self, rng, runs: int) -> "Played":
        """So many runs of it, played one event at a time by chance: what a
        spread is judged by. (Known to work before the start is taken as at
        its age then.)"""
        unit, until = self.unit, float(len(self.running))
        ran = np.r_[0.0, np.cumsum(self.running) * self.step]
        quarters = np.arange(ran.size)

        def length(time) -> float:
            """How long, in quarters, one of no more than its stages is."""
            return 0.0 if time is None else lasted(rng, time) / self.step

        def fails(t: float, left: float) -> float:
            """When one has run for ``left`` more, from ``t`` on: at once
            for one dead on arrival, though the plant stands."""
            if not left:
                return t
            total = np.interp(t, quarters, ran) + left
            if total > ran[-1]:
                return math.inf
            return float(np.interp(total, ran, quarters))

        events, downs = [], []
        planned = unit.tested or unit.replaced
        for run in range(runs):
            t, age, due = 0.0, unit.age, [float(d) for d in self.done]
            while t < until:
                f = fails(t, lasted(rng, unit.life, age))
                due = [d for d in due if d >= t]
                while unit.tested and due and due[0] < f:
                    # Tested while it works, which takes it off line unaged.
                    d = due[0]
                    back = d + length(planned[2])
                    events.append((run, "work", d))
                    downs.append((run, d, back))
                    lost = np.interp((d, back), quarters, ran)
                    if math.isfinite(f):
                        f = fails(f, float(lost[1] - lost[0]))
                    due = [x for x in due if x > d and x >= back]
                stop = due[0] if due else math.inf
                if min(f, stop) >= until and f >= until:
                    break
                age = 0.0
                if unit.tested:
                    at = stop + length(planned[2])
                    if stop < until:
                        events.append((run, "work", stop))
                elif unit.replaced and stop < f:
                    t = stop + length(planned[1])
                    events.append((run, "work", stop))
                    downs.append((run, stop, t))
                    due = due[1:]
                    continue
                else:
                    at = f
                t = at + length(unit.repair)
                downs.append((run, f, t))
                if at < until:
                    events.append((run, "corrective", at))
        return Played(runs, until, events, downs)

    def _followed(self, chain, ages, ends, rate, cleared=None):
        """``by_period`` of a ``chain`` whose states that are ``ages`` move
        at the pace it runs at; the states ``cleared`` are emptied as each
        period starts."""
        n, step = len(chain.states), self.step
        running = np.round(self.running, 12)
        ages, states = np.flatnonzero(ages), np.arange(n)
        # (Money may gain with the time, as all states then do.)
        lift = max(-rate, 0.0) / step
        paced = {}
        for pace in np.unique(running):
            rates = chain.rates.copy()
            rates[ages] *= pace
            rates[states, states] -= rate / step
            rates[np.diag_indices_from(rates)] -= lift
            paced[pace] = copy.copy(chain)
            paced[pace]._powers = [
                exponential(rates, step) * math.exp(lift * step)
            ]
            rates[states, states] += lift
            paced[pace].rates = rates
        turns = np.flatnonzero(np.diff(running)) + 1
        done, over = set(self.done.tolist()), set(np.asarray(ends).tolist())
        row, now, found = chain.start.copy(), 0, []
        for at in np.unique(np.r_[turns, self.done, ends]).astype(int):
            row = paced[running[now]]._passed(row, at - now, step)
            now = at
            if at in over:
                found.append(row[n:].copy())
                row = row.copy()
                row[n:] = 0.0
                if cleared is not None:
                    row[:n][cleared] = 0.0
            if at in done:
                row = row @ chain.tasks["task"]
        by_period = np.array(found)
        return {name: by_period[:, i] for name, i in chain.names.items()}
