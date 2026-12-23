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
from repyability.tests.accuracy.systems import Unit, is_planned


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
        down = count == "downtime"

        def marked(rule, moves=True):
            def both(state):
                now, met = state
                for size, after, counts in rule(now):
                    many = counts.get(count, 0.0)
                    yield size, (after, met), {"pairs": many * met}
                    if many and not met:
                        yield size * many, (after, 1), {}
                if moves and down and now[0] != "up" and not met:
                    yield 1.0, (now, 1), {}

            return both

        def gains(state):
            now, met = state
            return {"pairs": float(down and now[0] != "up" and met)}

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
        return 2 * pairs + (0.0 if down else self.by_period(ends)[count])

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
