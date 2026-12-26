"""A warm standby pair with general lives and repairs whose units are both
repaired at once, over time from new (UC-114): ``units=2``, ``k=1``, a spare
that uses its life at ``dormancy_factor`` ``d`` (above 0) while it waits, and
a switch that is sure. (Its long run: ``_standby_warm_both``. One repair at a
time: ``_standby_warm_window``, whose words and parts these are.)

**A unit on its own.** While one unit is known to work until a time, or to be
in repair until then, the other goes on alone: with a crew for each, nothing
that the one does matters to it. It fails and is repaired in turn, as one
unit does, and what it has come to by then (``Cells.met``) follows from how
long that was, and from how it began: new, or its repair just begun. So the
pair can be told by the time that the *one* has yet, in four kinds of start:

- a **run** of a unit that operates until it fails, ``s`` later, the other's
  repair just begun; or the other new, and waiting. Alone, using its life at
  the pace ``d``, the other by then waits, having used ``y'``: it is switched
  in, and a run from ``y'`` begins, the first one's repair just begun. Or it
  has ``w`` left of a repair: both are in repair;
- a **repair** that has ``w`` left, the other's just begun; or the other new,
  and operating. Alone, at the pace 1, the other by then operates, having used
  ``y``: the repaired one waits, new, and a run from ``y`` begins. Or it has
  ``w'`` left of a repair: the repaired one operates, new, for that long.

Each is taken in cells of how long it lasts, and is followed as in
``_lagged``. The pair is down while the other is, in the two kinds of a
repair, and fails as often as it does then, a repair just begun being one
such failure. Its units' failures are those, the ends of the runs and the
other's failures within them.

**From new** both have used nothing, and until one fails it is certain where
they are: as with one repair at a time, a run begins then. Of units dead on
arrival at 0, one alone leaves the other's run, and both their two repairs.
"""

from typing import Tuple

import numpy as np

from repyability.rbd import _lagged
from repyability.rbd import _standby_warm_window as _window
from repyability.rbd._standby_cycle import _values


class _Part:
    """One kind of start, over the cells between ``ends``: what the other
    unit, ``alone``, comes to by their end; and its failures by, and its
    probability of being down at, each end, and on average over each cell."""

    def __init__(self, cells: _window.Cells, alone, ends: np.ndarray):
        works, repaired, points = cells.met(alone, ends)
        #: A run from each node of the life used, in cells of its length;
        #: and the time left of a repair.
        self.runs = cells.ending @ (works @ _window._GL_W)
        self.left = repaired @ _window._GL_W
        self.ends = ends
        self.failures, self.down = alone.repairs(ends), alone.down(ends)
        self.failed = alone.repairs(points) @ _window._GL_W

    def values(self, starts: np.ndarray, h: float) -> np.ndarray:
        """While the ``starts`` of this kind (at each point of a grid of steps
        of ``h``) last: the probability that the other is down, and its
        failures by then; and how many are over."""
        on = _lagged.While(starts, self.ends, h)
        return np.array(
            [
                on.adds(self.down),
                on.adds(self.failures, self.failed),
                on.over.sum(axis=0),
            ]
        )


class _Kinds(_window.Cells):
    """The four kinds of start (see the module's notes), as ``parts``: the
    runs with the other's repair just begun, and with the other new; and the
    repairs, likewise. ``onto`` is the chance of each after each."""

    def __init__(self, pair: "WarmBothPair", horizon: float, k: int):
        super().__init__(pair, horizon, k)
        self.parts = [
            _Part(self, alone, ends)
            for alone, ends in (
                (pair.spare, self.runs),
                (pair.new_spare, self.runs),
                (pair.failed, self.downs),
                (pair.new, self.downs),
            )
        ]
        run, new_run, repair, new_repair = self.parts
        self.onto = np.block(
            [
                [run.runs, new_run.runs, 0.0 * repair.runs, 0.0 * repair.runs],
                [0.0 * run.runs, 0.0 * run.runs, repair.runs, new_repair.runs],
                [run.left, new_run.left, 0.0 * repair.left, 0.0 * repair.left],
                [0.0 * run.left, 0.0 * run.left, repair.left, new_repair.left],
            ]
        )


class WarmBothPair(_window.WarmPair):
    """A warm standby pair new at 0, both units repaired at once (see
    ``WarmPair``): ``others`` are the curves of a unit alone of its spares'
    lives (``Slower``), down at first and new, and of its lives, likewise."""

    #: So many that two halvings are mostly enough: a third takes most of the
    #: time, and a fourth would take minutes.
    closer, solutions = 1.5, 4
    what = "a warm standby pair with both units repaired at once"

    def __init__(self, life, repair, dormancy: float, others):
        super().__init__(life, repair, dormancy, others[0])
        self.new_spare, self.failed, self.new = (
            _window.Alone(
                curve, pace, new, (1.0 if new else self.no_time) * self.at_once
            )
            for curve, pace, new in zip(
                others[1:], (dormancy, 1.0, 1.0), (True, False, True)
            )
        )

    @property
    def _goes_on(self) -> float:
        """The chance that a unit that has failed is in repair once those of
        no time are over: it may have been put in, dead again."""
        return (1.0 - self.no_time) / (1.0 - self.dead * self.no_time)

    def _at_zero(self) -> Tuple[float, float]:
        # Of two dead, one may be back at once: put in as the other's repair
        # goes on, or to wait. The one beside a unit that works has a repair
        # of its own, as in every run.
        dead, no_time, fails = self.dead, self.no_time, self.at_once
        put_in = no_time * self._goes_on
        waits = no_time * (1.0 - self._goes_on)
        pair = 1.0 + no_time * fails + put_in * fails
        one = 2.0 * dead * (1.0 - dead) * no_time * fails
        return (
            dead**2 * pair,
            2.0 * dead + one + dead**2 * (pair - 1.0 + waits * fails),
        )

    def down(self, x: np.ndarray) -> np.ndarray:
        both = self._goes_on * (1.0 - self.no_time)
        both *= 1.0 + self.no_time * self.at_once
        lasts = _values(self.repair, x, "sf") / (1.0 - self.no_time)
        return self.dead**2 * both * lasts**2

    def _kinds(self, horizon: float, k: int) -> _Kinds:
        return _Kinds(self, horizon, k)

    def _values_on(self, kinds, h: float, n: int) -> np.ndarray:
        t, dead, parts = h * np.arange(n + 1), self.dead, kinds.parts
        first = np.cumsum([0, *(len(part.ends) - 1 for part in parts)])
        runs, repairs = slice(0, first[1]), slice(first[2], first[3])
        starts = np.zeros((first[-1], n + 1))
        starts[runs], until = self._from_new(kinds, t)
        at_once = 0.0
        if dead > 0.0:
            # One of the two at 0, or both.
            one = 2.0 * dead * (1.0 - dead)
            starts[runs] += one * kinds.ending[:, :1]
            over = _values(self.repair, kinds.downs, "ff")
            over[-1] = 1.0
            begins = dead**2 * np.diff(over)[:, None]
            starts[repairs] += begins
            if self.no_time > 0.0:
                # One's repair takes none: the other goes on alone until then,
                # and is in its own or works, the first waiting.
                at_once = dead**2 * self.no_time
                share = self.no_time * self._goes_on / (1.0 - self.no_time)
                starts[first[3] :] += share * begins
                starts[first[1] : first[2]] += (
                    at_once * (1.0 - self._goes_on) * kinds.ending[:, :1]
                )
        lag = _lagged.Lag(
            np.concatenate([part.ends[:-1] for part in parts]),
            np.concatenate([part.ends[1:] for part in parts]),
            h,
        )
        starts = _lagged.follow(starts, kinds.onto, lag)
        run, new_run, repair, new_repair = (
            part.values(starts[a:b], h)
            for part, a, b in zip(parts, first, first[1:])
        )
        fails = repair[1] + new_repair[1]
        fails += at_once * (1.0 + self.no_time * self.at_once)
        # The first repair of each run, and each repair, just begun is of a
        # failure counted already: as one of the first two units', or as the
        # end of the run before.
        begun = starts[runs].sum(axis=0) + starts[repairs].sum(axis=0)
        begun += at_once + self.units - 2.0 * dead
        units = run[1] + new_run[1] + fails - begun + run[2] + new_run[2]
        return np.array(
            [
                repair[0] + new_repair[0] - self.down(t),
                fails - self.failures,
                until + units,
            ]
        )
