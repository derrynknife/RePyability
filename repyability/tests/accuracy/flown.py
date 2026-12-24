"""Missions through phases, worked out by counting: each part fails in one of
the phases or in none, and every combination of those is looked at.

Nothing here uses repyability. The sums only add numbers that are not
negative, so a small chance has as many right digits as a large one.
"""

import functools
import itertools
import math
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.unrepaired import Life, area, when


@dataclass(frozen=True)
class Shared:
    """A ``share`` of a life's hazard, as a life."""

    life: Any
    share: float

    def aged(self, age: float) -> "Shared":
        return Shared(self.life.aged(age), self.share)

    def lasts(self, t):
        return np.exp(self.share * self._used(t))

    def fails(self, t):
        return -np.expm1(self.share * self._used(t))

    def _used(self, t):
        """The logarithm of the chance of lasting."""
        lasts, fails = self.life.lasts(t), self.life.fails(t)
        with np.errstate(divide="ignore"):
            return np.where(fails < 0.5, np.log1p(-fails), np.log(lasts))

    def density(self, t):
        lasts = self.life.lasts(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(lasts > 0, self.life.density(t) / lasts, 0.0)
        return self.share * rate * self.lasts(t)

    @property
    def bends(self):
        return self.life.bends


def chance_of_failing(chance: float) -> Life:
    """A part that has failed from the start with a ``chance``, or never
    does."""
    return Life("exponential", (1.0,), at_once=chance, never=1 - chance)


@dataclass(frozen=True)
class Use:
    """How a phase uses a part: it ages by ``by`` over the phase, on
    ``life``; ``sure``, it cannot fail, as when it is ``idle`` too: not
    used at all."""

    life: Any
    by: float
    sure: bool = False
    idle: bool = False


@dataclass
class Phase:
    """A phase ``lasting`` so long, that goes on while ``works`` is true of
    the parts that are up. ``uses`` says how it uses each part."""

    name: str
    lasting: float
    works: Callable[[frozenset], bool]
    uses: Dict[Any, Use]


class Part:
    """One part through the phases: its chance of failing in each."""

    def __init__(self, uses: Sequence[Use]):
        self.uses, self.ages, self.alive = list(uses), [0.0], [1.0]
        self.lives: List[Any] = []
        for j, use in enumerate(uses):
            age = self.ages[-1]
            # One that no phase has run may be dead on arrival; the life of
            # one that has surely failed does not matter.
            new = all(each.idle for each in uses[:j]) or not self.alive[-1]
            self.lives.append(use.life if new else use.life.aged(age))
            lasts = 1.0 if use.sure else float(self.lives[-1].lasts(use.by))
            self.alive.append(self.alive[-1] * lasts)
            self.ages.append(age + use.by)

    def chances(self, phase: int, x) -> np.ndarray:
        """Its chance of failing in each phase up to ``phase``, stopped a
        share ``x`` of the way through it, and of not having failed: a row
        each."""
        x = np.atleast_1d(np.asarray(x, float))
        rows = [
            self._failing(j, np.ones_like(x) if j < phase else x)
            for j in range(phase + 1)
        ]
        use, left = self.uses[phase], self.alive[phase] * np.ones_like(x)
        if not use.sure:
            left = left * self.lives[phase].lasts(x * use.by)
        return np.array([*rows, left])

    def _failing(self, phase, x):
        use = self.uses[phase]
        if use.sure:
            return np.zeros_like(x)
        return self.alive[phase] * self.lives[phase].fails(x * use.by)

    def density(self, phase: int, x) -> np.ndarray:
        """The density of its failing, by share of the phase."""
        use = self.uses[phase]
        if use.sure or not use.by:
            return np.zeros_like(x)
        found = self.lives[phase].density(x * use.by)
        return self.alive[phase] * use.by * found

    @property
    def first(self) -> int:
        """The first phase it can fail in, or past the last."""
        can = (j for j, use in enumerate(self.uses) if not use.sure)
        return next(can, len(self.uses))


class Outcomes:
    """Every combination of the phases that the ``parts`` fail in, up to
    the last of ``phases``, and the phase that each fails the mission in."""

    def __init__(self, parts, phases: Sequence[Phase]):
        self.parts, self.none = list(parts), len(phases)
        count = len(self.parts)
        self.fails_in = np.array(
            list(product(range(self.none + 1), repeat=count))
        )
        self.ends = np.full(len(self.fails_in), self.none)
        places = 2 ** np.arange(count)
        for j in reversed(range(self.none)):
            works = np.array(
                [
                    phases[j].works(
                        frozenset(itertools.compress(self.parts, up[::-1]))
                    )
                    for up in product((False, True), repeat=count)
                ]
            )
            self.ends[~works[(self.fails_in > j) @ places]] = j
        # Which parts have failed before the last phase, in it, or not.
        self.stood = np.maximum(self.fails_in - self.none + 2, 0) @ (
            3 ** np.arange(count)
        )

    def total(self, chances, which, without=()) -> np.ndarray:
        """The chance of the combinations ``which``, the parts ``without``
        left out. Only the chances of the last phase and of none are by
        time, so the others are multiplied and added up first."""
        before = np.where(which, 1.0, 0.0)
        for part, fails_in in zip(self.parts, self.fails_in.T):
            if part not in without:
                past = np.r_[chances[part][: self.none - 1, 0], 1.0, 1.0]
                before = before * past[fails_in]
        found = np.bincount(self.stood, before, 3 ** len(self.parts))[:, None]
        for part in self.parts:
            stands = np.ones((3, 1))
            if part not in without:
                last = chances[part][self.none - 1 :]
                stands = np.vstack([np.ones_like(last[:1]), last])
            each = found.reshape(-1, 3, found.shape[1])
            found = (each * stands).sum(1)
        return found[0]

    def moved(self, part, to: int) -> np.ndarray:
        """The place of each combination with ``part`` failing in phase
        ``to`` instead."""
        i = self.parts.index(part)
        size = (self.none + 1) ** (len(self.parts) - 1 - i)
        there = np.arange(len(self.fails_in))
        return there + (to - self.fails_in[:, i]) * size

    def decided(self, part, by: int, against: int) -> np.ndarray:
        """The combinations with ``part`` failing in phase ``by`` that get
        through, and would not were it to fail in ``against``."""
        here = self.fails_in[:, self.parts.index(part)] == by
        lost = self.ends[self.moved(part, against)] != self.none
        return here & (self.ends == self.none) & lost


class Mission:
    """The ``phases`` of a mission, in order."""

    def __init__(self, phases: Sequence[Phase]):
        self.phases = list(phases)
        self.names = list(phases[0].uses)
        self.parts = {
            name: Part([phase.uses[name] for phase in phases])
            for name in self.names
        }
        self.starts = [0.0]
        for phase in self.phases:
            self.starts.append(self.starts[-1] + phase.lasting)
        self.lasts = self.starts[-1]
        self.last = len(self.phases) - 1

    @functools.cache
    def outcomes(self, phase: int) -> Outcomes:
        return Outcomes(self.names, self.phases[: phase + 1])

    def chances(self, phase=None, x=1.0) -> Dict[Any, np.ndarray]:
        """Each part's chances of failing in each phase up to ``phase``."""
        phase = self.last if phase is None else phase
        return {
            name: part.chances(phase, x) for name, part in self.parts.items()
        }

    def held(self, chances, works=(), failed=()) -> Dict[Any, np.ndarray]:
        """``chances`` with the parts named never failing, or failed from the
        first phase that each can fail in."""
        found = dict(chances)
        for name in (*works, *failed):
            sure = np.zeros_like(chances[name])
            first = self.parts[name].first
            sure[-1 if name in works else first] = 1.0
            found[name] = sure
        return found

    def result(self, chances) -> Tuple[np.ndarray, np.ndarray]:
        """The chances of getting through and of not, at the whole
        mission's end."""
        outcomes = self.outcomes(self.last)
        through = outcomes.ends > self.last
        return (
            outcomes.total(chances, through)[0],
            outcomes.total(chances, ~through)[0],
        )

    def failing(self, phase=None, x=1.0, chances=None) -> np.ndarray:
        """The chance that it fails in each phase, a row each."""
        phase = self.last if phase is None else phase
        chances = chances or self.chances(phase, x)
        outcomes = self.outcomes(phase)
        return np.array(
            [
                outcomes.total(chances, outcomes.ends == j)[0]
                for j in range(phase + 1)
            ]
        )

    def at_start(self, phase: int) -> np.ndarray:
        """``failing`` as a phase starts, or ends if it takes no time."""
        return self.failing(phase, 0.0 if self.phases[phase].lasting else 1.0)

    def at(self, t):
        """The phase under way at a time, the last to start by then, and
        the share of it that is over."""
        phase = max(j for j in range(self.last + 1) if self.starts[j] <= t)
        lasting = self.phases[phase].lasting
        return phase, (t - self.starts[phase]) / lasting if lasting else 1.0

    def fails(self, t) -> np.ndarray:
        """The chance that it has failed by each time."""
        return np.array([self.failing(*self.at(x)).sum() for x in t])

    def works(self, t) -> np.ndarray:
        """The chance that it has not failed by each time."""
        return np.array([self.lasting(*self.at(x))[0] for x in t])

    def lasting(self, phase: int, x) -> np.ndarray:
        """The chance that it has not failed a share ``x`` into a phase."""
        outcomes = self.outcomes(phase)
        through = outcomes.ends > phase
        return outcomes.total(self.chances(phase, x), through)

    def rates(self, phase: int, x) -> np.ndarray:
        """The density with which each part's failing fails the mission, by
        share of the phase: a row a part."""
        outcomes, chances = self.outcomes(phase), self.chances(phase, x)
        found = []
        for name, part in self.parts.items():
            decided = outcomes.decided(name, outcomes.none, phase)
            others = outcomes.total(chances, decided, without=(name,))
            found.append(others * part.density(phase, x))
        return np.array(found)

    def density(self, t) -> np.ndarray:
        """The density of its failing at each time."""
        found = []
        for time in t:
            phase, x = self.at(time)
            lasting = self.phases[phase].lasting
            each = self.rates(phase, np.array([x])).sum() if lasting else 0.0
            found.append(each / lasting if lasting else 0.0)
        return np.array(found)

    def smooth(self, t) -> bool:
        """Whether its density just after ``t`` is near that at ``t``."""
        phase, x = self.at(t)
        now, soon = self.rates(phase, np.array([x, x + 1e-9])).sum(0)
        return bool(np.isclose(now, soon, rtol=0.1))

    def over(self, f, phase: int, until=1.0):
        """The integral of ``f`` of the share of a phase that is over."""
        marks = {0.0, until}
        for name, part in self.parts.items():
            use = self.phases[phase].uses[name]
            for bend in use.life.bends if use.by else ():
                x = (bend - part.ages[phase]) / use.by
                marks |= {x} if 0 < x < until else set()
        return area(f, sorted(marks))

    def caused(self, t=None) -> np.ndarray:
        """The chance that each part's failing, within the phases, fails the
        mission by ``t``."""
        last, x = self.at(self.lasts if t is None else t)
        found = np.zeros(len(self.names))
        for j in range(last + 1):
            until = x if j == last else 1.0
            if self.phases[j].lasting and until:
                rates = functools.partial(self.rates, j)
                found += self.over(lambda s: rates(s).T, j, until)
        return found

    @functools.cached_property
    def runs(self) -> float:
        """The mean time it runs, to its failure or its end."""
        return sum(
            phase.lasting * self.over(functools.partial(self.lasting, j), j)
            for j, phase in enumerate(self.phases)
            if phase.lasting
        )

    @functools.cached_property
    def failed_at(self) -> float:
        """The mean time at which it fails, of those that do."""
        total = 0.0
        for j, (start, phase) in enumerate(zip(self.starts, self.phases)):
            total += start * self.at_start(j)[j]
            if phase.lasting:

                def later(x, j=j, start=start, lasting=phase.lasting):
                    return (start + lasting * x) * self.rates(j, x).sum(0)

                total += self.over(later, j)
        return total / self.failing().sum()

    def failed_by(self, share: float) -> float:
        """The time by which a ``share`` of missions have failed: a phase's
        start where the share is passed there."""
        for j, (start, phase) in enumerate(zip(self.starts, self.phases)):
            if self.at_start(j).sum() >= share:
                return start
            if self.failing(j, 1.0).sum() >= share:

                def fails(s, j=j, lasting=phase.lasting):
                    return self.failing(j, min(1.0, s / lasting)).sum()

                return start + when(fails, share)
        raise ValueError("So many never fail.")

    def slopes(self, name, moves: Sequence[float]) -> float:
        """How the chance of getting through moves as the chance that part
        ``name`` lasts to each phase's end moves by ``moves``."""
        outcomes, chances = self.outcomes(self.last), self.chances()
        found = 0.0
        for j, move in enumerate(moves):
            decided = outcomes.decided(name, j + 1, j)
            found += move * outcomes.total(chances, decided, (name,))[0]
        return found

    @functools.cached_property
    def cuts(self) -> List[frozenset]:
        """The smallest sets of ``(part, phase)``, the part failed by that
        phase's end, that fail the mission, none implied by another."""
        found = set()
        for j, phase in enumerate(self.phases):
            sets = [
                frozenset(p for p, out in zip(self.names, row) if out)
                for row in product((False, True), repeat=len(self.names))
            ]
            down = [s for s in sets if not phase.works({*self.names} - s)]
            found |= {
                frozenset((part, j) for part in s)
                for s in down
                if not any(other < s for other in down)
            }

        def follows(cut, other):
            """Whether ``other`` has occurred whenever ``cut`` has."""
            by = dict(cut)
            return all(part in by and by[part] <= j for part, j in other)

        return [
            cut
            for cut in found
            if not any(follows(cut, other) for other in found - {cut})
        ]

    def named_in_cuts(self, name) -> Tuple[float, float]:
        """The chance that some cut set naming a part has occurred, and the
        sum of their chances."""
        outcomes, chances = self.outcomes(self.last), self.chances()
        cuts = [dict(cut) for cut in self.cuts if name in dict(cut)]
        place = {part: i for i, part in enumerate(self.names)}
        some = np.zeros(len(outcomes.ends), bool)
        apart = 0.0
        for cut in cuts:
            each = [
                outcomes.fails_in[:, place[p]] <= j for p, j in cut.items()
            ]
            some |= np.logical_and.reduce(each) if each else True
            apart += math.prod(
                float(chances[p][: j + 1].sum()) for p, j in cut.items()
            )
        return float(outcomes.total(chances, some)[0]), apart


@dataclass(frozen=True)
class Set:
    """How a phase sets a block of a mission that a chain follows: its
    ``state`` (``"working"``, ``"guaranteed"``, ``"not_needed"`` or
    ``"standby"``), the ``rate`` of each stage of its life in the phase,
    and on standby the chance that it ``starts`` when it is called on, and
    how fast it ages while ``idle``."""

    state: str
    rate: float
    starts: float = 1.0
    idle: float = 0.0


@dataclass
class Stepped:
    """A phase ``steps`` of the clock long. ``sets`` says how it sets each
    block, those on standby in the order that they are called on."""

    name: str
    steps: int
    works: Callable[[frozenset], bool]
    sets: Dict[str, Set]


class Followed:
    """A mission whose blocks' lives are of exponential stages, followed
    from state to state by the guide's rules.

    ``stages`` is how many each block's life has, and ``step`` the length of
    the clock's step. ``repairs`` gives those that are repaired the
    ``(stages, rate)`` of a repair. ``works`` and ``failed`` name the blocks
    held: never failing (nor failing to start), and failed from the first
    phase that each can fail in.

    A guaranteed block ages and does not fail, so at the end of the phase it
    is one that has lasted to its age. Where its life is of several stages
    that age must be known: it has not waited, ageing at another pace, nor
    been repaired.

    A state is the phase and each block's ``(what it is doing, stages
    left)``: running (``"runs"``), waiting (``"idle"``, or ``"ready"`` once
    it has started in the phase and been stood down), under repair
    (``"mends"``) or ``"down"``; or ``("failed", phase)``."""

    def __init__(self, legs, stages, step, repairs={}, works=(), failed=()):
        self.legs, self.names, self.step = legs, list(stages), step
        self.stages, self.repairs = stages, repairs
        self.never, self.gone = set(works), {}
        for name in failed:
            sets = [leg.sets[name] for leg in legs]
            can = [
                j
                for j, how in enumerate(sets)
                if how.rate and how.state != "guaranteed"
            ]
            self.gone[name] = can[0] if can else len(legs)
        new = tuple(("runs", stages[name]) for name in self.names)
        start: Dict[Any, float] = {}
        for chance, state, _ in self.begins(0, new):
            start[state] = start.get(state, 0.0) + chance
        self.chain = Chain(
            start,
            self.moves,
            lambda state: {
                "failed" if state[0] == "failed" else "goes on": 1.0
            },
            {
                j: functools.partial(self.boundary, j)
                for j in range(1, len(legs))
            },
        )
        ends = np.cumsum([leg.steps for leg in legs])
        self.schedule = [(int(end), j) for j, end in enumerate(ends[:-1], 1)]
        self.steps = int(ends[-1])

    def boundary(self, phase, state):
        """The start of a phase, by the state before."""
        if state[0] == "failed":
            return [(1.0, state, {})]
        ahead = [(1.0, state[1:])]
        for i, name in enumerate(self.names):
            if self.legs[phase - 1].sets[name].state != "guaranteed":
                continue
            if self.stages[name] == 1:
                continue
            lasting = self.lasting(name, phase)
            ahead = [
                (chance * share, (*now[:i], (doing, left), *now[i + 1 :]))
                for chance, now in ahead
                for doing in [now[i][0]]
                for share, left in (
                    lasting if doing == "runs" else [(1.0, now[i][1])]
                )
            ]
        return [
            (chance * share, *after)
            for chance, now in ahead
            for share, *after in self.begins(phase, now)
        ]

    def lasting(self, name, phase):
        """The chance of each number of stages left to a block that has
        lasted to the start of a phase."""
        aged = 0.0
        for leg in self.legs[:phase]:
            how = leg.sets[name]
            if how.state == "standby" and how.idle != 1 or self.repairs:
                raise ValueError(f"The age of {name!r} is not known.")
            aged += how.rate * leg.steps * self.step
        done = np.arange(self.stages[name])
        chances = np.array([aged**k / math.factorial(k) for k in done])
        chances /= chances.sum()
        return [(float(c), len(done) - int(k)) for k, c in zip(done, chances)]

    def begins(self, phase, blocks):
        """Each live block as the phase sets it, the ones it needs called
        on."""
        after = []
        for name, (doing, left) in zip(self.names, blocks):
            if phase >= self.gone.get(name, len(self.legs)):
                after.append(("down", 0))
            elif doing in ("down", "mends"):
                after.append((doing, left))
            else:
                waits = self.legs[phase].sets[name].state == "standby"
                after.append(("idle" if waits else "runs", left))
        return self.settled(phase, tuple(after))

    def _works(self, phase, blocks) -> bool:
        sets = self.legs[phase].sets
        up = {
            name
            for name, (doing, _) in zip(self.names, blocks)
            if doing == "runs" or sets[name].state == "not_needed"
        }
        return self.legs[phase].works(frozenset(up))

    def settled(self, phase, blocks):
        """What follows once the blocks on standby have been called on."""
        found = []
        ahead = [(1.0, blocks, ())]
        sets = self.legs[phase].sets
        waiting = [name for name in sets if sets[name].state == "standby"]
        for name in waiting:
            i, tried = self.names.index(name), []
            for chance, now, started in ahead:
                doing, left = now[i]
                if doing not in ("idle", "ready") or self._works(phase, now):
                    tried.append((chance, now, started))
                    continue
                sure = doing == "ready" or name in self.never
                starts = 1.0 if sure else sets[name].starts
                on = (*now[:i], ("runs", left), *now[i + 1 :])
                off = (*now[:i], ("down", 0), *now[i + 1 :])
                tried.append((chance * starts, on, (*started, i)))
                if starts < 1:
                    tried.append((chance * (1 - starts), off, started))
            ahead = tried
        for chance, now, started in ahead:
            if not self._works(phase, now):
                found.append((chance, ("failed", phase), {}))
                continue
            for i in reversed(started):
                back = (*now[:i], ("ready", now[i][1]), *now[i + 1 :])
                now = back if self._works(phase, back) else now
            found.append((chance, (phase, *now), {}))
        return found

    def moves(self, state):
        """The changes from a state while its phase goes on."""
        if state[0] == "failed":
            return []
        phase, blocks, found = state[0], state[1:], []
        for i, (name, (doing, left)) in enumerate(zip(self.names, blocks)):

            def to(*after, i=i):
                return (*blocks[:i], after, *blocks[i + 1 :])

            how = self.legs[phase].sets[name]
            if doing == "down":
                continue
            if doing == "mends":
                rate = self.repairs[name][1]
                new = to("runs", self.stages[name])
                then = to("mends", left - 1) if left > 1 else new
                found.append((rate, (phase, *then), {}))
                continue
            rate = 0.0 if how.state == "guaranteed" else how.rate
            rate *= 1.0 if doing == "runs" else how.idle
            if not rate or name in self.never:
                continue
            if left > 1:
                found.append((rate, (phase, *to(doing, left - 1)), {}))
                continue
            mends = name in self.repairs
            lost = (
                to("mends", self.repairs[name][0]) if mends else to("down", 0)
            )
            found += [
                (rate * chance, *after)
                for chance, *after in self.settled(phase, lost)
            ]
        return found

    def failing(self, at) -> np.ndarray:
        """The chance that it has failed in each phase, a row each."""
        return np.array(
            [
                at.probability(lambda state: state == ("failed", j))
                for j in range(len(self.legs))
            ]
        )

    @functools.cached_property
    def fails(self) -> np.ndarray:
        """The chance that it fails in each phase, in the end."""
        return self.failing(self.at([self.steps]))[:, 0]

    def at(self, steps):
        """The chain after each count of ``steps`` of the clock."""
        return self.chain.follow(steps, self.step, self.schedule)

    @property
    def losing(self) -> np.ndarray:
        """How fast each state leads to the mission's failing."""
        n = len(self.chain.states)
        lost = [i for i, s in enumerate(self.chain.states) if s[0] == "failed"]
        return self.chain.rates[:n, lost].sum(1)
