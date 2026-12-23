"""Lives of every kind a part can have, written from their formulas, and
the plain sums over them that a single part's right answers are made of.

A ``Life`` gives its survival, its failures and its density from the
textbook's formulas, and the surpyval model of itself that RePyability is
given. ``integral`` adds up over ages by Gauss's rule. ``Replaced`` follows
a part replaced whenever it fails, a small step at a time, and ``halved``
halves the step until the answer has settled.

Nothing here uses repyability.
"""

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
import surpyval as surv
from scipy import signal, special

GAUSS = np.polynomial.legendre.leggauss(20)

#: The spread of each kind of life is drawn between these: the standard's
#: range, and for a Weibull the shapes from 6 down to a half.
SPREADS = {
    "weibull": (0.194, 2.236),
    "lognormal": (0.1, 3.0),
    "gamma": (0.1, 3.0),
}


@dataclass(frozen=True)
class Life:
    """A life. ``modes`` are its ``(share, kind, first, second)``: a
    Weibull's scale and shape, a lognormal's mu and sigma, a gamma's number
    of stages and their rate. An exponential is the Weibull of shape 1.
    ``offset`` is an age before which none fails, ``dead`` the share dead
    on arrival and ``never`` the share that never fails."""

    modes: Tuple[Tuple[float, str, float, float], ...]
    offset: float = 0.0
    dead: float = 0.0
    never: float = 0.0

    def model(self):
        """The surpyval model of this life."""
        kinds = {
            "weibull": surv.Weibull,
            "lognormal": surv.LogNormal,
            "gamma": surv.Gamma,
        }
        (_, kind, first, second) = self.modes[0]
        if len(self.modes) > 1:
            return surv.MixtureModel.from_params(
                kinds[kind],
                [[a, b] for _, _, a, b in self.modes],
                [share for share, _, _, _ in self.modes],
            )
        more: Dict[str, float] = {}
        if self.offset:
            more["gamma"] = self.offset
        if self.dead:
            more["f0"] = self.dead
        if self.never:
            more["lfp_p"] = 1 - self.never
        if kind == "weibull" and second == 1.0:
            return surv.Exponential.from_params([1 / first], **more)
        return kinds[kind].from_params([first, second], **more)

    def _over(self, t, functions: Dict[str, Callable]) -> np.ndarray:
        """Each mode's function of the time past the offset, by its
        share."""
        x = np.maximum(np.asarray(t, float) - self.offset, 0.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return sum(
                share * functions[kind](x, a, b)
                for share, kind, a, b in self.modes
            )

    @property
    def later(self) -> float:
        """The share that fails after it is put in."""
        return 1.0 - self.dead - self.never

    def failed(self, t) -> np.ndarray:
        """The chance of having failed by age ``t``."""
        return self.dead + self.later * self._over(
            t,
            {
                "weibull": lambda x, a, b: -np.expm1(-((x / a) ** b)),
                "lognormal": lambda x, m, s: special.ndtr((np.log(x) - m) / s),
                "gamma": lambda x, k, r: special.gammainc(k, r * x),
            },
        )

    def lasts(self, t) -> np.ndarray:
        """The chance of lasting past age ``t``."""
        return self.never + self.later * self._over(
            t,
            {
                "weibull": lambda x, a, b: np.exp(-((x / a) ** b)),
                "lognormal": lambda x, m, s: special.ndtr((m - np.log(x)) / s),
                "gamma": lambda x, k, r: special.gammaincc(k, r * x),
            },
        )

    def density(self, t) -> np.ndarray:
        """The rate at which new units fail at age ``t``, above 0."""
        t = np.asarray(t, float)
        dense = self.later * self._over(
            t,
            {
                "weibull": lambda x, a, b: (
                    b / a * (x / a) ** (b - 1) * np.exp(-((x / a) ** b))
                ),
                "lognormal": lambda x, m, s: (
                    np.exp(-0.5 * ((np.log(x) - m) / s) ** 2)
                    / (x * s * math.sqrt(2 * math.pi))
                ),
                "gamma": lambda x, k, r: np.exp(
                    k * math.log(r)
                    + (k - 1) * np.log(x)
                    - r * x
                    - math.lgamma(k)
                ),
            },
        )
        return np.where(t > self.offset, dense, 0.0)

    @property
    def mean(self) -> float:
        """The mean life of those that fail after they are put in."""

        def moment(kind, a, b):
            if kind == "weibull":
                return a * math.gamma(1 + 1 / b)
            if kind == "lognormal":
                return math.exp(a + b * b / 2)
            return a / b

        return self.offset + sum(
            share * moment(kind, a, b) for share, kind, a, b in self.modes
        )

    def time_to(self, age: float, rate: float = 0.0) -> float:
        """The mean time in service up to ``age``, discounted at
        ``rate``."""
        return integral(
            lambda u: np.exp(-rate * u) * self.lasts(u), 0, age, self.offset
        )

    def failures_to(self, age: float, rate: float = 0.0) -> float:
        """The chance of failing by ``age``, each failure discounted at
        ``rate`` to when the unit was put in (by parts, so that no density
        is asked for near 0, where it may have no bound)."""
        found = math.exp(-rate * age) * float(self.failed(age))
        if rate:
            found += rate * integral(
                lambda u: np.exp(-rate * u) * self.failed(u),
                0,
                age,
                self.offset,
            )
        return found

    @property
    def ends(self) -> float:
        """An age that all but none of those that fail reach."""
        ages = self.offset + self.mean * np.geomspace(1, 1e9, 400)
        past = self.lasts(ages) - self.never
        return float(ages[np.argmax(past <= 1e-17)])


def exponential(mean: float, **more) -> Life:
    return Life(((1.0, "weibull", mean, 1.0),), **more)


def weibull(scale: float, shape: float, **more) -> Life:
    return Life(((1.0, "weibull", scale, shape),), **more)


def of_spread(kind: str, mean: float, spread: float) -> tuple:
    """The two numbers of a distribution of a mean and a spread (standard
    deviation over mean)."""
    if kind == "lognormal":
        square = math.log1p(spread**2)
        return math.log(mean) - square / 2, math.sqrt(square)
    if kind == "gamma":
        return 1 / spread**2, 1 / (mean * spread**2)
    # A Weibull's shape is found by halving: its spread falls as it rises.
    low, high = 0.2, 30.0
    for _ in range(60):
        shape = math.sqrt(low * high)
        ratio = math.gamma(1 + 2 / shape) / math.gamma(1 + 1 / shape) ** 2
        low, high = (shape, high) if ratio - 1 > spread**2 else (low, shape)
    return mean / math.gamma(1 + 1 / shape), shape


def a_life(rng, mean: float = 1000.0, wears=False, shares=True) -> Life:
    """A life of the mean given, its kind and its spread drawn from the
    range; one in four of two modes, one in four with an offset, and with
    ``shares`` one in four with units dead on arrival or that never fail.
    With ``wears``, one whose failures come ever faster at first (a spread
    below 0.8)."""
    kind = str(rng.choice(["weibull", "lognormal", "gamma", "exponential"]))
    if kind == "exponential" and not wears:
        modes = ((1.0, "weibull", mean, 1.0),)
    else:
        kind = "weibull" if kind == "exponential" else kind
        low, high = SPREADS[kind]
        spread = math.exp(
            rng.uniform(math.log(low), math.log(0.8 if wears else high))
        )
        modes = ((1.0, kind, *of_spread(kind, mean, spread)),)
        if rng.random() < 0.25:
            early = float(rng.uniform(0.02, 0.5))
            sooner = mean * float(rng.uniform(0.05, 0.5))
            narrow = of_spread(kind, sooner, float(rng.uniform(low, 1.0)))
            modes = ((early, kind, *narrow), (1 - early, *modes[0][1:]))
    if len(modes) > 1:
        return Life(modes)
    more = {}
    if rng.random() < 0.25:
        more["offset"] = mean * float(rng.uniform(0.01, 1.0))
    if shares and rng.random() < 0.25:
        name = str(rng.choice(["dead", "never"]))
        more[name] = float(rng.uniform(0.001, 0.5))
    return Life(modes, **more)


def edges(a: float, b: float, *kinks: float, decade: int = 8) -> np.ndarray:
    """The ends of the pieces ``integral`` takes between ``a`` and ``b``:
    each stretch between kinks spaced by the logarithm of the distance
    from where it starts, so that a function with a power of that distance
    in it is followed from the start."""
    marks = [a, *sorted(k for k in set(kinks) if a < k < b), b]
    fine = np.r_[0.0, np.geomspace(1e-16, 1.0, 16 * decade + 1)]
    found = [low + (high - low) * fine for low, high in zip(marks, marks[1:])]
    return np.unique(np.concatenate(found))


def summed(f: Callable, ends: np.ndarray) -> np.ndarray:
    """The integral of ``f`` over each piece between ``ends``."""
    x, w = GAUSS
    half = np.diff(ends) / 2
    at = ends[:-1, None] + half[:, None] * (1 + x)
    return (f(at.ravel()).reshape(at.shape) @ w) * half


def integral(f: Callable, a: float, b: float, *kinks: float) -> float:
    """The integral of ``f`` from ``a`` to ``b``, bent at ``kinks``."""
    if not b > a:
        return 0.0
    return math.fsum(summed(f, edges(a, b, *kinks)))


def least(f: Callable, low: float, high: float, points: int = 400) -> tuple:
    """Where ``f`` is least between ``low`` and ``high``, and its value:
    the best of a run of points spaced by their logarithm, then closed in
    on by thirds."""
    tried = np.geomspace(low, high, points)
    found = [f(float(x)) for x in tried]
    i = int(np.argmin(found))
    a, b = float(tried[max(i - 1, 0)]), float(tried[min(i + 1, points - 1)])
    for _ in range(80):
        third = (b - a) / 3
        if f(a + third) <= f(b - third):
            b -= third
        else:
            a += third
    middle = (a + b) / 2
    return min((found[i], float(tried[i])), (f(middle), middle))[::-1]


def halved(work: Callable, steps: int, agree: float = 1e-6, most: int = 8):
    """``work(steps)`` with the steps doubled until two answers agree, each
    taken on from the last two as if the error fell by the same share
    again (Aitken). The arrays ``work`` gives are the answers."""
    rows = [np.asarray(work(steps * 2**i), float) for i in range(2)]
    last = None
    for i in range(2, most):
        rows.append(np.asarray(work(steps * 2**i), float))
        a, b, c = rows[-3:]
        fall = (c - b) - (b - a)
        with np.errstate(divide="ignore", invalid="ignore"):
            ahead = c - (c - b) ** 2 / fall
        # Only where the error does fall, by a half or more each time.
        steady = np.abs(c - b) <= 0.75 * np.abs(b - a)
        better = np.where(steady & np.isfinite(ahead), ahead, c)
        if last is not None:
            size = np.maximum(np.abs(better), 1e-300)
            if np.all(np.abs(better - last) <= agree * size):
                return better
        last = better
    raise ArithmeticError("The step was halved and the answer did not settle.")


class Replaced:
    """A part replaced by a new one, in no time, whenever it fails and,
    with ``every``, when it reaches that age; the one in now is up at
    ``age``. It is followed on a grid of ``n`` steps up to ``until``, which
    ``every`` and ``every - age`` must be on. The life has no share dead on
    arrival.

    The chances and the expected numbers by a time that it adds up all
    rise from 0 without a jump. Between two points of the grid each is read
    on a line, against the exact chance of failing in the step and the mean
    age in it of those that do, so that for a constant failure rate it is
    exact."""

    def __init__(self, life: Life, until: float, n: int, every=None, age=0.0):
        assert not life.dead
        self.life, self.n, self.step = life, n, until / n
        self.age = age
        self.last = self.steps(every)
        self.due = self.steps(None if every is None else every - age)
        self.kept = 0.0 if every is None else float(life.lasts(every))
        self.kept_now = self.kept / float(life.lasts(age))
        self.new = self._ended(0.0, self.last)
        self.now = self._ended(age, self.due) if age else self.new

    def steps(self, time) -> int:
        """``time`` in steps (past the end of the grid for None)."""
        if time is None:
            return 2 * self.n + 1
        found = round(time / self.step)
        assert math.isclose(found * self.step, time, abs_tol=1e-9 * self.step)
        return found

    def _ended(self, age: float, last: int) -> tuple:
        """The failure of a part up at ``age``, if it comes within ``last``
        steps: the chance of it by each time, and its chance in each step
        shared between the step's start and its end so as to keep the mean
        time of those in it."""
        n, h, dense = min(self.n, last), self.step, self.life.density
        x, w = GAUSS
        low = age + np.arange(n) * h
        at = dense(low[:, None] + h * (1 + x) / 2) * h / 2
        fails, end = at @ w, at @ (w * (1 + x) / 2)
        # The step in which the density starts, where it may have no bound,
        # is summed from the chance of having failed.
        kink, failed = self.life.offset, self.life.failed
        for k in {0, int((kink - age) / h)} & set(range(n)):
            a, b = low[k], low[k] + h
            by = failed(b)
            fails[k] = by - failed(a)
            end[k] = integral(lambda u: by - failed(u), a, b, kink) / h
        rest = np.zeros((3, self.n + 1))
        rest[0, 1 : n + 1] = fails
        rest[1, :n] = fails - end
        rest[2, 1 : n + 1] = end
        rest /= float(self.life.lasts(age))
        return np.cumsum(rest[0]), rest[1], rest[2]

    def after(self, rises: np.ndarray, first=None) -> np.ndarray:
        """``rises``, chances or numbers by each time, put off to after a
        part's failure: a new one's, or the ``first``."""
        _, start, end = first or self.new
        return np.convolve(start + end, rises)[: len(rises)]

    def failures(self) -> np.ndarray:
        """The expected number of failures by each time."""
        by, start, end = self.new
        back = -(start + end)
        back[0] += 1.0
        if self.last <= self.n:
            back[self.last] -= self.kept
        fresh = signal.lfilter([1.0], back, by)
        found = self.now[0] + self.after(fresh, self.now)
        if self.due <= self.n:
            left = self.n + 1 - self.due
            found[self.due :] += self.kept_now * fresh[:left]
        return found

    def planned(self, failures: np.ndarray, chain: bool = True) -> np.ndarray:
        """The expected number of planned replacements before each time,
        given that of ``failures``: each part that lasts brings one, as
        long after it was put in. Without ``chain``, only those after at
        least one failure."""
        found = np.zeros(self.n + 1)
        if chain:
            found[self.due + 1 :] = self.kept_now
        for k in range(self.last + 1, self.n + 1):
            before = k - self.last
            found[k] += self.kept * (failures[before] + found[before])
        return found

    def counts(self, start: float = 0.0) -> Dict[Tuple[int, int], float]:
        """The chance of each number of failures and of planned
        replacements from ``start`` on and before the end of the grid."""
        begin = self.steps(start)
        fails, planned, dates = self._next(begin)
        size, found = self.n - begin, Counter()
        found[0, 0] = 1 - fails[-1] - planned[-1] - sum(p for _, p in dates)
        for i, j, chance in self._runs(fails, self.after(fails), [(0, 1.0)]):
            found[i + 1, j] += chance
        for i, j, chance in self._runs(
            planned, self.after(planned), [(0, 1.0)]
        ):
            found[i, j + 1] += chance
        fresh = np.r_[0.0, np.ones(size)]
        for i, j, chance in self._runs(fresh, self.new[0][: size + 1], dates):
            found[i, j + 1] += chance
        return dict(found)

    def _runs(self, now: np.ndarray, then: np.ndarray, dates: list):
        """``(i, j, chance)`` of just ``i`` failures and ``j`` planned
        replacements more, in any order, before the end, after something
        that has happened by each time with the chance ``now``, and has had
        a failure since with the chance ``then``; it is put off by each of
        ``dates``' steps, with its chance."""
        size = len(now) - 1
        for i in range(10**6):
            for off, chance in dates:
                for j, left in enumerate(range(size - off, -1, -self.last)):
                    none = now[left] - then[left]
                    if left >= self.last:
                        none -= self.kept * now[left - self.last]
                    ways = math.comb(i + j, j) * self.kept**j
                    yield i, j, chance * ways * none
            if then[size] < 1e-17:
                return
            now, then = then, self.after(then)

    def _next(self, begin: int) -> tuple:
        """The first event from step ``begin`` on: the chance by each time
        since then that it is a failure; that it is the planned
        replacement of a part put in after a failure; and ``(step,
        chance)`` for each planned replacement that no failure has moved."""
        size, last = self.n - begin, self.last
        fails, planned = np.zeros(size + 1), np.zeros(size + 1)
        dates = []
        # The part in at the start, and those put in on dates since.
        put_in, chance, by, due = 0, 1.0, self.now[0], self.due
        while put_in < begin or put_in == 0:
            if put_in + due >= begin:
                age = begin - put_in
                fails += chance * (by[age : age + size + 1] - by[age])
            put_in += due
            chance *= self.kept if due == last else self.kept_now
            if begin <= put_in < self.n:
                dates.append((put_in - begin, chance))
            by, due = self.new[0], last
        if begin:
            # Those put in after a failure, evenly through each step: the
            # chance of failing by a time is a mean over the step's ages.
            failures = self.failures()
            put_in_by = failures + self.planned(failures, chain=False)
            oldest = min(begin, last)
            rate = np.diff(put_in_by[begin - oldest : begin + 1])[::-1]
            by = (self.new[0] + self.new[1])[: oldest + size]
            fails += np.correlate(by, rate, "valid") - by[:oldest] @ rate
            due = np.minimum(begin - last + np.arange(size + 1), begin)
            past = np.where(due > 0, put_in_by[np.maximum(due, 0)], 0.0)
            planned += self.kept * (past - past[0])
        return fails, planned, dates
