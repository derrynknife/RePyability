"""Lives of every kind a part can have, written from their formulas, and
the plain sums over them that a single part's right answers are made of.

A ``Life`` gives its survival, its failures and its density from the
textbook's formulas, and the surpyval model of itself that RePyability is
given. ``integral`` adds up over ages by Gauss's rule. ``Replaced`` follows
a part replaced whenever it fails, a small step at a time, and ``halved``
halves the step until the answer has settled.

Nothing here asks repyability for anything.
"""

import functools
import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
import surpyval as surv
from scipy import signal, special

from repyability.tests.accuracy.standard import RANGE, within

GAUSS = np.polynomial.legendre.leggauss(20)

#: The spread of each kind of life is drawn between these: the standard's
#: range (for a Weibull, the shapes from 12 down to 0.4).
SPREADS = {
    kind: RANGE["spread of a life"]
    for kind in ("weibull", "lognormal", "gamma")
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
        _, kind, first, second = self.modes[0]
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

    def log_lasts(self, t) -> np.ndarray:
        """The logarithm of ``lasts``: still a number at an age that is too
        great for that (but a gamma's, some 700 stages on)."""
        x = np.maximum(np.asarray(t, float) - self.offset, 0.0)
        logs: Dict[str, Callable] = {
            "weibull": lambda x, a, b: -((x / a) ** b),
            "lognormal": lambda x, m, s: special.log_ndtr((m - np.log(x)) / s),
            "gamma": lambda x, k, r: np.log(special.gammaincc(k, r * x)),
        }
        with np.errstate(divide="ignore"):
            each = [
                np.log(self.later * share) + logs[kind](x, a, b)
                for share, kind, a, b in self.modes
            ]
            each.append(np.full(x.shape, np.log(self.never)))
        return special.logsumexp(each, axis=0)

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
        return self.offset + self._moment(1)

    @property
    def spread(self) -> float:
        """The standard deviation of the same, over their mean."""
        past = self._moment(1)
        return math.sqrt(self._moment(2) - past**2) / (self.offset + past)

    def _moment(self, n: int) -> float:
        """The mean of the ``n``-th power of their lives past the offset."""

        def moment(kind, a, b):
            if kind == "weibull":
                return a**n * math.gamma(1 + n / b)
            if kind == "lognormal":
                return math.exp(n * a + (n * b) ** 2 / 2)
            return math.prod(a + i for i in range(n)) / b**n

        return sum(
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


def few_digits(x: float) -> float:
    """``x`` to ten binary digits: its whole multiples are then exact, and
    a time that is one of them is no more and no less than another way to
    the same."""
    digits, power = math.frexp(x)
    return math.ldexp(round(digits * 1024), power - 10)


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


#: The share dead on arrival and that which never fails, as ``RANGE`` says.
ENDS = {"dead": "share dead on arrival", "never": "share that never fails"}


def a_life(rng, mean: float = 1000.0, wears=False, shares=True) -> Life:
    """A life of the mean given, its kind and its spread drawn from the
    range; one in four of two modes, one in four with an offset, and with
    ``shares`` one in four with units dead on arrival, or that never fail, or
    some of each.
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
    more = {}
    if len(modes) == 1:
        if rng.random() < 0.25:
            more["offset"] = mean * float(rng.uniform(0.01, 1.0))
        if shares and rng.random() < 0.25:
            for name in (("dead",), ("never",), ("dead", "never"))[
                int(rng.integers(3))
            ]:
                more[name] = within(rng, ENDS[name])
            if sum(more.get(name, 0.0) for name in ENDS) > 0.99:
                return a_life(rng, mean, wears, shares)
    drawn = Life(modes, **more)
    # Two modes may spread further than either, and an offset narrows it.
    low, high = RANGE["spread of a life"]
    if low <= drawn.spread <= high:
        return drawn
    return a_life(rng, mean, wears, shares)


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


def least(
    f: Callable, low: float, high: float, points: int = 400, thirds: int = 80
) -> tuple:
    """Where ``f`` is least between ``low`` and ``high``, and its value:
    the best of a run of points spaced by their logarithm, then closed in
    on by ``thirds``."""
    tried = np.geomspace(low, high, points)
    found = [f(float(x)) for x in tried]
    i = int(np.argmin(found))
    a, b = float(tried[max(i - 1, 0)]), float(tried[min(i + 1, points - 1)])
    for _ in range(thirds):
        third = (b - a) / 3
        if f(a + third) <= f(b - third):
            b -= third
        else:
            a += third
    middle = (a + b) / 2
    return min((found[i], float(tried[i])), (f(middle), middle))[::-1]


def halved(
    work: Callable,
    steps: int,
    agree: float = 1e-6,
    most: int = 8,
    small: float = 1e-300,
):
    """``work(steps)`` with the steps doubled until two answers agree, each
    taken on from the last two as if the error fell by the same share
    again (Aitken). The arrays ``work`` gives are the answers; one smaller
    than ``small`` need only agree to a share of that."""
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
            size = np.maximum(np.abs(better), small)
            if np.all(np.abs(better - last) <= agree * size):
                return better
        last = better
    raise ArithmeticError("The step was halved and the answer did not settle.")


def drawn_again(problem: Callable) -> Callable:
    """A drawn problem that is drawn again, from the numbers that come next,
    where a right answer of its own does not settle (``halved``), about one
    in a hundred, or where it has nothing to ask."""

    @functools.wraps(problem)
    def settled(rng):
        while True:
            try:
                answers = list(problem(rng))
            except (ArithmeticError, np.linalg.LinAlgError):
                continue
            if answers:
                yield from answers
                return

    return settled


class Replaced:
    """A part replaced by a new one, in no time, whenever it fails and,
    with ``every``, when it reaches that age; the one in now is up at
    ``age``, and replaced after ``due`` more if that is given. It is followed
    on a grid of ``n`` steps up to ``until``, which ``every`` and ``due``
    (without it, ``every - age``) must be on. The life has no share dead on
    arrival.

    The chances and the expected numbers by a time that it adds up all
    rise from 0 without a jump. Between two points of the grid each is read
    on a line, against the exact chance of failing in the step and the mean
    age in it of those that do, so that for a constant failure rate it is
    exact."""

    def __init__(
        self, life: Life, until: float, n: int, every=None, age=0.0, due=None
    ):
        assert not life.dead
        self.life, self.n, self.step = life, n, until / n
        self.age = age
        self.last = self.steps(every)
        self.kept = 0.0 if every is None else float(life.lasts(every))
        self.kept_now = self.kept / float(life.lasts(age))
        if due is not None:
            self.kept_now = float(life.lasts(age + due) / life.lasts(age))
        elif every is not None:
            due = every - age
        self.due = self.steps(due)
        self.new = self._ended(0.0, self.last)
        self.now = self.new
        if age or self.due != self.last:
            self.now = self._ended(age, self.due)

    def steps(self, time) -> int:
        """``time`` in steps (past the end of the grid for None)."""
        if time is None:
            return 2 * self.n + 1
        found = round(time / self.step)
        assert math.isclose(found * self.step, time, abs_tol=1e-9 * self.step)
        return found

    def _ended(self, age: float, last: int) -> tuple:
        """The failure of a part up at ``age``, if it comes within ``last``
        steps: the chance of it by each time; its chance in each step
        shared between the step's start and its end so as to keep the mean
        time of those in it; and that chance."""
        n, h, dense = min(self.n, last), self.step, self.life.density
        x, w = GAUSS
        ages = age + np.arange(n + 1) * h
        at = dense(ages[:-1, None] + h * (1 + x) / 2) * h / 2
        fails, end = at @ w, at @ (w * (1 + x) / 2)
        # The step in which the density starts, where it may have no bound,
        # is summed from the chance of having failed (and the one before,
        # which a rounding may take it for). Far past it the density says
        # more: hardly any may fail of a part so old.
        kink, failed = self.life.offset, self.life.failed
        begins = round((kink - age) / h)
        near = {begins - 1, begins, *([0] if age < kink + 8 * h else [])}
        for k in near & set(range(n)):
            a, b = ages[k], ages[k + 1]
            by = failed(b)
            fails[k] = by - failed(a)
            end[k] = integral(lambda u: by - failed(u), a, b, kink) / h
        rest = np.zeros((3, self.n + 1))
        rest[0, 1 : n + 1] = fails
        rest[1, :n] = fails - end
        rest[2, 1 : n + 1] = end
        rest /= float(self.life.lasts(age))
        return np.cumsum(rest[0]), rest[1], rest[2], rest[0]

    def after(self, rises: np.ndarray, first=None) -> np.ndarray:
        """``rises``, chances or numbers by each time, put off to after a
        part's failure: a new one's, or the ``first``."""
        _, start, end, _ = first or self.new
        return np.convolve(start + end, rises)[: len(rises)]

    def failures(self) -> np.ndarray:
        """The expected number of failures by each time."""
        by, start, end, _ = self.new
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
        nothing, fails, planned, dates = self._next(begin)
        size, found = self.n - begin, Counter({(0, 0): nothing})
        for i, j, chance in self._runs(fails, [(0, 1.0)]):
            found[i + 1, j] += chance
        for i, j, chance in self._runs(planned, [(0, 1.0)]):
            found[i, j + 1] += chance
        # One put in on a date, and still there; or failed first.
        for off, chance in dates:
            for j, left in enumerate(range(size - off, 0, -self.last)):
                if left <= self.last:
                    works = float(self.life.lasts(left * self.step))
                    found[0, j + 1] += chance * self.kept**j * works
        for i, j, chance in self._runs(self.new[3][: size + 1], dates, 1):
            found[i, j + 1] += chance
        return dict(found)

    def _runs(self, put_in: np.ndarray, dates: list, failed: int = 0):
        """``(i, j, chance)`` of just ``i`` failures and ``j`` planned
        replacements more, in any order, before the end, after a part is
        put in, in each step with the chance ``put_in`` (after so many
        ``failed`` of those ``i``); it is put off by each of ``dates``'
        steps, with its chance."""
        size = len(put_in) - 1
        # Of a part put in in a step, by the steps since: that it still
        # works, and is not yet old enough to be replaced.
        ages = np.arange(min(size + 1, self.last))
        works = self.life.lasts(ages * self.step) - self.new[1][: ages.size]
        for i in range(failed, 10**6):
            for off, chance in dates:
                for j, left in enumerate(range(size - off, -1, -self.last)):
                    recent = put_in[max(left + 1 - ages.size, 0) : left + 1]
                    none = recent[::-1] @ works[: recent.size]
                    ways = math.comb(i + j, j) * self.kept**j
                    yield i, j, chance * ways * none
            put_in = self.after(put_in)
            if put_in.sum() < 1e-17:
                return

    def _next(self, begin: int) -> tuple:
        """The first event from step ``begin`` on: the chance that there is
        none; the chance in each step since then that it is a failure; that
        it is the planned replacement of a part put in after a failure; and
        ``(step, chance)`` for each planned replacement that no failure has
        moved. (Each is a sum of chances, which keeps the digits of small
        ones.)"""
        size, last, lasts = self.n - begin, self.last, self.life.lasts
        fails, planned = np.zeros(size + 1), np.zeros(size + 1)
        nothing, dates = 0.0, []
        # The part in at the start, and those put in on dates since.
        put_in, chance, by, due = 0, 1.0, self.now[3], self.due
        first, old = self.age, float(lasts(self.age))
        while put_in < begin or put_in == 0:
            if put_in + due >= begin:
                age = begin - put_in
                fails[1:] += chance * by[age + 1 : age + size + 1]
                if put_in + due >= self.n:
                    age = first + (self.n - put_in) * self.step
                    nothing += chance * float(lasts(age)) / old
            put_in += due
            chance *= self.kept if due == last else self.kept_now
            if begin <= put_in < self.n:
                dates.append((put_in - begin, chance))
            by, due, first, old = self.new[3], last, 0.0, 1.0
        if begin:
            # Those put in after a failure, evenly through each step: the
            # chance of failing in one is a mean over the step's ages.
            failures = self.failures()
            put_in_by = failures + self.planned(failures, chain=False)
            put_in_by = np.diff(put_in_by, prepend=0.0)
            oldest = min(begin, last)
            rate = put_in_by[begin - oldest + 1 : begin + 1][::-1]
            _, start, end, _ = self.new
            by = (start + end)[: oldest + size]
            fails[1:] += np.correlate(by, rate, "valid")[1:]
            some = np.arange(max(1, last - begin + 1), min(size, last) + 1)
            planned[some] += self.kept * put_in_by[begin - last + some]
            ages = np.arange(min(oldest, max(last - size, 0))) + size
            works = lasts(ages * self.step) - start[ages]
            nothing += float(rate[: ages.size] @ works)
        return nothing, fails, planned, dates


@functools.lru_cache(maxsize=None)
def replacements(
    life: Life,
    until: float,
    age=0.0,
    rate=0.0,
    every=None,
    unit=None,
    due=None,
    agree=1e-6,
) -> tuple:
    """The expected number of failures up to ``until`` of a part replaced
    in no time whenever it fails and at the age ``every``, and of those
    planned replacements before then, each discounted to now at ``rate``;
    the one in now is ``age`` old and working, or put in now if that is 0,
    and replaced after ``due`` more where that is not when it is ``every``
    old. ``until``, ``every`` and ``due`` (or ``every - age``) are whole
    numbers of ``unit``s. Good to about ``agree``.

    A share dead on arrival is replaced at once, by a unit that may be
    dead too: a unit put in brings ``d / (1 - d)`` failures at once, and
    lives as those that are not dead."""
    dead, alive = life.dead, working(life)
    whole = 1 if unit is None else round(until / unit)
    each = max(1, math.ceil(256 / whole))

    def work(steps):
        part = Replaced(alive, until, whole * steps, every, age, due)
        failures = part.failures()
        numbers = np.stack([failures, part.planned(failures)])
        now = np.exp(-rate * np.linspace(0, until, whole * steps + 1))
        inside = (now * numbers)[:, 1:] + (now * numbers)[:, :-1]
        return now[-1] * numbers[:, -1] + rate * part.step / 2 * inside.sum(1)

    # (A density with no bound where an offset ends, between two points of
    # the grid, settles slowly.)
    failures, planned = halved(work, each, agree, most=10)
    more = (failures + planned + (not age)) * dead / (1 - dead)
    return float(failures + more), float(planned)


@functools.lru_cache(maxsize=None)
def counted(
    life: Life,
    start: float,
    end: float,
    age=0.0,
    every=None,
    unit=None,
    parts=1,
) -> np.ndarray:
    """The chance of each number of failures (rows) and of planned
    replacements (columns) from ``start`` on and before ``end``, of a part
    replaced in no time whenever it fails and at the age ``every``, and
    ``age`` old now. The times are whole numbers of ``unit``s. A chance is
    good to some 1e-4 of itself down to 1e-12, or to as much closer as there
    are ``parts`` whose counts are to be added up: one that takes ``m`` of a
    chance is off by ``m`` times what that is. Any dead on arrival are counted
    by ``with_the_dead``."""
    if life.dead:
        table = counted(working(life), start, end, age, every, unit, parts)
        return with_the_dead(table, life.dead, start == 0 == age)
    whole = 1 if unit is None else round(end / unit)
    each = max(1, math.ceil(128 / whole))

    def table(steps):
        part = Replaced(life, end, whole * steps, every, age)
        return part.counts(start)

    first = {at: p for at, p in table(each).items() if p > 1e-24}
    size = tuple(max(at[k] for at in first) + 1 for k in (0, 1))

    def work(steps):
        found = np.zeros(size)
        for at, chance in table(steps).items():
            if at[0] < size[0] and at[1] < size[1]:
                found[at] = chance
        return found

    return halved(work, each, agree=1e-4 / parts, small=1e-12)


def in_a_row(life: Life, until: float) -> np.ndarray:
    """The chance of each number of failures by ``until``, in closed form,
    of a part of one gamma life from new, with none dead on arrival and
    replaced in no time whenever it fails: ``n`` lives in a row are a gamma
    life of ``n`` times the stages, and ``n`` offsets."""
    ((_, kind, stages, rate),) = life.modes
    assert kind == "gamma" and not life.dead
    most = 16
    while True:
        n = np.arange(1, most + 1)
        x = rate * np.maximum(until - n * life.offset, 0.0)
        fails = life.later**n
        by = fails * special.gammainc(n * stages, x)
        if by[-1] < 1e-17:
            break
        most *= 2
    # Each as a difference of the smaller of the two chances.
    by = np.r_[1.0, by, 0.0]
    fewer = np.r_[0.0, 1 - fails + fails * special.gammaincc(n * stages, x)]
    fewer = np.r_[fewer, 1.0]
    return np.where(by[1:] > 0.5, np.diff(fewer), -np.diff(by))


def a_gamma_life(rng, mean: float, shares=True) -> Life:
    """A gamma life of any spread in the range, one in four with an offset
    and, with ``shares``, one in two with units dead on arrival, that never
    fail, or some of each."""
    low, high = SPREADS["gamma"]
    spread = math.exp(rng.uniform(math.log(low), math.log(high)))
    offset, more = 0.0, {}
    if spread < 0.5 and rng.random() < 0.5:
        offset = 0.5 * mean * float(rng.uniform(0.01, 1.0))
        spread /= 1 - offset / mean  # (of what is past the offset)
    if shares and rng.random() < 0.5:
        for name in (("dead",), ("never",), ("dead", "never"))[
            int(rng.integers(3))
        ]:
            more[name] = float(rng.uniform(0.001, 0.5))
    numbers = of_spread("gamma", mean - offset, spread)
    return Life(((1.0, "gamma", *numbers),), offset, **more)


def working(life: Life) -> Life:
    """The life of a unit that was not dead on arrival."""
    return Life(life.modes, life.offset, 0.0, life.never / (1 - life.dead))


def with_the_dead(table: np.ndarray, dead: float, new: bool) -> np.ndarray:
    """``table``, the chances of the numbers of failures and of planned
    replacements of units that worked as they were put in, with those that
    were ``dead``: before each unit put in, at a failure, at a planned
    replacement and, if it is ``new``, at the start, each number ``k`` of
    them has the chance ``dead ** k (1 - dead)``, one unit at a time."""
    before = [np.ones(1)]
    each = (1 - dead) * dead ** np.arange(math.ceil(-60 / math.log(dead)))
    for _ in range(sum(table.shape) - 1):
        before.append(np.convolve(before[-1], each))
    found = np.zeros((table.shape[0] + len(before[-1]), table.shape[1]))
    for (i, j), chance in np.ndenumerate(table):
        more = before[i + j + new]
        found[i : i + len(more), j] += chance * more
    seen = np.flatnonzero(found.max(axis=1) > 1e-16)
    return found[: seen[-1] + 1]


def together(*tables: np.ndarray) -> np.ndarray:
    """The chances of the counts of independent parts added up."""
    found = np.ones((1, 1))
    for table in tables:
        found = signal.convolve(found, table, method="direct")
    return found


def on_dates(
    life: Life, dates, start: float, end: float, age=0.0, unit=None
) -> np.ndarray:
    """``counted``, of a part replaced on ``dates`` whatever its age (and
    whenever it fails) in place of at an age: between two dates it is run
    to failure from new, apart from what came before."""
    if life.dead:
        table = on_dates(working(life), dates, start, end, age, unit)
        return with_the_dead(table, life.dead, start == 0 == age)
    marks = [0.0, *dates, math.inf]
    tables = []
    for low, high in zip(marks, marks[1:]):
        begin, stop = max(low, start), min(high, end)
        if stop > begin:
            old = age if low == 0.0 else 0.0
            tables.append(
                counted(life, begin - low, stop - low, old, unit=unit)
            )
    planned = sum(start <= date < end for date in dates)
    found = together(*tables)
    return np.pad(found, ((0, 0), (planned, 0)))


def on_shuts(
    life: Life, cycle: float, shuts, unplanned: float, rate, anytime, n: int
) -> float:
    """What a rule over shuts costs a unit of time in the long run, or with
    a discount ``rate`` its equivalent steady cost from a new part at 0.

    ``shuts`` are ``(time, age, price)``: at each ``time`` of a ``cycle``
    that repeats, a part at least ``age`` old is replaced for ``price``;
    ``anytime`` is an ``(age, price)`` at which it is replaced on any day.
    A failure is replaced at once for ``unplanned``.

    All that matters when a part is put in is where in the cycle that is.
    The cycle is cut into ``n`` cells, on which every time and age here must
    fall; a part is put in at a cell's edge (at a shut, or an age after
    one) or, after a failure in a cell, at its middle. One dead on arrival
    is a failure there and then, and the next is put in at the same place."""
    h = cycle / n
    at = np.arange(2 * n) / 2  # where it is put in, in cells
    lasts = np.full(len(at), math.inf)
    paid = np.zeros(len(at))
    if anytime:
        lasts[:], paid[:] = anytime[0] / h, anytime[1]
    # The first of each shut's times at which it is old enough; of two at
    # one time, the one that takes the younger parts.
    for time, age, price in sorted(shuts, key=lambda shut: shut[1:]):
        after = np.maximum(age / h, 1e-6)
        first = np.ceil((at + after - time / h) / n - 1e-9) * n + time / h
        sooner = first - at < lasts - 1e-6
        if anytime and age < anytime[0]:
            sooner |= np.isclose(first - at, anytime[0] / h)
        lasts = np.where(sooner, first - at, lasts)
        paid = np.where(sooner, price, paid)
    ends = np.minimum(lasts, math.ceil(life.ends / h))
    # Sums over the ages, by halves of a cell.
    halves = np.arange(round(2 * ends.max()) + 1) / 2 * h
    served = summed(lambda u: np.exp(-rate * u) * life.lasts(u), halves)
    failed = summed(lambda u: np.exp(-rate * u) * life.failed(u), halves)
    served, failed = (np.r_[0.0, np.cumsum(x)] for x in (served, failed))
    k = np.round(2 * ends).astype(int)
    then = np.exp(-rate * ends * h)
    planned = then * life.lasts(ends * h) * np.isfinite(lasts)
    fails = then * life.failed(ends * h) + rate * failed[k]
    costs = paid * planned + unplanned * fails
    # From where one is put in to where the next is.
    moves = np.diag(np.full(2 * n, life.dead))
    for i, start in enumerate(at):
        edge = np.arange(int(start) + 1, start + ends[i], 1.0)
        ages = np.r_[0.0, edge - start, ends[i]]
        ages = ages[np.r_[True, np.diff(ages) > 1e-9]]
        chance = np.diff(life.failed(ages * h))
        middle = (ages[1:] + ages[:-1]) / 2
        cell = np.floor(start + middle).astype(int) % n
        np.add.at(moves[i], 2 * cell + 1, chance * np.exp(-rate * middle * h))
        moves[i, int(round(2 * (start + ends[i]))) % (2 * n)] += planned[i]
    if rate:
        value = np.linalg.solve(np.eye(2 * n) - moves, costs)
        return rate * float(value[0])
    # The long run: how often a part is put in at each place.
    balance = moves.T - np.eye(2 * n)
    balance[0] = 1.0
    often = np.linalg.solve(balance, np.eye(2 * n)[0])
    return float(often @ costs / (often @ served[k]))


def unseen(life: Life, tests, until: float, shown: float, age: float, n):
    """A unit working at ``age`` now, whose failure nobody sees until one
    of the ``tests``, or whatever comes at the rate ``shown`` and finds it
    failed; it is then replaced by a new one in no time. The chance that it
    is failed just before and just after each point of a grid of ``n``
    steps up to ``until``, which the tests must be on.

    New units are put in at a test, or evenly through a step: what has
    failed of them by a time is the chance of a life's having ended, or its
    mean over a step of ages. In a step, what is shown is counted from the
    mean of the chances at its two ends."""
    h = until / n
    at = np.arange(n + 1) * h
    marks = np.round(np.asarray(tests, float) / h).astype(int)
    assert np.allclose(marks * h, tests, rtol=0, atol=1e-6 * h)
    ended = life.failed(at)
    over = summed(life.failed, at)
    for k in {0, int(life.offset / h)} & set(range(n)):
        over[k] = integral(life.failed, at[k], at[k + 1], life.offset)
    over = np.r_[0.0, over / h]  # by the step of ages, from the first
    old = life.dead if age == 0 else float(life.failed(age))
    first = (life.failed(age + at) - old) / (1 - old)
    put_in, within = np.zeros(n + 1), np.zeros(n + 1)
    before, after = np.zeros(n + 1), np.zeros(n + 1)
    b, half, more = 0, shown * h / 2, over[1] - 1
    for k in range(1, n + 1):
        # Those working at the last test, step b, that have failed since,
        # less those shown since then.
        i = np.arange(b)
        failing = first[k] - first[b] + put_in[b] * ended[k - b]
        failing += put_in[i] @ (ended[k - i] - ended[b - i])
        if shown:
            i = np.arange(1, b + 1)
            failing += within[i] @ (over[k - i + 1] - over[b - i + 1])
            i = np.arange(b + 1, k)
            failing += within[i] @ (over[k - i + 1] - 1)
            failing += half * after[k - 1] * more
            failing /= 1 - half * more
            within[k] = half * (after[k - 1] + failing)
        before[k] = after[k] = failing
        if k in marks:
            b, put_in[k], after[k] = k, failing, failing * life.dead
    return before, after


@dataclass(frozen=True)
class Fleet:
    """Units that differ. One of frailty ``u`` fails ``u`` times as often
    as the fleet's typical one, whose failures by an age come to ``(age /
    often) ** faster``, and is mended each time as old as it was, for
    ``mended``. It is written off, for ``ended``, at ``u ** ties`` times the
    hazard that adds up to ``(age / lasts) ** wears`` by an age. ``u`` is
    drawn from a gamma distribution of mean 1 and variance ``varies``.
    Costs and times are discounted at ``rate``."""

    often: float
    faster: float
    lasts: float
    wears: float
    varies: float
    ties: float
    mended: float
    ended: float
    rate: float = 0.0

    @property
    def spread(self) -> float:
        """The spread of the times to a write-off, over all the units."""
        shape = 1 / self.varies

        def moment(n):
            less = n * self.ties / self.wears
            if less >= shape:
                return math.inf
            fewer = math.lgamma(shape - less) - math.lgamma(shape)
            one = math.gamma(1 + n / self.wears)
            return one * math.exp(fewer + less * math.log(shape))

        if math.isinf(moment(2)):
            return math.inf
        return math.sqrt(moment(2) / moment(1) ** 2 - 1)

    @functools.cached_property
    def units(self) -> tuple:
        """Frailties and the weight of each, over pieces of their logarithm
        that lengthen towards 0, down to where the few units that all but
        never fail no longer add to a mean life."""
        shape = 1 / self.varies
        most = math.log(60 * self.varies + 8)
        deep = most + 5 + 40 / max(shape - self.ties / self.wears, 0.1)
        ends = most - np.r_[0.0, np.geomspace(0.05, deep, 60)][::-1]
        x, w = np.polynomial.legendre.leggauss(8)
        half = np.diff(ends)[:, None] / 2
        u = np.exp((ends[:-1, None] + half * (1 + x)).ravel())
        chance = (
            shape * np.log(u / self.varies)
            - u / self.varies
            - math.lgamma(shape)
        )
        weight = (half * w).ravel() * np.exp(chance)
        kept = weight > 1e-20
        return u[kept], weight[kept]

    def _ahead(self, u: np.ndarray, age: float, until=None) -> tuple:
        """For units of each frailty ``u`` at ``age``, a row for each, over
        nodes of the time ahead up to the age ``until`` (or until all but
        none is left): the discounted chance of still being in service, by
        each node's weight, and the rates of failing and of being written
        off; the failures expected by then; and the chance of reaching
        ``until``, discounted."""
        u = np.asarray(u, float)[:, None]
        tied = u**self.ties
        past = tied * (age / self.lasts) ** self.wears
        last = self.lasts * ((past + 45) / tied) ** (1 / self.wears)
        if until is not None:
            last = np.full(last.shape, until)
        x, w = np.polynomial.legendre.leggauss(8)
        ends = np.r_[0.0, np.geomspace(1e-12, 1, 61)]
        half = np.diff(ends)[:, None] / 2
        share = (ends[:-1, None] + half * (1 + x)).ravel()
        t = age + share * (last - age)
        failures = u * (t / self.often) ** self.faster
        ended = tied * (t / self.lasts) ** self.wears
        then = np.exp(past - ended - self.rate * (t - age))
        reach = past - tied * (last / self.lasts) ** self.wears
        return (
            then * (half * w).ravel() * (last - age),
            self.faster * failures / t,
            self.wears * ended / t,
            failures - u * (age / self.often) ** self.faster,
            np.exp(reach - self.rate * (last - age))[:, 0],
        )

    def kept(self, units: tuple, age: float, until=None, new=0.0) -> tuple:
        """The mean cost and time from ``age`` on of units kept until they
        are written off, or replaced for ``new`` at the age ``until``."""
        u, weight = units
        here, fails, ends, _, reach = self._ahead(u, age, until)
        cost = (here * (self.mended * fails + self.ended * ends)).sum(1)
        if until is not None:
            cost += new * reach
        return weight @ cost, weight @ here.sum(1)

    def counted(self, units: tuple, age: float, last: float, most=30) -> list:
        """The same of units replaced at each count of failures from
        ``age`` on, up to ``most``: the failure they are replaced at costs
        ``last``."""
        u, weight = units
        here, fails, ends, more, _ = self._ahead(u, age)
        exactly, fewer, found = np.exp(-more), np.zeros(more.shape), []
        for k in range(1, most + 1):
            cost = fails * (self.mended * fewer + last * exactly)
            fewer = fewer + exactly
            cost = here * (cost + self.ended * ends * fewer)
            found.append(
                (weight @ cost.sum(1), weight @ (here * fewer).sum(1))
            )
            exactly = exactly * more / k
        return found


def one_after_another(first: Life, second: Life, t: float) -> tuple:
    """The chance that two lives one after the other are over by ``t``, and
    that they are not. Of the time past both offsets, one of the two takes
    less than half: each part is summed by parts, so that a density is
    asked for only from that half on, where it has a bound."""
    rest = t - first.offset - second.offset
    if rest <= 0:  # one of them at least was dead on arrival
        over = first.dead * float(second.failed(t))
        over += second.dead * float(first.failed(t))
        over -= first.dead * second.dead
        return over, 1 - over
    until = first.offset + rest / 2, second.offset + rest / 2
    pairs = (first, second, until[0]), (second, first, until[1])

    def together(of: Callable) -> float:
        """What is over (or not) of each by a time, with the other then
        ending at ``t``."""
        found = 0.0
        for a, b, end in pairs:
            ends = edges(0, end, a.offset, t - b.offset)
            found += math.fsum(
                summed(lambda x, a=a, b=b: of(a, x) * b.density(t - x), ends)
            )
        return found

    over = together(Life.failed)
    over += float(first.failed(until[0]) * second.failed(until[1]))
    left = together(Life.lasts)
    left += float(first.lasts(t) + second.lasts(t))
    left -= float(first.lasts(until[0]) * second.lasts(until[1]))
    return over, left
