"""Several parts side by side as one chain, each part's lives and repairs in
stages (``_exponentials.stages``), up to the system's first failure.

A ``Part`` is one component by itself: its states are the stages of what it
is in (a life, a repair, a test ...: a *kind* of state), and what moves it
from one to another is an ``Act``, a matrix over its states, at a rate or at
a date. The chain's states are the parts' side by side, and its moves are the
parts' own; a part that fails while the system works, and does without it no
more, is the system's first failure, where the chain ends. One that goes off
line for planned work may take the system down too: that is no failure, the
chain goes on, and what fails until the system is back takes nothing down.

Parts that are alike, and stand alike in the structure, are not told apart:
a state is one of each set that only changing them places tells apart, so
four alike units take a few thousand states and not a hundred thousand.

The chain is followed by its matrix (``Followed``): over a short span by the
exponential's series, and over twice, four times ... as long by multiplying
that by itself, so a time is the product of a few of these, however short a
repair is beside it. Beside its states it has two columns: the chance that
the system has failed, and the time it has gone without, which both add up as
themselves.
"""

import itertools
import math
from functools import cached_property
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np

from repyability.rbd._phase_type import Unaffordable
from repyability.utils.vectors import ROUNDED, WITHIN

#: The most states of a chain, whose matrix is worked with whole.
MOST_STATES = 2_400
#: The most kinds of state side by side that are looked through.
_MOST_PLACES = 20_000
#: The most work done to follow chains for one answer, in products of two
#: numbers: about a minute of one processor core.
MOST_WORK = 1.5e12
#: The terms of the exponential's series, over a span that few leave in.
_TERMS, _FEW = 16, 0.5
#: How many products of whole matrices are done in the time of one of a
#: matrix kept by its entries.
_SPARSE = 15


class Act(NamedTuple):
    """What moves a part: from each of its states (rows), to which ones, as
    it ``moves`` and as it moves by a failure (``fails``): out of a state it
    works in, or as it is put in dead, and into those a failure leads to.
    One at a rate leaves the rest to the diagonal; one at a date says of
    every state where it goes."""

    moves: np.ndarray
    fails: np.ndarray


class Part(NamedTuple):
    """One component by itself: the kind of each of its states, whether it
    is up in each, and the ``mass`` each counts for; where it starts (as an
    act's row: as it is, and by a failure); and what moves it all the
    time."""

    kind: np.ndarray
    up: np.ndarray
    mass: np.ndarray
    start: Tuple[np.ndarray, np.ndarray]
    always: Act


class _Sparse(NamedTuple):
    """A matrix by rows: where each begins, its columns and its values."""

    first: np.ndarray
    col: np.ndarray
    value: np.ndarray


def _by_rows(matrix: np.ndarray) -> _Sparse:
    row, col = np.nonzero(matrix)
    first = np.searchsorted(row, np.arange(len(matrix) + 1))
    return _Sparse(first, col, matrix[row, col])


class _Rows(NamedTuple):
    """States of the chain on their way: which row each came from, each
    part's own (columns), and what share of the row they are."""

    row: np.ndarray
    states: np.ndarray
    share: np.ndarray


def _moved(rows: _Rows, i: int, by: _Sparse) -> _Rows:
    """``rows`` with part ``i`` moved."""
    here = rows.states[:, i]
    count = by.first[here + 1] - by.first[here]
    which = np.repeat(np.arange(len(here)), count)
    ends = np.cumsum(count)
    at = np.arange(ends[-1] if len(ends) else 0)
    at = at - np.repeat(ends - count, count) + by.first[here[which]]
    states = rows.states[which]
    states[:, i] = by.col[at]
    return _Rows(rows.row[which], states, rows.share[which] * by.value[at])


class Joint:
    """The chain of the ``parts``: ``alike`` gives, for each, the first that
    it could change places with; ``works`` whether the system does, for rows
    of which parts are up; ``causes`` are shared, each ``(rate, {part:
    what it moves the part by})``, a part that it does not strike left as it
    is; and ``dates`` the acts of some parts at one date, in turn, each
    ``(part, act)``, for each kind of date there is. Raise ``Unaffordable``
    if it is too large."""

    def __init__(
        self,
        parts: Sequence[Part],
        alike: Sequence[int],
        works: Callable[[np.ndarray], np.ndarray],
        causes: Sequence[Tuple[float, Dict[int, Act]]] = (),
        dates: Sequence[List[Tuple[int, Act]]] = (),
    ):
        self.parts, self.works = parts, works
        together: Dict[int, List[int]] = {}
        for i, first in enumerate(alike):
            together.setdefault(first, []).append(i)
        self.together = [own for own in together.values() if len(own) > 1]
        self.sizes = np.array([len(part.kind) for part in parts])
        if math.prod(self.sizes.tolist()) > 2**62:
            raise Unaffordable("Its chain has too many states")
        self.causes, self.dates = causes, dates
        self._find()
        self.size = len(self.states)
        self.mass = np.ones(self.size)
        for i, part in enumerate(parts):
            self.mass = self.mass * part.mass[self.states[:, i]]
        self._start()

    # -- which states there are

    def _in_order(self, states: np.ndarray) -> np.ndarray:
        """Each row's alike parts put in order."""
        out = states.copy()
        for own in self.together:
            out[:, own] = np.sort(out[:, own], axis=1)
        return out

    def _codes(self, states: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        out = np.zeros(len(states), dtype=np.int64)
        for i, size in enumerate(sizes):
            out = out * size + states[:, i]
        return out

    def _find(self) -> None:
        """The states that it comes to: first which kinds, side by side."""
        parts = self.parts
        kinds = np.array([part.kind.max() + 1 for part in parts])
        ups = [np.zeros(size, dtype=bool) for size in kinds]
        for part, up in zip(parts, ups):
            up[part.kind] = part.up

        def among(i: int, matrix: np.ndarray) -> np.ndarray:
            """A part's matrix as it moves its kinds."""
            row, col = np.nonzero(matrix)
            out = np.zeros((kinds[i], kinds[i]))
            out[parts[i].kind[row], parts[i].kind[col]] = 1.0
            return out

        def of(i: int, act: Act) -> Act:
            return Act(among(i, act.moves), among(i, act.fails))

        always = [of(i, part.always) for i, part in enumerate(parts)]
        dates = [[(i, of(i, a)) for i, a in d] for d in self.dates]
        causes = [{i: of(i, a) for i, a in c.items()} for _, c in self.causes]
        rows = _Rows(
            np.zeros(1, dtype=np.intp),
            np.zeros((1, len(parts)), dtype=np.intp),
            np.ones(1),
        )
        for i, part in enumerate(parts):
            first = np.zeros((1, kinds[i]))
            at = np.flatnonzero((part.start[0] != 0) | (part.start[1] != 0))
            first[0, part.kind[at]] = 1.0
            rows = _moved(rows, i, _by_rows(first))
        # (Of those it cannot start in, as the system is down, few.)
        new = np.unique(self._in_order(rows.states), axis=0)
        found, places = set(self._codes(new, kinds).tolist()), [new]
        while len(new):
            every = _Rows(np.arange(len(new)), new, np.ones(len(new)))
            after = []
            for i, act in enumerate(always):
                after.append(self._acted(every, i, act, ups)[0].states)
            for acts in dates:
                each = every
                for i, act in acts:
                    each = self._acted(each, i, act, ups)[0]
                    kept = np.unique(self._codes(each.states, kinds), True)[1]
                    each = _Rows(*(one[kept] for one in each))
                after.append(each.states)
            for struck in causes:
                each, going = self._struck(every, struck, ups)[:2]
                after.append(each.states[going])
            new = np.unique(self._in_order(np.concatenate(after)), axis=0)
            codes = self._codes(new, kinds).tolist()
            new = new[[code not in found for code in codes]]
            found.update(codes)
            places.append(new)
            if len(found) > _MOST_PLACES:
                raise Unaffordable(
                    "Its components may be up, in repair or off line in more "
                    f"than {_MOST_PLACES:,} ways"
                )
        self._expand(np.concatenate(places), kinds)

    def _expand(self, places: np.ndarray, kinds: np.ndarray) -> None:
        """The states of every place (its parts' kinds)."""
        parts = self.parts
        size, out = 0, []
        within = [
            [np.flatnonzero(part.kind == k) for k in range(kinds[i])]
            for i, part in enumerate(parts)
        ]
        first_of = {i: own for own in self.together for i in own}
        for place in places.tolist():
            # (Those of alike parts in one kind, in order.)
            states = np.zeros((1, 0), dtype=np.intp)
            for i, k in enumerate(place):
                more = within[i][k]
                each = np.repeat(states, len(more), axis=0)
                last = np.tile(more, len(states))
                own = first_of.get(i, [i])
                before = own[own.index(i) - 1] if own.index(i) else None
                keep = np.ones(len(last), dtype=bool)
                if before is not None:
                    keep = each[:, before] <= last
                states = np.column_stack([each[keep], last[keep]])
            size += len(states)
            if size > MOST_STATES:
                raise Unaffordable(
                    "Its components' lives, repairs and planned work are "
                    f"followed over more than the {MOST_STATES:,} states it "
                    "takes"
                )
            out.append(states)
        states = np.concatenate(out)
        codes = self._codes(states, self.sizes)
        order = np.argsort(codes)
        self.states, self.codes = states[order], codes[order]

    # -- what moves them

    def _working(self, up: np.ndarray) -> np.ndarray:
        """Whether the system works, for each row of which parts are up."""
        if not len(up):
            return np.zeros(0, dtype=bool)
        each, back = np.unique(up, axis=0, return_inverse=True)
        return self.works(each)[back.ravel()]

    @staticmethod
    def _up(states: np.ndarray, ups: Sequence[np.ndarray]) -> np.ndarray:
        """Which parts are up (columns) in each of the ``states``."""
        return np.column_stack([up[states[:, i]] for i, up in enumerate(ups)])

    def _acted(
        self, rows: _Rows, i: int, act: Act, ups: Sequence[np.ndarray]
    ) -> Tuple[_Rows, _Rows]:
        """``rows`` after part ``i``'s ``act``: those that go on, and those
        in which its failure is the system's (it worked, and does without
        the part no more)."""
        out = _moved(rows, i, _by_rows(act.moves))
        by = _moved(rows, i, _by_rows(act.fails))
        up = self._up(by.states, ups)
        up[:, i] = True
        ends = self._working(up)
        up[:, i] = False
        ends &= ~self._working(up)
        out = _Rows(
            np.append(out.row, by.row[~ends]),
            np.concatenate([out.states, by.states[~ends]]),
            np.append(out.share, by.share[~ends]),
        )
        return out, _Rows(*(each[ends] for each in by))

    def _struck(
        self, rows: _Rows, struck: Dict[int, Act], ups: Sequence[np.ndarray]
    ) -> Tuple[_Rows, np.ndarray, np.ndarray, np.ndarray]:
        """``rows`` after a shared cause's strike, at which every part that it
        names fails, if it is in a state to, at once; which of those rows go
        on, and which of the rows as they were it hits, and ends."""
        here = self._up(rows.states, ups)
        after, hit = here.copy(), np.zeros(len(here), dtype=bool)
        out = rows
        for i, act in struck.items():
            can = np.asarray(act.fails.any(axis=1))
            strikes = can[rows.states[:, i]]
            after[strikes, i] = False
            hit |= strikes
            out = _moved(out, i, _by_rows(act.moves + act.fails))
        ends = hit & self._working(here) & ~self._working(after)
        at = np.searchsorted(rows.row, out.row)
        return out, (hit & ~ends)[at], hit, ends

    def _weight(self, rows: _Rows) -> np.ndarray:
        """The chance that each of ``rows`` counts for."""
        out = rows.share.copy()
        for i, part in enumerate(self.parts):
            out *= part.mass[rows.states[:, i]]
        return out

    def _into(self, out: np.ndarray, rows: _Rows) -> None:
        """Add ``rows`` to the matrix ``out``."""
        codes = self._codes(self._in_order(rows.states), self.sizes)
        col = np.minimum(np.searchsorted(self.codes, codes), self.size - 1)
        there = self.codes[col] == codes
        if not np.all(there):
            raise AssertionError("a state that was not found")
        flat = np.bincount(
            rows.row * out.shape[1] + col, rows.share, minlength=out.size
        )
        out += flat.reshape(out.shape)

    def _lost(self, failed: np.ndarray, rows: _Rows) -> None:
        """Add the chance of ``rows`` to what has ``failed``, of each row
        that they came from."""
        failed += np.bincount(
            rows.row, self._weight(rows), minlength=len(failed)
        )

    def _every(self) -> _Rows:
        return _Rows(np.arange(self.size), self.states, np.ones(self.size))

    def _start(self) -> None:
        """The chances of the states that it starts in, and that the system
        has failed as it does (or is down). The parts that are put in dead
        fail then, one after another."""
        out, failed = np.zeros((1, self.size)), np.zeros(1)
        ups = [part.up for part in self.parts]
        may = [i for i, p in enumerate(self.parts) if p.start[1].any()]
        for dead in itertools.product((False, True), repeat=len(may)):
            fails = [i for i, one in zip(may, dead) if one]
            rows = _Rows(
                np.zeros(1, dtype=np.intp),
                np.zeros((1, len(self.parts)), dtype=np.intp),
                np.ones(1),
            )
            for i, part in enumerate(self.parts):
                first = part.start[0][None]
                if i in fails:  # (Up, until its turn comes.)
                    first = np.zeros_like(first)
                    first[0, np.argmax(part.up)] = 1.0
                rows = _moved(rows, i, _by_rows(first))
            down = ~self._working(self._up(rows.states, ups))
            lost = _Rows(*(each[down] for each in rows))
            self._lost(failed, self._left(lost, fails))
            rows = _Rows(*(each[~down] for each in rows))
            for i in fails:
                size = len(self.parts[i].kind)
                act = Act(
                    np.zeros((size, size)),
                    np.tile(self.parts[i].start[1], (size, 1)),
                )
                rows, lost = self._acted(rows, i, act, ups)
                # (Those whose turn has not come count for one of theirs.)
                self._lost(
                    failed, self._left(lost, fails[fails.index(i) + 1 :])
                )
            self._into(out, rows)
        self.start, self.failed = out[0], float(failed[0])

    def _left(self, rows: _Rows, still: List[int]) -> _Rows:
        """``rows`` with the chance of the parts that ``still`` are to be put
        in dead."""
        share = rows.share.copy()
        for i in still:
            part = self.parts[i]
            share *= part.start[1] @ part.mass / part.mass[np.argmax(part.up)]
        return rows._replace(share=share)

    @cached_property
    def generator(self) -> np.ndarray:
        """The rates between the states, and beside them how fast the system
        fails from each, and one for each unit of time gone (rows; the last
        two of zeros)."""
        size, ups = self.size, [part.up for part in self.parts]
        out, failed = np.zeros((size, size)), np.zeros(size)
        for i, part in enumerate(self.parts):
            rows, lost = self._acted(self._every(), i, part.always, ups)
            self._into(out, rows)
            self._lost(failed, lost)
        for rate, struck in self.causes:
            rows, going, hit, ends = self._struck(self._every(), struck, ups)
            share = rate * rows.share[going]
            self._into(out, _Rows(rows.row[going], rows.states[going], share))
            out[np.diag_indices(size)] -= np.where(hit, rate, 0.0)
            failed += np.where(ends, rate * self.mass, 0.0)
        whole = np.zeros((size + 2, size + 2))
        whole[:size, :size] = out
        whole[:size, size] = failed
        whole[:size, size + 1] = self.mass
        return whole

    def at(self, acts: List[Tuple[int, Act]]) -> np.ndarray:
        """What a date's acts, one after another, make of the states (and the
        two columns beside them)."""
        size, ups = self.size, [part.up for part in self.parts]
        rows, failed = self._every(), np.zeros(size)
        for i, act in acts:
            rows, lost = self._acted(rows, i, act, ups)
            self._lost(failed, lost)
        out = np.zeros((size, size))
        self._into(out, rows)
        whole = np.eye(size + 2)
        whole[:size, :size] = out
        whole[:size, size] = failed
        return whole


class Work:
    """What an answer has taken so far."""

    def __init__(self) -> None:
        self.done = 0.0

    def more(self, products: float) -> None:
        """So many ``products`` more. Raise if they are too many."""
        self.done += products
        if self.done > MOST_WORK:
            raise Unaffordable(
                "Its chain takes more than about a minute to follow"
            )


class Over:
    """What a chain's states become over any length of time, by its
    ``generator``, whose spans are doubled (see the module's notes); so many
    of them make the length that is asked for ``often``, if there is one. So
    many of its last columns are ``counts``, which nothing leaves."""

    def __init__(
        self,
        generator: np.ndarray,
        work: Work,
        often: float = math.inf,
        counts: int = 1,
    ):
        from scipy import sparse

        self.work, self.size = work, len(generator)
        # (Most states go to few others. Its rows are the moves into each.)
        self.into = sparse.csr_matrix(generator.T)
        # (But for the last columns, what is only counted.)
        fastest = float(
            np.abs(generator[:, :-counts]).sum(axis=1).max(initial=0.0)
        )
        self.span = _FEW / fastest if fastest else 1.0
        if often < math.inf:
            more = max(math.ceil(math.log2(often / self.span)), 0)
            self.span = often * 2.0**-more
        self.powers: List[np.ndarray] = []

    def _first(self, rows: np.ndarray, long) -> np.ndarray:
        """``rows`` after a time of at most a span each."""
        out = term = rows
        for k in range(1, _TERMS + 1):
            self.work.more(_SPARSE * len(term) * self.into.nnz)
            term = (self.into @ term.T).T * (long / k)
            out = out + term
        return out

    def _times(self, rows: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        self.work.more(rows.size * len(matrix))
        return rows @ matrix

    def __call__(self, rows: np.ndarray, long) -> np.ndarray:
        """``rows`` of chances after so ``long``, one length for them all or
        each its own."""
        long = np.broadcast_to(np.maximum(long, 0.0), len(rows))
        spans = np.floor(long / self.span * WITHIN)
        if spans.max(initial=0.0) >= 2.0**62:
            raise Unaffordable(
                "Its fastest repair and the times asked for are too far apart"
            )
        left = np.clip(long - spans * self.span, 0.0, self.span)
        left[left <= ROUNDED * long] = 0.0
        out = self._first(rows, left[:, None]) if left.any() else rows.copy()
        level, spans = 0, spans.astype(np.int64)
        # So few that they take less one after another than doubled.
        most = int(spans.max(initial=0))
        few = most * _TERMS * _SPARSE * self.into.nnz * len(rows)
        if few < max(most.bit_length() - len(self.powers), 0) * self.size**3:
            for k in range(most):
                on = spans > k
                out[on] = self._first(out[on], self.span)
            return out
        while spans.any():
            if level == len(self.powers):
                self.powers.append(
                    self._first(np.eye(self.size), self.span)
                    if not level
                    else self._times(self.powers[-1], self.powers[-1])
                )
            odd = (spans & 1).astype(bool)
            if odd.all():
                out = self._times(out, self.powers[level])
            elif odd.any():
                out[odd] = self._times(out[odd], self.powers[level])
            spans >>= 1
            level += 1
        return out
