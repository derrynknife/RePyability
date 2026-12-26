"""Exact values of a phased mission with blocks on standby (see
``PhasedMission.from_diagram``), with blocks repaired during its phases,
or with both, where every block's life has a constant failure rate in
every phase (and every repair is exponential): a continuous-time Markov
chain over the blocks' states, run through the phases.

With constant rates a block's age does not matter, only whether it is
running, idle or failed, so the mission is a Markov chain over the
blocks' joint states. Within a phase a running block fails at its rate in
the phase (none when guaranteed; that of a block the phase calls on is its
rate per demand times the pace of its demands), an idle one at its
dormancy times that rate; when the phase's structure stops working, the
blocks on standby are
called on by the same rule as the simulation's (``_mission_runs``): in
order, each starting with its switching probability (else failed, on
demand), until the structure works, then each just started that is not
needed stood down (latest first); if none makes it work the mission
fails. A block's switch has one outcome per phase, as a simulated
mission's (``draw_switches``): a block stood down after starting is idle
*and passed*, and starts surely if called on again in the phase. At a
phase's start every failed block stays failed, every live block on
standby in the phase goes idle and every other runs, and the structure
is checked as at a failure.

A block that is repaired during the phases (``_mission_repairs``) is
under repair once failed and back, as good as new, at its repair's rate,
whatever the phase: with repairs a live mission's failed blocks may come
back, while the mission itself, failed at the first instant a phase's
diagram is down (at a phase's start, if it is down then), stays failed.
Back, a block on standby in the phase is idle again, its switch's outcome
to be had anew; any other runs, unless a block on standby is running in
its place: it then waits, idle, and is the first to be called on (surely
starting). A block that fails idle is *unseen*: its repair starts when it
is found, called on or at the start of a phase that runs it.

A block on standby is marked once it has been started in the phase (for
the summary's take-overs), and a failed mission keeps which it had
started until the phase ends. The states
reachable in each phase are listed from its starting states, up to
``MAX_STATES``, and the chain carried through the phase by
``scipy.sparse.linalg.expm_multiply``, accurate to about 1e-15 in each
probability (the failure probabilities are summed from the failed
states' own, so a small one keeps its precision).
"""

from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Optional,
)

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from repyability.rbd._common import _constant_rate
from repyability.rbd._mission_settings import PhasedLife, behaviour
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    is_fixed_probability,
    model_hazard,
)

#: The most states the chain may reach in one phase before the exact
#: values refuse, pointing to the simulation.
MAX_STATES = 20_000

#: The most repairs of a block a phase may have time for, one after another:
#: carrying the chain through it takes as long as they are many (up to a
#: minute for so many), and quicker ones are refused.
MAX_MOVES = 1_000_000

# A block's state in a phase, and the mark of one on standby in it that
# has been started in it.
FAILED, RUNNING, IDLE, PASSED, UNSEEN = range(5)
STARTED = 8


class ChainRefused(NotImplementedError):
    """The chain cannot be worked out: ``reason`` says why, and the
    message adds that the mission is then simulated."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(
            f"{reason}, so it is simulated: method='simulate', or "
            "reliability_interval."
        )


class Listed(NamedTuple):
    """The chain of one phase."""

    #: When the phase starts and how long it lasts, on the mission's time.
    start: float
    duration: float
    #: The states reached in it, and the transpose of the generator over
    #: them.
    states: List[Any]
    generator: Any
    #: The distribution over the states at the phase's start.
    vector: np.ndarray


class OverTime(NamedTuple):
    """A mission's values at given times, an array of each."""

    #: The reliability.
    curve: np.ndarray
    #: The probability of having failed, from the failed states
    #: themselves, so a small one keeps its precision.
    failed: np.ndarray
    #: The density of the time to failure: the rate of flow into the
    #: failed states.
    density: np.ndarray


class ChainValues(NamedTuple):
    """A mission's values from its chain."""

    #: The probability of failing in each phase.
    failing: List[float]
    #: The probability of getting through each phase.
    through: List[float]
    #: Per phase, each block on standby in it: the probability that it
    #: was started in the phase.
    takeovers: List[Dict[Hashable, float]]
    #: Each phase's chain, for the values within it.
    phases: List[Listed]

    def at(self, times) -> OverTime:
        """The values at ``times`` (from 0 to the duration; a time at a
        phase's boundary belongs to the phase starting then)."""
        flat = np.ravel(np.asarray(times, dtype=float))
        starts = [phase.start for phase in self.phases]
        within = np.searchsorted(starts, flat, side="right") - 1
        curve, failed, density = np.empty((3, flat.size))
        for j, phase in enumerate(self.phases):
            before, at, now = sum(self.failing[:j]), phase.start, phase.vector
            here = np.flatnonzero(within == j)
            for k in here[np.argsort(flat[here])]:
                step = flat[k] - at
                if step > 0.0:
                    now, at = _carry(phase.generator, now, step), flat[k]
                curve[k] = _alive(phase.states, now)
                failed[k] = before + _dead(phase.states, now)
                density[k] = _dead(phase.states, phase.generator @ now)
        shape = np.shape(times)
        return OverTime(
            np.reshape(curve, shape),
            np.reshape(np.clip(failed, 0.0, 1.0), shape),
            np.reshape(np.clip(density, 0.0, None), shape),
        )

    def failing_later(self) -> float:
        """The integral over the mission's time of the probability of
        failing later in it: in each phase, of failing in it or after less
        having failed in it, by the exponential of the generator bordered
        by its start (``_integral``)."""
        total = 0.0
        for j, phase in enumerate(self.phases):
            total += sum(self.failing[j:]) * phase.duration - _dead(
                phase.states,
                _integral(phase.generator, phase.vector, phase.duration),
            )
        return float(total)


def _rate(model) -> Optional[float]:
    """The constant failure rate of the life ``model``, or None: from
    surpyval's hazard where it has one, else from its cumulative hazard
    (a regression block at fixed covariates, say), ``H(t) = l t`` at
    times either side of its mean life."""
    if is_fixed_probability(model):
        return None
    rate = _constant_rate(model)
    if rate is not None:
        return rate
    if not callable(getattr(model, "sf", None)):
        return None
    try:
        from repyability.rbd._sampling import age_by_hazard

        scale = float(age_by_hazard(model, np.array([1.0]))[0])
        t = scale * np.array([0.01, 0.5, 1.0, 2.0, 5.0])
        hazard = model_hazard(model, t)
    except MODEL_ERRORS:
        return None
    if not (np.isfinite(scale) and scale > 0 and np.isfinite(hazard).all()):
        return None
    rates = hazard / t
    if np.allclose(rates, rates[2], rtol=1e-9, atol=0.0) and rates[2] > 0:
        return float(rates[2])
    return None


def _phase_models(life, count: int) -> List[Any]:
    """A block's life model in each of ``count`` phases."""
    if life.per_phase is not None:
        return list(life.per_phase)
    if isinstance(life.model, PhasedLife):
        return list(life.model.models)
    return [life.model] * count


def _why(mission) -> str:
    """Why the mission is worked out by a chain, as its refusals begin."""
    if not mission.repairability:
        return (
            "Blocks on standby start when the phase needs them, which depends "
            "on the other blocks' failures"
        )
    if not mission._standby():
        return (
            "Blocks repaired during the phases come back while the mission "
            "runs, which depends on when they and the other blocks failed"
        )
    return (
        "Blocks on standby start when the phase needs them, and repaired ones "
        "come back while the mission runs, which depends on when they and the "
        "other blocks failed"
    )


def repair_rates(mission) -> Dict[Hashable, float]:
    """Each repaired block's repair rate.

    Raises
    ------
    ChainRefused
        If a block's repair times are not exponential, with the block
        named.
    """
    out: Dict[Hashable, float] = {}
    for node, model in mission.repairability.items():
        rate = _rate(model)
        if rate is None:
            raise ChainRefused(
                f"{_why(mission)}; the mission is exact (a Markov chain) "
                "only where every repair's time is exponential, and that "
                f"of block {node!r} is not"
            )
        out[node] = rate
    return out


def rates(mission) -> Dict[Hashable, List[float]]:
    """Each block's failure rate in each phase, running, to the mission's
    time (0 where it is guaranteed, or not called on).

    Raises
    ------
    NotImplementedError
        If a block's life has no constant failure rate in a phase, with
        the block and phase named.
    """
    count = len(mission.phases)
    out: Dict[Hashable, List[float]] = {}
    for node, life in mission._lives.items():
        row = []
        sure = mission._guaranteed(node)
        for j, model in enumerate(_phase_models(life, count)):
            if sure[j]:
                row.append(0.0)
                continue
            rate = _rate(model)
            if rate is None:
                raise ChainRefused(
                    f"{_why(mission)}; the "
                    "mission is exact (a Markov chain) only where every "
                    "block's life has a constant failure rate, and block "
                    f"{node!r} has none in phase {mission.phases[j].name!r}"
                )
            row.append(float(rate * life.clock.pace(j)))
        out[node] = row
    return out


class _Phase:
    """One phase's chain: its states, generator and starting rule."""

    def __init__(
        self, mission, j: int, rate, held: Mapping[Hashable, bool], repair
    ):
        self.blocks = list(mission.components)
        self.index = {node: i for i, node in enumerate(self.blocks)}
        setting = mission._settings[j]
        phase = mission.phases[j]
        #: The blocks on standby, in the order they are called on.
        self.spares = [
            self.index[n] for n in setting.standby_order(self.blocks)
        ]
        self.standby = frozenset(self.spares)
        #: Every block that may be idle, so: before the spares, each
        #: repaired block that the phase runs.
        self.order = [
            i
            for i, node in enumerate(self.blocks)
            if node in repair and i not in self.standby
        ] + self.spares
        how = [behaviour(setting.setting(node)) for node in self.blocks]
        self.switching = [
            1.0 if held.get(node) else h.switching
            for node, h in zip(self.blocks, how)
        ]
        self.running = [
            0.0 if held.get(node) else rate[node][j] for node in self.blocks
        ]
        self.dormant = [
            r * h.dormancy_factor for r, h in zip(self.running, how)
        ]
        # A block held failed is never repaired.
        self.repair = [
            0.0 if held.get(node) is False else repair.get(node, 0.0)
            for node in self.blocks
        ]
        self._works = _structure(mission, phase, self.blocks)
        self.duration = phase.duration

    def works(self, codes: tuple) -> bool:
        return self._works(_running(codes))

    def entered(self, codes: tuple) -> tuple:
        """A live mission's state at this phase's start, from its state
        at the last one's end: failed blocks failed, live ones idle if on
        standby here, else running; one that failed idle, unseen still if
        on standby here, else found."""
        return tuple(
            (
                FAILED
                if _state(c) == FAILED
                else (
                    (UNSEEN if _state(c) == UNSEEN else IDLE)
                    if i in self.standby
                    else (FAILED if _state(c) == UNSEEN else RUNNING)
                )
            )
            for i, c in enumerate(codes)
        )

    def resolve(self, codes: tuple) -> List[tuple]:
        """Where the state ``codes`` goes at once, with the probabilities:
        itself if the structure works, else the idle blocks called
        on in order (see the module docstring); a failed mission is
        ``("failed", started)``, the blocks on standby it had started in
        the phase."""
        if self.works(codes):
            return [(1.0, codes)]
        before = frozenset(i for i in self.spares if codes[i] & STARTED)
        given = codes
        out: List[tuple] = []

        def go(codes: tuple, at: int, fresh: list, chance: float) -> None:
            for position in range(at, len(self.order)):
                i = self.order[position]
                state, mark = _state(codes[i]), codes[i] & STARTED
                if state not in (IDLE, PASSED, UNSEEN):
                    continue
                p = {PASSED: 1.0, UNSEEN: 0.0}.get(state, self.switching[i])
                if p < 1.0:
                    go(
                        _put(codes, i, FAILED | mark),
                        position + 1,
                        fresh,
                        chance * (1 - p),
                    )
                    if p == 0.0:
                        return
                chance *= p
                mark = STARTED if i in self.standby else 0
                codes = _put(codes, i, RUNNING | mark)
                fresh = fresh + [i]
                if self.works(codes):
                    for k in reversed(fresh):
                        back = PASSED if self.switching[k] < 1.0 else IDLE
                        trial = _put(codes, k, back | given[k] & STARTED)
                        if self.works(trial):
                            codes = trial
                    out.append((chance, codes))
                    return
            out.append((chance, ("failed", before)))

        go(codes, 0, [], 1.0)
        return out

    def back(self, codes: tuple, i: int) -> int:
        """The state of block ``i`` as its repair ends in the live state
        ``codes``: idle if it is on standby, or if a block on standby is
        running in its place (one that the structure needs, and would not
        need with block ``i`` running); else running."""
        if i in self.standby:
            return IDLE | codes[i] & STARTED
        up = _running(codes)
        for k in self.standby & up:
            others = up - {k}
            if self._works(others | {i}) and not self._works(others):
                return IDLE
        return RUNNING

    def moves(self, codes: tuple) -> List[tuple]:
        """The transitions out of the live state ``codes``: ``(rate,
        probability, state)``."""
        out = []
        for i, code in enumerate(codes):
            state, mark = _state(code), code & STARTED
            if state == RUNNING and self.running[i] > 0.0:
                for p, after in self.resolve(_put(codes, i, FAILED | mark)):
                    out.append((self.running[i], p, after))
            elif state in (IDLE, PASSED) and self.dormant[i] > 0.0:
                gone = UNSEEN if self.repair[i] > 0.0 else FAILED
                out.append((self.dormant[i], 1.0, _put(codes, i, gone | mark)))
            elif state == FAILED and self.repair[i] > 0.0:
                # Back as good as new: the structure, working without
                # it, works with it.
                back = self.back(codes, i)
                out.append((self.repair[i], 1.0, _put(codes, i, back)))
        return out


def _state(code: int) -> int:
    """A block's state, whether or not it is marked as started."""
    return code & ~STARTED


def _running(codes: tuple) -> frozenset:
    """The blocks running in ``codes``, by number."""
    return frozenset(i for i, c in enumerate(codes) if _state(c) == RUNNING)


def _put(codes: tuple, i: int, code: int) -> tuple:
    return codes[:i] + (code,) + codes[i + 1 :]


def _structure(mission, phase, blocks) -> Callable[[frozenset], bool]:
    """Whether the phase's structure works with the blocks numbered in a
    set running and the others not, as the simulation asks it (each
    worked out once)."""
    structure = phase.rbd._set_structure()
    components = list(phase.rbd._components())
    index = {node: i for i, node in enumerate(blocks)}
    known: Dict[frozenset, bool] = {}

    def works(up: frozenset) -> bool:
        if up not in known:
            nodes = {
                n: np.array(
                    [np.inf if n not in index or index[n] in up else -np.inf]
                )
                for n in components
            }
            known[up] = bool(structure.lifetime(nodes, 1)[0] > 0.0)
        return known[up]

    return works


def run(
    mission,
    held: Optional[Mapping[Hashable, bool]] = None,
) -> ChainValues:
    """The mission's values from its chain, each block ``held`` working
    (True: it never fails, nor does its switch, though on standby it
    still idles until called on) or failed from the start (False: from
    the first phase it can fail in).

    Raises
    ------
    ChainRefused
        If a block's life has no constant rate in a phase, a repair's
        time is not exponential, or a phase's chain reaches more than
        ``MAX_STATES`` states.
    """
    rate = rates(mission)
    repair = repair_rates(mission)
    held = dict(held or {})
    count = len(mission.phases)
    # A block held failed fails from the first phase it can fail in (one
    # in which it is guaranteed is not); before, it is up.
    falls = {
        i: next(
            (
                k
                for k, sure in enumerate(mission._guaranteed(node))
                if not sure
            ),
            count,
        )
        for i, node in enumerate(mission.components)
        if held.get(node) is False
    }
    live: Dict[tuple, float] = {
        tuple(
            FAILED if falls.get(i) == 0 else RUNNING
            for i, _ in enumerate(mission.components)
        ): 1.0
    }
    failing: List[float] = []
    through: List[float] = []
    takeovers: List[Dict[Hashable, float]] = []
    phases: List[Listed] = []
    for j in range(count):
        chain = _Phase(mission, j, rate, held, repair)
        start: Dict[Any, float] = {}
        for codes, p in live.items():
            if j and j in falls.values():
                codes = tuple(
                    FAILED if falls.get(i) == j else c
                    for i, c in enumerate(codes)
                )
            for q, state in chain.resolve(chain.entered(codes)):
                if p * q > 0.0:
                    start[state] = start.get(state, 0.0) + p * q
        states, generator = _listed(chain, list(start), mission, j)
        number = {state: k for k, state in enumerate(states)}
        vector = np.zeros(len(states))
        for state, p in start.items():
            vector[number[state]] = p
        phases.append(
            Listed(
                mission._starts()[j],
                chain.duration,
                states,
                generator,
                vector,
            )
        )
        end = _carry(generator, vector, chain.duration)
        failed = [k for k, s in enumerate(states) if s[0] == "failed"]
        failing.append(float(np.clip(end[failed], 0, None).sum()))
        live = {
            s: float(end[k])
            for k, s in enumerate(states)
            if s[0] != "failed" and end[k] > 0.0
        }
        through.append(_alive(states, end))
        started: Dict[Hashable, float] = {}
        for i in chain.spares:
            node = chain.blocks[i]
            total = 0.0
            for k, s in enumerate(states):
                if s[0] == "failed":
                    total += end[k] if i in s[1] else 0.0
                elif s[i] & STARTED:
                    total += end[k]
            started[node] = float(min(max(total, 0.0), 1.0))
        takeovers.append(started)
    return ChainValues(failing, through, takeovers, phases)


def _alive(states: List[Any], vector: np.ndarray) -> float:
    """The probability of the live states."""
    total = sum(vector[k] for k, s in enumerate(states) if s[0] != "failed")
    return float(min(max(total, 0.0), 1.0))


def _dead(states: List[Any], vector: np.ndarray) -> float:
    """The sum of ``vector`` over the failed states."""
    return float(
        max(
            sum(vector[k] for k, s in enumerate(states) if s[0] == "failed"),
            0.0,
        )
    )


def _integral(generator, vector: np.ndarray, duration: float) -> np.ndarray:
    """The integral of the chain's distribution over ``duration`` from
    ``vector``: the last column of the exponential of the generator
    bordered by ``vector`` (``[[Q, v], [0, 0]]``), but its last entry."""
    if duration == 0.0:
        return np.zeros(vector.shape)
    size = vector.size
    bordered = sparse.bmat(
        [
            [sparse.csr_matrix(generator), sparse.csr_matrix(vector[:, None])],
            [None, sparse.csr_matrix((1, 1))],
        ],
        format="csr",
    )
    unit = np.zeros(size + 1)
    unit[-1] = 1.0
    found = expm_multiply(bordered * duration, unit)
    return np.clip(found[:size], 0.0, None)


def _carry(generator, vector: np.ndarray, duration: float) -> np.ndarray:
    """The chain's distribution ``duration`` after ``vector``."""
    if duration == 0.0 or generator.nnz == 0:
        return vector.copy()
    return np.clip(expm_multiply(generator * duration, vector), 0.0, None)


def _require_followed(chain: _Phase, mission, j: int) -> None:
    """Refuse a phase with a repair so quick that the chain would take
    minutes, or never end, to be carried through it (``MAX_MOVES``)."""
    quick = [
        chain.blocks[i]
        for i, rate in enumerate(chain.repair)
        if (rate or 0.0) * chain.duration > MAX_MOVES
    ]
    if quick:
        longest = max(phase.duration for phase in mission.phases)
        raise ChainRefused(
            f"The repairs of block {quick[0]!r} are too quick for the "
            "mission's Markov chain to be followed through phase "
            f"{mission.phases[j].name!r}, which has time for more than "
            f"{MAX_MOVES} of them, one after another; it can be with a mean "
            f"repair time of {1.01 * longest / MAX_MOVES:.3g} or more (give "
            "that for a cautious answer: with slower repairs a mission is, "
            "as a rule, likelier to fail)"
        )


def _listed(chain: _Phase, first: List[Any], mission, j: int):
    """The states reachable in the phase from ``first``, and the
    transpose of its generator over them (a failed mission's states are
    absorbing).

    Raises
    ------
    NotImplementedError
        If they are more than ``MAX_STATES``.
    """
    states = list(first)
    number = {state: k for k, state in enumerate(states)}
    rows: List[int] = []
    cols: List[int] = []
    values: List[float] = []
    k = 0
    while k < len(states):
        state = states[k]
        if state[0] != "failed":
            for rate, p, after in chain.moves(state):
                if after not in number:
                    if len(states) >= MAX_STATES:
                        raise ChainRefused(
                            f"{_why(mission)}; the mission is exact (a "
                            "Markov chain over "
                            "the blocks' states) up to MAX_STATES = "
                            f"{MAX_STATES} states in a phase, and phase "
                            f"{mission.phases[j].name!r} reaches more"
                        )
                    number[after] = len(states)
                    states.append(after)
                flow = rate * p
                rows += [number[after], k]
                cols += [k, k]
                values += [flow, -flow]
        k += 1
    _require_followed(chain, mission, j)
    size = len(states)
    generator = sparse.csr_matrix((values, (rows, cols)), shape=(size, size))
    return states, generator
