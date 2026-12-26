"""A phased mission's simulation (see ``PhasedMission``): each block's
life drawn once per mission, then the missions played through the phases
together, the take-overs of blocks on standby and the repairs of blocks
repaired during the phases (``_mission_repairs``) included.

A block's state in a mission is the age (on its life's clock, see
``_mission_settings``) at which it will fail if it runs on, ``end``, and
its running clock's reading less its age, ``offset``, so that, running, it
fails when that clock comes to ``end + offset`` (the clock is the
mission's, but for a block that some phase calls on, whose demands move it
on: ``_mission_settings.Clock``). A block that runs through a phase keeps
both; a guaranteed one spends no hazard, so its ``end`` moves on by
the hazard of the stretch, what makes a unit dead on arrival included if no
phase has run it before (``fresh``); an idle one ages at its
``dormancy_factor``
``f`` (0, cold, by default), so its ``offset`` grows by ``1 - f`` of what
its clock moves on while it is idle, and, warm, it fails idle once its age
reaches ``end``, which is found when it is next to run. What a block has left
to spend follows from ``end``, but where many units fail at that one age (dead
on arrival, say): how much each had left is then drawn (``draw_places``). A
block called on starts if it is alive and starts on demand, one draw per
block on standby, phase and mission (``draw_switches``, made only where a
switch can fail, after the lives); else it has failed. A mission with no
block on standby or guaranteed, every life drawn as before, so plays out
as the plain simulation did, to the last bit.

A phase is played in rounds (``_take_over``), each taking every mission to
the next instant at which something changes: the structure stops working,
and the idle blocks are called on (``_call_on``), or a block is back from
its repair (``_mission_repairs.Repairs.restore``). The Markov chain of
constant rates (``_mission_chain``) follows the same rules: a change to
one goes into the other.
"""

from typing import (
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import _mission_repairs
from repyability.rbd._mission_settings import Behaviour, Clock, behaviour
from repyability.rbd._sampling import (
    lifetime_sampler,
    replayed_sampler,
    uniform_column,
)

#: Where the play works out what a block has left to spend: ``"carried"`` to
#: another model, or ``"spared"`` by a phase that guarantees it; the phase's
#: number; and the block.
Place = Tuple[str, int, Hashable]


class Runs(NamedTuple):
    """Simulated missions."""

    #: The phase each fails in (its number), ``len(phases)`` for none.
    phase: np.ndarray
    #: When each fails, from the mission's start (``inf`` for never).
    time: np.ndarray
    #: For each phase and block on standby in it, by ``(phase number,
    #: block)``: whether each mission started it in the phase.
    started: Dict[Tuple[int, Hashable], np.ndarray]


def joined(parts: List[Runs]) -> Runs:
    """Batches of simulated missions as one."""
    return Runs(
        np.concatenate([part.phase for part in parts]),
        np.concatenate([part.time for part in parts]),
        {
            key: np.concatenate([part.started[key] for part in parts])
            for key in parts[0].started
        },
    )


def draw(mission, size: int, antithetic: bool) -> Dict[Hashable, np.ndarray]:
    """Each component's life, ``size`` draws of the age at which it fails
    (on its first phase's life), from numpy's global RNG as it stands."""
    models = {node: life.at(0) for node, life in mission._lives.items()}
    drawn_by = replayed_sampler if antithetic else lifetime_sampler
    samplers = {node: drawn_by(model) for node, model in models.items()}
    if antithetic and any(s is None for s in samplers.values()):
        raise NotImplementedError(
            "Antithetic sampling needs every component's lives to be "
            "drawn from uniforms (surpyval parametric distributions and "
            "the composite nodes built from them). Give every component "
            "such a model, or draw without it (antithetic=False)."
        )
    width = sum(s.width for s in samplers.values() if s is not None)
    rows = size // 2 if antithetic else size
    u = np.random.random_sample((rows, width))
    lives: Dict[Hashable, np.ndarray] = {}
    start = 0
    for node, sampler in samplers.items():
        if sampler is None:
            lives[node] = np.asarray(models[node].random(size), dtype=float)
            continue
        block = u[:, start : start + sampler.width]
        start += sampler.width
        if antithetic:
            both = np.empty(size)
            both[0::2] = sampler.draw(block)
            both[1::2] = sampler.draw(1.0 - block)
            lives[node] = both
        else:
            lives[node] = np.asarray(sampler.draw(block), dtype=float)
    return lives


def replayable(mission) -> None:
    """Raise unless every block's life can be drawn from uniforms, as
    common random numbers (``PhasedMission.compare``) need."""
    for node, life in mission._lives.items():
        if replayed_sampler(life.at(0)) is None:
            raise NotImplementedError(
                "Common random numbers need every block's draws to be "
                "replayable from uniforms (surpyval parametric "
                "distributions and the composite nodes built from them); "
                f"those of block {node!r} are not. Give it such a model, or "
                "compare the missions exactly (method='exact')."
            )
    _mission_repairs.replayable(mission)


def keyed(mission, size: int, key: int) -> Runs:
    """``size`` missions in which each block draws its life's uniforms
    from a stream of its own, keyed by ``key`` and its name, and each
    switch on standby from one keyed by its phase's number and block
    (common random numbers, see ``_paired``)."""
    from repyability.rbd import _paired

    replayable(mission)
    lives: Dict[Hashable, np.ndarray] = {}
    for node, life in mission._lives.items():
        sampler = replayed_sampler(life.at(0))
        assert sampler is not None
        u = np.column_stack(
            [_paired.element(key, node, j, size) for j in range(sampler.width)]
        )
        lives[node] = np.asarray(sampler.draw(u), dtype=float)
    switches = draw_switches(
        mission,
        size,
        uniforms=lambda j, node: _paired.uniforms(
            key, f"switch {j} {node!r}", 0, size
        ),
    )
    places = draw_places(
        mission,
        size,
        uniforms=lambda place: _paired.uniforms(key, repr(place), 0, size),
    )
    source = _mission_repairs.Source(mission, size, key=key)
    return play(
        mission, lives, size, switches=switches, source=source, places=places
    )


def draw_switches(
    mission,
    size: int,
    antithetic: bool = False,
    uniforms: Optional[Callable[[int, Hashable], np.ndarray]] = None,
) -> Dict[Tuple[int, Hashable], np.ndarray]:
    """For each phase and block on standby in it whose switch can fail,
    by ``(phase number, block)``: whether it starts if called on in each
    of ``size`` missions, from numpy's global RNG as it stands (drawn
    after the lives, in phase order, then the phase's order of calling
    on its blocks; none where every switch is perfect), or from
    ``uniforms(phase number, block)`` where given."""
    out: Dict[Tuple[int, Hashable], np.ndarray] = {}
    for j, setting in enumerate(mission._settings):
        for node in setting.standby_order(mission.components):
            chance = behaviour(setting.setting(node)).switching
            if chance == 1.0:
                continue
            u = (
                uniform_column(size, antithetic)
                if uniforms is None
                else uniforms(j, node)
            )
            out[(j, node)] = u < chance
    return out


def places_needed(mission, again: bool = False) -> List[Place]:
    """Each block of which many units may fail at one age (``Life.shared``),
    and each time that the play works out what it has left to spend
    (:data:`Place`): where in the jump of its hazard at that age its budget
    ends is then to be drawn. A mission flown ``again`` and again also
    carries a block from its last phase's model to its first's."""
    out: List[Place] = []
    for node, life in mission._lives.items():
        settings = [behaviour(s.setting(node)) for s in mission._settings]
        first = 0 if again else 1
        carried = [j for j in range(first, len(settings)) if life.carried(j)]
        spared = [j for j, how in enumerate(settings) if not how.spends]
        if (carried or spared) and life.shared(never=bool(carried)):
            out += [("carried", j, node) for j in carried]
            out += [("spared", j, node) for j in spared]
    return out


def draw_places(
    mission,
    size: int,
    antithetic: bool = False,
    uniforms: Optional[Callable[[Place], np.ndarray]] = None,
) -> Dict[Place, np.ndarray]:
    """A uniform for each of ``size`` missions for each of
    ``places_needed``, which says where in the jump the budget ends. Drawn
    after the switches, or from ``uniforms``, as theirs are."""
    return {
        place: (
            uniform_column(size, antithetic)
            if uniforms is None
            else uniforms(place)
        )
        for place in places_needed(mission)
    }


class State(NamedTuple):
    """The blocks' states in the missions being played (see the module
    docstring), each by block: the age at which it fails, its running
    clock's reading less its age, when it failed (``inf`` while it has
    not), whether it failed idle and has not been found, and whether no
    phase has run it yet (nor has it aged idle)."""

    end: Dict[Hashable, np.ndarray]
    offset: Dict[Hashable, np.ndarray]
    dead: Dict[Hashable, np.ndarray]
    unseen: Dict[Hashable, np.ndarray]
    fresh: Dict[Hashable, np.ndarray]


def started(
    lives: Dict[Hashable, np.ndarray], size: int, held: Optional[Hashable]
) -> State:
    """The blocks at the start of ``size`` missions with the components'
    ``lives``, the component ``held`` (if any) never failing."""
    return State(
        end={
            node: (
                np.full(size, np.inf)
                if node == held
                else np.array(life, dtype=float, copy=True)
            )
            for node, life in lives.items()
        },
        offset={node: np.zeros(size) for node in lives},
        dead={node: np.full(size, np.inf) for node in lives},
        unseen={node: np.zeros(size, dtype=bool) for node in lives},
        fresh={node: np.ones(size, dtype=bool) for node in lives},
    )


def read(
    mission,
    j: int,
    state: State,
    start: float,
    stop: float,
    places: Dict[Place, np.ndarray],
) -> Dict[Hashable, np.ndarray]:
    """Each block's failure as phase ``j``'s structure reads it, the
    phase from ``start`` to ``stop``: when it failed or will fail if it
    runs on (-inf while idle on standby). Brings each block's state up to
    the phase: its model's, the hazard a guaranteed block does not
    spend (``places`` as ``draw_places`` gives them), and found, if the
    phase runs it, one that failed idle."""
    end, offset, dead, unseen, fresh = state
    setting = mission._settings[j]
    at: Dict[Hashable, np.ndarray] = {}
    for node in end:
        life = mission._lives[node]
        # What its clock reads as the phase starts and ends.
        first, last = life.clock.span(j, start, stop)
        how = behaviour(setting.setting(node))
        dead[node][unseen[node]] = start
        alive = dead[node] > start
        new = fresh[node][alive]
        carried, spared = (
            None if place is None else place[alive]
            for place in (
                places.get(("carried", j, node)),
                places.get(("spared", j, node)),
            )
        )
        if life.per_phase is not None and j > 0 and alive.any():
            age, ends = life.carry(
                j, first - offset[node][alive], end[node][alive], new, carried
            )
            end[node][alive] = ends
            offset[node][alive] = first - age
        if how.standby:
            at[node] = np.where(alive | unseen[node], -np.inf, dead[node])
            continue
        unseen[node][:] = False
        used = life.clock.used(j)
        if used:
            fresh[node][:] = False
        if used and not how.spends:
            since = offset[node][alive]
            end[node][alive] = life.spare(
                j, (first - since, last - since), end[node][alive], new, spared
            )
        at[node] = np.where(
            alive,
            (
                life.clock.when(j, end[node] + offset[node])
                if how.spends
                else np.inf
            ),
            dead[node],
        )
    return at


class Idle:
    """A block that may be idle in a phase, in each of the missions played
    through it: ``how`` it is set in the phase, and its running time
    ``left`` as the phase starts, at ``start``."""

    def __init__(
        self,
        how: Behaviour,
        left: np.ndarray,
        start: float,
        passes: Optional[np.ndarray] = None,
    ):
        size = len(left)
        self.how = how
        #: Its running time left as it last went idle: ``nan`` where it is
        #: not to be called on (it runs from the phase's start or its
        #: repair's end, or is known to have failed), ``-inf`` where it
        #: failed idle before the phase, unseen.
        self.left = np.array(left, dtype=float)
        #: When it last went idle.
        self.since = np.full(size, float(start))
        #: Whether it starts if called on (surely if not given).
        self.passes = (
            np.ones(size, dtype=bool) if passes is None else np.array(passes)
        )
        #: When it was started since, ``nan`` while it is idle.
        self.when = np.full(size, np.nan)
        #: Whether it was started at any time in the phase.
        self.ran = np.zeros(size, dtype=bool)


class PhasePlay:
    """Phase number ``j``, of the diagram ``rbd``, being played from
    ``start`` to ``stop`` in every mission at once: ``times``, when each
    block fails if it runs on, or failed (``-inf`` while it is idle), and
    ``order``, the blocks that may be idle in it, in the order they are
    called on."""

    def __init__(
        self,
        j: int,
        rbd,
        start: float,
        stop: float,
        times: Dict[Hashable, np.ndarray],
        order: Dict[Hashable, Idle],
    ):
        self.j = j
        self.structure = rbd._set_structure()
        self.nodes = list(rbd._components())
        self.start, self.stop = float(start), float(stop)
        self.times = times
        self.order = order

    def lasts(
        self,
        m: np.ndarray,
        given: Optional[Dict[Hashable, float]] = None,
    ) -> np.ndarray:
        """Until when the structure works in the missions ``m`` if no idle
        block is started and none comes back, with the times ``given`` in
        place of some blocks' own."""
        given = given or {}
        times = {
            n: (
                self.times[n][m]
                if n in self.times and n not in given
                else np.full(m.size, given.get(n, np.inf))
            )
            for n in self.nodes
        }
        return np.asarray(self.structure.lifetime(times, m.size), dtype=float)

    def replaced(
        self, node: Hashable, m: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """Whether, in each of the missions ``m``, a block on standby is
        running at ``t`` in the place of block ``node``, which has failed:
        one that the structure needs, and would not need with ``node``
        running."""
        out = np.zeros(m.size, dtype=bool)
        for spare, idle in self.order.items():
            if idle.how.standby:
                without = {spare: -np.inf}
                needed = ~(self.lasts(m, without) > t)
                with_it = self.lasts(m, {**without, node: np.inf}) > t
                out |= needed & with_it
        return out


def _may_be_idle(
    mission,
    j: int,
    state: State,
    span: Tuple[float, float],
    switches: Dict[Tuple[int, Hashable], np.ndarray],
    held: Optional[Hashable],
) -> Dict[Hashable, Idle]:
    """The blocks that may be idle in phase ``j``, in the order they are
    called on: where it has blocks on standby, first each repaired block
    that it runs, then those on standby in the phase's order."""
    setting = mission._settings[j]
    standby = setting.standby_order(state.end)
    out: Dict[Hashable, Idle] = {}
    if not standby:
        return out
    for node, end in state.end.items():
        if node in mission.repairability and node not in standby:
            how = behaviour(setting.setting(node))
            out[node] = Idle(how, np.full(end.shape, np.nan), span[0])
    for node in standby:
        clock = mission._lives[node].clock
        first, _ = clock.span(j, *span)
        unspent = state.end[node] - (first - state.offset[node])
        left = np.where(
            state.dead[node] > span[0], clock.lasting(j, unspent), np.nan
        )
        left[state.unseen[node]] = -np.inf
        out[node] = Idle(
            behaviour(setting.setting(node)),
            left,
            span[0],
            None if node == held else switches.get((j, node)),
        )
    return out


def play(
    mission,
    lives: Dict[Hashable, np.ndarray],
    size: int,
    held: Optional[Hashable] = None,
    switches: Optional[Dict[Tuple[int, Hashable], np.ndarray]] = None,
    source: Optional["_mission_repairs.Source"] = None,
    places: Optional[Dict[Place, np.ndarray]] = None,
) -> Runs:
    """The ``size`` missions with the components' ``lives`` (see
    ``draw``), whether their switches work (``switches``, see
    ``draw_switches``; perfect where not given), in a mission with
    repairs, the repaired blocks' later lives and their repairs from
    ``source``, and the ``places`` of ``draw_places`` (none needed where not
    given); the component ``held`` (if any) never failing (nor its
    switch)."""
    state = started(lives, size, held)
    repairs = None
    if mission.repairability:
        assert source is not None
        repairs = _mission_repairs.Repairs(mission, state, source)
    return play_from(mission, state, size, held, switches, repairs, places)


def play_from(
    mission,
    state: State,
    size: int,
    held: Optional[Hashable] = None,
    switches: Optional[Dict[Tuple[int, Hashable], np.ndarray]] = None,
    repairs: Optional["_mission_repairs.Repairs"] = None,
    places: Optional[Dict[Place, np.ndarray]] = None,
) -> Runs:
    """The ``size`` missions whose blocks start in ``state``, which is
    brought up to date in place: when they are over it holds each block
    as the mission left it. A mission that fails is played on to its
    planned end, its blocks as they were running, so that what one mission
    leaves is what the next starts from (a programme's, see
    ``_programme_play``)."""
    count = len(mission.phases)
    phase_of = np.full(size, count)
    time_of = np.full(size, np.inf)
    started_in: Dict[Tuple[int, Hashable], np.ndarray] = {}
    start = 0.0
    for j, phase in enumerate(mission.phases):
        stop = phase.end
        times = read(mission, j, state, start, stop, places or {})
        order = _may_be_idle(
            mission, j, state, (start, stop), switches or {}, held
        )
        now = PhasePlay(j, phase.rbd, start, stop, times, order)
        going = np.flatnonzero(phase_of == count)
        fail = _take_over(now, going, size, repairs)
        failed = ~np.isposinf(fail)
        phase_of[failed] = j
        time_of[failed] = fail[failed]
        for node, at in times.items():
            over = (at > -np.inf) & (at <= stop)
            state.dead[node] = np.where(over, at, np.inf)
        for node, idle in order.items():
            if idle.how.standby:
                started_in[(j, node)] = idle.ran
            clock = mission._lives[node].clock
            span = (start, stop, phase.duration)
            _after_standby(node, idle, span, (clock, j), state)
        start = stop
    return Runs(phase_of, time_of, started_in)


def _after_standby(
    node: Hashable,
    idle: Idle,
    span: Tuple[float, float, float],
    at: Tuple[Clock, int],
    state: State,
) -> None:
    """Bring up to date, in place, the ``state`` of block ``node`` after a
    phase it may have been ``idle`` in, which spans ``span`` (its start,
    end and duration), its clock and the phase's number ``at``: idle, it ages
    at its dormancy until it is started or the phase ends, and has failed
    unseen if that brings its running time to its end; idle throughout and
    not ageing, or in a phase that does not use it, it is as new as it
    was."""
    start, stop, duration = span
    clock, j = at
    rate = idle.how.dormancy_factor
    waited = ~np.isnan(idle.left)
    quiet = waited & np.isnan(idle.when)
    idle_for = np.where(
        quiet,
        np.where(idle.since > start, stop - idle.since, duration),
        idle.when - idle.since,
    )
    aged = clock.pace(j) * (1.0 - rate) * idle_for
    state.offset[node][waited] += aged[waited]
    unseen = quiet & np.isneginf(idle.left)
    if rate > 0.0:
        unseen |= quiet & (idle.since + idle.left / rate <= stop)
    state.unseen[node][:] = unseen
    if clock.used(j):
        state.fresh[node] &= quiet & (rate == 0.0)


def _take_over(
    now: PhasePlay,
    going: np.ndarray,
    size: int,
    repairs: Optional["_mission_repairs.Repairs"] = None,
) -> np.ndarray:
    """Play the missions ``going`` of the ``size`` there are through a phase,
    all at once, and say when each fails in it (``inf`` if it gets
    through).

    The structure works at ``t`` when its lifetime, from each block's
    failure (``-inf`` idle), is past ``t``, and nothing changes until it
    stops working or a repaired block is back, so each round jumps to the
    first of these. When it stops working, at the phase's start or at a
    failure, the idle blocks are called on (``_call_on``); if it cannot be
    made to work, the mission fails then."""
    fail = np.full(size, np.inf)
    t = np.full(size, now.start)
    while going.size:
        down = now.lasts(going)
        back = (
            np.zeros(going.size, dtype=bool)
            if repairs is None
            else repairs.restore(now, going, down)
        )
        stopped = ~back & ~(down > now.stop)
        broken = going[stopped]
        t[broken] = np.maximum(t[broken], down[stopped])
        works = _call_on(now, broken, t)
        lost = broken[~works]
        fail[lost] = t[lost]
        going = np.concatenate([going[back], broken[works]])
    return fail


def _call_on(now: PhasePlay, m: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Call on the idle blocks in the missions ``m``, whose structures do
    not work at their times in ``t``: in order until it does, one alive
    (its time left less its dormant ageing still positive) that passes its
    switch starting, any other found to have failed; then each just started
    (latest first) whose removal still leaves it working goes back to
    idle. Returns whether each structure can be made to work: where it
    cannot, none of them is started."""

    def put_back(node: Hashable, m: np.ndarray) -> None:
        now.order[node].when[m] = np.nan
        now.times[node][m] = -np.inf

    works = np.zeros(m.size, dtype=bool)
    fresh: Dict[Hashable, np.ndarray] = {}
    for node, idle in now.order.items():
        waits = np.isnan(idle.when[m]) & ~np.isnan(idle.left[m]) & ~works
        aged = idle.how.dormancy_factor * (t[m] - idle.since[m])
        left = idle.left[m] - aged
        begins = waits & (left > 0.0) & idle.passes[m]
        gone, begun = m[waits & ~begins], m[begins]
        idle.left[gone] = np.nan
        now.times[node][gone] = t[gone]
        idle.when[begun] = t[begun]
        now.times[node][begun] = t[begun] + left[begins]
        fresh[node] = begins
        broken = m[~works]
        works[~works] = now.lasts(broken) > t[broken]
    for node, begins in fresh.items():
        put_back(node, m[begins & ~works])
    for node, idle in reversed(list(now.order.items())):
        begun = m[fresh[node] & works]
        unneeded = now.lasts(begun, {node: -np.inf}) > t[begun]
        put_back(node, begun[unneeded])
        idle.ran[begun[~unneeded]] = True
    return works
