"""A ``RepairableRBD``'s Python event loop: the components' random
streams and their stand-ins, a run's context, the queue of events and
what follows each (failures, repairs, preventive and opportunistic
maintenance, inspections, repair crews, standby groups, common causes),
one simulation (``_replicate``) and a run of them (``_run``, holding
``SIMULATIONS``), in this process, in workers or in shards. The compiled
loop (``_kernel``) must agree with this one to the last bit.
"""

import bisect
import heapq
import math
import pickle
from copy import copy
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.non_repairable import NonRepairable
from repyability.rbd import (
    _ccf_groups,
    _crews,
    _curves,
    _duty,
)
from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd import (
    _overrides,
    _repair_delay,
    _runs,
    _shelves,
    _starts,
    _streams,
    _timeline_runs,
    _unplanned,
)
from repyability.rbd._common import (
    _crew_salaries,
    _keeps_virtual_age,
    _old_enough,
    _safe_mean,
)
from repyability.rbd._covariate_schedule import scheduled
from repyability.rbd._curves import (
    _draws_start,
)
from repyability.rbd._degradation import (
    failure_from,
    level_after,
)
from repyability.rbd._events import (
    TALLY_CORRECTIVE,
    TALLY_FAILURE,
    TALLY_PREVENTIVE,
    TALLY_TEST,
    Event,
    _Asks,
    _Cause,
    _CauseDraws,
    _CrewDelays,
    _Crews,
    _EventQueue,
    _Fixed,
    _Hours,
    _Imperfect,
    _Inspection,
    _MarkovDraws,
    _MarkovUnit,
    _Preventive,
    _Restoration,
    _Run,
    _Standby,
    _StandbyDraws,
    _StandbyGroup,
    _Step,
    _TiedLives,
    _Unit,
    due_on,
    moved_dates,
)
from repyability.rbd._measures import failed_by
from repyability.rbd._model_utils import (
    always_works,
    distribution_name,
    from_age,
    is_diagram_life,
    life_parameters,
)
from repyability.rbd._processes import COX_LEWIS_LIFE
from repyability.rbd._runs import (  # noqa: E402,F401
    _UNSTREAMED,
    failure_criticality_index_per_component_failures,
    failure_criticality_index_per_system_failures,
    restoration_criticality_index_by_component,
    restoration_criticality_index_by_system,
)
from repyability.rbd._sampling import stream_sampler
from repyability.rbd._tally import (
    _CATEGORIES,
    _REPAIR,
    _SHUTDOWN,
    _CapacityRecorder,
    _Replication,
    _shard_bytes,
    _Tally,
)
from repyability.rbd.helper_classes import PerfectReliability
from repyability.rbd.node_state import NodeState
from repyability.utils.checks import (
    is_whole,
    simulation_window,
)
from repyability.utils.vectors import WITHIN
from repyability.utils.wrappers import SIMULATIONS

if TYPE_CHECKING:
    from repyability.rbd.repairable_rbd import RepairableRBD


class _StreamedRBD:
    """Stands in for a nested :class:`RepairableRBD` component during
    ``availability()``: runs the nested RBD's own simulation, with its
    components drawing from their own streams through their stand-ins (see
    ``RepairableRBD._streamed_components``)."""

    def __init__(self, rbd: "RepairableRBD", sources: dict):
        self._rbd = rbd
        self._sources = sources

    def initialize_event_queue(self, t_simulation, state=None, shelf=None):
        """Start the nested RBD's simulation, its components from
        ``state`` (checked; see ``RepairableRBD._simulation_states``), its
        shelves of spares its parent's (``shelf``, see ``_shelves.inner``)."""
        _start_queue(
            self._rbd,
            t_simulation,
            set(),
            set(),
            "p",
            self._sources,
            state or {},
            follow=True,
            shelf=shelf,
        )

    def next_event(self):
        return self._rbd.next_event(sources=self._sources)

    @property
    def system_state(self) -> bool:
        return self._rbd._run_state.system_state

    @property
    def last_change_planned(self) -> bool:
        return self._rbd._run_state.last_change_planned

    @property
    def unplanned_down(self) -> bool:
        """Whether the nested RBD is down unplanned (see ``_unplanned``):
        down, with every planned outage in it counted as over. One that
        takes no planned outage is down unplanned whenever it is down."""
        sound = self._rbd._run_state._sound
        if sound is None:
            return not self._rbd._run_state.system_state
        return sound.down

    def take_trail(self) -> list:
        """The changes of ``unplanned_down`` since the last call, as
        ``(time, down)`` pairs in order (none where it is not
        followed)."""
        sound = self._rbd._run_state._sound
        if sound is None or not sound.trail:
            return []
        trail, sound.trail = sound.trail, []
        return trail


def _failed(event: Event, source) -> bool:
    """Whether ``event``, a change of its component's state, leaves it
    failed (see ``_unplanned``): down, not for planned work (maintenance,
    or a test of a working unit, that takes time); a nested RBD
    (``source``), down unplanned."""
    if event.status:
        return False
    if isinstance(source, _StreamedRBD):
        return source.unplanned_down
    return not (event.preventive or event.inspection)


def _planned(source, status: bool) -> bool:
    """Whether a nested RBD's change to ``status``, just drawn from
    ``source``, starts a planned outage."""
    return not status and getattr(source, "last_change_planned", False)


class _StreamedComponent:
    """Stands in for a :class:`NonRepairable` component during
    ``availability()``: alternates failure and repair draws exactly as
    ``NonRepairable.next_event`` does, but takes them from the component's
    own streams (see ``_streams``). A maintained or inspected component
    draws its maintenance or test times from a stream of its own too, or,
    when they cannot be streamed, from ``model.random``."""

    __slots__ = (
        "_failure",
        "_repair",
        "_fails_next",
        "_duration",
        "_model",
        "_start",
        "_test",
        "_level",
    )

    def __init__(
        self,
        failure,
        repair,
        duration=None,
        model=None,
        start=None,
        test=None,
        level=None,
    ):
        self._failure = failure
        self._repair = repair
        self._fails_next = True
        self._duration = duration
        self._model = model
        self._start = start
        self._test = test
        self._level = level

    def reset(self):
        self._fails_next = True

    def maintenance_time(self) -> float:
        if self._duration is not None:
            return self._duration.draw()
        return self._model.random(1).item()

    def level_uniform(self) -> float:
        """A uniform a unit replaced on condition by its measured level
        (#271) draws its level at an inspection, or its failure from it,
        from: from its ``LEVEL`` stream, or numpy's global RNG."""
        if self._level is not None:
            return self._level.draw()
        return float(np.random.random())

    def start_uniform(self) -> float:
        """The uniform a start from a state draws what is left of the
        unit's life, repair or maintenance from (see
        ``RepairableRBD._started``): from its ``START`` stream, or numpy's
        global RNG."""
        if self._start is not None:
            return self._start.draw()
        return float(np.random.random())

    def test_uniform(self) -> float:
        """The uniform that decides whether a test that can miss a failure
        finds it: from its ``TEST`` stream, or numpy's global RNG."""
        if self._test is not None:
            return self._test.draw()
        return float(np.random.random())

    def life_drawn(self, x: float = 0.0, time: float = 0.0) -> None:
        """The unit's life has been drawn (given its age, at a start from a
        state; ``x`` its operating time from its last repair to the failure
        drawn, and ``time`` its time in service on the diagram's clock): its
        next draw is its repair."""
        self._fails_next = False

    def next_event(self):
        if self._fails_next:
            self._fails_next = False
            return self._failure.draw(), False
        self._fails_next = True
        return self._repair.draw(), True

    def repair_begun(self) -> float:
        """A whole repair, just begun at the start from a state, and the
        delay before it."""
        return self._repair.draw()

    def delay(self) -> float:
        """How much of the repair just drawn is the delay before it (a
        spec's ``"repair_delay"``)."""
        return self._repair.before()


class _ModelDraws:
    """A model's draws, one at a time, from numpy's global RNG: as a
    stream gives them, and as ``NonRepairable.next_event`` draws them (one
    ``random(1)`` call each)."""

    __slots__ = ("_model",)

    def __init__(self, model):
        self._model = model

    def draw(self) -> float:
        return self._model.random(1).item()


def _exponential_sampler(rate: float):
    """The quantile function of an exponential time at ``rate``: ``inf``
    for a rate of 0 (a common-cause group member whose every cause is
    shared never fails on its own, see ``RepairableRBD._own_rate``)."""
    if rate <= 0.0:
        return lambda u: np.full(np.shape(u), np.inf)
    return lambda u: -np.log1p(-np.asarray(u, dtype=float)) / rate


class _ExponentialDraws:
    """Exponential times at ``rate``, one at a time, from numpy's global RNG
    (``inf`` for a rate of 0)."""

    __slots__ = ("_rate",)

    def __init__(self, rate: float):
        self._rate = rate

    def draw(self) -> float:
        if self._rate <= 0.0:
            return math.inf
        return float(np.random.exponential(1.0 / self._rate))


def _level_uniform(source) -> float:
    """A uniform for a unit replaced on condition by its measured level
    (#271): from its stand-in's ``LEVEL`` stream, or numpy's global RNG
    for a component that draws its own way."""
    if isinstance(source, _StreamedComponent):
        return source.level_uniform()
    return float(np.random.random())


def _aged_life(model, age: float, u: float) -> float:
    """The life left to a unit of lifetime ``model`` at virtual age
    ``age``, from the uniform ``u``: the ``x`` with ``H(age + x) = H(age) -
    log(u)`` (``H`` the cumulative hazard), as surpyval's virtual-age
    renewal models draw it (``conditional_gaps``). A plain Exponential or
    Weibull (``life_parameters``, a hazard ratio folded in) is worked in
    closed form, any other model (a mixture, #295, included) by
    surpyval's ``conditional_gaps``."""
    name = getattr(getattr(model, "dist", None), "name", None)
    plain = life_parameters(model)
    if plain is not None and plain[0] in ("Exponential", "Weibull"):
        exposure = 0.0 - math.log(u) if u > 0.0 else math.inf
        if plain[0] == "Exponential":
            return exposure / plain[1][0]
        alpha, beta = plain[1]
        hazard = (age / alpha) ** beta if age > 0.0 else 0.0
        if hazard == 0.0:
            # As new (or too young for its hazard to register).
            return max(alpha * exposure ** (1.0 / beta) - age, 0.0)
        # alpha * (H(age) + exposure) ** (1 / beta) - age, without the
        # cancellation.
        return age * math.expm1(math.log1p(exposure / hazard) / beta)
    if name == COX_LEWIS_LIFE:
        # A Cox-Lewis process's life (see _processes): H(t) = exp(alpha)
        # * expm1(beta * t) / beta, inverted in closed form; a falling
        # intensity (beta < 0) may never bring another failure.
        alpha, beta = (float(p) for p in model.params)
        exposure = 0.0 - math.log(u) if u > 0.0 else math.inf
        if abs(beta) < 1e-12:
            return exposure * math.exp(-alpha)
        grown = beta * exposure * math.exp(-alpha - beta * age)
        if grown <= -1.0:
            return math.inf
        return math.log1p(grown) / beta
    from ._demands import LifeWithDemands

    if isinstance(model, (LifeWithDemands, _repair_delay.DelayedRepair)):
        # A life with a demand mode beside it, or a repair after a delay:
        # its own inversion.
        return model.aged(age, u)
    if is_diagram_life(model):
        # Its units that never fail live for ever, where its ``qf`` refuses
        # the share.
        fails, works = (
            float(np.ravel(f(age))[0]) for f in (model.ff, model.sf)
        )
        gone, left = np.array([[fails + (1.0 - u) * works], [u * works]])
        ends = failed_by(model.sf, model.ff, gone, left)
        return max(float(ends[0]) - age, 0.0)
    from surpyval.recurrent import conditional_gaps

    return float(conditional_gaps(model, np.array([age]), np.array([u]))[0])


class _ImperfectComponent(_StreamedComponent):
    """Stands in during a simulation for a component that keeps a virtual
    age (Kijima, see ``_common._keeps_virtual_age``): one repaired
    imperfectly (a spec's ``"repair"``; see ``RepairableRBD``), or
    restored only partly by its preventive maintenance (a
    ``"restoration"``), or both. A repair after an operating time ``x``
    since the last action takes the virtual age from ``v`` to ``v + q *
    x`` (Kijima I) or ``q * (v + x)`` (Kijima II), or without a
    ``"repair"`` renews the unit; a restoring task (``maintained``) does
    the same with its own model and ``q``, ``x`` then the operating time
    since the start of the current sojourn (``since``: the end of the
    last repair or task, or put in service). Each life is drawn given the
    virtual age (``_aged_life``), from a stream of its own; a unit as new
    draws from its life stream, as any component does. At the
    ``replace_after``-th failure since it was renewed it is replaced
    instead, as new, and at the ``replace_every``-th task too, as by any
    task that does not restore it partly (``reset``). ``operated`` is its
    operating time since it was renewed or last maintained, which age
    replacement counts. Without streams, it draws from its models and
    numpy's global RNG."""

    __slots__ = (
        "_unit",
        "_aged",
        "_q",
        "_second",
        "_limit",
        "_renews",
        "_restoration",
        "_x",
        "age",
        "operated",
        "count",
        "tasks",
        "since",
        "_process",
        "_state",
        "_new",
        "life_from",
        "_x0",
    )

    def __init__(
        self,
        unit,
        imperfect: Optional["_Imperfect"],
        failure=None,
        repair=None,
        aged=None,
        duration=None,
        model=None,
        test=None,
        restoration: Optional["_Restoration"] = None,
        start=None,
    ):
        super().__init__(failure, repair, duration, model, start, test=test)
        self._unit = unit
        self._aged = aged
        # Without imperfect repair, a repair renews the unit.
        self._renews = imperfect is None
        self._q = 0.0 if imperfect is None else imperfect.q
        self._second = imperfect is not None and imperfect.kijima == "kijima2"
        self._limit = None if imperfect is None else imperfect.replace_after
        self._restoration = restoration
        self._x = 0.0
        self.age = self.operated = self.since = 0.0
        self.count = self.tasks = 0
        # A fitted renewal process repairing the unit by its own rule
        # (G1, ARA, ARI; see _processes): its state since the unit was
        # renewed, None while it has had no failure since.
        self._process = None if imperfect is None else imperfect.process
        self._state: Any = None
        self._new: Any = None
        # When its life drawn last started, and its operating time before
        # then (its age at a start from a state), for a shock that fails
        # it before that life ends (``struck``).
        self.life_from = self._x0 = 0.0

    def reset(self):
        self._fails_next = True
        self.age = self.operated = 0.0
        self.count = self.tasks = 0
        self._state = None

    def _process_life(self, u: Optional[float] = None) -> float:
        """The life after a repair of a unit repaired by its fitted
        process's own rule: the quantile of its next failure, given its
        state, at the uniform ``u`` (by default from its own stream, or
        numpy's global RNG without streams)."""
        if u is None:
            u = (
                self._aged.draw()
                if self._aged is not None
                else np.random.random()
            )
        process: Any = self._process
        return float(
            np.ravel(process.next_failure_qf(u, states=self._state))[0]
        )

    def _process_failed(self, x: float) -> None:
        """A unit repaired by its fitted process's own rule failed
        ``x`` (operating time) after its last repair, or since new: its
        state after the repair."""
        process: Any = self._process
        if self._state is None:
            if self._new is None:
                self._new = process.states(age=[0.0])
            self._state = self._new
        self._state = process.advance(self._state, x)

    def life_drawn(self, x: float = 0.0, time: float = 0.0) -> None:
        # Its repair after the failure drawn takes its virtual age on by
        # the operating time since its last repair (#269).
        super().life_drawn(x)
        self._x = x

    def struck(self, t: float) -> None:
        """A shock of a common-cause group has failed the working unit at
        ``t``, before the failure drawn for it: its repair takes its
        virtual age on by its operating time to ``t`` since its last
        repair, not to the failure drawn."""
        self._x = self._x0 + self._operated(self.life_from, t)

    @property
    def replacing(self) -> bool:
        """Whether the unit's failure (the last drawn) is renewed by its
        repair: a repair that renews, or the ``replace_after``-th failure
        since it was renewed, which replaces it."""
        return self._renews or (
            self._limit is not None and self.count + 1 >= self._limit
        )

    @property
    def task_replaces(self) -> bool:
        """Whether the unit's next preventive task replaces it as new: a
        task that does not restore it partly, or the ``replace_every``-th
        since it was renewed."""
        restoration = self._restoration
        return restoration is None or (
            restoration.replace_every is not None
            and self.tasks + 1 >= restoration.replace_every
        )

    def maintained(self, t: float) -> None:
        """A preventive task starts on the working unit at ``t``: it
        restores the unit partly, by the operating time since the start of
        its sojourn, or replaces it (``task_replaces``). The failure drawn
        for it never happens: its next draw is a life, given its new
        virtual age."""
        if self.task_replaces:
            self.reset()
            return
        restoration: Any = self._restoration
        x = self._operated(self.since, t)
        if restoration.kijima == "to_age":
            # To a given virtual age, whatever its age before (#570).
            self.age = restoration.q
        elif restoration.kijima == "kijima2":
            self.age = restoration.q * (self.age + x)
        else:
            self.age = self.age + restoration.q * x
        self._fails_next = True
        self.operated = 0.0
        self.tasks += 1

    def _operated(self, t0: float, t1: float) -> float:
        """Its operating time from ``t0`` to ``t1``, which its virtual
        age counts: the time itself (but on a duty plan that changes,
        ``_ScheduledComponent``)."""
        return t1 - t0

    def age_at(self, since: float, t: float) -> float:
        """The unit's age at ``t`` in a sojourn that started at ``since``
        (the end of its last repair or task): its virtual age then plus
        its operating time since (``_operated``); repaired by its fitted
        process's own rule, the age the process's life sees then (its
        ``advance`` without a failure: the virtual age for ARA, the time
        since the failure on the life's own scale for G1)."""
        x = self._operated(since, t)
        if self._state is None:
            return self.age + x
        process: Any = self._process
        return float(process.advance(self._state, [x], failed=False).age[0])

    def renewed_before(self, t: float, operating: bool) -> float:
        """When a unit as old as its time in service since it was renewed
        or last maintained (``operated``) at ``t`` was renewed, which a task
        at an age counts from: a task on the diagram's clock, or, on a duty
        plan that changes, one counted in ``operating`` time."""
        return t - self.operated

    def _life(self) -> float:
        """The unit's next life: by its fitted process's rule, given its
        virtual age, or as new."""
        if self._state is not None:
            return self._process_life()
        if self.age > 0.0:
            u = (
                self._aged.draw()
                if self._aged is not None
                else float(np.random.random())
            )
            return _aged_life(self._unit.reliability, self.age, u)
        if self._failure is not None:
            return self._failure.draw()
        return self._unit.reliability.random(1).item()

    def next_event(self):
        if self._fails_next:
            self._fails_next = False
            x = self._life()
            self._x = x
            return x, False
        self._fails_next = True
        if self.replacing:
            self.age = self.operated = 0.0
            self.count = self.tasks = 0
        else:
            x = self._x
            self.count += 1
            self.operated += x
            if self._process is not None:
                self._process_failed(x)
            else:
                self.age = (
                    self._q * (self.age + x)
                    if self._second
                    else self.age + self._q * x
                )
        if self._repair is not None:
            return self._repair.draw(), True
        return self._unit.time_to_replace.random(1).item(), True


class _ScheduledComponent(_ImperfectComponent):
    """Stands in during a simulation for a component on a covariate
    schedule (a spec's ``"covariates"``, see ``_covariate_schedule``):
    as ``_ImperfectComponent`` (renewed by its repairs and tasks, or
    keeping a virtual age), but each life is drawn from the time ``now``
    it starts on the diagram's clock, which the loop sets before each
    draw (``_clock``), and its age then: one uniform each, from its
    ``FAILURE`` stream (numpy's global RNG without streams). With
    ``lives``, that stream holds its lives in operating time, on a duty
    plan that changes over time (``_duty.lives_streamed``): each is run
    on through the plan from ``now``. ``served`` is its time in service on
    the diagram's clock since it was renewed or last maintained, which on
    such a plan ``operated`` does not say (the plan may have stood still)."""

    __slots__ = ("now", "_lives", "served", "_time")

    def __init__(self, *args, lives: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.now = 0.0
        self._lives = lives
        self.served = self._time = 0.0

    def reset(self):
        super().reset()
        self.served = 0.0

    def maintained(self, t: float) -> None:
        super().maintained(t)
        self.served = 0.0

    def life_drawn(self, x: float = 0.0, time: float = 0.0) -> None:
        super().life_drawn(x)
        self._time = time

    def struck(self, t: float) -> None:
        super().struck(t)
        self._time = self._x0 + (t - self.life_from)

    def _life(self) -> float:
        if self._lives:
            assert self._failure is not None  # drawn from its stream
            return self._unit.reliability.run_on(
                self.now, self._failure.draw()
            )
        u = (
            self._failure.draw()
            if self._failure is not None
            else float(np.random.random())
        )
        if self._state is not None:
            # Repaired by its fitted process's own rule (on a duty plan
            # that changes): the process's next failure, in operating
            # time, run on through the plan.
            return self._unit.reliability.run_on(
                self.now, self._process_life(u)
            )
        return self._unit.reliability.life_left(self.now, self.age, u)

    def _operated(self, t0: float, t1: float) -> float:
        return self._unit.reliability.operated_between(t0, t1)

    def renewed_before(self, t: float, operating: bool) -> float:
        if operating:
            return self._unit.reliability.back_by(t, self.operated)
        return t - self.served

    def next_event(self):
        if not self._fails_next:
            # (Failed: renewed by its repair, or as old as it was.)
            self.served = 0.0 if self.replacing else self.served + self._time
        x, repaired = super().next_event()
        if not repaired:
            # The life drawn from ``now``, on the diagram's clock and in the
            # operating time its virtual age counts.
            self._time = x
            self._x = self._unit.reliability.operated_for(self.now, x)
        return x, repaired


class _UpgradedComponent(_StreamedComponent):
    """Stands in during a simulation for an upgraded component (a spec's
    ``"upgrade"``, see ``_spec._Upgrade``): as ``_StreamedComponent``,
    but each life is a uniform of its ``FAILURE`` stream turned into a
    time by the life in service when it starts (the time ``now`` the loop
    sets before each draw, ``_clock``): the component's own before the
    upgrade's time ``at``, the upgrade's from it. So an upgrade to the
    same life is a plain replacement at ``at``, draw for draw. The unit
    up at ``at`` is replaced then by the component's schedule, and one in
    a repair is back with the new life once it is repaired. ``old`` says
    whether the unit in service has the component's own life (put into
    service before ``at``), which a unit with tests is replaced for at
    the upgrade (see ``_inspected_next``). Without streams, each life is
    drawn by its model from numpy's global RNG."""

    __slots__ = ("now", "old", "_at", "_lives")

    def __init__(
        self,
        uniforms,
        repair,
        lives,
        at: float,
        start=None,
        timed=(None, None),
        test=None,
    ):
        # ``timed``: its maintenance or test times, a stream and the model.
        super().__init__(uniforms, repair, timed[0], timed[1], start, test)
        self.now = 0.0
        self.old = True
        self._at = at
        #: The two lives' quantile functions (with streams), or their
        #: models' draws (without).
        self._lives = lives

    def reset(self):
        super().reset()
        self.old = True

    def next_event(self):
        if not self._fails_next:
            return super().next_event()
        self._fails_next = False
        upgraded = self.now >= self._at
        self.old = not upgraded
        life = self._lives[upgraded]
        if self._failure is None:
            return life.draw(), False
        u = np.array([self._failure.draw()])
        return float(np.asarray(life(u), dtype=float)[0]), False


def _known_life(model, age: float, u: float) -> float:
    """The life left to a unit last known up at ``age`` (``_aged_life``);
    at 0, never known up, its life from new, 0 if it is dead on arrival."""
    up = 1.0 if age else float(np.asarray(model.sf(np.zeros(1))).ravel()[0])
    return _aged_life(model, age, u / up) if u <= up else 0.0


def _upgraded(rbd, node, run=None, path: tuple = ()) -> _UpgradedComponent:
    """The stand-in of upgraded component ``node`` (see
    ``_UpgradedComponent``): its draws from its streams in ``run``, at
    ``path``, where it has them, else from its models and numpy's global
    RNG."""
    component, upgrade = rbd.components[node], rbd._upgrades[node]
    models = (component.reliability, upgrade.life)
    uniforms = repair = start = duration = test = None
    if run is not None:
        uniforms = run.stream(path, _streams.FAILURE)
        repair = run.stream(path, _streams.REPAIR)
        start = run.stream(path, _streams.START)
        duration = run.stream(path, _streams.DURATION)
        test = run.stream(path, _streams.TEST)
    timed = (duration, _duration_model(rbd, node))
    if uniforms is None or repair is None:
        return _UpgradedComponent(
            None,
            _ModelDraws(component.time_to_replace),
            tuple(_ModelDraws(model) for model in models),
            upgrade.at,
            start,
            timed,
            test,
        )
    lives = tuple(stream_sampler(model) for model in models)
    return _UpgradedComponent(
        uniforms, repair, lives, upgrade.at, start, timed, test
    )


def _clock(source, t: float) -> None:
    """Tell a component on a covariate schedule, or an upgraded one, that
    its next draw is made at ``t`` (a life starting then), and one that
    keeps a virtual age when its life (if that is drawn next) starts (see
    ``_ImperfectComponent.struck``); nothing for any other."""
    if source.__class__ in (_ScheduledComponent, _UpgradedComponent):
        source.now = t
    if isinstance(source, _ImperfectComponent):
        source.life_from, source._x0 = t, 0.0


def _stand_in(
    component,
    run,
    made: dict,
    path: tuple,
    duration=None,
    imperfect: Optional["_Imperfect"] = None,
    restoration: Optional["_Restoration"] = None,
):
    """What a component draws its events from during ``availability()``
    (see ``RepairableRBD._streamed_components``): a stand-in taking its
    draws from its own streams, or the component itself when they cannot be
    streamed (a model other than a surpyval parametric one, or a subclass,
    which may draw its events its own way), which then draws from numpy's
    global RNG. ``path`` is the node's place, nested RBDs included, which
    names its streams; ``duration`` its maintenance or test time model,
    ``imperfect`` its imperfect repair and ``restoration`` its partial
    restoration by its maintenance (see ``_ImperfectComponent``)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if type(component) is RepairableRBD:
        return _StreamedRBD(
            component,
            _streamed_components(component, run, made, path),
        )
    if type(component) is not NonRepairable:
        return component
    failure = run.stream(path, _streams.FAILURE)
    repair = run.stream(path, _streams.REPAIR)
    clock = scheduled(component)
    if clock is not None:
        # Its lives from its FAILURE stream: uniforms, or lives in
        # operating time (see _duty.lives_streamed).
        if failure is None or repair is None:
            return _ScheduledComponent(
                component, imperfect, model=duration, restoration=restoration
            )
        return _ScheduledComponent(
            component,
            imperfect,
            failure,
            repair,
            None,
            run.stream(path, _streams.DURATION),
            duration,
            run.stream(path, _streams.TEST),
            restoration,
            run.stream(path, _streams.START),
            lives=_duty.lives_streamed(
                clock, imperfect is not None or restoration is not None
            ),
        )
    if imperfect is not None or restoration is not None:
        if failure is None or repair is None:
            return _ImperfectComponent(
                component, imperfect, model=duration, restoration=restoration
            )
        return _ImperfectComponent(
            component,
            imperfect,
            failure,
            repair,
            run.stream(path, _streams.AGED),
            run.stream(path, _streams.DURATION),
            duration,
            run.stream(path, _streams.TEST),
            restoration,
            run.stream(path, _streams.START),
        )
    if failure is None or repair is None:
        return component
    return _StreamedComponent(
        failure,
        repair,
        run.stream(path, _streams.DURATION),
        duration,
        run.stream(path, _streams.START),
        run.stream(path, _streams.TEST),
        run.stream(path, _streams.LEVEL),
    )


def _uniforms(u: np.ndarray) -> np.ndarray:
    """The draws of a stream of uniforms: the uniforms themselves."""
    return u


def _standby_draws(component, run, path: tuple, arrangement: "_Standby"):
    """A standby group's draws in a run (see ``_StandbyDraws``): from
    streams if every unit's lives and repairs have one. A Markov
    component's (``_MarkovDraws``) are from streams of its own."""
    if arrangement.key == "markov":
        return _MarkovDraws(
            run.stream(path, _streams.SOJOURN),
            run.stream(path, _streams.MOVE),
            run.stream(path, _streams.MARKOV_START),
        )
    units = range(arrangement.units)
    lives = [run.stream(path + (u,), _streams.FAILURE) for u in units]
    repairs = [run.stream(path + (u,), _streams.REPAIR) for u in units]
    if any(stream is None for stream in lives + repairs):
        return _StandbyDraws(component)
    return _StandbyDraws(
        component, lives, repairs, run.stream(path, _streams.SWITCH)
    )


#: Simulations per task of a parallel run of the Python engine (see
#: ``RepairableRBD``'s ``availability``).
PARALLEL_BLOCK = 250


#: A parallel run's worker process's run (see ``_start_worker``).
_WORKER: Dict[str, Any] = {}


def _start_worker(run: bytes) -> None:
    """Start a worker process of a parallel run (see ``_PythonRunner``):
    unpickle the run, the system and what its simulations share, once, for
    every block the worker runs."""
    rbd, args, curve_points, replacements, histories = pickle.loads(run)
    _WORKER["run"] = (
        rbd,
        _context(rbd, *args),
        curve_points,
        replacements,
        histories,
    )


def _simulate_block(span: Tuple[int, int]) -> "_Tally":
    """Simulations ``start`` to ``stop - 1`` of a parallel run, in a worker
    process (see ``_start_worker``): their totals, compact."""
    rbd, context, curve_points, replacements, histories = _WORKER["run"]
    tally = _Tally(
        list(rbd.components),
        rbd.costs,
        context.t_simulation,
        curve_points,
    )
    if replacements:
        tally.replacements = []
    if _shelves.of(rbd) is not None:
        tally.shelves = _shelves.Records()
    if histories:
        tally.histories = _timeline_runs.Records(len(rbd.components))
    for replication in range(*span):
        tally.add(_replicate(rbd, context, replication))
    return tally.compact()


class _Shut:
    """A shutdown in a simulation (see ``_shutdowns``), the component of
    the events of its windows: a start (status False), which holds its
    ``nodes`` off line, charges its ``cost``, stands its ``paused``
    nodes' own processes still and renews each of its ``opportunistic``
    components (with its age) that is that old (see ``_outage_renewals``),
    and an end ``duration`` later (status True), which lets them go.
    ``starts`` are its windows' and ``first`` the place of the first of
    them in a simulation's ``outage_jobs``, where its renewals are
    counted (see ``place``)."""

    __slots__ = (
        "name",
        "nodes",
        "paused",
        "duration",
        "cost",
        "opportunistic",
        "_starts",
        "_first",
    )

    def __init__(
        self,
        name,
        nodes,
        paused,
        duration: float,
        cost: float,
        opportunistic: tuple = (),
        starts: Sequence[float] = (),
        first: int = 0,
    ):
        self.name, self.nodes, self.paused = name, nodes, paused
        self.duration, self.cost = duration, cost
        self.opportunistic = opportunistic
        self._starts, self._first = starts, first

    def place(self, t: float) -> int:
        """The place among the run's outages (``outage_starts``) of the
        window that starts at ``t`` (or a rounding before it, put at another
        event's time: see ``_events._EventQueue``)."""
        return self._first + bisect.bisect_right(self._starts, t) - 1


def outage_starts(rbd, t_simulation: float) -> List[Tuple[Hashable, float]]:
    """The starts of the shutdowns that renew components opportunistically
    in ``[0, t_simulation)``, as ``(name, time)``, shut by shut: the
    outages whose renewals a simulation counts (``outage_jobs``)."""
    return [
        (shut.name, float(start))
        for shut in rbd._shutdowns.values()
        if rbd._outage_rules.get(shut.name)
        for start in shut.starts(t_simulation)
    ]


def _shut_events(rbd, t_simulation: float, forced: set) -> list:
    """The events of the shutdowns' windows in ``[0, t_simulation)``: each
    start, and its end if it falls in the window, the nodes held at
    ``forced`` left out (they are held whatever a shut does). A shut in
    no time that costs or renews components opportunistically has its
    starts alone, which hold nothing (but charge its cost)."""
    from repyability.rbd import _shutdowns

    out = []
    first = 0
    for shut in rbd._shutdowns.values():
        rules = tuple(
            (node, age)
            for node, age in rbd._outage_rules.get(shut.name, ())
            if node not in forced
        )
        if not (
            shut.duration > 0.0
            or shut.cost
            or rbd._outage_rules.get(shut.name)
        ):
            continue
        nodes = tuple(
            node for node in _shutdowns.scope(rbd, shut) if node not in forced
        )
        paused = tuple(
            node
            for node in nodes
            if not shut.idle_ageing
            and shut.name not in _shutdowns.worked_on(rbd, node)
        )
        if not shut.duration > 0.0:
            nodes = paused = ()
        starts = [float(start) for start in shut.starts(t_simulation)]
        source = _Shut(
            shut.name,
            nodes,
            paused,
            shut.duration,
            shut.cost,
            rules,
            starts,
            first,
        )
        if rbd._outage_rules.get(shut.name):
            first += len(starts)
        for start in starts:
            # A planned stop (see _EventQueue's order at one instant).
            out.append(Event(start, source, False, True))
            end = float(start) + shut.duration
            if shut.duration > 0.0 and end < t_simulation:
                out.append(Event(end, source, True))
    return out


def _shifted(rbd, node, t: float, by: float) -> Optional[Event]:
    """Stand ``node`` still for ``by`` from ``t`` (a shut that pauses it,
    see ``_shutdowns``): its pending event, cancelled, falls ``by`` later
    (its own process shifted by the shut's length). Returns the event to
    queue, or None."""
    run = rbd._run_state
    pending = run._paused_pending.get(node)
    if pending is None:
        return None
    run._cancelled[id(pending)] = pending
    moved = Event(
        pending.time + by,
        node,
        pending.status,
        pending.preventive,
        pending.inspection,
        pending.missed,
    )
    if moved.time < run.t_simulation:
        run._paused_pending[node] = moved
        return moved
    run._paused_pending[node] = None
    return None


class _Context(NamedTuple):
    """What a run's simulations share (see ``RepairableRBD._context``)."""

    t_simulation: float
    working: set
    broken: set
    method: str
    capacity: Optional[_CapacityRecorder]
    run: _streams.Run
    sources: dict
    charges: tuple
    downtime_cost_rates: dict
    has_costs: bool
    position: dict
    plain: set
    works: Callable
    #: The components' states at the start (see ``_simulation_states``);
    #: the RBD's own place, with which its streams' paths begin (see
    #: ``_context``); and whether the system is up at the start with every
    #: component up but those held broken.
    states: dict
    prefix: tuple
    initial_up: bool
    #: Whether each simulation records its components' changes (see
    #: ``simulate_timelines``).
    history: bool = False


class _PythonRunner:
    """Runs a run's simulations in Python: one after another in this
    process, or, with ``jobs`` above 1, in blocks of ``PARALLEL_BLOCK`` in
    that many processes. Each worker process is given the run once, when it
    starts (see ``_start_worker``), and sends back each block's totals,
    compact (#152), which are merged into the tally in order: the same
    totals, kept exactly, as adding the simulations one by one. ``args``
    are ``RepairableRBD._context``'s."""

    def __init__(self, rbd, tally, progress, args: tuple, jobs):
        self._rbd = rbd
        self._tally = tally
        self._progress = progress
        self._context: Optional[_Context] = None
        self._executor: Any = None
        if jobs is not None and jobs > 1:
            run = montecarlo.dumps(
                (
                    rbd,
                    args,
                    tally.curve_points,
                    tally.replacements is not None,
                    tally.histories is not None,
                )
            )
            self._executor = montecarlo.process_pool(
                jobs, initializer=_start_worker, initargs=(run,)
            )
        else:
            self._context = _context(rbd, *args)

    def __call__(self, start: int, stop: int) -> None:
        """Simulations ``start`` to ``stop - 1``."""
        if self._executor is None:
            assert self._context is not None
            for replication in range(start, stop):
                self._tally.add(
                    _replicate(self._rbd, self._context, replication)
                )
                self._progress.update()
            return
        spans = [
            (first, min(first + PARALLEL_BLOCK, stop))
            for first in range(start, stop, PARALLEL_BLOCK)
        ]
        for block in self._executor.map(_simulate_block, spans):
            self._tally.merge(block)
            self._progress.update(block.n)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()


class _ShardRunner:
    """Runs a run's simulations as shards (see ``repyability.rbd.shards``):
    each range of simulations asked for is cut into shards at the multiples
    of ``step``, which ``shard_map(run_shard, shards)`` runs wherever it
    sends them, and the partials it gives back, checked to be those
    shards', are merged into the tally in order. ``template`` is what
    every shard of the run holds (see ``RepairableRBD._shard_template``)."""

    def __init__(self, rbd, tally, progress, shard_map, template, step):
        from repyability.rbd.chunks import _run_key

        self._tally = tally
        self._progress = progress
        self._map = shard_map
        self._template = template
        self._step = step
        self._key = _run_key(
            {**template, "fingerprint": _runs._fingerprint(rbd)}
        )

    def __call__(self, start: int, stop: int) -> None:
        """Simulations ``start`` to ``stop - 1``."""
        from repyability.rbd.chunks import SimulationChunk, _run_key
        from repyability.rbd.shards import run_shard

        if stop <= start:
            return
        step = self._step
        cuts = [start, *range((start // step + 1) * step, stop, step), stop]
        ranges = list(zip(cuts, cuts[1:]))
        shards = [_shard_bytes(self._template, a, b) for a, b in ranges]
        chunks = []
        for saved in self._map(run_shard, shards):
            chunk = SimulationChunk._load(saved)
            chunks.append(chunk)
            self._progress.update(chunk.n_simulations)
        chunks.sort(key=lambda chunk: chunk.ranges[0])
        if [chunk.ranges for chunk in chunks] != [[r] for r in ranges] or any(
            _run_key(chunk.settings) != self._key for chunk in chunks
        ):
            raise ValueError(
                "shard_map gave back other partials than those of the "
                "shards it was given: it must give back run_shard's result "
                "for each shard, as map(run_shard, shards) does."
            )
        for chunk in chunks:
            self._tally.merge(chunk._tally)

    def close(self) -> None:
        pass


#: The per-action costs: charged at each preventive action or inspection.
_ACTION_COST_KEYS = ("preventive_cost", "inspection_cost", "replacement_cost")


#: The place of the repair crews' costs among the categories.
_CREWS = _CATEGORIES.index("crews")
_CAPITAL = _CATEGORIES.index("capital")


def _validate_crews(crews) -> Optional[int]:
    """``repair_crews``, validated: a whole number of crews, at least 1, or
    None for as many as are needed."""
    if crews is None:
        return None
    if not is_whole(crews) or crews < 1:
        raise ValueError(
            f"repair_crews must be a whole number, 1 or more, or None; got "
            f"{crews!r}."
        )
    return int(crews)


def _validate_priority(node, priority) -> float:
    """A component's ``"priority"`` for a crew, validated: a finite
    number."""
    if isinstance(priority, bool) or not isinstance(
        priority, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"Component {node!r}: priority must be a number, got "
            f"{priority!r}."
        )
    if not np.isfinite(priority):
        raise ValueError(
            f"Component {node!r}: priority must be finite, got {priority!r}."
        )
    return float(priority)


def _on_duty(components: dict) -> Tuple[dict, dict, dict]:
    """The components, each spec whose life is at a usage rate given the
    surpyval distribution it is (``_usage.first_clock_life``), each spec
    with a ``"duty"`` given its life on the
    calendar (see ``_duty.on_calendar``; on a duty plan that changes over
    time, a ``_duty.PlannedLife``): one object for each model and
    duty, so that components sharing a model still share it; and each
    task counted in operating time put on the calendar through its
    block's duty (``_duty.tasks_on_calendar``). Return them, the duty
    of each component with such a task (its tasks' times in operating
    time per unit of calendar time), and the ``PlannedLife`` of each
    component whose preventive task is counted in operating time on a
    plan that changes (its task's ``clock``)."""
    from repyability.rbd._duty import (
        PlannedLife,
        duty_value,
        on_calendar,
        planned_refusals,
        tasks_on_calendar,
    )
    from repyability.rbd._usage import first_clock_life, is_life_at_usage

    moved: dict = {}
    out = {}
    operating: dict = {}
    clocks: dict = {}
    for name, component in components.items():
        if isinstance(component, dict):
            d = None
            life = component.get("reliability")
            if is_life_at_usage(life):
                if ("usage", id(life)) not in moved:
                    moved["usage", id(life)] = first_clock_life(name, life)
                component = {
                    **component,
                    "reliability": moved["usage", id(life)],
                }
            if component.get("duty") is not None:
                d = duty_value(name, component["duty"])
                life = component["reliability"]
                if isinstance(d, float):
                    key = (id(life), d)
                    if key not in moved:
                        moved[key] = on_calendar(name, life, d)
                    component = {**component, "reliability": moved[key]}
                else:
                    planned_refusals(name, component)
                    d = PlannedLife(life, d, name)
                    component = {**component, "reliability": d}
            component, counted = tasks_on_calendar(name, component, d)
            if counted:
                if isinstance(d, PlannedLife):
                    clocks[name] = d
                else:
                    operating[name] = 1.0 if d is None else d
        out[name] = component
    return out, operating, clocks


def _is_junction(name, component) -> bool:
    """Whether ``component`` makes node ``name`` a junction, which never
    fails: ``PerfectReliability`` itself, or a spec whose life it is (#175,
    #182) or is a probability of failing of 0. Such a spec may give a
    repair model, never used, but nothing that only a part that fails or
    is maintained has."""
    if component is PerfectReliability:
        return True
    if not (
        isinstance(component, dict)
        and always_works(component.get("reliability"))
    ):
        return False
    life = (
        "PerfectReliability"
        if component["reliability"] is PerfectReliability
        else "a probability of failing of 0"
    )
    other = sorted(
        str(key)
        for key, value in component.items()
        if key not in ("reliability", "repairability") and value is not None
    )
    if other:
        raise ValueError(
            f"Component {name!r} never fails (its reliability is {life}), "
            f"so it takes no {', '.join(other)}: give it as "
            "PerfectReliability alone, a junction that always works."
        )
    return True


def _test_finds(source, coverage: float) -> bool:
    """Whether a test that finds a failure with probability ``coverage``
    finds one: from the component's detection stream, or numpy's global
    RNG."""
    if isinstance(source, _StreamedComponent):
        return source.test_uniform() < coverage
    return float(np.random.random()) < coverage


def _at_zero(model) -> bool:
    """Whether ``model`` is a time of exactly 0 (an instant repair is)."""
    return distribution_name(model) == "ExactEventTime" and not np.any(
        np.ravel(model.params)
    )


def _never_settles(component) -> bool:
    """Whether a component fails at once and is repaired at once, so that
    the event loop would change its state without end."""
    life = getattr(component, "reliability", None)
    if isinstance(life, _duty.PlannedLife):
        life = life.model  # none is none on any plan
    return _at_zero(life) and _at_zero(
        getattr(component, "time_to_replace", None)
    )


def _life_sampler(rbd, node):
    """What a component's ``FAILURE`` stream turns its uniforms into draws
    with, or None if its lives cannot be streamed."""
    component = rbd.components[node]
    if type(component) is not NonRepairable:
        return None
    # A common-cause group's member draws its own cause's life.
    own = _ccf_groups._own_rate(rbd, node)
    sampler = (
        stream_sampler(component.reliability)
        if own is None
        else _exponential_sampler(own)
    )
    clock = scheduled(component)
    if clock is not None:
        # Uniforms, which its stand-in inverts along the schedule, or
        # lives in operating time (see _duty.lives_streamed).
        sampler = (
            stream_sampler(getattr(clock, "model"))
            if _duty.lives_streamed(clock, _keeps_virtual_age(rbd, node))
            else _uniforms
        )
    upgrade = rbd._upgrades.get(node)
    if upgrade is not None:
        # Uniforms, which its stand-in turns into lives by the life in
        # service (see _UpgradedComponent).
        old_and_new = (sampler, stream_sampler(upgrade.life))
        sampler = None if None in old_and_new else _uniforms
    return sampler


def _stream_specs(
    rbd,
    t_simulation: float,
    prefix: tuple = (),
    specs: Optional[dict] = None,
    states: Optional[dict] = None,
    priced: Optional[bool] = None,
) -> Tuple[dict, bool]:
    """The streams this RBD's simulations draw from (see ``_streams``),
    by name, nested RBDs' included; and whether every draw comes from
    one. A component whose draws cannot be streamed (a model other than
    a surpyval parametric one, or a subclass of the component classes)
    has none, nor has a maintenance or test time that cannot: they draw
    from numpy's global RNG. ``prefix`` is this RBD's place in the RBD
    simulated: only that RBD's own costs are drawn (or, ``priced``, this
    RBD's, at its place: a nested RBD simulated alone, see
    ``_nested_costs``). A component started
    from a state in ``states`` (see ``_simulation_states``) that draws
    what is left of its life or repair has a stream for that too."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    specs = {} if specs is None else specs
    states = {} if states is None else states
    complete = True

    def add(
        path: tuple, kind: int, sampler, expected: float, delay=None
    ) -> None:
        rows = _streams.first_rows(expected)
        width = _streams.block_width(rows)
        before = delay and _streams.Spec(
            path, _streams.REPAIR_DELAY, delay, rows, width
        )
        specs[(path, kind)] = _streams.Spec(
            path, kind, sampler, rows, width, before
        )

    for name, component in rbd.components.items():
        path = prefix + (name,)
        if type(component) is RepairableRBD:
            nested = _stream_specs(
                component, t_simulation, path, specs, states.get(name)
            )
            complete = complete and nested[1]
            continue
        if name in rbd._standby and rbd._standby[name].key == "markov":
            # Its times in each state and its next states (see
            # _MarkovUnit), and its state at 0 if that is drawn.
            moves = _markov_draw_count(component, t_simulation)
            add(path, _streams.SOJOURN, _uniforms, moves)
            add(path, _streams.MOVE, _uniforms, moves)
            if len(component.start) > 1:
                add(path, _streams.MARKOV_START, _uniforms, 1.0)
            continue
        failure = _life_sampler(rbd, name)
        delay = repair = None
        if name in rbd._delays:
            # The delay before each repair, drawn beside it.
            delay, repair = map(stream_sampler, rbd._delays[name])
            repair = None if delay is None else repair
        elif type(component) is NonRepairable:
            repair = stream_sampler(component.time_to_replace)
        if failure is None or repair is None:
            complete = False
            continue
        arrangement = rbd._standby.get(name)
        if arrangement is not None:
            # Each unit's lives and repairs, and the group's switches; on
            # a duty plan that changes over time, lives in operating time
            # (see _StandbyGroup).
            lives, switches = _standby_draw_counts(rbd, name, t_simulation)
            for unit in range(arrangement.units):
                add(path + (unit,), _streams.FAILURE, failure, lives)
                add(path + (unit,), _streams.REPAIR, repair, lives, delay)
            if 0.0 < arrangement.switching_probability < 1.0:
                add(path, _streams.SWITCH, _uniforms, switches)
            continue
        expected = _expected_draws(rbd, name, t_simulation)
        add(path, _streams.FAILURE, failure, expected["failure"])
        add(path, _streams.REPAIR, repair, expected["repair"], delay)
        if _draws_start(states.get(name)):
            add(path, _streams.START, _uniforms, 1.0)
            if states[name].start_probability < 1.0:
                add(path, _streams.CALLED, _uniforms, 1.0)
        if scheduled(component) is not None:
            pass  # every life from its FAILURE stream
        elif name in rbd._restoring:
            # A life after each repair or task, given its virtual age.
            add(path, _streams.AGED, _uniforms, expected["failure"])
        elif name in rbd._imperfect:
            # A life after each repair, given the unit's virtual age.
            add(path, _streams.AGED, _uniforms, expected["repair"])
        schedule = rbd._preventive.get(name)
        if schedule is not None and schedule.level is not None:
            # A level and a failure from it at each inspection (#271).
            add(path, _streams.LEVEL, _uniforms, 2.0 * expected["action"])
        inspection = rbd._inspection.get(name)
        if inspection is not None and inspection.partial:
            # Whether a test finds each failure: one for each failure
            # a test can miss.
            add(path, _streams.TEST, _uniforms, expected["failure"])
        duration = _duration_model(rbd, name)
        if duration is not None:
            sampler = stream_sampler(duration)
            if sampler is None:
                complete = False
            else:
                add(path, _streams.DURATION, sampler, expected["action"])
    for cause in _ccf_groups._shared_causes(rbd):
        # A shared common cause's strikes (#158), and at each the
        # uniform its failures' tests decide by.
        strikes = cause.rate * t_simulation + 1.0
        add(
            prefix + cause.struck,
            _streams.CAUSE,
            _exponential_sampler(cause.rate),
            strikes,
        )
        if cause.coins:
            add(
                prefix + cause.struck,
                _streams.CAUSE_TEST,
                _uniforms,
                strikes,
            )
        if any(
            _ccf_groups._known_up(rbd, member, states.get(member))
            for member in cause.struck
        ):
            # When it last struck before 0 (#106).
            add(prefix + cause.struck, _streams.CAUSE_START, _uniforms, 1.0)
    for place, model in _crews._delay_models(rbd).items():
        # The crews' delays, one a repair (see _CrewDelays).
        sampler = stream_sampler(model)
        if sampler is None:
            complete = False
            continue
        repairs = (
            _expected_draws(rbd, place[0], t_simulation)["repair"]
            if place
            else 1.0
        )
        add(prefix + place, _streams.CREW_DELAY, sampler, repairs)
    if (not prefix) if priced is None else priced:
        for node, node_costs in rbd.costs.items():
            expected = _expected_draws(rbd, node, t_simulation)
            for key, kind in _streams.COST_KINDS.items():
                cost = node_costs.get(key)
                if cost is None or isinstance(cost, float):
                    continue
                count = expected[
                    "action" if key in _ACTION_COST_KEYS else "repair"
                ]
                add(prefix + (node,), kind, _streams.cost_sampler(cost), count)
    return specs, complete


def _duration_model(rbd, node):
    """The model of ``node``'s maintenance or test time, or None."""
    schedule = rbd._preventive.get(node) or rbd._inspection.get(node)
    return None if schedule is None else schedule.duration


def _markov_draw_count(component, t_simulation: float) -> float:
    """Roughly how many moves a simulation draws for a Markov
    component: its long-run moves per unit time, over the window."""
    out = -np.diag(component._generator)
    return float(t_simulation * (component._steady @ out)) + 1.0


def _standby_draw_counts(
    rbd, node, t_simulation: float
) -> Tuple[float, float]:
    """Roughly how many lives (and repairs) a simulation draws for each
    unit of a standby group, and how many switches: its operating units
    fail at their rate and its spares at the dormant one (see
    ``_expected_draws``)."""
    arrangement = rbd._standby[node]
    life = _safe_mean(rbd.components[node].reliability)
    if not life > 0.0:
        return float("nan"), float("nan")
    if arrangement.rates is not None:
        # Every unit operates, at most at the fastest rate they share.
        active = arrangement.units * max(arrangement.rates)
    else:
        active = (
            arrangement.k
            + (arrangement.units - arrangement.k) * arrangement.dormancy_factor
        )
    failures = t_simulation * active / life
    return failures / arrangement.units + 1.0, failures + 1.0


def _expected_draws(rbd, node, t_simulation: float) -> Dict[str, float]:
    """Roughly how many times a simulation draws ``node``'s time to
    failure (``"failure"``: one per unit put into service), its repair
    time and per-failure costs (``"repair"``), and its maintenance or
    test time and their costs (``"action"``). NaN where it is not known.
    Only how the draws are computed depends on these (see
    ``_streams``), never what they are."""
    component = rbd.components[node]
    if node in rbd._standby and rbd._standby[node].key == "markov":
        failures = t_simulation * component.failure_frequency() + 1.0
        return {"failure": failures, "repair": failures, "action": 0.0}
    if node in rbd._standby:
        # Its units' failures, each a repair charged for.
        _, failures = _standby_draw_counts(rbd, node, t_simulation)
        return {"failure": failures, "repair": failures, "action": 0.0}
    life = repair = float("nan")
    if isinstance(component, NonRepairable):
        life = _safe_mean(component.reliability)
        repair = _safe_mean(component.time_to_replace)
    if life == np.inf:
        failures = 0.0
    elif life + repair > 0.0:
        failures = t_simulation / (life + repair)
    else:
        failures = float("nan")
    # A member renewed early at its group's stops (#108) has more lives
    # and actions than these: its streams then take more chunks, which
    # changes only how its draws are computed.
    lives, actions = failures + 1.0, 0.0
    schedule = rbd._preventive.get(node)
    inspection = rbd._inspection.get(node)
    if schedule is not None:
        actions = t_simulation / schedule.interval + 1.0
        if schedule.policy == "age":
            lives = t_simulation / np.fmin(life, schedule.interval) + 1.0
        else:
            lives = failures + actions
    elif inspection is not None:
        actions = t_simulation / inspection.interval + 1.0
    return {
        "failure": float(lives),
        "repair": failures + 1.0,
        "action": actions,
    }


def _stream_plan(
    rbd,
    t_simulation: float,
    entropy,
    antithetic: bool,
    states: Optional[dict] = None,
    prefix: tuple = (),
) -> Tuple[_streams.Plan, bool]:
    """A run's streams, and whether every draw comes from one; the
    components start from ``states``. ``prefix`` is the RBD's place in a
    system it is nested in, for a nested RBD simulated alone (see
    ``_nested_costs``): its streams are named as in the system."""
    specs, complete = _stream_specs(
        rbd, t_simulation, prefix, states=states, priced=True
    )
    return _streams.Plan(entropy, antithetic, specs), complete


def _streamed_components(
    rbd,
    run: _streams.Run,
    made: Optional[dict] = None,
    prefix: tuple = (),
) -> dict[Any, Any]:
    """What each component draws its events from in a run: a stand-in
    replaying its draws from its own streams, nested RBDs' components
    included, or the component itself when they cannot be streamed
    (see ``_stand_in``). The stand-ins are called at exactly the points
    the components would be.

    A component object used for several nodes has one simulation state,
    so it gets one stand-in (``made``, by object). Since each node has
    its own copy of a ``NonRepairable``, only a nested RBD object can be.
    """
    made = {} if made is None else made
    streamed: dict[Any, Any] = {}
    for name, component in rbd.components.items():
        if id(component) not in made:
            arrangement = rbd._standby.get(name)
            made[id(component)] = (
                _stand_in(
                    component,
                    run,
                    made,
                    prefix + (name,),
                    _duration_model(rbd, name),
                    rbd._imperfect.get(name),
                    rbd._restoring.get(name),
                )
                if arrangement is None
                else _standby_draws(
                    component, run, prefix + (name,), arrangement
                )
            )
            if name in rbd._upgrades:
                made[id(component)] = _upgraded(
                    rbd, name, run, prefix + (name,)
                )
            own = _ccf_groups._own_rate(rbd, name)
            if own is not None and made[id(component)] is component:
                # Not streamed: its own cause's life all the same.
                made[id(component)] = _own_draws(rbd, name, own)
        streamed[name] = made[id(component)]
    for cause in _ccf_groups._shared_causes(rbd):
        path = prefix + cause.struck
        streamed[cause] = _CauseDraws(
            cause.rate,
            run.stream(path, _streams.CAUSE),
            run.stream(path, _streams.CAUSE_TEST),
            run.stream(path, _streams.CAUSE_START),
        )
    streamed[_CrewDelays] = _crew_delays(rbd, run, prefix)
    return streamed


def _crew_delays(
    rbd, run: Optional[_streams.Run] = None, prefix: tuple = ()
) -> Optional[_CrewDelays]:
    """What the repair crews' delays are drawn from (see
    ``_CrewDelays``): the streams of a ``run``, or their models and
    numpy's global RNG; None with none."""
    draws = {
        place: (
            None
            if run is None
            else run.stream(prefix + place, _streams.CREW_DELAY)
        )
        or _ModelDraws(model)
        for place, model in _crews._delay_models(rbd).items()
    }
    if not draws:
        return None
    return _CrewDelays(
        {
            job: draws[_crews._job_place(job)]
            for job in _crews._crew_served(rbd)
            if _crews._job_place(job) in draws
        },
        rbd._crew_delay is not None and rbd._crew_delay.per == "call",
        draws.get(()),
    )


def _own_draws(rbd, node, own: float) -> "_StreamedComponent":
    """A common-cause group member's draws from numpy's global RNG: its
    own cause's life (at the rate ``own``), and its repair, maintenance
    and test times as it would draw them."""
    component = rbd.components[node]
    return _StreamedComponent(
        _ExponentialDraws(own),
        _ModelDraws(component.time_to_replace),
        model=_duration_model(rbd, node),
    )


def _keyed_charges(
    rbd, run: _streams.Run, sources: dict, prefix: tuple = ()
) -> Tuple[
    dict[Any, list[tuple[int, Any]]],
    dict[Any, Any],
    dict[Any, Any],
]:
    """For each costed node, its ``(category, charges)`` pairs: what is
    charged at each of its failures (the categories are positions in
    ``_CATEGORIES``); and, for each node with a preventive-maintenance
    or an inspection cost, what is charged at each preventive action or
    inspection. ``charges.draw()`` gives the next amount: a fixed cost,
    or the next draw from the cost's own stream (see ``_streams``).
    ``sources`` are what the components draw their events from (a
    restoring task that replaces is charged its ``replacement_cost``,
    see ``_RestorationCharge``)."""

    def charges(node, key: str):
        cost = rbd.costs[node][key]
        if isinstance(cost, float):
            return _Fixed(cost)
        return run.stream(prefix + (node,), _streams.COST_KINDS[key])

    failures = {
        node: [
            (
                _CATEGORIES.index(key.removesuffix("_cost")),
                charges(node, key),
            )
            for key in rbd.PER_FAILURE_COST_KEYS
            if key in node_costs
        ]
        for node, node_costs in rbd.costs.items()
    }
    preventive = {
        node: charges(node, "preventive_cost")
        for node, node_costs in rbd.costs.items()
        if "preventive_cost" in node_costs
    }
    replace = _CATEGORIES.index("replace")
    for node, schedule in rbd._preventive.items():
        if schedule.policy == "calendar":
            preventive[node] = _CalendarCharge(
                rbd,
                node,
                next(
                    (
                        c
                        for category, c in failures[node]
                        if category == replace
                    ),
                    None,
                ),
            )
    for node in rbd._restoring:
        if "replacement_cost" in rbd.costs.get(node, {}):
            preventive[node] = _RestorationCharge(
                sources[node],
                preventive.get(node),
                charges(node, "replacement_cost"),
            )
    inspection = {
        node: charges(node, "inspection_cost")
        for node, node_costs in rbd.costs.items()
        if "inspection_cost" in node_costs
    }
    return failures, preventive, inspection


class _RestorationCharge:
    """What a component whose preventive task restores it partly is
    charged at a task (see ``_ImperfectComponent``): the task's ``cost``
    (``restore``), or at the ``replace_every``-th, which replaces it, its
    ``replacement_cost`` (``replace``); None charges nothing. Asked
    before the task changes the unit."""

    __slots__ = ("source", "restore", "replace")

    def __init__(self, source, restore, replace):
        self.source, self.restore, self.replace = source, restore, replace

    def draw(self) -> float:
        charges = self.replace if self.source.task_replaces else self.restore
        return 0.0 if charges is None else charges.draw()


class _CalendarCharge:
    """What a component on a calendar policy is charged at a planned
    replacement: the price of the opportunity it falls at, kept when it
    was scheduled (``_renewal``); renewed early at a stop of its
    maintenance group (#349), the calendar's price for a planned
    replacement then (``_stop``), or where the calendar allows none
    (``inf``), its own ``replace_cost`` (``replace``, as a failure's
    replacement is charged; nothing without one)."""

    __slots__ = ("rbd", "node", "replace")

    def __init__(self, rbd, node, replace):
        self.rbd, self.node, self.replace = rbd, node, replace

    def draw(self) -> float:
        price = self.rbd._run_state._calendar_price.get(self.node, 0.0)
        if math.isinf(price):
            return 0.0 if self.replace is None else self.replace.draw()
        return price


def _context(
    rbd,
    t_simulation: float,
    working_nodes,
    broken_nodes,
    method: str,
    capacity: Optional[_CapacityRecorder],
    entropy,
    antithetic: bool,
    states: Optional[dict] = None,
    history: bool = False,
    prefix: tuple = (),
) -> "_Context":
    """Everything a run's simulations share: the streams, what each
    component draws from, the charges, the structure function, and the
    components' ``states`` at the start (checked, as
    ``_simulation_states`` gives them; None for new). With
    ``history``, each simulation records its histories (see
    ``_replicate``). ``prefix`` is the RBD's place in a system it is
    nested in (see ``_stream_plan``)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    states = {} if states is None else states
    members = {m for group in rbd.ccf_groups for m in group.members}
    plan, complete = _stream_plan(
        rbd, t_simulation, entropy, antithetic, states, prefix
    )
    run = _streams.Run(plan, reseed=not complete)
    has_costs = rbd.has_costs
    nodes = list(rbd.components)
    sources = _streamed_components(rbd, run, prefix=prefix)
    return _Context(
        t_simulation=t_simulation,
        working=set(working_nodes),
        broken=set(broken_nodes),
        method=method,
        capacity=capacity,
        run=run,
        sources=sources,
        charges=(
            _keyed_charges(rbd, run, sources, prefix)
            if has_costs
            else ({}, {}, {})
        ),
        downtime_cost_rates={
            node: c["downtime_cost"]
            for node, c in rbd.costs.items()
            if "downtime_cost" in c
        },
        has_costs=has_costs,
        position={node: i for i, node in enumerate(nodes)},
        # Components with no maintenance or inspection that are not
        # nested RBDs: their next event is simply their next draw (but
        # for a common-cause group's member that keeps a virtual age,
        # told when its life starts, see _ImperfectComponent.struck).
        plain={
            node
            for node, component in rbd.components.items()
            if node not in rbd._preventive
            and node not in rbd._inspection
            and node not in rbd._standby
            and not isinstance(component, RepairableRBD)
            and scheduled(component) is None
            and not (node in rbd._imperfect and node in members)
        },
        works=rbd._decomposition().structure_function(method),
        states=states,
        prefix=prefix,
        initial_up=bool(
            rbd.is_system_working(
                {c: c not in broken_nodes for c in rbd.components}, method
            )
        ),
        history=history,
    )


def initialize_event_queue(
    rbd,
    t_simulation,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    sources: Optional[dict],
    state,
    shelf=None,
):
    """See ``RepairableRBD.initialize_event_queue`` (``shelf``: a nested
    RBD's, of its parent, see ``_shelves.inner``)."""
    from repyability.rbd import _shutdowns

    _shutdowns.require_none(rbd, _shutdowns.STEPPING)
    if sources is None:
        _crews.require_stepped(rbd)
    working_nodes = set() if working_nodes is None else set(working_nodes)
    broken_nodes = set() if broken_nodes is None else set(broken_nodes)
    states = _curves._simulation_states(
        rbd, state, working_nodes | broken_nodes
    )
    _ccf_groups._require_free_members(rbd, working_nodes, broken_nodes)
    _ccf_groups._require_groups_simulated(rbd, states)
    states = _starts.drawn(states, lambda _: float(np.random.random()))
    _start_queue(
        rbd,
        t_simulation,
        working_nodes,
        broken_nodes,
        method,
        sources,
        states,
        shelf=shelf,
    )


def _start_queue(
    rbd,
    t_simulation,
    working_nodes: set,
    broken_nodes: set,
    method: str,
    sources: Optional[dict],
    states: dict,
    follow: bool = False,
    works: Optional[Callable] = None,
    shelf=None,
) -> None:
    """``initialize_event_queue``, with ``states`` checked (see
    ``_simulation_states``) and drawn, where a component may fail to start
    (``_starts.drawn``). With ``follow``, a diagram that can take
    planned outages follows its unplanned downtime (see ``_unplanned``):
    the system's, given its structure function ``works``, or a nested
    RBD's (no ``works``), for its parent."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    rbd._run_state = _Run()
    # The shelves of spares the components draw on, full (see _shelves),
    # before the first events, which note when a task's unit fails; a nested
    # RBD's are its parent's.
    rbd._run_state._shelf = (
        _shelves.start(_shelves.of(rbd)) if shelf is None else shelf
    )
    # What the components draw their events from: themselves (an
    # imperfectly repaired one through a stand-in keeping its virtual
    # age, and one started from a state through one whose next draw can
    # be set; kept for next_event), or stand-ins drawing from their own
    # streams (see _streamed_components), which the caller passes to
    # next_event too.
    if sources is None:
        sources = rbd._run_state._step_sources = _own_sources(rbd, states)
    # The window's end, which the first events already look to (see
    # _replaced_at).
    rbd._run_state.t_simulation = t_simulation
    # Each calendar a state shifts: by node, its since_scheduled, the
    # time since its last scheduled replacement or test (see _due).
    rbd._run_state._phases = {
        node: start.since_scheduled
        for node, start in states.items()
        if isinstance(start, NodeState)
        and (
            start.since_scheduled
            or (
                # On a calendar from 0, not at its offset.
                start.since_scheduled is not None
                and node in rbd._inspection
                and rbd._inspection[node].offset
            )
        )
    }
    # The planned replacements a state has moved: by node, when they are due.
    rbd._run_state._moved = {
        node: tuple(moved_dates(rbd._preventive[node], start).tolist())
        for node, start in states.items()
        if isinstance(start, NodeState) and start.due_in is not None
    }

    # Keep record of component status', initially they're all working
    component_status: dict[Any, bool] = {
        component: True for component in rbd.components.keys()
    }

    for component in broken_nodes:
        component_status[component] = False

    # The queue supplies failure/repair events in chronological order
    event_queue = _EventQueue(rbd.components)
    # When each working node with hidden failures is due to fail (None
    # once it has failed).
    rbd._run_state._pending_failure = {}
    # When each working node replaced on condition is due to fail, and
    # to be replaced (see _replaced_at).
    rbd._run_state._in_service = {}
    # Each working node replaced on condition by its measured level
    # (#271): when its level was last known, and the level then.
    rbd._run_state._levels = {}
    rbd._run_state._calendar_price = {}
    # Opportunistic maintenance (#108): when each member that can be
    # renewed early was put into service as new, and its pending event;
    # the pending events early renewals have cancelled, and the early
    # renewals queued, by identity, and their members (see _stop).
    rbd._run_state._renewed_at = {}
    rbd._run_state._pending_event = {}
    rbd._run_state._cancelled = {}
    rbd._run_state._early = {}
    rbd._run_state._renewing = set()
    # Common-cause groups (#158): each member's next event, which a
    # shared cause that strikes it first supersedes, and the uniform a
    # strike has decided its tests by (see _strike).
    rbd._run_state._ccf_members = frozenset(
        m for group in rbd.ccf_groups for m in group.members
    )
    rbd._run_state._ccf_pending = {}
    rbd._run_state._ccf_coins = {}
    rbd._run_state._ccf_struck = _past_strikes(rbd, states, sources)
    # The repair crews, when a job may have to wait for one, or for a
    # crew's delay or hours (otherwise each starts as it falls due).
    crews = rbd._run_state._crews = (
        _Crews(
            rbd.repair_crews,
            _crews._crew_served(rbd),
            rbd._priority,
            _crews._call_when(rbd),
            (
                sources[_CrewDelays]
                if _CrewDelays in sources
                else _crew_delays(rbd)
            ),
            None if rbd._crew_hours is None else _Hours(*rbd._crew_hours),
            event_queue,
            t_simulation,
        )
        if _crews._crews_limited(rbd)
        else None
    )
    # Following the unplanned downtime: which components start failed
    # (those held broken, or in a repair), and the nested RBDs, whose
    # changes to their first are taken once it is followed.
    follow = follow and _unplanned.takes_planned_outages(rbd)
    failed_at_start: dict = {node: True for node in broken_nodes}
    nested_starts: list = []
    # The first failures of the components whose lives depend on others,
    # queued below, once every component's state is known.
    ties = rbd._ties
    tied = set() if ties is None else {ties.nodes[i] for i in ties.tied}
    lives: List[Event] = []

    # For each component add in the initial failure
    for component_id in rbd.components.keys():
        component = rbd.components[component_id]
        if component_id in working_nodes:
            continue
        elif component_id in broken_nodes:
            continue
        elif component_id in rbd._standby:
            continue  # started below, once the queue and crews exist
        source = sources[component_id]
        start = states.get(component_id)
        first: Optional[Event]
        if isinstance(component, RepairableRBD):
            nested_shelf = _shelves.inner(rbd._run_state._shelf, component_id)
            if isinstance(source, _StreamedRBD):
                source.initialize_event_queue(
                    t_simulation, start, nested_shelf
                )
            else:
                initialize_event_queue(
                    source,
                    t_simulation,
                    None,
                    None,
                    method,
                    None,
                    start,
                    nested_shelf,
                )
            component_status[component_id] = source.system_state
            if follow:
                failed_at_start[component_id] = source.unplanned_down
            first = _nested_follow_up(component_id, source, 0.0)
            if follow:
                nested_starts.append(component_id)
        elif start is not None and not start.new:
            up, first = _started(rbd, component_id, source, start)
            component_status[component_id] = up
            if (
                not start.alive
                and crews is not None
                and component_id in crews.served
            ):
                # A repair or maintenance going on at the start holds a
                # crew (_simulation_states has checked that there are
                # enough); one just beginning has the crews' delay and
                # hours ahead of it.
                if first.preventive or component_id not in rbd._delays:
                    first = crews.request(component_id, 0.0, first)
                else:
                    # It asks for a crew once its own delay is over.
                    asks = crews.asks_at(component_id, source.delay(), first)
                    if asks.time < t_simulation:
                        event_queue.put(asks)
                    first = None
            if not up:
                # In a repair, or failed unseen; or in maintenance.
                failed_at_start[component_id] = not start.maintenance
        elif component_id in rbd._preventive:
            # Put into service as new at 0: it fails, or is maintained.
            source.reset()
            first = _renewal(
                rbd, component_id, 0.0, source, rbd._preventive[component_id]
            )
        elif component_id in rbd._inspection:
            # Put into service as new at 0: it fails, or is inspected.
            source.reset()
            first = _inspected_renewal(
                rbd, component_id, 0.0, source, rbd._inspection[component_id]
            )
        else:
            source.reset()
            _clock(source, 0.0)
            t_event, event = source.next_event()
            first = Event(t_event, component_id, event)

        if component_id in tied and first is not None and not first.status:
            lives.append(first)
            continue
        # Only consider it if it occurs within the simulation window
        if first is not None and first.time < t_simulation:
            event_queue.put(first)
        if component_id in rbd._run_state._ccf_members:
            rbd._run_state._ccf_pending[component_id] = first
    for cause in _ccf_groups._shared_causes(rbd):
        first = Event(sources[cause].gap(), cause, False)
        if first.time < t_simulation:
            event_queue.put(first)
    # Shutdowns (see _shutdowns): the nodes they hold off line now, and
    # each node a shut may stand still with its pending event.
    rbd._run_state._held = set()
    rbd._run_state._paused_pending = {}
    if rbd._shutdowns:
        for event in _shut_events(
            rbd, t_simulation, working_nodes | broken_nodes
        ):
            event_queue.put(event)
            if not event.status:
                for node in event.component.paused:
                    rbd._run_state._paused_pending.setdefault(node, None)
        for item in event_queue._heap:
            event = item[-1]
            if event.component in rbd._run_state._paused_pending:
                rbd._run_state._paused_pending[event.component] = event
    rbd._run_state._event_queue = event_queue
    # Each standby group's units, which queue the group's first event.
    rbd._run_state._groups = {
        node: (
            _MarkovUnit(
                rbd,
                node,
                rbd.components[node],
                sources[node],
                t_simulation,
                states.get(node),
            )
            if arrangement.key == "markov"
            else _StandbyGroup(
                rbd, node, arrangement, sources[node], t_simulation
            )
        )
        for node, arrangement in rbd._standby.items()
        if node not in working_nodes and node not in broken_nodes
    }
    for node, group in rbd._run_state._groups.items():
        if not group.up:
            # A Markov component that starts in a failed state.
            component_status[node] = False
            failed_at_start[node] = True
    if ties is not None:
        run = rbd._run_state
        run._tied = _TiedLives(ties, component_status, run)
        for first in lives:
            start = states.get(first.component)
            used = float(getattr(start, "age", 0.0) or 0.0)
            failure = run._tied.started(first, 0.0, used)
            if failure is not None and failure.time < t_simulation:
                event_queue.put(failure)
    rbd._run_state.last_change_planned = False
    # The initial system state must reflect any forced-broken components
    # (e.g. a broken component in series starts the system down), and
    # any component that starts down, rather than assuming everything is
    # up.
    rbd._run_state.system_state = rbd.is_system_working(
        component_status, method
    )
    rbd._run_state.component_status = component_status
    if follow:
        top = works is not None
        if works is None:

            def works(status) -> bool:
                return rbd.is_system_working(status, method)

        sound = rbd._run_state._sound = _unplanned._Sound(
            {
                node: not failed_at_start.get(node, not component_status[node])
                for node in rbd.components
            },
            works,
            top,
            rbd._run_state.system_state,
        )
        for node in nested_starts:
            sound.take(node, sources[node])


def _looked_from(rbd, node, start: NodeState) -> Optional[float]:
    """From when the next scheduled action of ``node``, up at 0 in state
    ``start``, is looked for where one is due at 0 and not done yet: before
    0, so that it is the first found. None where none is due then."""
    schedule = rbd._preventive.get(node) or rbd._inspection.get(node)
    if schedule is None:
        return None
    if start.due_in is None:
        due = start.since_scheduled == schedule.interval
    else:
        due = rbd._run_state._moved[node][0] == 0.0
    return -0.5 * schedule.interval if due else None


def _started(rbd, node, source, start: NodeState) -> Tuple[bool, Event]:
    """Whether component ``node`` is up at 0, started from ``start``
    (not new), and its first event.

    One uniform, from the component's own stream (see
    ``_streamed_components``), draws what is left of its repair or
    maintenance given how long it has taken so far, or of its life
    given its age (``_aged_life``: ``S(a + x) / S(a)`` is the chance
    of more than ``x`` left). Up at age 0 it is new, and draws its life
    as a new unit does. Its calendar is shifted by the state's
    ``since_scheduled`` (see ``_due``), what is due at 0 itself being the
    first (``_looked_from``); under age replacement, its
    replacement is due when it reaches the age, at once if it has. A
    unit with hidden failures is known to have been up only at its last
    test (or when put into service, if since): its life left is drawn
    from then, and if it has run out it failed unseen, and the next test
    finds it, or an upgrade before that replaces it. After
    the first, its units are new, as from new.
    """
    component = rbd.components[node]
    schedule = rbd._preventive.get(node)
    inspection = rbd._inspection.get(node)
    source.reset()
    virtual = start.virtual_age or 0.0
    if virtual:
        # Repaired imperfectly (#269): at its virtual age at its last
        # repair (or once its repair going on is over).
        source.age = virtual
    if not start.alive:
        # Down: up again, as new, once its repair or maintenance is
        # done.
        if _crews._delays_crews(rbd, node) and not start.maintenance:
            # Just begun (``_crews.check_state``): its delay is apart from
            # the work, which waits for a crew.
            return False, Event(source.repair_begun(), node, True)
        model = (
            schedule.duration  # type: ignore[union-attr]
            if start.maintenance
            else component.time_to_replace
        )
        left = _aged_life(model, start.down_for, source.start_uniform())
        if inspection is not None:
            rbd._run_state._pending_failure[node] = None
        return False, Event(left, node, True, start.maintenance)
    before = _looked_from(rbd, node, start)
    if start.own_life:
        # A life of its own (a measured level, or its own model; see
        # _overrides), its age the operating time an age replacement
        # counts. Its replacements are the node's own.
        life = _overrides.life_left(
            node, component, start, source.start_uniform()
        )
        source.life_drawn(start.age + life, start.age + life)
        if schedule is None:
            return True, Event(life, node, False)
        return True, _renewal(
            rbd,
            node,
            0.0,
            source,
            schedule,
            life=life,
            start=-start.age,
            level=start.level,
            before=before,
        )
    if not start.age and not virtual:
        # New at 0, on a calendar at its phase.
        if schedule is not None:
            return True, _renewal(
                rbd, node, 0.0, source, schedule, before=before
            )
        if inspection is not None:
            return True, _inspected_renewal(
                rbd, node, 0.0, source, inspection, before
            )
        _clock(source, 0.0)
        delay, status = source.next_event()
        return True, Event(delay, node, status)
    since = 0.0
    if inspection is not None:
        # Last known up at its last test, or when put into service.
        since = min(start.age, start.since_scheduled or 0.0)
    own = _ccf_groups._own_rate(rbd, node)
    timed = scheduled(component)
    if own is not None:
        # A common-cause group's member (#106): its own cause's life from
        # when it was last known up, and a shared cause that has struck
        # it since (see _past_strikes).
        u = source.start_uniform()
        exposure = 0.0 - math.log(u) if u > 0.0 else math.inf
        life = (exposure / own if own > 0.0 else math.inf) - since
        struck = rbd._run_state._ccf_struck.get(node)
        if struck is not None:
            life = min(life, struck)
    elif timed is not None:
        # On a covariate schedule, from 0 (_check_state has refused one
        # whose life would start before it).
        life = timed.life_left(
            0.0, virtual + start.age, source.start_uniform()
        )
    else:
        life = (
            _known_life(
                component.reliability,
                virtual + start.age - since,
                source.start_uniform(),
            )
            - since
        )
        # A member of a Shocks group, of a life of its own: a shock that
        # has failed it since it was last known up (see _past_strikes).
        struck = rbd._run_state._ccf_struck.get(node)
        if struck is not None:
            life = min(life, struck)
    # Its operating time to the failure drawn, which its virtual age
    # counts (on a duty plan that changes, not the time itself).
    drawn = life if timed is None else timed.operated_for(0.0, life)
    source.life_drawn(start.age + drawn, start.age + life)
    if isinstance(source, _ImperfectComponent):
        # Its life counted from 0, after its age (see struck).
        source.life_from, source._x0 = 0.0, start.age
    if inspection is not None:
        if life < 0.0:
            # Failed, unseen, since it was last known up: replaced at an
            # upgrade if that comes before the test that finds it.
            rbd._run_state._pending_failure[node] = None
            found = _finds(rbd, node, inspection, life)
            swap = _swapped_at(inspection, source, 0.0)
            if swap <= found:
                return False, Event(swap, node, True, True)
            return False, Event(found, node, False, inspection=True)
        rbd._run_state._pending_failure[node] = life
        return True, _inspected_next(
            rbd, node, before or 0.0, inspection, source
        )
    if schedule is None:
        return True, Event(life, node, False)
    return True, _renewal(
        rbd,
        node,
        0.0,
        source,
        schedule,
        life=life,
        start=-start.age,
        before=before,
    )


def _past_strikes(rbd, states: dict, sources: dict) -> dict:
    """Each common-cause group's member started from a state that a
    shared cause has struck since it was last known up (#106, see
    ``_ccf_groups._known_up``), and when (a time before 0). A cause
    strikes as a Poisson process, so the time back to its last strike
    before 0 is exponential at its rate: one uniform (its
    ``CAUSE_START`` stream's) draws it, and the cause has struck each
    member it names last known up longer ago than that. Which of its
    strikes it was does not matter: the member's next test finds it."""
    out: dict = {}
    if not rbd.ccf_groups or not states:
        return out
    for cause in _ccf_groups._shared_causes(rbd):
        known = {
            member: _ccf_groups._known_up(rbd, member, states.get(member))
            for member in cause.struck
        }
        if not any(known.values()):
            continue
        u = sources[cause].start_uniform()
        back = (0.0 - math.log(u) if u > 0.0 else math.inf) / cause.rate
        for member, since in known.items():
            if since > back:
                out[member] = min(out.get(member, 0.0), -back)
    return out


def _due(rbd, node, schedule, t: float) -> float:
    """The next scheduled action of ``schedule`` (a ``_Preventive`` or
    ``_Inspection``) after ``t``, on ``node``'s calendar: shifted, from
    a state, by its phase, so that the last action fell that long
    before 0. Those that a state has moved (``due_in``) come when it
    says: under age replacement, that of the unit at 0, the first asked
    for."""
    moved = rbd._run_state._moved
    if moved and node in moved:
        dues = moved.pop(node) if schedule.policy == "age" else moved[node]
        for due in dues:
            if t * WITHIN < due:
                return due
    phase = (
        rbd._run_state._phases.get(node) if rbd._run_state._phases else None
    )
    if phase is None:
        return schedule.due(t)
    if isinstance(schedule, _Inspection):
        # The phase places the calendar: no offset.
        schedule = schedule.without_offset()
    clock = schedule.clock
    if clock is None:
        return due_on(schedule, t, phase)
    # On a duty plan that changes, the phase is in operating time too.
    plain = schedule._replace(clock=None)
    return clock.next_due(lambda at: due_on(plain, at, phase), t)


def _finds(rbd, node, inspection: _Inspection, t: float) -> float:
    """The test that finds a failure at ``t``, on ``node``'s calendar
    (see ``_due``): the first at or after it, and not before 0."""
    phase = (
        rbd._run_state._phases.get(node) if rbd._run_state._phases else None
    )
    if phase is None:
        return inspection.finds(t)
    inspection = inspection.without_offset()
    clock = inspection.clock
    if clock is not None:
        # In operating time on a plan that changes: the phase is too.
        plain = inspection._replace(clock=None)
        at = float(clock.operating(t))
        found = max(plain.finds(at + phase) - phase, at)
        when = clock.inverse(found)
        if when * WITHIN >= t:
            return max(when, t)
        return clock.inverse(found + plain.interval)
    return max(inspection.finds(t + phase) - phase, t)


def _follow_up(rbd, event: Event, source) -> Event:
    """The next event of ``event``'s component, drawn from ``source``.

    A component's ``next_event()`` gives the time *to* its next event,
    measured from ``event``. A nested RBD's gives the time *of* its next
    state change: its simulation runs on the same clock, from 0.
    """
    from repyability.rbd.repairable_rbd import RepairableRBD

    node = event.component
    schedule = rbd._preventive.get(node)
    if schedule is not None:
        return _maintained_follow_up(rbd, event, source, schedule)
    inspection = rbd._inspection.get(node)
    if inspection is not None:
        return _inspected_follow_up(rbd, event, source, inspection)
    if isinstance(rbd.components[node], RepairableRBD):
        return _nested_follow_up(node, source, event.time)
    _clock(source, event.time)
    t, status = source.next_event()
    return Event(event.time + t, node, status)


def _nested_follow_up(node, source, now: float) -> Event:
    """The next event of nested RBD ``node``, from ``now``: its next change
    of state; or, in step with its parent, the next event inside it, where
    that comes first (a ``_Step``)."""
    run = getattr(source, "_rbd", source)._run_state
    was = run.system_state
    t, status = source.next_event()
    # (Another's event may have put this one's a rounding later, past what is
    # left of its own instant: see _EventQueue.)
    t = max(t, now)
    if status == was and t < run.t_simulation:
        return _Step(t, node, True)
    return Event(t, node, status, _planned(source, status))


def _tie(rbd, event: Event) -> None:
    """``event`` has changed its component's state, stepping event by
    event: queue the failures it brings of the lives that depend on it
    (see ``_TiedLives.taken``)."""
    tied = rbd._run_state._tied
    if tied is not None and event.component in tied.watched:
        for failure in tied.taken(event):
            rbd._run_state._event_queue.put(failure)


def _strike(rbd, event: Event, sources: dict) -> List[Event]:
    """A shared common cause strikes (#158, see ``_Cause``): each member
    it names that is up fails now, its own next event superseded (a
    member down stays down; one that keeps a virtual age is told, see
    ``_ImperfectComponent.struck``), and with tests that can miss a
    failure, one uniform decides for all its failures. Returns the events
    to queue: the members' failures, and the cause's next strike."""
    cause: Any = event.component
    source = sources[cause]
    t = event.time
    status = rbd._run_state.component_status
    out: List[Event] = []
    coin = source.coin() if cause.coins else None
    for member in cause.struck:
        if not status[member]:
            continue
        pending = rbd._run_state._ccf_pending.pop(member, None)
        if pending is not None and pending.time < rbd._run_state.t_simulation:
            rbd._run_state._cancelled[id(pending)] = pending
        # A maintenance group's stop, or a shutdown, has no early renewal
        # of it to cancel while it is down (see _stop).
        rbd._run_state._pending_event.pop(member, None)
        member_source = sources[member]
        if isinstance(member_source, _ImperfectComponent):
            member_source.struck(t)
        if coin is not None:
            rbd._run_state._ccf_coins[member] = coin
        out.append(Event(t, member, False))
    later = Event(t + source.gap(), cause, False)
    if later.time < rbd._run_state.t_simulation:
        out.append(later)
    return out


def _crew_follow_up(
    rbd, event: Event, next_event: Event, source=None, ready: float = 0.0
) -> Optional[Event]:
    """``next_event`` as the repair crews allow (see ``_Crews``): a job
    that falls due when ``event`` takes a component down waits for a
    crew (None while it does), and a crew that finishes one at
    ``event`` starts the next waiting job, whose end is queued here. A
    repair falls due only once its spare is in (``ready``) and the delay of
    its own that its ``source`` has drawn is over (without a source, it is
    over by ``event``). A hidden failure that no test will find before its
    unit is replaced at an upgrade (or ever, see ``_inspected_follow_up``)
    is no job: nobody works on it, and the replacement takes no time."""
    crews, node = rbd._run_state._crews, event.component
    if crews is None or node not in crews.served:
        return next_event
    if event.status:
        if node in crews.holding:
            started = crews.release(node, event.time)
            if started is not None:
                _crew_started(rbd, started)
        return next_event
    if next_event.preventive and not event.preventive:
        return next_event  # replaced at an upgrade, with no crew
    shelf = rbd._run_state._shelf
    testing = shelf is not None and node in shelf.testing
    if testing and next_event.time <= event.time:
        # Tested in no time, by no crew.
        return _test_over(rbd, next_event, source)
    if next_event.status or testing:
        due = max(event.time, ready)
        if (
            source is not None
            and node in rbd._delays
            and not (event.preventive or testing)
        ):
            due += source.delay()
        if due > event.time:
            if due < rbd._run_state.t_simulation:
                rbd._run_state._event_queue.put(
                    crews.asks_at(node, due, next_event)
                )
            return None
        ends = crews.request(node, event.time, next_event)
        if ends is None and crews.call_when:
            # The job waits: the call-out crew may come for the first
            # waiting job (this one, perhaps, which then never waited).
            started = crews.call(event.time)
            if started is not None and started[0] == node:
                return _started_late(rbd, *started)
            if started is not None:
                _crew_started(rbd, started)
        return ends
    return next_event


def _test_over(rbd, event: Event, source) -> Optional[Event]:
    """The test of a failed unit whose spare was not to be in by the end of
    it is over at ``event`` (see ``_shelves``): its repair, by the crew that
    tested it if the spare has come by now; otherwise the crew leaves, and
    the repair asks for one once the spare is in."""
    run, node, t = rbd._run_state, event.component, event.time
    ready, repair = run._shelf.testing.pop(node)
    if node in run._crews.holding:
        if ready <= t:
            return Event(t + repair, node, True)
        started = run._crews.release(node, t)
        if started is not None:
            _crew_started(rbd, started)
    return _crew_follow_up(
        rbd,
        Event(t, node, False),
        Event(max(t, ready) + repair, node, True),
        source,
        ready,
    )


def _asks_for_crew(rbd, event: Event) -> None:
    """The job that fell due only at ``event`` (an ``_Asks``'s) asks for a
    repair crew: its end is queued if one is free."""
    run = rbd._run_state
    asks = event.component
    assert isinstance(asks, _Asks)
    node = asks.node
    ends = _crew_follow_up(
        rbd, Event(event.time, node, False), run._crews.later.pop(node)
    )
    if ends is not None and ends.time < run.t_simulation:
        run._event_queue.put(ends)
    if node in run._ccf_members:
        run._ccf_pending[node] = ends


def _crew_started(rbd, started: Tuple[Any, float, Event]) -> None:
    """A crew has started a waiting job, ``started`` as
    ``_Crews.release`` gives it: queue the end of a component's, or
    tell its standby group of a unit's."""
    key, _, ends = started
    if isinstance(key, _Unit):
        rbd._run_state._groups[key.node].crew_started(key.unit, ends.time)
        return
    ends = _started_late(rbd, *started)
    if ends.time < rbd._run_state.t_simulation:
        rbd._run_state._event_queue.put(ends)


def _started_late(rbd, node, late: float, ends: Event) -> Event:
    """A job of ``node`` that waited for a crew and so ends ``late``, with
    ``ends``: a component off-line for a test does not age while it waits,
    so its hidden failure is ``late`` too."""
    pending = rbd._run_state._pending_failure.get(node)
    if pending is not None:
        rbd._run_state._pending_failure[node] = pending + late
    return ends


def _maintained_follow_up(
    rbd, event: Event, source, schedule: _Preventive
) -> Event:
    """The next event of a component under preventive maintenance."""
    node, t = event.component, event.time
    if event.inspection:
        # Inspected, and kept (replacement on condition): its failure is
        # still ahead of it.
        return _condition_next(rbd, node, t, schedule, source)
    if event.preventive:
        if node in rbd._restoring:
            # Restored partly, or replaced, as the task starts (an instant
            # one, or one taking the unit down): the failure drawn for it
            # never happens, and its next life is drawn given its new
            # virtual age, from the end of the task.
            if schedule.duration is None or not event.status:
                source.maintained(t)
        else:
            # Replaced: the new unit has its own life ahead of it (the
            # failure drawn for the old one never happens).
            source.reset()
        if not event.status:
            # Down for maintenance: back, as new, once it is done.
            if schedule.shuts is not None:
                # At several shutdowns: the length of the one starting now.
                fixed = schedule.duration_at(t)
                return Event(t + float(fixed.params[0]), node, True, True)
            if isinstance(source, _StreamedComponent):
                duration = source.maintenance_time()
            else:
                duration = schedule.duration.random(1).item()
            return Event(t + duration, node, True, True)
    elif not event.status:
        # Failed: back, as new, once it is repaired.
        repair, status = source.next_event()
        return Event(t + repair, node, status)
    # Working, as new, from t.
    return _renewal(rbd, node, t, source, schedule)


def _renewal(
    rbd,
    node,
    t: float,
    source,
    schedule: _Preventive,
    life: Optional[float] = None,
    start: Optional[float] = None,
    level: Optional[float] = None,
    before: Optional[float] = None,
) -> Event:
    """The first event of a unit put into service as new at ``t``: its
    failure, or its preventive replacement if that is due first (a
    failure at the same time comes first); replaced on condition, its
    failure or its first inspection (see ``_condition_next``). Started
    from a state (see ``_started``), the unit was put into service at
    ``start``, before ``t``, and has ``life`` left; replaced on
    condition by its level, it is at ``level`` at ``t`` (measured), from
    which ``life`` was drawn. Its next scheduled action is the first after
    ``t``, or after ``before`` where one is due at ``t`` itself (see
    ``_looked_from``)."""
    if life is None:
        _clock(source, t)
        life, _ = source.next_event()
    restoring = node in rbd._restoring
    if restoring:
        # Its sojourn starts now (or, from a state, at start), from the
        # virtual age it keeps.
        source.since = t if start is None else start
    if schedule.policy == "condition":
        failure = t + life
        if schedule.level is not None:
            # As new: at the process's starting level, its failure
            # drawn from there (or at its measured level, from a
            # state); each inspection decides (#271).
            if level is None:
                level = float(rbd.components[node].reliability.y0)
            rbd._run_state._levels[node] = (t, level)
            rbd._run_state._in_service[node] = (failure, math.inf)
            return _condition_next(rbd, node, t, schedule, source)
        renewed = t if start is None else start
        if (
            start is None
            and schedule.older_than is not None
            and node in rbd._imperfect
        ):
            # At a shutdown, by its age since it was put in as new, which
            # its repairs do not start again.
            renewed = source.renewed_before(t, schedule.age_clock is not None)
        if restoring:
            # At virtual age v at the start of its sojourn, the unit is as
            # one renewed v before (it ages as such until its next action;
            # in operating time on a plan that changes).
            plan = _duty.planned_life(rbd, node)
            renewed = (
                renewed - source.age
                if plan is None
                else plan.back_by(renewed, source.age)
            )
        after = t if before is None else before
        rbd._run_state._in_service[node] = (
            failure,
            _replaced_at(rbd, node, renewed, failure, schedule, after),
        )
        return _condition_next(rbd, node, after, schedule, source)
    by_clock = start
    if start is None:
        # Back from an imperfect repair, the unit is as old as its
        # operating time since it was renewed or last maintained, which
        # age replacement counts, in the time its task is counted in; and a
        # shutdown that renews it early, on the diagram's clock.
        start = by_clock = t
        if _keeps_virtual_age(rbd, node):
            start = source.renewed_before(t, schedule.clock is not None)
            by_clock = source.renewed_before(t, False)
    if schedule.policy == "calendar":
        # On the calendar policy's thresholds, from when the unit was put
        # in; charged its opportunity's price when it falls.
        due, price, _ = schedule.calendar._next_planned(start, t)
        rbd._run_state._calendar_price[node] = price
    else:
        after = start if schedule.policy == "age" else t
        if before is not None:
            after = min(after, before)
        due = _due(rbd, node, schedule, after)
    if due < t:
        due = t  # past its age at the start: replaced at once
    crews = rbd._run_state._crews
    if crews is not None and schedule.duration is not None:
        # A task that takes time is a crew's: due off shift, it is put off
        # to the start of the next, the unit working on until then.
        due = crews.on_from(due)
    if t + life <= due * WITHIN:
        event = Event(t + life, node, False)
    else:
        # Maintenance that takes time is a planned outage; in zero time
        # the unit is renewed in place, and stays up.
        event = Event(due, node, schedule.duration_at(due) is None, True)
    shelf = rbd._run_state._shelf
    if shelf is not None and node in shelf.of:
        # When it fails, should its task be put off for a spare.
        shelf.ends[node] = t + life
    if node in rbd._early_members or node in rbd._outage_members:
        # Kept, should a stop of its group, or a shutdown, renew it early
        # (see _stop and _outage_renewals).
        rbd._run_state._renewed_at[node] = (start, by_clock)
        rbd._run_state._pending_event[node] = event
    return event


def _task_replaces(rbd, node, source) -> bool:
    """Whether ``node``'s preventive task replaces the unit (and so takes
    a spare): a task that restores it partly does not, unless this one
    replaces it."""
    if node not in rbd._restoring:
        return True
    return bool(source.task_replaces)


def _on_condition(rbd, node) -> bool:
    """Whether ``node``'s task is a replacement on condition."""
    schedule = rbd._preventive.get(node)
    return schedule is not None and schedule.policy == "condition"


def _put_off(rbd, event: Event, shelf, t_simulation: float, source):
    """A task that replaces ``event``'s unit falls due at ``event.time``
    (see ``_shelves``): False if its spare is in (the task goes ahead);
    otherwise the event that now comes next, the unit running on as it
    is, or None if it falls past the end: its failure, if that comes
    before the spare (which it then takes), or the task once the spare
    is in. A unit replaced on condition is not inspected again while it
    waits; by its measured level, its failure is drawn from the level
    found."""
    node, t = event.component, event.time
    ready = shelf.ready.pop(node, None)
    if ready is None:
        ready = shelf.of[node][0].take(t)
    if ready <= t:
        return False
    shelf.ready[node] = ready
    crews = rbd._run_state._crews
    if crews is not None and not event.status:
        # One that takes time is a crew's, done on shift (see _renewal).
        ready = crews.on_from(ready)
    schedule = rbd._preventive.get(node)
    if schedule is None or not _on_condition(rbd, node):
        failure = shelf.ends.get(node, math.inf)
    elif schedule.level is None:
        failure, _ = rbd._run_state._in_service[node]
    else:
        process = rbd.components[node].reliability
        _, level = rbd._run_state._levels[node]
        failure = t + failure_from(process, level, _level_uniform(source))
    if failure < ready:
        later = Event(failure, node, False)
    else:
        later = Event(
            ready,
            node,
            event.status,
            event.preventive,
            event.inspection,
            event.missed,
        )
    return later if later.time < t_simulation else None


def _own_sources(rbd, states: Optional[dict] = None) -> dict:
    """What the components draw their events from when no streams are
    given: themselves, but for one that keeps a virtual age (repaired
    imperfectly, or restored partly by its maintenance), a stand-in
    keeping it (see ``_ImperfectComponent``), and for another
    started from a state in ``states`` that draws what is left of its
    life or repair, a stand-in whose next draw can be set (see
    ``_started``): drawing from their models and numpy's global
    RNG."""
    starting = [
        node
        for node, start in (states or {}).items()
        if _draws_start(start) and not _keeps_virtual_age(rbd, node)
    ]
    timed = [
        node
        for node, component in rbd.components.items()
        if scheduled(component) is not None
    ]
    if (
        not rbd._imperfect
        and not rbd._restoring
        and not starting
        and not rbd.ccf_groups
        and not timed
        and not rbd._upgrades
    ):
        return rbd.components
    sources = dict(rbd.components)
    for group in rbd.ccf_groups:
        # Each member's own cause's life, and the shared causes (#158).
        for member in group.members:
            own = _ccf_groups._own_rate(rbd, member)
            if own is not None:
                sources[member] = _own_draws(rbd, member, own)
    for cause in _ccf_groups._shared_causes(rbd):
        sources[cause] = _CauseDraws(cause.rate)
    for node in {**rbd._imperfect, **rbd._restoring}:
        sources[node] = _ImperfectComponent(
            rbd.components[node],
            rbd._imperfect.get(node),
            model=_duration_model(rbd, node),
            restoration=rbd._restoring.get(node),
        )
    for node in timed:
        sources[node] = _ScheduledComponent(
            rbd.components[node],
            rbd._imperfect.get(node),
            model=_duration_model(rbd, node),
            restoration=rbd._restoring.get(node),
        )
    for node in rbd._upgrades:
        sources[node] = _upgraded(rbd, node)
    for node in starting:
        if (
            node in timed
            or node in rbd._upgrades
            or _ccf_groups._own_rate(rbd, node) is not None
        ):
            continue  # its schedule's, upgrade's or own cause's draws
        component = rbd.components[node]
        sources[node] = _StreamedComponent(
            _ModelDraws(component.reliability),
            _ModelDraws(component.time_to_replace),
            model=_duration_model(rbd, node),
        )
    return sources


def _spare_for(rbd, member, t: float, source) -> bool:
    """Whether ``member`` can be renewed early at ``t``: it draws on no
    shelf (see ``_shelves``), or its spare is in, which it then takes."""
    shelf = rbd._run_state._shelf
    if (
        shelf is None
        or member not in shelf.of
        or not _task_replaces(rbd, member, source)
    ):
        return True
    stock, _ = shelf.of[member]
    if not stock.on_hand(t):
        return False
    shelf.ready[member] = stock.take(t)
    return True


def _stop(rbd, group, t: float, sources: dict, trigger=None) -> List[Event]:
    """A stop of maintenance ``group`` at ``t``, opened by ``trigger``
    (a member taken down for a failure or its scheduled replacement) or
    by the system going down: each other member that is working, and at
    least its opportunity age, is renewed now, as its scheduled
    replacement would renew it, and the failure or replacement it had
    ahead of it is cancelled. A member whose own failure or replacement
    is due at ``t`` keeps it: that joins the stop. A member on a
    calendar policy is one like any other (#349): renewed now, it is
    charged the calendar's price for a planned replacement at ``t``
    (see ``_CalendarCharge``), and its new unit's next planned
    replacement counts from ``t``. A member whose spare is not in is left as
    it is (``_spare_for``). Returns the renewals to queue."""
    out: List[Event] = []
    for member in rbd._maintenance[group].members:
        if (
            member == trigger
            or member not in rbd._early_members
            or member not in rbd._run_state._renewed_at
            or member in rbd._run_state._renewing
            or not rbd._run_state.component_status[member]
        ):
            continue
        schedule = rbd._preventive[member]
        renewed, _ = rbd._run_state._renewed_at[member]
        age = (
            t - renewed
            if schedule.clock is None
            # Counted in operating time on a plan that changes.
            else schedule.clock.operated_between(renewed, t)
        )
        if not _old_enough(age, schedule.opportunity):
            continue
        pending = rbd._run_state._pending_event.get(member)
        if pending is not None and pending.time <= t:
            continue  # due now, as part of this stop, or put off
        if not _spare_for(rbd, member, t, sources[member]):
            continue
        rbd._run_state._pending_event.pop(member, None)
        if pending is not None and pending.time < rbd._run_state.t_simulation:
            rbd._run_state._cancelled[id(pending)] = pending
        if schedule.policy == "calendar":
            rbd._run_state._calendar_price[member] = (
                schedule.calendar._planned_price(t)
            )
        renewal = Event(t, member, schedule.duration is None, True)
        rbd._run_state._early[id(renewal)] = renewal
        rbd._run_state._renewing.add(member)
        out.append(renewal)
    return out


def _outage_renewals(
    rbd, rules: tuple, t: float, sources: dict
) -> List[Event]:
    """At the start of a shutdown at ``t``, the components of ``rules``
    (each with its age) renewed opportunistically: each that is working
    and at least that old (the time since it was put in), renewed now as
    its age replacement would renew it, at its cost and in its time; the
    failure or replacement it had ahead of it is cancelled, as at a stop
    of a maintenance group (``_stop``). One whose own failure or
    replacement is due at ``t``, or that is being renewed, keeps it, and one
    whose spare is not in is left as it is (``_spare_for``). Returns the
    renewals to queue."""
    run = rbd._run_state
    out: List[Event] = []
    for member, age in rules:
        if (
            member not in run._renewed_at
            or member in run._renewing
            or not run.component_status[member]
            or not _old_enough(t - run._renewed_at[member][1], age)
        ):
            continue
        pending = run._pending_event.get(member)
        if pending is not None and pending.time <= t:
            continue  # due now, or put off for its spare
        if not _spare_for(rbd, member, t, sources[member]):
            continue
        run._pending_event.pop(member, None)
        if pending is not None and pending.time < run.t_simulation:
            run._cancelled[id(pending)] = pending
        schedule = rbd._preventive[member]
        renewal = Event(t, member, schedule.duration is None, True)
        run._early[id(renewal)] = renewal
        run._renewing.add(member)
        out.append(renewal)
    return out


def _replaced_at(
    rbd,
    node,
    renewed: float,
    failure: float,
    schedule: _Preventive,
    after: Optional[float] = None,
) -> float:
    """When a unit put into service as new at ``renewed``, and due to
    fail at ``failure``, is replaced on condition: at the first
    inspection before its failure (and the window's end), and after
    ``after`` (by default ``renewed``), at which it is more likely than
    the threshold to fail before the next, given its age (the time
    since ``renewed``); ``inf`` if at none."""
    end = min(failure, rbd._run_state.t_simulation)
    dues = []
    due = _due(rbd, node, schedule, renewed if after is None else after)
    while due < end:
        dues.append(due)
        due = _due(rbd, node, schedule, due)
    if not dues:
        return math.inf
    if schedule.older_than is not None:
        # At a shutdown: replaced once it is that old (see _shutdowns), by
        # the calendar or, on a duty plan that changes, in operating time.
        clock = schedule.age_clock
        old = (
            np.array(dues) - renewed
            if clock is None
            else clock.operating(np.array(dues)) - clock.operating(renewed)
        )
        above = np.flatnonzero(_old_enough(old, schedule.older_than))
        return dues[above[0]] if above.size else math.inf
    # Its ages at those inspections, and at the one after the last: on a
    # duty plan that changes, in operating time, so that the threshold
    # judges the risk to the next inspection through the operating time to
    # it, 1 - R(a + D(next) - D(now)) / R(a).
    life = rbd.components[node].reliability
    times = np.array(dues + [due])
    plan = _duty.planned_life(rbd, node)
    if plan is None:
        ages = times - renewed
    else:
        ages = plan.operating(times) - plan.operating(renewed)
        life = plan.model
    _, likely = from_age(life, ages[:-1], ages[1:])
    above = np.flatnonzero(likely > schedule.threshold)
    return dues[above[0]] if above.size else math.inf


def _task_tally(rbd, node, looked: bool) -> int:
    """What a planned task of ``node`` counts as (``_events.TALLY_*``): on
    condition, the inspection that found it due too, unless that was counted
    as the task was put off (``looked``)."""
    if _on_condition(rbd, node) and not looked:
        return TALLY_PREVENTIVE | TALLY_TEST
    return TALLY_PREVENTIVE


def _no_change_tally(rbd, event: Event, looked: bool) -> int:
    """What an event that leaves its component's state as it is counts
    as (``_events.TALLY_*``): a task in zero time of a working unit, or a
    test that finds it working, misses its failure or finds it (and its
    repair starts, a corrective action)."""
    if event.preventive:
        return _task_tally(rbd, event.component, looked)
    if not event.status and not event.missed:
        return TALLY_TEST | TALLY_CORRECTIVE
    return TALLY_TEST


def _end_ages(rbd, index, status, new_at, sources, t_end: float) -> list:
    """Each component's age at ``t_end`` of its units in service then (a
    salvage by age, see ``_npv_runs._credit_by_age``), NaN for one down
    then (a failure unseen by its tests included), laid out by
    ``_timeline_runs.age_slots``: a standby group's units each (their
    used life, ``_StandbyGroup.ages``); a unit that keeps a virtual age,
    or whose life is on the diagram's clock, its stand-in's age then
    (``_ImperfectComponent.age_at``: its virtual age, in operating time);
    one whose life depends on others, how long it has run
    (``_TiedLives.age``); any other, the time since it was put in as new
    (``new_at``), less its tests off line since."""
    groups = rbd._run_state._groups
    tied = rbd._run_state._tied
    out: list = []
    for node, c in index.items():
        group = groups.get(node) if groups else None
        if group is not None:
            out.extend(group.ages(t_end))
        elif not status[node]:
            out.append(math.nan)
        elif isinstance(sources[node], _ImperfectComponent):
            out.append(sources[node].age_at(new_at[c], t_end))
        elif tied is not None and tied.keeps(node):
            out.append(tied.age(node, t_end))
        else:
            out.append(t_end - new_at[c])
    return out


def _change_tally(rbd, event: Event, apart: bool, looked: bool) -> int:
    """What a change down counts as (``_events.TALLY_*``): a task's
    outage, a test off line, or a failure, a corrective action at once
    unless that is counted ``apart`` (a hidden failure's, at the test that
    finds it; a standby group's, at each unit's failure)."""
    if event.preventive:
        return _task_tally(rbd, event.component, looked)
    if event.inspection:
        return TALLY_TEST
    return TALLY_FAILURE if apart else TALLY_FAILURE | TALLY_CORRECTIVE


def _condition_next(
    rbd, node, t: float, schedule: _Preventive, source
) -> Event:
    """The next event, from ``t``, of a working unit replaced on
    condition: its failure, or the next inspection, which replaces the
    unit (see ``_replaced_at``) or only checks it. A failure at an
    inspection's time comes first.

    Replaced by its measured level (#271), the inspection measures it,
    drawn from the unit's ``LEVEL`` stream given that it has not failed
    by then (``level_after``, the Markov property: the failure drawn
    from the last level is past the inspection, and nothing else of it
    is kept), and replaces the unit at or past ``schedule.level``; kept,
    the unit's failure is drawn afresh from the level found."""
    failure, replaced = rbd._run_state._in_service[node]
    due = _due(rbd, node, schedule, t)
    if failure <= due * WITHIN:
        return Event(failure, node, False)
    if schedule.level is not None:
        process = rbd.components[node].reliability
        known, level = rbd._run_state._levels[node]
        level = level_after(
            process, level, due - known, _level_uniform(source)
        )
        if level >= schedule.level:
            rbd._run_state._levels[node] = (due, level)
            return Event(due, node, schedule.duration is None, True)
        rbd._run_state._levels[node] = (due, level)
        left = failure_from(process, level, _level_uniform(source))
        rbd._run_state._in_service[node] = (due + left, math.inf)
        return Event(due, node, True, inspection=True)
    if due >= replaced:
        # Replaced, as under block replacement.
        return Event(due, node, schedule.duration is None, True)
    return Event(due, node, True, inspection=True)


def _inspected_follow_up(
    rbd, event: Event, source, inspection: _Inspection
) -> Event:
    """The next event of a component whose failures are hidden."""
    node, t = event.component, event.time
    if not event.inspection:
        if event.status:
            # Repaired, or replaced at the upgrade: as new, from t.
            if event.preventive:
                # (No repair of the old unit's was drawn, nor is one.)
                source.reset()
            return _inspected_renewal(rbd, node, t, source, inspection)
        # Failed, unseen: found by the first inspection at or after t (of
        # a unit put into service at t and dead on arrival, after t),
        # unless that one can miss it and does (a shared common cause
        # has decided for all its failures, see _strike); or replaced at
        # an upgrade before it. With no test ahead and no upgrade both are
        # at inf: it stays failed.
        dead = rbd._run_state._pending_failure[node] is None
        rbd._run_state._pending_failure[node] = None
        found = (_due if dead else _finds)(rbd, node, inspection, t)
        coin = (
            rbd._run_state._ccf_coins.pop(node, None)
            if rbd._run_state._ccf_coins
            else None
        )
        swap = _swapped_at(inspection, source, t)
        if swap <= found:
            return Event(swap, node, True, True)
        if not inspection.is_full(found) and not (
            coin < inspection.coverage
            if coin is not None
            else _test_finds(source, inspection.coverage)
        ):
            return Event(found, node, False, inspection=True, missed=True)
        return Event(found, node, False, inspection=True)
    if event.missed:
        # A test that missed the failure: the next test misses it too,
        # unless it is a full test; or the unit is replaced at an upgrade
        # before it (at inf with neither ahead, as above).
        due = _due(rbd, node, inspection, t)
        swap = _swapped_at(inspection, source, t)
        if swap <= due:
            return Event(swap, node, True, True)
        return Event(
            due,
            node,
            False,
            inspection=True,
            missed=not inspection.is_full(due),
        )
    if event.status:
        # Tested in zero time, or back from a test: working, with its
        # failure still ahead of it.
        return _inspected_next(rbd, node, t, inspection, source)
    # A test that takes time, of a failed unit (repaired once the test is
    # done) or of a working one (off-line, and not ageing, until then).
    duration = 0.0
    if inspection.duration is not None:
        if isinstance(source, _StreamedComponent):
            duration = source.maintenance_time()
        else:
            duration = inspection.duration.random(1).item()
    failure = rbd._run_state._pending_failure[node]
    if failure is None:
        repair, status = source.next_event()
        start = t + duration
        shelf = rbd._run_state._shelf
        if shelf is not None and shelf.ready:
            # Its repair waits for the spare it took (see _shelves).
            ready = shelf.ready.pop(node, start)
            if ready > start:
                crews = rbd._run_state._crews
                if crews is not None and node in crews.served:
                    # The crew that tests it does not wait there for it.
                    shelf.testing[node] = (ready, repair)
                    return Event(start, node, False, inspection=True)
                start = ready
        return Event(start + repair, node, status)
    rbd._run_state._pending_failure[node] = failure + duration
    return Event(t + duration, node, True, inspection=True)


def _inspected_renewal(
    rbd,
    node,
    t: float,
    source,
    inspection: _Inspection,
    before: Optional[float] = None,
) -> Event:
    """The first event of a unit with hidden failures put into service
    as new at ``t``: its failure then if it fails at that instant (dead on
    arrival, or in a life that only rounding tells from none), with none
    pending (the tests after ``t`` find it, and not one at ``t``). With
    ``before``, a test is due at ``t`` itself (see ``_looked_from``), which
    finds it."""
    _clock(source, t)
    life, _ = source.next_event()
    failure = t + life
    if failure <= t * WITHIN and before is None:
        rbd._run_state._pending_failure[node] = None
        return Event(t, node, False)
    rbd._run_state._pending_failure[node] = failure
    after = t if before is None else before
    return _inspected_next(rbd, node, after, inspection, source)


def _swapped_at(inspection: _Inspection, source, t: float) -> float:
    """When the unit in service at ``t`` of a component with tests is
    replaced at its upgrade (``inspection.upgrade_at``): then, or at
    once if it is past (a unit off line for a test then is replaced
    once it is back); ``inf`` if it is not (no upgrade, a unit kept in
    service, or one of the new life already)."""
    at = inspection.upgrade_at
    if at is None or not getattr(source, "old", False):
        return math.inf
    return max(at, t)


def _inspected_next(
    rbd, node, t: float, inspection: _Inspection, source=None
) -> Event:
    """The next event of a working unit with hidden failures, at ``t``:
    its failure, or the next inspection if that comes first (a failure
    at the same time comes first, and is found by it), or its
    replacement at an upgrade (see ``_swapped_at``) if that comes
    before both (a test due at the same time is then not done). A test
    that takes time takes the unit off-line; one in zero time leaves it
    up."""
    failure = rbd._run_state._pending_failure[node]
    due = _due(rbd, node, inspection, t)
    swap = _swapped_at(inspection, source, t)
    if swap < failure and swap <= due:  # type: ignore[operator]
        # Replaced, in no time, by a unit of the new life.
        rbd._run_state._pending_failure[node] = None
        return Event(swap, node, True, True)
    if failure <= due * WITHIN:  # type: ignore[operator]
        return Event(failure, node, False)  # type: ignore[arg-type]
    return Event(due, node, inspection.duration is None, inspection=True)


def _queued(rbd, node, event: Optional[Event]) -> None:
    """Queue ``node``'s next event, if it falls inside the window."""
    run = rbd._run_state
    if event is not None and event.time < run.t_simulation:
        run._event_queue.put(event)
    if node in run._ccf_members:
        run._ccf_pending[node] = event


def next_event(rbd, method, sources: Optional[dict]):
    """See ``RepairableRBD.next_event``."""
    run = rbd.__dict__.get("_run_state")
    if run is None or not hasattr(run, "_event_queue"):
        raise ValueError("Need to initialize the event queue")
    # The components' draws come from the same sources the queue was
    # initialised with (see initialize_event_queue).
    if sources is None:
        sources = rbd._run_state._step_sources
        if sources is None:
            sources = rbd.components
    new_system_state = copy(rbd._run_state.system_state)
    # Following its unplanned downtime, for its parent (see _unplanned).
    sound = rbd._run_state._sound

    # Use a while loop to find the next time/event at which the system
    # status changes.
    shelf = rbd._run_state._shelf
    in_step = shelf is not None and shelf.in_step
    while new_system_state == rbd._run_state.system_state:
        queue = rbd._run_state._event_queue
        if in_step and rbd._run_state._reached < queue.next_time() < (
            rbd._run_state.t_simulation / WITHIN
        ):
            # Its parent takes what comes before this first (see _shelves).
            if sound is not None:
                # What its own nested RBDs have changed so far, for it.
                sound.catch_up(
                    rbd._run_state._reached,
                    rbd._run_state.component_status,
                    rbd._run_state.system_state,
                )
            rbd._run_state._reached = queue.next_time()
            return rbd._run_state._reached, rbd._run_state.system_state
        event: Any = queue.get() if queue.qsize() else None
        # (What falls at the end of the window is outside it.)
        if event is None or event.time >= rbd._run_state.t_simulation / WITHIN:
            if sound is not None:
                sound.catch_up(
                    math.inf, rbd._run_state.component_status, new_system_state
                )
            del rbd._run_state._event_queue
            rbd._run_state.last_change_planned = False
            return rbd._run_state.t_simulation, rbd._run_state.system_state

        if sound is not None and sound.side:
            sound.catch_up(
                event.time, rbd._run_state.component_status, new_system_state
            )
        if (
            rbd._run_state._cancelled
            and rbd._run_state._cancelled.get(id(event)) is event
        ):
            del rbd._run_state._cancelled[id(event)]
            continue  # superseded by an early renewal, or a strike
        if event.component.__class__ is _Cause:
            # A shared common cause strikes (#158, see _strike).
            for follow in _strike(rbd, event, sources):
                rbd._run_state._event_queue.put(follow)
            continue
        if event.component.__class__ is _Asks:
            _asks_for_crew(rbd, event)
            continue
        if event.component.__class__ is _Crews:
            # A shift of the repair crews starts (see _Crews.open).
            for started in event.component.open(event.time):
                _crew_started(rbd, started)
            continue
        if event.__class__ is _Step:
            # A nested RBD goes on from here (see _shelves).
            step = _follow_up(rbd, event, sources[event.component])
            if sound is not None:
                sound.take(event.component, sources[event.component])
            if step.time < rbd._run_state.t_simulation:
                queue.put(step)
            continue
        renewing_early = False
        if (
            rbd._run_state._early
            and rbd._run_state._early.get(id(event)) is event
        ):
            del rbd._run_state._early[id(event)]
            rbd._run_state._renewing.discard(event.component)
            renewing_early = True
        group = rbd._run_state._groups.get(event.component)
        if group is not None:
            # A standby group's own event (see _StandbyGroup).
            if not group.holds(event):
                continue  # superseded by an earlier one
            now, _ = group.advance(event.time)
            if now == rbd._run_state.component_status[event.component]:
                continue
            rbd._run_state.component_status[event.component] = now
            _tie(rbd, Event(event.time, event.component, now))
            if now != rbd._run_state.system_state:
                new_system_state = rbd.is_system_working(
                    rbd._run_state.component_status, method
                )
            if sound is not None:
                sound.change(
                    event.component, not now, event.time, new_system_state
                )
            continue  # the group has queued its next event
        node = event.component
        was = rbd._run_state.component_status[node]
        ready = event.time
        if shelf is not None and node in shelf.of:
            if node in shelf.testing:
                # A crew has tested a unit whose spare is not in.
                _queued(rbd, node, _test_over(rbd, event, sources[node]))
                continue
            stock, repairs = shelf.of[node]
            if event.preventive and was:
                if _task_replaces(rbd, node, sources[node]):
                    # The task waits for its spare (see _shelves).
                    put_off = _put_off(
                        rbd,
                        event,
                        shelf,
                        rbd._run_state.t_simulation,
                        sources[node],
                    )
                    if put_off is not False:
                        _queued(rbd, node, put_off)
                        continue
            elif (
                not (event.status or event.preventive or event.missed)
                # (A hidden failure's, at the test that finds it.)
                and (event.inspection and not was) == (node in rbd._inspection)
                and (
                    repairs
                    or node not in rbd._imperfect
                    or sources[node].replacing
                )
            ):
                # A replacement takes a spare (a repair, if its shelf says
                # so), before any stop that it opens, and its repair waits for
                # one: after its test, if that is on.
                spare_at = shelf.ready.pop(node, None)
                if spare_at is None:
                    spare_at = stock.take(event.time)
                if event.inspection:
                    shelf.ready[node] = spare_at
                else:
                    ready = spare_at
        rbd._run_state.component_status[node] = event.status
        _tie(rbd, event)
        if node in rbd._member_group and not renewing_early:
            # A failure, or a scheduled replacement starting (or done in
            # place), opens a stop of its maintenance group.
            if (not event.status and not event.inspection) or (
                event.preventive and event.status and was
            ):
                for renewal in _stop(
                    rbd, rbd._member_group[node], event.time, sources, node
                ):
                    rbd._run_state._event_queue.put(renewal)
        # Only a change against the system's state can change it (the
        # structure is coherent; see _replicate).
        if event.status != rbd._run_state.system_state:
            new_system_state = rbd.is_system_working(
                rbd._run_state.component_status, method
            )
            if rbd._run_state.system_state and not new_system_state:
                for name, spec in rbd._maintenance.items():
                    if spec.system_down:
                        for renewal in _stop(rbd, name, event.time, sources):
                            rbd._run_state._event_queue.put(renewal)
        if sound is not None and event.status != was:
            sound.change(
                node,
                _failed(event, sources[node]),
                event.time,
                new_system_state,
            )

        follow = _follow_up(rbd, event, sources[node])
        if ready > event.time and follow is not None:
            follow = Event(
                follow.time + (ready - event.time), node, follow.status
            )
        if sound is not None and isinstance(sources[node], _StreamedRBD):
            sound.take(node, sources[node])
        next_event: Optional[Event] = (
            follow
            if rbd._run_state._crews is None
            else _crew_follow_up(rbd, event, follow, sources[node], ready)
        )
        tied = rbd._run_state._tied
        if tied is not None and next_event is not None and tied.holds(node):
            if event.status:
                next_event = tied.started(next_event, event.time)
        _queued(rbd, node, next_event)

    rbd._run_state.system_state = new_system_state
    # A system taken down by maintenance or a test is a planned outage.
    rbd._run_state.last_change_planned = (
        event.preventive or event.inspection
    ) and not new_system_state

    return event.time, rbd._run_state.system_state


def _run(rbd, *args, **kwargs) -> "_Tally":
    """A run of simulations (see ``_run_alone``), one at a time in the
    process (``SIMULATIONS``, #216): the event loop keeps its state on
    the diagram, and draws that cannot be streamed come from numpy's
    global RNG. Not a ``sharded`` run, whose shards each run (and take
    it) where they are sent: a ``shard_map`` on threads would wait for
    it."""
    if kwargs.get("sharded") is not None:
        return _run_alone(rbd, *args, **kwargs)
    with SIMULATIONS:
        return _run_alone(rbd, *args, **kwargs)


def _run_alone(
    rbd,
    t_simulation: float,
    working_nodes,
    broken_nodes,
    method: str,
    N: int,
    verbose: bool,
    seed,
    antithetic: bool = False,
    stop: Optional[Callable[["_Tally"], int]] = None,
    capacity: Optional[_CapacityRecorder] = None,
    jobs: Optional[int] = None,
    engine: str = "auto",
    entropy: Any = None,
    common: bool = False,
    replacements: bool = False,
    first: int = 0,
    states: Optional[dict] = None,
    curve_points: Optional[int] = None,
    sharded: Optional[tuple] = None,
    histories: bool = False,
    prefix: tuple = (),
    nested_costs: bool = True,
) -> "_Tally":
    """Run ``N`` simulations, from simulation ``first`` (then more,
    while ``stop`` asks for them), and return their totals: each from
    the components' ``states`` (checked; see ``_simulation_states``),
    new by default.

    Every draw comes from a stream of its own (see ``_streams``), seeded
    from the run's ``entropy``: the ``seed``, or without one a number
    drawn from numpy's global RNG. Draws that cannot be streamed come
    from the global RNG, seeded afresh for each simulation. So each
    simulation is the same whichever ``engine`` runs it, in however many
    processes or threads (``jobs``), and in a run to a tolerance as in a
    run of its final size. The global RNG is left as it was, except for
    the number drawn for the entropy. ``compare`` passes both systems
    the same ``entropy``, and ``common``: that, like
    ``antithetic``, needs every draw to come from a stream. With
    ``capacity``, each simulation also follows the system's capacity;
    with ``replacements``, the tally keeps each simulation's
    replacements of each component, which only the Python engine
    counts; with ``curve_points``, it counts the changes of state on a
    grid (see ``availability``). With ``sharded``, ``(shard_map,
    template, step)``, the simulations run as shards (see
    ``_ShardRunner``), on the engine each shard's worker chooses. With
    ``histories``, the tally keeps each simulation's histories in place
    of every total (see ``simulate_timelines``), on the Python engine
    or numba's. A nested RBD that carries costs is charged them, each
    simulation's from a run of it alone (see ``_nested_costs``), but in
    a sharded run's parent (its shards charge them), with
    ``replacements``, or not ``nested_costs`` (a run for its histories
    alone). ``prefix`` is the RBD's place
    in a system it is nested in, for such a run alone (in Python).
    """
    from repyability.rbd import _nested_costs

    _ccf_groups._require_free_members(rbd, working_nodes, broken_nodes)
    _ccf_groups._require_groups_simulated(rbd, states)
    t_simulation = simulation_window(t_simulation)
    from tqdm import tqdm

    state = np.random.get_state()
    after = state
    tally = _Tally(list(rbd.components), rbd.costs, t_simulation, curve_points)
    if replacements:
        # Only the Python engine counts them.
        tally.replacements = []
        engine = "python"
    if _shelves.of(rbd) is not None:
        # Each simulation's record of each shelf of spares.
        tally.shelves = _shelves.Records()
    if histories:
        tally.histories = _timeline_runs.Records(len(rbd.components))
    runner: Any = None
    try:
        if entropy is None:
            entropy = _streams.entropy_of(seed)
            if seed is None:
                after = np.random.get_state()
        plan, complete = _stream_plan(
            rbd, t_simulation, entropy, antithetic, states, prefix
        )
        if (antithetic or common) and not complete:
            raise NotImplementedError(_UNSTREAMED)
        held = set(working_nodes) | set(broken_nodes)
        nested = (
            []
            if sharded is not None or replacements or not nested_costs
            else _nested_costs.simulated(rbd, working_nodes, broken_nodes)
        )
        if nested:
            _nested_costs.require(rbd, held, simulated=True, states=states)
        if prefix:
            engine = "python"
        engine = _runs._simulation_engine(
            rbd,
            engine,
            plan,
            capacity,
            N,
            here=sharded is None,
            states=states,
        )
        progress = tqdm(
            total=N, disable=not verbose, desc="Running simulations"
        )
        if sharded is not None:
            runner = _ShardRunner(rbd, tally, progress, *sharded)
        elif engine == "numba":
            from repyability.rbd import _compiled

            runner = _compiled.Runner(
                rbd,
                plan,
                tally,
                progress,
                working_nodes,
                broken_nodes,
                method,
                jobs,
                capacity=capacity,
            )
        elif engine != "python":
            from repyability.rbd import engines

            runner = engines.registered()[engine].runner(
                rbd,
                plan,
                tally,
                progress,
                working_nodes,
                broken_nodes,
                method,
                jobs,
            )
        else:
            runner = _PythonRunner(
                rbd,
                tally,
                progress,
                (
                    t_simulation,
                    working_nodes,
                    broken_nodes,
                    method,
                    capacity,
                    entropy,
                    antithetic,
                    states,
                    histories,
                    prefix,
                ),
                jobs,
            )
        # The crews' salaries, the same in every simulation: charged here,
        # on every engine (a sharded run's shards charge their own).
        salaries = 0.0 if sharded is not None else _crew_salaries(rbd)
        start, goal = first, first + N
        while True:
            runner(start, goal)
            tally.charge_crews(goal - start, salaries * t_simulation)
            if nested:
                _nested_costs.charge(
                    tally,
                    rbd,
                    nested,
                    start,
                    goal,
                    t_simulation,
                    working_nodes,
                    broken_nodes,
                    entropy,
                    antithetic,
                    states,
                    jobs,
                    prefix,
                )
            more = 0 if stop is None else stop(tally)
            if not more:
                break
            start, goal = goal, goal + more
            progress.total = goal
            progress.refresh()
        progress.close()
    finally:
        if runner is not None:
            runner.close()
        if sharded is None:
            # A sharded run draws nothing here, and another thread's
            # run may have the global RNG now.
            np.random.set_state(after)
        _forget_run(rbd)
    return tally


def _forget_run(rbd) -> None:
    """Clean up the interim variables of a simulation, this RBD's and
    its nested RBDs': left behind, a nested standby group's draws (whose
    samplers cannot be pickled) would keep the RBD from going to the
    processes of a later parallel run."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    rbd.__dict__.pop("_run_state", None)
    for component in rbd.components.values():
        if isinstance(component, RepairableRBD):
            _forget_run(component)


def _replicate(rbd, ctx: "_Context", replication: int) -> _Replication:
    """Simulation ``replication`` of ``[0, t_simulation]``.

    Besides the counts, it follows each component's up time and its
    overlaps with the system's as it goes: when a component changes
    state, the time since its last change is added to its up time (if
    it was up), and the system's up (or down) time over the same span
    to the time both were up (or down), as the difference of the
    system's up (or down) time so far at either end.
    """
    ctx.run.begin(replication)

    def called(path: tuple) -> float:
        """The uniform that decides whether a component starts."""
        stream = ctx.run.stream(path, _streams.CALLED)
        return stream.draw()  # type: ignore[union-attr]

    states = _starts.drawn(ctx.states, called, ctx.prefix)
    t_simulation = ctx.t_simulation
    sources = ctx.sources
    failure_charges, preventive_charges, inspection_charges = ctx.charges
    _start_queue(
        rbd,
        t_simulation,
        ctx.working,
        ctx.broken,
        ctx.method,
        sources,
        states,
        follow=True,
        works=ctx.works,
    )
    # The shelves of spares the components draw on, full (see _shelves).
    shelf = rbd._run_state._shelf
    shelf_of = None if shelf is None else shelf.of
    status = rbd._run_state.component_status
    # Which components have failed, against down for planned work, and
    # the time the system is down unplanned (see _unplanned): None for a
    # diagram that takes no planned outage.
    sound = rbd._run_state._sound
    index, plain, works = ctx.position, ctx.plain, ctx.works
    # Shutdowns (see _shutdowns): the nodes a shut holds off line, and
    # what the system and the time kept for each node see, each node down
    # while it is held (its own state, status, goes on underneath).
    held = rbd._run_state._held
    paused_pending = rbd._run_state._paused_pending
    view = dict(status) if rbd._shutdowns else status
    # The lives that depend on what the system sees of other components.
    tied = rbd._run_state._tied
    if tied is not None:
        tied.view = view
    inspected = rbd._inspection
    crews = rbd._run_state._crews
    groups = rbd._run_state._groups
    n = len(index)
    # Each component's failures, the system failures they caused, its
    # restorations and the system restorations they caused.
    failed, caused_down = [0] * n, [0] * n
    restored, caused_up = [0] * n, [0] * n
    # Each component's replacements: the spares it used.
    replaced = [0] * n
    # Imperfect repair (#109): a failure repaired, not replaced, uses no
    # spare and is charged only its repair.
    imperfect = rbd._imperfect
    # A task that restores a unit partly uses no spare either.
    restoring = rbd._restoring
    # Opportunistic maintenance (#108): each member's early renewals.
    maintenance, member_group = rbd._maintenance, rbd._member_group
    cancelled, early = rbd._run_state._cancelled, rbd._run_state._early
    opportunistic = [0] * n
    # The renewals made at each start of a shutdown that renews components
    # opportunistically (see outage_starts).
    outage_jobs = (
        [0] * len(outage_starts(rbd, ctx.t_simulation))
        if rbd._outage_members
        else None
    )
    failures = restorations = planned = 0
    changes: list = []
    deltas: list = []
    if ctx.initial_up and not rbd._run_state.system_state:
        # Down at the start, from the components' states: the curve of
        # the availability over time counts it as a change at 0.
        changes.append(0.0)
        deltas.append(-1)
    by_category = [0.0] * len(_CATEGORIES)
    by_node = dict.fromkeys(rbd.costs, 0.0)
    rep_cost = 0.0

    def pay(node, category: int, charges) -> float:
        """The next charge of ``charges`` (nothing without any)."""
        if charges is None:
            return 0.0
        charge = charges.draw()
        by_category[category] += charge
        by_node[node] += charge
        return charge

    trace = (
        None
        if ctx.capacity is None
        else ctx.capacity.trace(
            view,
            {
                n: g.state
                for n, g in (groups or {}).items()
                if g.__class__ is _MarkovUnit
            },
        )
    )
    # With ctx.history (see simulate_timelines): each component's state
    # at 0, the times of its changes, and which of them (their places
    # among its changes) were planned changes down, maintenance or a
    # test off line; and the system's changes: their times, the
    # component whose change made each, which of its changes that was,
    # and whether it was planned. With shutdowns, also which of each
    # component's planned changes were a shut's holds (places among its
    # changes, as planned_of), and the changes down its hold hid, each
    # charged: their times and whether planned (see _npv_runs).
    history = ctx.history
    at_start = [view[node] for node in index] if history else None
    times_of: list = [[] for _ in range(n)] if history else []
    planned_of: list = [[] for _ in range(n)] if history else []
    shut_record = bool(history) and bool(rbd._shutdowns)
    held_of: list = [[] for _ in range(n)] if shut_record else []
    hidden_of: list = [[] for _ in range(n)] if shut_record else []
    system_record: tuple = ([], [], [], []) if history else ()
    # With history: each component's events as the loop counts them
    # (their times and what each counts as, _events.TALLY_*), whether or
    # not they change its state, and whether a shut's hold hides them.
    counted_of: list = [[] for _ in range(n)] if history else []
    # With history: when each component's unit in service was put in as
    # new (a renewing repair's end, a renewal by a task, from a state its
    # age before 0), for its age at the end (a salvage by age, see
    # _end_ages); a unit down at the start has none yet. For a unit that
    # keeps a virtual age, the start of its sojourn (its age then is its
    # stand-in's); for one with hidden failures, put later by each test
    # that took it off line while it worked (it does not age then), from
    # when the test took it down (off_at).
    new_at = (
        [
            -float(getattr(states.get(node), "age", 0.0) or 0.0)
            for node in index
        ]
        if history
        else []
    )
    off_at = [0.0] * n if history else []
    # The system's state, and its up and down time until ``since``, its
    # last change; each component's last change, and the system's up and
    # down time until then.
    up = rbd._run_state.system_state
    started_up = up
    system_up = system_down = since = 0.0
    last, up_at, down_at = [0.0] * n, [0.0] * n, [0.0] * n
    node_up, both_up, both_down = [0.0] * n, [0.0] * n, [0.0] * n

    # The queue's heap, worked directly (see _EventQueue).
    queue = rbd._run_state._event_queue
    heap, entry = queue._heap, queue.entry
    push, pop = heapq.heappush, heapq.heappop

    # When each group last stopped: the work started at one instant is
    # one stop, with one set-up.
    stopped: Dict[Hashable, float] = {}
    # Common-cause groups' members, whose next events a shared cause can
    # supersede (see _strike).
    ccf_members, ccf_pending = (
        rbd._run_state._ccf_members,
        rbd._run_state._ccf_pending,
    )

    def corrective(node, c: int) -> float:
        """Charge a failure's corrective action, and count the spare a
        replacement uses: an imperfect repair (see _ImperfectComponent)
        uses none, and is charged only as a repair."""
        charge = 0.0
        renewed = not imperfect or node not in imperfect
        renewed = renewed or sources[node].replacing
        if renewed:
            replaced[c] += 1
        for category, charges in failure_charges.get(node, ()):
            if renewed or category == _REPAIR:
                charge += pay(node, category, charges)
        return charge

    def stop(group, t: float, trigger=None) -> float:
        """Open a stop of maintenance ``group`` (see ``_stop``): queue
        its early renewals, and return its set-up cost, charged once
        per stop, if a member opened it or it renews any."""
        renewals = _stop(rbd, group, t, sources, trigger)
        for renewal in renewals:
            push(heap, entry(renewal))
        if (trigger is None and not renewals) or stopped.get(group) == t:
            return 0.0
        stopped[group] = t
        setup = maintenance[group].setup_cost
        if setup:
            by_category[6] += setup
        return setup

    # No event after the end of the window is queued, so the simulation
    # runs until the queue is empty, or comes to the end itself. The events
    # are taken as the queue's get takes them.
    instant, end = -1.0, t_simulation / WITHIN
    while heap:
        due, rank, event = pop(heap)
        if due != instant:
            if heap and heap[0][0] <= due * WITHIN:
                due, _, event = queue.at_one_time((due, rank, event))
            if due >= end:
                break
            instant = due
        if sound is not None and sound.side:
            # Nested RBDs' failures up to now (see _unplanned).
            sound.catch_up(event.time, status, up)
        if cancelled and cancelled.get(id(event)) is event:
            del cancelled[id(event)]
            continue  # superseded by an early renewal, or a strike
        node = event.component
        if node.__class__ is _Cause:
            # A shared common cause strikes (#158).
            for follow in _strike(rbd, event, sources):
                push(heap, entry(follow))
            continue
        if node.__class__ is _Asks:
            _asks_for_crew(rbd, event)
            continue
        if node.__class__ is _Crews:
            # A shift of the repair crews starts (see _Crews.open).
            for started in node.open(event.time):
                _crew_started(rbd, started)
            continue
        if event.__class__ is _Step:
            # A nested RBD goes on from here (see _shelves).
            step = _follow_up(rbd, event, sources[node])
            if sound is not None:
                sound.take(node, sources[node])
            if step.time < t_simulation:
                push(heap, entry(step))
            continue
        if node.__class__ is _Shut:
            # A shutdown's window starts (status False) or ends: its nodes
            # are held off line, or let go, as planned changes of what the
            # system sees (see _shutdowns).
            t = event.time
            if up:
                system_up_t, system_down_t = (
                    system_up + (t - since),
                    system_down,
                )
            else:
                system_up_t = system_up
                system_down_t = system_down + (t - since)
            changed = None
            for member in node.nodes:
                if event.status:
                    held.discard(member)
                    if view[member] == status[member]:
                        continue
                elif member in held or not view[member]:
                    held.add(member)
                    continue
                else:
                    held.add(member)
                c = index[member]
                if view[member]:
                    node_up[c] += t - last[c]
                    both_up[c] += system_up_t - up_at[c]
                else:
                    both_down[c] += system_down_t - down_at[c]
                last[c], up_at[c], down_at[c] = t, system_up_t, system_down_t
                view[member] = event.status
                changed = c
                if trace is not None:
                    trace.change(t, member, event.status)
                if history:
                    times_of[c].append(t)
                    if not event.status:
                        planned_of[c].append(len(times_of[c]) - 1)
                        held_of[c].append(len(times_of[c]) - 1)
            if tied is not None:
                for failure in tied.changed(t):
                    push(heap, entry(failure))
            if not event.status:
                # Charged at its start; its paused nodes stand still.
                if node.cost:
                    by_category[_SHUTDOWN] += node.cost
                    rep_cost += node.cost
                for member in node.paused:
                    moved = _shifted(rbd, member, t, node.duration)
                    if moved is not None:
                        push(heap, entry(moved))
                if node.opportunistic:
                    renewals = _outage_renewals(
                        rbd, node.opportunistic, t, sources
                    )
                    assert outage_jobs is not None  # it has rules
                    outage_jobs[node.place(t)] += len(renewals)
                    for renewal in renewals:
                        push(heap, entry(renewal))
            if changed is not None and works(view) != up:
                system_up, system_down, since = system_up_t, system_down_t, t
                up = not up
                changes.append(t)
                if history:
                    system_record[0].append(t)
                    system_record[1].append(changed)
                    system_record[2].append(len(times_of[changed]) - 1)
                    system_record[3].append(not up)
                if up:
                    deltas.append(1)
                    restorations += 1
                else:
                    deltas.append(-1)
                    planned += 1
                    for name, spec in maintenance.items():
                        if spec.system_down:
                            rep_cost += stop(name, t)
            continue
        renewing_early = False
        if early and early.get(id(event)) is event:
            del early[id(event)]
            rbd._run_state._renewing.discard(node)
            opportunistic[index[node]] += 1
            renewing_early = True
        grouped = False
        if groups and node in groups:
            # A standby group's own event (see _StandbyGroup): a unit
            # failure, charged as a repair, or a repair's end.
            group = groups[node]
            if not group.holds(event):
                continue  # superseded by an earlier one
            moving = trace is not None and group.__class__ is _MarkovUnit
            before = group.state if moving else 0
            now, broken = group.advance(event.time)
            if moving and trace is not None:
                # Its capacity is its state's (see _CapacityRecorder).
                trace.moved(event.time, node, before, group.state)
            if broken:
                replaced[index[node]] += 1
                if history:
                    # Its corrective action, whether the group fails or not.
                    counted_of[index[node]].append(
                        (event.time, TALLY_CORRECTIVE)
                    )
                for category, charges in failure_charges.get(node, ()):
                    rep_cost += pay(node, category, charges)
            if now == status[node]:
                continue
            event, grouped = Event(event.time, node, now), True
        if (
            shelf_of is not None
            and event.preventive
            and status[node]
            and node in shelf_of
            and _task_replaces(rbd, node, sources[node])
        ):
            # A task that replaces the unit takes a spare; with the shelf
            # empty it is put off until one is in (see _shelves).
            put_off = _put_off(rbd, event, shelf, t_simulation, sources[node])
            if put_off is not False:
                if _on_condition(rbd, node):
                    # The inspection that found it due is over.
                    shelf.looked.add(node)
                    rep_cost += pay(node, 3, inspection_charges.get(node))
                    if history:
                        counted_of[index[node]].append(
                            (event.time, TALLY_TEST)
                        )
                if put_off is not None:
                    push(heap, entry(put_off))
                if ccf_members and node in ccf_members:
                    ccf_pending[node] = put_off
                if paused_pending and node in paused_pending:
                    paused_pending[node] = put_off
                continue
        looked = False
        if shelf_of is not None:
            if node in shelf.testing:
                # A crew has tested a unit whose spare is not in.
                after = _test_over(rbd, event, sources[node])
                if after is not None and after.time < t_simulation:
                    push(heap, entry(after))
                if ccf_members and node in ccf_members:
                    ccf_pending[node] = after
                continue
            looked = node in shelf.looked
            shelf.looked.discard(node)
        if (event.preventive or event.inspection) and (
            event.status == status[node]
        ):
            # No change of state: maintenance or a test in zero time of a
            # working unit (renewed in place, or found working), or a
            # test that finds a hidden failure, whose repair starts now.
            if history:
                counted_of[index[node]].append(
                    (event.time, _no_change_tally(rbd, event, looked))
                )
            if event.preventive:
                if history:
                    # Renewed in place, or (restored partly) a sojourn
                    # starts from the virtual age the task left.
                    new_at[index[node]] = event.time
                if not restoring or node not in restoring:
                    replaced[index[node]] += 1
                elif sources[node].task_replaces:
                    replaced[index[node]] += 1
                rep_cost += pay(node, 2, preventive_charges.get(node))
                if node not in inspected and not looked:
                    # Replaced on condition: at an inspection, charged
                    # too (a tested unit's replacement at its upgrade is
                    # no test).
                    rep_cost += pay(node, 3, inspection_charges.get(node))
                if node in member_group and not renewing_early:
                    # Renewed in place on schedule: a stop of its group.
                    rep_cost += stop(member_group[node], event.time, node)
            else:
                rep_cost += pay(node, 3, inspection_charges.get(node))
                if not event.status and not event.missed:
                    took = replaced[index[node]]
                    rep_cost += corrective(node, index[node])
                    if shelf_of is not None and node in shelf_of:
                        # The failure the test found takes a spare: its
                        # repair waits for it (see _inspected_follow_up).
                        stock, repairs = shelf_of[node]
                        if repairs or replaced[index[node]] > took:
                            shelf.ready[node] = stock.take(event.time)
            follow = _follow_up(rbd, event, sources[node])
            next_event: Optional[Event] = (
                follow
                if crews is None
                else _crew_follow_up(rbd, event, follow, sources[node])
            )
            if next_event is not None and next_event.time < t_simulation:
                push(heap, entry(next_event))
            if ccf_members and node in ccf_members:
                ccf_pending[node] = next_event
            continue
        t = event.time
        c = index[node]
        # Held off line by a shut, its own change is not seen.
        masked = bool(held) and node in held
        if up:
            system_up_t, system_down_t = (
                system_up + (t - since),
                system_down,
            )
        else:
            system_up_t, system_down_t = system_up, system_down + (t - since)
        if masked:
            pass
        elif status[node]:
            node_up[c] += t - last[c]
            both_up[c] += system_up_t - up_at[c]
        else:
            both_down[c] += system_down_t - down_at[c]
        if not masked:
            last[c], up_at[c], down_at[c] = t, system_up_t, system_down_t
        was = status[node]
        status[node] = event.status
        if not masked:
            view[node] = event.status
            if trace is not None:
                trace.change(t, node, event.status)
            if history:
                times_of[c].append(t)
                if not event.status and (event.preventive or event.inspection):
                    planned_of[c].append(len(times_of[c]) - 1)
        elif shut_record and not event.status:
            # A change down a shut's hold hides, charged all the same.
            hidden_of[c].append(
                (t, bool(event.preventive or event.inspection))
            )
        if tied is not None and node in tied.watched:
            for failure in tied.taken(event):
                push(heap, entry(failure))
        if history and not event.status:
            counted_of[c].append(
                (
                    t,
                    _change_tally(
                        rbd, event, grouped or node in inspected, looked
                    ),
                )
            )
            if event.inspection and node in inspected:
                off_at[c] = t  # a working unit off line for its test
        # When a spare is ready for the repair this failure starts.
        spare_at = None
        if event.status:
            restored[c] += 1
            if history:
                # Back from a test, the unit is as old as it was when the
                # test took it off line; otherwise put in as new (or, one
                # keeping a virtual age, at the start of a sojourn).
                new_at[c] = (
                    new_at[c] + (t - off_at[c])
                    if event.inspection and node in inspected
                    else t
                )
        elif event.preventive:
            # A planned outage: charged the preventive cost, and the
            # inspection's if replaced on condition (a nested RBD's own
            # costs are not counted). A task that restores the unit
            # partly uses no spare.
            if not restoring or node not in restoring:
                replaced[c] += 1
            elif sources[node].task_replaces:
                replaced[c] += 1
            rep_cost += pay(node, 2, preventive_charges.get(node))
            if not looked:
                rep_cost += pay(node, 3, inspection_charges.get(node))
            if node in member_group and not renewing_early:
                rep_cost += stop(member_group[node], t, node)
        elif event.inspection:
            # A test that takes a working unit off-line.
            rep_cost += pay(node, 3, inspection_charges.get(node))
        else:
            failed[c] += 1
            took = replaced[c]
            # Repair and replace are charged per corrective action, at
            # the failure that triggers it (for a hidden failure, when an
            # inspection finds it; for a standby group, at each unit's).
            if node not in inspected and not grouped:
                if imperfect and node in imperfect:
                    rep_cost += corrective(node, c)
                else:
                    replaced[c] += 1
                    for category, charges in failure_charges.get(node, ()):
                        rep_cost += pay(node, category, charges)
            if (
                shelf_of is not None
                and not grouped
                and node in shelf_of
                and node not in inspected
            ):
                # A replacement takes a spare (a repair, if its shelf
                # says so), and waits for one if the shelf is empty; one
                # already ordered for a task put off is this one's.
                stock, repairs = shelf_of[node]
                if repairs or replaced[c] > took:
                    spare_at = shelf.ready.pop(node, None)
                    if spare_at is None:
                        spare_at = stock.take(t)
            if node in member_group:
                rep_cost += stop(member_group[node], t, node)

        # The structure is coherent: a restoration can't take the
        # system down, nor a failure bring it up, so only a change
        # against the system's state needs the structure function.
        if not masked and event.status != up and works(view) != up:
            system_up, system_down, since = system_up_t, system_down_t, t
            up = not up
            changes.append(t)
            if history:
                system_record[0].append(t)
                system_record[1].append(c)
                system_record[2].append(len(times_of[c]) - 1)
                system_record[3].append(
                    not up and bool(event.preventive or event.inspection)
                )
            if up:
                deltas.append(1)
                restorations += 1
                caused_up[c] += 1
            else:
                deltas.append(-1)
                if event.preventive or event.inspection:
                    planned += 1
                else:
                    failures += 1
                    caused_down[c] += 1
                for name, spec in maintenance.items():
                    if spec.system_down:
                        # Any system outage is a stop of this group.
                        rep_cost += stop(name, t)
        if sound is not None and event.status != was:
            sound.change(node, _failed(event, sources[node]), t, up)

        if grouped:
            continue  # the group has queued its next event
        # The component's next event: its next failure if it has just
        # been restored, or its restoration if it has just gone down;
        # queued only if it falls inside the window.
        if node in plain:
            delay, next_status = sources[node].next_event()
            next_event = Event(t + delay, node, next_status)
        else:
            next_event = _follow_up(rbd, event, sources[node])
            if sound is not None and isinstance(sources[node], _StreamedRBD):
                sound.take(node, sources[node])
        ready = t if spare_at is None else spare_at
        if ready > t and next_event is not None:
            # Its repair starts once the spare is ready.
            next_event = Event(
                next_event.time + (ready - t), node, next_event.status
            )
        if crews is not None:
            # A job waits for a repair crew (see _Crews).
            next_event = _crew_follow_up(
                rbd, event, next_event, sources[node], ready
            )
        if tied is not None and next_event is not None and tied.holds(node):
            if event.status:
                next_event = tied.started(next_event, t)
        if next_event is not None and next_event.time < t_simulation:
            push(heap, entry(next_event))
            if paused_pending and node in paused_pending:
                paused_pending[node] = next_event
        elif paused_pending and node in paused_pending:
            paused_pending[node] = None
        if ccf_members and node in ccf_members:
            ccf_pending[node] = next_event
    rbd._run_state.system_state = up
    unplanned = (
        None if sound is None else sound.close(t_simulation, status, up)
    )

    # Close the system's time, and each component's, at the end of the
    # window.
    if up:
        system_up += t_simulation - since
    else:
        system_down += t_simulation - since
    for c, node in enumerate(index):
        if view[node]:
            node_up[c] += t_simulation - last[c]
            both_up[c] += system_up - up_at[c]
        else:
            both_down[c] += system_down - down_at[c]

    rates = ctx.downtime_cost_rates
    if rates:
        for c, node in enumerate(index):
            rate = rates.get(node)
            if rate is not None:
                charge = rate * (t_simulation - node_up[c])
                rep_cost += charge
                by_category[4] += charge
                by_node[node] += charge
    if ctx.has_costs:
        charge = rbd.downtime_cost_rate * (t_simulation - system_up)
        rep_cost += charge
        by_category[5] += charge
        for node, upgrade in rbd._upgrades.items():
            # An upgrade's capital cost, at its time, in every simulation
            # that reaches it.
            if upgrade.cost and upgrade.at < t_simulation:
                rep_cost += upgrade.cost
                by_category[_CAPITAL] += upgrade.cost
                by_node[node] += upgrade.cost
        if crews is not None and crews.call_when:
            # The call-out crew: its fee each time it came, and its rate
            # while it was engaged (see _Crews).
            charge = _crews._call_out_charge(rbd, *crews.close(t_simulation))
            rep_cost += charge
            by_category[_CREWS] += charge

    rec = _Replication()
    rec.uptime = system_up
    rec.node_up, rec.both_up, rec.both_down = node_up, both_up, both_down
    rec.counts = (failed, caused_down, restored, caused_up)
    rec.failures, rec.restorations = failures, restorations
    rec.planned = planned
    rec.unplanned = unplanned
    rec.changes, rec.deltas = changes, deltas
    rec.cost = rep_cost if ctx.has_costs else None
    rec.by_category, rec.by_node = by_category, by_node
    rec.capacity_changes = rec.capacity_time = rec.delivered = None
    rec.replacements = replaced
    rec.shelves = _shelves.records(shelf, t_simulation)
    rec.opportunistic = opportunistic
    rec.outage_jobs = outage_jobs
    rec.history = (
        (
            at_start,
            times_of,
            planned_of,
            started_up,
            system_record,
            held_of if shut_record else None,
            hidden_of if shut_record else None,
            _end_ages(rbd, index, status, new_at, sources, t_simulation),
            counted_of,
        )
        if history
        else None
    )
    if trace is not None:
        trace.finish(t_simulation, rec)
    return rec
