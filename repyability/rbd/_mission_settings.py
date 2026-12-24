"""A mission drawn as one diagram, each phase setting its blocks' states,
models and covariates (see ``PhasedMission.from_diagram``).

A phase is a :class:`MissionPhase`: a name, a duration, and for some
blocks a :class:`BlockSetting` (a state, and the block's life model or the
covariates of a regression block in the phase), with the k-out-of-n votes
it needs. How a block behaves in a phase is read through one function,
:func:`behaviour`, which takes its setting: a new field of
``BlockSetting`` is one more branch there.

Every block has its own running clock (its age) and a budget of
cumulative hazard, an ``Exp(1)`` draw. While it runs on the model ``M``
from age ``a`` to ``a + d`` it spends ``H_M(a, a + d)``, and the first time
that it runs ``H_M(0)`` too, more than a unit dead on arrival has; on standby,
idle, it ages at its setting's ``dormancy_factor`` (a fraction of the clock: 0,
cold standby, by default, it neither ages nor spends; between 0 and 1,
warm standby, it ages and spends as it would running for that fraction of
the time); guaranteed, it ages but spends nothing.
It fails when it has spent its budget. A block's life on its running clock
(``Life``) is one model per phase (:func:`phase_model`): the phase's
model, or for a regression block given covariates, its node's regression
model at them (a model of the phase like any other), or else its node's
model. From one phase's model to the next its age is carried
(``Life.carry``): kept, with the hazard left to spend, or, between one
fitted regression model at two covariate vectors of a family whose
covariates rescale time, rescaled with them (:func:`_time_ratio`). Where
its running clock is the mission's (it is never on standby) the phases'
models make one life on that clock, :class:`PhasedLife`; where it is not,
the models are taken phase by phase as the block runs.

A phase moves the block's running clock on by its duration, or, where it
calls on the block (``MissionPhase.demands``), by its demands, spread
evenly over the phase: the clock then runs at their number over the
phase's duration. :class:`Clock` is the one place that says how much a
phase uses a block, and every analysis reads the block's age through it.
"""

import dataclasses
import math
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd._model_utils import (
    from_age,
    is_fixed_probability,
    model_hazard,
    require_told,
)
from repyability.rbd._sampling import RowSampler
from repyability.utils.checks import (
    is_number,
    no_distribution,
    one_of,
    real_array,
    whole_number,
)

#: Running, ageing and able to fail (the default).
WORKING = "working"
#: Standby: idle until the phase's structure needs it, then running,
#: ageing and able to fail for the rest of the phase. Idle, it ages at its
#: setting's ``dormancy_factor``: cold standby (0, the default) not at all.
STANDBY = "standby"
#: Running and ageing, but unable to fail in the phase.
GUARANTEED = "guaranteed"
#: Taken as working by the phase's structure, whatever its condition; it
#: runs, ages and can fail all the same.
NOT_NEEDED = "not_needed"
#: The states a block can be in during a phase.
STATES = (WORKING, STANDBY, GUARANTEED, NOT_NEEDED)


@dataclasses.dataclass(frozen=True, kw_only=True)
class BlockSetting:
    """How one block of the diagram behaves in one phase of a mission.

    Made by keyword; a bare state name stands for ``BlockSetting(state=...)``
    in a [`MissionPhase`][repyability.MissionPhase]'s ``blocks``. See the
    [phased missions guide](../guide/phased-missions.md) for what each
    state means.

    Parameters
    ----------
    state : str, optional
        ``"working"`` (the default): running, ageing, able to fail.
        ``"standby"``: idle until the phase's structure needs it, then
        running for the rest of the phase; idle, it ages at
        ``dormancy_factor`` (by default not at all, cold standby), and called
        on, it starts with ``start_probability`` (by default
        surely), at once. ``"guaranteed"``:
        running and ageing, but unable to fail in the phase (nor dead on
        arrival, if no earlier phase has run it).
        ``"not_needed"``: the phase's structure takes it as working,
        whatever its condition, while it runs, ages and can fail.
    covariates : array_like, optional
        For a block whose model is a ``RegressionNode`` with fixed
        covariates: its covariate vector in this phase (by default, the
        node's own).
    model : optional
        The block's life model in this phase, in place of its node's (by
        default, the node's): the block behaves differently in this phase
        (a pump in its start-up phase, say), without a second block. Its
        age is carried into and out of the phase, as for covariates; it
        is checked against the node when the mission is made, as a model
        the node could have been given. With ``covariates`` too, it must
        be a ``RegressionNode`` with fixed covariates, run at these.
    start_probability : float, optional
        On standby only: the probability that the block starts when the
        phase calls on it, by default 1. A block that fails to start has
        failed (a failure on demand), for the rest of the mission or until
        it is repaired, and the next block on standby is called on, as for
        a ``StandbyModel``'s ``start_probability``. One outcome per block
        and phase (and repair): a block that started and was stood down at
        once (see the guide's rule) starts again if called on later in the
        phase.
        (A ``StandbyModel``'s ``switching_probability``, a failed switch
        that ends the arrangement, has no setting here: draw a switch
        that can fail as a block of its own.)
    dormancy_factor : float, optional
        On standby only: how fast the block ages while idle, as a
        fraction of the clock, from 0 (cold standby, the default: it
        neither ages nor can fail while idle) to 1 (hot standby: idle, it
        ages and can fail as if running). In between it is warm standby:
        idle for ``d`` it ages ``dormancy_factor * d`` on its life (for an
        exponential life of rate ``l``, it fails while idle at rate
        ``dormancy_factor * l``), as a ``StandbyModel``'s spares do. A
        failure while idle is found when the block is called on, which it
        then cannot answer.

    Raises
    ------
    ValueError
        If ``state`` is not one of the four, ``covariates`` is not a
        non-empty vector of finite numbers, ``model`` is a probability of
        failing, ``covariates`` come with a ``model`` that is not a
        ``RegressionNode`` with fixed covariates of their length,
        ``start_probability`` or ``dormancy_factor`` is not a number from 0
        to 1, or either is given for a block not on standby.
    TypeError
        If ``model`` is not a model with a survival function, or is a
        surpyval distribution itself.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import BlockSetting
    >>> cold = BlockSetting(state="standby")
    >>> cold.start_probability, cold.dormancy_factor
    (1.0, 0.0)
    >>> warm = BlockSetting(state="standby", dormancy_factor=0.1)
    >>> BlockSetting(covariates=[1.2, 40]).covariates
    (1.2, 40.0)
    >>> start_up = BlockSetting(model=surv.Weibull.from_params([40.0, 0.8]))
    >>> start_up.state
    'working'
    """

    state: str = WORKING
    covariates: Optional[Tuple[float, ...]] = None
    model: Any = None
    start_probability: float = 1.0
    dormancy_factor: float = 0.0

    def __post_init__(self):
        for field, value in _checked(self).items():
            object.__setattr__(self, field, value)


def _checked(setting: BlockSetting) -> Dict[str, Any]:
    """Each field of ``setting`` checked and in its stored form (the one
    place a ``BlockSetting``'s fields are checked)."""
    one_of("state", setting.state, STATES)
    covariates = setting.covariates
    if covariates is not None:
        try:
            values = real_array(covariates, "covariates")
        except TypeError as error:
            raise ValueError(str(error)) from None
        if (
            values.ndim > 1
            or values.size == 0
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "covariates must be a vector of finite numbers, got "
                f"{covariates!r}."
            )
        covariates = tuple(float(v) for v in np.atleast_1d(values))
    model = setting.model
    if model is not None:
        _check_phase_model(model, covariates)
    standby: Dict[str, float] = {}
    for field, default in (
        ("start_probability", 1.0),
        ("dormancy_factor", 0.0),
    ):
        value = getattr(setting, field)
        if not (is_number(value) and 0.0 <= float(value) <= 1.0):
            raise ValueError(
                f"{field} must be a number from 0 to 1, got {value!r}."
            )
        if float(value) != default and setting.state != STANDBY:
            raise ValueError(
                f"{field} is for a block on standby; this block is "
                f"{setting.state!r}: give state='standby' too."
            )
        standby[field] = float(value)
    return {
        "state": setting.state,
        "covariates": covariates,
        "model": model,
        **standby,
    }


def _check_phase_model(model, covariates) -> None:
    """Raise if ``model`` cannot be a block's model in a phase, whatever
    the block (``covariates`` given with it, or None); the node's own
    checks follow when the mission is made (:func:`phase_model`)."""
    from repyability.rbd.regression_node import RegressionNode

    what = "The model of a BlockSetting"
    no_distribution(model, what)
    if not callable(getattr(model, "sf", None)):
        raise TypeError(
            f"{what} is {model!r}, which has no survival function (sf): "
            "give a life model, such as a surpyval distribution "
            "(surpyval.Weibull.from_params([alpha, beta])) or a "
            "RegressionNode."
        )
    if is_fixed_probability(model):
        raise ValueError(
            f"{what} is a probability of failing, not a life: a block's "
            "age is carried from phase to phase, and a probability has no "
            "age to carry. Give a distribution of its life in the phase; "
            "that of a block which fails with probability p each time the "
            "phase calls on it (demands) is counted in demands, "
            "surpyval.Exponential.from_params([-ln(1 - p)])."
        )
    if covariates is None:
        return
    if not isinstance(model, RegressionNode) or model.covariates is None:
        raise ValueError(
            f"{what} comes with covariates, which set a regression "
            "model's covariates, but the model is not a RegressionNode "
            "with fixed covariates: give the model alone, or a "
            "RegressionNode(model, covariates=...) to run at these "
            "covariates."
        )
    if len(covariates) != len(model.covariates):
        raise ValueError(
            f"{what} takes {len(model.covariates)} covariate(s); the "
            f"setting gives {len(covariates)}."
        )


def setting_to_dict(
    setting: BlockSetting, saving: bool = False
) -> Dict[str, Any]:
    """A ``BlockSetting`` as plain data, for a mission's summary: its
    state and covariates, and its model, when given, in its saved form
    (``serialisation.serialise_model``), or as its ``repr`` where it has
    none; ``saving`` (for a mission's ``to_dict``, which
    ``setting_from_dict`` reads back) raises instead."""
    from repyability.rbd._model_utils import SAVE_ERRORS
    from repyability.rbd.serialisation import serialise_model

    out: Dict[str, Any] = {
        "state": setting.state,
        "covariates": (
            None if setting.covariates is None else list(setting.covariates)
        ),
    }
    if setting.state == STANDBY:
        out["start_probability"] = setting.start_probability
        out["dormancy_factor"] = setting.dormancy_factor
    if setting.model is not None:
        try:
            out["model"] = serialise_model(setting.model)
        except SAVE_ERRORS:
            if saving:
                raise
            out["model"] = repr(setting.model)
    return out


def settings_to_dict(phase: "MissionPhase") -> Dict[Hashable, Dict[str, Any]]:
    """Each block that ``phase`` sets or calls on, as plain data for a
    mission's summary: its setting (``setting_to_dict``), and its
    ``"demands"`` where the phase gives them."""
    out = {
        node: setting_to_dict(setting)
        for node, setting in phase.blocks.items()
    }
    for node, count in phase.demands.items():
        out.setdefault(node, setting_to_dict(_DEFAULT))["demands"] = count
    return out


def setting_from_dict(d: Mapping[str, Any]) -> BlockSetting:
    """The ``BlockSetting`` that ``setting_to_dict(..., saving=True)``
    saved."""
    from repyability.rbd.serialisation import deserialise_model

    model = d.get("model")
    return BlockSetting(
        state=d["state"],
        covariates=d.get("covariates"),
        model=None if model is None else deserialise_model(model),
        start_probability=d.get("start_probability", 1.0),
        dormancy_factor=d.get("dormancy_factor", 0.0),
    )


@dataclasses.dataclass(frozen=True)
class MissionPhase:
    """One phase of a mission drawn as one diagram (see
    [`PhasedMission.from_diagram`][repyability.PhasedMission.from_diagram]).

    Parameters
    ----------
    name : Hashable
        The phase's name, distinct within the mission.
    duration : float
        How long the phase lasts: finite, and not negative (a phase of no
        duration needs its structure working at that instant).
    blocks : dict, optional
        For some blocks (by node name), how each behaves in this phase: a
        state name (``"working"``, ``"standby"``, ``"guaranteed"``,
        ``"not_needed"``) or a [`BlockSetting`][repyability.BlockSetting].
        A block not named is ``"working"``, at its node's covariates. The
        order matters for standby blocks: they are started in this order
        when the structure needs them.
    k : dict, optional
        For some k-out-of-n nodes, the number of their inputs that must
        work in this phase (by default, the diagram's).
    demands : dict, optional
        For some blocks (by node name), how many times the phase calls on
        the block (a gear lowered once, a valve stroked three times): a
        whole number, 0 or more. The block is then used by its demands,
        not by the phase's time. One whose model is a probability of
        failing (``surpyval.FixedEventProbability``) fails with it at each
        demand, so ``n`` leave it working with ``(1 - p) ** n``; one whose
        model is a life counted in demands ages by ``n``, and survives
        them with ``R(a + n) / R(a)`` from the ``a`` it has met. With 0
        the block neither ages nor can fail in the phase. A block not
        named wears with the phase's time, so a life counted in demands
        needs its 0 in a phase that does not call on the block; but a
        probability that some phase calls on is of each demand in every
        phase, and a phase that does not name the block makes none.
        Demands are spread evenly over the phase, which matters only to
        what depends on the time within it. See the [phased missions
        guide](../guide/phased-missions.md) for blocks called on that are
        on standby, guaranteed, repaired or at covariates of the phase.

    Raises
    ------
    ValueError
        If the duration is not a finite number at least 0, a block's
        setting is neither a state name nor a ``BlockSetting``, a vote
        count is not a whole number of at least 1, or a block's demands
        are not a whole number of at least 0.

    Examples
    --------
    >>> from repyability import MissionPhase
    >>> phase = MissionPhase("take-off", 0.2, blocks={"apu": "standby"})
    >>> phase.blocks["apu"].state
    'standby'
    >>> approach = MissionPhase("approach", 0.4, demands={"gear": 1})
    >>> approach.demands
    {'gear': 1}
    """

    name: Hashable
    duration: float
    blocks: Mapping[Hashable, Any] = dataclasses.field(default_factory=dict)
    k: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    demands: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        duration = self.duration
        if not (is_number(duration) and 0.0 <= float(duration) < np.inf):
            raise ValueError(
                f"Phase {self.name!r}: the duration must be a finite number, "
                f"not negative, got {duration!r}."
            )
        object.__setattr__(self, "duration", float(duration))
        blocks: Dict[Hashable, BlockSetting] = {}
        for node, setting in dict(self.blocks or {}).items():
            if isinstance(setting, str):
                setting = BlockSetting(state=setting)
            if not isinstance(setting, BlockSetting):
                raise ValueError(
                    f"Phase {self.name!r}: the setting of block {node!r} "
                    "must be a state name or a BlockSetting, got "
                    f"{setting!r}."
                )
            blocks[node] = setting
        object.__setattr__(self, "blocks", blocks)
        votes: Dict[Hashable, int] = {}
        for node, count in dict(self.k or {}).items():
            if not (
                is_number(count) and float(count) == int(count) and count >= 1
            ):
                raise ValueError(
                    f"Phase {self.name!r}: the vote count of node {node!r} "
                    f"must be a whole number of at least 1, got {count!r}."
                )
            votes[node] = int(count)
        object.__setattr__(self, "k", votes)
        demands: Dict[Hashable, int] = {}
        for node, count in dict(self.demands or {}).items():
            what = f"Phase {self.name!r}: the demands on block {node!r}"
            try:
                demands[node] = whole_number(count, what, minimum=0)
            except ValueError as error:
                raise ValueError(
                    f"{error} They are how many times the phase calls on "
                    "the block. The chance that it fails each time is its "
                    "node's model (surpyval.FixedEventProbability."
                    "from_params(p)); a block that fails on demand and also "
                    "wears with time is drawn as two in series, one for "
                    "each."
                ) from None
        object.__setattr__(self, "demands", demands)

    def setting(self, node: Hashable) -> BlockSetting:
        """The setting of block ``node`` in this phase (working, on its
        node's model at its covariates, when not named).

        Parameters
        ----------
        node : Hashable
            The block's name in the diagram.
        """
        return self.blocks.get(node, _DEFAULT)

    def standby_order(self, nodes) -> List[Hashable]:
        """Those of ``nodes`` on standby in this phase, in the order they
        are called on: the order ``blocks`` names them.

        Parameters
        ----------
        nodes : iterable of Hashable
            The blocks to choose from.
        """
        named = set(nodes)
        return [
            node
            for node, setting in self.blocks.items()
            if node in named and behaviour(setting).standby
        ]


_DEFAULT = BlockSetting()


class Behaviour(NamedTuple):
    """How a block behaves in a phase, read from its setting."""

    #: Whether the phase's structure looks at it (else taken as working).
    in_structure: bool
    #: Whether it is idle until the structure needs it (cold standby).
    standby: bool
    #: Whether it spends hazard while it runs (not when guaranteed).
    spends: bool
    #: Its covariates in the phase, or None for its node's.
    covariates: Optional[Tuple[float, ...]]
    #: Its life model in the phase, or None for its node's.
    model: Any
    #: On standby: the probability that it starts when called on.
    switching: float
    #: On standby: how fast it ages while idle (0: not at all).
    dormancy_factor: float


def behaviour(setting: BlockSetting) -> Behaviour:
    """How a block with ``setting`` behaves in its phase: the one place a
    setting's fields are read."""
    return Behaviour(
        in_structure=setting.state != NOT_NEEDED,
        standby=setting.state == STANDBY,
        spends=setting.state != GUARANTEED,
        covariates=setting.covariates,
        model=setting.model,
        switching=setting.start_probability,
        dormancy_factor=setting.dormancy_factor,
    )


# ----------------------------------------------------------------------
# A block's running clock
# ----------------------------------------------------------------------


class Clock:
    """A block's running clock against the mission's time, had the block
    run from the mission's start. Here the two are one: the block wears
    with time in every phase (:class:`DemandClock` is that of a block
    some phase calls on). A phase is given by its number."""

    def used(self, phase: int) -> bool:
        """Whether ``phase`` uses the block at all: where it does not, the
        block neither ages nor can fail."""
        return True

    def begun(self, phase):
        """Whether ``phase`` or one before it uses the block."""
        return True

    def pace(self, phase):
        """How fast it runs in ``phase``, to the mission's time."""
        return 1.0

    def lasting(self, phase: int, moved: np.ndarray) -> np.ndarray:
        """How long of the mission's time it takes to move on by ``moved``
        at its pace in ``phase`` (``inf`` where that does not use the
        block)."""
        return moved

    def span(self, phase: int, start: float, stop: float):
        """What it reads at the start and at the end of ``phase``, which
        runs from ``start`` to ``stop`` of the mission's time."""
        return start, stop

    def read(self, phase, times: np.ndarray) -> np.ndarray:
        """What it reads at the mission's ``times``, each in ``phase``."""
        return times

    def when(self, phase: int, readings: np.ndarray) -> np.ndarray:
        """When in ``phase`` it comes to each of ``readings``, none before
        the phase: past the phase's end if it does not in it."""
        return readings

    def fails(self, life: np.ndarray) -> np.ndarray:
        """When a block that runs from the mission's start has run for its
        ``life`` (past the mission's end if it does not in it)."""
        return life


class DemandClock(Clock):
    """The running clock of a block ``node`` that some of ``phases``
    calls on: it moves on by the demands of a phase that calls on it, and
    by the duration of one that does not name it (in which it wears with
    time). It runs at one pace through a phase, as demands are spread
    evenly over theirs; those of a phase of no duration come at once."""

    def __init__(self, node: Hashable, phases: List[MissionPhase]):
        demands = [phase.demands.get(node) for phase in phases]
        durations = np.array([phase.duration for phase in phases])
        #: How far each phase moves it on.
        self.uses = np.array(
            [d if n is None else n for n, d in zip(demands, durations)],
            dtype=float,
        )
        #: The phases' boundaries, and what it reads at them.
        self.bounds = np.concatenate([[0.0], np.cumsum(durations)])
        self.readings = np.concatenate([[0.0], np.cumsum(self.uses)])
        self._used = np.array([n != 0 for n in demands])
        self._begun = np.logical_or.accumulate(self._used)
        timed = np.array([n is None for n in demands])
        with np.errstate(divide="ignore", invalid="ignore"):
            self._paces = np.where(durations > 0.0, self.uses / durations, 0.0)
            #: The mission's time it takes to move on by one.
            self._each = np.where(self.uses > 0.0, durations / self.uses, 0.0)
        self._paces[timed] = self._each[timed] = 1.0

    def used(self, phase: int) -> bool:
        return bool(self._used[phase])

    def begun(self, phase):
        return self._begun[phase]

    def pace(self, phase):
        """How fast it runs in ``phase``, to the mission's time (0 where
        the demands all come at one instant)."""
        return self._paces[phase]

    def lasting(self, phase: int, moved: np.ndarray) -> np.ndarray:
        if not self._used[phase]:
            return np.full(moved.shape, np.inf)
        return moved * self._each[phase]

    def span(self, phase: int, start: float, stop: float):
        return self.readings[phase], self.readings[phase + 1]

    def read(self, phase, times: np.ndarray) -> np.ndarray:
        since = times - self.bounds[phase]
        return np.where(
            times >= self.bounds[phase + 1],
            self.readings[phase + 1],
            self.readings[phase] + since * self._paces[phase],
        )

    def _reached(self, phase, readings: np.ndarray) -> np.ndarray:
        """When it comes to ``readings``, each within ``phase``."""
        moved = readings - self.readings[phase]
        return np.clip(
            self.bounds[phase] + moved * self._each[phase],
            self.bounds[phase],
            self.bounds[phase + 1],
        )

    def when(self, phase: int, readings: np.ndarray) -> np.ndarray:
        out = np.full(readings.shape, np.inf)
        here = readings <= self.readings[phase + 1]
        if self._used[phase]:
            out[here] = self._reached(phase, readings[here])
        return out

    def fails(self, life: np.ndarray) -> np.ndarray:
        # In the first phase by whose end it has run that far; a unit dead
        # on arrival, in the first to use it at all.
        phase = np.where(
            life > 0.0,
            np.searchsorted(self.readings[1:], life, "left"),
            np.searchsorted(self.readings[1:], life, "right"),
        )
        out = np.full(life.shape, np.inf)
        here = phase < len(self.uses)
        out[here] = self._reached(phase[here], life[here])
        return out


# ----------------------------------------------------------------------
# A block's life on its running clock
# ----------------------------------------------------------------------


def _probability(model) -> Optional[float]:
    """The probability of failing that a block's ``model`` is, or None if
    it is a life."""
    from repyability.rbd.helper_classes import PerfectUnreliability

    if is_fixed_probability(model) or model is PerfectUnreliability:
        return float(np.ravel(model.ff(1.0))[0])
    return None


def on_demand(
    models: Dict[Hashable, Any], phases: List[MissionPhase]
) -> Tuple[Dict[Hashable, Any], List[MissionPhase]]:
    """The blocks' ``models`` and the ``phases`` with each block that
    fails on demand (its model a probability of failing, and some phase
    calling on it) written out as what it is: a life counted in demands,
    each of which spends the hazard ``-ln(1 - p)``, so that it survives
    ``n`` with ``(1 - p) ** n`` (a probability of 0 or 1, which no number
    of demands changes, is such a life itself); and a demand of 0 in each
    phase that does not name it, as a probability does not wear with
    time."""
    import surpyval as surv

    lives: Dict[Hashable, Any] = {}
    for node, model in models.items():
        p = _probability(model)
        if p is None or not any(node in phase.demands for phase in phases):
            continue
        lives[node] = (
            surv.Exponential.from_params([-math.log1p(-p)])
            if 0.0 < p < 1.0
            else model
        )
    if not lives:
        return models, phases
    none = dict.fromkeys(lives, 0)
    return {**models, **lives}, [
        dataclasses.replace(phase, demands={**none, **phase.demands})
        for phase in phases
    ]


def instant_demands(phases: List[MissionPhase]) -> Optional[MissionPhase]:
    """The first of ``phases`` that has no duration and calls on a block,
    so that its demands all come at one instant; None if none does."""
    for phase in phases:
        if phase.duration == 0.0 and any(phase.demands.values()):
            return phase
    return None


def _jump(model, ages: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The cumulative hazard of the life ``model`` just before each of the
    ``ages``, and at it: 0 before a unit is put to work, and all that there
    is at ``inf``, by which every unit has failed."""
    just_before = np.maximum(np.nextafter(ages, -np.inf), 0.0)
    return (
        np.where(ages > 0.0, model_hazard(model, just_before), 0.0),
        np.where(ages < np.inf, model_hazard(model, ages), np.inf),
    )


def _inverse(model, target: np.ndarray) -> np.ndarray:
    """The ages at which the life ``model`` has spent ``target``."""
    from repyability.rbd.regression_node import _inverse_hazard

    return _inverse_hazard(lambda t: model_hazard(model, t), target)


def fails_from(model, age: float, budget: np.ndarray) -> np.ndarray:
    """The ages at which units of the life ``model`` that work at ``age``
    fail, each once it has spent its ``budget`` of the cumulative hazard
    from then on. One past the end of its life fails at once."""
    spent = float(model_hazard(model, age))
    if np.isposinf(spent):
        return np.full(budget.shape, float(age))
    return np.maximum(_inverse(model, spent + budget), age)


def _time_ratio(before, after) -> Optional[float]:
    """The factor by which a block's age is rescaled, carried from the
    model ``before`` to ``after``: where both are one fitted regression
    model (the same object) at fixed covariates, of a family whose
    covariates rescale time (accelerated failure time or life), the ratio
    of their time scales; where both are one surpyval equivalent-scale
    model at two usage rates (``model.at_usage(r)``, a
    ``LifeAtUsage``), the ratio of their accelerations, ``(1 + k r1) /
    (1 + k r2)``, so that the block keeps the age it has worn on the
    combined clock; None otherwise, the age then kept, with the hazard
    left to spend.

    Raises
    ------
    ValueError
        If they are one regression model at two covariate vectors of a
        family whose covariates neither rescale time nor act on its
        hazard or odds, so that there is no age to carry.
    """
    from surpyval.univariate.regression.kinds import (
        ACCELERATED_FAILURE_TIME,
        ACCELERATED_LIFE,
        ADDITIVE_HAZARD,
        PROPORTIONAL_HAZARD,
        PROPORTIONAL_ODDS,
    )

    from repyability.rbd.regression_node import RegressionNode

    ratio = _usage_ratio(before, after)
    if ratio is not None:
        return ratio
    if not (
        isinstance(before, RegressionNode)
        and isinstance(after, RegressionNode)
        and before.covariates is not None
        and after.covariates is not None
        and before.model is after.model
    ):
        return None
    kind = getattr(before.model, "kind", None)
    if kind in (ACCELERATED_FAILURE_TIME, ACCELERATED_LIFE):
        # Each model's quantile is the baseline's over its rate, so their
        # ratio is the ratio of the rates, at any probability.
        half = np.array([0.5])
        return float(after._quantiles(half)[0] / before._quantiles(half)[0])
    if kind in (PROPORTIONAL_HAZARD, ADDITIVE_HAZARD, PROPORTIONAL_ODDS):
        return None
    raise ValueError(
        "its covariates change between phases, and its age is carried "
        "from one phase to the next only for a proportional-hazards, "
        "additive-hazards, proportional-odds, accelerated-failure-time or "
        f"accelerated-life model; its model is {kind!r}."
    )


def _usage_ratio(before, after) -> Optional[float]:
    """``(1 + k r1) / (1 + k r2)`` where ``before`` and ``after`` are one
    equivalent-scale model at the usage rates ``r1`` and ``r2``: a block
    used at ``r1`` for ``h`` units of the first clock has worn ``h (1 + k
    r1)`` units of the combined clock, which at ``r2`` is that over ``1 +
    k r2`` units of the first. None for anything else."""
    from surpyval import LifeAtUsage

    if not (
        isinstance(before, LifeAtUsage)
        and isinstance(after, LifeAtUsage)
        and before.model is after.model
    ):
        return None
    return float(before.acceleration / after.acceleration)


def _carried(before, after, age):
    """The age ``age`` on the model ``before``, on ``after``'s clock."""
    if before is after:
        return age
    ratio = _time_ratio(before, after)
    return age if ratio is None else age * ratio


class PhasedLife:
    """A block's life on its running clock where that clock runs through
    the whole mission (it is never on standby): in phase ``j``, which
    starts at the clock's ``s_j`` and moves it on by ``durations[j]``, the
    phase's model ``M_j``, entered at the age ``e_j`` on its clock
    (carried from the phase before, see ``_carried``) with ``S_j`` spent
    before, so that its cumulative hazard at ``t`` is ``S_j + H_j(e_j + t
    - s_j) - H_j(e_j)``. The first of the models is that of the mission's
    phase number ``first``, the first to use the block, and its is
    ``H_0(t)``: a unit may be dead on arrival. After the last phase it
    runs on the last phase's model. One that a phase puts on a life that
    has ended by its age fails as the phase begins, just past ``s_j``."""

    def __init__(
        self,
        models: List[Any],
        starts: Sequence[float],
        durations: Sequence[float],
        first: int = 0,
    ):
        self.models, self.first = list(models), first
        self.starts = np.asarray(starts, dtype=float)
        self._entered, self._spent, self._base = [0.0], [0.0], [0.0]
        for j in range(1, len(self.models)):
            before, after = self.models[j - 1], self.models[j]
            left = self._entered[-1] + durations[j - 1]
            self._spent.append(float(self._by(j - 1, left)))
            self._entered.append(_carried(before, after, left))
            self._base.append(float(model_hazard(after, self._entered[-1])))

    def _by(self, j: int, ages) -> np.ndarray:
        """The hazard spent by the ``ages`` on its model number ``j``."""
        if np.isposinf(self._base[j]):
            return np.full(np.shape(ages), np.inf)
        spent = model_hazard(self.models[j], ages) - self._base[j]
        return self._spent[j] + spent

    def _ages(self, j: int, x) -> np.ndarray:
        """The ages on its model number ``j`` at the clock's ``x``."""
        return self._entered[j] + (x - self.starts[j])

    def on(self, phase: int, *readings) -> Tuple[Any, ...]:
        """The model of the mission's ``phase``, and the ages on it at the
        clock's ``readings``: one that never works, where all of its life is
        spent as the phase begins."""
        from repyability.rbd.helper_classes import PerfectUnreliability

        j = max(phase - self.first, 0)
        ended = np.isposinf(self._spent[j])
        model = PerfectUnreliability if ended else self.models[j]
        return (model, *(self._ages(j, x) for x in readings))

    def Hf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        phase = np.searchsorted(self.starts, x, side="left") - 1
        phase = np.clip(phase, 0, len(self.models) - 1)
        out = np.empty(x.shape)
        for j in np.unique(phase):
            at = phase == j
            out[at] = self._by(j, self._ages(j, x[at]))
        return out

    def _draw(self, u: np.ndarray) -> np.ndarray:
        """The lifetimes of the uniforms ``u``: the times at which the
        cumulative hazard reaches ``-log(1 - u)``."""
        from repyability.rbd.regression_node import _inverse_hazard

        u = np.asarray(u, dtype=float)
        with np.errstate(divide="ignore"):
            target = -np.log1p(-u)
        return _inverse_hazard(self.Hf, target)

    def random(self, size: int) -> np.ndarray:
        return self._draw(np.random.uniform(size=size))

    def _row_sampler(self) -> RowSampler:
        return RowSampler(
            1, lambda u: self._draw(np.ascontiguousarray(u[:, 0]))
        )

    def __repr__(self) -> str:
        return f"PhasedLife({self.models!r})"


class Life(NamedTuple):
    """A block's life through the mission: one model on its running clock
    (``per_phase`` None: its node's, a phase's, or a :class:`PhasedLife`),
    or one per phase (a block on standby whose model changes), each on the
    block's age as that phase's model reads it; and that clock, against
    the mission's time."""

    model: Any
    per_phase: Optional[List[Any]] = None
    clock: Clock = Clock()

    def new(self, phase):
        """Whether no phase before ``phase`` has used the block, which it
        may then find dead on arrival."""
        before = np.maximum(np.asarray(phase) - 1, 0)
        return (np.asarray(phase) == 0) | ~np.asarray(self.clock.begun(before))

    def _aged(self, phase, *readings) -> Tuple[Any, ...]:
        """The model of ``phase``, and the ages on it of a block that has run
        from the start at the clock's ``readings``."""
        if isinstance(self.model, PhasedLife):
            return self.model.on(phase, *readings)
        return (self.at(phase), *readings)

    def during(self, phase, start, end, times):
        """The probabilities that the block, which runs and works as
        ``phase`` begins, still works at ``times`` in it, and that it has
        failed by then, each worked out as itself (``from_age``); the phase
        from ``start`` to ``end`` of the mission's time. ``phase`` may be
        an array of phases, each with its start, end and time."""
        if isinstance(self.model, PhasedLife) and np.ndim(phase):
            each = [self.during(*of) for of in zip(phase, start, end, times)]
            return tuple(np.array(chances) for chances in zip(*each))
        begun, _ = self.clock.span(phase, start, end)
        now = self.clock.read(phase, times)
        return from_age(*self._aged(phase, begun, now), new=self.new(phase))

    def density(
        self, phase: int, start: float, end: float, times: np.ndarray
    ) -> np.ndarray:
        """The density of the block's failure at ``times`` in ``phase``, for
        one that works as it begins (as ``during`` takes them): its model's
        at what its clock reads, at the clock's pace."""
        from repyability.rbd._measures import density_from

        pace = self.clock.pace(phase)
        if not pace > 0.0:
            return np.zeros(times.shape)
        begun, _ = self.clock.span(phase, start, end)
        now = self.clock.read(phase, times)
        model, age, by = self._aged(phase, begun, now)
        new = bool(self.new(phase))
        return pace * density_from(model, age, by, new=new)

    def require_told(self, who: str, sure: Sequence[bool], starts) -> None:
        """Refuse a block (``who`` names it) that a phase in which it is
        ``sure`` to survive takes to an age at which what it has left cannot
        be told (``_model_utils.require_told``), if a later one uses it; the
        phases start, and the last ends, at ``starts`` of the mission's
        time."""
        for j in range(len(sure)):
            if not sure[j] or all(sure[j:]) or not self.clock.used(j):
                continue
            span = self.clock.span(j, starts[j], starts[j + 1])
            model, first, age = self._aged(j, *span)
            require_told(model, first, age, who)

    def knots(self) -> np.ndarray:
        """The mission's times at which to split an integral of its
        values: those of its models' knots."""
        from repyability.rbd._mean_lifetime import model_knots

        return self._times_of(model_knots)

    def kinks(self) -> np.ndarray:
        """Those of ``knots`` at which its values may bend or jump."""
        from repyability.rbd._mean_lifetime import model_kinks

        return self._times_of(model_kinks)

    def _times_of(self, ages: Callable[[Any], np.ndarray]) -> np.ndarray:
        """When the block, run from the mission's start, comes to the
        ``ages`` of each of its models."""
        found = [ages(model) for model in self.models()]
        return self.clock.fails(np.concatenate([np.empty(0), *found]))

    def at(self, phase: int):
        """The model of the block's life in ``phase``."""
        return self.model if self.per_phase is None else self.per_phase[phase]

    def models(self) -> List[Any]:
        """The models the block's life is made of, one per phase where they
        change."""
        if self.per_phase is not None:
            return list(self.per_phase)
        if isinstance(self.model, PhasedLife):
            return self.model.models
        return [self.model]

    def spent(
        self, phase: int, age: np.ndarray, fresh: np.ndarray
    ) -> np.ndarray:
        """The hazard that the block has spent by its ``age`` on the model of
        ``phase``: none where it is ``fresh``, no phase having run it."""
        return np.where(fresh, 0.0, model_hazard(self.at(phase), age))

    def through(
        self, phase: int, first: np.ndarray, last: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The probabilities that the block, working at each of the ages
        ``first``, still works at ``last`` on the model of ``phase``, and
        that it has failed by then (``from_age``)."""
        return from_age(self.at(phase), first, last)

    def fails_at(self, age: float, u: np.ndarray) -> np.ndarray:
        """The ages at which blocks that work at ``age``, on the model of the
        first phase, fail, from uniforms ``u`` in [0, 1): where each has
        spent an exponential budget (``fails_from``)."""
        return fails_from(self.at(0), age, -np.log1p(-u))

    def budget(
        self, phase: int, end: np.ndarray, place: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """The hazard on the model of ``phase`` at which a block that fails
        at the age ``end`` has spent its budget. Where many units fail at
        that one age (``shared``), the hazard jumps there, and ``place``, a
        uniform, says where in the jump the budget ends."""
        before, reached = _jump(self.at(phase), end)
        if place is None:
            return reached
        with np.errstate(invalid="ignore"):
            within = np.log1p(place * np.expm1(before - reached))
        return np.where(before < reached, before - within, reached)

    def shared(self, never: bool) -> bool:
        """Whether many units of the block may fail at one age: at 0, dead
        on arrival, at the end of a life that is fixed, or, if ``never`` is
        asked after too, never."""
        from repyability.rbd._mean_lifetime import model_kinks

        ends = [0.0, np.inf] if never else [0.0]
        for model in self.models():
            before, reached = _jump(model, np.append(model_kinks(model), ends))
            if (np.exp(-before) > np.exp(-reached)).any():
                return True
        return False

    def carried(self, phase: int) -> bool:
        """Whether the hazard that the block has left to spend is carried from
        the model of the phase before to another in ``phase`` (``carry``):
        in the first phase, from the last of the mission before."""
        if self.per_phase is None:
            return False
        before, after = self.at(phase - 1), self.at(phase)
        return before is not after and _time_ratio(before, after) is None

    def carry(
        self,
        phase: int,
        age: np.ndarray,
        end: np.ndarray,
        fresh: np.ndarray,
        place: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The block's age and the age at which it fails, in phase
        ``phase - 1``'s model, carried to phase ``phase``'s: rescaled by
        the ratio of the two models' time scales where they are one
        regression model whose covariates rescale time or one
        equivalent-scale model at two usage rates (see ``_time_ratio``),
        and otherwise the same age, with the hazard left to spend carried
        over (``fresh`` and ``place`` as ``spent`` and ``budget`` take
        them)."""
        before, after = self.at(phase - 1), self.at(phase)
        if before is after:
            return age, end
        ratio = _time_ratio(before, after)
        if ratio is not None:
            return age * ratio, end * ratio
        used, base = (self.spent(j, age, fresh) for j in (phase - 1, phase))
        with np.errstate(invalid="ignore"):
            left = self.budget(phase - 1, end, place) - used
        # (One past the end of its life on either fails at once.)
        ended = np.isposinf(used) | np.isposinf(base)
        ends = _inverse(after, np.where(ended, 0.0, base + left))
        return age, np.where(ended, age, ends)

    def spare(
        self,
        phase: int,
        ages: Tuple[np.ndarray, np.ndarray],
        end: np.ndarray,
        fresh: np.ndarray,
        place: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """The age at which a block that would fail at ``end`` does, once
        ``phase``, which takes it from the first of the ``ages`` to the
        second, has guaranteed it: what it spends there does not count
        (``fresh`` and ``place`` as ``spent`` and ``budget`` take them). One
        past the end of all its life fails as the phase is over."""
        first, last = ages
        begun = self.spent(phase, first, fresh)
        over = model_hazard(self.at(phase), last)
        moved = np.isfinite(end) & (over > begun)
        out = end.copy()
        if moved.any():
            uniform = None if place is None else place[moved]
            target = self.budget(phase, end[moved], uniform)
            target += over[moved] - begun[moved]
            # Not before the phase's end: rounding cannot fail it in it.
            out[moved] = np.where(
                np.isfinite(over[moved]),
                np.maximum(_inverse(self.at(phase), target), last[moved]),
                last[moved],
            )
        return out


def phase_model(node: Hashable, model: Any, phase: MissionPhase) -> Any:
    """The life model of block ``node`` (its node's model ``model``) in
    ``phase``: the phase's model, checked against the node
    (``_overrides.checked_override``), or the node's; at the phase's
    covariates, if given (a ``RegressionNode`` at them).

    Raises
    ------
    ValueError
        If the phase's model is not one the node could have been given,
        or the block is given covariates and its model is not a
        ``RegressionNode`` with fixed covariates, or they are not as many
        as it was fitted with.
    """
    from repyability.rbd._overrides import checked_override
    from repyability.rbd.regression_node import RegressionNode

    how = behaviour(phase.setting(node))
    life = model
    if how.model is not None:
        life = checked_override(
            node,
            model,
            how.model,
            label=f"The model of block {node!r} in phase {phase.name!r}",
        )
    if how.covariates is None:
        return life
    if not isinstance(life, RegressionNode) or life.covariates is None:
        raise ValueError(
            f"Block {node!r} is given covariates in phase {phase.name!r}, "
            "but its model is not a RegressionNode with fixed covariates, "
            "so there are no covariates to set: give the block a "
            "RegressionNode(model, covariates=...) in the diagram."
        )
    if len(how.covariates) != len(life.covariates):
        raise ValueError(
            f"Block {node!r}: its covariates in phase {phase.name!r} are "
            f"{len(how.covariates)} numbers, but its model takes "
            f"{len(life.covariates)}."
        )
    if how.covariates == tuple(float(v) for v in life.covariates):
        return life
    return RegressionNode(life.model, covariates=list(how.covariates))


def life_of(
    node: Hashable,
    model: Any,
    phases: List[MissionPhase],
    starts: Sequence[float],
) -> Life:
    """The life of block ``node`` (its node's model ``model``, as
    :func:`on_demand` gives it) through the ``phases`` that start at
    ``starts``: each phase's model (:func:`phase_model`), one object for
    the phases whose models are the same, so that nothing is carried
    between them; and its running clock, a :class:`DemandClock` where a
    phase calls on it.

    Raises
    ------
    ValueError
        As :func:`phase_model`; or if the block's models change between
        phases and its node's model is a probability of failing, or one
        regression model of a family that carries no age is set at other
        covariates; or a phase calls on a block whose model is made of
        probabilities of failing (a nested diagram of them, say).
    """
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD

    durations: Sequence[float] = [phase.duration for phase in phases]
    clock = Clock()
    if any(node in phase.demands for phase in phases):
        if NonRepairableRBD._model_is_fixed(model) and (
            _probability(model) is None
        ):
            raise ValueError(
                f"Block {node!r} is called on by the mission's phases "
                f"(demands), and its model, a {type(model).__name__}, is "
                "made of probabilities of failing: each of its parts may "
                "fail each time it is called on. Draw them as blocks of "
                "the diagram, and give each its demands."
            )
        clock = called = DemandClock(node, phases)
        starts = called.readings[:-1].tolist()
        durations = called.uses.tolist()
    models: List[Any] = []
    for phase in phases:
        given = phase_model(node, model, phase)
        same = [m for m in models if NonRepairableRBD._same_model(m, given)]
        models.append(same[0] if same else given)
    if all(m is models[0] for m in models):
        return Life(models[0], clock=clock)
    if is_fixed_probability(model):
        raise ValueError(
            f"The model of block {node!r} is a probability of failing, which "
            "has no age to carry from phase to phase: give the block a "
            "distribution of its life to set its model by phase."
        )
    for j in range(1, len(models)):
        try:
            _carried(models[j - 1], models[j], 0.0)
        except ValueError as error:
            raise ValueError(f"Block {node!r}: {error}") from None
    if not any(behaviour(p.setting(node)).standby for p in phases):
        first = next((j for j in range(len(phases)) if clock.used(j)), 0)
        whole = PhasedLife(
            models[first:], starts[first:], durations[first:], first
        )
        return Life(whole, clock=clock)
    return Life(models[0], models, clock)
