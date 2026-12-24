"""Repair during a phased mission's phases (see ``PhasedMission``): the
repaired blocks' part in its simulation (``_mission_runs``), and the
checks of its ``repairability``.

A block with a repair model is under repair from the moment it fails, for
a time drawn from that model, and is then as good as new, on a new life
drawn from its life model, whatever phase the mission is in by then (a
repair goes on through the phases' boundaries). A block that a phase calls
on runs through its lives by its demands (``_mission_settings.Clock``),
missing those that come while it is under repair. Every block is repaired
on its own; there are no crews to wait for. The other blocks fail once, as
in any mission.

A block that fails idle on standby (warm) does so unseen: its repair
starts when it is found, as it is called on or as a phase starts that
runs it. One that fails to start is under repair from then.

Back from its repair, a block on standby in the phase is idle again, with
a new chance of starting. Any other runs again at once, unless a block on
standby has been started in the phase and is running in its place (the
diagram needs that one now, and would not with this one running): that one
runs on until it fails or the phase ends, and this one waits, neither
ageing nor failing, until it is called on, before the phase's blocks on
standby, or a phase starts.

With repair a phase's diagram can go down and come back, so the mission
fails at the first instant the diagram of the phase under way is down and
no idle block can make it work, and at a phase's start if it is down then
(a mission does not wait for a repair). Events at one instant are taken in
this order: failures, then a phase's start (its diagram read as the blocks
then stand), then restorations. So a block back exactly when the
structure would fail, or exactly at a boundary where the next phase needs
it, is back too late.

The Markov chain of exponential lives and repairs (``_mission_chain``)
follows the same rules: a change to one goes into the other.
"""

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Mapping,
    Optional,
)

import numpy as np

from repyability.rbd._from_zero import from_zero
from repyability.rbd._mission_settings import behaviour
from repyability.rbd._model_utils import is_fixed_probability
from repyability.rbd._sampling import (
    lifetime_sampler,
    replayed_sampler,
    uniform_column,
)
from repyability.utils.checks import no_distribution

if TYPE_CHECKING:
    from repyability.rbd._mission_runs import PhasePlay, State


def checked(
    repairability, mission, lives: Mapping[Hashable, Any]
) -> Dict[Hashable, Any]:
    """The mission's ``repairability``, each block's model of its repair
    times by name, checked against the mission and its components'
    ``lives`` (the models they fail by, see ``_mission_settings.
    on_demand``).

    Raises
    ------
    ValueError
        If it is not a mapping, names a block that is not a component of
        the mission, is a member of a common-cause group, or has a
        probability of failing for a life.
    TypeError
        If a repair model is not a model of a time (one with ``sf`` and
        ``random``), or is a surpyval distribution itself.
    """
    if repairability is None:
        return {}
    if not isinstance(repairability, Mapping):
        raise ValueError(
            "repairability must be a dict of each repaired block's model "
            f"of its repair times, by the block's name, got {repairability!r}."
        )
    members = {m for group in mission.ccf_groups for m in group.members}
    out: Dict[Hashable, Any] = {}
    for node, model in repairability.items():
        if node in members:
            raise ValueError(
                f"Block {node!r} is a member of a common-cause group, whose "
                "causes fail their members for the rest of the mission: a "
                "repaired block is in no group."
            )
        if node not in mission._given:
            raise ValueError(
                f"repairability names {node!r}, which is not a component "
                "of the mission: a node with a life model in one of its "
                "phases' diagrams."
            )
        if is_fixed_probability(lives[node]):
            raise ValueError(
                f"The model of block {node!r} is a probability of failing, "
                "which has no life to start again after a repair: give a "
                "repaired block a distribution of its life."
            )
        no_distribution(model, f"The repairability of block {node!r}")
        if not (
            callable(getattr(model, "sf", None))
            and callable(getattr(model, "random", None))
        ):
            raise TypeError(
                f"The repairability of block {node!r} must be a model of "
                "its repair times (a surpyval distribution's model, such "
                f"as surv.Exponential.from_params([2.0])), got {model!r}."
            )
        out[node] = from_zero(model)
    return out


def check_settings(repairability, phases) -> None:
    """Refuse the settings (``phases``, a mission drawn as one diagram's)
    that a repaired block cannot take: a life other than its node's, which
    each of its new lives is drawn from."""
    for phase in phases:
        for node, setting in phase.blocks.items():
            how = behaviour(setting)
            if node in repairability and (
                not how.spends
                or how.model is not None
                or how.covariates is not None
            ):
                raise ValueError(
                    f"Phase {phase.name!r} sets the life of block {node!r}, "
                    "which is repaired: a repaired block is working, on "
                    "standby or not needed in a phase, on its node's model, "
                    "which each new life is drawn from."
                )


def _draws(
    model,
    size: int,
    antithetic: bool,
    uniforms: Optional[Callable[[int], np.ndarray]],
) -> np.ndarray:
    """``size`` draws of ``model``, or uniforms if it is None: from numpy's
    global RNG as it stands (in antithetic pairs if asked), or from
    ``uniforms(j)``, its ``j``-th column of uniforms."""
    if model is None:
        return (
            uniform_column(size, antithetic)
            if uniforms is None
            else uniforms(0)
        )
    given = antithetic or uniforms is not None
    sampler = (replayed_sampler if given else lifetime_sampler)(model)
    if sampler is None:
        if given:
            raise NotImplementedError(
                "Antithetic sampling and common random numbers need every "
                "block's draws, its repairs' too, to be replayable from "
                "uniforms (surpyval parametric distributions and the "
                "composite nodes built from them). Give every block such a "
                "model, or draw without them (antithetic=False)."
            )
        return np.asarray(model.random(size), dtype=float)
    if uniforms is not None:
        u = np.column_stack([uniforms(j) for j in range(sampler.width)])
        return np.asarray(sampler.draw(u), dtype=float)
    if antithetic:
        half = np.random.random_sample((size // 2, sampler.width))
        both = np.empty(size)
        both[0::2] = sampler.draw(half)
        both[1::2] = sampler.draw(1.0 - half)
        return both
    u = np.random.random_sample((size, sampler.width))
    return np.asarray(sampler.draw(u), dtype=float)


class Source:
    """Where the missions' repaired blocks take their later lives, their
    repair times and whether they start on demand from: each block's
    ``k``-th, for every mission at once, drawn when first asked for and
    kept, so that the same missions played again (with a block held) meet
    the same draws.

    From numpy's global RNG as it stands (in antithetic pairs if asked),
    in the order the play asks; or, with ``key``, each from a stream of
    its own (common random numbers, see ``_paired``).
    """

    def __init__(
        self,
        mission,
        size: int,
        antithetic: bool = False,
        key: Optional[int] = None,
    ):
        self.mission = mission
        self.size = size
        self.antithetic = antithetic
        self.key = key
        self._kept: Dict[tuple, np.ndarray] = {}

    def _drawn(self, what: str, node: Hashable, k: int, model) -> np.ndarray:
        found = self._kept.get((what, node, k))
        if found is None:
            found = _draws(
                model,
                self.size,
                self.antithetic,
                self._uniforms(what, node, k),
            )
            self._kept[(what, node, k)] = found
        return found

    def _uniforms(
        self, what: str, node: Hashable, k: int
    ) -> Optional[Callable[[int], np.ndarray]]:
        """With a key: the columns of uniforms of block ``node``'s
        ``k``-th life, repair or start (``what``), from its own stream."""
        if self.key is None:
            return None
        from repyability.rbd import _paired

        key, label, size = self.key, f"{what} {k} {node!r}", self.size
        return lambda j: _paired.uniforms(key, label, j, size)

    def life(self, node: Hashable, k: int) -> np.ndarray:
        """Block ``node``'s ``k``-th life after its first, in every
        mission."""
        model = self.mission._lives[node].at(0)
        return self._drawn("life", node, k, model)

    def repair(self, node: Hashable, k: int) -> np.ndarray:
        """How long block ``node``'s repair after its ``k``-th life takes
        (its first life is its 0-th), in every mission."""
        return self._drawn("repair", node, k, self.mission.repairability[node])

    def start(self, node: Hashable, k: int) -> np.ndarray:
        """The uniform of block ``node``'s start on demand on its ``k``-th
        life after its first, in every mission: it starts if this is less
        than its chance."""
        return self._drawn("start", node, k, None)


def replayable(mission) -> None:
    """Raise unless every repair's draws can be replayed from uniforms,
    as common random numbers need."""
    for node, model in mission.repairability.items():
        if replayed_sampler(model) is None:
            raise NotImplementedError(
                "Common random numbers need every block's draws to be "
                "replayable from uniforms (surpyval parametric "
                "distributions and the composite nodes built from them); "
                f"those of the repairs of block {node!r} are not. Give it "
                "such a model, or compare the missions' own "
                "reliability_interval()."
            )


class Repairs:
    """The repaired blocks of ``mission`` in the missions being played,
    their ``state`` (``_mission_runs.State``) and where their draws come
    from."""

    def __init__(self, mission, state: "State", source: Source):
        self.mission = mission
        self.state = state
        self.source = source
        self.nodes: List[Hashable] = [
            node for node in state.end if node in mission.repairability
        ]
        #: How long the repair after each block's life under way takes.
        self.takes = {
            node: np.array(source.repair(node, 0), dtype=float)
            for node in self.nodes
        }
        #: How many lives each has had since its first.
        self.used = {
            node: np.zeros(takes.shape, dtype=int)
            for node, takes in self.takes.items()
        }

    def restore(
        self, now: "PhasePlay", m: np.ndarray, down: np.ndarray
    ) -> np.ndarray:
        """In which of the missions ``m`` a block is back from its repair
        in the phase being played before its structure, as the blocks
        stand, stops working at ``down``: the first back in each is put
        into service again. A failure, and the phase's end, come before a
        block back at the same instant."""
        failed = np.stack([now.times[node][m] for node in self.nodes])
        takes = np.stack([self.takes[node][m] for node in self.nodes])
        # An idle block is not under repair.
        backs = np.where(np.isneginf(failed), np.inf, failed) + takes
        first, when = backs.argmin(axis=0), backs.min(axis=0)
        out = (when < down) & (when < now.stop)
        for i, node in enumerate(self.nodes):
            here = out & (first == i)
            if here.any():
                self._renew(now, node, m[here], when[here])
        return out

    def _renew(
        self, now: "PhasePlay", node: Hashable, m: np.ndarray, t: np.ndarray
    ) -> None:
        """Block ``node`` as good as new at ``t`` in the missions ``m``:
        idle if it is on standby in the phase, or if a block on standby is
        running in its place; else running."""
        idle = now.order.get(node)
        waits = np.zeros(m.size, dtype=bool)
        if idle is not None:
            waits = idle.how.standby | now.replaced(node, m, t)
        end, offset = self.state.end[node], self.state.offset[node]
        used = self.used[node]
        used[m] += 1
        for k in np.unique(used[m]):
            mk = m[used[m] == k]
            end[mk] = self.source.life(node, int(k))[mk]
            self.takes[node][mk] = self.source.repair(node, int(k))[mk]
            if idle is not None and idle.how.switching < 1.0:
                start = self.source.start(node, int(k))[mk]
                idle.passes[mk] = start < idle.how.switching
        clock = self.mission._lives[node].clock
        offset[m] = clock.read(now.j, t)
        runs_to = np.maximum(clock.when(now.j, end[m] + offset[m]), t)
        now.times[node][m] = np.where(waits, -np.inf, runs_to)
        if idle is not None:
            left = clock.lasting(now.j, end[m])
            idle.left[m] = np.where(waits, left, np.nan)
            idle.since[m] = t
            idle.when[m] = np.nan
