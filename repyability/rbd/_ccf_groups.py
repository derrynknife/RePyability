"""A ``RepairableRBD``'s common-cause groups: each cause's rate and timing,
the groups' chains (``_ccf_chain``) over the members' states, in the long
run and over time, and the system worked out with them, conditioned on
module by module (``_ccf_modules.Tabled``) or on every combination of the
groups' members (``_with_ccf_groups``); with the checks that refuse what
the chains cannot take. ``RepairableRBD``'s methods call these.

The components that dependencies tie together (``_tied_chain``) are taken
the same way, as groups of their own beside these
(``RepairableRBD._joint_groups``): what is particular to one kind is in
``_ccf_rates``, ``_group_states`` and ``_groups_over_time``.
"""

from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import (
    _ccf_chain,
    _ccf_modules,
    _ccf_states,
    _curves,
    _long_run,
    _requirements,
    _starts,
    _tied_chain,
)
from repyability.rbd._common import (
    _cdf_values,
    _common_period,
    _constant_rate,
    _fixed_length,
    _safe_mean,
    _squeeze_values,
)
from repyability.rbd._events import (
    _Cause,
)
from repyability.rbd._model_utils import (
    dead_apart,
    distribution_name,
    never_fails,
)
from repyability.rbd._point_availability import chain_due
from repyability.rbd.ccf import Shocks
from repyability.rbd.modular import GraphStructure
from repyability.rbd.node_state import NodeState
from repyability.utils.checks import (
    structure_method,
)

if TYPE_CHECKING:
    pass


def _has_ccf(rbd) -> bool:
    """Whether this RBD, or one nested in it, has common-cause
    groups."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return bool(getattr(rbd, "ccf_groups", ())) or any(
        isinstance(c, RepairableRBD) and _has_ccf(c)
        for c in rbd.components.values()
    )


#: What to give in place of a model that splits its members' failure rate.
_AS_SHOCKS = (
    " A Shocks model, whose causes come at rates of their own, is simulated "
    "with members of any life and maintenance, with availability() or cost()."
)


def _ccf_rates(
    rbd, group
) -> Tuple["_ccf_states.Rates", Optional["_ccf_states.Rates"]]:
    """A common-cause group's members' failure rate, and their repair
    rate (None for hidden failures, found by tests), for its chain
    (see ``_ccf_chain``); for a ``Shocks`` group, whose shocks add to
    its members' own lives, each member's own (tuples, in the group's
    order, see ``_ccf_chain.causes``). Raise if the chain does not
    cover them."""
    where = f"Common-cause group {list(group.members)}"
    shocked = isinstance(group.model, Shocks)
    if rbd._crews_couple():
        raise NotImplementedError(
            f"{where}: with limited repair crews its members wait for "
            "a crew with the other components, which the group's own "
            "chain does not follow (the crews' Markov chain takes the "
            "group in where it works the values out). Estimate the "
            "values by simulation, with availability() or cost()."
        )
    rates = []
    for member in group.members:
        for kinds, what in (
            (rbd._preventive, "scheduled maintenance"),
            (rbd._imperfect, "imperfect repair"),
            (rbd._member_group, "a maintenance group"),
        ):
            if member in kinds:
                raise NotImplementedError(
                    f"{where}: member {member!r} has {what}, which the "
                    "group's chain does not take in."
                    + (
                        " Estimate the values by simulation, with "
                        "availability() or cost()."
                        if shocked
                        else _AS_SHOCKS
                    )
                )
        life = _constant_rate(rbd.components[member].reliability)
        if life is None and shocked:
            raise NotImplementedError(
                f"{where}: with failures that tests find, its chain needs "
                "exponential lives (a constant failure rate), to which its "
                f"shocks add, and the life of member {member!r} is not. "
                "Estimate the values by simulation, with availability() or "
                "cost(), which take members of any lives."
            )
        if life is None:
            raise NotImplementedError(
                f"{where}: its chain needs exponential lives (a constant "
                f"failure rate), and the life of member {member!r} is "
                "not. The simulations need one too, as the rate is "
                "split between the causes." + _AS_SHOCKS
            )
        rates.append(life)
    tested = [member in rbd._inspection for member in group.members]
    if any(tested) and not all(tested):
        raise NotImplementedError(
            f"{where}: some members' failures are hidden and others' "
            "revealed; the group's chain takes one kind. Estimate the "
            "values by simulation, with availability() or cost()."
        )
    # A group that splits its members' rate has alike members (checked
    # where it is given), so one rate.
    lives = tuple(rates) if shocked else set(rates).pop()
    if all(tested):
        # Tests and repairs of no time, a fixed one or an exponential
        # one (#220).
        _ccf_timings(rbd, group)
        for member in group.members:
            _requirements._require_tested_exact(rbd, member)
        if len({rbd._inspection[m].coverage for m in group.members}) > 1:
            raise NotImplementedError(
                f"{where}: its members' tests have different coverages; "
                "the group's chain takes one, which a cause's failures "
                "are found by alike. Estimate the values by simulation, "
                "with availability() or cost()."
            )
        return lives, None
    repairs = []
    for member in group.members if shocked else group.members[:1]:
        repair = _constant_rate(rbd.components[member].time_to_replace)
        if repair is None:
            raise NotImplementedError(
                f"{where}: the chain of members whose failures are "
                "revealed needs exponential repairs, and theirs are not. "
                "Estimate the values by simulation, with availability() "
                "or cost(), which take repairs of any length."
            )
        repairs.append(repair)
    return lives, (tuple(repairs) if shocked else repairs[0])


def _ccf_timings(rbd, group) -> Optional[List["_ccf_chain.Timing"]]:
    """How long the tests and repairs of a common-cause group's members
    (whose failures are hidden) take, for its chain (#220): each a
    ``_ccf_chain.Duration`` of no time, a fixed time, an exponential one,
    or (#106) one of any other length, a surpyval parametric model; None
    where none takes time. Raise for what the chain does not take, saying
    what to do: a model that is not a surpyval parametric one or whose
    lengths do not all end, and a test and repair that can run into the
    member's next test (but for a chance below ``_ccf_chain.TAIL``)."""
    if not all(member in rbd._inspection for member in group.members):
        return None  # revealed failures (see _ccf_rates)
    where = f"Common-cause group {list(group.members)}"
    out = []
    for member in group.members:
        inspection = rbd._inspection[member]
        parts = []
        for what, model in (
            ("tests", inspection.duration),
            ("repairs", rbd.components[member].time_to_replace),
        ):
            if model is None or _safe_mean(model) == 0.0:
                parts.append(_ccf_chain.Duration())
                continue
            fixed = _fixed_length(model)
            if fixed is not None:
                parts.append(_ccf_chain.Duration(fixed=fixed))
                continue
            some, at_once = dead_apart(model)
            rate = _constant_rate(some)
            if rate is not None:
                parts.append(_ccf_chain.Duration(rate=rate, at_once=at_once))
                continue
            if distribution_name(model) is None or never_fails(model) > 0.0:
                raise NotImplementedError(
                    f"{where}: its chain takes tests and repairs of a "
                    "fixed length or of a surpyval parametric model's, "
                    f"every one ending, and the {what} of member "
                    f"{member!r} are neither. Estimate the values by "
                    "simulation, with availability() or cost()."
                )
            at_once = float(_cdf_values(model, np.zeros(1))[0])
            parts.append(_ccf_chain.Duration(model=model, at_once=at_once))
        timing = _ccf_chain.Timing(*parts)
        # Fixed lengths end at fixed times, and exponential ones at their
        # rates, whenever they end; one that varies is followed from the
        # test that started it, which must be over by the next.
        varies = any(timing.varies)
        length = (
            timing.test.tail() + timing.repair.tail()
            if varies
            else timing.test.fixed + timing.repair.fixed
        )
        if length >= inspection.interval:
            chance = (
                f" (but for a chance below {_ccf_chain.TAIL:g})"
                if varies
                else ""
            )
            raise NotImplementedError(
                f"{where}: the test and repair of member {member!r} take "
                f"{length:g} together{chance}, as long as its test "
                f"interval ({inspection.interval:g}) or longer, which its "
                "chain does not take. Estimate the values by simulation, "
                "with availability() or cost()."
            )
        out.append(timing)
    if not any(timing.takes_time for timing in out):
        return None
    return out


def _timings_vary(rbd) -> bool:
    """Whether a common-cause group's member has a test or repair that
    ends at a rate varying with the time since its test (#106, see
    ``_ccf_chain.Timing.varies``)."""
    return any(
        any(timing.varies)
        for group in rbd._joint_groups
        for timing in _ccf_timings(rbd, group) or ()
    )


def _shared_causes(rbd) -> List[_Cause]:
    """The common-cause groups' shared causes, as the simulation strikes
    them (see ``_Cause``): each a Poisson process at its share of the
    members' failure rate. A member's own share is its own life (see
    ``_own_rate``)."""
    out = []
    for group in rbd.ccf_groups:
        coins = any(
            member in rbd._inspection and rbd._inspection[member].partial
            for member in group.members
        )
        if isinstance(group.model, Shocks):
            # Shocks at a rate of their own: every set of members a shock
            # can fail is a cause, one member's too (its own life is its
            # own model's). A cause names its members in the group's
            # order, the order a strike fails them in.
            out += [
                _Cause(struck, rate, coins)
                for struck, rate in group.model.causes(group.members)
            ]
            continue
        rate = _constant_rate(rbd.components[group.members[0]].reliability)
        if rate is None:
            continue  # refused (see _require_groups_simulated)
        for struck, cause in _ccf_chain.causes(
            group.model, group.members, rate
        ):
            if len(struck) > 1:
                out.append(
                    _Cause(
                        tuple(group.members[i] for i in struck),
                        cause,
                        coins,
                    )
                )
    return out


def _own_rate(rbd, node) -> Optional[float]:
    """A common-cause group member's own cause's rate, at which the
    simulation draws its life, the shared causes striking it too (see
    ``_shared_causes``): 0 if every cause it has is shared; None for
    any other node (and for a member whose life is not exponential,
    which the simulation refuses, see ``_require_groups_simulated``)."""
    for group in rbd.ccf_groups:
        if node in group.members:
            if isinstance(group.model, Shocks):
                return None  # its own life is its own model's
            rate = _constant_rate(rbd.components[node].reliability)
            if rate is None:
                return None
            return float(group.model._shares(len(group.members))[1] * rate)
    return None


def _own_cause(rbd, group, member) -> float:
    """The rate of a member's own cause in its group's chain (see
    ``_ccf_chain.causes``): its share of the members' rate, or, in a
    ``Shocks`` group, its own life's and that of the shocks that fail it
    alone (for exponential lives, as ``_require_pfd_groups`` refuses
    others)."""
    if not isinstance(group.model, Shocks):
        own = _own_rate(rbd, member)
        assert own is not None  # refused (see _ccf_rates)
        return own
    lives: Any = tuple(
        _constant_rate(rbd.components[node].reliability)
        for node in group.members
    )
    place = (group.members.index(member),)
    return next(
        rate
        for struck, rate in _ccf_chain.causes(
            group.model, group.members, lives
        )
        if struck == place
    )


def _require_groups_simulated(rbd, states: Optional[dict] = None):
    """Raise unless the simulation takes the common-cause groups in
    (#158): in a group that splits its members' rate, each member's life
    exponential, as its rate is split between the causes, and no member
    maintained on a schedule, repaired imperfectly, in a maintenance
    group, or started with a life of its own; a ``Shocks`` group's
    members, which keep their own lives, maintenance and repairs, take
    any of these. A member started from a state starts from it (#106):
    see ``_past_strikes``."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    for group in rbd.ccf_groups:
        where = f"Common-cause group {list(group.members)}"
        shocked = isinstance(group.model, Shocks)
        for member in group.members:
            life = rbd.components[member].reliability
            if not shocked and _constant_rate(life) is None:
                raise NotImplementedError(
                    f"{where}: its members' failure rate is split "
                    "between the causes, which needs exponential lives, "
                    f"and the life of member {member!r} is not." + _AS_SHOCKS
                )
            start = (states or {}).get(member)
            if shocked:
                # A member keeps its own life, and its own maintenance
                # and repairs, which a strike fails it before (see
                # _event_loop._strike); from a state, a tested member may
                # have been failed, unseen, by a shock since its last
                # test (see _event_loop._past_strikes).
                continue
            for kinds, what in (
                (rbd._preventive, "scheduled maintenance"),
                (rbd._imperfect, "imperfect repair"),
                (rbd._member_group, "a maintenance group"),
            ):
                if member in kinds:
                    raise NotImplementedError(
                        f"{where}: member {member!r} has {what}, which "
                        "the simulation of its group does not take in, "
                        "as yet." + _AS_SHOCKS
                    )
            if start is not None and start.own_life:
                raise NotImplementedError(
                    f"{where}: member {member!r} has a life of its own "
                    "(a measured level or its own model), and a member's "
                    "life is its group's exponential one, split between "
                    "its causes: leave it out."
                )
    for component in rbd.components.values():
        if isinstance(component, RepairableRBD):
            _require_groups_simulated(component)


def _own_chains(rbd) -> bool:
    """Whether the joint groups are worked out by chains of their
    own: not with limited repair crews, whose chain takes the groups in
    with the queue (#251, see ``_crews._crew_causes``)."""
    return bool(rbd._joint_groups) and not rbd._crews_couple()


def _require_ccf_long_run(rbd) -> None:
    """Raise if a joint group's chain does not cover it, or a component
    draws on a shelf of spares (see ``_require_no_shelves``)."""
    if rbd._joint_groups:
        _requirements._require_no_shelves(rbd)
    for group in rbd._joint_groups:
        if _tied_chain.built_here(rbd, group):
            _tied_chain.require(rbd, group)
        else:
            _ccf_rates(rbd, group)


def _calendar_period(rbd) -> float:
    """The period of the schedules the long-run values average over
    (see ``_long_run_grid``): of the tests and block replacements."""
    intervals = {
        rbd._preventive[node].interval for node in _long_run._block_nodes(rbd)
    }
    for schedule in rbd._inspection.values():
        intervals |= {schedule.interval, schedule.period}
    return _common_period(intervals) if intervals else 1.0


def _kinds(group, *of_each) -> List[List[int]]:
    """The group's members (by their positions) sorted into the kinds of them
    that are alike, which its causes treat alike (see ``_ccf_states.Kinds``):
    those that have the same of each of ``of_each``, one value for them all or
    a sequence of each one's."""
    kinds: dict = {}
    for i in range(len(group.members)):
        own = tuple(
            of[i] if isinstance(of, (list, tuple)) else of for of in of_each
        )
        kinds.setdefault(own, []).append(i)
    return list(kinds.values())


def _tests_of_each(group, tests, timings) -> List[tuple]:
    """When each of the group's members is tested, how fully, and how long its
    tests and repairs take (``timings``): as the first member whose do so as
    long."""
    timings = timings or [_ccf_chain.Timing()] * len(group.members)
    return [
        (
            tuple((t.time, t.full) for t in tests if t.member == i),
            next(
                j
                for j, other in enumerate(timings)
                if all(map(_as_long, other, timings[i]))
            ),
        )
        for i in range(len(group.members))
    ]


def _as_long(a: "_ccf_chain.Duration", b: "_ccf_chain.Duration") -> bool:
    """Whether two durations are the same."""
    from .non_repairable_rbd import NonRepairableRBD

    alike = a.model is b.model or (
        None not in (a.model, b.model)
        and NonRepairableRBD._same_model(a.model, b.model)
    )
    return alike and a._replace(model=None) == b._replace(model=None)


def _starts_of_each(group, begun) -> List[tuple]:
    """Where each of the members of a group whose failures are hidden starts
    (see ``_ccf_chain.Start``). Those down alike, for as long, are alike; one
    that may be up or down is not like another, each being so on its own."""
    known = begun.known or (0.0,) * len(group.members)
    out: List[tuple] = []
    for i in range(len(group.members)):
        left = begun.lefts.get(i)
        if left is None:
            out.append((known[i], None))
        else:
            out.append((i,) if begun.up[i] > 0.0 else (known[i], left[1:]))
    return out


def _all_alike(rbd, group) -> bool:
    """Whether the members of a common-cause group are all alike, so that how
    many of them are down is all there is to know (``_group_states`` then
    gives ``_ccf_states.NumbersDown``)."""
    if _tied_chain.built_here(rbd, group):
        return False
    life, repair = _ccf_rates(rbd, group)
    of_each: Any = repair
    if repair is None:
        tests, _ = _group_tests(rbd, group)
        of_each = _tests_of_each(group, tests, _ccf_timings(rbd, group))
    return len(_kinds(group, life, of_each)) == 1


def _group_states(
    rbd, group, times: np.ndarray, counts=None, each: bool = False
):
    """A common-cause group's members' joint states, at each of
    ``times`` (of ``_long_run_grid``), in the long run (see
    ``_ccf_chain``). With ``counts``, each member's number of copies,
    which join the group (#158, a ``BetaFactor`` model's beta holding
    at any size), tested with it: the states of the members' nodes, each
    down while all its copies are. (``each`` of the states is asked for:
    ``_tied_chain.chain``.)"""
    if _tied_chain.built_here(rbd, group):
        # (Copies of these are refused: see _repairable_allocation.)
        assert counts is None or all(n == 1 for n in counts)
        found = _tied_chain.states(rbd, group, each)
        return found._replace(
            probabilities=np.repeat(found.probabilities, len(times), axis=0)
        )
    life, repair = _ccf_rates(rbd, group)
    given = range(len(group.members))
    # A member with no copies counted (one made perfect, by the
    # allocation's bounds) is left out: the others' states are as with
    # it.
    kept = [i for i in given if counts is None or counts[i] > 0]
    if not kept:
        return _ccf_states.GroupStates(
            (), np.zeros((1, 0), dtype=bool), np.ones((len(times), 1))
        )
    members = [group.members[i] for i in kept]
    copies = None if counts is None else [int(counts[i]) for i in kept]
    if repair is not None:
        states = _ccf_chain.revealed(
            group.model,
            members,
            life,
            repair,
            copies,
            _kinds(group, life, repair),
        )
        return states._replace(
            probabilities=np.repeat(states.probabilities, len(times), axis=0)
        )
    tests, period = _group_tests(rbd, group)
    place = {old: new for new, old in enumerate(kept)}
    tests = [
        test._replace(member=place[test.member])
        for test in tests
        if test.member in place
    ]
    coverage = rbd._inspection[group.members[0]].coverage
    timings = _ccf_timings(rbd, group)
    if timings is not None and any(n != 1 for n in counts or ()):
        raise NotImplementedError(
            f"Common-cause group {list(group.members)}: its members' "
            "tests or repairs take time, and copies of them, which the "
            "allocation's chains count, are not taken in, as yet. Leave "
            "its members out of the nodes to allocate."
        )
    return _ccf_chain.hidden(
        group.model,
        members,
        life,
        coverage,
        tests,
        period,
        times,
        copies,
        timings,
        _kinds(group, life, _tests_of_each(group, tests, timings)),
    )


def _shifted_calendar(rbd, node, start) -> Optional[float]:
    """The time since the last test of a member started from ``start``
    where its state places its calendar (its ``since_scheduled``, as the
    simulation's ``_phases`` take it: tests then at ``k T - phase``, no
    offset); None where its calendar is its own (from its offset)."""
    if start is None or start.since_scheduled is None:
        return None
    if start.since_scheduled or rbd._inspection[node].offset:
        return float(start.since_scheduled)
    return None


def _group_tests(rbd, group, states: Optional[dict] = None):
    """A common-cause group's members' tests in one period of the
    calendar (``(0, period]``, see ``_calendar_period``), and the
    period: each member's on its own calendar, or on the one its state
    in ``states`` places (see ``_shifted_calendar``)."""
    period = _calendar_period(rbd)
    tests = []
    for position, member in enumerate(group.members):
        schedule = rbd._inspection[member]
        every = schedule.interval
        first = schedule.offset or every
        phase = _shifted_calendar(rbd, member, (states or {}).get(member))
        if phase is not None:
            # The state's calendar: its tests' coverage is 1 (a state of
            # a member whose tests can miss is refused, see _check_state).
            first = every - phase
        for k in range(int(round(period / every))):
            # The last, at the period's end, rounded no further.
            time = min(float(chain_due(first, every, k)), period)
            full = phase is not None or schedule.is_full(time)
            tests.append(
                _ccf_chain.ProofTest(
                    time, position, full, first=first, every=every
                )
            )
    return tests, period


def _known_up(rbd, node, start) -> float:
    """How long before 0 a common-cause group's member started from
    ``start`` was last known to be up (#106): for one whose failures are
    hidden and that is up, when it was last tested and found working, or
    put into service since (``min(age, since_scheduled)``), as the
    simulation draws its life from then; 0 for any other (up now, as its
    failures are revealed, or down)."""
    if (
        start is None
        or start.new
        or start.stationary
        or not start.alive
        or node not in rbd._inspection
    ):
        return 0.0
    return float(min(start.age, start.since_scheduled or 0.0))


def _group_start(rbd, group, states: Optional[dict]):
    """Where a common-cause group's members start, for its chain over
    time (a ``_ccf_chain.Start``, see ``_require_group_states``): None
    for every member up at 0."""
    states = states or {}
    starts = [states.get(member) for member in group.members]
    if any(start is not None and start.stationary for start in starts):
        return _ccf_chain.Start(stationary=True)
    known = tuple(
        _known_up(rbd, member, start)
        for member, start in zip(group.members, starts)
    )
    ups = tuple(_starts.up_chance(start) for start in starts)
    if min(ups) == 1.0 and not any(known):
        return None
    lefts: dict = {}
    timings = _ccf_timings(rbd, group)
    for position, (member, start) in enumerate(zip(group.members, starts)):
        if ups[position] < 1.0 and member in rbd._inspection:
            # (See _require_group_states.)
            assert start is not None and timings is not None
            lefts[position] = _ccf_chain.Left(
                timings[position].repair, float(start.down_for)
            )
    return _ccf_chain.Start(known, ups, lefts)


def _require_group_states(rbd, states: dict) -> None:
    """Raise unless the common-cause groups' chains can start from the
    members' states (#106): every member of a group in its long-run
    state or none (its members' joint long run has no part of its own);
    no member with a life of its own (its group's rate is its life); a
    member down only in a repair that takes time (where its failures
    are hidden: one found is repaired at once otherwise); and none up and
    due now for a test that takes it off line (whose outage at 0 the
    chain, followed from after what happens then, does not count). And for
    the components that dependencies tie together, see
    ``_tied_chain.at_start``."""
    for group in rbd._joint_groups:
        if _tied_chain.built_here(rbd, group):
            _tied_chain.at_start(rbd, group, states)
            continue
        where = f"Common-cause group {list(group.members)}"
        starts = {m: states.get(m) for m in group.members}
        stationary = [
            m for m, start in starts.items() if start and start.stationary
        ]
        if stationary and len(stationary) < len(group.members):
            raise NotImplementedError(
                f"{where}: members {stationary} start in their long-run "
                "state and the others do not; the group's members' long "
                "run is a joint one: give every member a stationary "
                "state (state='stationary'), or none."
            )
        timings = None
        for member, start in starts.items():
            if start is None:
                continue
            if start.own_life:
                raise NotImplementedError(
                    f"{where}: member {member!r} has a life of its own "
                    "(a measured level or its own model), and a member's "
                    "life is its group's exponential one, split between "
                    "its causes: leave it out."
                )
            inspection = rbd._inspection.get(member)
            if (
                inspection is not None
                and inspection.duration is not None
                and start.alive
                and start.since_scheduled == inspection.interval
            ):
                raise NotImplementedError(
                    f"{where}: member {member!r} is due now for a test that "
                    "takes it off line, and the group's chain takes such "
                    "tests from after now alone: simulate it, with "
                    "availability(state=...) or cost(state=...), or give a "
                    "since_scheduled a little less than its interval."
                )
            if _starts.up_chance(start) == 1.0 or inspection is None:
                continue
            if timings is None:
                timings = _ccf_timings(rbd, group) or [
                    _ccf_chain.Timing() for _ in group.members
                ]
            timing = timings[group.members.index(member)]
            if not timing.repair.takes_time:
                raise NotImplementedError(
                    f"{where}: member {member!r} is down, and its "
                    "failures are hidden and repaired at once when a test "
                    "finds them, so it cannot be: give the time since its "
                    "last test as its since_scheduled (it was found "
                    "working), and its age."
                )


def _groups_over_time(rbd, states: Optional[dict] = None) -> list:
    """Each joint group's members' states over time from every member up
    at 0, or from their states in ``states`` (#106, see
    ``_ccf_chain.OverTime``)."""
    out = []
    for group in rbd._joint_groups:
        if _tied_chain.built_here(rbd, group):
            out.append(_tied_chain.over_time(rbd, group, states or {}))
            continue
        life, repair = _ccf_rates(rbd, group)
        start = _group_start(rbd, group, states)
        begun = start or _ccf_chain.Start()
        if repair is not None:
            where = f"Common-cause group {list(group.members)}'s"
            out.append(
                _ccf_chain.OverTime.revealed(
                    group.model,
                    group.members,
                    life,
                    repair,
                    partial(_curves._uniformized, where),
                    start,
                    _kinds(group, life, repair, begun.up or 1.0),
                )
            )
            continue
        tests, period = _group_tests(rbd, group, states)
        timings = _ccf_timings(rbd, group)
        out.append(
            _ccf_chain.OverTime.hidden(
                group.model,
                group.members,
                life,
                rbd._inspection[group.members[0]].coverage,
                tests,
                period,
                timings,
                start,
                kinds=_kinds(
                    group,
                    life,
                    _tests_of_each(group, tests, timings),
                    _starts_of_each(group, begun),
                ),
            )
        )
    return out


def _require_groups_over_time(rbd, states: dict) -> None:
    """Raise unless the common-cause groups can be followed over time
    (see ``_groups_curve``): their chains cover them, from new or from
    the members' states (see ``_require_group_states``)."""
    _require_ccf_long_run(rbd)
    _require_group_states(rbd, states)


def _cause_rates(rbd, group) -> Tuple[List[float], np.ndarray]:
    """The rates of a common-cause group's causes (see
    ``_ccf_states.cause_rates``)."""
    return _ccf_states.cause_rates(
        group.model, len(group.members), _ccf_rates(rbd, group)[0]
    )


def _repair_rates(rbd, group) -> dict:
    """The rate at which each member of a common-cause group is repaired,
    where its failures are revealed."""
    if _tied_chain.built_here(rbd, group):
        return {}  # (See _ccf_chain.OverTime.moves.)
    repair = _ccf_rates(rbd, group)[1]
    if repair is None:
        return {}
    return {
        member: _ccf_states.rate_of(repair, i)
        for i, member in enumerate(group.members)
    }


def _groups_system(rbd, working, broken, method: str, states=None):
    """The system with its common-cause groups at given times (see
    ``_ccf_chain.GroupsSystem``), the groups from their members' states
    in ``states`` (#106)."""
    causes = [
        (
            # (None that is asked for, see _ccf_chain.OverTime.moves: only
            # whether any is shared.)
            ([], np.full(1, 0.0 if _tied_chain.is_tied(group) else 1.0))
            if _tied_chain.built_here(rbd, group)
            else _cause_rates(rbd, group)
        )
        for group in rbd._joint_groups
    ]
    return _ccf_chain.GroupsSystem(
        rbd,
        _groups_over_time(rbd, states),
        causes,
        working,
        broken,
        structure_method(method),
    )


def _settled_system(rbd, working, broken) -> "_ccf_chain.GroupsSystem":
    """The system with its common-cause groups at given times on the
    calendars of its long run (see ``_groups_system``)."""
    members = [m for group in rbd._joint_groups for m in group.members]
    settled = {member: NodeState(stationary=True) for member in members}
    return _groups_system(rbd, working, broken, "p", settled)


def _groups_curve(
    rbd,
    horizon: float,
    working_nodes=frozenset(),
    broken_nodes=frozenset(),
    method: str = "p",
    states: Optional[dict] = None,
    counts: bool = False,
    stages: bool = False,
) -> "_ccf_chain.GroupsCurve":
    """The system over time with common-cause groups (#158, see
    ``_ccf_chain.GroupsCurve``): its nodes outside the groups as their
    own curves (each from its state in ``states``) to ``horizon``,
    counting their events with ``counts`` and following their stages
    with ``stages``, and the groups' members' joint states from their
    chains, from every member up at 0 or from their states (#106)."""
    states = states or {}
    working, broken = set(working_nodes), set(broken_nodes)
    _require_free_groups(rbd, working, broken)
    _require_groups_over_time(rbd, states)
    members = {m for group in rbd._joint_groups for m in group.members}
    curves = _curves._availability_curves(
        rbd,
        horizon,
        working | broken | members,
        counts=counts,
        stages=stages,
        state=states,
        groups=True,
    )
    system = _groups_system(rbd, working, broken, method, states)
    return _ccf_chain.GroupsCurve(rbd, curves, system)


def _require_free_groups(rbd, working_nodes, broken_nodes) -> None:
    """Raise if a joint group's member is held working or broken, for the
    exact methods: a common-cause group's (see ``_require_free_members``),
    or a component that dependencies tie to others, whose chain has it
    fail and be repaired."""
    _require_free_members(rbd, working_nodes, broken_nodes)
    held = set(working_nodes or ()) | set(broken_nodes or ())
    for group in rbd._tied_groups:
        caught = held & set(group.members)
        if caught:
            raise NotImplementedError(
                f"Node(s) {sorted(caught, key=str)} are tied to others by "
                "dependencies, and the exact methods take them failing and "
                "repaired together: they cannot be held working or broken "
                "here. Simulate with availability(working_nodes=..., "
                "broken_nodes=...)."
            )


def _require_free_members(rbd, working_nodes, broken_nodes) -> None:
    """Raise if a common-cause group's member is held working or
    broken: the cause it shares would still strike the others."""
    held = set(working_nodes or ()) | set(broken_nodes or ())
    for group in rbd.ccf_groups:
        caught = held & set(group.members)
        if caught:
            raise NotImplementedError(
                f"Node(s) {sorted(caught, key=str)} are in a "
                "common-cause group, whose shared causes would still "
                "strike the others: they cannot be held working or "
                "broken. birnbaum_importance() conditions on each through "
                "its group, for the long run."
            )


def _with_ccf_groups(
    rbd,
    times: np.ndarray,
    probabilities: dict,
    failures: Optional[dict],
    weights: np.ndarray,
    states_by_group: Optional[list] = None,
    what: str = "This analysis",
) -> Tuple[dict, Optional[dict], np.ndarray, np.ndarray]:
    """The long-run points (the times of ``_long_run_grid``, and their
    weights) split by the common-cause groups' joint states: each
    time into one point for each combination of each group's members
    up or down, weighted by its probability then, with those members
    up or down for certain and the other nodes as at the time. The
    long-run values are averages over these points as over the times.
    Also each point's time's position in ``times``. ``states_by_group``
    gives the states to split by (see ``_group_states``) when they are not
    every group's own (an allocation's design, or the capacity's, which
    counts the groups whose members are alike).

    Every combination of every group's states is a point of its own,
    so the points multiply with the groups: ``what`` (the analysis that
    splits them) refuses, before anything is built, where they would
    take more than ``_ccf_chain.SPLIT_VALUES`` values (#218). The
    long-run values, the importance measures and the values over time
    condition on each group within its module instead (see
    ``_ccf_tabled``)."""
    if states_by_group is None:
        states_by_group = [
            _group_states(rbd, group, times) for group in rbd._joint_groups
        ]
    tables = [states.told_apart() for states in states_by_group]
    _ccf_chain.check_split(
        len(times),
        [len(states.down) for states in tables],
        len(probabilities) * (1 if failures is None else 2),
        what,
        [states.members for states in tables],
    )
    index = np.arange(len(times))
    for states in tables:
        combinations = len(states.down)
        mass = (weights[:, None] * states.probabilities[index, :]).ravel()
        keep = mass > 0.0
        weights = mass[keep]

        def spread(values, combinations=combinations, keep=keep):
            points = len(keep) // combinations
            values = np.broadcast_to(
                np.asarray(values, dtype=float), (points,)
            )
            return np.repeat(values, combinations)[keep]

        probabilities = {n: spread(v) for n, v in probabilities.items()}
        if failures is not None:
            failures = {n: spread(v) for n, v in failures.items()}
        for k, member in enumerate(states.members):
            down = np.tile(states.down[:, k], len(index))[keep]
            probabilities[member] = np.where(down, 0.0, 1.0)
            if failures is not None:
                failures[member] = np.where(down, 1.0, 0.0)
        index = np.repeat(index, combinations)[keep]
    return probabilities, failures, weights, index


def _ccf_tabled(
    rbd,
    p: dict,
    q: dict,
    tables: list,
    structure=None,
    cut_sets: bool = False,
) -> "_ccf_modules.Tabled":
    """The system with its common-cause groups at given points (#218):
    each node outside the groups up with the probability ``p[node]``
    and down with ``q[node]`` (1-d arrays of one length), and each
    group's members in the joint states that ``tables`` give (each
    group's ``_ccf_states.States`` at the points). Given which of a
    group's members are down they are independent of everything else, so
    each group is conditioned on only within the smallest module
    holding its members (see ``_ccf_modules.Tabled``): groups in
    separate modules cost a sum, not a product. Over ``structure``
    (the dual, for Fussell-Vesely over path sets) if given, else the
    decomposition; with ``cut_sets``, for its failed cut sets too."""
    structure = rbd._decomposition() if structure is None else structure
    if isinstance(structure, GraphStructure):
        raise NotImplementedError(structure.reason)
    p, q, size = rbd._node_pairs(p, q)
    alike = [isinstance(x, _ccf_states.NumbersDown) for x in tables]
    plan = rbd._ccf_plan(structure, alike, cut_sets)
    return _ccf_modules.Tabled(plan, rbd._joint_groups, p, q, size, tables)


def _ccf_long_run(rbd, working_nodes, broken_nodes) -> tuple:
    """The long-run grid's times and weights (see ``_long_run_grid``),
    and what ``_ccf_tabled`` takes there: the nodes' availabilities
    and unavailabilities at the times (the forced nodes held at 1 or
    0), and the groups' members' joint states then, from their chains
    (see ``_group_states``)."""
    # The groups' chains first, as the routes report them.
    _require_ccf_long_run(rbd)
    _require_free_groups(rbd, working_nodes, broken_nodes)
    times, weights = _long_run._long_run_grid(rbd)
    up, down = _long_run._states_at(rbd, times)
    p = rbd._probabilities_with_overrides(up, working_nodes, broken_nodes)
    q = rbd._failures_with_overrides(down, working_nodes, broken_nodes)
    # The groups' chains, kept for the other long-run values (#229):
    # a choice of intervals asks for the cost rate and the
    # availability of each plan.
    kept = rbd._cache.ccf_tables
    if kept is None or not np.array_equal(kept[0], times):
        kept = rbd._cache.ccf_tables = (
            times,
            [_group_states(rbd, group, times) for group in rbd._joint_groups],
        )
    return times, weights, (p, q, kept[1])


def _ccf_long_run_measure(
    rbd,
    measure: str,
    working_nodes,
    broken_nodes,
    kind: str = "failure",
    fv_type: str = "c",
    method: str = "exact",
) -> dict:
    """An importance measure of every node in the long run, with the
    common-cause groups (see ``_ccf_measure``)."""
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    _, weights, inputs = _ccf_long_run(rbd, working, broken)
    return _squeeze_values(
        rbd._ccf_measure(
            measure, inputs, weights, kind, fv_type, method, working | broken
        )
    )


def _ccf_fv_shares(
    rbd, evaluation, inputs: tuple, fv_type: str, method: str
) -> dict:
    """The numerators of the Fussell-Vesely importances (see
    ``_fv_numerators``) with the common-cause groups, at each point:
    exactly, each group conditioned on within the smallest module
    holding its members (see ``_ccf_modules.Evaluation
    .failed_cut_sets``); as rare events, each set's probability of
    having failed summed over its groups' combinations (see
    ``_ccf_modules.expected_product``)."""
    size = evaluation.shape
    zero = np.zeros(size)
    if method == "exact":
        structure = rbd._set_structure()
        if structure.always_works:
            failed: dict = {}
        else:
            if fv_type == "p" or evaluation.tallies:
                if fv_type == "p":
                    structure = structure.dual()
                p, q, tables = inputs
                evaluation = _ccf_tabled(rbd, p, q, tables, structure, True)
            failed = evaluation.failed_cut_sets()
        return {
            node: np.broadcast_to(
                np.asarray(failed.get(node, zero), dtype=float), (size,)
            )
            for node in rbd.nodes
        }
    if fv_type == "c":
        node_sets = rbd.get_min_cut_sets()
    else:
        node_sets = {
            frozenset(path_set)
            for path_set in rbd.get_min_path_sets(include_in_out_nodes=False)
        }
    out = {node: np.zeros(size) for node in rbd.nodes}
    for node_set in node_sets:
        value = np.broadcast_to(
            np.asarray(
                _ccf_modules.expected_product(
                    node_set, evaluation.q, evaluation.joint
                ),
                dtype=float,
            ),
            (size,),
        )
        for node in node_set:
            out[node] = out[node] + value
    return out


def _require_ccf_frequencies(rbd) -> None:
    """Raise if the failure frequency with common-cause groups is not
    worked out: where their long-run values are not (with limited repair
    crews, their chain has the groups' frequencies)."""
    if _own_chains(rbd):
        _require_ccf_long_run(rbd)


def _ccf_outage_terms(
    rbd, working_nodes, broken_nodes
) -> Tuple[List[Tuple[Any, float]], float]:
    """``_outage_terms`` with common-cause groups, over the long-run
    grid's times (see ``_ccf_long_run``): a node outside the groups
    fails at its rate and takes the system down where it is critical
    (its Birnbaum importance then, over the groups' states); each cause
    strikes at its rate and takes the system down by failing the
    members it names that are up (the rise in the system's
    unavailability with them down); and a component that dependencies tie
    to others, at the rate it fails at in each of their states."""
    _require_ccf_frequencies(rbd)
    _require_free_groups(rbd, working_nodes, broken_nodes)
    times, weights, inputs = _ccf_long_run(rbd, working_nodes, broken_nodes)
    availability = inputs[0]
    evaluation = _ccf_tabled(rbd, *inputs)
    R_t, Q_t = evaluation.system()
    forced = set(working_nodes or ()) | set(broken_nodes or ())
    members = {m for group in rbd._joint_groups for m in group.members}
    terms: List[Tuple[Any, float]] = []
    planned = 0.0
    blocks = set(_long_run._block_nodes(rbd))
    cells = _long_run._long_run_cells(rbd)
    for node in rbd.components:
        if node in forced or node in members:
            continue
        up_1, down_1 = evaluation.system(hold={node: True})
        up_0, down_0 = evaluation.system(hold={node: False})
        importance = np.where(Q_t <= R_t, down_0 - down_1, up_1 - up_0)
        if node in rbd._inspection:
            assert cells is not None  # it is tested
            failing = _long_run._tested_failures(
                rbd, node, cells, availability[node], importance
            )
            terms.append((node, failing))
            continue
        if node in blocks:
            node_failures: Any = _long_run._block_profile(
                rbd, node, times, "failure_rate"
            )
            node_planned: Any = 0.0
        else:
            node_failures, _, node_planned = _long_run._node_frequencies(
                rbd, node
            )
        terms.append((node, float(weights @ (importance * node_failures))))
        planned += float(weights @ (importance * node_planned))
    for g, group in enumerate(rbd._joint_groups):
        if _tied_chain.built_here(rbd, group):
            solved = _tied_chain.chain(rbd, group)
            made = evaluation.moved(
                g, ~solved.up, _tied_chain.settled_moves(solved), times
            )
            terms += [(k, float(weights @ by[0])) for k, by in made.items()]
            continue
        caused = evaluation.caused(g, *_cause_rates(rbd, group))
        terms += [(key, float(weights @ v)) for key, v in caused.items()]
    exact, stopped = _long_run._exact_terms(rbd, working_nodes, broken_nodes)
    return terms + exact, planned + stopped
