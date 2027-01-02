"""Repairable reliability block diagrams: the ``RepairableRBD`` class.

Besides the class, the module holds the helpers of its availability
simulation: the ``Event`` records of its event queue and the failure and
restoration criticality index ratios. The simulation's random streams are
in ``_streams``, and its compiled engine in ``_compiled`` and
``_kernel``.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import copy
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
from surpyval import ExactEventTime

from repyability.non_repairable import NonRepairable
from repyability.rbd import (
    _ccf_modules,
    _covariate_schedule,
    _echelons,
    _importance_time,
    _repair_levels,
    _sensitivity,
    _spares,
)
from repyability.rbd._model_utils import (
    refuse_nonparametric,
)
from repyability.rbd.degrading_node import DegradingNode
from repyability.rbd.dependencies import (
    Dependency,
    Ties,
    as_dependencies,
    check_capacities,
    check_names,
    check_tied,
    functional,
    written_edges,
)
from repyability.rbd.helper_classes import PerfectReliability, perfect_class
from repyability.rbd.markov_node import MarkovComponent
from repyability.rbd.rbd import RBD, Pairs, _check_on_infeasible_rbd
from repyability.rbd.results import (
    AvailabilityAllocation,
    AvailabilityKinds,
    AvailabilityResult,
    CapacityDistribution,
    ConfidenceInterval,
    CostByWindow,
    CostResult,
    CrewJob,
    CrewStates,
    Delivery,
    EventsByWindow,
    ExpectedCost,
    ExpectedEvents,
    ExpectedNPV,
    FirstFailureBounds,
    ImportanceTable,
    Lever,
    MaintenanceEffect,
    MaintenancePlan,
    NextActions,
    NodeActionRates,
    NPVComparison,
    NPVDistribution,
    NPVUncertainty,
    PFDBreakdown,
    PlanVsActual,
    RateBreakdown,
    RepairLevels,
    ReplacementCycle,
    SimulatedSparesStock,
    SimulatedSwitchTime,
    SimulationSamples,
    SparesAllocation,
    SparesDemand,
    SparesStock,
    TimelineSimulation,
    TornadoResult,
    TotalCostAllocation,
    UncertaintyImportance,
    UncertaintyResult,
    ValueNow,
)
from repyability.utils.own_models import owns_models

if TYPE_CHECKING:
    from repyability.rbd.chunks import SimulationChunk

from repyability.rbd import (
    _availability_kinds,
    _ccf_groups,
    _costs,
    _crews,
    _curves,
    _delivery,
    _downtime_risk,
    _event_loop,
    _first_failure,
    _intervals,
    _long_run,
    _nested_costs,
    _npv,
    _npv_runs,
    _plan_actual,
    _repair_delay,
    _repairable_allocation,
    _repairable_capacity,
    _repairable_importance,
    _repairable_routes,
    _repairable_uncertainty,
    _runs,
    _shelves,
    _shutdowns,
    _spec,
    _switch_runs,
    _tied_chain,
    _unplanned,
    _value_now,
    _window_report,
    _windows,
)
from repyability.rbd._common import (
    _times_first,
)
from repyability.rbd._event_loop import (
    _is_junction,
    _never_settles,
    _on_duty,
    _validate_crews,
    _validate_priority,
)
from repyability.rbd._events import (
    MARKOV,
    _Imperfect,
    _Inspection,
    _Preventive,
    _Restoration,
    _Standby,
    _Unit,
)

# The criticality indices of a run's counts are importable from here, as
# they were before the run's code moved to _runs.
from repyability.rbd._point_availability import keeping_times  # noqa: E402
from repyability.rbd._runs import (  # noqa: E402,F401
    _UNSTREAMED,
    failure_criticality_index_per_component_failures,
    failure_criticality_index_per_system_failures,
    restoration_criticality_index_by_component,
    restoration_criticality_index_by_system,
)
from repyability.rbd.routes import AnalysisRoute
from repyability.utils.checks import (
    no_distribution,
    one_of,
)


@owns_models
class RepairableRBD(RBD):
    """A reliability block diagram of repairable components.

    Each component alternates between working and failed: it fails after a
    time drawn from its reliability model, and is then repaired, as good
    as new, after a time drawn from its repairability model. Components fail
    and are repaired independently of one another and of the system state
    (unless ``repair_crews`` makes them wait for a crew, or
    ``dependencies`` make some stop, fail or wear faster while others are
    down), and a component
    keeps running (and can fail) while the system is down. The system is up
    whenever its working components connect the input node to the output
    node.

    Two kinds of analysis are offered:

    - Exact long-run (steady-state) metrics, built from each component's
      availability ``MTTF / (MTTF + MTTR)`` and failure frequency
      ``1 / (MTTF + MTTR)``: ``mean_availability``, ``node_availability``,
      ``system_failure_frequency``, ``mean_up_time``, ``mean_down_time``,
      ``mean_time_between_failures``, ``expected_cost_rate``,
      ``capacity_distribution`` (with node capacities) and the importance
      measures. A component under age or block replacement enters through
      its renewal cycle instead (see ``node_availability``). With fewer
      ``repair_crews`` than components, the long-run values come from the
      Markov chain of the components and the repair queue (see
      ``mean_availability``).
    - Monte-Carlo simulation of a finite window ``[0, t_simulation]`` that
      starts with every component working: ``availability`` (availability
      over time, criticality measures and, with node capacities, the
      capacity over time and the fraction of a demand delivered) and
      ``cost`` (the distribution of the window's cost).

    Times are in the time unit of the component models, and costs in the
    currency they are given in.

    Parameters
    ----------
    edges : Iterable[tuple[Hashable, Hashable]]
        The directed edges of the diagram, e.g.
        ``[("s", "a"), ("a", "b"), ("b", "t")]`` for ``"a"`` and ``"b"`` in
        series between the input node ``"s"`` and the output node ``"t"``.
    components : dict
        One entry per node other than the input and output nodes, keyed by
        node name (the input and output nodes never fail: a component given
        for one is refused, as its edge to the output node, or from the
        input node, is most likely missing). Each is one of:

        - A spec dict with ``"reliability"`` (a time-to-failure model, such
          as a fitted surpyval distribution or ``MixtureModel``, a fitted
          Wiener or gamma degradation process (its time to the threshold),
          or a model surpyval fits to a repairable unit's failures,
          ``CrowAMSAA``, ``Duane``, ``HPP`` or ``GeneralizedRenewal``,
          which is the life and ``"repair"`` it is:
          see the guide's imperfect repair) and ``"repairability"`` (a
          time-to-repair model, or ``"instant"`` for repair in zero time:
          the component still fails, and any repair or replace cost is
          charged, but it is never down), plus optional costs.
          ``"repair_cost"`` and ``"replace_cost"`` are charged at every
          failure of the component (``"replace_cost"`` is the replacement
          on failure; a planned replacement is charged the
          ``"preventive"`` task's ``"cost"`` instead, and the guide's
          costs page has a table of which cost is charged when): each is
          a number, or a distribution of
          the cost (anything with ``qf`` and ``mean``, such as a fitted
          surpyval model) drawn afresh at each failure. ``"downtime_cost"``
          is a number charged per unit time the component is down, whether
          or not the system is, on top of ``downtime_cost_rate`` while the
          system is down too: a component in series with
          ``"downtime_cost": 500`` and ``downtime_cost_rate=1000`` costs
          1,500 an hour down. Price lost output in one of them, not both.
          A cost left out, None or 0 prices nothing.
          ``"repair_delay"`` is what each repair waits for before work on
          it starts, the administrative and logistic delay (the fault to
          be reported, a part to come, a permit): a fixed time or a model
          of it, None (the default) or ``"instant"`` for none. The
          component is down for the delay and then for the repair, one
          time with the distribution of their sum wherever a repair time
          is worked out exactly, and drawn apart in a simulation; a
          planned task has no such delay. See
          [`availability_kinds`][repyability.RepairableRBD.availability_kinds],
          which tells the two apart.
          ``"preventive"`` schedules preventive maintenance: a dict with an
          ``"interval"`` and optional ``"policy"``, ``"duration"`` and
          ``"cost"``. Under ``"policy": "age"`` (the default) the unit is
          replaced ``interval`` after it was last put into service as new
          (at time 0, or at the end of a repair or of the last preventive
          action), unless it fails first; under ``"block"`` at every
          multiple of ``interval``, whatever its age, unless it is down
          then; or, with ``"replace_at"`` in place of the interval, at
          each of those times (increasing, from 0 in the diagram's time)
          and after the last no more: a plan, valued over a horizon (it
          has no long run). Under ``"condition"`` it is inspected at
          every multiple of ``interval`` while it is up, in no time, and
          replaced if it is then more likely than ``"threshold"`` (a
          probability) to fail
          before the next inspection, given its age ``a``:
          ``1 - R(a + interval) / R(a)``; or, for a life that is a
          degradation process, with ``"level"`` in place of
          ``"threshold"``, if its measured level is then at or past
          ``"level"`` (simulated only; see the guide's replacement on
          condition). Each inspection is charged
          ``"inspection_cost"``, a number or a distribution drawn afresh
          each time. The replacement takes a time drawn from ``"duration"``, a
          time-to-maintain model or a number (a fixed time, such as 8 for
          eight hours with models in hours), during which the unit is down
          (a planned
          outage); ``"instant"`` (the default) takes no time, renewing the
          unit in place. Each replacement is charged ``"cost"``, a number
          or a distribution drawn afresh each time. The unit comes back as
          new: a failure it had yet to reach never happens. An
          ``interval`` of ``inf`` never maintains. Under ``"age"``, an
          ``"opportunity"`` (an age from 0 to ``interval``) renews the
          unit early, from that age, at a stop of its maintenance group
          (see ``"group"``), as its scheduled replacement would (with an
          ``interval`` of ``inf``, at those stops alone).
          A ``"restore_to"`` (a virtual age, 0 or more) makes each task
          leave the unit as if that old, whatever its age before (an
          overhaul that leaves a pump as if 3,000 hours old; 0 renews it),
          its next life drawn given that age from the end of the task;
          worked out where a ``"restoration"`` is, and not given with one.
          The age is the life's own: with a ``"duty"``, operating time.
          A ``"restoration"`` makes each task restore the unit only
          partly, by Kijima's virtual-age models, under the ``"age"``,
          ``"block"`` and ``"condition"`` policies: a dict of a
          ``"model"``, ``"kijima1"`` or ``"kijima2"``, and a restoration
          factor ``"q"`` of 0 or more (``"repair"`` takes it in [0,
          1]; above 1, each task leaves the unit older than it was,
          harmful or invasive maintenance), or a
          fitted surpyval ``GeneralizedRenewal``, whose Kijima model and
          restoration factor are taken. A task after the unit has
          operated ``x`` since its last action (a repair, a task, or put
          in service) takes its virtual age from ``v`` to ``v + q * x``
          (Kijima I: the task takes away the share ``1 - q`` of the age
          added since) or ``q * (v + x)`` (Kijima II: it scales the whole
          virtual age); the failure the unit had yet to reach never
          happens, and its next life is drawn given its new virtual age,
          from the end of the task (it does not age while down). ``q = 0``
          is as new under Kijima II, and under Kijima I when its repairs
          renew it (taken as no restoration); ``q = 1`` leaves it as old
          as it was. A repair renews the unit unless it has a ``"repair"``
          of its own. Under ``"age"`` the task falls due when the
          operating time since the last task or renewal reaches the
          interval; under ``"condition"`` an inspection judges the unit by
          its virtual age. ``"replace_every"``, a whole number ``N`` of at
          least 2 (with a ``q`` above 0), replaces the unit as new at
          every ``N``-th task since it was last put in as new (by a
          replacement, a repair that renews it, or the last such task),
          charged ``"replacement_cost"`` (a number or a distribution, by
          default the task's ``"cost"``); only that task uses a spare.
          Not taken with a ``"calendar"`` policy, a ``"level"`` or an
          ``"opportunity"``. Under ``"age"``, where a repair renews the
          unit, its values from new and in the long run are worked out
          (its age after its tasks is then known beforehand); otherwise
          the exact methods refuse such a component. The simulations
          follow it, in Python; started from a state, they take its
          ``virtual_age`` at its last action and its ``age`` since (and
          its ``since_scheduled``), but not with ``"replace_every"``.
          ``"inspection"`` makes the component's failures *hidden*: a
          failure takes it down, but nobody knows until an inspection (a
          proof test) finds it, and only then does its repair start. It
          is a dict with an ``"interval"`` and optional ``"duration"``,
          ``"cost"``, ``"offset"``, ``"coverage"`` and ``"full_test"``: the
          component is inspected at every multiple of the (positive,
          finite) interval, the first at the interval, or from its
          ``"offset"`` (the time of its first test, at least 0 and less than
          the interval: tests of redundant components staggered). An offset
          of 0, the default, is no offset, with no test at 0: a positive one
          puts a test there, near the start, so an offset just above 0 adds
          one test (one within a billionth of the interval is taken as
          0). A test finds a failure with
          probability ``"coverage"`` (by default 1); a failure it misses
          stays hidden until a full test, every ``"full_test"`` (required
          with a coverage below 1, a whole multiple of the interval, from
          the offset), which finds every failure. The test takes a time
          drawn from ``"duration"``, a time-to-test model or a number (a
          fixed time), during which the
          component is off-line (a planned outage) and does not age;
          ``"instant"`` (the default) takes no time. A failure found by a
          test is repaired once the test is done, and the repair and
          replace costs are charged when it is found. An inspection due
          while the component is being repaired is skipped. Each
          inspection is charged ``"cost"``, a number or a distribution
          drawn afresh each time. A component cannot have both a
          ``"preventive"`` schedule and an ``"inspection"``.
          ``"acquisition_cost"`` is the one-off cost of buying the unit, a
          number: it is not a running cost, so it is left out of
          ``expected_cost_rate`` and the simulated costs, and counted by
          ``total_cost`` and ``allocate_redundancy``. ``"salvage"``,
          ``"escalation"`` and ``"retire_at"`` are the unit's own money,
          which ``expected_npv`` takes as its arguments of the same names
          for the node (a ``UnitPlan``'s fields of those names).
          ``"priority"`` is the
          component's place in the queue for a repair crew (see
          ``repair_crews``): a number, higher first, by default 0.
          ``"group"`` names the component's maintenance group (see
          ``maintenance_groups``), any hashable value.
          ``"repair"`` makes its repairs imperfect, by Kijima's
          virtual-age models: a dict of a ``"model"``, ``"kijima1"`` or
          ``"kijima2"``, and a restoration factor ``"q"`` in [0, 1]. A
          repair after the unit has operated ``x`` since the last takes
          its virtual age from ``v`` to ``v + q * x`` (Kijima I) or
          ``q * (v + x)`` (Kijima II), and each life is drawn given it:
          ``H(v + X) = H(v) + E``, ``E`` exponential, ``H`` the cumulative
          hazard. ``q = 0`` renews the unit at every repair (the default)
          and ``q = 1`` is minimal repair. ``"replace_after"``, a whole
          number ``N`` (with a ``"repair"`` of ``q`` above 0), replaces the
          unit, as new, at the ``N``-th failure since it was renewed. A
          repair is then charged only its ``"repair_cost"``; a replacement
          its ``"repair_cost"`` and ``"replace_cost"``, and it uses a spare.
          A preventive replacement renews the unit, and age replacement
          counts its operating time since it was renewed. The simulations
          follow it, in Python. Repaired by Kijima I, minimally or not,
          and never replaced, maintained or tested, its values over a
          window from new (``expected_failures`` and the others) are
          worked out too, and so are its long-run values where it is
          replaced (at the ``N``-th failure, at an age or at the first
          of both), or is repaired by Kijima II and not replaced at an
          age (see the guide's imperfect repair).
          ``"duty"``, a fraction ``d`` in (0, 1], is the share of the time
          the component operates, for a ``"reliability"`` fitted in
          operating time: it ages only while it operates, so its life on
          the diagram's clock is its operating life over ``d``
          (``R(d t)``), which every method then takes; its repairs stay
          on the clock, and so do its maintenance and tests unless
          counted in operating time: a ``"preventive"`` or
          ``"inspection"`` spec's ``"basis"``, ``"calendar"`` (the
          default) or ``"operating"``, says what its times are counted
          in, and those in operating time (a task's ``"interval"``,
          ``"opportunity"`` and ``"older_than"``, a test's ``"interval"``,
          ``"offset"`` and ``"full_test"``) go onto the clock divided by
          ``d``. The spec
          keeps them as given, for saving, the levers,
          ``with_intervals`` and the interval choices, which take and
          give them in operating time. The life must be a model that
          rescales its time (surpyval's ``rescale_time``: a parametric
          distribution of a time, or a mixture). With no duty, a
          task in operating time counts the diagram's clock. ``"duty"``
          may instead be a plan that changes over time, a
          ``schedule.DutySchedule`` (``UsageForecast.schedule()``): each
          unit's life is drawn in operating time and put on the clock
          through the plan from when it is put into service, and a
          preventive task in operating time falls when the plan reaches
          it. For a life counted in a unit of use (km, cycles), the
          plan's shares are that use's rates per unit of the clock (its
          ``use``, ``UsageForecast.schedule(use="km")``), any number from
          0, and its tasks in operating time are counted in that use.
          The simulations take such a block. The values over time take
          it too where its repairs and tasks take no time (a task counted
          in operating time), as its operating-time process seen through
          the plan (see ``schedule.CalendarContext``), and where its
          repairs take time, from new, if it has no task, test or
          shutdown.
          ``"upgrade"`` gives the component another life from a time: a
          dict of ``"at"`` (the time, in the diagram's time from 0),
          ``"reliability"`` (the life its units have from then: the unit
          in service is replaced by one of it, in no time, or as its
          block or age replacement replaces it, at its cost and in its
          time; a unit then in a repair is back with the new life),
          ``"cost"`` (the capital cost, charged then under
          ``"capital"``) and ``"replace_in_service"`` (True, the
          default; False keeps the unit in service then until its next
          failure or due replacement, and the unit put in then has the
          new life). Its values over a horizon are worked out (but for a
          unit kept, and tests that take time, which are simulated), and
          the long-run methods give the long run once upgraded (the
          diagram with the new life); it takes block or age replacement
          on its own interval, or tests, and no other task yet (see the
          guide's "Upgrades, retirement and salvage").
          ``"spares"`` gives the component a shelf of spares of its own:
          a dict of ``"stock"`` (the spares on it at the start),
          ``"lead_time"`` (each spare used is reordered at once and
          arrives this long after) and ``"repairs"`` (whether a failure
          repaired imperfectly takes a spare too; by default False). A
          replacement takes a spare, and with the shelf empty its repair
          waits for the next order to arrive; a task that replaces the
          unit is put off until one is in (see the guide's "Spares").
          Only the simulations take it (in Python: the compiled engine
          refuses it); the exact and numerical analyses refuse the node,
          saying to simulate. ``spares_stock(method="simulate")`` and
          ``least_spend_for_downtime``'s ``spares`` try shelves of their
          own on the nodes they are given, the others keeping theirs. A
          sub-system's component keeps its shelf in the sub-system's own
          loop. A unit replaced on condition, renewed early (a
          maintenance group, a shutdown's renewals) or tested with repair
          crews is refused, saying what to do.
          ``"demand_rate"``, on a component whose ``"reliability"`` is a
          probability of failing per demand
          (``surpyval.FixedEventProbability``, a pump that may fail to
          start), is the rate at which demands come: a Poisson process,
          each demand failing a working unit with that probability, so
          that its failures are an exponential life of rate the demand
          rate times the probability, which every analysis takes. Its
          levers are the probability and the rate; a probability of 0
          makes it a junction. A life that wears out takes its demand
          mode as ``"demand"``, a dict of the ``"probability"`` and the
          demands' ``"rate"``: the two compete and are renewed together,
          the unit's hazard the life's plus the rate times the
          probability (see the guide's "Failing on demand"); in place of
          the rate, its set ``"times"`` or a ``"plan"`` of rates, which
          stay on the calendar (numerical over a window, simulated, the
          long run refused). In its
          place,
          ``"demand_times"`` calls the unit on at set times (its life
          ends only at one; exact over a window, simulated, the long
          run refused), and ``"demand_plan"`` at a rate that changes
          (``{"times": [...], "rates": [...]}``: an exponential life in
          demands on the plan's clock, as a duty plan that changes).
          A demand plan is on the diagram's clock, and a ``"duty"`` is
          refused with it unless ``"demand_basis"`` is
          ``"operating"``: then the duty puts it on the calendar.
          ``"covariates"``, a surpyval ``StepSchedule``, runs a block
          whose ``"reliability"`` is a fitted surpyval regression model
          (proportional or additive hazards, accelerated failure time or
          accelerated life) under covariates that change over the
          diagram's time, from 0: each unit's life is drawn from when it
          is put into service, at the covariates in force as it ages,
          its age reset by its repairs and tasks as for any block while
          the schedule runs on. From new, repaired as new and with no task,
          test or shutdown, its values over time are worked out
          (``point_availability``, ``expected_events``,
          ``expected_cost``, ...); the simulations take it whatever it has
          (``availability``, ``cost``, ``simulate_timelines``, in
          Python); see the guide's "Covariates that change over time".
          ``"standby"`` makes the node a standby group of identical units,
          each failing and repaired as ``"reliability"`` and
          ``"repairability"`` say: a dict of ``"units"`` (by default 2),
          ``"k"`` (how many must operate, by default 1, fewer than
          ``"units"``), ``"dormancy_factor"`` (how fast a spare ages, as a
          fraction of an operating unit: 0, the default, for cold standby,
          1 for hot) and ``"switching_probability"`` (that switching a spare
          in works, by default 1). The group is up while ``k`` units
          operate. When one fails, the spare that has waited longest is
          switched in; a failed switch leaves the position empty until a
          repaired unit fills it. A spare that fails in standby is found at
          once. Each failed unit is repaired on its own, a job for the
          repair crews at the group's ``"priority"``, and then fills an
          empty position or waits as a spare. ``"repair_cost"`` and
          ``"replace_cost"`` are charged at each unit's failure, and
          ``"downtime_cost"`` while the group is down. A group takes no
          ``"preventive"`` or ``"inspection"`` schedule, and no
          ``"instant"`` repair. Its long-run values are exact from its
          Markov chain when its units' lives and repair times are
          exponential; it is simulated in Python.
          ``"load_sharing"`` makes the node a load-sharing group of
          identical units, each repaired on its own: a dict of
          ``"units"`` (by default 2), ``"k"`` (how many must work, by
          default 1, at most ``"units"``) and ``"load"`` (the total load
          the working units share, a positive number). The
          ``"reliability"`` is a fitted accelerated-failure-time model
          with the load as its one covariate (surpyval's
          ``ExponentialAFT``, ``WeibullAFT``, ...), as a
          [`LoadSharingModel`][repyability.LoadSharingModel] takes:
          while ``s`` units work, each carries ``load / s`` and uses up
          its life (drawn from the model's baseline) at the model's
          ``phi(load / s)``, so when one fails the others age faster,
          and when it is repaired they share the load again. Every unit
          that is up works; the group is up while ``k`` of them do.
          ``"identical"`` makes the node a block of identical,
          independent units, each failing and repaired on its own as
          ``"reliability"`` and ``"repairability"`` say: a dict of
          ``"units"`` and ``"k"`` (both needed), the block up while at
          least ``k`` units are: ``k`` equal to ``units`` for units in
          series, 1 for units in parallel. It is the diagram with the
          units drawn out (a
          [`RepeatedNode`][repyability.RepeatedNode]'s arrangement, each
          copy repaired), as one node. For both, ``"repair_cost"`` and
          ``"replace_cost"`` are charged at each unit's failure, a
          failed unit's repair is a job for the repair crews at the
          node's ``"priority"``, and ``"downtime_cost"`` is charged while
          the node is down. They take no maintenance, tests, imperfect
          repair, duty, covariates, upgrade or maintenance group yet, and
          no ``"instant"`` repair. Their long-run values and values over
          time are exact from the units' Markov chain when the lives and
          repair times are exponential (a load-sharing unit's baseline
          exponential); otherwise they are simulated, in Python.
        - A [`UnitPlan`][repyability.UnitPlan]: one unit's life
          and repair models, its tasks and its prices, of which the spec
          dict above is the shorthand. The node is the node given
          ``plan.spec()``; [`plans`][repyability.RepairableRBD.plans]
          reads each spec node back as a plan.
        - A [`NonRepairable`][repyability.NonRepairable], pairing a
          reliability model with a time-to-replace model. Each node gets
          its own copy, so one object can be given for several identical
          nodes.
        - A [`MarkovComponent`][repyability.MarkovComponent] that is
          restored by its own transitions: its states, the rates between
          them and the states it works in, as it is or in a spec with
          its prices (``{"reliability": <it>, "repair_cost": ...,
          "downtime_cost": ...}``, and no ``"repairability"``). It is
          independent of the other components; see the guide's Markov
          components.
        - A nested ``RepairableRBD``, which acts as one node that is up
          while its own system is up. In a simulation it runs its own
          simulation, on the same clock. It is not copied, so give each
          node its own object: nodes sharing one would share its
          simulation state, and ``availability`` then typically raises a
          ValueError. Its own costs are not counted in this RBD's costs.
        - [`PerfectReliability`][repyability.PerfectReliability] itself
          (or a spec whose ``"reliability"`` it is, with no costs or
          maintenance), for a junction: a node that never fails, such as a
          k-out-of-n vote point. It is no component: the analyses
          leave it out, the simulations draw nothing for it, and it passes
          whatever reaches it, up to a ``capacity`` if it is given one.
    k : dict[Hashable, int], optional
        k-out-of-n nodes, as ``{node: k}``: the node passes only if at
        least ``k`` of the branches entering it are working (and the node
        itself is working). By default None, meaning every k is 1.
    input_node : Hashable, optional
        The input (source) node. By default None: the only node with no
        incoming edge. If given, it must be that node, or a ValueError is
        raised.
    output_node : Hashable, optional
        The output (sink) node. By default None: the only node with no
        outgoing edge. If given, it must be that node, or a ValueError is
        raised.
    on_infeasible_rbd : str, optional
        ``"raise"`` (the default), ``"warn"`` or ``"ignore"``: what to do if
        the diagram is invalid (it has a cycle, a node other than the input
        or output node with no incoming or no outgoing edge, an unusable
        ``k``, or a node with no entry in ``components``): raise a
        ValueError, warn and build the RBD anyway, or build it silently.
        The problems found are recorded in ``structure_check``.
    downtime_cost_rate : float, optional
        Cost per unit time the whole system is down (e.g. lost
        production), by default 0.0 (not priced). It adds to each down
        component's own ``"downtime_cost"``, so lost output priced in
        both is counted twice (a series component down an hour costs
        both rates).
    capacity : dict[Hashable, float or dict], optional
        Each node's capacity, keyed by node name, by default None: the
        throughput it passes while it is up, a positive number in any unit
        (the same for every node), or a dict ``{level: probability}`` of the
        levels it works at and the probability of each while it is up; for
        [`capacity_distribution`][repyability.RepairableRBD.capacity_distribution].
        A node that is down passes nothing. A node with no capacity given
        limits nothing (``inf``), unless its model has capacities of its
        own: a reliability that is a
        [`DegradingNode`][repyability.DegradingNode], whose stages give its
        levels, or a nested ``RepairableRBD`` with capacities, whose
        distribution it then has.
    repair_crews : int, optional
        How many repair crews work on the components, by default None: as
        many as are needed, so no work waits. At most this many jobs
        proceed at once: a job is what brings a component back up (a repair
        or replacement, preventive maintenance that takes time, or a test
        that takes time), and the component is down from when the job falls
        due. A job that finds every crew busy waits, the component down,
        until a crew is free, which then takes the waiting job of the
        highest ``"priority"``, and of those the one that fell due first;
        a crew stays with a job until it is done. Maintenance or a test in
        no time needs no crew. A repair with a ``"repair_delay"`` falls due
        once the delay after its failure is over: a delay holds no crew. A
        nested ``RepairableRBD``'s components are worked on by its own
        crews. With fewer crews than components, components wait for each
        other: the simulations (``availability``, ``cost``, ``compare``)
        follow the queue, in Python. The long-run values, and those over
        time, then come from a Markov chain of the components' states and
        the queue: exactly where their lives and repairs are exponential,
        and numerically for a few components of others, how far each has
        gone followed too (see ``mean_availability``); the methods that
        assume independent components raise ``NotImplementedError``. With at
        least as many, no job waits, and every result is as without crews
        (but for a ``crew_delay`` or ``crew_hours``).
    maintenance_groups : dict, optional
        Options for the maintenance groups the components' ``"group"``
        keys form, by group name, by default None: for each, a dict of
        ``"setup_cost"`` (a number, by default 0) and ``"system_down"``
        (by default False). A member's failure, or its scheduled
        replacement, opens a *stop* of its group, at which every other
        member that is working, has an ``"opportunity"`` and is at least
        that old, is renewed too (opportunistic maintenance), taking its
        own maintenance time; a member whose own failure or replacement is
        due at that instant keeps it. With ``"system_down"``, any outage
        of the system is a stop of the group as well. The set-up cost is
        charged once per stop: once for all that starts at one instant.
        The simulations count each component's early renewals
        (``AvailabilityResult.opportunistic_renewals``) and charge the
        set-ups under ``"setup"``. Group members cannot have hidden
        failures or be standby groups. The exact methods refuse a
        component that can be renewed early; with none, a group's set-up
        is charged at each failure and each preventive replacement of a
        member in ``expected_cost_rate``. Simulated in Python.
    ccf_groups : list of CCFGroup, optional
        Common-cause groups (see [`CCFGroup`][repyability.CCFGroup]), by
        default none: identical components (the same life and repair
        models) that fail together. A group's model (a ``BetaFactor``,
        ``MGL`` or ``AlphaFactor``) splits the members' failure rate
        between causes, each
        member's own and shared ones, and each cause fails the members it
        names that are up, at once (whatever the model's ``basis``: a
        repairable component's failures are a rate). Each member alone
        still fails at its rate, so its own values are as without the
        group; the system's long-run values (``mean_availability``,
        ``mean_unavailability``, ``system_failure_frequency``, MTBF, MUT,
        MDT, the cost rate and the interval choices built on them) take
        the group in exactly, from a Markov chain of which members are
        down together. The members need exponential lives, and either
        hidden failures (an ``"inspection"``, with instant tests and
        repairs and one coverage for the group; a test finds a cause's
        failures alike, and each member is found by its own tests) or
        revealed ones, whose repairs may be of any kind for a few members
        (numerically, where they are not exponential; a ``Shocks`` model's
        members' lives too). The importance measures
        take the groups in too, a member's conditioned on its state at
        each time, and so do the allocations (a ``BetaFactor`` member's
        copies join its group; the availability allocations keep the
        members' availability) and the values over time from new, each
        group's chain followed from every member up. The simulations draw
        each cause as a Poisson process, failing the members it names that
        are up; they need exponential lives alone.
    shutdowns : Opportunities or dict, optional
        Outages planned on a period or at given times that hold the whole
        system, or a named set of its nodes, off line for a fixed time
        (see [Shutdowns](../guide/system-maintenance.md#shutdowns)), by
        default none: the site's
        [`Opportunities`][repyability.Opportunities] in model time (each
        opportunity a shutdown of its name, its ``takes_down`` the scope,
        its ``idle_ageing`` and ``opportunistic`` as below, a duration of
        None taking no time, and the record's ``shut_costs`` each shut's
        cost; on real dates, ``Opportunities.on_diagram`` puts them on
        the diagram's clock), or, as its shorthand, a name and a spec for
        each, of ``"period"`` and
        ``"offset"`` (the first shut's start, in ``[0, period)``; 0 puts
        the first at ``period``) or ``"times"`` (the shuts' starts,
        increasing), ``"duration"`` (0 or more, shorter than the period or
        the gaps between the times), ``"scope"`` (a list of the diagram's
        nodes; None, the default, for the whole system), ``"cost"``
        (charged at each shut), ``"idle_ageing"`` (True, the default:
        a block in scope not worked on keeps ageing; False: it stands
        still until the shut ends) and ``"opportunistic"`` (``{node:
        age}``, or one age for every block in scope under age
        replacement: at each shut, such a block that is working and at
        least that old is renewed as its own age replacement renews it,
        at its cost and in its time, and its next replacement counts from
        then; simulated, with the count renewed at each shut in
        ``AvailabilityResult.outage_jobs``). The work done at a shut is given
        on the block: ``"preventive": {"shutdown": name}`` renews it at every
        shut (with ``"older_than"``, only once that old, on the clock or, with
        ``"basis": "operating"``, in operating time; with ``"policy":
        "condition"``, on its condition; with a ``"restoration"``, partly;
        given a list of names, at every start of each, each renewal taking
        its own shut's length, over a horizon only), and
        ``"inspection": {"shutdown": name}`` tests it there; either takes the
        shut's calendar and duration, and the block must be in its scope. Shuts
        on a period are exact where the blocks fail independently, and so are
        shuts at given times over a horizon (they have no long run) where the
        blocks worked on in them are renewed; the rest is simulated, in Python.
    crew_cost_rate : float, optional
        What each repair crew costs per unit time, busy or not (its
        salary), by default 0.0 (not priced). The ``repair_crews`` crews
        cost ``repair_crews * crew_cost_rate`` per unit time from 0, the
        same in every simulation: every cost result has it under the
        category ``"crews"`` (over a window ``T``, ``n c T``; discounted
        at a rate ``r``, ``n c (1 - exp(-r T)) / r``), and the long-run
        cost rate ``n c``. It needs ``repair_crews``: as many crews as are
        needed cannot be priced.
    call_out : dict, optional
        A call-out crew, one more crew that comes only when jobs wait, by
        default None: ``{"when_waiting": k, "fee": f, "rate": c}``, with
        ``k`` a whole number of jobs, 1 or more, and ``"fee"`` and
        ``"rate"`` costs (0 if left out). The rule: when a job falls due,
        finds every crew busy and is then the ``k``-th waiting, the
        call-out crew comes at once and starts the waiting job the next free
        crew would have taken. (With a ``"delay"``, a number or a model of a
        time, it starts that long after it is called; left out, as the crews
        do, by ``crew_delay``.) While it is engaged there is one crew more, and
        a crew that finishes a job takes the next waiting one as ever. It
        leaves at the first end of a job that leaves a crew with no waiting job
        to take: the crews are alike, so the job the call-out crew has then, if
        any, is finished by the crew that came free. (It does not stay to
        finish its own job, and it is not sent away while a job still waits.)
        It is one crew: jobs that wait while it is engaged call no other. Each
        call-out costs ``f`` and its time engaged ``c`` per unit time, under
        the category ``"crews"``. The crews' Markov chain has it (the long-run
        values, those over time and the discounted ones, exact or numerical as
        for ``repair_crews``); the simulations follow
        the same rule, in Python. The same diagram without ``call_out``
        gives what the contract is worth: the difference of the two costs
        (or NPVs). It needs ``repair_crews``, and does nothing where no
        job can wait.
    crew_delay : float, model or dict, optional
        How long a crew takes to start on a repair, by default None (it
        starts at once): a number for a fixed time, a model of the time
        (a contractor's travel, a permit), or ``{"time": t, "per": p}``.
        Per ``"job"`` (the default) it comes before every repair; per
        ``"call"`` only before one that an idle crew is called to, so that
        a crew that goes on from a finished job to a waiting one starts at
        once. The crew is held through it. It comes before repairs alone
        (of a failure, or of one a test found): planned maintenance and
        tests have their crew booked for the date. The crews' Markov chain
        has an exponential delay exactly, and one that is a Gamma time of
        a whole shape (an Erlang's), and any other, a fixed time too,
        numerically; the simulations take any, in Python.
        It needs ``repair_crews``: give as many as there are components if
        none waits for another.
    crew_hours : dict, optional
        The hours the crews work, by default None (any): ``{"period": p,
        "on": [(start, end), ...]}``, the shifts in every period from 0, in
        the models' unit, so that ``{"period": 24.0, "on": [(8.0, 16.0)]}``
        is a day shift in hours. A crew takes a job only on shift, and work
        under way when a shift ends stops and goes on in the next (or runs
        over until it is done, with ``"run_over": True``): a repair time
        is then the hours of work, while a ``crew_delay`` runs day and
        night. Maintenance that takes time and falls due off shift is put
        off to the next, the component working on until then. Simulated, in
        Python. It needs ``repair_crews``, as ``crew_delay`` does.
    dependencies : Iterable[FunctionalDependency or Cascade], optional
        Components that need others to work, such as a power supply's loads
        ([`FunctionalDependency`][repyability.FunctionalDependency]), and
        those that wear faster while others are down, such as a pump left
        to carry the whole flow ([`Cascade`][repyability.Cascade]); by
        default none. What a component needs is in series with it wherever
        it is drawn, and a component that others only depend on is given in
        ``components`` and need not be in an edge. One whose life others
        change (it stops or fails for want of them, or wears faster) is a
        plain unit, with a life and a repair of its own alone (see
        [Components that depend on others](../guide/dependencies.md)).

    Attributes
    ----------
    components : dict
        Node name -> the model the node is simulated with: a
        ``NonRepairable`` (built from the spec dict, or a copy of the one
        given), a ``MarkovComponent`` or a nested ``RepairableRBD``.
    repairability : dict
        Node name -> its time-to-repair model (an ``ExactEventTime`` at 0
        for ``"instant"``), with a ``"repair_delay"`` the model of the delay
        and then the repair, or None for a nested ``RepairableRBD``.
    costs : dict
        Node name -> ``{cost key: number or distribution}``, for the nodes
        that declare at least one non-zero cost; a preventive-maintenance
        cost is under ``"preventive_cost"`` and an inspection cost under
        ``"inspection_cost"``.
    downtime_cost_rate : float
        The system downtime cost rate.
    capacity : dict
        The capacities given, keyed by node name, as floats.
    repair_crews : int or None
        The number of repair crews (None: as many as are needed).
    crew_cost_rate : float
        What each repair crew costs per unit time (0.0: not priced).
    call_out : dict or None
        The call-out crew's ``"when_waiting"``, ``"fee"`` and ``"rate"``
        (None: there is none), and its ``"delay"`` if it has its own.
    crew_delay : dict or None
        The ``"time"`` before a crew starts on a repair, and what it is
        ``"per"`` (None: no delay).
    crew_hours : dict or None
        The ``"period"`` of the crews' shifts, the shifts ``"on"`` in it,
        and whether they ``"run_over"`` (None: they work at any hour).
    acquisition_costs : dict
        Node name -> the one-off cost of buying the unit, for the nodes that
        declare a non-zero ``"acquisition_cost"``.
    dependencies : list[FunctionalDependency or Cascade]
        The dependencies given.
    input_node : Hashable
        The input node.
    output_node : Hashable
        The output node.
    nodes : list
        The names of the nodes other than the input and output nodes.
    structure_check : dict
        The results of the structural checks made at construction.
    COST_KEYS : tuple[str, ...]
        The optional cost keys of a spec dict: ``"repair_cost"``,
        ``"replace_cost"`` and ``"downtime_cost"``.
    PER_FAILURE_COST_KEYS : tuple[str, ...]
        The cost keys charged per failure, which may be distributions:
        ``"repair_cost"`` and ``"replace_cost"``.
    COMPONENT_SPEC_KEYS : tuple[str, ...]
        Every key a spec dict may carry.
    PREVENTIVE_KEYS : tuple[str, ...]
        The keys of a ``"preventive"`` spec: ``"interval"``, ``"policy"``,
        ``"duration"`` and ``"cost"``, a ``"condition"`` policy's
        ``"threshold"`` and ``"inspection_cost"``, an ``"age"``
        policy's ``"opportunity"``, a ``"condition"`` policy's
        ``"level"``, a ``"calendar"`` policy's ``"calendar"``, and a
        task's ``"restoration"``, ``"restore_to"``, ``"replace_every"``
        and
        ``"replacement_cost"``, a task's ``"shutdown"`` and
        ``"older_than"``, its times' ``"basis"``, and ``"replace_at"``,
        the times of a plan in place of an ``"interval"``.
    GROUP_KEYS : tuple[str, ...]
        The keys of a maintenance group's options: ``"setup_cost"`` and
        ``"system_down"``.
    REPAIR_MODELS : tuple[str, ...]
        The imperfect repair models a ``"repair"`` can name:
        ``"kijima1"`` and ``"kijima2"``.
    INSPECTION_KEYS : tuple[str, ...]
        The keys of an ``"inspection"`` spec: ``"interval"``, ``"duration"``,
        ``"cost"``, ``"offset"``, ``"coverage"``, ``"full_test"``,
        ``"shutdown"`` and ``"basis"``.
    STANDBY_KEYS : tuple[str, ...]
        The keys of a ``"standby"`` spec: ``"units"``, ``"k"``,
        ``"dormancy_factor"`` and ``"switching_probability"``.
    LOAD_SHARING_KEYS : tuple[str, ...]
        The keys of a ``"load_sharing"`` spec: ``"units"``, ``"k"`` and
        ``"load"``.
    IDENTICAL_KEYS : tuple[str, ...]
        The keys of an ``"identical"`` spec: ``"units"`` and ``"k"``.
    SHUTDOWN_KEYS : tuple[str, ...]
        The keys of a shutdown's spec: ``"period"``, ``"offset"``,
        ``"times"``, ``"duration"``, ``"scope"``, ``"cost"``,
        ``"idle_ageing"`` and ``"opportunistic"``.

    Raises
    ------
    ValueError
        If a spec dict has an unknown key, or a ``"repairability"`` string
        other than ``"instant"``; if a cost is not a finite, non-negative
        number, a ``"downtime_cost"`` or ``downtime_cost_rate`` is a
        distribution, or a cost distribution has no finite mean or puts
        appreciable probability on a negative cost (its 1e-12 quantile is
        below 0); if a ``"preventive"`` spec is not a dict of its keys with
        a positive ``interval``, a ``policy`` of ``"age"``, ``"block"`` or
        ``"condition"`` and a ``duration`` that is a model or
        ``"instant"``, or its ``"replace_at"`` is not positive, finite,
        increasing times under the ``"block"`` policy with no interval;
        if an ``"inspection"`` spec is not a dict of its
        keys with a positive, finite ``interval``, a ``duration`` that
        is a model or ``"instant"``, an ``offset`` from 0 to less than the
        interval, a ``coverage`` from 0 to 1 and, with a coverage below 1,
        a ``full_test`` that is a whole multiple of the interval, or a
        component has both; if a
        ``"standby"`` spec is not a dict of its keys with whole numbers
        ``units`` above ``k`` of at least 1, and a ``dormancy_factor`` and
        ``switching_probability`` in [0, 1], or its component has a
        schedule or instant repair; if a reliability model is not a
        surpyval parametric model or a ``StandbyModel``, or is a surpyval
        non-parametric one (fit a parametric distribution in surpyval);
        if ``input_node`` or ``output_node`` is not in the diagram, or is
        not its source or sink;
        if ``on_infeasible_rbd`` is not ``"raise"``, ``"warn"`` or
        ``"ignore"``; if the diagram is invalid and ``on_infeasible_rbd``
        is ``"raise"``; if a capacity is not a positive number or is for
        the input or output node or a node not in the diagram; if
        ``repair_crews`` is not a whole number of at least 1, a
        ``crew_cost_rate`` is not a finite, non-negative number or is
        given without ``repair_crews``, a ``call_out``, ``crew_delay`` or
        ``crew_hours`` is not as described or is given without
        ``repair_crews``, or a
        ``"priority"`` is not a finite number; or if an ``"opportunity"``
        is not an age from 0 to an age policy's interval, is given to a
        component in no group, or a group's member has hidden failures or
        is a standby group, or ``maintenance_groups`` names a group no
        component is in, or has options other than a non-negative
        ``"setup_cost"`` and a boolean ``"system_down"``; or if a
        ``"repair"`` is not a dict of a known ``"model"`` and a ``"q"`` in
        [0, 1], a ``"replace_after"`` is not a whole number of at least 1
        given with a ``q`` above 0, or an imperfectly repaired component
        is a standby group, is replaced on condition, or has a lifetime
        model with no ``Hf`` and ``qf``; or if a ``"restoration"`` is
        not a dict of a known ``"model"`` and a ``"q"`` in [0, 1] (or a
        fitted ``GeneralizedRenewal`` of Kijima's), is given with a
        ``"calendar"`` policy, a ``"level"``, an ``"opportunity"`` or to
        a standby group, a ``"replace_every"`` is not a whole number of
        at least 2 given with a restoration of ``q`` above 0, or a
        ``"replacement_cost"`` is given without one; or if ``ccf_groups`` holds
        anything but ``CCFGroup`` instances, a member that is not a
        component (or is a nested RBD or a standby group), a component in
        two groups, or a group of components with different life or
        repair models; or if a shutdown's spec has an unknown key, neither
        or both of a period and times, a duration as long as its period
        or a gap, an offset outside its period, or a negative cost; two
        shutdowns overlap; a scope names what is not a component; a
        task names a shutdown the diagram has not, gives what the shut
        gives (an interval, a duration, an offset, ...), or is on a block
        outside its scope; ``"older_than"`` is given without a shutdown,
        with a condition policy or a restoration; a shut stands still a
        block it cannot (one with a calendar of its own, nested, or tied
        to others); or a nested RBD has shutdowns of its own; or a task's
        ``"basis"`` is not ``"calendar"`` or ``"operating"``, or is
        ``"operating"`` at a shutdown with no ``"older_than"``, or under a
        ``"calendar"`` policy; or if ``dependencies`` name what is not a
        component, or a trigger with a capacity, or one that changes its
        dependents' lives has a dependent that is more than a plain unit
        (maintained, tested, a standby group, in a common-cause group, ...).
    TypeError
        If a component is not a spec dict, a ``NonRepairable`` or a
        ``RepairableRBD`` (a ``Repairable``, which models imperfect repair,
        cannot be a node).
    KeyError
        If a spec dict has no ``"reliability"`` or no ``"repairability"``.

    Examples
    --------
    Two pumps in parallel, each failing on average every 10 hours and
    taking 1 hour on average to repair:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> pump = {
    ...     "reliability": surv.Exponential.from_params([0.1]),
    ...     "repairability": surv.Exponential.from_params([1.0]),
    ... }
    >>> pumps = RepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": pump, "b": pump},
    ... )
    >>> round(pumps.mean_availability(), 4)  # 1 - (1 / 11) ** 2
    0.9917
    >>> result = pumps.availability(t_simulation=50, mc_samples=200, seed=0)
    >>> window = result.n_simulations * result.time_simulated_to
    >>> round(float(result.system_uptime) / window, 4)  # simulated
    0.9914

    The pair as one node of a larger system, in series with a valve that
    is replaced instantly at a cost of 250 per failure, while lost
    production costs 1000 per hour of system downtime:

    >>> plant = RepairableRBD(
    ...     [("s", "pumps"), ("pumps", "valve"), ("valve", "t")],
    ...     {
    ...         "pumps": pumps,
    ...         "valve": {
    ...             "reliability": surv.Weibull.from_params([500.0, 2.0]),
    ...             "repairability": "instant",
    ...             "replace_cost": 250.0,
    ...         },
    ...     },
    ...     downtime_cost_rate=1000.0,
    ... )
    >>> round(plant.mean_availability(), 4)  # the valve is never down
    0.9917
    >>> round(plant.expected_cost_rate(), 2)  # cost per hour, long run
    8.83

    A ``NonRepairable`` can stand in for a spec dict, and one object can
    serve several nodes, since each node gets its own copy:

    >>> from repyability import NonRepairable
    >>> unit = NonRepairable(
    ...     surv.Exponential.from_params([0.1]),
    ...     surv.Exponential.from_params([1.0]),
    ... )
    >>> same = RepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": unit, "b": unit},
    ... )
    >>> round(same.mean_availability(), 4)
    0.9917
    >>> same.components["a"] is same.components["b"]
    False
    """

    COST_KEYS = _spec.COST_KEYS
    PER_FAILURE_COST_KEYS = _spec.PER_FAILURE_COST_KEYS
    COMPONENT_SPEC_KEYS = _spec.COMPONENT_SPEC_KEYS
    REPAIR_MODELS = _spec.REPAIR_MODELS
    #: The rules of the components whose lives depend on others (see
    #: ``dependencies.Ties``); None where there are none.
    _ties: Optional[Ties] = None
    #: The sets of components that dependencies tie together, for the exact
    #: methods (see ``_tied_chain``).
    _tied_groups: Sequence["_tied_chain.TiedGroup"] = ()
    #: Whether its chains follow how far every life and repair has gone,
    #: where they need not (see ``_sensitivity._followed_alike``).
    _in_stages: bool = False
    #: The curves kept while an analysis shares them (see
    #: ``_sharing_curves``); None otherwise.
    _curve_memo: Optional[dict] = None
    #: The curves kept while an analysis builds each once (see
    #: ``_keeping_curves``); None otherwise.
    _curve_keep: Optional[dict] = None
    PREVENTIVE_KEYS = _spec.PREVENTIVE_KEYS
    PREVENTIVE_POLICIES = _spec.PREVENTIVE_POLICIES
    GROUP_KEYS = _spec.GROUP_KEYS
    INSPECTION_KEYS = _spec.INSPECTION_KEYS
    STANDBY_KEYS = _spec.STANDBY_KEYS
    LOAD_SHARING_KEYS = _spec.LOAD_SHARING_KEYS
    IDENTICAL_KEYS = _spec.IDENTICAL_KEYS
    SPARES_KEYS = _spec.SPARES_KEYS
    SHUTDOWN_KEYS = _shutdowns.SHUTDOWN_KEYS
    _PER_ACTION_COST_KEYS = _spec._PER_ACTION_COST_KEYS

    def __init__(
        self,
        edges: Iterable[tuple[Hashable, Hashable]],
        components: dict[Any, Any],
        k: Optional[dict[Any, int]] = None,
        input_node: Optional[Any] = None,
        output_node: Optional[Any] = None,
        on_infeasible_rbd: str = "raise",
        downtime_cost_rate: float = 0.0,
        capacity: Optional[dict[Any, float]] = None,
        repair_crews: Optional[int] = None,
        maintenance_groups: Optional[dict[Any, dict]] = None,
        ccf_groups: Optional[Sequence[Any]] = None,
        shutdowns: Any = None,
        crew_cost_rate: float = 0.0,
        call_out: Optional[dict] = None,
        crew_delay: Any = None,
        crew_hours: Optional[dict] = None,
        dependencies: Optional[Iterable[Dependency]] = None,
    ):
        _check_on_infeasible_rbd(on_infeasible_rbd)
        # A unit's UnitPlan is the node given its spec (UC-63 of
        # the maintenance README): the spec is the plan's shorthand.
        from repyability.maintenance._plan import UnitPlan

        components = {
            name: (
                component.spec()
                if isinstance(component, UnitPlan)
                else component
            )
            for name, component in dict(components).items()
        }
        # Capture the constructor inputs verbatim (before any mutation) so the
        # RBD can be faithfully serialised via to_dict()/to_json().
        edges = list(edges)
        # The lives as given: a fitted process is held below as the life
        # and repair it is, and drawn from its own fit by the uncertainty
        # methods (_repairable_uncertainty).
        self._given_lives = {
            name: component.get("reliability")
            for name, component in components.items()
            if isinstance(component, dict)
        }
        from repyability.rbd._bayesian_life import as_life
        from repyability.rbd._processes import as_spec
        from repyability.rbd.ccf import as_groups

        # PerfectReliability() stands for the class (#232), given alone or
        # as a spec's life; a fitted process as a spec's life is the life
        # and repair it is (#269).
        components = {
            name: (
                as_spec(
                    name,
                    {
                        **component,
                        "reliability": perfect_class(
                            as_life(component["reliability"])
                        ),
                        **{
                            key: as_life(component[key])
                            for key in ("repairability", "repair_delay")
                            if key in component
                        },
                    },
                )
                if isinstance(component, dict) and "reliability" in component
                else perfect_class(as_life(component))
            )
            for name, component in components.items()
        }
        ccf_groups = as_groups(ccf_groups) or None
        # An Opportunities record is read as the dicts it stands for, which
        # the diagram then keeps and saves.
        shutdowns = _shutdowns.as_specs(shutdowns)
        self.dependencies = as_dependencies(dependencies)
        self._init_args = {
            "edges": [tuple(e) for e in edges],
            "components": dict(components),
            "k": dict(k) if k else None,
            "input_node": input_node,
            "output_node": output_node,
            "on_infeasible_rbd": on_infeasible_rbd,
            "downtime_cost_rate": downtime_cost_rate,
            "capacity": dict(capacity) if capacity else None,
            "repair_crews": repair_crews,
            "maintenance_groups": (
                dict(maintenance_groups) if maintenance_groups else None
            ),
            "ccf_groups": list(ccf_groups) if ccf_groups else None,
            "shutdowns": (
                {name: dict(spec) for name, spec in shutdowns.items()}
                if isinstance(shutdowns, dict) and shutdowns
                else shutdowns or None
            ),
            "crew_cost_rate": crew_cost_rate,
            "call_out": (
                dict(call_out) if isinstance(call_out, dict) else call_out
            ),
            "crew_delay": (
                dict(crew_delay)
                if isinstance(crew_delay, dict)
                else crew_delay
            ),
            "crew_hours": (
                dict(crew_hours)
                if isinstance(crew_hours, dict)
                else crew_hours
            ),
            "dependencies": self.dependencies or None,
        }
        # Outages planned at given times, holding blocks off line (see
        # _shutdowns); their scopes are checked once the diagram is built.
        self._shutdowns = _shutdowns.validate(shutdowns)
        # A component that operates part of the time takes its life on
        # the calendar from here on; the spec as given keeps its life in
        # operating time, for its levers, draws and saving; and a task
        # counted in operating time is put on the calendar through the
        # duty, its spec as given keeping its times in operating time.
        # The duty of each such component, by node, converts the
        # intervals the interval choices give and take (see _intervals).
        # A block on a covariate schedule takes its life under it (see
        # _covariate_schedule); the spec as given keeps the regression
        # model and the schedule, for saving and drawing.
        # Load-sharing groups and blocks of identical units, checked
        # before a duty or covariates change the specs: each node's group
        # and the life its units draw (see _spec._validate_units_group).
        # A probability of failing per demand with a demand rate is the
        # exponential life its demands make (see _spec.on_demand), the
        # spec as given keeping the probability and the rate.
        components = _spec.on_demand(components)
        units_groups: dict[Any, Tuple[_Standby, Any]] = {}
        for name, component in components.items():
            if isinstance(component, dict) and any(
                component.get(key) is not None
                for key in ("load_sharing", "identical")
            ):
                _spec._validate_component_spec(name, component)
                group = _spec._validate_units_group(name, component)
                if group is not None:
                    units_groups[name] = group
        components = _covariate_schedule.on_schedules(components)
        components, self._operating_tasks, clocks = _on_duty(components)
        self.repair_crews = _validate_crews(repair_crews)
        self.crew_cost_rate = _spec._validate_crew_cost(
            crew_cost_rate, self.repair_crews
        )
        # A call-out crew (see _events._Crews): when it is called, its
        # fee and its rate while engaged.
        self._call_out = _spec._validate_call_out(call_out, self.repair_crews)
        self.call_out = (
            None
            if self._call_out is None
            else {
                key: value
                for key, value in self._call_out._asdict().items()
                if value is not None
            }
        )
        # The time before a crew starts on a repair, and the shifts the
        # crews work (see _events._CrewDelays and _Hours).
        self._delayed_repairs: Dict[Hashable, Any] = {}
        self._crew_delay = _spec._validate_crew_delay(
            crew_delay, self.repair_crews
        )
        self.crew_delay = (
            None if self._crew_delay is None else self._crew_delay._asdict()
        )
        self._crew_hours = _spec._validate_crew_hours(
            crew_hours, self.repair_crews
        )
        self.crew_hours = (
            None if self._crew_hours is None else self._crew_hours._asdict()
        )
        # Each component's place in the queue for a crew (higher first).
        self._priority: dict[Any, float] = {}
        self.downtime_cost_rate = _spec._validate_cost(
            "<system>", "downtime_cost_rate", downtime_cost_rate
        )
        # Per-node cost fields, pulled out of the component specs: a number,
        # or (per-failure costs only) a distribution. Only nodes that declare
        # at least one non-zero cost appear here.
        self.costs: dict[Any, dict[str, Any]] = {}
        # Scheduled preventive maintenance, by node (only schedules that
        # maintain: an infinite interval never does).
        self._preventive: dict[Any, _Preventive] = {}
        # Periodic inspection, by node: the nodes whose failures are hidden.
        self._inspection: dict[Any, _Inspection] = {}
        # Standby groups, by node: the nodes that are groups of units.
        self._standby: dict[Any, _Standby] = {}
        # One-off purchase costs, by node (only non-zero ones).
        self.acquisition_costs: dict[Any, float] = {}
        # Each component's own money (its "salvage", "escalation" and
        # "retire_at"), by node: what a valuation takes for it.
        self._valuation: dict[Any, dict] = {}
        # Each component's maintenance group, by node (see _maintenance).
        self._member_group: dict[Any, Hashable] = {}
        # Components repaired imperfectly, by node (see _ImperfectComponent).
        self._imperfect: dict[Any, _Imperfect] = {}
        # Components their preventive maintenance restores only partly, by
        # node (see _ImperfectComponent).
        self._restoring: dict[Any, _Restoration] = {}
        # Components upgraded at a time, by node (see _spec._Upgrade).
        self._upgrades: dict[Any, Any] = {}
        # The components whose repairs wait for a delay of their own (the
        # spec's "repair_delay"), by node: the delay and the repair, whose
        # total is the component's repair time (see _repair_delay).
        self._delays: dict[Any, Tuple[Any, Any]] = {}
        # Each component's own shelf of spares (its spec's "spares"), by
        # node: held as the diagram's shelves once it is built (see
        # _shelves.check_own).
        spares: dict[Any, _shelves.Shelf] = {}
        # What a component needs is in series with it, wherever it is
        # drawn: written into the structure, as nodes that repeat it.
        if self.dependencies:
            check_names(self.dependencies, components, "components")
            out = written_edges(edges, self.dependencies)
            edges, self._aliases = out.edges, out.repeats
            k = {**(k or {}), **out.votes}
            components.update(dict.fromkeys(out.votes, PerfectReliability))
        # The base class checks the names given components against the
        # edges; a component for a name in no edge is not part of the
        # diagram (the structure check reports it).
        self._models_given = [*components, *self._component_aliases()]
        in_edges = {node for edge in edges for node in edge}
        components = {
            name: component
            for name, component in components.items()
            if name in in_edges
        }
        # Junctions: nodes that never fail, such as a k-out-of-n vote point
        # (#182). They are no components: the structure is folded with them
        # working (see RBD._decomposition).
        self._junction_nodes = frozenset(
            name
            for name, component in components.items()
            if _is_junction(name, component)
        )
        self._perfect_given = self._junction_nodes
        components = {
            name: component
            for name, component in components.items()
            if name not in self._junction_nodes
        }
        reliability = {}
        repairability = {}
        nested: set = set()
        for name, component in components.items():
            if _spec._markov_spec(component):
                # A Markov component with its prices: per failure, per
                # unit of its down time, and to buy.
                _spec._validate_markov_spec(name, component)
                node_costs = {}
                for key in self.COST_KEYS:
                    if component.get(key) is None:
                        continue
                    cost = _spec._validate_component_cost(
                        name, key, component[key]
                    )
                    if not (isinstance(cost, float) and cost == 0.0):
                        node_costs[key] = cost
                if node_costs:
                    self.costs[name] = node_costs
                if component.get("acquisition_cost") is not None:
                    acquisition = _spec._validate_cost(
                        name, "acquisition_cost", component["acquisition_cost"]
                    )
                    if acquisition:
                        self.acquisition_costs[name] = acquisition
                component = components[name] = component["reliability"]
            if isinstance(component, dict):
                _spec._validate_component_spec(name, component)
                node_costs = {}
                for key in self.COST_KEYS:
                    if component.get(key) is None:
                        continue
                    cost = _spec._validate_component_cost(
                        name, key, component[key]
                    )
                    # A cost of 0 prices nothing, so it is left out.
                    if not (isinstance(cost, float) and cost == 0.0):
                        node_costs[key] = cost
                if component.get("preventive") is not None:
                    schedule, cost, inspecting = _spec._validate_preventive(
                        name,
                        component["preventive"],
                        component["reliability"],
                        self._shutdowns,
                    )
                    if cost is not None:
                        node_costs["preventive_cost"] = cost
                    if name in clocks:
                        # Counted in operating time on a plan that changes:
                        # its times or, at a shutdown, the unit's age there.
                        if schedule.shutdown is None:
                            schedule = schedule._replace(clock=clocks[name])
                        else:
                            schedule = schedule._replace(
                                age_clock=clocks[name]
                            )
                    # (One that never falls due is none: no interval, no
                    # early renewal at its group's stops and no calendar.)
                    if (
                        min(schedule.interval, schedule.opportunity) < np.inf
                        or schedule.policy == "calendar"
                    ):
                        self._preventive[name] = schedule
                        if inspecting is not None:
                            node_costs["inspection_cost"] = inspecting
                if component.get("inspection") is not None:
                    if name in self._preventive:
                        raise ValueError(
                            f"Component {name!r} has both a preventive "
                            "schedule and an inspection; give it one or the "
                            "other."
                        )
                    inspection, cost = _spec._validate_inspection(
                        name, component["inspection"], self._shutdowns
                    )
                    if cost is not None:
                        node_costs["inspection_cost"] = cost
                    if name in clocks:
                        # Counted in operating time on a plan that changes.
                        inspection = inspection._replace(clock=clocks[name])
                    self._inspection[name] = inspection
                if component.get("priority") is not None:
                    self._priority[name] = _validate_priority(
                        name, component["priority"]
                    )
                if component.get("standby") is not None:
                    self._standby[name] = _spec._validate_standby(
                        name, component
                    )
                life = component["reliability"]
                if name in units_groups:
                    self._standby[name], life = units_groups[name]
                if component.get("group") is not None:
                    self._member_group[name] = component["group"]
                imperfect = _spec._validate_imperfect(self, name, component)
                if imperfect is not None:
                    self._imperfect[name] = imperfect
                restoration, replacing = _spec._validate_restoration(
                    name, component, self._preventive.get(name), imperfect
                )
                if restoration is not None:
                    self._restoring[name] = restoration
                    if replacing is not None and (
                        "preventive_cost" in node_costs
                        or not (
                            isinstance(replacing, float) and replacing == 0.0
                        )
                    ):
                        # A replacement in place of a task with a cost is
                        # priced, even at 0.
                        node_costs["replacement_cost"] = replacing
                if component.get("upgrade") is not None:
                    upgrade = _spec._validate_upgrade(name, component)
                    self._upgrades[name] = upgrade
                    # Its schedule: replaced at the upgrade's time, by a
                    # unit of the new life (see _curves._plan_curve), as
                    # one more of its block or age replacements if it has
                    # them, or before its tests then. A unit kept in
                    # service is not replaced then (a plan of no times).
                    task = self._preventive.get(name)
                    tests = self._inspection.get(name)
                    if tests is not None:
                        if not upgrade.kept:
                            self._inspection[name] = tests._replace(
                                upgrade_at=upgrade.at
                            )
                    elif task is None:
                        self._preventive[name] = _Preventive(
                            upgrade.at,
                            "block",
                            None,
                            times=() if upgrade.kept else (upgrade.at,),
                        )
                    elif not upgrade.kept:
                        self._preventive[name] = task._replace(
                            upgrade_at=upgrade.at
                        )
                    if upgrade.cost:
                        node_costs["capital_cost"] = upgrade.cost
                if component.get("spares") is not None:
                    spares[name] = _shelves.from_spec(
                        name, component["spares"]
                    )
                own_money = _spec._validate_valuation(name, component)
                if own_money:
                    self._valuation[name] = own_money
                if component.get("acquisition_cost") is not None:
                    acquisition = _spec._validate_cost(
                        name, "acquisition_cost", component["acquisition_cost"]
                    )
                    if acquisition:
                        self.acquisition_costs[name] = acquisition
                calendar = self._preventive.get(name)
                if node_costs or (
                    calendar is not None and calendar.policy == "calendar"
                ):
                    # A component on a calendar policy is charged its
                    # calendar's prices, whatever else it declares.
                    self.costs[name] = node_costs
                repair_model = component["repairability"]
                if isinstance(repair_model, str):
                    # "instant": repaired in zero time. The component still
                    # *fails* (failure events fire, and any repair/replace
                    # cost is charged), but each outage has zero length, so
                    # it contributes no downtime and its availability is 1.
                    # The convenient assumption when repairs are much faster
                    # than the timescale being studied, or when no
                    # repair-time data exists.
                    if repair_model != "instant":
                        raise ValueError(
                            f"Component {name!r}: unknown repairability "
                            f"{repair_model!r}. Pass a fitted time-to-repair "
                            "model, or the string 'instant' for repair in "
                            "zero time."
                        )
                    repair_model = ExactEventTime.from_params(0)
                # By the spec's own keys, not the NonRepairable's (#233).
                for key, model in (
                    ("reliability", component["reliability"]),
                    ("repairability", repair_model),
                    ("repair_delay", component.get("repair_delay")),
                ):
                    no_distribution(model, f"The {key} of component {name!r}")
                delay = _spec._repair_delay(name, component)
                if delay is not None:
                    # Down for the delay and then for the repair, from here
                    # on one time.
                    _repair_delay.check(name, delay, repair_model)
                    self._delays[name] = delay, repair_model
                    repair_model = _repair_delay.time_down(delay, repair_model)
                try:
                    components[name] = NonRepairable(life, repair_model)
                except (TypeError, ValueError) as error:
                    raise type(error)(f"Component {name!r}: {error}") from None
                reliability[name] = life
                repairability[name] = repair_model
            elif isinstance(component, MarkovComponent):
                # Its states and moves are its own chain's: a group of
                # one unit (see _events.MARKOV).
                _spec._validate_markov(name, component)
                self._standby[name] = MARKOV
                reliability[name] = component
                repairability[name] = None
            elif isinstance(component, RepairableRBD):
                if id(component) in nested:
                    # One sub-system drawn at several nodes: a nested
                    # diagram carries its simulation state, so each node
                    # after the first gets its own copy, built from the
                    # same arguments (and models).
                    component = _spec.own_copy(component)
                    components[name] = component
                nested.add(id(component))
                reliability[name] = component
                repairability[name] = None
            elif isinstance(component, NonRepairable):
                # A NonRepairable carries its simulation state (whether it
                # fails or is repaired next), so each node gets its own copy:
                # one object can then be given for several identical parts,
                # here or in a nested RBD.
                components[name] = copy(component)
                reliability[name] = component.reliability
                repairability[name] = component.time_to_replace
            else:
                raise TypeError(_spec._unknown_component(name, component))
        refuse_nonparametric(
            {
                name: spec
                for name, spec in self._init_args["components"].items()
                if not isinstance(spec, RepairableRBD)
            }
        )

        super().__init__(
            edges,
            None,
            k,
            input_node,
            output_node,
            on_infeasible_rbd,
            capacity=capacity,
        )

        # Every intermediate graph node needs a component definition (the
        # input/output nodes do not): the base class has checked, and
        # reported the missing ones, rather than a KeyError mid-simulation.
        missing = list(self.structure_check["nodes_with_no_model"])
        self.structure_check["is_missing_components"] = bool(missing)
        self.structure_check["nodes_with_no_component"] = missing

        for node, component in components.items():
            if _never_settles(component):
                raise ValueError(
                    f"Component {node!r} fails at once and is repaired at "
                    "once, so a simulation would change its state without "
                    "end: give its life or its repair some length."
                )
        self.components = components
        self.repairability = copy(repairability)
        self._maintenance = _spec._validate_groups(self, maintenance_groups)
        self.ccf_groups = _spec._validate_ccf_groups(self, ccf_groups)
        check_capacities(
            self.dependencies, self.capacity, self._capacity_models()
        )
        check_tied(self)
        # The rules by which some components' lives depend on others.
        ties = Ties(list(components), self.dependencies)
        self._ties = ties if ties.tied else None
        self._tied_groups = _tied_chain.tied_groups(self)
        _shutdowns.check(self)
        _covariate_schedule.check(self)
        _crews.check(self)
        _crews.check_delays(self)
        # The shelves of spares the simulations draw on, its components'
        # own and its sub-systems', each one a simulation takes.
        self._own_shelves = _shelves.check_own(self, spares)

    #: The junctions are folded out of the structure (see ``RBD``).
    _FOLDS_JUNCTIONS = True
    _SIMULATE_INSTEAD = (
        "availability, cost and simulate_timelines simulate it (in Python)."
    )

    def _junctions(self) -> frozenset:
        """The junctions: nodes given ``PerfectReliability``, which never
        fail (see ``RBD._junctions``)."""
        return getattr(self, "_junction_nodes", frozenset())

    def _repr_details(self) -> List[str]:
        """What shapes the repairable diagram, for ``repr``: its
        maintenance, tests, standby groups, nested RBDs and repair crews."""
        counts = [
            (len(getattr(self, "_preventive", {})), "maintained"),
            (len(getattr(self, "_inspection", {})), "tested"),
            (
                sum(
                    a.key != "markov"
                    for a in getattr(self, "_standby", {}).values()
                ),
                "standby group(s)",
            ),
            (
                sum(
                    a.key == "markov"
                    for a in getattr(self, "_standby", {}).values()
                ),
                "Markov component(s)",
            ),
            (len(getattr(self, "_imperfect", {})), "repaired imperfectly"),
            (
                len(getattr(self, "_restoring", {})),
                "restored partly by maintenance",
            ),
            (
                sum(
                    isinstance(c, RepairableRBD)
                    for c in getattr(self, "components", {}).values()
                ),
                "nested RBD(s)",
            ),
        ]
        counts.append(
            (len(getattr(self, "ccf_groups", ())), "common-cause group(s)")
        )
        dependencies = getattr(self, "dependencies", [])
        needs = len(functional(dependencies))
        counts.append((needs, "functional dependency(ies)"))
        counts.append((len(dependencies) - needs, "cascade(s)"))
        out = [f"{count} {what}" for count, what in counts if count]
        if getattr(self, "repair_crews", None) is not None:
            out.append(
                f"{self.repair_crews} repair crew(s)"
                + (" with a delay" if self.crew_delay is not None else "")
                + (" on shifts" if self.crew_hours is not None else "")
            )
        junctions = self._junctions()
        if junctions:
            out.append(
                "junction(s) "
                + ", ".join(repr(n) for n in sorted(junctions, key=str))
            )
        return out

    @property
    def _joint_groups(self) -> List[Any]:
        """The sets of components that are not independent of each other,
        whose states the exact methods take jointly: the common-cause
        groups, and the components that dependencies tie together."""
        return [*self.ccf_groups, *self._tied_groups]

    def _ccf_plan(
        self, structure, alike: Sequence[bool] = (), cut_sets: bool = False
    ) -> "_ccf_modules.Plan":
        """How the joint groups are worked out in ``structure`` (the
        decomposition, or its dual), each in the smallest module holding its
        members, where those that are ``alike`` may be counted (see
        ``_ccf_modules.Plan``), with ``cut_sets`` in its failed cut sets too:
        once for each."""
        cache = self._cache.kept("ccf_plans")
        key = (id(structure), tuple(alike), cut_sets)
        entry = cache.get(key)
        if entry is None or entry[0] is not structure:
            plan = _ccf_modules.Plan(
                structure, self._joint_groups, cut_sets, alike
            )
            entry = cache[key] = (structure, plan)
        return entry[1]

    def _ccf_measure(
        self,
        measure: str,
        inputs: tuple,
        weights: Optional[np.ndarray],
        kind: str = "failure",
        fv_type: str = "c",
        method: str = "exact",
        held: Collection[Hashable] = (),
    ) -> dict:
        """An importance measure of every node with the common-cause groups
        (``measure``, one of ``_importance_time``'s names), at the points
        ``inputs`` gives (see ``_ccf_tabled``): averaged with ``weights``,
        each ratio a ratio of the averages, or at each point without.

        A node outside the groups is independent of them, so its measures
        come from the system's probabilities with it held working and
        failed, as without groups. A member's state says something of its
        group's, so it is conditioned on: ``A(1_i)`` and ``A(0_i)`` at each
        point are the system's availability given the member up and given
        it down then, from the joint probabilities summed over its group's
        combinations (see ``_ccf_modules.Evaluation.given``); where the
        state has no chance at a point (a member off line for its test),
        the system with it held so. Birnbaum's measure is the difference
        between the two, taken from whichever end keeps its precision, the
        system's unavailability or its availability. The joint importance
        (``_importance_time.JOINT``) conditions on each pair's states the
        same way (see ``_ccf_modules.joint_importance``), 0 for a pair
        with a node in ``held`` (those held up or down). Fussell-Vesely
        sums each combination's numerators, the nodes being independent
        given it."""
        one_of("kind", kind, ("failure", "success"))
        if fv_type not in ("c", "p"):
            raise ValueError(
                "fv_type must be either 'c' (cut-set) or 'p' (path-set), "
                f"fv_type={fv_type!r} was given."
            )
        one_of("method", method, ("exact", "rare_event"))
        evaluation = _ccf_groups._ccf_tabled(self, *inputs)
        R_t, Q_t = evaluation.system()

        def mean(value):
            if weights is None:
                return np.broadcast_to(
                    np.asarray(value, dtype=float), R_t.shape
                )
            return np.atleast_1d(weights @ np.asarray(value, dtype=float))

        R, Q = mean(R_t), mean(Q_t)
        out: dict = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            if measure == _importance_time.FUSSELL_VESELY:
                shares = _ccf_groups._ccf_fv_shares(
                    self, evaluation, inputs, fv_type, method
                )
                return {node: mean(shares[node]) / Q for node in self.nodes}
            if measure == _importance_time.JOINT:
                held = set(held)
                return Pairs.of(
                    list(self.nodes),
                    lambda i, j: mean(
                        0.0 * R_t
                        if i in held or j in held
                        else _ccf_modules.joint_importance(evaluation, i, j)
                    ),
                )
            for node in self.nodes:
                given = evaluation.given((node,))
                (works, r1, q1), (fails, r0, q0) = (
                    given[True,],
                    given[False,],
                )
                if node not in evaluation.group_of:
                    works, fails = evaluation.p[node], evaluation.q[node]
                change = np.where(Q_t <= R_t, q0 - q1, r1 - r0)
                if measure == _importance_time.BIRNBAUM:
                    value = mean(change)
                elif measure == _importance_time.IMPROVEMENT:
                    value = mean(fails * change)
                elif measure == _importance_time.RAW:
                    value = mean(q0) / Q
                elif measure == _importance_time.RRW:
                    value = Q / mean(q1)
                elif kind == "failure":
                    value = mean(fails * change) / Q
                else:
                    value = mean(works * change) / R
                out[node] = value
        return out

    @property
    def plans(self) -> dict:
        """Each node given as a spec dict or a plan, as the
        [`UnitPlan`][repyability.UnitPlan] it states (UC-63 of
        the maintenance README), by node; a fitted renewal process given
        as a life reads as its life from new and its repairs."""
        from repyability.maintenance._plan import UnitPlan

        return {
            name: UnitPlan.from_spec(component)
            for name, component in self._init_args["components"].items()
            if isinstance(component, dict)
        }

    @property
    def has_costs(self) -> bool:
        """Whether any cost has been declared (per-component or system-wide).

        True if some component declares a non-zero ``"repair_cost"``,
        ``"replace_cost"``, ``"downtime_cost"``, or preventive-maintenance
        or inspection ``"cost"`` or ``"replacement_cost"`` (a cost
        distribution always counts), is
        on a ``"calendar"`` policy (charged its calendar's prices), a
        maintenance group has a set-up cost, a shutdown has a cost, or
        ``downtime_cost_rate`` or ``crew_cost_rate`` is
        non-zero: whether running the system costs anything. Costs of 0
        price nothing, costs declared inside a nested ``RepairableRBD`` do
        not count (a nested diagram that carries any is warned of when
        this one is built), and neither does an
        ``"acquisition_cost"`` (a one-off cost, see ``total_cost``). When
        nothing is priced, not even an acquisition cost, there is no cost
        model to evaluate: the cost analyses (``expected_cost_rate``,
        ``total_cost``, ``expected_cost`` and ``cost``) refuse, as
        ``routes.Refused``, and the ``cost`` of ``availability``'s result
        is None. With an acquisition cost alone, ``expected_cost_rate``
        is 0.0, and ``cost`` and that result's ``cost`` have no running
        cost, exactly, with the acquisition cost beside it.

        Returns
        -------
        bool
            True if anything is priced.
        """
        return (
            bool(self.costs)
            or bool(self.downtime_cost_rate)
            or bool(getattr(self, "crew_cost_rate", 0.0))
            or _crews._call_out_priced(self)
            or any(
                group.setup_cost
                for group in getattr(self, "_maintenance", {}).values()
            )
            or any(
                shut.cost for shut in getattr(self, "_shutdowns", {}).values()
            )
            or bool(_nested_costs.priced(self))
        )

    @_long_run.follows_upgrades
    def expected_cost_rate(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """Returns the long-run expected cost per unit time.

        Exact (no simulation), from the steady-state quantities:

        ```text
        rate = downtime_cost_rate * (1 - A_sys)
               + sum_i omega_i * (repair_cost_i + replace_cost_i)
               + sum_i nu_i * preventive_cost_i
               + sum_i inspection_cost_i / tau_i
               + sum_i (1 - A_i) * downtime_cost_i
               + repair_crews * crew_cost_rate
        ```

        where ``A_sys`` is the system's long-run availability
        (``mean_availability``), ``A_i`` is node i's (see
        ``node_availability``), ``omega_i`` is node i's long-run failure
        frequency, ``1 / (MTTF_i + MTTR_i)``, and ``nu_i`` its frequency of
        preventive replacements. So ``repair_cost`` and ``replace_cost``
        are charged per corrective action (failure), the preventive cost
        per preventive action, and the downtime rates per unit time down.
        A cost given as a distribution enters through its mean. The result
        is in cost per unit of the component models' time.

        Under age replacement at ``T`` a component renews at a failure or
        at a preventive replacement, whichever comes first, in cycles of
        mean length ``C = integral_0^T R + F(T) * MTTR + R(T) * MTTP``
        (``MTTP`` the mean maintenance time), so ``omega_i = F(T) / C`` and
        ``nu_i = R(T) / C``: the renewal-reward rate. With instant repair
        and maintenance the component's own cost rate is
        ``(c_p * R(T) + c_u * F(T)) / integral_0^T R``, as
        ``NonRepairable.cost_rate`` computes.

        Under block replacement at ``T`` the renewals are the block times at
        which the component is up (see ``node_availability``): with ``L``
        the mean time between them and ``N`` the mean number of failures in
        between, ``omega_i = N / L`` and ``nu_i = 1 / L``. With instant
        repair and replacement that is ``(c_p + c_u * M(T)) / T``, ``M`` the
        renewal function of the lives.

        A component with hidden failures is inspected every ``tau_i`` and,
        with a constant failure rate ``lambda``, fails ``(1 - exp(-lambda *
        tau_i)) / tau_i`` times per unit time (at most once per interval).
        With inspection cost ``c_i`` and downtime cost rate ``c_d`` it
        costs ``c_i / tau + c_d * U(tau)``, ``U`` its unavailability (see
        ``node_availability``): frequent tests cost more, and rare ones
        leave failures hidden for longer. The rate is least near ``tau =
        sqrt(2 * c_i / (lambda * c_d))``.

        With limited ``repair_crews``, ``A_sys``, ``A_i`` and ``omega_i``
        come from the crews' Markov chain (see ``mean_availability``): a
        component waiting for a crew is down, and pays its downtime cost,
        and it fails at its constant rate while it is up. The crews'
        salaries (``crew_cost_rate`` each) are paid whatever happens.

        Every cost is optional and defaults to 0, so any subset can be
        priced; with nothing priced, not even an acquisition cost (see
        ``has_costs``), there is no cost model to evaluate, and this
        refuses (with an acquisition cost alone it is 0.0). Costs
        are undiscounted, and only this RBD's own costs count: costs
        declared inside a nested ``RepairableRBD`` are left out (a nested
        diagram that carries any is warned of when this one is built).
        The simulated counterpart is ``cost``, whose ``cost_rate``
        converges to this value as the window grows.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always working: they never fail, so
            they incur no corrective or downtime cost, by default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed: they incur no corrective
            cost (they never change state) but are down for all time, by
            default None.

        Returns
        -------
        float
            Expected cost per unit time.

        Raises
        ------
        ValueError
            If nothing is priced, not even an acquisition cost (see
            ``has_costs``; as ``routes.Refused``), or a working/broken
            node is unknown, is the input or output node, or is in both
            sets.
        NotImplementedError
            If a component is under block replacement with models its
            exact values do not cover (see ``node_availability``), or has
            hidden failures its numerical values do not cover (see
            ``mean_availability``); or, while a component can wait for a
            repair crew, as for ``mean_availability``: simulate it with
            ``cost``.

        Examples
        --------
        One component with MTTF 10 and MTTR 1 is up 10/11 of the time and
        fails 1/11 times per unit time, so at 100 per repair and 50 per unit
        time of outage the cost rate is ``(100 + 50) / 11``:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {
        ...         "c": {
        ...             "reliability": surv.Exponential.from_params([0.1]),
        ...             "repairability": surv.Exponential.from_params([1.0]),
        ...             "repair_cost": 100.0,
        ...         }
        ...     },
        ...     downtime_cost_rate=50.0,
        ... )
        >>> round(rbd.expected_cost_rate(), 4)
        13.6364
        """
        return _costs.expected_cost_rate(
            self, working_nodes=working_nodes, broken_nodes=broken_nodes
        )

    @property
    def acquisition_cost(self) -> float:
        """The one-off cost of buying the components: the sum of their
        ``"acquisition_cost"`` (0.0 if none is given). Only this RBD's own
        components count, not those inside a nested ``RepairableRBD``."""
        return _costs.acquisition_cost(self)

    def total_cost(
        self,
        horizon,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        discount_rate: float = 0.0,
    ) -> Union[float, np.ndarray]:
        """Returns the total cost of owning the system for ``horizon``.

        The life-cycle cost: buying the components, then running the system
        for ``horizon`` at the long-run cost rate,

        ```text
        total = acquisition_cost + expected_cost_rate() * horizon
        ```

        with ``acquisition_cost`` the sum of the components'
        ``"acquisition_cost"``. With a ``discount_rate`` ``r`` it is the
        present value: the components are bought at the start, and
        the running costs, spent at a steady rate, are discounted
        continuously, so the horizon counts as ``(1 - exp(-r * horizon)) /
        r``. The running cost is the long-run rate,
        exact over a horizon long compared with the components' cycles;
        ``expected_cost(horizon).total`` is the exact expected cost of
        owning the system from new, and ``cost`` simulates a window from new
        (whose ``CostResult`` gives the same ``acquisition_cost``
        separately).

        Parameters
        ----------
        horizon : float or array-like
            How long the system is owned, in the time unit of the component
            models: non-negative, and finite unless the costs are discounted
            (``inf``, owned for ever). An array of horizons gives a
            total for each.
        working_nodes : Collection[Hashable], optional
            As for ``expected_cost_rate``, by default None.
        broken_nodes : Collection[Hashable], optional
            As for ``expected_cost_rate``, by default None.
        discount_rate : float, optional
            The continuous discount rate per unit time of the component
            models, by default 0 (undiscounted): for an annual rate of 7%
            with models in hours, ``math.log(1.07) / 8760``. A rate that
            discounts the costs away (one per year with models in hours,
            say) is warned of.

        Returns
        -------
        float or numpy.ndarray
            The total cost over the horizon, or over each.

        Raises
        ------
        ValueError
            As for ``expected_cost_rate`` (nothing priced, as
            ``routes.Refused``, first); if ``horizon`` is negative, or
            infinite without a ``discount_rate``; or if ``discount_rate``
            is not a finite, non-negative number.
        NotImplementedError
            As for ``expected_cost_rate``.

        Examples
        --------
        A pump bought for 20,000, failing on average every 1000 hours,
        repaired in 10 at 500 per repair, with lost production at 100 per
        hour, owned for ten years:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {
        ...         "p": {
        ...             "reliability": surv.Exponential.from_params([1e-3]),
        ...             "repairability": surv.Exponential.from_params([0.1]),
        ...             "repair_cost": 500.0,
        ...             "acquisition_cost": 20000.0,
        ...         }
        ...     },
        ...     downtime_cost_rate=100.0,
        ... )
        >>> round(rbd.expected_cost_rate(), 4)  # (500 + 100 * 10) / 1010
        1.4851
        >>> round(rbd.total_cost(87600.0))
        150099

        Its present value at 7% a year, the ten years counting as 63,656
        hours:

        >>> import math
        >>> r = math.log(1.07) / 8760  # per hour
        >>> round(rbd.total_cost(87600.0, discount_rate=r))
        114538
        """
        return _costs.total_cost(
            self,
            horizon=horizon,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            discount_rate=discount_rate,
        )

    def spares_demand(
        self,
        horizon: float,
        *,
        nodes: Optional[Collection[Hashable]] = None,
        fleet: int = 1,
        method: str = "exact",
        mc_samples: Optional[int] = None,
        seed=None,
        parts: Optional[Mapping[Hashable, Collection[Hashable]]] = None,
    ) -> Dict[Hashable, SparesDemand]:
        """How many spares each component uses over ``[0, horizon)``, from
        new: the distribution of its replacements, for one system or a
        fleet of ``fleet``; and how many each part that several components
        use (``parts``) takes from its one shelf.

        A component uses a spare at each failure and at each preventive
        replacement; a standby group at each of its units' failures. Its
        replacements are a renewal process: each up time (its life, or the
        replacement age if that comes first) ends in one, then a repair or
        maintenance time, and it starts again as new. So the ``n``-th
        replacement comes after ``n - 1`` whole cycles and an up time, and
        the probability of ``n`` or more by the horizon is that of their
        sum falling before it (a replacement at the horizon itself falls
        after it, as in the simulation). ``method="exact"`` works that out
        on a grid, for components with corrective repair
        alone or under age replacement. Under block replacement, a unit's
        next replacement is at its failure or at the next block time,
        whichever comes first (a unit down then skips it), counted block
        interval by block interval on the grid. With hidden failures, the
        replacements fall on the tests that find them, and are counted
        there: exactly, tested and repaired in no time by tests that find
        every failure, and otherwise from the cycle between those tests,
        followed test by test (with tests that can miss a failure, over
        where each cycle starts between the full tests). A fleet's count
        is the sum of its systems', independent and each from new.
        ``method="simulate"`` counts them in ``mc_samples`` simulations of
        the whole system instead, which also covers standby groups, repair
        crews and tests that can last as long as their interval. With
        constant failure rates and instant repair, the counts are Poisson.

        Identical parts often share one shelf: the seals of a station's
        three pumps come from one bin. ``parts={part: [nodes]}`` pools the
        spares of each part's components: their counts are
        independent, so the part's is their sum (by simulation, the sum in
        each simulation). Its components may differ, one under age
        replacement and the others not.

        The exact count convolves a component's replacement times on a
        grid, once for each replacement likely in the horizon, so it
        grows with the horizon over the component's life (a few seconds
        for some hundreds of replacements), and under block replacement
        with the number of block intervals too: count a long horizon by
        simulation.

        Parameters
        ----------
        horizon : float
            The time counted over, from new.
        nodes : Collection[Hashable], optional
            The components to count for, by default every component, or
            none when ``parts`` are given. By default a nested RBD's
            (a sub-system's) components are counted too, each as ``(node,
            component)``, exactly through its own models, or by
            simulation from its own runs on the same seed (refused where
            a shutdown stands it still or a group renews it).
        fleet : int, optional
            How many systems, by default 1.
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``.
        mc_samples : int, optional
            The number of simulations for ``method="simulate"``, by default
            10_000.
        seed : int, optional
            Seeds the simulations, by default None.
        parts : dict, optional
            ``{part: [nodes]}``: the components whose spares come from one
            shelf, counted together under the part's name. A node is in one
            part at most, and a part is named apart from the components.
            A member may be a sub-system's component, ``(node,
            component)``: its demand is independent of the other
            levels', so the part's count is their sum.

        Returns
        -------
        dict[Hashable, SparesDemand]
            Per component, and per part, the distribution of the spares it
            uses, with its ``mean``, ``std``, and ``stock(probability)``:
            the fewest spares that cover the horizon with that probability.

        Raises
        ------
        ValueError
            If ``horizon`` is negative or not finite, ``fleet`` is not a
            whole number of at least 1, ``method`` is unknown, ``nodes`` or
            a part names a node that is not a component, or a nested RBD,
            or ``parts`` is not as above.
        NotImplementedError
            For a part with two members in one common-cause group, or one
            that names a sub-system's component; by simulation, with a
            sub-system and no ``nodes``; and
            with ``method="exact"``, for a standby group, a component with
            hidden failures whose tests can last as long as their interval,
            or while a component can wait for a repair crew (see
            ``repair_crews``), or if more than 2,000 replacements are
            likely: count them by simulation.

        Examples
        --------
        A pump with a constant failure rate of 0.01 an hour, replaced in no
        time, for a fleet of 5 over 1,000 hours: Poisson with mean 50.

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([0.01]),
        ...             "repairability": "instant",
        ...         }
        ...     },
        ... )
        >>> demand = rbd.spares_demand(1000.0, fleet=5)["pump"]
        >>> round(demand.mean, 4)
        50.0
        >>> demand.stock(0.95)
        62
        """
        _shutdowns.refuse(self, "spares_demand")
        return _spares.spares_demand(
            self,
            horizon=horizon,
            nodes=nodes,
            fleet=fleet,
            method=method,
            mc_samples=mc_samples,
            seed=seed,
            parts=parts,
        )

    def spares_stock(
        self,
        lead_time: float,
        *,
        fill_rate: Optional[float] = None,
        stockout_probability: Optional[float] = None,
        nodes: Optional[Collection[Hashable]] = None,
        fleet: int = 1,
        parts: Optional[Mapping[Hashable, Collection[Hashable]]] = None,
        method: str = "exact",
        horizon: Optional[float] = None,
        no_stockout: Optional[float] = None,
        repairs: bool = False,
        emergency_time: Optional[float] = None,
        emergency_cost: Optional[float] = None,
        confidence: float = 0.95,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Mapping[Hashable, Union[SparesStock, SimulatedSparesStock]]:
        """The fewest spares of each component (or each part several
        share, ``parts``) to hold for a fill rate, or to run out no more
        than a fraction of the time, when each spare used is reordered at
        once and arrives ``lead_time`` later (one-for-one, or ``(S - 1,
        S)``, replenishment), in the long run; or, with
        ``method="simulate"``, over a ``horizon`` from new, and to be
        that sure of getting through it with no repair waiting for a
        spare (``no_stockout``).

        **How many spares to hold to be X% sure.** With
        ``method="simulate"``, the shelf is in the runs: each run starts
        with ``S`` on the shelf, a spare used is reordered at once, and a
        repair that finds the shelf empty waits for the next to arrive
        (so the unit is down longer and its next failures come later).
        Stocks 0, 1, ... are
        run on one seed until each meets its targets: ``no_stockout`` (the
        chance of no stock-out at all over the horizon, met by its lower
        confidence bound at ``confidence``, so "90% sure, with 95%
        confidence"), and ``fill_rate`` and ``stockout_probability`` over
        the horizon (their estimates). A replacement takes a spare (each
        failure repaired as new, a group's unit failures); a failure
        repaired imperfectly (the spec's ``"repair"``) takes one only with
        ``repairs=True``. A preventive task that replaces the unit takes
        one too, and with the shelf empty is put off until it is in (the
        unit runs on, and a failure first takes the task's spare); a test
        that finds a hidden failure takes one, its repair starting once
        the test is over and the spare is in; and with repair crews, a
        repair that waits for its spare queues for a crew only once it is
        in. The components it sizes run on its shelves, the others on
        their own (their spec's ``"spares"``), and the exact stock refuses
        a component with a shelf of its own. Each component or part has
        its own
        ``SimulatedSparesStock``, with every stock tried (``by_stock``).
        For a bad year's *downtime* (rather than a stock-out) to stay
        under a limit, use ``least_spend_for_downtime(spares=...)``. With
        a lead time longer than the horizon, nothing ordered arrives in
        it, and ``spares_demand(horizon)`` gives the same chance exactly:
        that the demand is at most the stock.

        The rest of this describes the long run (``method="exact"``).

        With a stock of ``S`` a spare is on the shelf while fewer than
        ``S`` are on order: those used in the last lead time. The demand is
        the component's replacements (see ``spares_demand``), in the long
        run: from a random time the first comes at the end of what is left
        of an up time, or after what is left of a repair or maintenance and
        an up time, and the next after whole cycles. Were the demand to go
        on while a repair waits for a spare, the stock-out probability
        would be that of ``S`` or more replacements in a lead time from a
        random time, and the fill rate that of fewer than ``S`` in the lead
        time before a replacement (``on_order`` and
        ``on_order_at_demand``). For a fleet, the systems' demands add up;
        those of units replaced or tested on a calendar come on the same
        dates (see below).

        **A unit waiting for a spare makes no demand.** It is down until
        the spare comes, so with ``n`` units on the shelf (the fleet times
        the components of a part) and ``k > S`` on order, ``k - S`` are
        waiting and only the rest can fail. The values for a stock take
        that in, as a finite source (a machine-repairman model): a random
        time finds ``k`` on order as often as ``on_order[k]`` times the
        product, over ``j < k``, of the share of the units up, ``a_j = (n
        - max(0, j - S)) / n``, and a demand as ``on_order_at_demand[k]``
        times that and ``a_k``. For units with one constant failure rate,
        replaced in no time and on no schedule, that is exact
        (``SparesStock.exact``): Poisson demand reweighted so is the
        finite source's distribution whatever the lead time's, and a
        demand finds it weighed by the demand going on. One spare for one
        such unit meets ``1 / (1 + lambda L)`` of demands, not
        ``exp(-lambda L)``. Otherwise (repairs that take time, wear-out lives,
        schedules, tests, rates that differ within a part) it is an
        approximation, and says so with a warning: close where stock-outs
        are rare, and several percent off where they are common. For
        wear-out lives it is short of the shelf's fill rate (on the side of
        holding more), by much with a lead time of several lives, whose
        demands the waits put in step with the orders' arrivals (0.02 where
        the shelf meets 0.30); for lives that fail early it can be past it
        (0.70 where the shelf meets 0.67). ``method="simulate"``, over a
        horizon of many lead times, runs the shelf itself. **So where each
        unit's demand in a lead time is one or more on average** (a lead
        time of a life or more), its lives are not at a constant rate
        (wear-out), and stock-outs are common at the margin (one spare
        fewer leaves the shelf empty a tenth of the time or more), the
        stock is found with the shelf
        in the runs instead: 200 runs of about 500 demands each, from new, at
        stocks 0, 1, ... until the fill rate and the time out of stock over
        them meet the targets (seeded, by default by 1, so the same at every
        call), its values estimates. The result says so
        (``method="simulated"`` and its ``reason``) and so does a warning,
        with the values at every stock tried (``simulated``).

        **On the same dates.** Units under block replacement on one interval,
        or tested on the same dates, are replaced together: every system of
        the fleet, and the components of a part. A date's demands come at one
        instant, the first of them finding what was on order and the last the
        others' too. What each demand finds is worked out so; but the units
        are taken to go on asking for spares while they wait for one
        (``SparesStock.sources`` is None), which errs on the side of holding
        more: by little at a high target, and by several percent or more where
        stock-outs are common, as a warning says (the runs above are not made
        for them). Systems each on dates of their own need fewer: the
        [guide](../guide/spares.md#a-fleets-stock-on-the-same-dates) adds
        them up from one system's ``on_order`` and ``on_order_at_demand``.

        The counts are worked out on a grid, for components
        with corrective repair alone or under age replacement; and on its
        tests, for a component with hidden failures (from a random time,
        the next replacement is ``j`` tests on with probability ``P(C >=
        j) / S``, ``C`` a cycle's length in tests and ``S`` its mean):
        exactly, tested and repaired in no time by tests that find every
        failure, and otherwise from the cycle followed test by test (with
        tests that can miss a failure, over where each cycle starts between
        the full tests, see ``_spares``).

        Units on the same dates are counted together (see ``_on_dates``):
        between the dates each goes its own way, so in a window of time at a
        known place in the interval what a fleet uses is what one unit does,
        added up. Under block replacement a unit's part of it is counted on a
        grid of the interval, refined and extrapolated: with repairs and
        block replacements in no time each interval starts with a new unit;
        with some that take time a unit down at a block time is not replaced
        there, and its place is followed from one interval to the next until
        each is as the one before. A unit dead on arrival fails as it is put
        in, a demand of its own (#322).

        A part's components draw on one shelf, which needs fewer
        spares than a shelf each: its spares on order are the sum of its
        components' independent ones, and a demand comes from component
        ``i`` with the share ``rate_i / sum(rates)`` of their long-run
        replacement rates, finding ``i``'s as its own demands do and the
        others' as at a random time (see the spares
        [guide](../guide/spares.md#one-shelf-for-interchangeable-parts)).

        **Emergency orders.** With an ``emergency_time``, a demand that
        would wait longer than that for a spare (none is on the shelf, and
        none on order is due so soon) places an emergency order in place
        of its ordinary one, and has its spare that much later. The result
        gives the chance that an order is an emergency, how many to expect
        per unit of time and what they cost (``emergency_probability``,
        ``emergency_rate``, ``emergency_cost_rate``; at another stock,
        ``emergency_rate_for``). In the long run that is exact, and for
        units with one constant failure rate, replaced in no time and on
        no schedule; for others, ``method="simulate"`` runs the shelf (see
        the [guide](../guide/spares.md#emergency-orders)).

        Parameters
        ----------
        lead_time : float
            The time a spare takes to arrive once ordered.
        fill_rate : float, optional
            The fraction of demands to meet from the shelf, in ``(0, 1)``.
        stockout_probability : float, optional
            The most fraction of time to be out of stock, in ``(0, 1)``.
            At least one of the two targets must be given; the stock meets
            both.
        nodes : Collection[Hashable], optional
            The components, by default every component (none when
            ``parts`` are given), a nested RBD's each as ``(node,
            component)``, as for ``spares_demand`` (simulated, each on a
            shelf of its own in the sub-system's loop).
        fleet : int, optional
            How many systems share the stock, by default 1. Simulated,
            the fleet's systems draw on one shelf, run as one diagram of
            their components (refused where crews, groups, shutdowns or
            sub-systems would couple them).
        parts : dict, optional
            ``{part: [nodes]}``: the components that draw on one shelf, as
            for ``spares_demand``.
        method : str, optional
            ``"exact"`` (the default: the long run, worked out) or
            ``"simulate"`` (over ``horizon`` from new, the shelf in the
            runs).
        horizon : float, optional
            With ``method="simulate"``, the window the shelf must get
            through, from new with a full shelf (required).
        no_stockout : float, optional
            With ``method="simulate"``, the chance to reach of no repair
            waiting for a spare over the horizon, in ``(0, 1)``.
        repairs : bool, optional
            With ``method="simulate"``, whether a failure repaired
            imperfectly takes a spare too; by default False (only
            replacements do).
        emergency_time : float, optional
            The time an emergency order takes to arrive, less than the
            lead time: a demand that would wait longer places one. By
            default none is ever placed.
        emergency_cost : float, optional
            What each emergency order costs, for its cost in the result.
        confidence : float, optional
            With ``method="simulate"``, the level of the lower bound on
            the chance of no stock-out, by default 0.95.
        mc_samples : int, optional
            With ``method="simulate"``, the runs at each stock, by default
            10,000; in the long run, those of a stock it simulates (see
            above), by default 200.
        seed : int, optional
            With ``method="simulate"``, seeds the runs (the same for every
            stock); by default one is drawn and kept in the result. In the
            long run, a stock it simulates is seeded by 1 by default, so
            that it is the same at every call.

        Returns
        -------
        dict[Hashable, SparesStock] or dict[Hashable, SimulatedSparesStock]
            Per component, and per part, the stock and what it achieves:
            with the distributions behind them, or (simulated) the values
            at every stock tried.

        Raises
        ------
        ValueError
            If ``lead_time`` is negative or not finite, neither target is
            given or one is not in ``(0, 1)``, ``fleet`` is not a whole
            number of at least 1, ``nodes`` or a part names a node that is
            not a component, or a nested RBD, or ``parts`` is not as for
            ``spares_demand``.
        NotImplementedError
            For a part with two members in one common-cause group, or two
            under block replacement on different intervals, a component
            with hidden failures whose tests can last
            as long as their interval, a standby group or a life that may
            never end, or while a component can wait for a repair crew, or
            if more than 2,000 replacements are likely in a lead time. With
            an ``emergency_time``, for units without one constant failure
            rate or whose replacement takes time: ``method="simulate"``
            runs their shelf.

        References
        ----------
        K. Moinzadeh and C. P. Schmidt, "An (S-1, S) inventory system with
        emergency orders", *Operations Research* 39(2), 1991, 308-321.

        Examples
        --------
        A pump with a constant failure rate of 0.01 an hour, replaced in no
        time, and 300 hours to get a spare: were the demand to go on, 3
        would be on order on average; a pump waiting for a spare makes
        none, and 7 on the shelf meet 97.8% of demands.

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([0.01]),
        ...             "repairability": "instant",
        ...         }
        ...     },
        ... )
        >>> stock = rbd.spares_stock(300.0, fill_rate=0.95)["pump"]
        >>> stock.stock
        7
        >>> round(stock.fill_rate, 4)
        0.9781
        """
        one_of("method", method, ("exact", "simulate"))
        if method == "simulate":
            return _spares.spares_stock_simulated(
                self,
                lead_time,
                horizon=horizon,
                fill_rate=fill_rate,
                stockout_probability=stockout_probability,
                no_stockout=no_stockout,
                nodes=nodes,
                fleet=fleet,
                parts=parts,
                repairs=repairs,
                mc_samples=mc_samples,
                seed=seed,
                confidence=confidence,
                emergency_time=emergency_time,
                emergency_cost=emergency_cost,
            )
        _spares.require_exact_stock(
            horizon, no_stockout, repairs, mc_samples, seed
        )
        _shutdowns.refuse(self, "spares_stock")
        return _spares.spares_stock(
            self,
            lead_time=lead_time,
            fill_rate=fill_rate,
            stockout_probability=stockout_probability,
            nodes=nodes,
            fleet=fleet,
            parts=parts,
            mc_samples=mc_samples,
            seed=seed,
            emergency_time=emergency_time,
            emergency_cost=emergency_cost,
        )

    def spares_front(
        self,
        bases: Mapping[Hashable, int],
        parts: Mapping[Hashable, Mapping[str, Any]],
        *,
        budget: Optional[float] = None,
        target_availability: Optional[float] = None,
        method: str = "vari-metric",
        objective: str = "auto",
        cannibalise: bool = False,
        pools: Optional[Sequence[Sequence[Hashable]]] = None,
        waiting_demand: str = "full",
    ) -> List[SparesAllocation]:
        """The spend on repairable spares against a fleet's availability,
        over two echelons: the bases the systems run from, and a depot
        behind them.

        A failed part is swapped for one from its base's shelf, and is
        repaired at the base (with probability ``base_repair_fraction``)
        or sent to the depot, the base ordering one from the depot at
        once. Every shelf is replenished one for one. A system with no
        part to fit waits for one: a backorder. The stocks are those of
        Sherbrooke's METRIC and VARI-METRIC (see the
        [spares guide](../guide/spares.md#bases-and-a-depot)), chosen by
        marginal analysis. A base's availability is the diagram's, each
        place of a part empty with the chance its backorders give: a
        part with a stand-in need not ground a system. A part's places
        that stand in for each other are taken together, the base's
        backorders being holes in places drawn evenly, so a pair is
        missing both more often than two places on their own would be.
        The demand is taken as going on while a system waits, unless
        ``waiting_demand`` says otherwise.

        Parameters
        ----------
        bases : dict
            How many systems each base runs, ``{base: systems}``.
        parts : dict
            Each part's spec, ``{part: {...}}``, with:

            - ``"price"``: what one spare costs (required).
            - ``"base_repair_fraction"``: the chance a failure is
              repaired at the base (by default 1: no depot).
            - ``"base_repair_time"``, ``"depot_repair_time"``: the mean
              time a repair takes at each, in the models' unit.
            - ``"ship_time"``: the mean time from a base's order to the
              part's arrival, once the depot has one to send.
            - ``"nodes"``: the diagram's components the part is (by
              default the component of its name); a sub-system's are
              each ``(node, component)``.
            - ``"demand_rate"``: failures per system per unit time. By
              default the long-run replacement rates of the part's
              nodes (as ``spares_stock`` counts them). A part with a
              ``"demand_rate"`` that is no component of the diagram is
              needed by every system.
            - ``"demand_factor"``: how many times that demand the systems
              ask for (by default 1), as where a base works its own harder.
            - ``"quantity"``: how many a system has (by default the
              number of its nodes).
            - ``"emergency_time"`` and ``"emergency_cost"``: with them, a
              base with none on its shelf is sent one from outside, in
              that mean time and at that cost (by default 0), in place of
              its ordinary order. ``"depot_emergency_time"`` and
              ``"depot_emergency_cost"``: the depot sends it by a faster
              way when it has one (see the
              [guide](../guide/spares.md#emergency-orders-over-echelons)).
            - ``"transfer_time"`` and ``"transfer_cost"``: with ``pools``,
              the mean time a spare takes from one base of a pool to
              another, and what each costs to send (by default 0). A part
              without them is not sent between bases.
            - ``"modules"``: the parts inside it, ``{module: {...}}``, one
              of which a repair of it may change. Each has a ``"price"``,
              the ``"share"`` of the part's repairs that change it (at
              most 1 over them all), and its own
              ``"base_repair_fraction"``, ``"base_repair_time"``,
              ``"depot_repair_time"`` and ``"ship_time"``. The modules
              are stocked too, each as ``(part, module)`` in the results,
              and the part's own repair times are then the work alone,
              without the wait for a module (see the
              [guide](../guide/spares.md#parts-within-parts)).

            ``"demand_rate"``, ``"demand_factor"``,
            ``"base_repair_fraction"``, ``"base_repair_time"`` and
            ``"ship_time"`` each take one number, or a base's own as
            ``{base: value}`` naming every base.
        budget : float, optional
            The most to spend: the front stops before the first point
            past it.
        target_availability : float, optional
            The front stops at the first point that reaches it. One of
            ``budget`` and ``target_availability`` is needed.
        method : str, optional
            ``"vari-metric"`` (the default: a base's pipeline with its
            variance, a negative binomial) or ``"metric"`` (a Poisson
            pipeline, the textbook's first model, which understates the
            backorders).
        objective : str, optional
            What a step of the front removes per unit of spend.
            ``"backorders"``: the bases' expected backorders, so that
            each point has the fewest of any stock at its spend or
            less (with ``"modules"`` or a ``waiting_demand``, the
            fewest found: see the guide).
            ``"availability"``: the fleet availability lost to
            holes, each step the best from the stock reached (with one
            part, the most available stock at its spend or less; with
            several it is not guaranteed to be). ``"auto"`` (the
            default) is ``"backorders"`` where every part is needed (a
            series system) and ``"availability"`` otherwise, where a
            backorder of a part with a stand-in costs less than one
            that grounds a system, and with ``cannibalise=True``.
            ``"log-availability"``: the logarithm of the bases'
            availabilities, by their systems, for a system that needs every
            part. With one base each point is then sure to be the most
            available stock at its spend or less; with several it is their
            product that is (see the
            [guide](../guide/spares.md#bases-and-a-depot)).
        cannibalise : bool, optional
            Whether a base takes parts from its systems that are down to
            fill the holes of others, so that they are gathered into as
            few of them as can be: ``availability`` is then that, and
            ``availability_in_place`` what leaving each hole where it
            opened would give. By default False (see the
            [guide](../guide/spares.md#parts-taken-from-systems-already-down)).
        pools : list of lists, optional
            The groups of bases that send each other spares, such as
            ``[["north", "south"]]``, of the parts with a
            ``"transfer_time"``. A base with none on its shelf is sent one
            by the next base of its pool that has one, asked in turn from
            the one after it; with none on any of them, the next to come
            back to the pool goes to its system that has waited longest
            (or an emergency order is placed). A base in no pool is on its
            own (see the
            [guide](../guide/spares.md#spares-sent-from-base-to-base)).
        waiting_demand : str, optional
            What a system goes on asking for while it waits for a part.
            ``"full"`` (the default): every part, as METRIC takes it.
            ``"part"``: every part but those it waits for, so that a base
            asks for less as it waits for more. ``"system"``: nothing, as a
            system that needs every part is down and fails no more. Not with
            ``"modules"``, emergency orders, ``pools`` or ``cannibalise``
            (see the
            [guide](../guide/spares.md#demand-while-systems-wait)).

        Returns
        -------
        list of SparesAllocation
            The front's points by increasing spend, from nothing held:
            each with every site's stock of every part, the expected
            backorders and the availability.

        Raises
        ------
        ValueError
            On invalid input.
        NotImplementedError
            If the diagram is too meshed to work
            out and not a series system, or a part's demand cannot be
            taken from its components (as ``spares_stock`` refuses
            them): give its ``"demand_rate"``. For a part with
            ``"modules"`` and emergency orders or a ``"transfer_time"``.
            For what ``waiting_demand`` does not take, and where
            ``objective="log-availability"`` would not be sure.
            With ``cannibalise=True``,
            for a system that can run on more of one part and fewer of
            another, or fewer and more.

        References
        ----------
        C. C. Sherbrooke, *Optimal Inventory Modeling of Systems:
        Multi-Echelon Techniques*, 2nd ed., Kluwer, 2004, ch. 2, 3 and 5.

        J. A. Muckstadt, "A model for a multi-item, multi-echelon,
        multi-indenture inventory system", *Management Science* 20(4),
        1973, 472-481.

        E. Özkan, G. J. van Houtum and Y. Serin, "A new approximate
        evaluation method for two-echelon inventory systems with emergency
        shipments", *Annals of Operations Research* 224, 2015, 147-169.

        S. Axsäter, "Modelling emergency lateral transshipments in
        inventory systems", *Management Science* 36(11), 1990, 1329-1338,
        as adapted in A. A. Kranenburg, *Spare Parts Inventory Control
        under System Availability Constraints*, PhD thesis, Eindhoven
        University of Technology, 2006, ch. 6 (how often each base of a
        pool has a spare of its own).

        C. C. Sherbrooke, "Multiechelon inventory systems with lateral
        supply", *Naval Research Logistics* 39(1), 1992, 29-40.

        Examples
        --------
        Two bases of 12 and 8 systems; a pump that fails every 2,000
        hours, 30% of them repaired at the base in 48 hours and the rest
        at the depot in 600, an order taking 72 hours to arrive:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([5e-4]),
        ...             "repairability": "instant",
        ...         }
        ...     },
        ... )
        >>> pump = {"price": 12000.0, "base_repair_fraction": 0.3,
        ...         "base_repair_time": 48.0, "depot_repair_time": 600.0,
        ...         "ship_time": 72.0}
        >>> front = rbd.spares_front(
        ...     {"north": 12, "south": 8}, {"pump": pump}, budget=60000.0)
        >>> for point in front:
        ...     print(point.spend, point.depot_stock["pump"],
        ...           point.base_stock["north"]["pump"],
        ...           point.base_stock["south"]["pump"],
        ...           round(point.backorders, 4), round(point.availability, 4))
        0.0 0 0 0 4.848 0.7576
        12000.0 1 0 0 3.863 0.8069
        24000.0 2 0 0 2.941 0.853
        36000.0 3 0 0 2.1512 0.8924
        48000.0 3 1 0 1.4859 0.9257
        60000.0 3 1 1 0.9502 0.9525
        """
        _shutdowns.refuse(self, "spares_front")
        return _echelons.spares_front(
            self,
            bases,
            parts,
            budget=budget,
            target_availability=target_availability,
            method=method,
            objective=objective,
            cannibalise=cannibalise,
            pools=pools,
            waiting_demand=waiting_demand,
        )

    def spares_allocation(
        self,
        bases: Mapping[Hashable, int],
        parts: Mapping[Hashable, Mapping[str, Any]],
        *,
        target_availability: Optional[float] = None,
        budget: Optional[float] = None,
        depot_stock: Optional[Mapping[Hashable, int]] = None,
        base_stock: Optional[Mapping[Hashable, Mapping[Hashable, int]]] = None,
        method: str = "vari-metric",
        objective: str = "auto",
        cannibalise: bool = False,
        pools: Optional[Sequence[Sequence[Hashable]]] = None,
        waiting_demand: str = "full",
    ) -> SparesAllocation:
        """The stock of repairable spares at each base and the depot for
        a fleet availability target at the least spend, or for a budget: a
        point of
        [`spares_front`][repyability.RepairableRBD.spares_front], and with
        what a budget then leaves, the best steps it still pays for. Or,
        for a stock already held (``depot_stock`` and ``base_stock``),
        what it gives.

        Parameters
        ----------
        bases : dict
            How many systems each base runs, as for ``spares_front``.
        parts : dict
            Each part's spec, as for ``spares_front``.
        target_availability : float, optional
            The fleet availability to reach: the cheapest point of the
            front that does is returned.
        budget : float, optional
            The most to spend. The front's last point within it may leave
            some: that is spent on the steps that gain the most of those it
            pays for, until none gains anything. With one part that is the
            best stock within the budget; with several it is not guaranteed
            to be (see the
            [guide](../guide/spares.md#bases-and-a-depot)). With a target
            too, the target must be reached within it.
        depot_stock : dict, optional
            The depot's stock of each part, ``{part: spares}``, to be
            valued rather than chosen (a part left out: none; a module is
            ``(part, module)``). It and ``base_stock`` are a result's own
            fields, so that one fleet's stock can be valued for another.
        base_stock : dict, optional
            Each base's, ``{base: {part: spares}}``.
        method : str, optional
            ``"vari-metric"`` (the default) or ``"metric"``, as for
            ``spares_front``.
        objective : str, optional
            ``"auto"`` (the default), ``"backorders"``,
            ``"availability"`` or ``"log-availability"``: what the front
            removes per unit of spend, as for ``spares_front``.
        cannibalise : bool, optional
            Whether a base's holes are gathered into as few of its
            systems as can be, by taking parts from those already down,
            as for ``spares_front``; the target is then for the
            availability that gives. By default False.
        pools : list of lists, optional
            The groups of bases that send each other spares, as for
            ``spares_front``.
        waiting_demand : str, optional
            ``"full"`` (the default), ``"part"`` or ``"system"``: what a
            system goes on asking for while it waits, as for
            ``spares_front``.

        Returns
        -------
        SparesAllocation
            Every site's stock of every part, with its spend, expected
            backorders and availability (its ``objective`` is ``"given"``
            for a stock given).

        Raises
        ------
        ValueError
            On invalid input, if no stock found within the budget
            reaches the target, or for a stock given with a target or a
            budget.
        NotImplementedError
            As for ``spares_front``.

        Examples
        --------
        The pumps of ``spares_front``'s example, for 95% of the fleet
        not waiting for one:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([5e-4]),
        ...             "repairability": "instant",
        ...         }
        ...     },
        ... )
        >>> pump = {"price": 12000.0, "base_repair_fraction": 0.3,
        ...         "base_repair_time": 48.0, "depot_repair_time": 600.0,
        ...         "ship_time": 72.0}
        >>> held = rbd.spares_allocation(
        ...     {"north": 12, "south": 8}, {"pump": pump},
        ...     target_availability=0.95)
        >>> held.spend, held.depot_stock, held.base_stock
        (60000.0, {'pump': 3}, {'north': {'pump': 1}, 'south': {'pump': 1}})
        >>> round(held.availability, 4)
        0.9525

        All five at the bases instead, three and two:

        >>> ours = rbd.spares_allocation(
        ...     {"north": 12, "south": 8}, {"pump": pump},
        ...     base_stock={"north": {"pump": 3}, "south": {"pump": 2}})
        >>> ours.spend, round(ours.availability, 4)
        (60000.0, 0.9437)
        """
        _shutdowns.refuse(self, "spares_allocation")
        return _echelons.spares_allocation(
            self,
            bases,
            parts,
            budget=budget,
            target_availability=target_availability,
            method=method,
            objective=objective,
            depot_stock=depot_stock,
            base_stock=base_stock,
            cannibalise=cannibalise,
            pools=pools,
            waiting_demand=waiting_demand,
        )

    def repair_levels(
        self,
        bases: Mapping[Hashable, int],
        parts: Mapping[Hashable, Mapping[str, Any]],
        horizon: float,
        *,
        equipment: Optional[Mapping[Hashable, Mapping[str, float]]] = None,
        discount_rate: float = 0.0,
        method: str = "vari-metric",
    ) -> RepairLevels:
        """Whether each part of a fleet is best repaired at the base,
        repaired at the depot or thrown away.

        A repair-level analysis (*level of repair analysis*, LORA).
        Repairing a part at the bases saves its trips to the depot and
        the spares that cover them, and takes equipment at every base; one
        set does at the depot; a part thrown away needs none, and a new one
        each time. Parts share equipment, so their levels are chosen
        together: the cheapest choice of all of them is found, and what the
        fleet would cost with each part at each of its other levels.

        A level costs its equipment (one piece for each site where the work
        is done, whatever number of parts it is for), the work, the
        transport, the new parts bought, the spares, and the systems that
        wait for a part. A spare is held where it saves more waiting than
        it costs, by the backorders of
        [`spares_front`][repyability.RepairableRBD.spares_front], so a part
        that is away for longer has more. The equipment and the spares are
        bought at the start; the rest is a steady rate over the
        ``horizon``.

        Each part has one level for the whole fleet, and each module in it:
        where the part is repaired or beyond, and thrown away with it.

        Parameters
        ----------
        bases : dict
            How many systems each base runs, ``{base: systems}``, each
            system this diagram.
        parts : dict
            Each part's spec, as for ``spares_front`` (its ``"price"``,
            ``"nodes"`` or ``"demand_rate"``, ``"quantity"``,
            ``"base_repair_fraction"``, ``"ship_time"``, ``"modules"``),
            with the time of each level it can be at and what one costs
            there. A level whose time is left out is not weighed.

            - At the base: ``"base_repair_time"`` and
              ``"base_repair_cost"``. With a ``"base_repair_fraction"``
              below 1, the rest go on to the depot.
            - At the depot: ``"depot_repair_time"`` and
              ``"depot_repair_cost"``.
            - Thrown away: ``"lead_time"``, how long the depot waits for a
              new one (at the part's ``"price"``), and ``"discard_cost"``
              (by default 0).
            - ``"ship_cost"`` (by default 0) is one trip between a base
              and the depot: a part repaired at the depot takes two, a new
              one sent out one.
            - ``"base_needs"``, ``"depot_needs"`` and ``"discard_needs"``
              are lists of the ``equipment`` it takes to repair one at a
              base, at the depot, and to throw one away.

            A module's spec (``"modules"``) takes the same. The base's
            costs and times may be given by base, ``{base: value}``.
        horizon : float
            How long the fleet is kept, in the time unit of the component
            models.
        equipment : dict, optional
            What one of each piece costs: its ``"price"`` to buy and its
            ``"cost_rate"`` to keep, per unit of time, ``{name: {"price":
            ..., "cost_rate": ...}}``.
        discount_rate : float, optional
            The continuous discount rate per unit time, by default 0, as
            for [`total_cost`][repyability.RepairableRBD.total_cost].
        method : str, optional
            ``"vari-metric"`` (the default) or ``"metric"``, as for
            ``spares_front``.

        Returns
        -------
        RepairLevels
            The ``levels``, their ``total_cost``, the ``alternatives`` of
            each part, and the costs, the equipment and the spares they
            come to (see [`RepairLevels`][repyability.RepairLevels]).

        Raises
        ------
        ValueError
            On invalid input: a part with no level open to it, a repair
            with no cost, equipment that is not priced.
        NotImplementedError
            For a part with emergency orders or transfers; for a diagram
            with a ``downtime_cost_rate`` that can do without some of its
            parts, as what one waited for costs would then depend on the
            others (give the components a ``"downtime_cost"`` instead); as
            for ``spares_front``; and for a search too large to finish.

        Notes
        -----
        A part waited for costs the diagram's ``downtime_cost_rate`` and
        its component's own ``"downtime_cost"`` per unit of time, so a
        system that waits for two parts at once is counted twice. With
        neither price no spares are held, and the levels are weighed on
        the other costs alone.

        The choice of levels is exact given what each costs. The
        backorders are an approximation (METRIC's, see ``spares_front``),
        and the spares are those that cost the least by it with the waiting
        they leave, a part's modules weighed with it: a search that ends
        only once no other stock can cost less. A part is costed at every
        way its level and its modules' go together: 6 with one module, 14
        with two and 36 with three.

        References
        ----------
        R. J. I. Basten, J. M. J. Schutten and M. C. van der Heijden, "An
        efficient model formulation for level of repair analysis", *Annals
        of Operations Research* 172, 2009, 119-142 (the choice of levels
        with equipment that parts share).

        Examples
        --------
        Pumps that the bases or the depot can repair on a test bench, for
        ten years of 8,760 hours:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([5e-4]),
        ...             "repairability": "instant",
        ...         }
        ...     },
        ...     downtime_cost_rate=200.0,
        ... )
        >>> pump = {"price": 12000.0, "ship_time": 72.0, "ship_cost": 150.0,
        ...         "base_repair_time": 48.0, "base_repair_cost": 900.0,
        ...         "base_needs": ["bench"],
        ...         "depot_repair_time": 600.0, "depot_repair_cost": 700.0,
        ...         "depot_needs": ["bench"], "lead_time": 1000.0}
        >>> found = rbd.repair_levels(
        ...     {"north": 12, "south": 8}, {"pump": pump}, 87600.0,
        ...     equipment={"bench": {"price": 150000.0}})
        >>> found.levels, round(found.total_cost)
        ({'pump': 'base'}, 1165517)
        >>> {level: round(cost)
        ...  for level, cost in found.alternatives["pump"].items()}
        {'base': 1165517, 'depot': 1251012, 'discard': 10937384}
        >>> found.base_equipment, found.stock.base_stock["north"]
        ({'north': ['bench'], 'south': ['bench']}, {'pump': 3})
        """
        _shutdowns.refuse(self, "repair_levels")
        return _repair_levels.repair_levels(
            self,
            bases,
            parts,
            horizon,
            equipment=equipment,
            discount_rate=discount_rate,
            method=method,
        )

    def allocate_redundancy(
        self,
        horizon: float,
        *,
        nodes: Optional[Collection[Hashable]] = None,
        trains: Optional[Mapping] = None,
        min_availability: Optional[float] = None,
        max_units: Union[int, Dict[Hashable, int], None] = None,
        method: str = "exact",
        discount_rate: float = 0.0,
        objective: str = "cost",
        value_rate: float = 0.0,
    ) -> TotalCostAllocation:
        """Choose the redundancy with the lowest total cost of ownership.

        This is an expected-value search. To be fairly sure of the
        downtime instead (the least spend that keeps a bad year's downtime
        under a limit, at a value-at-risk or expected-shortfall level), use
        [`least_spend_for_downtime`][repyability.RepairableRBD.least_spend_for_downtime].

        How many identical copies of each node to fit in active parallel
        (or of each train of nodes to add alongside it, see ``trains``) so
        that owning the system for ``horizon`` costs least: each copy costs
        its ``"acquisition_cost"`` to buy and its running costs (repairs,
        replacements, preventive maintenance, inspections, its own downtime
        cost) to keep, and together the copies save the cost of the system
        being down (``downtime_cost_rate``). That is ``total_cost`` for the
        system with the copies drawn out:

        ```text
        total = sum_i n_i * (a_i + horizon * r_i)
                + horizon * downtime_cost_rate * (1 - A_sys)
                + the cost of the nodes not considered
        ```

        with ``n_i`` copies of node ``i``, each bought for ``a_i`` and
        running at ``r_i`` per unit time, and ``A_sys`` the system's
        long-run availability. With a ``discount_rate`` ``r`` it is the
        present value, as ``total_cost`` gives it: the copies are bought at
        the start and the running costs discounted, ``horizon`` counting as
        ``(1 - exp(-r * horizon)) / r``. The copies fail and are repaired
        independently, so ``n`` copies of a node of long-run availability
        ``A`` are all down a fraction ``(1 - A) ** n`` of the time, and each
        design is scored exactly, with no simulation. (Copies of a
        component with hidden failures are inspected together, and are
        scored over the inspection period, as ``mean_availability`` does.)

        More copies cost more and save less and less downtime, so the total
        is not monotone in them. ``method="exact"`` finds a proven optimum
        from the greedy solution: a design no worse than that spends no more
        on copies than its total, which caps every node's copies, and
        (without ``min_availability``) no node takes a copy that could not
        pay for itself, since the ``k + 1``-th copy of a node of
        unavailability ``U`` can save at most ``horizon *
        downtime_cost_rate * U ** k * (1 - U)``. When every node considered
        is in series with the rest of the system (it lies on every path)
        and has no hidden failures, the system's availability is theirs
        times the rest's, and a dynamic program over the nodes finds the
        optimum however many there are; otherwise a branch and bound over
        the designs does, which suits a handful of nodes.
        ``method="greedy"`` adds or removes one copy at a time while that
        lowers the total: fast, but not guaranteed optimal.

        Redundancy is a capital decision: the copies are bought now, and
        what they save comes later. ``objective="npv"`` chooses the design
        with the highest net present value over the horizon, the value
        the system earns while it works (``value_rate`` per unit time)
        less its total cost, each at ``discount_rate``; the result gives
        the ``npv``, its split into ``value``, ``acquisition_cost`` and
        ``running_cost``, and the ``eac``, the same as a steady cost per
        unit time. ``objective="eac"`` chooses by that, which over one
        horizon is the same design. A value earned while the system works
        is a cost of its downtime, so the search is the total cost's
        with an hour down costing ``downtime_cost_rate + value_rate``,
        and with no value the design is the total cost's. The running
        costs, the downtime and the value are the long-run rates over
        the horizon's present value, as ``total_cost`` counts them,
        which the result's ``basis`` says: a system new at the start is
        up a little more often at first.

        Parameters
        ----------
        horizon : float
            How long the system is owned, in the time unit of the component
            models: finite and non-negative.
        nodes : Collection[Hashable], optional
            The components that may be given copies, by default every one
            with an ``"acquisition_cost"``. The others stay as they are, and
            their costs are counted once. Nested ``RepairableRBD`` nodes
            cannot be given copies. Given ``trains``, by default none.
            A node's copies stand in for it: beside a node that feeds a
            vote, they share its one vote, up while any of them is.
        trains : dict, optional
            Trains of components that may be given copies, ``{name:
            [nodes]}``: each a chain in series, its first node fed by any
            nodes, each of the others by the one before it alone, and its
            last feeding one node alone (a pump train of seal, bearing and
            motor, into a vote). A copy of a train is another path
            alongside it, fed as its first node is and feeding the node its
            last feeds, which keeps its ``k``: copies of a train of a
            2-out-of-3 vote make it 2-out-of-4, where copies of its nodes,
            each in parallel with its own, would not. Copies of trains that
            adjoin feed each other's as the trains do. Name one of identical
            trains, as its copies stand in for any of them. A copy costs its
            nodes' acquisition and running costs, and ``units`` counts a
            train and its copies under its name, which is not a node's. A
            node is in one train at most, and not in ``nodes`` as well.
        min_availability : float, optional
            Only consider designs whose long-run availability is at least
            this, in (0, 1), by default no limit.
        max_units : int or dict, optional
            The most copies (at least 1) of every node or train considered
            (an int) or of particular ones (a dict; those it leaves out are
            unlimited), by default unlimited. A node or train whose copies
            cost nothing over the horizon needs one.
        method : str, optional
            ``"exact"`` (the default) or ``"greedy"``. The exact search
            gives up with an explanatory error after examining 500,000
            designs (the dynamic program, after holding 2,000,000 partial
            ones).
        discount_rate : float, optional
            The continuous discount rate per unit time of the component
            models, by default 0 (undiscounted), as for ``total_cost``: the
            design with the lowest present value is chosen.
        objective : str, optional
            What the design is chosen by: ``"cost"`` (the default), the
            lowest total cost; ``"npv"``, the highest net present value;
            or ``"eac"``, the lowest equivalent annual cost less the
            value earned.
        value_rate : float, optional
            The value earned per unit time while the system works, for
            ``"npv"`` and ``"eac"``, by default 0.

        Returns
        -------
        TotalCostAllocation
            The chosen ``units`` per node and train, with the design's
            ``total_cost``, ``acquisition_cost``, ``cost_rate`` and
            ``availability``, and for ``"npv"`` and ``"eac"`` its
            ``npv``, ``eac``, ``value`` and ``running_cost`` (see
            [`TotalCostAllocation`][repyability.TotalCostAllocation]).

        Raises
        ------
        ValueError
            If ``horizon``, ``nodes``, ``trains``, ``min_availability``,
            ``max_units``, ``method``, ``discount_rate``, ``objective``
            or ``value_rate`` is invalid (a ``value_rate`` needs
            ``"npv"`` or ``"eac"``); if
            no component has an acquisition cost and neither ``nodes`` nor
            ``trains`` is given;
            if a node's or train's copies cost nothing and are not capped;
            if ``min_availability`` cannot be reached; or if the exact search
            examines more than 500,000 designs.
        NotImplementedError
            If a component is under block replacement with models its exact
            values do not cover (see ``node_availability``), or has hidden
            failures its numerical values do not cover (see
            ``mean_availability``): its long-run values are not known. Or,
            where a component or a copy can wait for a repair crew (see
            ``repair_crews``; with as many crews as components, keep
            ``max_units`` to as many copies as have a crew, and none
            does): if the crews' Markov chain does not cover
            the diagram, it has common-cause groups, maintenance groups
            or shutdowns, ``trains`` are given, or the search needs a
            design whose chain has too many states. Or if a common-cause
            group's chain does not cover it (see ``ccf_groups``), a member
            given copies is in an ``MGL`` or ``AlphaFactor`` group (its
            parameters are for its group's size), or a train holds a
            member.

        Examples
        --------
        A pump that fails on average every 1000 hours and takes 10 to
        repair, bought for 20,000 and repaired for 500, when an hour without
        pumping costs 100. Over ten years (87,600 hours) a second pump pays
        for itself; a third would not:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([1e-3]),
        ...             "repairability": surv.Exponential.from_params([0.1]),
        ...             "repair_cost": 500.0,
        ...             "acquisition_cost": 20000.0,
        ...         }
        ...     },
        ...     downtime_cost_rate=100.0,
        ... )
        >>> round(rbd.total_cost(87600.0))  # one pump
        150099
        >>> best = rbd.allocate_redundancy(87600.0)
        >>> best.units, round(best.total_cost)
        ({'pump': 2}, 127591)

        Over one year the second pump does not pay for itself:

        >>> rbd.allocate_redundancy(8760.0).units
        {'pump': 1}

        At 30% a year the second pump does not pay on the lost production
        alone, but it does if each hour of pumping also earns 400:

        >>> import math
        >>> rate = math.log(1.30) / 8760
        >>> rbd.allocate_redundancy(87600.0, discount_rate=rate).units
        {'pump': 1}
        >>> best = rbd.allocate_redundancy(
        ...     87600.0, objective="npv", discount_rate=rate, value_rate=400.0
        ... )
        >>> best.units, round(best.npv), round(best.eac, 2)
        ({'pump': 2}, 12314518, -397.67)
        >>> round(best.value), round(best.acquisition_cost)
        (12385481, 40000)
        >>> round(best.running_cost)
        30964

        A station needing two of three pump trains, each a pump and its
        motor, when an hour without pumping costs 2,000: is a fourth train
        worth it? Name one train, and its copies join the vote:

        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([1e-3]),
        ...     "repairability": surv.Exponential.from_params([0.1]),
        ...     "repair_cost": 500.0,
        ...     "acquisition_cost": 20000.0,
        ... }
        >>> motor = {
        ...     "reliability": surv.Exponential.from_params([2e-4]),
        ...     "repairability": surv.Exponential.from_params([0.05]),
        ...     "acquisition_cost": 10000.0,
        ... }
        >>> trains = (1, 2, 3)
        >>> station = RepairableRBD(
        ...     [("s", f"pump {i}") for i in trains]
        ...     + [(f"pump {i}", f"motor {i}") for i in trains]
        ...     + [(f"motor {i}", "t") for i in trains],
        ...     {
        ...         **{f"pump {i}": pump for i in trains},
        ...         **{f"motor {i}": motor for i in trains},
        ...     },
        ...     k={"t": 2},
        ...     downtime_cost_rate=2000.0,
        ... )
        >>> round(station.total_cost(87600.0))  # three trains
        319927
        >>> best = station.allocate_redundancy(
        ...     87600.0, trains={"train 1": ["pump 1", "motor 1"]}
        ... )
        >>> best.units, round(best.total_cost)
        ({'train 1': 2}, 295306)
        """
        _shutdowns.refuse(self, "allocate_redundancy")
        return _repairable_allocation.allocate_redundancy(
            self,
            horizon=horizon,
            nodes=nodes,
            trains=trains,
            min_availability=min_availability,
            max_units=max_units,
            method=method,
            discount_rate=discount_rate,
            objective=objective,
            value_rate=value_rate,
        )

    @_long_run.follows_upgrades
    def availability_allocation(
        self,
        target: float,
        method: str = "cost_based",
        *,
        fixed: Optional[Collection[Hashable]] = None,
        weights: Optional[Dict] = None,
        max_availabilities: Optional[Dict] = None,
        feasibility: Optional[Dict] = None,
    ) -> AvailabilityAllocation:
        """What availability each component needs for the system to meet a
        target, and the MTTF or MTTR that gives it.

        Availability allocation: one of the reliability allocation methods
        (see ``cost_based_allocation``), run on the components' long-run
        availabilities (``node_availability``), with the system scored as
        ``mean_availability`` scores it. A component's availability is
        ``MTTF / (MTTF + MTTR)``, so the availability ``A`` allocated to it
        is met by an MTTF of ``MTTR * A / (1 - A)`` at its current MTTR, or
        by an MTTR of ``MTTF * (1 - A) / A`` at its current MTTF (or by any
        pair in the same ratio): both are reported. To choose the cheapest
        pair instead, use ``mttf_mttr_allocation``.

        Only components with corrective repair alone are allocated an
        availability: those that fail and take time to repair, with no
        ``"preventive"`` or ``"inspection"`` schedule. The others keep
        theirs: components with a schedule (whose intervals
        ``optimal_replacement_intervals`` and
        ``optimal_inspection_intervals`` choose), components repaired
        instantly (never down), nested ``RepairableRBD`` nodes, components
        with units that never fail or repairs that may never end, the
        members of common-cause groups (whose MTTF and MTTR are their
        group's; the system is scored over the groups' joint states), and
        the components in ``fixed``. A held component that is inspected or
        block-replaced is up with a probability that varies over its
        schedule, together with the others on the same calendar; it enters
        with that variation, as it does in ``mean_availability``, so that
        the allocation meets the target exactly.

        Parameters
        ----------
        target : float
            The system's long-run availability to reach, in [0, 1].
        method : str, optional
            How to allocate it, from the current availabilities:
            ``"cost_based"`` (the default) for Mettas's cheapest allocation
            (see ``cost_based_allocation``); ``"improvement"`` to scale
            every unavailability by one factor (``improvement_allocation``);
            ``"minimum_effort"``, for a series system, to raise the least
            available components to one level
            (``minimum_effort_allocation``); or ``"equal"`` to give every
            component allocated an availability the same one.
        fixed : Collection[Hashable], optional
            Components that keep their availability.
        weights : dict, optional
            With ``"improvement"`` only: a weight for each component
            allocated an availability (see ``improvement_allocation``).
        max_availabilities : dict, optional
            With ``"cost_based"`` only: the most a component's availability
            can reach. A component without one can approach 1.
        feasibility : dict, optional
            With ``"cost_based"`` only: a component's feasibility, in
            [0, 1), 0.5 without one: the higher, the easier to improve.

        Returns
        -------
        AvailabilityAllocation
            The ``availability`` of every component; for each one allocated
            an availability, the ``mttf`` that gives it at the current MTTR
            and the ``mttr`` that gives it at the current MTTF; and the
            ``system_availability`` with them. The solver's result is
            stored on the RBD as ``res``, as the method run stores it.

        Raises
        ------
        ValueError
            If ``target`` is not in [0, 1] or cannot be reached (the message
            gives how far the system can go); if ``method`` is unknown, or
            an option is given to a method that does not take it; if
            ``fixed`` or an option names a node that is not a component, or
            an option names a component that keeps its availability; if no
            component can be allocated an availability; if
            or if ``"minimum_effort"`` is asked of a system that is not a
            series.
        KeyError
            If ``weights`` has no entry for a component allocated an
            availability.
        NotImplementedError
            As for ``mean_availability``, or if a component can wait for a
            repair crew (see ``repair_crews``): the allocation assumes
            independent components.

        Examples
        --------
        Two pumps in parallel, each with an MTTF of 10 h and an MTTR of
        1 h, in series with a valve with an MTTF of 50 h and an MTTR of
        2 h, are up 95.4% of the time. For 98%, the cheapest allocation
        asks most of the valve, which every path goes through:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def unit(mttf, mttr):
        ...     return {
        ...         "reliability": surv.Exponential.from_params([1 / mttf]),
        ...         "repairability": surv.Exponential.from_params([1 / mttr]),
        ...     }
        >>> plant = RepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {"p1": unit(10, 1), "p2": unit(10, 1), "v": unit(50, 2)},
        ... )
        >>> round(plant.mean_availability(), 4)
        0.9536
        >>> need = plant.availability_allocation(0.98)
        >>> {node: round(a, 4) for node, a in need.availability.items()}
        {'p1': 0.9318, 'p2': 0.9318, 'v': 0.9846}

        The valve needs an MTTF of 128 h at its 2 h repairs, or repairs of
        0.78 h at its 50 h MTTF:

        >>> round(need.mttf["v"]), round(need.mttr["v"], 2)
        (128, 0.78)
        """
        _shutdowns.refuse(self, "availability_allocation")
        return _repairable_allocation.availability_allocation(
            self,
            target=target,
            method=method,
            fixed=fixed,
            weights=weights,
            max_availabilities=max_availabilities,
            feasibility=feasibility,
        )

    @_long_run.follows_upgrades
    def mttf_mttr_allocation(
        self,
        target: float,
        *,
        levers: str = "both",
        fixed: Optional[Collection[Hashable]] = None,
        max_mttf: Optional[Dict] = None,
        min_mttr: Optional[Dict] = None,
        mttf_feasibility: Optional[Dict] = None,
        mttr_feasibility: Optional[Dict] = None,
    ) -> AvailabilityAllocation:
        """The cheapest MTTFs and MTTRs that meet a system availability
        target.

        A component's availability, ``MTTF / (MTTF + MTTR)``, can be raised
        with a longer MTTF (reliability) or a shorter MTTR
        (maintainability), which cost different amounts. This is Mettas's
        cost-based allocation (see ``cost_based_allocation``) with both
        levers: it finds each component's MTTF and MTTR that meet the target
        at the least total cost, where lowering its failure rate
        ``lambda = 1 / MTTF`` from ``lambda_0`` towards its least,
        ``lambda_min = 1 / max_mttf``, costs

            exp((1 - f) * (lambda_0 - lambda) / (lambda - lambda_min)),

        and cutting its MTTR from ``MTTR_0`` towards its least,
        ``min_mttr``, costs

            exp((1 - f) * (MTTR_0 - MTTR) / (MTTR - min_mttr)),

        each with its own feasibility ``f`` in [0, 1): the lower it is, the
        faster the cost rises. Each cost is 1 while its lever is unused and
        grows without bound towards its limit. Without limits, raising the
        MTTF by a factor ``k`` costs ``exp((1 - f) * (k - 1))``, and so
        does cutting the MTTR by one: the availability depends on the ratio
        of the two alone, so at equal feasibilities both are used alike.
        The cheaper lever is used first, and the dearer one only once the
        cheaper one costs as much at the margin.

        With ``levers="mttr"`` the failure behaviour is held and only the
        repairs are allocated (maintainability allocation): a shorter
        repair is worth most on a component that is often down, so, other
        things equal, the components that fail most often get the shortest
        repairs. With ``levers="mttf"`` only the MTTFs change.

        The components allocated, and those that keep their availability,
        are as for ``availability_allocation``, and the system is scored as
        ``mean_availability`` scores it. It is solved as
        [`cost_based_allocation`][repyability.RBD.cost_based_allocation]
        is, by a search from the point where every lever costs the same to
        where no small change is cheaper, and the design returned meets the
        target. The solver's result is stored on the RBD as ``res``,
        replacing any earlier one; its ``fun`` is the log of the total cost
        of the levers that may change.

        Parameters
        ----------
        target : float
            The system's long-run availability to reach, in [0, 1].
        levers : str, optional
            ``"both"`` (the default), ``"mttr"`` to change only the MTTRs, or
            ``"mttf"`` to change only the MTTFs.
        fixed : Collection[Hashable], optional
            Components that keep their MTTF and MTTR.
        max_mttf : dict, optional
            The most a component's MTTF can reach, at least its current
            MTTF (which holds it). A component without one has no limit.
        min_mttr : dict, optional
            The least a component's MTTR can reach, from 0 (the default for
            a component without one) to its current MTTR (which holds it).
        mttf_feasibility : dict, optional
            The feasibility of raising a component's MTTF, in [0, 1), 0.5
            without one.
        mttr_feasibility : dict, optional
            The feasibility of cutting a component's MTTR, in [0, 1), 0.5
            without one.

        Returns
        -------
        AvailabilityAllocation
            Every component's ``availability``; for each one allocated, its
            ``mttf`` and ``mttr`` in the cheapest design (together); and the
            ``system_availability``. A target the system already meets
            returns the current values.

        Raises
        ------
        ValueError
            If ``target`` is not in [0, 1] or cannot be reached (the message
            gives the most the limits allow: they are only approached, at an
            ever-growing cost); if ``levers`` is unknown; if ``fixed`` or an
            option names a node that is not a component, or an option names
            one that keeps its availability; if a limit is on the wrong side
            of the current value, or a feasibility is outside [0, 1); or if
            no lever can change.
        NotImplementedError
            As for ``mean_availability``, or if a component can wait for a
            repair crew (see ``repair_crews``): the allocation assumes
            independent components.

        Warns
        -----
        UserWarning
            If the search stops before converging; the design returned
            still meets the target, but may not be the cheapest.

        Examples
        --------
        The pumps and valve of ``availability_allocation``, to 98%: at
        equal feasibilities each component's MTTF rises by the factor its
        MTTR falls by, and the valve's the most:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def unit(mttf, mttr):
        ...     return {
        ...         "reliability": surv.Exponential.from_params([1 / mttf]),
        ...         "repairability": surv.Exponential.from_params([1 / mttr]),
        ...     }
        >>> plant = RepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {"p1": unit(10, 1), "p2": unit(10, 1), "v": unit(50, 2)},
        ... )
        >>> design = plant.mttf_mttr_allocation(0.98)
        >>> {node: round(t, 1) for node, t in design.mttf.items()}
        {'p1': 10.6, 'p2': 10.6, 'v': 85.5}
        >>> {node: round(t, 2) for node, t in design.mttr.items()}
        {'p1': 0.94, 'p2': 0.94, 'v': 1.17}
        >>> round(design.system_availability, 4)
        0.98

        Holding the failure behaviour, only the repairs change:

        >>> repairs = plant.mttf_mttr_allocation(0.98, levers="mttr")
        >>> {node: round(t, 2) for node, t in repairs.mttr.items()}
        {'p1': 0.74, 'p2': 0.74, 'v': 0.78}
        """
        _shutdowns.refuse(self, "mttf_mttr_allocation")
        return _repairable_allocation.mttf_mttr_allocation(
            self,
            target=target,
            levers=levers,
            fixed=fixed,
            max_mttf=max_mttf,
            min_mttr=min_mttr,
            mttf_feasibility=mttf_feasibility,
            mttr_feasibility=mttr_feasibility,
        )

    def _allocation_probability(
        self, probabilities: Dict[Any, float]
    ) -> float:
        if "_allocation_calendar" not in self.__dict__:
            return super()._allocation_probability(probabilities)
        return _repairable_allocation._calendar_means(
            self,
            *_repairable_allocation._calendar_arrays(
                self, probabilities, None
            ),
        )[0]

    def _log_odds(
        self, p: Dict[Any, float], q: Dict[Any, float]
    ) -> Tuple[float, Dict[Any, float]]:
        if "_allocation_calendar" not in self.__dict__:
            return super()._log_odds(p, q)
        weights, _, free = self.__dict__["_allocation_calendar"]
        works, fails = _repairable_allocation._calendar_arrays(self, p, q)
        up, down = _repairable_allocation._calendar_means(self, works, fails)
        with np.errstate(divide="ignore"):
            log_odds = float(np.log(up) - np.log(down))
        scale = up * down
        gradient = dict.fromkeys(self.nodes, 0.0)
        if scale:
            ones, zeros = np.ones(len(weights)), np.zeros(len(weights))
            for node in free:
                # The system's availability is linear in the node's, with
                # slope P(down | node down) - P(down | node up).
                if_up = _repairable_allocation._calendar_means(
                    self, {**works, node: ones}, {**fails, node: zeros}
                )[1]
                if_down = _repairable_allocation._calendar_means(
                    self, {**works, node: zeros}, {**fails, node: ones}
                )[1]
                gradient[node] = (if_down - if_up) / scale
        return log_odds, gradient

    def optimal_replacement_intervals(
        self,
        nodes: Optional[Collection[Hashable]] = None,
        *,
        allowed=None,
        min_availability: Optional[float] = None,
        max_cost_rate: Optional[float] = None,
        assume_unlimited_crews: bool = False,
        objective: str = "cost",
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        horizon=None,
        robust=False,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        n_draws: int = 200,
        seed=None,
    ) -> MaintenancePlan:
        """Choose the age-replacement intervals for the system as a whole.

        This is an expected-value search. To be fairly sure of the
        downtime instead (a bad year's downtime under a limit, at a
        value-at-risk or expected-shortfall level, test intervals among
        the levers), use
        [`least_spend_for_downtime`][repyability.RepairableRBD.least_spend_for_downtime].

        ``NonRepairable.find_optimal_replacement`` chooses one unit's
        replacement age on its own. In a system the components should be
        chosen together: a unit whose failure stops the system is worth
        replacing sooner than one with a standby, and replacing a unit takes
        the system down if its replacement takes time and nothing covers
        for it. This chooses the age-replacement interval of each component
        in ``nodes`` for:

        - the lowest long-run cost rate (``expected_cost_rate``), by
          default;
        - the lowest cost rate that keeps the system's long-run availability
          (``mean_availability``) at least ``min_availability``;
        - or the highest availability within a cost rate of
          ``max_cost_rate``.

        The long-run values are exact (see ``expected_cost_rate``), so the
        choice is too, to the precision of the search. The cost rate can
        dip more than once along an interval (a life of two modes, or one
        most of whose units end early), so each component's whole range is
        looked at, from the end of its life down to intervals too short to
        be the best, and never replacing it (an interval of ``inf``)
        compared; a gradient search (SLSQP) goes downhill from every dip,
        then along all the intervals together, until another look along
        each finds nothing better. The cost rate is usually flat near its
        minimum, so intervals some way from the ones found cost almost the
        same.

        Replacements are often made on a calendar (quarterly, yearly): the
        intervals are then chosen from ``allowed``, as
        ``optimal_inspection_intervals`` chooses tests', every combination
        tried when there are at most 2000 of them, which gives the
        optimum, and a local search (one interval changed at a time, from
        several starting points) made otherwise.

        The plan is the best for the long run. A plant starts with every
        unit new, so the units' first replacements fall due together, and
        where they take the system down together (redundant units whose
        replacements take time) its first years cost more than the plan's
        cost rate says: ``expected_cost`` gives the cost from new, and from
        units of other ages (``state``) a staggered start.

        With limited ``repair_crews`` a component can wait for a crew (and
        with their ``crew_delay`` or ``crew_hours`` for its work to start),
        and the exact long-run values do not hold: the choice is refused
        unless ``assume_unlimited_crews``, which chooses the intervals as if
        every repair started at once. Simulate that plan with the crews,
        ``with_intervals(plan).cost()``, to see what the waiting costs.

        At a discount rate, spending later is worth something, so the
        best intervals are a little longer than the cost rate's.
        ``objective="eac"`` chooses them for the lowest equivalent annual
        cost in the long run: the steady cost per unit time worth the
        same, at ``discount_rate``, as running the diagram for ever from
        new, less ``value_rate`` for the time it works. Each component's
        own costs are discounted over its renewal cycle, exactly (Fox,
        1966), as ``NonRepairable.optimal_replacement_policy`` discounts
        one unit's; the cost of the system's downtime and the value it
        earns are taken at its long-run availability, an approximation
        that the plan's ``basis`` states. At a rate of 0 it is the cost
        rate, and the plan the same. ``objective="npv"`` chooses them for
        the highest expected net present value over ``horizon`` from new
        (``expected_npv``), which follows the system's availability over
        time. That takes each plan's curves over the horizon, so it is
        much slower, and a plan's value over a horizon jumps wherever a
        replacement falls just inside or outside it: without ``allowed``
        the search starts from the long run's best plan and looks, one
        interval at a time, between the jumps on either side of it, and
        with ``allowed`` every combination is valued (replacing like units
        at different ages, so that they are not all down together, can be
        worth more from new). The targets are kept either way:
        ``min_availability`` and ``max_cost_rate`` bound the long-run
        values, and the objective is minimised within them.

        The intervals are the best for the models as fitted. With
        ``robust``, the plan also says how robust that choice is to the
        models' uncertainty (its ``robustness``, a ``PlanRobustness``):
        the uncertain models are drawn ``n_draws`` times, as
        ``mean_availability_uncertainty`` draws them, and under each draw
        the choice is scored by the same objective against its
        neighbours (each interval one step either way: the next of
        ``allowed``, or a quarter longer or shorter), every plan under
        the same draws; the share of draws in which it stays the best,
        and the mean of what it loses where it does not (its regret),
        follow. ``robust="reoptimise"`` chooses the intervals again under
        each draw instead, which is slower. The models no draw changes
        are listed in it as held fixed.

        Parameters
        ----------
        nodes : Collection[Hashable], optional
            The components whose intervals to choose, each under age
            replacement (a ``"preventive"`` schedule with ``"policy":
            "age"``; its interval is one of the starting points). By default
            every component under age replacement. The others keep their
            schedules.
        allowed : sequence of float or dict, optional
            The intervals to choose from: one sequence for every node, or a
            dict of a sequence per node; ``inf`` among them is never
            replacing the component. By default None: each interval is
            searched continuously.
        min_availability : float, optional
            The least long-run system availability allowed, in (0, 1).
        max_cost_rate : float, optional
            The highest long-run cost rate allowed: the intervals then give
            the highest availability within it.
        assume_unlimited_crews : bool, optional
            With limited ``repair_crews``, or a ``crew_delay`` or
            ``crew_hours``, choose the intervals as if every repair started
            at once (the plan's cost rate and availability are then those
            without waiting), by default False: refused.
        objective : str, optional
            What the intervals minimise: ``"cost"`` (the default), the
            long-run cost rate, or with ``max_cost_rate`` the
            unavailability; ``"eac"``, the equivalent annual cost in the
            long run at ``discount_rate``, less the value earned; or
            ``"npv"``, less the expected net present value over
            ``horizon``.
        discount_rate : float, optional
            The continuous discount rate per unit time of the models, for
            ``"eac"`` and ``"npv"``, by default 0 (an annual rate ``i``
            with models in hours is ``math.log(1 + i) / 8760``).
        value_rate : float, optional
            The value earned per unit time while the system works, for
            ``"eac"`` and ``"npv"``, by default 0.
        horizon : float, optional
            The time ``"npv"`` values, from new.
        robust : bool or str, optional
            Say how robust the choice is to the models' uncertainty:
            ``True`` against its neighbours under each draw,
            ``"reoptimise"`` against each draw's own best intervals. By
            default False.
        uncertainty : dict, optional
            With ``robust``, the uncertain inputs, as for
            ``mean_availability_uncertainty``: by default every fitted
            model.
        n_draws : int, optional
            With ``robust``, the number of draws, by default 200.
        seed : int, optional
            With ``robust``, the seed of the draws.

        Returns
        -------
        MaintenancePlan
            The interval of each component in ``nodes`` (``inf`` for never),
            and the system's cost rate and availability with them; for
            ``"eac"`` and ``"npv"``, the objective's value too
            (``objective_value``) and what it is made of (``basis``);
            with ``robust``, its ``robustness``.

        Raises
        ------
        ValueError
            If a node is not a component under age replacement; if nothing
            is priced; if both targets are given, or one is out of range;
            if ``allowed`` gives a node no intervals, or one that is not a
            positive number; or if no intervals meet the target (the
            message gives the best they can do).
        NotImplementedError
            If the long-run values are not known exactly (see
            ``expected_cost_rate``), or a component can wait for a repair
            crew and ``assume_unlimited_crews`` is not given; for
            ``"eac"`` at a discount rate, if a priced component has no
            renewal cycle of its own worked out here (a standby group,
            block replacement, a common-cause group, a unit whose tests
            or repairs take time, ...):
            the message names ``objective="npv"``.

        Warns
        -----
        UserWarning
            If an interval found is the shortest or the longest looked at
            and the search cannot tell that none past it is better: what
            is done at each costs nothing and takes no time, say, or the
            values at a shorter one cannot be worked out.

        Examples
        --------
        A pump that wears out, in series with a pair of them in parallel;
        repairs take about 23 hours and replacements about 7, and the plant
        loses 500 an hour while it is down:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def pump():
        ...     return {
        ...         "reliability": surv.Weibull.from_params([1000, 2.5]),
        ...         "repairability": surv.LogNormal.from_params([3.0, 0.5]),
        ...         "replace_cost": 5000.0,
        ...         "preventive": {
        ...             "interval": 1000.0,
        ...             "duration": surv.Weibull.from_params([8, 3]),
        ...             "cost": 1000.0,
        ...         },
        ...     }
        >>> plant = RepairableRBD(
        ...     [("s", "a"), ("a", "b1"), ("a", "b2"), ("b1", "t"),
        ...      ("b2", "t")],
        ...     {"a": pump(), "b1": pump(), "b2": pump()},
        ...     downtime_cost_rate=500.0,
        ... )
        >>> plan = plant.optimal_replacement_intervals()
        >>> {node: round(t) for node, t in plan.intervals.items()}
        {'a': 590, 'b1': 497, 'b2': 497}
        >>> round(plan.cost_rate, 2), round(plan.availability, 4)
        (20.12, 0.9803)

        The pump alone in the line is replaced later than those with a
        standby: its replacements stop the plant too.

        The plant earns 2000 an hour while it runs, so an hour down
        loses 2500. At 10% a year, the intervals for the lowest
        equivalent annual cost, net of what it earns:

        >>> import math
        >>> plan = plant.optimal_replacement_intervals(
        ...     objective="eac",
        ...     discount_rate=math.log(1.10) / 8760,
        ...     value_rate=2000.0,
        ... )
        >>> {node: round(t) for node, t in plan.intervals.items()}
        {'a': 621, 'b1': 517, 'b2': 517}
        >>> round(plan.objective_value, 2)
        -1940.55
        """
        _shutdowns.refuse(self, "optimal_replacement_intervals")
        return _intervals.optimal_replacement_intervals(
            self,
            nodes=nodes,
            allowed=allowed,
            min_availability=min_availability,
            max_cost_rate=max_cost_rate,
            assume_unlimited_crews=assume_unlimited_crews,
            objective=objective,
            discount_rate=discount_rate,
            value_rate=value_rate,
            horizon=horizon,
            robust=robust,
            uncertainty=uncertainty,
            n_draws=n_draws,
            seed=seed,
        )

    def optimal_inspection_intervals(
        self,
        nodes: Optional[Collection[Hashable]] = None,
        *,
        allowed=None,
        min_availability: Optional[float] = None,
        max_cost_rate: Optional[float] = None,
        assume_unlimited_crews: bool = False,
        offset_shares=None,
        objective: str = "cost",
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        horizon=None,
    ) -> MaintenancePlan:
        """Choose the proof-test intervals of components with hidden
        failures, for the system as a whole.

        Testing a component with hidden failures more often costs more
        tests, and testing it less often leaves its failures hidden for
        longer (see ``node_availability``). This chooses the inspection
        interval of each component in ``nodes`` for:

        - the lowest long-run cost rate (``expected_cost_rate``: tests,
          repairs and downtime), by default;
        - the lowest cost rate that keeps the system's long-run availability
          at least ``min_availability``: for a safety function, whose
          unavailability is its average probability of failure on demand,
          a PFDavg of at most ``1 - min_availability``;
        - or the highest availability within a cost rate of
          ``max_cost_rate``.

        Tests are usually made on a calendar (monthly, quarterly, yearly),
        and components tested at the same times are down together, so the
        long-run values depend on how the schedules line up. So the
        intervals are chosen from ``allowed``: every combination is tried
        when there are at most 2000 of them, which gives the optimum, and a
        local search (changing one interval at a time, from several
        starting points) is made otherwise. With ``allowed`` left out, the
        RBD must have one component with hidden failures, whose interval
        is then searched continuously along its whole range, as by
        ``optimal_replacement_intervals``, and compared with never testing
        it: where the tests cost more than what they find is worth, the
        interval is ``inf``, and the cost rate that of leaving the
        component failed. (No ``"inspection"`` takes an interval of
        ``inf``, ``with_intervals`` neither: the long-run values are then
        those with it among the ``broken_nodes``, and over a window those
        of any interval longer than the window.)

        When redundant components are tested matters as well: two tested
        at once are down together for as long as a failure of both stays
        hidden, where tests half an interval apart find a common-cause
        failure twice as soon. ``offset_shares`` chooses the times of the
        first tests with the intervals.

        A component whose tests can miss a failure (a ``coverage`` below
        1) keeps its full tests' interval (``full_test``), a whole number
        of its test intervals: its interval is chosen among those that
        divide it, from ``allowed`` (which must) or, left out, from every
        one (the whole of it is the full tests alone).

        At a discount rate, the tests are paid for now and the failures
        they find later. ``objective="eac"`` chooses the intervals for
        the lowest equivalent annual cost in the long run at
        ``discount_rate``, less ``value_rate`` for the time the system
        works, and ``objective="npv"`` for the highest expected net
        present value over ``horizon`` from new, as
        ``optimal_replacement_intervals`` does (see it for what each is
        made of, and what is approximate). A tested component starts
        afresh at the test that finds it failed: its cycle is the tests
        up to that one, each paid for when it is made, the failure when
        it is found, and its own downtime from the failure to that test.
        That is worked out for tests and repairs that take no time and
        find every failure. The targets are kept: ``min_availability``
        (the PFDavg limit) and ``max_cost_rate`` bound the long-run
        values, and the objective is minimised within them. At a rate
        of 0, ``"eac"`` is the cost rate, and the plan the same.

        Parameters
        ----------
        nodes : Collection[Hashable], optional
            The components whose intervals to choose, each with hidden
            failures (an ``"inspection"`` schedule). By default every
            component with one. The others keep their intervals.
        allowed : sequence of float or dict, optional
            The intervals to choose from: one sequence for every node, or a
            dict of a sequence per node. Left out, the one component with
            hidden failures has its interval chosen from all.
        min_availability : float, optional
            The least long-run system availability allowed, in (0, 1).
        max_cost_rate : float, optional
            The highest long-run cost rate allowed: the intervals then give
            the highest availability within it.
        assume_unlimited_crews : bool, optional
            With limited ``repair_crews``, choose as if every repair started
            at once, as ``optimal_replacement_intervals`` does, by default
            False: refused.
        offset_shares : sequence of float, dict or str, optional
            Choose each node's offset, the time of its first test, as well:
            as a share of its interval, in [0, 1), from these, one sequence
            for every node or a dict of one per node. ``"stagger"`` with
            ``n`` nodes is the shares ``0, 1/n, ..., (n - 1)/n``, among
            which are tests of one interval spread evenly over it. Shifting
            every test by one time changes no long-run value, so when the
            nodes are all the components with hidden failures, the first
            one's tests stay from 0. Needs ``allowed``. By default each
            offset keeps its share of the interval. The plan's ``offsets``
            are the times they give (shares times the intervals).
        objective : str, optional
            What the intervals minimise: ``"cost"`` (the default), the
            long-run cost rate, or with ``max_cost_rate`` the
            unavailability; ``"eac"``, the equivalent annual cost in the
            long run at ``discount_rate``, less the value earned; or
            ``"npv"``, less the expected net present value over
            ``horizon``.
        discount_rate : float, optional
            The continuous discount rate per unit time of the models, for
            ``"eac"`` and ``"npv"``, by default 0.
        value_rate : float, optional
            The value earned per unit time while the system works, for
            ``"eac"`` and ``"npv"``, by default 0.
        horizon : float, optional
            The time ``"npv"`` values, from new.

        Returns
        -------
        MaintenancePlan
            The interval of each component in ``nodes`` (``inf`` for never
            testing it), its ``offsets`` (the time of its first test), and
            the system's cost rate and availability (1 - PFDavg) with
            them; for ``"eac"`` and ``"npv"``, the objective's value too
            (``objective_value``) and what it is made of (``basis``).

        Raises
        ------
        ValueError
            If a node is not a component, or has no hidden failures; if
            ``allowed`` is left out with more than one component with
            hidden failures (or with ``offset_shares``), names a node not
            chosen, or holds something other than positive, finite
            intervals, or intervals that do not divide a component's full
            tests' interval; if ``offset_shares`` names a node not chosen,
            or holds something other than shares in [0, 1); if nothing is
            priced; if both targets are given, or one is out of range; or
            if no intervals meet the target (the message gives the best
            they can do).
        NotImplementedError
            If a component's hidden failures have no exact long-run values
            (see ``node_availability``), the intervals repeat together only
            after too many tests to average over, or a component can wait
            for a repair crew and ``assume_unlimited_crews`` is not given;
            for ``"eac"`` at a discount rate, if a priced component has no
            renewal cycle of its own worked out here (tests or repairs
            that take time, tests that can miss a failure, ...): the
            message names ``objective="npv"``.

        Warns
        -----
        UserWarning
            If the interval found is the shortest looked at and the search
            cannot tell that none shorter is better: tests that cost
            nothing and take no time, say, or values at a shorter one that
            cannot be worked out.

        Examples
        --------
        A shutdown valve whose dangerous failures are hidden, at ``2e-6``
        per hour, each proof test costing 500: the cheapest monthly,
        quarterly, half-yearly, yearly or two-yearly tests (in hours) that
        keep the PFDavg at most ``1e-3``, for one valve and for two in
        parallel (1oo2):

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def valve():
        ...     return {
        ...         "reliability": surv.Exponential.from_params([2e-6]),
        ...         "repairability": "instant",
        ...         "inspection": {"interval": 8760.0, "cost": 500.0},
        ...     }
        >>> calendar = [730.0, 2190.0, 4380.0, 8760.0, 17520.0]
        >>> one = RepairableRBD([("s", "v"), ("v", "t")], {"v": valve()})
        >>> one.optimal_inspection_intervals(
        ...     allowed=calendar, min_availability=1 - 1e-3
        ... ).intervals
        {'v': 730.0}
        >>> pair = RepairableRBD(
        ...     [("s", "v1"), ("s", "v2"), ("v1", "t"), ("v2", "t")],
        ...     {"v1": valve(), "v2": valve()},
        ... )
        >>> plan = pair.optimal_inspection_intervals(
        ...     allowed=calendar, min_availability=1 - 1e-3
        ... )
        >>> plan.intervals
        {'v1': 17520.0, 'v2': 17520.0}
        >>> round(1 - plan.availability, 6)
        0.000399

        The redundant pair meets the target with tests every two years; the
        single valve needs them monthly. With a 10% common cause between
        the two, and a PFDavg of at most ``5e-4``, testing them at
        different times as well finds a common-cause failure sooner, and
        meets the target with yearly tests six months apart, for a third
        less:

        >>> from repyability import BetaFactor, CCFGroup
        >>> common = RepairableRBD(
        ...     [("s", "v1"), ("s", "v2"), ("v1", "t"), ("v2", "t")],
        ...     {"v1": valve(), "v2": valve()},
        ...     ccf_groups=[CCFGroup(["v1", "v2"], BetaFactor(0.1))],
        ... )
        >>> target = 1 - 5e-4
        >>> plan = common.optimal_inspection_intervals(
        ...     allowed=calendar, min_availability=target
        ... )
        >>> plan.intervals, round(plan.cost_rate, 4)
        ({'v1': 4380.0, 'v2': 8760.0}, 0.1712)
        >>> staggered = common.optimal_inspection_intervals(
        ...     allowed=calendar,
        ...     min_availability=target,
        ...     offset_shares="stagger",
        ... )
        >>> staggered.intervals, staggered.offsets
        ({'v1': 8760.0, 'v2': 8760.0}, {'v1': 0.0, 'v2': 4380.0})
        >>> round(staggered.cost_rate, 4), round(1 - staggered.availability, 7)
        (0.1142, 0.0004925)
        """
        _shutdowns.refuse(self, "optimal_inspection_intervals")
        return _intervals.optimal_inspection_intervals(
            self,
            nodes=nodes,
            allowed=allowed,
            min_availability=min_availability,
            max_cost_rate=max_cost_rate,
            assume_unlimited_crews=assume_unlimited_crews,
            offset_shares=offset_shares,
            objective=objective,
            discount_rate=discount_rate,
            value_rate=value_rate,
            horizon=horizon,
        )

    def with_intervals(self, intervals, offsets=None) -> "RepairableRBD":
        """A copy of this RBD with some maintenance or test intervals
        changed.

        To simulate a plan that ``optimal_replacement_intervals`` or
        ``optimal_inspection_intervals`` chose, with the repair crews it was
        chosen without (``assume_unlimited_crews``), or to ``compare`` it
        with the schedules this RBD has. The copy is built as this RBD was,
        with each named component's schedule given the new interval.

        Parameters
        ----------
        intervals : MaintenancePlan or dict
            A plan (its ``intervals``, and its ``offsets`` if it has them),
            or ``{node: interval}``: a positive interval, or for a
            component under age replacement ``inf``, to replace it only when
            it fails. (No component is tested at ``inf``: see
            ``optimal_inspection_intervals``.)
        offsets : dict, optional
            ``{node: time of the first test}`` for components with hidden
            failures, each from 0 to less than its interval. By default a
            plan's own; otherwise each keeps its share of the interval.

        Returns
        -------
        RepairableRBD
            The new RBD.

        Raises
        ------
        ValueError
            If a node has no maintenance or test schedule (or an offset no
            test schedule), a block-replaced component is given ``inf``, or
            an interval or offset is invalid (as the constructor checks
            them).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Weibull.from_params([1000, 2.5]),
        ...     "repairability": surv.Exponential.from_params([0.05]),
        ...     "replace_cost": 5000.0,
        ...     "preventive": {"interval": 1000.0, "cost": 1000.0},
        ... }
        >>> rbd = RepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
        >>> plan = rbd.optimal_replacement_intervals()
        >>> rbd.with_intervals(plan).expected_cost_rate() == plan.cost_rate
        True
        """
        return _intervals.with_intervals(
            self, intervals=intervals, offsets=offsets
        )

    def initialize_event_queue(
        self,
        t_simulation,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        sources: Optional[dict] = None,
        state=None,
    ):
        """Start one simulation of the system over ``[0, t_simulation)``.

        Advanced, event-stepping API: ``availability`` runs its simulations
        through it, and a parent RBD uses it to drive a nested
        ``RepairableRBD``, which therefore has the same event API as a
        ``NonRepairable`` component. Every component starts working and new
        (or from its ``state``) except the ``broken_nodes``, which stay down
        for the whole window; the ``working_nodes`` never fail. The first
        failure of each other component is queued (a nested RBD starts its
        own simulation and queues its first state change), and events at or
        after ``t_simulation`` are dropped. Then call ``next_event``
        repeatedly to step through the system's state changes; see it for
        an example.

        Unlike ``availability``, this takes no seed and does not check the
        working/broken nodes: the draws come from numpy's global RNG, so
        seed that (``np.random.seed``) for a reproducible run. The state is
        kept on the RBD itself (``system_state``, ``component_status``,
        ``t_simulation``, ``last_change_planned``), and ``availability``
        uses and then deletes the same state, so do not interleave the two.

        Parameters
        ----------
        t_simulation : float
            The end of the simulated window.
        working_nodes : Collection[Hashable], optional
            Nodes held working for the whole window, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed for the whole window, by default None.
        method : str, optional
            Evaluate the system state from the minimal path sets (``"p"``
            or ``"paths"``, the default) or the minimal cut sets (``"c"``
            or ``"cuts"``); both give the same state.
        sources : dict, optional
            Internal: node name -> the object each component's events are
            drawn from, which ``availability`` passes so that the
            components draw from random streams of their own (see
            ``_streams``). By default None: the components themselves.
        state : dict, optional
            Start the components it names from their states rather than new,
            as for ``availability``: ``{node: NodeState}``, and a nested
            RBD's own such dict for a nested RBD. By default None: every
            component new.

        Raises
        ------
        ValueError
            If ``method`` is not ``"p"`` or ``"c"``, or ``state`` is not
            one the components can be in.
        NotImplementedError
            If ``state`` is ``"stationary"``, or gives a state to a
            component whose state is not taken (see ``availability``).
        """
        return _event_loop.initialize_event_queue(
            self,
            t_simulation=t_simulation,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            sources=sources,
            state=state,
        )

    @_long_run.follows_upgrades
    def mean_unavailability(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> float:
        """Returns the system's long-run (steady-state) unavailability.

        ``1 - mean_availability()``: the long-run fraction of time the
        system is down, exact as
        [`mean_availability`][repyability.RepairableRBD.mean_availability]
        is, and over the same cases. It is worked out in its own right,
        from each component's unavailability (``MTTR / (MTTF + MTTR)``,
        say, or ``1 - exp(-lambda * u)`` at a time ``u`` since a test), as
        a sum of products over the structure, so that a small one keeps its
        full relative precision: a PFDavg of ``1e-12`` gets ``1e-12``,
        where one less the availability would keep only about four digits
        of it.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always working (unavailability 0), by
            default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed (unavailability 1), by
            default None.
        method : str, optional
            ``"p"`` or ``"c"``, as for ``mean_availability``; both give the
            same result, computed the same way.

        Returns
        -------
        float
            Long-run unavailability of the system, in ``[0, 1]``.

        Raises
        ------
        ValueError
            As for ``mean_availability``.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        Two components in parallel, each down a millionth of the time, are
        down together a millionth of a millionth of it:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> unit = {
        ...     "reliability": surv.Exponential.from_params([1e-6]),
        ...     "repairability": surv.ExactEventTime.from_params([1.0]),
        ... }
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> f"{rbd.mean_unavailability():.6e}"
        '9.999980e-13'
        """
        return _long_run.mean_unavailability(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
        )

    def analysis_routes(self) -> Dict[str, "AnalysisRoute"]:
        """How each analysis of this RBD is computed, found without running
        it: exactly, numerically, by simulation, or not at all.

        The route follows from the method, then from the components: the
        long-run values are exact from each component's long-run
        availability, which is a closed form, or numerical for a component
        under preventive maintenance, or refused for a case they do not
        cover (hidden failures at a rate that is not constant, say); the
        availability over time solves each component's renewal equation on
        a grid; ``availability``, ``cost`` and ``compare`` always simulate.
        A component whose life has no exact or numerical reliability (a
        ``StandbyModel`` or ``LoadSharingModel`` that only simulations take)
        makes the values it enters refuse, as it does. A refusal is found by
        the check the method itself runs, and its reason is the message it
        would raise; limits that only computing shows (a grid grown too
        large) are not foreseen.

        A method that takes nodes, targets or intervals is described for
        its defaults: ``optimal_replacement_intervals`` choosing for every
        component under age replacement, say.

        For a simulation, ``engine`` is the engine ``engine="auto"`` runs a
        long simulation on: when the compiled engine simulates the system,
        ``"numba"`` if numba is installed (or the name of an engine another
        package adds, see ``repyability.rbd.engines``), else ``"python"``,
        with the reason in ``engine_reason``.

        Returns
        -------
        dict[str, AnalysisRoute]
            For each public analysis, by method name: its ``route``
            (``"exact"``, ``"numerical"``, ``"simulated"`` or
            ``"refused"``), the ``reason``, and the ``nodes`` that decide it
            (see [`AnalysisRoute`][repyability.AnalysisRoute]).

        Examples
        --------
        A pump found failed only by monthly tests that take it off line
        for about an hour: its values are numerical, its cycle from one
        test that finds a failure to the next followed test by test. Tests
        that could last as long as the month (of 1000 hours on average,
        say) are refused, and the simulation is the way:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def pump(test_hours):
        ...     test = surv.Exponential.from_params([1.0 / test_hours])
        ...     return RepairableRBD(
        ...         [("s", "pump"), ("pump", "t")],
        ...         {
        ...             "pump": {
        ...                 "reliability": surv.Weibull.from_params([500, 2]),
        ...                 "repairability": "instant",
        ...                 "inspection": {"interval": 720, "duration": test},
        ...             }
        ...         },
        ...     )
        >>> pump(1.0).analysis_routes()["mean_availability"].route
        'numerical'
        >>> routes = pump(1000.0).analysis_routes()
        >>> routes["mean_availability"].route
        'refused'
        >>> routes["mean_availability"].nodes
        ('pump',)
        >>> routes["availability"].route
        'simulated'
        """
        return _repairable_routes.analysis_routes(self)

    @_long_run.follows_upgrades
    def mean_availability(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> float:
        """Returns the system's long-run (steady-state) availability.

        Exact, with no simulation. Each component's long-run availability
        is ``MTTF / (MTTF + MTTR)`` (1 if it is repaired instantly; a nested
        ``RepairableRBD``'s is its own ``mean_availability``; under age
        replacement, see ``node_availability``). Since the components fail
        and are repaired independently, the system's is
        the RBD's structure function evaluated exactly at those
        availabilities. It is the long-run fraction of time the system is
        up; for availability over time, from a start with everything
        working, use ``availability``.

        A component with hidden failures is up with probability
        ``exp(-lambda * u)`` at a time ``u`` since its last inspection, so
        components inspected at the same times are down together more
        often than independent ones would be. The system's availability is
        then averaged over time, over one period of the inspection
        schedules (the least common multiple of their intervals): for two
        such components in parallel, inspected together every ``tau``, the
        unavailability is ``(1 / tau) * integral_0^tau (1 -
        exp(-lambda * t)) ** 2 dt``, about ``(lambda * tau) ** 2 / 3``: the
        average probability of failure on demand (PFDavg) of a 1oo2 safety
        function. This is exact for a constant failure rate, and numerical
        (summed over the test intervals) for any other life, with instant
        tests and instant repair (see ``node_availability``).

        With fewer ``repair_crews`` than components, a failed component can
        wait for a crew, and the components no longer fail and recover
        independently. When the components the crews work on have
        exponential lives and exponential (or instant) repairs, with no
        scheduled maintenance or inspection, the system is a Markov chain:
        its state is which components are under repair and which are
        waiting, in the order the crews will take them. Its long-run
        distribution is solved exactly (past 200,000 states, with its longest
        queues left out where that keeps to the accuracy standard), and
        the availability is the system's, state by state, averaged over it.
        For lives and repairs of any other kind, how far each has gone is
        followed beside the state, each as a sum of a few exponentials,
        closer and closer until two levels in a row agree: numerically, for a
        few components ([how
        many](../guide/repairable.md#how-many-components-that-wear)).
        (Where every repair is at one exponential rate and no job goes first,
        only the mean of each life counts in the long run, and none of that is
        needed.) Components that stop, fail or wear faster with the loss of
        others (``dependencies``), and the members of a common-cause group, are
        taken together in the same way. A
        node held working never fails and one held broken is never
        repaired, so neither needs a crew: the chain is of the others. A
        nested ``RepairableRBD`` has crews of its own, and enters through
        its own long-run availability.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always working (availability 1), by
            default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed (availability 0), by
            default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the minimal cut sets
            (``"c"`` or ``"cuts"``); both
            give the same exact result.

        Returns
        -------
        float
            Long-run availability of the system, in ``[0, 1]``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            If a component's life has no exact or numerical mean (a
            ``StandbyModel`` or ``LoadSharingModel`` that only simulations
            take), is under block replacement with models its exact values
            do not cover (see ``node_availability``), or has hidden
            failures whose tests or repairs take time, or whose tests can
            miss a failure, with a life that is not a surpyval parametric
            model with a density or a mixture of them, repairs or tests
            that may never end, or a test that can last as long as its
            interval; or, while a component can wait for a repair crew, if
            the Markov chain does not cover the components (scheduled
            maintenance, or an inspection; beside lives or repairs that are
            not exponential, units that may be dead on arrival) or is too
            large, even with its longest queues left out: simulate it with
            ``availability``. ``NotSettled``, which is one, where how far
            lives and repairs have gone cannot be followed closely enough.

        Examples
        --------
        A single component with mean time to failure 10 and mean time to
        repair 1 has long-run availability ``10 / (10 + 1)``:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {
        ...         "c": {
        ...             "reliability": surv.Exponential.from_params([0.1]),
        ...             "repairability": surv.Exponential.from_params([1.0]),
        ...         }
        ...     },
        ... )
        >>> round(rbd.mean_availability(), 4)
        0.9091
        """
        return _long_run.mean_availability(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
        )

    def first_failure_sf(
        self,
        x,
        state=None,
        method: str = "exact",
        t_simulation: Optional[float] = None,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        engine: str = "auto",
        rtol: float = 1e-3,
    ):
        """The probability that the system runs to each time ``x`` without
        a failure: the reliability of the first system failure.

        This is not the non-repairable diagram's reliability. A component
        of a redundant system can fail and be repaired while its partner
        keeps the system up, so a repaired pair lasts longer than the same
        pair without repairs. In a series structure no repair can come
        before the first failure, and the two agree. (The availability,
        [`point_availability`][repyability.RepairableRBD.point_availability],
        is the probability the system is up *at* ``t``, whether or not it
        failed and was repaired before.)

        It is worked out without simulating where the model allows:

        - **a series structure** (every component alone can fail the
          system): the product of the components' survival from their
          states, for any life distributions (repair times do not matter);
        - **exponential lives and repairs** (or instant repairs), with any
          number of ``repair_crews``: the Markov chain of the components'
          states, with the states the system is down in made absorbing,
          followed by uniformization, or by doubling the time.
          A failure repaired at once is the system's first where
          the system is down for that instant;
        - **any other lives and repairs** (Weibull, gamma, lognormal, a
          fitted model: anything with a distribution function), in the
          same chain, how far each has gone followed over time: a life
          under way at the start by its own distribution, and every later
          life and repair as a sum of a few exponentials. They are followed
          closer and closer until two levels in a row agree to ``rtol``,
          so a probability of failing of 1e-12 keeps its digits. A gamma
          of whole shape (an Erlang) is a row of exponential times, and is
          exact where every other life and repair is too. Each redundant
          part of the structure is followed alone, so what limits it is the
          largest: four alike units, or three different ones, each with a
          repair of its own, take seconds. The guide's
          [table](../guide/repairable.md#reliability-until-the-first-failure-exact)
          has more;
        - **tests and planned replacements at an interval** (by age or on
          dates, in no time or not, tests that can miss a failure
          included), whatever the lives: the chain followed from one date to
          the next, on each of which a failure is found, or a unit goes off
          line or is replaced. Planned work that takes the system down is no
          failure of it, and neither is what fails while it is. Two
          redundant units with work of their own take up to some seconds.

        Common-cause groups and standby groups (load-sharing groups and
        blocks of identical units too) of units with exponential lives
        and repairs are in the chain, exactly: a group's shared causes
        strike its members together, as in the simulation, and a standby
        group's own chain of its units goes beside the rest, from every
        unit ready (or from its long-run state).

        A sub-system (a nested ``RepairableRBD``) is drawn into the
        diagram in its place, its components each as ``(node,
        component)``, and takes these routes as the flat diagram does,
        unless repair crews that jobs wait for (in it or beside it),
        common-cause, maintenance or shutdown groups in it, or a state
        given for it couple it.

        Everything else (replacement on condition, maintenance groups and
        shutdowns; a redundant part with units that may be dead on arrival,
        but beside dates; a standby group of units that are not exponential
        from its long-run state; a coupled sub-system; a redundant part of
        too many states, or whose levels do not agree to ``rtol``) refuses and
        points to
        ``method="simulate"``, which reads the first failures off
        [`simulate_timelines`][repyability.RepairableRBD.simulate_timelines]:
        the share of simulations with no failure by each time; and to
        [`first_failure_bounds`][repyability.RepairableRBD.first_failure_bounds],
        which brackets it without simulating.

        Parameters
        ----------
        x : float or array-like
            Times from 0 (or from ``state``).
        state : dict or str, optional
            Start from the components' current states rather than new, as
            for
            [`point_availability`][repyability.RepairableRBD.point_availability]:
            ``{node: NodeState}``, or ``"stationary"``. A component that
            is down (``alive=False``) is in a repair. If the system is
            down at the start, the reliability is 0. By default every
            component is new.
        method : {"exact", "simulate"}, optional
            Exact by default; ``"simulate"`` estimates it.
        t_simulation : float, optional
            With ``method="simulate"``: how long each simulation runs, by
            default the largest time in ``x``.
        mc_samples : int, optional
            With ``method="simulate"`` only: the number of simulations, as
            for
            [`simulate_timelines`][repyability.RepairableRBD.simulate_timelines].
        seed : int, optional
            With ``method="simulate"`` only: the seed, as for
            ``simulate_timelines``.
        engine : {"auto", "python", "numba"}, optional
            With ``method="simulate"`` only: the engine, as for
            ``simulate_timelines``.
        rtol : float, optional
            Where lives or repairs are not exponential and are followed over
            time: how closely two levels agree on each value, as a share of
            the probability of failing by then or of not failing, whichever
            is less, by default ``1e-3``. The other routes are exact.

        Returns
        -------
        float or numpy.ndarray
            The probability of no system failure by each time, in ``x``'s
            shape.

        Raises
        ------
        NotImplementedError
            If the exact values do not cover the diagram (the message says
            why), or the chain's rates are too far apart to follow.
        ValueError
            If a time is negative or not finite, or an option is passed
            that ``method`` does not use.

        Examples
        --------
        A pair of exponential units (failure rate 0.01 per hour, repair
        rate 0.1 per hour), either keeping the system up:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> unit = {
        ...     "reliability": surv.Exponential.from_params([0.01]),
        ...     "repairability": surv.Exponential.from_params([0.1]),
        ... }
        >>> pair = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> round(pair.first_failure_sf(100.0), 4)
        0.8663
        >>> round(pair.mean_time_to_first_failure(), 1)
        650.0
        """
        _shutdowns.refuse(self, "first_failure_sf")
        return _first_failure.first_failure_sf(
            self,
            x,
            state,
            method,
            t_simulation,
            mc_samples,
            seed,
            engine,
            rtol,
        )

    def mean_time_to_first_failure(
        self,
        state=None,
        method: str = "exact",
        t_simulation: Optional[float] = None,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        engine: str = "auto",
        confidence: float = 0.95,
        rtol: float = 1e-3,
    ):
        """The mean time until the first system failure.

        In plain terms: start the system and wait for it to fail for the
        first time. How long, on average? Repairs of the components
        count: a repair that finishes before the partner fails keeps the
        system going. It is the area under
        [`first_failure_sf`][repyability.RepairableRBD.first_failure_sf],
        which has the routes: exact for a series structure and for
        exponential lives and repairs (one linear solve over the Markov
        chain's up states), followed over time to its end with other lives
        and repairs (to ``rtol``), and
        ``method="simulate"`` for the rest, with
        [`mean_time_to_first_failure_bound`][repyability.RepairableRBD.mean_time_to_first_failure_bound]
        a lower bound without simulating.

        For a pair of exponential units in parallel with one repair crew,
        the mean time to the first failure is ``(3 lam + mu) / (2 lam^2)``,
        with ``lam`` the failure rate and ``mu`` the repair rate.

        Parameters
        ----------
        state : dict or str, optional
            As for
            [`first_failure_sf`][repyability.RepairableRBD.first_failure_sf].
        method : {"exact", "simulate"}, optional
            Exact by default.
        t_simulation : float, optional
            With ``method="simulate"``, required: how long each simulation
            runs. A simulation with no failure by then counts as
            ``t_simulation``, so the estimate is a lower bound (and a
            warning says how many), unless nearly all of them fail.
        mc_samples : int, optional
            With ``method="simulate"`` only: the number of simulations.
        seed : int, optional
            With ``method="simulate"`` only: the seed.
        engine : {"auto", "python", "numba"}, optional
            With ``method="simulate"`` only: the engine.
        confidence : float, optional
            The confidence level of the simulated estimate's interval.

        rtol : float, optional
            Where lives or repairs are not exponential and are followed over
            time: how closely two levels agree on the mean, as a share of
            it, by default ``1e-3``.

        Returns
        -------
        float or ConfidenceInterval
            The mean time (in the models' unit); with
            ``method="simulate"`` its
            [`ConfidenceInterval`][repyability.ConfidenceInterval].

        Raises
        ------
        NotImplementedError, ValueError
            As for
            [`first_failure_sf`][repyability.RepairableRBD.first_failure_sf].

        Examples
        --------
        See [`first_failure_sf`][repyability.RepairableRBD.first_failure_sf].
        """
        _shutdowns.refuse(self, "mean_time_to_first_failure")
        return _first_failure.mean_time_to_first_failure(
            self,
            state,
            method,
            t_simulation,
            mc_samples,
            seed,
            engine,
            confidence,
            rtol,
        )

    def first_failure_bounds(self, t, state=None) -> FirstFailureBounds:
        """Bounds on the probability that the system runs to each time
        ``t`` without a failure, from values worked out without
        simulating: wherever
        [`expected_events`][repyability.RepairableRBD.expected_events]
        is, including where
        [`first_failure_sf`][repyability.RepairableRBD.first_failure_sf]
        refuses (a redundant structure of other lives than exponential,
        maintenance, tests, standby or common-cause groups).

        The first failure has happened by ``t`` at least as often as the
        system is down at ``t`` (or at any time before), and no more
        often than the expected number of system failures in ``[0, t)``,
        plus the chance ``D`` that ``state`` has it down already (none from
        new: a unit dead on arrival is a failure at 0). So, with ``Q``
        the unavailability
        ([`point_unavailability`][repyability.RepairableRBD.point_unavailability])
        and ``W(t)`` the expected failures,
        ``1 - D - W(t) <= R(t) <= 1 - Q(t)``. The bracket is tight
        where ``W(t)`` is well under 1 (a reliable system, a short
        mission) and says less as ``W(t)`` nears 1. Where the diagram can
        be down for planned work (maintenance, tests or shuts that take
        time), it can be down without having failed, so the upper bound
        is 1 (``planned_outages`` says so).

        Each bound is as accurate as the values it comes from. Where the
        first failure is exact, it lies within them.

        Parameters
        ----------
        t : float or array-like
            Times from 0 (or from ``state``).
        state : dict or str, optional
            Start from the components' current states, as for
            [`first_failure_sf`][repyability.RepairableRBD.first_failure_sf].
            A system down at the start has failed.

        Returns
        -------
        FirstFailureBounds
            ``lower`` and ``upper`` of the reliability, with the expected
            failures and the unavailability they come from.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``expected_events`` and ``point_unavailability``, with
            their messages.

        Examples
        --------
        A pair of Weibull units in parallel, each repaired in about 10
        hours, where ``first_failure_sf`` refuses:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> unit = {
        ...     "reliability": surv.Weibull.from_params([1000, 2]),
        ...     "repairability": surv.Exponential.from_params([0.1]),
        ... }
        >>> pair = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> bounds = pair.first_failure_bounds(1000.0)
        >>> round(bounds.lower, 4), round(bounds.upper, 4)
        (0.9865, 0.9999)
        """
        return _first_failure.first_failure_bounds(self, t, state)

    def mean_time_to_first_failure_bound(self, state=None) -> float:
        """A lower bound on the mean time to the first system failure,
        wherever
        [`expected_events`][repyability.RepairableRBD.expected_events]
        is worked out: the area under the lower bound of
        [`first_failure_bounds`][repyability.RepairableRBD.first_failure_bounds],
        ``max(0, 1 - D - W(t))``, integrated to where it reaches 0.

        It is close to the mean where the system's failures are rare
        before its first one is likely, and says less otherwise. (The
        upper bound's area, the mean time up before the system is first
        down for good, says little, and is not given.)

        Parameters
        ----------
        state : dict or str, optional
            As for
            [`first_failure_sf`][repyability.RepairableRBD.first_failure_sf].

        Returns
        -------
        float
            The lower bound, in the models' unit; ``inf`` if the system's
            expected failures never reach 1.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``expected_events``.

        Examples
        --------
        See
        [`first_failure_bounds`][repyability.RepairableRBD.first_failure_bounds].
        """
        return _first_failure.mean_time_to_first_failure_bound(self, state)

    def point_availability(
        self,
        x,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
    ):
        """The probability that the system is up at each time ``x``, with
        every component new at 0: exact, with no simulation.

        Each component's point availability ``A(t)`` follows from the
        distributions of its up and down times by the renewal equation,
        solved numerically (see ``repyability/rbd/_point_availability.py``):
        its error is about 4e-7 (up to 4e-6 soon after the start). Since
        the components fail and are repaired independently, the system's is
        the structure function evaluated exactly at theirs, at each time.
        It starts at 1 (less any components dead on arrival) and settles at
        [`mean_availability`][repyability.RepairableRBD.mean_availability]
        (or, with components replaced or inspected on a calendar, repeats
        with the calendar about it);
        [`availability`][repyability.RepairableRBD.availability] estimates
        the same curve by simulation. At a time something happens -- a
        block replacement, say -- it is the availability just after.

        Components under age or block replacement are covered, as in
        ``mean_availability``, and nested RBDs through their own point
        availability. A component with hidden failures is up with the
        probability that it has not failed since its last test, ``u``
        before (``exp(-lambda * u)`` for a constant failure rate), or
        after it with its tests and repairs taking time or its tests
        missing some failures: as in ``mean_availability``.

        With fewer ``repair_crews`` than components, a component can wait
        for a crew and the components are not independent: the system's
        point availability is then that of the crews' Markov chain (see
        ``mean_availability``), followed over time from its state at 0 by
        uniformization; a nested RBD, which has crews of
        its own, enters through its own point availability. A standby
        group's comes from its units' chain in the same way, and a
        common-cause group's members' joint states from theirs (see
        ``ccf_groups``), followed from every member up through their tests
        or by uniformization, with the system summed over them.

        Each component's curve is computed on a grid of 1,000 steps over its
        typical up time, and on finer ones in its first hours. What happens
        at an exact time (a scheduled replacement, the end of a fixed
        repair, the failure of a lifetime known exactly) is followed from
        that time on. So a point value just after one is as close as at any
        other time, however short the repair then under way.

        Parameters
        ----------
        x : float or array-like
            Times, from 0 (every component new).
        working_nodes : Collection[Hashable], optional
            Nodes that always work (availability 1), by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed (availability 0), by default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``); both give the
            same result.
        state : dict or str, optional
            Start from the components' current states rather than new:
            ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD, or ``"stationary"`` for every component
            in its long-run state. A component left out starts new. By
            default None: every component new at 0.

        Returns
        -------
        float or numpy.ndarray
            The system's point availability at each time, in ``x``'s shape.

        Raises
        ------
        ValueError
            If a time is negative or not finite, or a working/broken node is
            invalid (see ``mean_availability``).
        NotImplementedError
            If a component has hidden failures its numerical values do not
            cover, a model that block replacement's exact values do not
            cover (see ``mean_availability``), a common-cause group's member
            starts from a state, or time scales too far apart for the
            grid (years of running, seconds of repair, over centuries); or,
            while a component can wait for a repair crew (see
            ``repair_crews``), if the crews' Markov chain does not cover the
            components (see ``mean_availability``) or its rates are too far
            apart to follow it over time: simulate it with
            ``availability``.

        Examples
        --------
        One component with failure rate 0.1 and repair rate 1 is up at time
        ``t`` with probability ``1 / 1.1 + (0.1 / 1.1) * exp(-1.1 t)``:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {
        ...         "c": {
        ...             "reliability": surv.Exponential.from_params([0.1]),
        ...             "repairability": surv.Exponential.from_params([1.0]),
        ...         }
        ...     },
        ... )
        >>> rbd.point_availability([0.0, 1.0, 100.0]).round(4).tolist()
        [1.0, 0.9394, 0.9091]
        """
        return _windows.point_availability(
            self,
            x=x,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
        )

    def point_unavailability(
        self,
        x,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
    ):
        """The probability that the system is down at each time ``x``, with
        every component new at 0: one less ``point_availability``, worked
        out in its own right so that a small one keeps its precision,
        as ``mean_unavailability`` is in the long run.

        Each component's probability of being down enters the structure
        function's sum of products for the system's failing, so that a
        redundant system's ``1e-16`` is not lost below one less a number
        next to 1, as ``1 - point_availability(t)`` loses it; a
        common-cause group's members' joint states enter theirs in the same
        way. A component new at 0 with an exponential life and an
        exponential (or instant) repair, and no maintenance or tests, is
        down with ``lambda / (lambda + mu) (1 - exp(-(lambda + mu) t))``,
        in closed form; any other, with the probability of the repairs and
        replacements it may be in, on the grid of its point availability
        (see
        [`point_availability`][repyability.RepairableRBD.point_availability]),
        which smooths over a step what changes faster than it. With
        components waiting for repair crews, it is the sum of the crews'
        chain's states that are down.

        Parameters
        ----------
        x : float or array-like
            Times, from 0 (every component new).
        working_nodes : Collection[Hashable], optional
            Nodes that always work (never down), by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed (always down), by default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``), as for ``point_availability``.
        state : dict or str, optional
            Start from the components' current states rather than new,
            as for ``point_availability``: ``{node: NodeState}`` or
            ``"stationary"``. By default None: every component new at 0.

        Returns
        -------
        float or numpy.ndarray
            The system's point unavailability at each time, in ``x``'s
            shape.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``point_availability``.

        Examples
        --------
        Two valves in parallel, each failing at a rate of ``1e-9`` an hour
        and repaired in a mean of eight hours: each is down ``8e-9`` of
        the time, and the pair, both at once, ``6.4e-17``, which one less
        the availability rounds to 0 or ``1.1e-16``:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> valve = {
        ...     "reliability": surv.Exponential.from_params([1e-9]),
        ...     "repairability": surv.Exponential.from_params([1 / 8]),
        ... }
        >>> pair = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": valve, "b": valve},
        ... )
        >>> f"{pair.point_unavailability(1000.0):.3e}"
        '6.400e-17'
        """
        return _windows.point_unavailability(
            self,
            x=x,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
        )

    def failure_frequency(
        self,
        x,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        state=None,
    ):
        """How often the system fails at each time ``x``, ``w(x)``: its
        expected failures per unit of time then, with every component new
        at 0, whether or not it has failed before. With no simulation.

        It is the rate at which ``expected_failures`` grows, and its
        long-run value is ``system_failure_frequency``. IEC 61703 calls it
        the instantaneous (unconditional) failure intensity.

        A component's failure takes the system down if the component is
        critical then, which the components, failing and being repaired
        independently, make it with probability ``I_B^i(x)``, its
        Birnbaum importance at their availabilities at ``x``, so

        ```text
        w(x) = sum_i I_B^i(x) w_i(x)
        ```

        ``w_i(x)`` the component's own failures per unit of time then: of a
        constant failure rate, that rate times its availability; of any
        other life, the life's density at ``x``, for the unit in service at
        0, and the failures of those that have followed it by then, from
        its renewal equation on a grid. With fewer ``repair_crews`` than
        components, and with common-cause groups, the failures come at
        their rate in each state of the crews' or the groups' Markov
        chains (see ``point_availability``).

        A failure at an exact time (a unit dead on arrival, a lifetime
        known exactly) has no rate: ``expected_failures`` counts it, and
        this leaves it out. So are planned outages, which are no failures.

        Where a component's own rate starts infinite as it starts to be
        critical (two alike Weibull lives of shape under 1 side by side,
        at 0), it is the limit just after, and ``nan`` where that cannot
        be told.

        Parameters
        ----------
        x : float or array-like
            Times, from 0 (every component new).
        working_nodes : Collection[Hashable], optional
            Nodes that always work, and never fail, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed, by default None.
        state : dict or str, optional
            Start from the components' current states rather than new,
            as for ``point_availability``: ``{node: NodeState}`` or
            ``"stationary"``. By default None: every component new at 0.

        Returns
        -------
        float or numpy.ndarray
            The expected system failures per unit of time at each time, in
            ``x``'s shape.

        Raises
        ------
        ValueError
            As for ``point_availability``.
        NotImplementedError
            As for ``point_availability``; or if a component is replaced or
            inspected on a calendar, repaired but not renewed in repairs
            that take time, a standby pair whose lives or repairs are not
            exponential, or called on at set times: its failures over time
            are counted (see ``expected_failures``), but have no rate at an
            instant.

        Examples
        --------
        Two pumps in parallel, each failing at rate 0.1 and repaired at rate
        1. Each is down with ``q(t) = 0.1 / 1.1 (1 - exp(-1.1 t))`` and
        fails at ``0.1 (1 - q(t))``, and the pair fails when one does with
        the other down, ``2 * q(t) * 0.1 (1 - q(t))``:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([0.1]),
        ...     "repairability": surv.Exponential.from_params([1.0]),
        ... }
        >>> pair = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": pump, "b": pump},
        ... )
        >>> pair.failure_frequency([0.0, 1.0, 100.0]).round(5).tolist()
        [0.0, 0.01139, 0.01653]
        >>> round(pair.system_failure_frequency(), 5)
        0.01653
        """
        return _windows.failure_frequency(
            self,
            x=x,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            state=state,
        )

    def mission_availability(
        self,
        t,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
    ):
        """The expected fraction of ``[0, t]`` the system is up, with every
        component new at 0: exact, with no simulation.

        It is the mean of
        [`point_availability`][repyability.RepairableRBD.point_availability]
        over the window, integrated by 4-point Gauss-Legendre quadrature on
        pieces that end where the components' curves bend (a scheduled
        replacement, a test, a down time from a known instant) and are at
        most a few steps of the finest grid the curves are worked out on,
        each halved until the quadrature on it agrees with that on its
        halves: it takes little longer than the point
        availability. That runs up to the time when the curves have all
        settled at their long-run values (or into repeating with their
        inspections and block replacements); past it, the integral is
        extended exactly, so a mission of decades costs no more than one of
        a few years. It is what
        [`availability`][repyability.RepairableRBD.availability] estimates
        by simulation as the mean of each simulation's uptime divided by
        ``t_simulation``. As ``t`` grows it approaches ``mean_availability``,
        from which it differs by about ``b / t``, ``b`` a constant of the
        components' up and down times: positive unless their lives vary
        more than exponential ones do, and largest for components that wear
        out (Weibull shape above 1, say), which from new fail less early
        on.

        Parameters
        ----------
        t : float or array-like
            The windows' lengths (one mission average for each).
        working_nodes : Collection[Hashable], optional
            Nodes that always work (availability 1), by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed (availability 0), by default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``); both give the
            same result.
        state : dict or str, optional
            Start from the components' current states rather than new:
            ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD, or ``"stationary"`` for every component
            in its long-run state. A component left out starts new. By
            default None: every component new at 0.

        Returns
        -------
        float or numpy.ndarray
            The mission availability for each window, in ``t``'s shape (at
            ``t = 0``, the point availability at 0).

        Raises
        ------
        ValueError, NotImplementedError
            As for ``point_availability``.

        Examples
        --------
        One component with failure rate 0.1 and repair rate 1, over 10 time
        units: ``1 / 1.1 + 0.1 / 1.1 ** 2 * (1 - exp(-11)) / 10``.

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {
        ...         "c": {
        ...             "reliability": surv.Exponential.from_params([0.1]),
        ...             "repairability": surv.Exponential.from_params([1.0]),
        ...         }
        ...     },
        ... )
        >>> round(rbd.mission_availability(10.0), 4)
        0.9174
        """
        return _windows.mission_availability(
            self,
            t=t,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
        )

    def mission_unavailability(
        self,
        t,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
    ):
        """The expected fraction of ``[0, t]`` the system is down, with
        every component new at 0: one less ``mission_availability``, worked
        out in its own right so that a small one keeps its precision:
        the mean of
        [`point_unavailability`][repyability.RepairableRBD.point_unavailability]
        over the window, integrated as ``mission_availability`` integrates
        the availability.

        Parameters
        ----------
        t : float or array-like
            The missions' lengths, from 0 (every component new).
        working_nodes : Collection[Hashable], optional
            Nodes that always work (never down), by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed (always down), by default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``), as for ``mission_availability``.
        state : dict or str, optional
            Start from the components' current states rather than new,
            as for ``mission_availability``: ``{node: NodeState}`` or
            ``"stationary"``. By default None: every component new at 0.

        Returns
        -------
        float or numpy.ndarray
            The expected fraction of each mission the system is down, in
            ``t``'s shape (its point unavailability at 0 for a mission of
            length 0).

        Raises
        ------
        ValueError, NotImplementedError
            As for ``mission_availability``.

        Examples
        --------
        The pair of valves of ``point_unavailability``, down together
        ``6.4e-17`` of the time once they settle, from new over a year:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> valve = {
        ...     "reliability": surv.Exponential.from_params([1e-9]),
        ...     "repairability": surv.Exponential.from_params([1 / 8]),
        ... }
        >>> pair = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": valve, "b": valve},
        ... )
        >>> f"{pair.mission_unavailability(8760.0):.3e}"
        '6.391e-17'
        """
        return _windows.mission_unavailability(
            self,
            t=t,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
        )

    def expected_failures(
        self,
        t,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
    ):
        """The expected number of system failures in ``[0, t)``, with every
        component new at 0: exact, with no simulation.

        A component's failure takes the system down if the component is
        critical then: if the system is up with it and down without it.
        The components fail and are repaired independently, so at a time
        ``s`` that is so with probability ``I_B^i(s)``, the component's
        Birnbaum importance at the components' point availabilities then,
        and the system's expected failures are

        ```text
        integral from 0 to t of  sum_i I_B^i(s) dM_i(s)
        ```

        ``M_i(s)`` the component's expected failures by ``s``: the
        time-dependent form of the Birnbaum/Vesely formula, whose long-run
        rate is ``system_failure_frequency``. Each ``M_i`` follows from the
        component's renewal equation, solved on the same grid as its point
        availability (see ``point_availability``); the
        integral is summed over the pieces ``mission_availability``
        integrates over, on each with the importance taken as the cubic
        through its values at the quadrature points, and extended exactly
        past the time the curves have settled. Failures at exact
        times (units dead on arrival, an exact lifetime) are taken together
        when several fall at once. It is what ``availability`` estimates as
        ``system_failures / n_simulations``: every system failure counts,
        including the zero-length outages an instantly repaired component
        causes; planned outages do not (see ``expected_events``).

        With fewer ``repair_crews`` than components, the components are not
        independent: the rate of system failures is then that of the crews'
        Markov chain in each of its states (a component up failing at its
        rate where it is critical), integrated over the chain's states over
        time by uniformization (see ``point_availability``).
        A nested RBD, whose crews are its own, comes in beside them at its
        own rate of failing.

        Parameters
        ----------
        t : float or array-like
            The windows' lengths (one count for each).
        working_nodes : Collection[Hashable], optional
            Nodes that always work, and never fail, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed, by default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``); both give the
            same result.
        state : dict or str, optional
            Start from the components' current states rather than new:
            ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD, or ``"stationary"`` for every component
            in its long-run state. A component left out starts new. By
            default None: every component new at 0.

        Returns
        -------
        float or numpy.ndarray
            The expected number of system failures in each window, in
            ``t``'s shape.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``point_availability``.

        Examples
        --------
        One component with failure rate 0.1 and repair rate 1 fails at the
        rate 0.1 while it is up, ``0.1 * (10 / 1.1 + 0.1 / 1.1 ** 2 * (1 -
        exp(-11)))`` times in 10 time units:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {
        ...         "c": {
        ...             "reliability": surv.Exponential.from_params([0.1]),
        ...             "repairability": surv.Exponential.from_params([1.0]),
        ...         }
        ...     },
        ... )
        >>> round(rbd.expected_failures(10.0), 4)
        0.9174
        """
        return _windows.expected_failures(
            self,
            t=t,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
        )

    def expected_events(
        self,
        t,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
    ) -> ExpectedEvents:
        """What the system and each component are expected to do in
        ``[0, t)``, with every component new at 0: exact, with no
        simulation.

        The system's failures are those of ``expected_failures``, and its
        planned outages are counted the same way, from its components'
        preventive maintenance that takes time; its down time is ``t *
        mission_unavailability(t)``. Each component's failures, corrective
        and preventive actions and tests follow from its renewal equation,
        solved on the grid of its point availability (see
        ``point_availability``), and its down time is the
        integral of its unavailability. The maintenance due at exact times
        (at a replacement age, at block times) is counted exactly, and
        maintenance of several components due at the same time takes the
        system down at most once. It is the mean of what ``availability``
        counts in each simulation of the window, and events at ``t`` itself
        fall outside the window, as there.

        A component's corrective actions, at each of which its
        ``repair_cost`` and ``replace_cost`` are charged, are its failures,
        except for hidden failures: those found by a test in the window. A
        nested RBD's failures are its system failures, and its own
        maintenance is not this RBD's to count. A forced node does nothing:
        held working it is never down, held broken it is down throughout.

        Parameters
        ----------
        t : float or array-like
            The windows' lengths.
        working_nodes : Collection[Hashable], optional
            Nodes that always work, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed, by default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``); both give the
            same result.
        state : dict or str, optional
            Start from the components' current states rather than new:
            ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD, or ``"stationary"`` for every component
            in its long-run state. A component left out starts new. By
            default None: every component new at 0.

        Returns
        -------
        ExpectedEvents
            The system's expected failures, planned outages and down time,
            and each component's expected failures, corrective and
            preventive actions, tests and down time: floats for one window,
            arrays in ``t``'s shape for several.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``point_availability``.

        Examples
        --------
        A pump that wears out, replaced at 600 hours in about 7 (a planned
        outage), over a year:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {
        ...         "p": {
        ...             "reliability": surv.Weibull.from_params([1000, 2.5]),
        ...             "repairability": surv.LogNormal.from_params([3, 0.5]),
        ...             "preventive": {
        ...                 "interval": 600.0,
        ...                 "duration": surv.Weibull.from_params([8, 3]),
        ...             },
        ...         }
        ...     },
        ... )
        >>> year = rbd.expected_events(8760.0)
        >>> round(year.system_failures, 3), round(year.node_preventive["p"], 3)
        (3.706, 11.275)
        >>> round(year.system_planned_outages, 3)  # each replacement
        11.275
        """
        return _windows.expected_events(
            self,
            t=t,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
        )

    def expected_events_by_window(
        self,
        ends=None,
        *,
        width: Optional[float] = None,
        count: Optional[int] = None,
        state=None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> EventsByWindow:
        """The work expected in each of a run of consecutive windows from
        the system's state now: how many replacements, repairs and tests
        each component has in each window, and how many failures and
        planned outages the system has.

        A planner building next year's work and budget asks exactly this:
        "in each of the next twelve windows of 730 hours, what is due?"
        Each window's number is its own (not a running total), exact, with
        no simulation: the difference of
        [`expected_events`][repyability.RepairableRBD.expected_events] at
        the window's two ends, which add up over windows. Give the
        windows' ``ends`` (uneven windows are fine), or a ``width`` and a
        ``count``. The first window starts now.

        A component's task and the system's outage are different counts:
        a task done while the system is already down (a hidden failure
        found earlier, say) causes no new outage.

        Parameters
        ----------
        ends : array-like, optional
            The windows' end times from now, increasing.
        width : float, optional
            Instead of ``ends``: the length of each window.
        count : int, optional
            Instead of ``ends``: how many windows of ``width``.
        state : dict or str, optional
            Where the components are now, as for
            [`expected_events`][repyability.RepairableRBD.expected_events].
        working_nodes : list, optional
            As for `expected_events`.
        broken_nodes : list, optional
            As for `expected_events`.
        method : str, optional
            As for `expected_events`.

        Returns
        -------
        EventsByWindow
            The windows and each count in each (arrays); a hair below 0
            from numerics, in a window with nothing in it, is shown as 0.

        Raises
        ------
        ValueError, NotImplementedError
            As for `expected_events`, or if the windows are not given
            properly.

        Examples
        --------
        See [`EventsByWindow`][repyability.EventsByWindow].
        """
        return _window_report.expected_events_by_window(
            self,
            ends,
            width,
            count,
            state,
            working_nodes,
            broken_nodes,
            method,
        )

    def cost_by_window(
        self,
        ends=None,
        *,
        width: Optional[float] = None,
        count: Optional[int] = None,
        state=None,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        engine: str = "auto",
        levels=(10.0, 50.0, 90.0),
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> CostByWindow:
        """What the system costs in each of a run of consecutive windows
        from its state now, and how much that can vary.

        A budget starts from the plant as it is, and needs each window's
        own spend, not the running total, and what could happen in it. The
        mean of each window is exact (the difference of
        [`expected_cost`][repyability.RepairableRBD.expected_cost] at its
        ends), or the simulations' own where ``expected_cost`` refuses the
        diagram. The spread is simulated, as a spread must be, from one
        seeded set of histories cut at every window's end, so the windows
        are of the same histories: a simulation's cost in a window is its
        cost to the window's end less its cost to the window's start. Give
        a ``seed`` for a repeatable answer.

        Costs usually come in steps (a replacement at a fixed price), so
        percentiles can hide that most windows cost exactly one amount:
        read the outcomes (``outcomes(window)``) and the chance of
        exceeding a budget (``probability_above(budget)``) too.

        Parameters
        ----------
        ends : array-like, optional
            The windows' end times from now, increasing.
        width : float, optional
            Instead of ``ends``: the length of each window.
        count : int, optional
            Instead of ``ends``: how many windows of ``width``.
        state : dict or str, optional
            Where the components are now, as for
            [`expected_cost`][repyability.RepairableRBD.expected_cost].
        mc_samples : int, optional
            The number of simulations, as for
            [`cost`][repyability.RepairableRBD.cost].
        seed : int, optional
            The random seed, as for `cost`. By default None: one seed
            drawn from numpy's global random number generator for every
            window's run, so the windows still share their histories.
        engine : str, optional
            The simulation engine, as for `cost`.
        levels : array-like, optional
            The percentiles to report, by default 10, 50 and 90.
        working_nodes : list, optional
            As for `expected_cost`.
        broken_nodes : list, optional
            As for `expected_cost`.
        method : str, optional
            As for `expected_cost`.

        Returns
        -------
        CostByWindow
            The mean, exact where it can be, the simulations' own mean and
            standard error, every simulation's cost in each window, and the
            percentiles.

        Examples
        --------
        See [`CostByWindow`][repyability.CostByWindow].
        """
        return _window_report.cost_by_window(
            self,
            ends,
            width,
            count,
            state,
            mc_samples,
            seed,
            engine,
            levels,
            working_nodes,
            broken_nodes,
            method,
        )

    def maintenance_effect(
        self,
        t: Optional[float] = None,
        *,
        state=None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: Optional[str] = None,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        engine: str = "auto",
    ) -> MaintenanceEffect:
        """What the plan does: how much of the downtime and lost production
        is planned and how much is from failures, and the failures,
        downtime and cost the plan saves against running to failure.

        The system is down *unplanned* when it would still be down with
        every planned task, test and shut in progress finished: its
        structure, with every block in planned work counted as up, is down.
        Its *planned* downtime is the rest, down only because blocks are in
        planned work (preventive maintenance or a test of a working unit
        that takes time, or a shut). A block that has failed (in a repair,
        waiting for a crew, or failed unseen until a test finds it) is down
        unplanned. Lost production splits the same way, and a block's own
        downtime cost by its own state. Running to failure is the same
        diagram with no planned work: no ``"preventive"`` task, no
        shutdowns, no maintenance groups; its tests of hidden failures
        kept, as a test does not avoid failures. See the guide's
        [planned and unplanned
        downtime](../guide/system-maintenance.md#planned-and-unplanned-downtime).

        Parameters
        ----------
        t : float, optional
            The window, ``[0, t)`` from the components' ``state``. By
            default None: the long run, each value per unit time.
        state : dict, optional
            ``{node: NodeState}``, the components' states at 0 (see
            [`point_availability`][repyability.RepairableRBD.point_availability]),
            for a window. Without planned work a component in its
            maintenance now is taken as up, as new.
        working_nodes : list, optional
            Nodes held working throughout.
        broken_nodes : list, optional
            Nodes held failed throughout.
        method : {None, "exact", "simulate"}, optional
            By default exact (numerical) where both diagrams' values and
            the split are, and otherwise simulated over a window;
            ``"exact"`` refuses rather than simulate, and ``"simulate"``
            simulates. The long run is exact or refused.
        mc_samples : int, optional
            Simulated: the simulations of each diagram, by default 10,000.
        seed : int, optional
            Simulated: seeds both diagrams' simulations alike.
        engine : str, optional
            Simulated: the engine, as for
            [`availability`][repyability.RepairableRBD.availability].

        Returns
        -------
        MaintenanceEffect
            The split, the values with the plan and without it, and their
            differences.

        Raises
        ------
        NotImplementedError
            In the long run, or with ``method="exact"``, if the exact
            methods cannot work it out (see ``analysis_routes()``).

        Examples
        --------
        See [`MaintenanceEffect`][repyability.MaintenanceEffect].
        """
        return _unplanned.maintenance_effect(
            self,
            t,
            state=state,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            mc_samples=mc_samples,
            seed=seed,
            engine=engine,
        )

    def expected_cost(
        self,
        t,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
        *,
        discount_rate: float = 0.0,
    ) -> ExpectedCost:
        """The expected cost of running the system for ``t``, from new:
        exact, with no simulation.

        Each category is its events' expected number over ``[0, t)`` (see
        ``expected_events``) times its mean cost, as ``cost`` charges them:
        ``repair_cost`` and ``replace_cost`` at each corrective action, the
        preventive cost at each preventive replacement, the inspection cost
        at each test, ``downtime_cost`` over each component's expected down
        time, ``downtime_cost_rate`` over the system's, and a maintenance
        group's set-up cost once per stop (each failure or replacement of a
        member, those at one instant one stop). It is the mean that
        ``cost`` estimates by simulation, with its distribution;
        ``total_cost`` is the long-run approximation, exact only over a
        window long compared with the components' cycles. As ``t`` grows
        this approaches ``expected_cost_rate() * t`` plus a constant, of the
        early years from new.

        Every cost is optional, and a cost given as a distribution enters
        through its mean. Only this RBD's own costs count, not those inside
        a nested ``RepairableRBD``. With nothing priced, not even an
        acquisition cost (see ``has_costs``), there is no cost model to
        evaluate, and this refuses; with an acquisition cost alone every
        category is 0, exactly.

        With a ``discount_rate`` ``r`` each value is its present value,
        the costs discounted continuously from when they fall:
        ``integral from 0 to t of exp(-r s) dC(s)``, ``C`` the expected
        cost from new, worked out by parts, ``exp(-r t) C(t) + r *
        integral from 0 to t of exp(-r s) C(s) ds``, the integral by
        Gauss-Kronrod quadrature on pieces halved until the total has
        settled. It is the exact form of ``total_cost``'s
        discounted value, which spends the long-run rate from the start:
        the early years, which count most, are those that differ from it.
        The acquisition cost, at the start, is not discounted.

        Parameters
        ----------
        t : float or array-like
            The windows' lengths.
        working_nodes : Collection[Hashable], optional
            Nodes that always work: they incur no corrective, preventive,
            inspection or downtime cost, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed: they incur no corrective cost, but
            their own downtime cost throughout, by default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``); both give the
            same result.
        state : dict or str, optional
            Start from the components' current states rather than new:
            ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD, or ``"stationary"`` for every component
            in its long-run state. A component left out starts new. By
            default None: every component new at 0.
        discount_rate : float, optional
            The continuous discount rate per unit time of the component
            models, as for ``total_cost``, by default 0 (undiscounted).

        Returns
        -------
        ExpectedCost
            The expected cost of each window, by category and component,
            with the acquisition cost beside it: present values with a
            ``discount_rate``.

        Raises
        ------
        ValueError
            If nothing is priced, not even an acquisition cost (see
            ``has_costs``; as ``routes.Refused``), or as for
            ``point_availability``.
        NotImplementedError
            As for ``point_availability``.

        Examples
        --------
        A pump bought for 20,000, failing on average every 1000 hours,
        repaired in 10 at 500 per repair, with lost production at 100 per
        hour, owned for a year:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {
        ...         "p": {
        ...             "reliability": surv.Exponential.from_params([1e-3]),
        ...             "repairability": surv.Exponential.from_params([0.1]),
        ...             "repair_cost": 500.0,
        ...             "acquisition_cost": 20000.0,
        ...         }
        ...     },
        ...     downtime_cost_rate=100.0,
        ... )
        >>> year = rbd.expected_cost(8760.0)
        >>> round(year.mean), round(year.total)
        (13000, 33000)
        >>> round(rbd.total_cost(8760.0))  # at the long-run rate
        33010

        Owned for ten years at 7% a year, from new and at the long-run rate:

        >>> import math
        >>> r = math.log(1.07) / 8760  # per hour
        >>> round(rbd.expected_cost(87600.0, discount_rate=r).total)
        114528
        >>> round(rbd.total_cost(87600.0, discount_rate=r))
        114538
        """
        return _windows.expected_cost(
            self,
            t=t,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
            discount_rate=discount_rate,
        )

    def expected_npv(
        self,
        horizon,
        *,
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        periods=None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
        retire_at=None,
        retired=None,
        salvage=None,
        rate_sensitivity: bool = False,
        escalation: Optional[Dict[Hashable, float]] = None,
        rates: str = "nominal",
        inflation: Optional[float] = None,
    ) -> ExpectedNPV:
        """The expected net present value of running the system for
        ``horizon``, from new or from a state: what it earns while it
        works, less what it costs, each counted at what it is worth now.
        Exact, with no simulation.

        In plain terms: a cost or an earning ``t`` from now counts for
        ``exp(-discount_rate * t)`` of itself. By the linearity of
        averages, the expected present value of a cost charged at events
        is its price times the discounted expected number of events, and of
        a value earned per unit time the discounted expected time up. So
        the answer needs only what ``expected_cost`` and
        ``point_availability`` already give exactly: costs are those of
        ``expected_cost(discount_rate=...)``, each event discounted at its
        own time (a block replacement or a test at its exact time, not in
        the middle of a period), and the value is ``value_rate`` times the
        integral of ``exp(-discount_rate * t)`` times the system's point
        availability. The acquisition cost is paid at the start. It is the
        average over the ways the failures could fall: its spread needs a
        simulation.

        The equivalent annual cost (``eac``) is the steady cost per unit
        of time over the horizon worth the same as all the costs, so plans
        of different horizons compare. With no discounting it is the total
        cost over the horizon divided by it, which, over a horizon long
        compared with the components' cycles, approaches
        ``expected_cost_rate`` (plus the acquisition cost spread over the
        horizon).

        The result has a cash-flow table by period, category and
        component, each amount with its present value and undiscounted, to
        apply your own tax or financial-year conventions: the periods are
        stretches of the model's time (dates are for the caller).

        Parameters
        ----------
        horizon : float
            The length of time to value, more than 0, in the component
            models' unit.
        discount_rate : float, optional
            The continuous discount rate per unit time of the component
            models, as for ``total_cost``, by default 0 (undiscounted):
            for an annual rate ``i`` with models in hours,
            ``math.log(1 + i) / 8760``.
        value_rate : float or ValueSchedule, optional
            What the system earns per unit time while it works, at least
            0, by default 0 (costs alone); or a
            [`ValueSchedule`][repyability.ValueSchedule] of steps in
            model time.
        periods : int or array-like, optional
            The periods of the cash-flow table: a number of equal periods
            across the horizon, or the increasing ends of the periods, the
            last the horizon. By default one period.
        working_nodes : Collection[Hashable], optional
            Nodes that always work, as for ``expected_cost``, by default
            None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed, as for ``expected_cost``, by
            default None.
        method : str, optional
            Evaluate the structure function from the minimal path sets
            (``"p"`` or ``"paths"``, the default) or the cut sets (``"c"``
            or ``"cuts"``); both give the same result.
        state : dict or str, optional
            Start from the components' current states rather than new, as
            for ``expected_cost``. By default None: every component new at
            0.
        retire_at : float or dict, optional
            Retire the system at this time, more than 0 and no later than
            the horizon: nothing is earned or spent after it, and the
            equivalent annual cost is over the time to it. By default
            None: it runs to the horizon. A dict ``{node: t}`` retires
            those units alone (a unit's own ``retire_at`` in a diagram of
            several does too): from ``t`` the unit is held as
            ``retired`` says, its own costs stop, the system's go on
            (its downtime and value as the diagram without the unit),
            and its salvage is credited at ``t``. The units must not be
            tied to the others (no shared crews, maintenance group,
            common cause or shutdown).
        retired : str or dict, optional
            What a unit retired alone is taken as from its retirement:
            ``"failed"`` (the default: removed, its paths lost) or
            ``"junction"`` (always working, its paths kept); a dict of
            one for each node.
        salvage : float or dict, optional
            What is left is worth at the end (the retirement, or the
            horizon), credited then and discounted from there: a number
            for the system, or a dict of a number for each component (and
            for None, the system); negative for a cost of disposal. A
            component's may be a function of the age of its unit in
            service (taking an array of ages; in operating time, for one
            with a ``"duty"``), for a plain component from new: its
            expected value over that age, a unit down then credited
            nothing. By default None.
        rate_sensitivity : bool, optional
            Also work out how the NPV moves with the discount rate,
            ``d npv / d r`` (the result's ``rate_sensitivity``), with an
            estimate of its error: by Richardson's extrapolation of
            differences of the NPV on steps of the rate of ``0.01`` and
            ``0.02`` over the time valued (central, or one-sided from a
            rate below the larger step), four more valuations. By default
            False.
        escalation : dict, optional
            A growth rate per unit time (continuous, of either sign) for
            some streams, by cost category (``"repair"``, ``"replace"``,
            ``"preventive"``, ``"inspection"``, ``"component_downtime"``,
            ``"system_downtime"``, ``"setup"``, ``"shutdown"``,
            ``"crews"``), by component (over its categories), or
            ``"value"`` and ``"salvage"``: an amount at ``t`` is its price
            today times ``exp(g t)``, so it is discounted at the rate less
            its growth. The acquisition cost is paid at 0. By default
            None: every price as it is.
        rates : str, optional
            ``"nominal"`` (the default) or ``"real"``: what
            ``discount_rate`` and the growths are in.
        inflation : float, optional
            With ``rates="real"``, the continuous inflation per unit time:
            every amount is made nominal (the rate and each stream's
            growth take it too), which leaves the present values as they
            are and makes the undiscounted ones nominal.

        Returns
        -------
        ExpectedNPV
            The net present value, its value and cost, the equivalent
            annual cost, the undiscounted totals, the cost by category and
            component, and the cash-flow table.

        Raises
        ------
        ValueError
            If ``horizon``, ``discount_rate``, ``value_rate`` or
            ``periods`` is invalid; if nothing is priced and there is no
            ``value_rate`` (as ``routes.Refused``); if ``retire_at`` is
            past the horizon or a ``salvage`` is not a finite number or a
            function of age; or as for ``expected_cost``.
        NotImplementedError
            As for ``point_availability`` and ``expected_cost``; for a
            salvage by age of a component that is not a plain one from
            new.

        Examples
        --------
        A pump earning 10 per hour while it works, failing on average
        every 1000 hours, repaired in 10 at 500 per repair, bought for
        20,000, valued over 5 years of 8,760 hours at 8% a year:

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {
        ...         "p": {
        ...             "reliability": surv.Exponential.from_params([1e-3]),
        ...             "repairability": surv.Exponential.from_params([0.1]),
        ...             "repair_cost": 500.0,
        ...             "acquisition_cost": 20000.0,
        ...         }
        ...     },
        ... )
        >>> r = math.log(1.08) / 8760  # per hour
        >>> result = rbd.expected_npv(
        ...     5 * 8760.0, discount_rate=r, value_rate=10.0, periods=5
        ... )
        >>> round(result.npv), round(result.value), round(result.cost)
        (321975, 359974, 37999)
        >>> round(result.eac * 8760)  # per year
        9155
        >>> len(result.cash_flows)
        11

        How much a point more on the annual rate would take off it:

        >>> result = rbd.expected_npv(
        ...     5 * 8760.0, discount_rate=r, value_rate=10.0,
        ...     rate_sensitivity=True,
        ... )
        >>> step = math.log(1.09) / 8760 - r
        >>> round(result.rate_sensitivity * step)
        -7376
        """
        return _npv.expected_npv(
            self,
            horizon,
            discount_rate=discount_rate,
            value_rate=value_rate,
            periods=periods,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
            retire_at=retire_at,
            retired=retired,
            salvage=salvage,
            rate_sensitivity=rate_sensitivity,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )

    def npv_distribution(
        self,
        horizon,
        *,
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        hurdle: Optional[float] = None,
        tail: float = 0.1,
        engine: str = "auto",
        state=None,
        contract=None,
        escalation=None,
        rates: str = "nominal",
        inflation=None,
    ) -> NPVDistribution:
        """The net present value of each of many simulated runs of the
        system over ``horizon``, and their spread: percentiles, the chance
        of ending below a hurdle, and the average of the worst runs
        (CVaR). Simulated.

        In plain terms:
        [`expected_npv`][repyability.RepairableRBD.expected_npv] is the
        average over every way the failures could fall, and hides
        the risk; this simulates the runs themselves. Each run is a history
        of [`simulate_timelines`][repyability.RepairableRBD.simulate_timelines]
        (the same simulations, by seed), priced with the diagram's own
        costs: each failure its repair and replace costs, each planned
        outage its preventive cost, each component's and the system's
        time down their downtime costs, each discounted at the time it
        fell (``exp(-discount_rate * t)``), less the value earned while
        the system was up, and the acquisition costs paid at the start.
        A shutdown's cost is charged at each of its starts; a component
        it holds off line is not charged for the hold, and what happens
        to it in the shut (a failure, an opportunistic renewal) is
        charged as anywhere else. A plan's own ``"retire_at"`` ends the
        runs there, and its own ``"salvage"`` (a number) is credited to
        every run at the end, as ``expected_npv`` credits them. The
        runs' mean estimates ``expected_npv``'s value, within its
        confidence interval. It
        works for diagrams the exact methods refuse (repair crews with
        other lives, maintenance groups, scheduled covariates,
        opportunistic renewals at shutdowns), as the simulation does.

        A cost charged at an event the histories do not record (a
        standby group's units' failures, tests and inspections, planned
        replacements that take no time, a calendar policy's prices, a
        maintenance group's set-up) is not left out: the
        method refuses the diagram, naming it. A cost given as a
        distribution is charged at its mean (``priced_at_mean``).

        Parameters
        ----------
        horizon : float
            The length of time to value, more than 0, in the component
            models' unit.
        discount_rate : float, optional
            The continuous discount rate per unit time, as for
            ``expected_npv``, by default 0.
        value_rate : float or ValueSchedule, optional
            What the system earns per unit time while it works, at least
            0, by default 0 (costs alone); or a
            [`ValueSchedule`][repyability.ValueSchedule] of steps in
            model time, each up span earning each step's rate over its
            part of it.
        mc_samples : int, optional
            The number of runs, by default 10,000.
        seed : int, optional
            Seeds the runs, as for ``simulate_timelines``: the runs are
            its simulations with this seed, on either engine. By default
            one is drawn from numpy's global RNG (``np.random.seed`` makes
            it repeatable), and kept in the result.
        hurdle : float, optional
            A value the NPV must reach: the result gives the share of runs
            below it. By default None.
        tail : float, optional
            The share of the worst runs ``cvar`` averages, more than 0 and
            at most 1, by default 0.1.
        engine : str, optional
            ``"auto"`` (the default), ``"python"`` or ``"numba"``, as for
            ``simulate_timelines``; the runs are the same on each.
        state : dict, optional
            Start from the components' current states rather than new, as
            for ``simulate_timelines``. By default every component new.
        contract : AvailabilityContract, optional
            Terms that pay on the system's availability in each period
            (or their ``to_dict()``): each run's penalty or bonus in each
            period, from the share of the period the system was up in
            that run, paid at the period's end and added to its NPV as a
            category of its own (``contract_samples``). By default None.
        escalation : dict, optional
            A growth rate per unit time for some streams, by cost
            category, component, ``"value"`` (or ``"salvage"``), as for
            ``expected_npv``: an amount at ``t`` is its price times
            ``exp(g t)``. By default None.
        rates : str, optional
            ``"nominal"`` (the default) or ``"real"``, as for
            ``expected_npv``.
        inflation : float, optional
            With ``rates="real"``, the continuous inflation per unit time,
            as for ``expected_npv``.

        Returns
        -------
        NPVDistribution
            Each run's NPV, value and cost; the mean with
            ``mean_interval()``, the value and cost split as in
            ``ExpectedNPV``, ``p10``/``p50``/``p90`` (``percentile`` and
            ``percentile_interval`` for others), the chance below the
            hurdle and ``cvar``.

        Raises
        ------
        ValueError
            If ``horizon``, ``discount_rate``, ``value_rate``, ``hurdle``,
            ``tail``, ``mc_samples`` or ``engine`` is invalid; if nothing
            is priced and there is no ``value_rate`` (as
            ``routes.Refused``); or as for ``simulate_timelines``.
        NotImplementedError
            If a cost is charged at events the histories do not record,
            naming it; if a component has a salvage by age (of its unit
            in service), or one of several components retires; or as for
            ``simulate_timelines``.

        Examples
        --------
        A pump earning 10 per hour while it works, repaired at 500 a
        failure and bought for 20,000, over 5 years at 8% a year: the
        spread around ``expected_npv``'s 321,975:

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {
        ...         "p": {
        ...             "reliability": surv.Exponential.from_params([1e-3]),
        ...             "repairability": surv.Exponential.from_params([0.1]),
        ...             "repair_cost": 500.0,
        ...             "acquisition_cost": 20000.0,
        ...         }
        ...     },
        ... )
        >>> r = math.log(1.08) / 8760  # per hour
        >>> runs = rbd.npv_distribution(
        ...     5 * 8760.0, discount_rate=r, value_rate=10.0, mc_samples=2000,
        ...     seed=1, hurdle=320_000,
        ... )
        >>> round(runs.mean), round(runs.p10), round(runs.p90)
        (322045, 317651, 326267)
        >>> round(runs.probability_below_hurdle, 3), round(runs.cvar)
        (0.268, 315980)
        """
        return _npv_runs.npv_distribution(
            self,
            horizon,
            discount_rate=discount_rate,
            value_rate=value_rate,
            mc_samples=mc_samples,
            seed=seed,
            hurdle=hurdle,
            tail=tail,
            engine=engine,
            state=state,
            contract=contract,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )

    def compare_npv(
        self,
        other: "RepairableRBD",
        horizon,
        *,
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        contract=None,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        confidence: float = 0.95,
        engine: str = "auto",
        state=None,
        escalation=None,
        rates: str = "nominal",
        inflation=None,
    ) -> NPVComparison:
        """How much more this plan is worth than ``other``, run by run:
        both simulated on the same random numbers, the distribution of
        the difference in their net present values. Simulated.

        In plain terms: a choice between two plans (another maintenance
        interval, a spare, a second pump) is about the difference, and
        the difference is what this pins down. Both plans' runs are
        [`npv_distribution`][repyability.RepairableRBD.npv_distribution]'s,
        from one seed, and a component in the same place in both (the
        same node name, and the same names down through nested RBDs)
        draws the same random numbers in both, as for
        [`compare`][repyability.RepairableRBD.compare]: the same
        failures and repairs where it is modelled the same way, matching
        ones where it is not. Each run's difference then comes from how
        the plans differ rather than from chance, so its mean is known
        far more precisely than either plan's NPV. Identical plans differ
        by exactly 0 in every run.

        Parameters
        ----------
        other : RepairableRBD
            The plan to compare with.
        horizon : float
            The length of time to value, as for ``npv_distribution``.
        discount_rate : float, optional
            The continuous discount rate per unit time, by default 0.
        value_rate : float or ValueSchedule, optional
            What either system earns per unit time while it works (a
            number or a [`ValueSchedule`][repyability.ValueSchedule]),
            by default 0.
        contract : AvailabilityContract, optional
            Terms that pay on availability, applied to both plans, as for
            ``npv_distribution``. By default None.
        mc_samples : int, optional
            The number of runs of each plan, by default 10,000.
        seed : int, optional
            Seeds both plans' runs; by default one is drawn from numpy's
            global RNG (``np.random.seed`` makes it repeatable), and kept
            in the result.
        confidence : float, optional
            The confidence level of the mean difference's interval, by
            default 0.95.
        engine : str, optional
            ``"auto"`` (the default), ``"python"`` or ``"numba"``, as for
            ``simulate_timelines``.
        state : dict, optional
            The components' states at the start, in both plans, as for
            ``simulate_timelines``. By default every component new.
        escalation : dict, optional
            A growth rate per unit time for some streams, by cost
            category, component, ``"value"`` (or ``"salvage"``), as for
            ``expected_npv``: an amount at ``t`` is its price times
            ``exp(g t)``. By default None.
        rates : str, optional
            ``"nominal"`` (the default) or ``"real"``, as for
            ``expected_npv``.
        inflation : float, optional
            With ``rates="real"``, the continuous inflation per unit time,
            as for ``expected_npv``.

        Returns
        -------
        NPVComparison
            Each run's difference (this plan's NPV less the other's),
            their mean with a confidence interval, the chance the other
            plan is better, the standard error two independent runs would
            have given, and both plans' ``NPVDistribution``.

        Raises
        ------
        ValueError
            If an argument is invalid, or as for ``npv_distribution``.
        TypeError
            If ``other`` is not a ``RepairableRBD``.
        NotImplementedError
            If a plan's runs cannot be priced from their histories (as for
            ``npv_distribution``), or a plan's components draw numbers
            that cannot be matched with the other's (a model sampled its
            own way), naming them.

        Examples
        --------
        A pump earning 10 an hour while it works, repaired in 10 hours on
        average, against the same pump repaired in 5, over a year at 8%:

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> def pump(mttr):
        ...     return RepairableRBD(
        ...         [("s", "p"), ("p", "t")],
        ...         {
        ...             "p": {
        ...                 "reliability": E([1e-3]),
        ...                 "repairability": E([1 / mttr]),
        ...                 "repair_cost": 500.0,
        ...             }
        ...         },
        ...     )
        >>> r = math.log(1.08) / 8760
        >>> gain = pump(5.0).compare_npv(
        ...     pump(10.0), 8760.0, discount_rate=r, value_rate=10.0,
        ...     mc_samples=2000, seed=1,
        ... )
        >>> round(gain.mean), round(gain.interval.standard_error, 1)
        (393, 4.9)

        Two independent runs of the same size would have pinned it down
        ten times less precisely:

        >>> round(gain.independent_standard_error, 1)
        52.7
        """
        return _npv_runs.compare_npv(
            self,
            other,
            horizon,
            discount_rate=discount_rate,
            value_rate=value_rate,
            contract=contract,
            mc_samples=mc_samples,
            seed=seed,
            confidence=confidence,
            engine=engine,
            state=state,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )

    def least_spend_for_downtime(
        self,
        horizon: float,
        limit: float,
        *,
        level: float = 0.95,
        objective: str = "var",
        measure: str = "hours",
        downtime: str = "all",
        redundancy: Optional[Mapping] = None,
        intervals: Optional[Mapping] = None,
        inspections: Optional[Mapping] = None,
        upgrades: Optional[Mapping] = None,
        max_units: Optional[Mapping] = None,
        crews: Optional[Mapping] = None,
        call_out: Any = None,
        budget: Optional[float] = None,
        value_rate: float = 0.0,
        confidence: float = 0.95,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        engine: str = "auto",
        uncertainty: Any = None,
        n_draws: int = 100,
        spares: Optional[Mapping] = None,
        units: Optional[Mapping] = None,
    ):
        """The least spend that keeps a bad run's downtime under
        ``limit``: "I want to be 95% sure I don't lose more than this on
        downtime over the horizon; what is the least I need to pay?".
        Simulated.

        In plain terms: the target is the system's downtime over ``horizon``,
        in hours or its cost (each hour down at the ``downtime_cost_rate`` and
        ``value_rate``), all of it or only the unplanned part (``downtime=``).
        A design meets the limit when an upper confidence bound on the
        downtime's quantile at ``level`` (``objective="var"``, an order
        statistic, exact) or on the mean of the worst share beyond it
        (``"cvar"``, approximate) is under it. The levers are each at their own
        price, and spend is unbounded unless ``budget`` is given:
        ``redundancy`` (copies of a node in parallel with it, at a price each),
        ``intervals`` (a node's preventive interval, through the candidates
        given, at its tasks' expected cost), ``inspections`` (a node's test
        interval, likewise), ``upgrades`` (a better life from the start, at a
        price per unit), ``crews`` (repair crews more, at a price each and
        their salaries), ``call_out`` (a call-out crew's contract, through
        those given, at its expected fees and time engaged) and ``spares``
        (spares more on a node's shelf, at a holding price each: every
        design is then run with the shelf, a repair that finds it empty
        waiting for a spare to arrive). A group of units
        (standby, load-sharing or identical) is one node: its copy is a second
        group in parallel. The search takes, step by step, the move that lowers
        the bad run's downtime most per extra spend, every design on the same
        seed, until one meets the limit. Then it tries every design that may
        be cheaper, where there are no more than 200: the answer is the
        cheapest there is, and the result's ``cheapest`` is True. With more,
        ``cheapest`` is False, and a cheaper design may have been missed: cap
        the levers (``max_units``), or give fewer. If the
        levers stop short, ``stopped`` says what stopped them (the budget,
        their caps, or planned task downtime no lever lowers). Every design
        reports both its planned and its unplanned downtime, the mean and the
        quantile at ``level``, in hours and in cost. The guide's "Downtime you
        can be sure of" explains.

        Parameters
        ----------
        horizon : float
            The length of time valued, more than 0.
        limit : float
            The downtime (hours, or cost) a bad run must stay under.
        level : float, optional
            The share of runs that must stay under it, by default 0.95.
        objective : str, optional
            ``"var"`` (the default) or ``"cvar"``.
        measure : str, optional
            ``"hours"`` (the default) or ``"cost"``.
        downtime : str, optional
            ``"all"`` (the default) or ``"unplanned"``.
        redundancy : dict, optional
            ``{node: price of a copy}``: the nodes that may be given
            copies in parallel. A copy is fed as its node is and feeds what
            it feeds, so beside a node that feeds a vote it has a vote of
            its own (a copy of one of a 2-out-of-3 vote's makes it
            2-out-of-4, as a train's does in ``allocate_redundancy``).
        intervals : dict, optional
            ``{node: intervals to try, in order}`` for nodes with a
            preventive task.
        inspections : dict, optional
            ``{node: test intervals to try, in order}`` for nodes with an
            ``"inspection"``, each at its tests' expected cost.
        upgrades : dict, optional
            ``{node: offer or list of offers, tried in order}``, each
            offer ``{"reliability": better life, "cost": price per
            unit}``: the node's units have the better life from the
            start, at the price for each (the copies too). With ``"at":
            t``, the upgrade is made at ``t`` (the spec's own
            ``"upgrade"``): the unit in service then is replaced, and
            every unit put in from then on has the better life; its price
            is paid whether or not a run reaches ``t``.
        units : dict, optional
            ``{node: {"price": p, "max": m}}`` for a node that is a group
            of units (standby, load-sharing or identical): one unit more
            inside the group at each step, at ``p`` each (a copy of the
            group has them too), up to ``m`` more (by default no bound).
        max_units : dict, optional
            ``{node: most copies}``; by default none.
        crews : dict, optional
            Repair crews more than ``repair_crews``, which the diagram
            must have: ``{"price": p, "max": m}``, ``p`` what each crew
            more costs over the horizon besides its salary at the
            ``crew_cost_rate`` (by default 0; one of the two must be more
            than 0) and ``m`` the most crews more (by default none).
        call_out : dict or list of dict, optional
            Call-out contracts to try, in order, each as the diagram's
            ``call_out`` takes (a fee or a rate more than 0), which needs
            ``repair_crews``; by default none.
        budget : float, optional
            The most the levers may cost; by default no bound.
        value_rate : float, optional
            The value lost per unit time down, added to the
            ``downtime_cost_rate`` for ``measure="cost"``, by default 0.
        confidence : float, optional
            The level of the bound, by default 0.95.
        mc_samples : int, optional
            Each design's runs, by default 2,000.
        seed : int, optional
            Seeds every design's runs; by default one is drawn from
            numpy's global RNG (``np.random.seed`` makes it repeatable),
            and kept.
        engine : str, optional
            ``"auto"``, ``"python"`` or ``"numba"``, as for
            ``availability``.
        uncertainty : bool or dict, optional
            Take the fitted models' uncertainty in: True for every fitted
            model, or the inputs as ``expected_npv_uncertainty`` takes
            them. Each design is run over ``n_draws`` draws of the
            models, ``mc_samples`` runs shared among them and pooled (the
            same draws for every design), and the result's
            ``uncertainty`` says so; the bound is then approximate. By
            default None: the models are taken as known.
        n_draws : int, optional
            The draws of the models with ``uncertainty``, by default 100,
            at most ``mc_samples``.
        spares : dict, optional
            ``{node: {"price": p, "lead_time": L, "max": m, "stock": s,
            "repairs": r}}``: a shelf of spares for the node, from ``s``
            held (by default 0) up to ``m`` more (by default no bound),
            in place of the node's own shelf (its spec's ``"spares"``),
            whose stock, lead time and ``"repairs"`` are the defaults of
            ``s``, ``L`` and ``r`` (``L`` is needed without one),
            each more at ``p`` (its holding cost over the horizon). Each
            spare used is reordered at once and arrives ``L`` later, and a
            repair that finds the shelf empty waits for it. A replacement
            takes a spare (a failure repaired as new, a group's unit
            failures); a failure repaired imperfectly takes one only with
            ``"repairs": True``. The node's copies draw on its shelf. "How
            many spares to hold to be 95% sure a bad year loses under 100
            hours" is this lever alone; the stock is the design's
            ``spares``. Simulated in Python (the compiled engine refuses a
            shelf); a task put off for a spare, a test's repair and a
            crew's job wait for it as ``spares_stock(method="simulate")``
            says.

        Returns
        -------
        DowntimeRiskResult
            ``met``, the ``design`` (the cheapest that meets the limit, or
            the best found), the ``frontier``, and ``floor`` and
            ``stopped`` when the limit is not met.

        Raises
        ------
        ValueError
            If an argument is invalid, or a lever's node cannot take it.
        NotImplementedError
            If a redundancy node is in a maintenance or common-cause
            group, or as for ``availability``.

        Examples
        --------
        A pump down about 5% of the time, 50 hours a repair: a second
        pump at 5,000 keeps a bad year's downtime under 100 hours:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> pump = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {"p": {"reliability": E([1e-3]),
        ...            "repairability": E([0.02])}},
        ... )
        >>> found = pump.least_spend_for_downtime(
        ...     8760.0, 100.0, redundancy={"p": 5000.0},
        ...     mc_samples=1000, seed=1,
        ... )
        >>> found.met, found.design.copies, found.design.spend
        (True, {'p': 1}, 5000.0)
        """
        return _downtime_risk.least_spend_for_downtime(
            self,
            horizon,
            limit,
            level=level,
            objective=objective,
            measure=measure,
            downtime=downtime,
            redundancy=redundancy,
            intervals=intervals,
            inspections=inspections,
            upgrades=upgrades,
            max_units=max_units,
            crews=crews,
            call_out=call_out,
            budget=budget,
            value_rate=value_rate,
            confidence=confidence,
            mc_samples=mc_samples,
            seed=seed,
            engine=engine,
            uncertainty=uncertainty,
            n_draws=n_draws,
            spares=spares,
            units=units,
        )

    def best_switch_time(
        self,
        covariates,
        value_rates,
        horizon,
        *,
        discount_rate: float = 0.0,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        scan: int = 11,
        engine: str = "auto",
        state=None,
        escalation=None,
        rates: str = "nominal",
        inflation=None,
    ) -> SimulatedSwitchTime:
        """The best time to switch blocks of the system from one way of
        running them to another (a load, a speed, a temperature): the
        switch time that maximises the simulated net present value of the
        whole system. Simulated.

        In plain terms: running harder can earn more but wears the
        blocks out faster. Each block in ``covariates`` runs on a
        covariate schedule (a regression life, see the guide's [load
        schedule](../guide/condition-based.md#is-it-worth-running-hot)
        section); it runs at its first row of covariates until the switch
        and at its second after, and the system earns the first of
        ``value_rates`` per unit of time up before the switch and the
        second after. Switching at 0 runs the second way from the start,
        and at the horizon never switches; the answer says which time is
        best, and how sure it is better than each end
        (``difference_interval``). For one unit the same question is
        worked out numerically by
        [`best_switch_time`][repyability.best_switch_time].

        Each candidate switch time is the diagram with those schedules,
        simulated and priced as
        [`npv_distribution`][repyability.RepairableRBD.npv_distribution]
        prices its runs, every candidate from the same seed (common
        random numbers), so the differences between candidates are much
        less noisy than their values. The NPV is scanned at ``scan``
        times from 0 to the horizon and at 6 more between the best's
        neighbours; the scan is returned to audit the answer, as the NPV
        need not have one peak. The other blocks run as the diagram says.

        Parameters
        ----------
        covariates : dict
            For each block that switches, its two rows of covariates:
            before the switch and after (two numbers for a model with one
            covariate), e.g. ``{"pump": [[60.0], [85.0]]}``. Each must be a
            block built on a covariate schedule (its spec's
            ``"covariates"``), which this replaces.
        value_rates : array_like
            What the system earns per unit of time up before the switch,
            and after, each at least 0.
        horizon : float
            The length of time to value, more than 0, in the component
            models' unit.
        discount_rate : float, optional
            The continuous discount rate per unit time, as for
            ``expected_npv``, by default 0.
        mc_samples : int, optional
            The runs at each switch time, by default 1,000.
        seed : int, optional
            Seeds the runs; every switch time's runs share it. By default
            one is drawn from numpy's global RNG (``np.random.seed`` makes
            it repeatable), and kept in the result.
        scan : int, optional
            The switch times scanned from 0 to the horizon, ends included,
            at least 3, by default 11.
        engine : str, optional
            ``"auto"`` (the default), ``"python"`` or ``"numba"``, as for
            ``simulate_timelines``.
        state : dict, optional
            Start from the components' current states rather than new, as
            for ``simulate_timelines``.
        escalation : dict, optional
            A growth rate per unit time for some streams, by cost
            category, component, ``"value"`` (or ``"salvage"``), as for
            ``expected_npv``: an amount at ``t`` is its price times
            ``exp(g t)``. By default None.
        rates : str, optional
            ``"nominal"`` (the default) or ``"real"``, as for
            ``expected_npv``.
        inflation : float, optional
            With ``rates="real"``, the continuous inflation per unit time,
            as for ``expected_npv``.

        Returns
        -------
        SimulatedSwitchTime
            The best switch time, its choice and mean NPV, the NPVs of
            never switching and of switching at once, the runs of each,
            and the scan.

        Raises
        ------
        ValueError
            If no block runs on a covariate schedule (as
            ``routes.Refused``); if a block in ``covariates`` does not, or
            its rows, ``value_rates``, ``horizon``, ``discount_rate``,
            ``mc_samples``, ``scan`` or ``engine`` is invalid; or as for
            ``npv_distribution``.
        NotImplementedError
            As for ``npv_distribution``.

        Examples
        --------
        A pump whose life wears out (Weibull, under proportional hazards
        on its load), replaced at 80 a failure, run hot (load 1.5, earning
        1.5 an hour) or cool (load 1, earning 1) over 200 hours. Running
        hot while it is new and then cool beats either way throughout:

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rng = np.random.default_rng(3)
        >>> load = np.repeat([1.0, 2.0], 40)
        >>> x = 100.0 * rng.weibull(3.0, load.size) / load**2
        >>> model = surv.WeibullPH.fit(x, Z=load[:, None])
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": model,
        ...             "repairability": surv.Exponential.from_params([1.0]),
        ...             "replace_cost": 80.0,
        ...             "covariates": surv.StepSchedule.from_changepoints(
        ...                 [0.0], [[1.0]]
        ...             ),
        ...         }
        ...     },
        ... )
        >>> best = rbd.best_switch_time(
        ...     {"pump": [[1.5], [1.0]]}, [1.5, 1.0], 200.0,
        ...     mc_samples=200, seed=1, scan=5,
        ... )
        >>> best.choice, round(best.switch_time, 1)
        ('switch', 28.6)
        >>> round(best.npv), round(best.switch_at_once_npv)
        (52, 46)
        >>> round(best.never_switch_npv)
        -27
        >>> gain = best.difference_interval("switch at once")
        >>> round(gain.lower, 1), round(gain.upper, 1)
        (2.2, 9.1)
        """
        return _switch_runs.best_switch_time(
            self,
            covariates,
            value_rates,
            horizon,
            discount_rate=discount_rate,
            mc_samples=mc_samples,
            seed=seed,
            scan=scan,
            engine=engine,
            state=state,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )

    def plan_vs_actual(
        self,
        timelines,
        now,
        horizon,
        *,
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        periods=None,
        method: str = "p",
        state=None,
        start_state=None,
        escalation=None,
        rates: str = "nominal",
        inflation=None,
    ) -> PlanVsActual:
        """A plan against what happened: the plan's expected cash flows so
        far beside those the outage log implies, where the two differ, and
        the plan valued again from the components' states now. Exact, with
        no simulation.

        In plain terms: "we have had ``now`` on this plan; how does what
        actually happened compare with what we expected, and what is the
        plan worth now?" The expected side is
        [`expected_npv`][repyability.RepairableRBD.expected_npv]'s
        cash-flow table to ``now``. The actual side prices the log with the
        diagram's own costs: each failure its repair and replace costs, each
        planned outage its preventive cost, each component's and the
        system's time down their downtime costs, and the system's time up
        its value, each discounted at the time it fell (a rate over a span
        exactly). The variance is the actual less the expected; a positive
        one is in your favour. What the log does not determine is compared
        on neither side and listed, with the reason, in ``not_compared``.

        The rest of the horizon is valued from the components' states now:
        those given in ``state``, and the others read off their logs where
        the diagram's rules let it (a unit renewed at each repair, or
        replaced at an age or on a block or inspection calendar by
        maintenance that takes time); otherwise refused, naming the
        component. What falls at ``now`` itself falls in the rest: a
        replacement due then is still to be done, or has begun where the
        log has an outage that starts then. See the guide's [plan against
        what happened](../guide/costs.md#a-plan-against-what-happened).

        Parameters
        ----------
        timelines : Mapping
            ``{component: Timeline}``: every component's outage log, from 0
            (the start of the plan) to ``now``, its planned outages flagged
            (see [`Timeline`][repyability.Timeline] and
            ``Timeline.from_outages``; one that starts at ``now`` is
            ``(now, None)``). A nested RBD's log is its system's.
        now : float
            The end of the logs, more than 0 and at most ``horizon``.
        horizon : float
            The plan's horizon, as for ``expected_npv``.
        discount_rate : float, optional
            The continuous discount rate per unit time, as for
            ``expected_npv``, by default 0.
        value_rate : float or ValueSchedule, optional
            What the system earns per unit time while it works (a number
            or a [`ValueSchedule`][repyability.ValueSchedule] of steps on
            the plan's clock), by default 0.
        periods : int or array-like, optional
            The periods of the tables over the whole horizon, as for
            ``expected_npv``; a period that ``now`` falls in is split in
            two there (and the periods numbered again). By default one
            period to ``now`` and one after it.
        method : str, optional
            ``"p"`` (the default) or ``"c"``, as for ``expected_npv``.
        state : dict, optional
            ``{component: NodeState}`` for the components whose state now
            is known otherwise, or not given by their logs (a nested RBD
            takes its components' states): once an outage that its log has
            start at ``now`` has begun. By default every component's
            state is read off its log.
        start_state : dict, optional
            The components' states at the start of the plan, as for
            ``expected_npv``'s ``state``. By default every component new.
        escalation : dict, optional
            A growth rate per unit time for some streams, by cost
            category, component, ``"value"`` (or ``"salvage"``), as for
            ``expected_npv``: an amount at ``t`` is its price times
            ``exp(g t)``. By default None.
        rates : str, optional
            ``"nominal"`` (the default) or ``"real"``, as for
            ``expected_npv``.
        inflation : float, optional
            With ``rates="real"``, the continuous inflation per unit time,
            as for ``expected_npv``.

        Returns
        -------
        PlanVsActual
            The expected, actual and variance tables to ``now``, what is
            not compared and why, the states used, the plan and the rest
            from now, and the plan's value then and now.

        Raises
        ------
        ValueError
            If ``now`` or ``horizon`` is invalid or ``now`` is past the
            horizon; if a log is missing, is not for a component, does not
            end at ``now``, starts unlike ``start_state`` or has a planned
            outage of a component with nothing planned that takes it off
            line; or as for ``expected_npv``.
        TypeError
            If ``timelines`` is not a mapping of Timeline objects, or
            ``state`` or ``start_state`` is not a dict.
        NotImplementedError
            If a component's state now is not given by its log and not in
            ``state``; if one is upgraded, replaced at the times of a plan
            or on a duty plan that changes, whose clock the rest from now
            would start again; or as for ``expected_npv``.

        Examples
        --------
        A pump that failed twice in its first year, valued over five:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD, Timeline
        >>> rbd = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {
        ...         "p": {
        ...             "reliability": surv.Exponential.from_params([1e-3]),
        ...             "repairability": surv.Exponential.from_params([0.1]),
        ...             "repair_cost": 500.0,
        ...         }
        ...     },
        ... )
        >>> log = Timeline.from_outages([(3000, 3010), (7000, 7030)], 8760)
        >>> result = rbd.plan_vs_actual({"p": log}, 8760.0, 5 * 8760.0)
        >>> round(result.expected_so_far), round(result.actual_so_far)
        (-4337, -1000)
        >>> result.states["p"]
        NodeState(age=1730.0, alive=True)
        """
        _shutdowns.refuse(self, "plan_vs_actual")
        return _plan_actual.plan_vs_actual(
            self,
            timelines,
            now,
            horizon,
            discount_rate=discount_rate,
            value_rate=value_rate,
            periods=periods,
            method=method,
            state=state,
            start_state=start_state,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )

    def value_now(
        self,
        history,
        now,
        horizon,
        *,
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        method: str = "p",
        start_state=None,
        escalation=None,
        rates: str = "nominal",
        inflation=None,
    ) -> ValueNow:
        """What a plan is worth now, given what has happened since it
        began, and what each thing that happened did to its value. Exact,
        with no simulation.

        In plain terms: "the pump failed, we paid more than we had planned
        for the repair, and we have put its overhaul off by a month; what is
        the plan worth now, and how much of the change is due to each?" The
        value is what has been spent and earned so far, plus what the rest
        is expected to be worth from how the components are now. It goes
        from its value as the plan was made to its value now a step at a
        time: each event, and the time between events, with what it did to
        the value, which add up to the whole change exactly. Time in which
        nothing fails is worth something: the failures the plan expected in
        it did not happen.

        How the components are follows from the history: a unit is as old
        as the time since it was put into service (or as its last reading
        says), and its next planned replacement is where the plan has it
        unless the history moved it or left it out. Nothing is stored: give
        the whole history each time. See the guide's [value kept
        current](../guide/costs.md#a-plans-value-kept-current).

        Parameters
        ----------
        history : list of PlanEvent
            What has happened since the plan's start: each a
            [`PlanEvent`][repyability.PlanEvent], or a dict of its fields,
            in any order (those at one time as they came). Empty for
            nothing.
        now : float
            The time now, on the plan's clock (its start is 0), in the
            models' unit of time.
        horizon : float
            The plan's horizon, as for ``expected_npv``, after ``now``.
        discount_rate : float, optional
            The continuous discount rate per unit time, as for
            ``expected_npv``, by default 0.
        value_rate : float or ValueSchedule, optional
            What the system earns per unit time while it works (a number
            or a [`ValueSchedule`][repyability.ValueSchedule] of steps on
            the plan's clock), by default 0.
        method : str, optional
            ``"p"`` (the default) or ``"c"``, as for ``expected_npv``.
        start_state : dict, optional
            The components' states at the start of the plan, as for
            ``expected_npv``'s ``state``. By default every component new.
        escalation : dict, optional
            A growth rate per unit time for some streams, as for
            ``expected_npv``. By default None. (It is the plan's prices'
            and not that of money an event says was paid.)
        rates : str, optional
            ``"nominal"`` (the default) or ``"real"``, as for
            ``expected_npv``.
        inflation : float, optional
            With ``rates="real"``, the continuous inflation per unit time,
            as for ``expected_npv``.

        Returns
        -------
        ValueNow
            The value now, what it is made of, each event's effect and the
            effect of the time between them, and the states the rest was
            valued from.

        Raises
        ------
        ValueError
            If ``now`` or ``horizon`` is invalid, or ``now`` is not before
            the horizon; if an event is after ``now``, is of no component,
            or cannot have happened (the restoration of a component that is
            up, say); or as for ``expected_npv``.
        TypeError
            If ``history`` is not a list of events, or ``start_state`` is
            not a dict.
        NotImplementedError
            If a history of events does not say how a component is: one
            with standby units, hidden failures, imperfect repairs, stages
            or a repair crew to wait for, one replaced on condition or in a
            common-cause group, a ``MarkovComponent`` or a nested RBD; or
            if the diagram has a clock that the rest would start again (as
            for ``plan_vs_actual``), shutdowns or a group with a set-up
            cost. Value the rest from the states now with
            ``expected_npv(state=)`` instead.

        Examples
        --------
        A pump bought for 2,000, that fails once in 1,000 h on average and
        is replaced for 500 when it does, over 5,000 h. It failed at 800 h,
        and that time cost 620:

        >>> import surpyval as surv
        >>> from repyability import PlanEvent, RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([1e-3]),
        ...             "repairability": "instant",
        ...             "replace_cost": 500.0,
        ...             "acquisition_cost": 2000.0,
        ...         }
        ...     },
        ... )
        >>> history = [PlanEvent(800, "failed", "pump", paid=620)]
        >>> value = rbd.value_now(history, 2000, 5000)
        >>> round(value.plan_npv), round(value.npv)
        (-4500, -4120)
        >>> for line in value.lines:
        ...     what = line.event.what if line.event else "time passed"
        ...     print(f"{line.at:g} h: {what}, {line.effect:+.0f}")
        800 h: time passed, +400
        800 h: failed, -620
        2000 h: time passed, +600
        """
        _shutdowns.refuse(self, "value_now")
        return _value_now.value_now(
            self,
            history,
            now,
            horizon,
            discount_rate=discount_rate,
            value_rate=value_rate,
            method=method,
            start_state=start_state,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )

    def next_actions(
        self,
        history,
        now,
        horizon,
        *,
        defer_by=(),
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        method: str = "p",
        start_state=None,
        escalation=None,
        rates: str = "nominal",
        inflation=None,
    ) -> NextActions:
        """What each component's next planned replacement is worth now: done
        at once, when it is due, later, or not at all. Exact, with no
        simulation.

        In plain terms: "the pump's overhaul is due in 200 h; is it better
        done now while we are here, left for a while, or dropped?" Each
        choice is valued as
        [`value_now`][repyability.RepairableRBD.value_now] values the event
        that records it, with every other component as planned: what it does
        to the value of the rest of the plan. So the ``saving`` of a choice
        is the effect that its event will have on the plan's value if it is
        taken now.

        Parameters
        ----------
        history : list of PlanEvent
            What has happened since the plan's start: each a
            [`PlanEvent`][repyability.PlanEvent], or a dict of its fields,
            in any order (those at one time as they came). Empty for
            nothing.
        now : float
            The time now, on the plan's clock (its start is 0), in the
            models' unit of time.
        horizon : float
            The plan's horizon, as for ``expected_npv``, after ``now``.
        defer_by : float or array-like, optional
            How long to put the replacement off by, from when it is due:
            one choice for each. By default none.
        discount_rate : float, optional
            The continuous discount rate per unit time, as for
            ``expected_npv``, by default 0.
        value_rate : float or ValueSchedule, optional
            What the system earns per unit time while it works (a number
            or a [`ValueSchedule`][repyability.ValueSchedule] of steps on
            the plan's clock), by default 0.
        method : str, optional
            ``"p"`` (the default) or ``"c"``, as for ``expected_npv``.
        start_state : dict, optional
            The components' states at the start of the plan, as for
            ``expected_npv``'s ``state``. By default every component new.
        escalation : dict, optional
            A growth rate per unit time for some streams, as for
            ``expected_npv``. By default None. (It is the plan's prices'
            and not that of money an event says was paid.)
        rates : str, optional
            ``"nominal"`` (the default) or ``"real"``, as for
            ``expected_npv``.
        inflation : float, optional
            With ``rates="real"``, the continuous inflation per unit time,
            as for ``expected_npv``.

        Returns
        -------
        NextActions
            For each component in service with a planned replacement at an
            age or on block dates: replacing as planned, now, deferred by
            each of ``defer_by``, and skipping it, each with its value and
            its saving against the plan; and the best of them.

        Raises
        ------
        ValueError
            If ``now`` or ``horizon`` is invalid, or ``now`` is not before
            the horizon; if an event is after ``now``, is of no component,
            or cannot have happened (the restoration of a component that is
            up, say); if ``defer_by`` is not more than 0; if no component
            has a planned replacement; or as for ``expected_npv``.
        TypeError
            If ``history`` is not a list of events, or ``start_state`` is
            not a dict.
        NotImplementedError
            If a history of events does not say how a component is: one
            with standby units, hidden failures, imperfect repairs, stages
            or a repair crew to wait for, one replaced on condition or in a
            common-cause group, a ``MarkovComponent`` or a nested RBD; or
            if the diagram has a clock that the rest would start again (as
            for ``plan_vs_actual``), shutdowns or a group with a set-up
            cost. Value the rest from the states now with
            ``expected_npv(state=)`` instead.

        Examples
        --------
        A part that lasts any time up to 1,000 h, replaced at 800 h for 100,
        and for 1,000 when it fails first. It is 600 h old, with 400 h of
        the plan left:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "part"), ("part", "t")],
        ...     {
        ...         "part": {
        ...             "reliability": surv.Uniform.from_params([0, 1000]),
        ...             "repairability": "instant",
        ...             "replace_cost": 1000.0,
        ...             "preventive": {"interval": 800.0, "cost": 100.0},
        ...         }
        ...     },
        ... )
        >>> choices = rbd.next_actions([], 600, 1000, defer_by=100)
        >>> for choice in choices.actions["part"]:
        ...     print(f"{choice.kind}: {choice.saving:+.0f}")
        replace: +0
        now: +245
        defer: -181
        skip: -393
        >>> choices.best["part"].kind
        'now'
        """
        _shutdowns.refuse(self, "next_actions")
        return _value_now.next_actions(
            self,
            history,
            now,
            horizon,
            defer_by=defer_by,
            discount_rate=discount_rate,
            value_rate=value_rate,
            method=method,
            start_state=start_state,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )

    @contextmanager
    def _sharing_curves(self):
        """Within it, the curves ``_availability_curves`` builds are kept
        and shared, so that an analysis asking for several exact values
        builds each node's curve once (#185): keyed by the node, the
        horizon, the stages followed and its state, a curve that counts its
        events serving one that need not. Out of it, every call builds its
        own, so that a change to the diagram or its models is taken."""
        if self._curve_memo is not None:
            yield
            return
        self._curve_memo = {}
        try:
            yield
        finally:
            self._curve_memo = None

    @contextmanager
    def _keeping_curves(self):
        """Within it, a curve ``_availability_curves`` builds is kept, and
        stands for building it again when the same one is asked for: the
        same node, horizon, stages followed, state and counting of its
        events. Unlike ``_sharing_curves``, no curve serves another
        request, so every value is the one found without it, to the last
        bit: for an analysis that asks the same curves of this diagram
        again and again, or of diagrams rebuilt with one lever moved,
        which are given those of the units they share
        (``_curves._kept_for``); and the curves that are built share what
        they work out of the same models (``keeping_times``). Out of it,
        every call builds its own."""
        if self._curve_keep is not None:
            yield
            return
        self._curve_keep = {}
        try:
            with keeping_times():
                yield
        finally:
            self._curve_keep = None

    @_long_run.follows_upgrades
    def capacity_distribution(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> CapacityDistribution:
        """The exact long-run distribution of the system's capacity.

        Each node carries its ``capacity`` (given when the RBD was built)
        while it is up, at one level or several, and nothing while it is
        down; the system's capacity is the most that can flow through the
        nodes that are up from the input to the output. A node given no
        capacity limits nothing, unless its model has capacities of its own:
        a degrading component spends its up time in its stages in
        proportion to their mean times (by the renewal-reward theorem), and
        a nested RBD with capacities brings its own long-run
        distribution. The probability of each level is the long-run fraction of
        time the system spends at it; the capacity is positive exactly when
        the system is up, so the fraction of time it is positive is
        [`mean_availability`][repyability.RepairableRBD.mean_availability].
        With three pumps of half the demand each, one down costs nothing
        and two cost half the output.

        Exact, with no simulation: worked out from each node's long-run
        availability as ``mean_availability`` is (see
        [`RBD.system_capacity`][repyability.RBD.system_capacity]), and
        averaged over the schedules of components inspected or replaced on
        a calendar, which are down together more often than independent
        ones would be. With limited ``repair_crews``, it is averaged over
        the states of the crews' Markov chain instead (see
        ``mean_availability``).

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always being up, by default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being down, by default None.

        Returns
        -------
        CapacityDistribution
            The capacities the system can have, and the long-run fraction of
            time at each. Its ``meets(demand)`` is the fraction of time the
            capacity meets a demand, ``mean()`` the average capacity, and
            ``delivered_fraction(demand)`` the fraction of the demand
            delivered: the production availability.

        Raises
        ------
        ValueError
            If no node has a capacity, or as for ``mean_availability``.
        NotImplementedError
            As for ``mean_availability``, or if a degrading component is
            maintained or inspected on a schedule.

        Examples
        --------
        Three pumps of 50 each, each up 10 / 11 of the time, against a
        demand of 100:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([0.1]),
        ...     "repairability": surv.Exponential.from_params([1.0]),
        ... }
        >>> plant = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("s", "c"),
        ...      ("a", "t"), ("b", "t"), ("c", "t")],
        ...     {"a": pump, "b": pump, "c": pump},
        ...     capacity={"a": 50, "b": 50, "c": 50},
        ... )
        >>> capacity = plant.capacity_distribution()
        >>> capacity.levels.tolist()
        [0.0, 50.0, 100.0, 150.0]
        >>> round(capacity.meets(100), 4)  # at least two up
        0.9767
        >>> round(capacity.delivered_fraction(100), 4)
        0.988
        >>> round(capacity.mean, 2)  # 150 * 10 / 11
        136.36
        """
        _shutdowns.refuse(self, "capacity_distribution")
        return _repairable_capacity.capacity_distribution(
            self, working_nodes=working_nodes, broken_nodes=broken_nodes
        )

    def point_capacity(
        self,
        x,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        state=None,
    ) -> CapacityDistribution:
        """The distribution of the system's capacity at each time ``x``,
        with every component new at 0: exact, with no simulation.

        It is ``capacity_distribution`` at a time rather than in the long
        run: the components fail and are repaired independently, so each
        is up at ``t`` with its point availability (see
        ``point_availability``), and the system's capacity distribution is
        the same exact computation at those (see
        [`RBD.system_capacity`][repyability.RBD.system_capacity]). A node
        with levels while it works is at each with the level's share of its
        availability. A degrading component (a ``DegradingNode`` as its
        reliability) is in each stage with the probability that its first
        unit is, or a unit put into service later is, by its renewals,
        solved on the grid of its availability; a nested RBD with
        capacities brings its own distribution over time. The probability
        of a capacity above 0 is ``point_availability(x)``, and the
        distribution settles at ``capacity_distribution()``;
        ``availability(demand=...)`` estimates its mean by simulation.

        With fewer ``repair_crews`` than components the components are not
        independent: the probability of each capacity is then that of the
        states of the crews' Markov chain at it, followed over time by
        uniformization (see ``point_availability``). The chain takes no
        nested RBD's capacities in, as yet.

        Parameters
        ----------
        x : float or array-like
            Times, from 0 (every component new).
        working_nodes : Collection[Hashable], optional
            Nodes that are always up, by default None. One that takes its
            capacity from its model (a degrading component, a nested RBD)
            is at the levels it is up at, in proportion.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always down, by default None.
        state : dict or str, optional
            Start from the components' current states rather than new:
            ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD, or ``"stationary"`` for every component
            in its long-run state. A component left out starts new. By
            default None: every component new at 0.

        Returns
        -------
        CapacityDistribution
            The capacities the system can have and their probabilities:
            one per level for a scalar ``x``, else one row per level and one
            column per time (``x`` flattened). Its ``meets(demand)``,
            ``mean()`` and ``delivered_fraction(demand)`` are per time.

        Raises
        ------
        ValueError
            If no node has a capacity, or as for ``point_availability``.
        NotImplementedError
            If a degrading component is maintained or inspected on a
            schedule, or as for ``point_availability``.

        Examples
        --------
        Three pumps of 50 each, new at 0, with failure rate 0.1 and repair
        rate 1, each up at ``t`` with probability ``1 / 1.1 + 0.1 / 1.1 *
        exp(-1.1 t)``, against a demand of 100:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([0.1]),
        ...     "repairability": surv.Exponential.from_params([1.0]),
        ... }
        >>> plant = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("s", "c"),
        ...      ("a", "t"), ("b", "t"), ("c", "t")],
        ...     {"a": pump, "b": pump, "c": pump},
        ...     capacity={"a": 50, "b": 50, "c": 50},
        ... )
        >>> capacity = plant.point_capacity([0.0, 1.0, 100.0])
        >>> capacity.levels.tolist()
        [0.0, 50.0, 100.0, 150.0]
        >>> capacity.meets(100).round(4).tolist()  # at least two up
        [1.0, 0.9894, 0.9767]
        >>> round(plant.capacity_distribution().meets(100), 4)  # long run
        0.9767
        """
        _shutdowns.refuse(self, "point_capacity")
        return _repairable_capacity.point_capacity(
            self,
            x=x,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            state=state,
        )

    def mission_capacity(
        self,
        t,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        state=None,
    ) -> CapacityDistribution:
        """The distribution of the system's capacity over ``[0, t]``, with
        every component new at 0: the expected fraction of the window it
        spends at each level. Exact, with no simulation.

        It is the mean of ``point_capacity`` over the window, integrated as
        ``mission_availability`` integrates the availability: by
        Gauss-Legendre quadrature on pieces cut where the components' curves
        bend, and extended exactly past the time they have settled.
        Its ``delivered_fraction(demand)`` is the expected fraction of the
        demand delivered over the window, the production availability of a
        contract period from new, which ``availability(demand=...)``
        estimates by simulation as ``delivered_fraction``; ``meets(demand)``
        is the expected fraction of the window the capacity meets the
        demand, and ``mean()`` the average capacity. As ``t`` grows it
        approaches ``capacity_distribution()``.

        Parameters
        ----------
        t : float or array-like
            The windows' lengths (one distribution for each).
        working_nodes : Collection[Hashable], optional
            Nodes that are always up, by default None (see
            ``point_capacity``).
        broken_nodes : Collection[Hashable], optional
            Nodes that are always down, by default None.
        state : dict or str, optional
            Start from the components' current states rather than new:
            ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD, or ``"stationary"`` for every component
            in its long-run state. A component left out starts new. By
            default None: every component new at 0.

        Returns
        -------
        CapacityDistribution
            The capacities and the expected fraction of each window spent
            at each: one per level for a scalar ``t``, else one row per
            level and one column per window (at a window of 0, the
            distribution at 0).

        Raises
        ------
        ValueError, NotImplementedError
            As for ``point_capacity``.

        Examples
        --------
        The three pumps above over 10 time units, against a demand of 100:
        more than in the long run, as every pump starts up.

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([0.1]),
        ...     "repairability": surv.Exponential.from_params([1.0]),
        ... }
        >>> plant = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("s", "c"),
        ...      ("a", "t"), ("b", "t"), ("c", "t")],
        ...     {"a": pump, "b": pump, "c": pump},
        ...     capacity={"a": 50, "b": 50, "c": 50},
        ... )
        >>> round(plant.mission_capacity(10.0).delivered_fraction(100), 4)
        0.9896
        >>> round(plant.capacity_distribution().delivered_fraction(100), 4)
        0.988
        """
        _shutdowns.refuse(self, "mission_capacity")
        return _repairable_capacity.mission_capacity(
            self,
            t=t,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            state=state,
        )

    def delivery(
        self,
        demand,
        t: Optional[float] = None,
        *,
        storage: Optional[dict] = None,
        state=None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: Optional[str] = None,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        engine: str = "auto",
    ) -> Delivery:
        """What the system delivers against a demand that varies over time,
        and by how much it falls short: over a window, or in the long run.

        At every instant the system delivers the lesser of its capacity and
        the demand, so a pump down at night, when little is asked for, may
        cost nothing where the same pump down by day does. The demand is a
        [`DemandSchedule`][repyability.DemandSchedule] of steps, which may
        repeat (a day's or a week's demand), or a number for one that never
        changes.

        Over a window the values are expected ones, worked out from the
        time the system spends at each capacity in each of the demand's
        steps, which is ``mission_capacity``'s, and so exact wherever that
        is; a diagram it refuses (a shelf of spares, crews that work
        shifts, a shutdown) is simulated instead, and the values come with
        their standard errors. In the long run they are worked out from
        ``capacity_distribution`` and each demand's share of the time, or
        refused.

        With a ``storage``, a tank or a buffer stands between two stages of
        the diagram and keeps the second supplied while the first is down,
        until it is empty. That is simulated: each history's level is
        followed from change to change, with nothing approximated between.

        Parameters
        ----------
        demand : DemandSchedule or float
            What is asked for over time, in the capacities' unit. A
            schedule's time runs with the diagram's: its first step starts
            at 0, the start of the window.
        t : float, optional
            The window's length. By default None: the long run, each value
            per unit of time (after the last step of a demand that does not
            repeat, whose last demand stays).
        storage : dict, optional
            A tank between two stages, ``{node: {"size": 500.0, "level":
            250.0}}``: a junction of the diagram (a node given
            ``PerfectReliability``) that all that flows must pass, the most
            it holds (in the capacities' unit times the models' unit of
            time), and what it holds at 0, by default its size. The first
            stage makes all it can, up to its capacity, until the tank is
            full; the second takes what is asked for, up to its own, until
            it is empty. The components of a stage age whether or not it has
            anything to do; with ``"idle_ageing": False`` they age by the
            share of the stage's capacity that is used, so not at all while
            the tank is empty (or full) and the other stage is down. By
            default None: no tank.
        state : dict or str, optional
            Start the window from the components' current states rather than
            new (see ``mission_capacity``); not in the long run.
        working_nodes : Collection[Hashable], optional
            Nodes that are always up, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always down, by default None.
        method : str, optional
            ``"exact"`` to refuse a window that is not worked out, and
            ``"simulate"`` to simulate it whatever it is. By default None:
            worked out where it can be, else simulated.
        mc_samples : int, optional
            Simulated: the number of simulations, by default 10,000.
        seed : int, optional
            Simulated: seeds the simulations, by default None.
        engine : str, optional
            Simulated: the engine, as for ``simulate_timelines``, by default
            ``"auto"``.

        Returns
        -------
        Delivery
            What is demanded, delivered and not, the share of the time the
            demand is met, and how they were found; with a storage, its
            level over time, and the shares of the time it is empty and
            full.

        Raises
        ------
        ValueError
            If no node has a capacity, an argument is not as described, the
            long run is asked for with a ``state`` or simulated, or the
            storage is not at a junction that all that flows passes.
        NotImplementedError
            In the long run (or with ``method="exact"``), as
            ``capacity_distribution`` (or ``mission_capacity``) refuses. In
            the long run too if both the demand and the outages repeat
            (components tested or replaced on a calendar, or whose lives and
            repairs are fixed times), as what is delivered then depends on
            how the two fall together: give a window. Simulated, if a node
            takes its capacity from its model (a degrading component's
            stages, a Markov component's states, a nested RBD's
            capacities). If the demand takes more than 1,000,000 steps in
            the window. And with a storage, in the long run or with
            ``method="exact"``; with more than one; with nodes of several
            capacities or maintenance done in an outage of the system
            (``"system_down"``); and, where ``"idle_ageing"`` is False, with
            components that are more than a life and a repair each on its
            own, or a stage that can carry an unlimited amount.

        Examples
        --------
        Three pumps of 50, new at 0, each failing every 500 hours or so and
        repaired in 20, asked for 60 at night and 140 by day:

        >>> import surpyval as surv
        >>> from repyability import DemandSchedule, RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([1 / 500]),
        ...     "repairability": surv.Exponential.from_params([1 / 20]),
        ... }
        >>> pumps = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("s", "c"),
        ...      ("a", "t"), ("b", "t"), ("c", "t")],
        ...     {"a": pump, "b": pump, "c": pump},
        ...     capacity={"a": 50, "b": 50, "c": 50},
        ... )
        >>> day = DemandSchedule([0.0, 6.0, 22.0], [60, 140, 60], period=24.0)
        >>> year = pumps.delivery(day, 8760.0)
        >>> year.method, round(year.demanded)
        ('exact', 992800)
        >>> round(year.shortfall), round(year.delivered_fraction, 4)
        (27292, 0.9725)
        >>> round(year.time_short, 1)  # hours, nearly all of them by day
        659.6
        >>> round(pumps.delivery(day).met, 4)  # in the long run
        0.9246

        An intake that stops for 10 hours or so every 200, and a filter
        after it, asked for 100 an hour, with nothing between them and with
        a tank that holds five hours' worth:

        >>> from repyability import PerfectReliability
        >>> def lasts(rate):
        ...     return surv.Exponential.from_params([rate])
        >>> works = RepairableRBD(
        ...     [("s", "intake"), ("intake", "tank"), ("tank", "filter"),
        ...      ("filter", "t")],
        ...     {
        ...         "intake": {
        ...             "reliability": lasts(1 / 200),
        ...             "repairability": lasts(1 / 10),
        ...         },
        ...         "tank": PerfectReliability,
        ...         "filter": {
        ...             "reliability": lasts(1 / 900),
        ...             "repairability": lasts(1 / 5),
        ...         },
        ...     },
        ...     capacity={"intake": 130, "filter": 110},
        ... )
        >>> round(works.delivery(100.0, 8760.0).delivered_fraction, 4)
        0.9472
        >>> held = works.delivery(
        ...     100.0, 8760.0, storage={"tank": {"size": 500.0}},
        ...     mc_samples=1000, seed=1,
        ... )
        >>> round(held.delivered_fraction, 3), round(held.empty, 3)
        (0.965, 0.029)
        """
        return _delivery.delivery(
            self,
            demand,
            t,
            storage=storage,
            state=state,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            mc_samples=mc_samples,
            seed=seed,
            engine=engine,
        )

    def _capacity_models(self) -> dict:
        """``{node: model}`` for the nodes with no capacity entry whose model
        has a capacity distribution of its own: a nested ``RepairableRBD``
        with capacities, a component whose reliability is a
        ``DegradingNode``, or a ``MarkovComponent`` with a capacity in
        each state (its working states as a degrading node's stages)."""
        out: Dict[Any, Any] = {}
        for node, component in self.components.items():
            if node in self.capacity:
                continue
            if isinstance(component, RepairableRBD):
                if component._has_capacity():
                    out[node] = component
            elif isinstance(component, MarkovComponent):
                if component.capacity is not None:
                    out[node] = component
            elif isinstance(component.reliability, DegradingNode) or (
                isinstance(component.reliability, MarkovComponent)
                and component.reliability.capacity is not None
            ):
                out[node] = component.reliability
        return out

    def _as_given(self) -> dict:
        """The constructor's arguments for ``spec``: a fitted process
        given as a component's life in place of the life and repair the
        diagram holds it as, whose uncertainty is the process's own (see
        ``_repairable_uncertainty._given_process``)."""
        args = dict(self._init_args)
        components = args["components"] = dict(args["components"])
        for node in self._given_lives:
            process = _repairable_uncertainty._given_process(self, node)
            if process is not None:
                spec = {**components[node], "reliability": process}
                spec.pop("repair", None)
                components[node] = spec
        return args

    #: How many jobs more the repair crews may have, of copies that an
    #: analysis may give the components (``_crews._with_copies``).
    _jobs_to_come: float = 0

    def _crews_couple(self) -> bool:
        """Whether a job waiting for a repair crew can tie different nodes
        together: the crews are limited, and work on more than one node's
        jobs. With a single standby group's units the only jobs, the waiting
        stays inside the group, whose own Markov chain counts the crews (see
        ``_standby_long_run``), and the nodes stay independent; a standby
        pair's too with a delay that is a part of its repairs
        (``_crews._delay_in_repair``). (With any other delay or working
        hours, True: a component's own models and a group's own chain do not
        say them.)"""
        if not _crews._crews_limited(self):
            return False
        owners = {
            key.node if isinstance(key, _Unit) else key
            for key in _crews._crew_served(self)
        }
        if (
            _crews._call_when(self)
            or self.crew_hours is not None
            or (
                self.crew_delay is not None
                and all(
                    _crews._delay_in_repair(self, node) is None
                    for node in owners
                )
            )
        ):
            # A call-out crew ties the jobs together whoever owns them
            # (a standby group's own chain does not count it).
            return True
        return len(owners) > 1 or self._jobs_to_come > 0

    def next_event(self, method="p", sources: Optional[dict] = None):
        """Advance the current simulation to the system's next state change.

        Advanced, event-stepping API, after ``initialize_event_queue``. It
        takes the queued component events in time order, updating each
        component's state and queueing its next event (if before
        ``t_simulation``), until the system changes state, and returns
        that change. It gives a ``RepairableRBD`` the same event API as a
        ``NonRepairable``, so it can be a node of another RBD. Unlike
        ``NonRepairable.next_event``, which returns the time *to* the
        component's next event, this returns the time *of* the change, on
        the simulation's clock.

        When no further change happens before ``t_simulation``, it returns
        ``(t_simulation, current state)`` and discards the queue, so the
        next call raises a ValueError until ``initialize_event_queue`` is
        called again. After each call ``last_change_planned`` says whether
        the change was the start of a planned outage (preventive
        maintenance that takes the system down).

        Parameters
        ----------
        method : str, optional
            Evaluate the system state from the minimal path sets (``"p"``
            or ``"paths"``, the default) or the minimal cut sets (``"c"``
            or ``"cuts"``); both give the same state.
        sources : dict, optional
            Internal: the same ``sources`` given to
            ``initialize_event_queue``. By default None: the components
            themselves.

        Returns
        -------
        tuple[float, bool]
            The time of the change, and the system's new state (True for
            working, False for failed).

        Raises
        ------
        ValueError
            If the event queue has not been initialised, or was used up by
            an earlier call; or if ``method`` is not ``"p"`` or ``"c"``.

        Examples
        --------
        A component that fails exactly 10 hours after each repair, and
        takes exactly 2 hours to repair:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {
        ...         "c": {
        ...             "reliability": surv.ExactEventTime.from_params(10),
        ...             "repairability": surv.ExactEventTime.from_params(2),
        ...         }
        ...     },
        ... )
        >>> rbd.initialize_event_queue(30.0)
        >>> changes = [rbd.next_event()]
        >>> while changes[-1][0] < 30.0:
        ...     changes.append(rbd.next_event())
        >>> changes[:4]
        [(10.0, False), (12.0, True), (22.0, False), (24.0, True)]

        The next failure, at 34, is outside the window, so the last call
        returns the end of the window and the state the system is left in:

        >>> changes[4]
        (30.0, True)
        """
        _shutdowns.require_none(self, _shutdowns.STEPPING)
        return _event_loop.next_event(self, method=method, sources=sources)

    def availability(
        self,
        t_simulation: float,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        mc_samples: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
        *,
        tolerance: Optional[float] = None,
        confidence: float = 0.95,
        max_samples: Optional[int] = None,
        antithetic: bool = False,
        n_jobs: Optional[int] = None,
        demand: Optional[float] = None,
        engine: str = "auto",
        state=None,
        curve_points: Optional[int] = None,
        shard_map: Optional[Callable] = None,
        shard_size: Optional[int] = None,
        control_variate: Optional[bool] = None,
        conditional: Optional[bool] = None,
    ) -> AvailabilityResult:
        """Simulate the system's availability over ``[0, t_simulation]``.

        Runs ``mc_samples`` independent Monte-Carlo (discrete-event)
        simulations of the system from time 0, each starting with every
        component working and new (except ``broken_nodes``), or from the
        components' current ``state``. Each component alternates failure and
        repair independently of the others and of the system state: it
        fails after a time drawn from its reliability model and is
        restored, as good as new, after a time drawn from its repairability
        model. A component under preventive maintenance is also replaced on
        its schedule (see the class docstring), down for the maintenance
        time if it takes any: a planned outage, which counts in every up
        and down time but is not a failure. A nested ``RepairableRBD`` runs
        its own simulation on the same clock, and is down while its system
        is down. The system state is re-evaluated at every component event.

        The result holds the estimated availability over time, the system's
        and every node's total up and down time, the number of system
        failures and restorations, and criticality measures that attribute
        the system's up and down time, failures and restorations to the
        nodes (see [`Criticalities`][repyability.Criticalities]). When
        something is priced (see ``has_costs``), the same simulations also
        accumulate costs, and the result's ``cost`` is a
        [`CostResult`][repyability.CostResult]; otherwise it is None. For
        exact long-run values, use ``mean_availability`` and the other
        steady-state methods.

        When nodes have capacities (see the ``capacity`` argument of the
        class), the same simulations also follow what the system can
        deliver: its capacity after every component event (a failure that
        leaves the system up can still take some of its capacity), the time
        it spends at each capacity, and the fraction of ``demand`` it
        delivers (see
        [`AvailabilityResult`][repyability.AvailabilityResult]). The
        simulation draws only whether each component is up, so a node
        working at several levels counts at each in proportion to its
        probability. Nodes taking their capacity from their models (a
        ``DegradingNode``'s stages, or a nested RBD's capacities) are not
        followed: give them a capacity, or use ``capacity_distribution`` for
        the long run.

        Parameters
        ----------
        t_simulation : float
            Length of the window each simulation covers, in the time unit
            of the component models. Events at or after it are not
            simulated.
        working_nodes : Collection[Hashable], optional
            Nodes held working for the whole window: they never fail. By
            default None.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed for the whole window: they are down from time
            0 and never repaired. By default None.
        method : str, optional
            Evaluate the system state from the minimal path sets (``"p"``
            or ``"paths"``, the default) or the minimal cut sets (``"c"``
            or ``"cuts"``); the results are identical.
        mc_samples : int, optional
            Number of simulations, by default 10_000.
        verbose : bool, optional
            If True, displays a progress bar of the simulations, by default
            False.
        seed : int, optional
            Seed for a reproducible run, by default None. Each random
            quantity -- a component's times to failure, its repair times,
            its maintenance or test times, a cost given as a distribution
            -- is drawn from a stream of its own, named by the component's
            place and the quantity, and seeded from ``seed``: simulation
            ``r`` draws the same numbers however many simulations the run
            has, in however many processes (``n_jobs``), and whichever
            ``engine`` runs it, and one component's draws never depend on
            another's. With None, the seed is a number drawn from numpy's
            global RNG, so seeding that with ``np.random.seed(s)`` makes
            the run the one ``seed=s`` gives; the global RNG is otherwise
            left as it was. Models whose draws cannot be streamed (other
            than surpyval's parametric ones, and the component classes'
            subclasses) draw from the global RNG, seeded afresh for each
            simulation.
        tolerance : float, optional
            Simulate until the mean availability over the window (the
            fraction of it the system is up) is known to within
            ``tolerance`` either side, at ``confidence``: after the first
            ``mc_samples`` simulations, and each further ``mc_samples``, the
            run stops once the half-width of the confidence interval of
            ``result.mean_availability_interval()`` is at most
            ``tolerance``, or ``max_samples`` simulations have run (then
            with a RuntimeWarning). By default None: exactly
            ``mc_samples``. A run that stops after ``n`` simulations gives
            the result of a run of ``mc_samples=n``.
        confidence : float, optional
            The confidence level ``tolerance`` is judged at, by default
            0.95.
        max_samples : int, optional
            The most simulations a run to ``tolerance`` makes, by default
            100 times ``mc_samples``.
        antithetic : bool, optional
            Run the simulations in antithetic pairs, by default False: in
            the second simulation of a pair, each stream (see ``seed``)
            draws ``1 - u`` for every uniform ``u`` it drew in the first, in
            the same order, so a failure or repair that was early in one is
            late in the other. Each simulation is still a correct one, but
            the pair's results are negatively correlated, so their mean
            varies less than two independent simulations': a narrower
            interval for the same ``mc_samples``. The pairs, not the
            simulations, are independent, and the result's intervals are
            worked out from the pairs' means. ``mc_samples`` (and
            ``max_samples``) must be even, and every draw must come from a
            stream (surpyval parametric models), else
            ``NotImplementedError``.
        n_jobs : int, optional
            Run the simulations in parallel on ``n_jobs`` CPUs (-1: all of
            them), by default None: one. The compiled engine runs on that
            many threads; the Python one sends blocks of ``PARALLEL_BLOCK``
            (250) simulations to that many processes, each with a copy of
            the RBD, which pays off for long simulations. The result is the
            same to the last bit for any ``n_jobs``, and without it.
        engine : str, optional
            What runs the simulations: ``"python"``, ``"numba"`` (compiled,
            with numba, an optional dependency: ``pip install
            "repyability[fast]"``) or ``"auto"`` (the default), which
            compiles when numba is installed, the system is one the
            compiled engine simulates, and the run is long enough to pay
            for loading it; it loads the compiled loop from numba's
            cache and never compiles it (minutes, the first time on a
            machine): until [`warm_up`][repyability.warm_up] or a run
            with ``engine="numba"`` has, it runs in Python and says so
            in a warning, once. The engines give the same results to the last
            bit; what the compiled engine does not simulate runs in Python,
            and another package can add an engine of its own (see
            ``repyability.rbd.engines``). See
            [The compiled engine](../guide/simulation.md#the-compiled-engine).
        demand : float, optional
            The demand the delivered fraction is measured against, in the
            capacities' units, when nodes have capacities. By default the
            system's capacity with every component up (at its highest
            level): its design capacity. If that is unlimited, no delivered
            fraction is worked out unless a demand is given.
        state : dict, optional
            Start each simulation from the components' current states
            rather than new: ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), and a nested RBD's own
            such dict for a nested RBD. A component up at an age draws what
            is left of its life given the age, one down draws what is left
            of its repair (or maintenance) given how long it has taken so
            far, from a stream of its own, and its calendar (block
            replacement, inspections) is shifted by its phase; a component
            left out starts new. Such a run is simulated in Python. By
            default None: every component new at 0.
        curve_points : int, optional
            Keep the availability over time on a grid of ``curve_points``
            steps, ``t_simulation * k / curve_points`` for ``k`` from 0,
            rather than at every time a simulated system changed state:
            the simulations count their changes in the grid's steps, so
            the curve costs ``curve_points`` counts however many run, and
            its values at the grid's times are those the full curve takes
            there, exactly (and only there). With capacities, so does the
            capacity curve (``capacity_timeline``), each step's changes
            summed exactly. For a large run, whose full curve has a point
            at every change of every simulation. By default None: the full
            curve. Everything else in the result is the same either way.
        shard_map : callable, optional
            Run the simulations as shards (see ``shards``) through this
            map, wherever it sends them: ``shard_map(run_shard, shards)``
            must give back ``run_shard``'s result for each shard, in any
            order, as ``map`` does. The built-in ``map`` runs them here;
            ``concurrent.futures.ProcessPoolExecutor(...).map`` in other
            processes; Ray's, Dask's or a batch system's on other machines
            (see [Shards](../guide/simulation.md#shards)). The result is the
            same to the last bit; a run to a ``tolerance`` maps a round of
            shards at a time. Each shard is simulated by ``engine`` where it
            runs, and carries the system as JSON, so the system must save
            (``to_dict``). Not with ``n_jobs``: give the map's workers the
            CPUs. By default None.
        shard_size : int, optional
            The simulations to a shard, with ``shard_map``: as ``shards``'
            ``size``, by default as many as make 1024 or more.
        control_variate : bool, optional
            Control the estimate of the mean availability by the system's
            exact twin: the same diagram, its components failing and
            repaired independently, whose mean availability over the
            window is exact, simulated alongside with common random
            numbers. By default None: where the exact methods work out the
            system's expected values over the window, the result's means
            (``mean_availability``, the cost's ``mean`` and breakdowns) and
            their intervals are those values, with no error, the twin
            being the system itself; otherwise they may be
            taken given the modules (see ``conditional``). False forces a
            plain simulation, whose means are the simulations' own. True
            controls the run by the twin, whose values the result's
            ``control_variate`` holds (see
            [`ControlVariate`][repyability.ControlVariate]); every draw must
            then come from a stream (surpyval parametric models). See
            [An exact twin](../guide/simulation.md#an-exact-twin).
        conditional : bool, optional
            Take the expected values given the histories of the dependent
            modules: the nodes whose values over time the exact
            methods do not work out (``analysis_routes`` names them), every
            other node independent of them. Each simulation's expected
            values given its modules' histories are exact, and their mean
            has less variance than the simulations' own. By default None:
            where the system has modules and the exact methods do not take
            it whole, the result's means and their intervals are those
            expected values (see
            [`ConditionalRun`][repyability.ConditionalRun]), the whole
            system simulated as a plain run simulates it. False keeps the
            simulations' own means. True simulates only the modules, for a
            fraction of the work, but each simulation's values are then
            expected values: the cost's ``percentile`` and ``std`` refuse,
            and ``criticalities`` is None. See
            [Conditional runs](../guide/simulation.md#conditional-runs).
        Returns
        -------
        AvailabilityResult
            The availability over time (``timeline``, ``availability``; on
            the grid, with ``curve_points``), the up and down totals summed
            over the simulations, the system
            failure, planned outage and restoration counts, the
            ``criticalities``, the ``cost`` and each simulation's up time
            (``uptimes``); with capacities, also the capacity over time,
            the time at each capacity and the delivered fraction.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets, if ``method`` is not ``"p"`` or
            ``"c"``, or if ``mc_samples``, ``tolerance``, ``confidence``,
            ``max_samples``, ``n_jobs`` or ``engine`` is invalid
            (``mc_samples`` odd with ``antithetic``, ``max_samples`` without
            a tolerance or below ``mc_samples``, ...); or if a ``demand`` is
            not a positive, finite number, or is
            given for an RBD with no capacities; or if ``shard_map`` is not
            callable or comes with ``n_jobs``, or with ``control_variate``
            for a twin other than the system itself, or ``shard_size`` is
            not a whole number at least 1 or comes without ``shard_map``.
        NotImplementedError
            With ``antithetic``, if a component's draws cannot be replayed;
            with capacities, if a node takes its capacity from its model;
            with ``engine="numba"``, if the compiled engine does not
            simulate the system; with ``shard_map``, if the system cannot
            be saved as JSON; with ``control_variate``, if the system has
            no exact twin (a component's model is a probability, or its
            life is simulated) or a draw cannot come from a stream; with
            ``conditional=True``, if the system's other nodes cannot be
            taken exactly given the modules (see ``conditional``).
        ImportError
            With ``engine="numba"``, if numba is not installed.

        Examples
        --------
        Two components in series, each with MTTF 10 and MTTR 1:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> unit = {
        ...     "reliability": surv.Exponential.from_params([0.1]),
        ...     "repairability": surv.Exponential.from_params([1.0]),
        ... }
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit, "b": unit}
        ... )
        >>> result = rbd.availability(t_simulation=50, mc_samples=200, seed=0)
        >>> float(result.timeline[0]), float(result.availability[0])
        (0.0, 1.0)
        >>> float(result.timeline[-1])
        50.0

        The fraction of the window the system was up is close to the
        long-run availability, ``(10 / 11) ** 2`` (over a short window it is
        a little above it on average, as every simulation starts up):

        >>> window = result.n_simulations * result.time_simulated_to
        >>> round(float(result.system_uptime) / window, 4)
        0.832
        >>> round(rbd.mean_availability(), 4)
        0.8264

        In series the system is up only while every node is up:

        >>> oci = result.criticalities.operational_criticality_index
        >>> {node: round(float(v), 4) for node, v in oci.up.items()}
        {'a': 1.0, 'b': 1.0}
        """
        return _runs.availability(
            self,
            t_simulation=t_simulation,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            mc_samples=mc_samples,
            verbose=verbose,
            seed=seed,
            tolerance=tolerance,
            confidence=confidence,
            max_samples=max_samples,
            antithetic=antithetic,
            n_jobs=n_jobs,
            demand=demand,
            engine=engine,
            state=state,
            curve_points=curve_points,
            shard_map=shard_map,
            shard_size=shard_size,
            control_variate=control_variate,
            conditional=conditional,
        )

    def simulate_timelines(
        self,
        t_simulation: float,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        antithetic: bool = False,
        engine: str = "auto",
        n_jobs: Optional[int] = None,
        start: int = 0,
        state=None,
    ) -> "TimelineSimulation":
        """Simulate the system over ``[0, t_simulation]`` and keep each
        simulation's up/down histories as timelines: every component's and
        the system's, with the component that caused each of the system's
        changes. A common-cause group's shared cause fails the members it
        strikes one after another at one instant, each a failure of the
        member's own, so a system failure it makes is the member's whose
        fall took the system down (the last the structure could spare),
        not the group's: ``failures_by_cause`` counts it under that
        member.

        These are the simulations
        [`availability`][repyability.RepairableRBD.availability] runs with
        the same ``seed`` (and options), kept whole rather than added up:
        so any measure of a history can be read off them (the time to the
        first system failure, the longest outage, the outages per year),
        and they merge with other timelines (see
        ``repyability.timelines``). Their histories are the event loop's,
        whichever engine makes them: each simulation's system uptime is
        ``availability``'s to the last bit.

        The event loop records them as it runs, compiled with numba where
        it can (``pip install "repyability[fast]"``), as ``availability``
        runs. On the Python engine, independent components (plain units
        with streamed models, and nested RBDs of them) have their histories
        drawn straight from their streams instead, a batch of simulations
        at once, and the system's merged from theirs (see
        [`RBD.system_timeline`][repyability.RBD.system_timeline]): a
        simulation in which components change at the same instant is run
        in the event loop, which orders them as it does.

        Parameters
        ----------
        t_simulation : float
            The window's end.
        mc_samples : int, optional
            The number of simulations. By default 1,000.
        seed : int, optional
            Seeds the simulations, as for ``availability``. By default
            unseeded.
        working_nodes : collection, optional
            Nodes held working throughout.
        broken_nodes : collection, optional
            Nodes held broken throughout.
        antithetic : bool, optional
            Simulate in antithetic pairs (``mc_samples`` even), as for
            ``availability``. By default False.
        engine : str, optional
            ``"auto"`` (the default), ``"python"`` or ``"numba"``, as for
            ``availability``; ``"auto"`` compiles a run long enough to
            repay loading numba, when it is installed and simulates the
            system. Another package's engine records no histories.
        n_jobs : int, optional
            Run on this many processes (the Python event loop) or threads
            (numba, and the streams), ``-1`` for one per CPU. The histories
            are the same however many. By default one.
        start : int, optional
            The run's first simulation to make: simulations ``start`` to
            ``start + mc_samples - 1`` of the run ``seed`` seeds (so parts
            of one run, made apart, join with ``TimelineSimulation.join``).
            Even with ``antithetic``. By default 0.
        state : dict, optional
            Start from the components' current states rather than new, as
            for ``availability``: ``{node: NodeState}`` (see
            [`NodeState`][repyability.NodeState]), a nested RBD's own such
            dict for a nested RBD. A component down at 0 starts its history
            down, and the system its own in its state then, with no change
            at 0. These are the simulations ``availability(state=...)``
            runs; a component started from a state draws its first life,
            repair or maintenance from a stream of its own, which the event
            loop follows, in Python. By default None: every component new.

        Returns
        -------
        TimelineSimulation
            ``system`` and ``components`` as
            [`Timelines`][repyability.Timelines], one history per
            simulation, and how they were made (``engine``, ``method``).

        Raises
        ------
        ValueError
            If ``t_simulation`` is not a positive, finite time,
            ``mc_samples`` is not a positive integer (even with
            ``antithetic``), a working or broken node is unknown, the input
            or output node, or in both, ``engine`` is not one of those,
            ``start`` is negative (or odd with ``antithetic``), ``start``
            is given without a ``seed``, or a state is not one a
            simulation can start from (see ``availability``).
        NotImplementedError
            If a common-cause group's members are not exponential, are
            held, or start from a state (see ``availability``); with
            ``antithetic``, if a component's draws cannot be replayed; or,
            with ``engine="numba"``, if the compiled engine does not
            simulate the system.
        ImportError
            With ``engine="numba"``, if numba is not installed.

        Examples
        --------
        Two pumps in parallel: how long until the plant first fails, and
        which pump's failure did it:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> unit = {
        ...     "reliability": surv.Weibull.from_params([100, 1.5]),
        ...     "repairability": surv.Exponential.from_params([0.5]),
        ... }
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> runs = rbd.simulate_timelines(1000.0, mc_samples=2000, seed=1)
        >>> bool(runs.system.first_failure.min() > 0)
        True
        >>> sorted(runs.system.failures_by_cause())
        ['a', 'b']

        The same simulations ``availability`` runs:

        >>> result = rbd.availability(1000.0, mc_samples=2000, seed=1)
        >>> bool(np.array_equal(runs.system.uptime, result.uptimes))
        True
        """
        return _runs.simulate_timelines(
            self,
            t_simulation=t_simulation,
            mc_samples=mc_samples,
            seed=seed,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            antithetic=antithetic,
            engine=engine,
            n_jobs=n_jobs,
            start=start,
            state=state,
        )

    def simulate_chunk(
        self,
        t_simulation: float,
        start: int,
        stop: int,
        *,
        seed: int,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        antithetic: bool = False,
        demand: Optional[float] = None,
        engine: str = "auto",
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        state=None,
        curve_points: Optional[int] = None,
        control_variate: Optional[bool] = None,
        conditional: Optional[bool] = None,
    ) -> "SimulationChunk":
        """Run simulations ``start`` to ``stop - 1`` of the run
        ``availability(t_simulation, mc_samples=N, seed=seed, ...)`` makes,
        for any ``N`` of at least ``stop``, and return them as a chunk to
        merge with the run's others.

        Each simulation draws from streams of its own, seeded from ``seed``
        and its position in the run (see
        [Random streams](../guide/simulation.md#random-streams)), so it
        comes out the same wherever and whenever it runs, by either engine,
        in any company. A run can so be split across processes, machines or
        preemptible workers: each runs its chunk, saves it
        (``SimulationChunk.to_json``) and sends it back, and
        ``availability_from_chunks`` merges the chunks into the run's
        [`AvailabilityResult`][repyability.AvailabilityResult]. Chunks of
        simulations ``0`` to ``N - 1`` give the result of
        ``availability(..., mc_samples=N)``, to the last bit: the same
        simulations, so the same per-simulation values and timeline, and
        the same totals, which are kept exactly however the run is cut.

        Parameters
        ----------
        t_simulation : float
            The window each simulation covers, from 0.
        start : int
            The first simulation to run, by its position in the run (from
            0; even with ``antithetic``, so that a chunk holds whole pairs).
        stop : int
            The simulation after the last to run (above ``start``; even with
            ``antithetic``).
        seed : int
            The run's seed, required: chunks of a run share it.
        working_nodes : Collection[Hashable], optional
            Nodes held working, as for ``availability``.
        broken_nodes : Collection[Hashable], optional
            Nodes held broken, as for ``availability``.
        method : str, optional
            ``"p"`` or ``"c"``, as for ``availability``, by default ``"p"``.
        antithetic : bool, optional
            Simulate in antithetic pairs, as for ``availability``, by
            default False.
        demand : float, optional
            A demand on the system's capacity, as for ``availability``.
        engine : str, optional
            ``"auto"``, ``"python"`` or ``"numba"``, as for
            ``availability``: the chunk is the same either way.
        n_jobs : int, optional
            Run the chunk on several CPUs, as for ``availability``.
        verbose : bool, optional
            Show a progress bar, by default False.
        state : dict, optional
            The components' states at the start, as for ``availability``
            (the chunks of a run share it); by default None: new.
        curve_points : int, optional
            Count the curve on a grid, as for ``availability`` (the chunks
            of a run share it): the chunk then holds the grid's counts
            rather than every change. By default None: every change.
        control_variate : bool, optional
            None (the default) or False, as for ``availability``:
            the means the merged result takes, kept with the chunk (the
            chunks of a run share it). The simulations are the same either
            way; False gives the merged result the simulations' own means.
            True, which simulates a twin alongside the system, is not taken
            by a chunk.
        conditional : bool, optional
            None (the default) or False, as for ``availability``, kept with
            the chunk likewise: False leaves the merged result's means the
            simulations' own where no exact ones are taken. True, which
            simulates the modules alone, is not taken by a chunk.

        Returns
        -------
        SimulationChunk
            The simulations' totals, with the run's settings.

        Raises
        ------
        ValueError
            If ``seed`` is None, ``start`` and ``stop`` are not whole
            numbers with ``0 <= start < stop`` (even, with ``antithetic``),
            or the other arguments are invalid, as for ``availability``.
        NotImplementedError
            As for ``availability``.

        See Also
        --------
        shards : The run's simulations as plain data, to run anywhere.

        Examples
        --------
        Two chunks of a run, merged, are the run:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "t")],
        ...     {"a": {"reliability": E([0.1]), "repairability": E([1.0])}},
        ... )
        >>> first = rbd.simulate_chunk(100.0, 0, 300, seed=1)
        >>> rest = rbd.simulate_chunk(100.0, 300, 500, seed=1)
        >>> merged = rbd.availability_from_chunks([first, rest])
        >>> whole = rbd.availability(100.0, mc_samples=500, seed=1)
        >>> bool((merged.uptimes == whole.uptimes).all())
        True
        """
        return _runs.simulate_chunk(
            self,
            t_simulation=t_simulation,
            start=start,
            stop=stop,
            seed=seed,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            antithetic=antithetic,
            demand=demand,
            engine=engine,
            n_jobs=n_jobs,
            verbose=verbose,
            state=state,
            curve_points=curve_points,
            control_variate=control_variate,
            conditional=conditional,
        )

    def shards(
        self,
        t_simulation: float,
        mc_samples: Optional[int] = None,
        *,
        seed: Optional[int] = None,
        size: Optional[int] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        antithetic: bool = False,
        demand: Optional[float] = None,
        engine: str = "auto",
        state=None,
        curve_points: Optional[int] = None,
    ) -> List[bytes]:
        """The run ``availability(t_simulation, mc_samples, seed=seed,
        ...)`` makes, as shards: ranges of its simulations as plain data,
        to run anywhere (see ``repyability.rbd.shards``).

        Each shard is JSON: this system as ``to_dict`` gives it, the run's
        entropy (drawn once, here, from the seed) and settings, and its
        range. ``repyability.run_shard`` runs one in any process, on any
        machine and by any executor (``concurrent.futures``, Ray, Dask, a
        batch system with ``python -m repyability.rbd.shards < shard.json
        > partial.npz``), and gives back its partial, the simulations'
        totals as ``.npz`` bytes; ``availability_from_chunks(partials,
        mc_samples)`` puts them together, in any order, into the run's
        result, to the last bit. ``availability(..., shard_map=...)`` does
        it all through a ``map`` of your choosing.

        Parameters
        ----------
        t_simulation : float
            The window each simulation covers, from 0.
        mc_samples : int, optional
            The run's simulations, by default 10_000.
        seed : int, optional
            The run's seed, by default None: drawn from numpy's global RNG,
            as ``availability`` does.
        size : int, optional
            Simulations to a shard, rounded up to a whole number of the
            run's widest block of draws (see
            [Random streams](../guide/simulation.md#random-streams)), so that
            no two shards draw the same block; by default as many as make
            1024 or more. A shard should run for some seconds, to repay a
            worker's start.
        working_nodes : Collection[Hashable], optional
            Nodes held working, as for ``availability``.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, as for ``availability``.
        method : str, optional
            ``"p"`` or ``"c"``, as for ``availability``.
        antithetic : bool, optional
            Run the simulations in antithetic pairs, as for
            ``availability``: ``mc_samples`` must then be even.
        demand : float, optional
            The demand the delivered fraction is measured against, as for
            ``availability``.
        state : dict, optional
            The components' states at the start, as for ``availability``.
        engine : str, optional
            What runs each shard: as for ``availability``, in the worker,
            by default ``"auto"``.
        curve_points : int, optional
            Count the curve on a grid, as for ``availability``, so that a
            partial carries the grid's counts rather than every change. By
            default None.

        Returns
        -------
        list of bytes
            The shards, in order of their simulations, as JSON.

        Raises
        ------
        ValueError
            If an argument is invalid, as for ``availability`` (with
            ``antithetic``, ``mc_samples`` must be even).
        NotImplementedError
            If this system cannot be saved as JSON (a model that is not a
            surpyval parametric one), as a shard carries it: run it with
            ``availability(..., n_jobs=...)`` instead.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "t")],
        ...     {"a": {"reliability": E([0.1]), "repairability": E([1.0])}},
        ... )
        >>> len(rbd.shards(100.0, 10_000, seed=1, size=4096))
        3
        """
        return _runs.shards(
            self,
            t_simulation=t_simulation,
            mc_samples=mc_samples,
            seed=seed,
            size=size,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            antithetic=antithetic,
            demand=demand,
            engine=engine,
            state=state,
            curve_points=curve_points,
        )

    def availability_from_chunks(
        self,
        chunks,
        mc_samples: Optional[int] = None,
        *,
        allow_gaps: bool = False,
        control_variate: Optional[bool] = None,
        conditional: Optional[bool] = None,
    ) -> AvailabilityResult:
        """The result of the simulations of ``chunks`` (see
        ``simulate_chunk``, and the partials ``run_shard`` gives back from
        ``shards``), as ``availability`` gives it: merged, in order of
        their positions in the run, whatever order they come in.

        Chunks of simulations ``0`` to ``N - 1`` give the result of
        ``availability(t_simulation, mc_samples=N, seed=seed, ...)``: the
        same per-simulation values (``uptimes``, the costs' ``samples``) and
        timeline, and the same totals, to the last bit: every total is kept
        exactly and rounded once, so it does not depend on how the run was
        cut.
        The chunks must hold simulations ``0`` to ``N - 1`` with none
        missing, so a lost chunk (a shard that never came back) is not
        taken for a smaller run; with ``allow_gaps=True`` they give
        the result of whichever simulations they hold. With costs, the
        result's ``cost`` is the simulated cost distribution, as ``cost``
        gives it.

        Parameters
        ----------
        chunks : SimulationChunk, or an iterable of them
            The chunks, their ``to_dict`` data, or their ``to_npz`` bytes
            (a shard's partial): of one run of this system, holding
            different simulations.
        mc_samples : int, optional
            The run's number of simulations: the chunks must then hold
            simulations ``0`` to ``mc_samples - 1``, all of them, which
            also refuses a missing last chunk. By default None: simulations
            ``0`` to however many they hold.
        allow_gaps : bool, optional
            Take chunks with simulations missing between or before them,
            for the result of those they hold. By default False.
        control_variate : bool, optional
            None (the default): the means ``availability`` takes by
            default, exact where the exact methods work them out.
            False: the simulations' own, as ``availability(...,
            control_variate=False)`` gives them. Chunks made with
            False keep it.
        conditional : bool, optional
            None (the default) or False, as for ``availability``: False
            leaves the means the simulations' own where no exact ones are
            taken, rather than those given the modules' histories. Chunks
            made with False keep it.

        Returns
        -------
        AvailabilityResult
            The result of their simulations.

        Raises
        ------
        ValueError
            If the chunks are of different runs, of another system (or of
            it saved by another RePyability version), or their simulations
            overlap or interleave; or, unless ``allow_gaps``, some
            simulations are missing between or before them; or, with
            ``mc_samples``, they do not hold simulations ``0`` to
            ``mc_samples - 1``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD, SimulationChunk
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "t")],
        ...     {"a": {"reliability": E([0.1]), "repairability": E([1.0])}},
        ... )
        >>> saved = rbd.simulate_chunk(100.0, 0, 200, seed=3).to_json()
        >>> chunk = SimulationChunk.from_json(saved)
        >>> rbd.availability_from_chunks(chunk).n_simulations
        200
        """
        return _runs.availability_from_chunks(
            self,
            chunks=chunks,
            mc_samples=mc_samples,
            allow_gaps=allow_gaps,
            control_variate=control_variate,
            conditional=conditional,
        )

    def compare(
        self,
        other: "RepairableRBD",
        t_simulation: float,
        mc_samples: Optional[int] = None,
        seed: Optional[int] = None,
        *,
        quantity: str = "availability",
        confidence: float = 0.95,
        n_jobs: Optional[int] = None,
        engine: str = "auto",
        state=None,
        control_variate: Optional[bool] = None,
    ) -> ConfidenceInterval:
        """How much better (or worse) this system is than ``other``: exactly
        where the exact methods work out both systems' expected values, and
        otherwise by simulation with common random numbers.

        By default, as ``availability`` and ``cost`` take their means,
        where the exact methods work out both systems' expected
        values over the window (``mission_availability``, and
        ``expected_cost`` their costs), the difference is theirs, exact,
        with no error (``method="exact"``), and nothing is simulated.
        ``control_variate=False`` simulates it whatever.

        Both systems are simulated ``mc_samples`` times over
        ``[0, t_simulation]`` (every component working and new at the start,
        or from ``state``), and in each simulation a
        component in the same place in both (the same node name, and the
        same names down through nested RBDs) draws the same random numbers
        in both: the same failures and repairs where it is modelled the
        same way, and matching ones (the same quantiles of its own models)
        where it is not. The differences between the two systems' results
        then come from how the systems differ rather than from chance, so
        their mean is a more precise estimate of the difference than the
        difference of two independent simulations of the same size: much
        more, when the systems differ in a component's models and share
        the rest.

        Parameters
        ----------
        other : RepairableRBD
            The system to compare with.
        t_simulation : float
            The window each simulation covers.
        mc_samples : int, optional
            The number of simulations of each system, by default 10_000.
        seed : int, optional
            Seed for a reproducible comparison, by default None: a number
            drawn from numpy's global RNG (see ``availability``).
        quantity : str, optional
            ``"availability"`` (the default): the fraction of the window the
            system is up. ``"cost"``: what owning it for the window from new
            costs, its running cost and its components' ``acquisition_cost``,
            as ``total_cost`` counts them (both systems must be
            priced; a cost given as a distribution draws the same numbers in
            both too, from a stream of its own).
        confidence : float, optional
            The confidence level of the interval, by default 0.95.
        n_jobs : int, optional
            Run the simulations in parallel on ``n_jobs`` CPUs (see
            ``availability``), by default None: one.
        engine : str, optional
            What runs the simulations: ``"python"``, ``"numba"`` or
            ``"auto"`` (the default), as in ``availability``.
        state : dict, optional
            The components' states at the start, as for ``availability``,
            in both systems: each must have the components it names. By
            default None: new.
        control_variate : bool, optional
            By default None: the exact difference where the exact methods
            work out both systems' expected values. False: the simulated
            difference, whatever. (True, which controls ``availability``'s
            run by a twin, is not taken: the common random numbers are the
            comparison's own.)

        Returns
        -------
        ConfidenceInterval
            The expected difference (this system's quantity minus
            ``other``'s): exact (``method="exact"``), or the mean over the
            simulations (``"simulated"``), with its standard error and a
            normal confidence interval (not clipped: the difference may be
            negative).

        Raises
        ------
        ValueError
            If ``quantity``, ``mc_samples``, ``confidence``, ``n_jobs`` or
            ``engine`` is invalid, or (as ``routes.Refused``) a system to
            compare by cost has no costs.
        NotImplementedError
            If a component's draws cannot be replayed from a stream of its
            own (a model sampled its own way), or, with
            ``engine="numba"``, the compiled engine does not simulate a
            system.
        ImportError
            With ``engine="numba"``, if numba is not installed.

        Examples
        --------
        Two pumps in parallel, each failing about every 10 hours: how much
        more of a 100-hour window is the system up if a repair takes 1 hour
        on average instead of 2?

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def pumps(mttr):
        ...     pump = {
        ...         "reliability": surv.Exponential.from_params([0.1]),
        ...         "repairability": surv.Exponential.from_params([1 / mttr]),
        ...     }
        ...     return RepairableRBD(
        ...         [("s", "p1"), ("s", "p2"), ("p1", "t"), ("p2", "t")],
        ...         {"p1": pump, "p2": pump},
        ...     )
        >>> gain = pumps(1.0).compare(pumps(2.0), 100.0)
        >>> round(gain.estimate, 4), gain.method
        (0.0189, 'exact')

        Each pump is up ``mu / (lambda + mu) + lambda / (lambda + mu) *
        exp(-(lambda + mu) t)`` of the time at ``t``, which the exact
        methods average over the window. Simulated with common random
        numbers:

        >>> simulated = pumps(1.0).compare(
        ...     pumps(2.0), 100.0, mc_samples=2000, seed=0,
        ...     control_variate=False,
        ... )
        >>> round(simulated.estimate, 4), round(simulated.standard_error, 5)
        (0.0187, 0.00041)

        Two independent runs of 2000 simulations would estimate it with a
        standard error of about 0.00058.
        """
        return _runs.compare(
            self,
            other=other,
            t_simulation=t_simulation,
            mc_samples=mc_samples,
            seed=seed,
            quantity=quantity,
            confidence=confidence,
            n_jobs=n_jobs,
            engine=engine,
            state=state,
            control_variate=control_variate,
        )

    def _conditional_modules(
        self, working: set, broken: set, state=None
    ) -> list:
        """The nodes a conditional run simulates (#189, see
        ``_conditional``), in the order of the components: those whose
        values over time the exact methods do not work out (see
        ``_node_over_time``), take long to (``followed_in_stages``), or
        do not take from its ``state``, with every member of a maintenance
        group one of them is in. Raise if the others cannot be taken exactly
        given them."""
        from repyability.rbd import routes as r

        # A shut holds the modules and the other nodes off line together.
        _shutdowns.require_none(self, "a conditional run")
        held = working | broken
        chosen = {
            node
            for node in self.components
            if node not in held
            and (
                _curves.followed_in_stages(self, node)
                or _curves._node_over_time(self, node, "window")[0]
                == r.REFUSED
                or _curves.only_simulated_from(self, node, state)
            )
        }
        if self._crews_couple():
            # A job can wait for a crew behind any other: every node the
            # crews serve is a module, simulated with them, and the rest
            # (nested RBDs, with crews of their own) taken exactly.
            chosen |= {
                key.node if isinstance(key, _Unit) else key
                for key in _crews._crew_served(self)
            } - held
        for name, spec in self._maintenance.items():
            members = set(spec.members)
            if not members & chosen:
                continue
            caught = members & held
            if caught:
                raise NotImplementedError(
                    f"Maintenance group {name!r} is simulated in a "
                    f"conditional run, and its member(s) "
                    f"{sorted(caught, key=str)} held: hold none of its "
                    "members, or run plainly (conditional=False)."
                )
            if spec.system_down:
                raise NotImplementedError(
                    f"Maintenance group {name!r} stops at every outage of "
                    "the system (system_down), which ties its members to "
                    "every component: a conditional run would simulate them "
                    "all. Run it plainly (conditional=False)."
                )
            chosen |= members
        for tied in self._tied_groups:
            if set(tied.members) & chosen:
                raise NotImplementedError(
                    f"Components {list(tied.members)} are tied together by "
                    "dependencies, and a conditional run does not simulate "
                    "them apart: run it plainly (conditional=False)."
                )
        for group in self.ccf_groups:
            caught = set(group.members) & chosen
            if caught:
                raise NotImplementedError(
                    f"Common-cause group {list(group.members)}: member(s) "
                    f"{sorted(caught, key=str)} would be simulated in a "
                    "conditional run apart from the group's causes, which it "
                    "takes exactly: run it plainly (conditional=False)."
                )
        if len(chosen) > 62:
            raise NotImplementedError(
                f"A conditional run would simulate {len(chosen)} nodes, more "
                "than the 62 it follows the joint states of: run it plainly "
                "(conditional=False)."
            )
        if chosen and not set(self.components) - held - chosen:
            raise NotImplementedError(
                "A conditional run would simulate every component (the "
                "nodes the exact methods over time do not take, and those "
                "they are tied to by repair crews or maintenance groups), "
                "leaving none to take exactly given them: run it plainly "
                "(conditional=False)."
            )
        return [node for node in self.components if node in chosen]

    # A simulation in progress (``initialize_event_queue``, ``next_event``)
    # keeps its state in a ``_Run`` (see ``_events._Run``); these read it.

    def _running(self, name: str):
        run = self.__dict__.get("_run_state")
        if run is None:
            raise AttributeError(
                f"{name} is a simulation's: call initialize_event_queue first"
            )
        return getattr(run, name)

    @property
    def system_state(self) -> bool:
        """Whether the system works, in the simulation in progress."""
        return self._running("system_state")

    @property
    def component_status(self) -> Dict[Hashable, bool]:
        """Whether each component works, in the simulation in progress."""
        return self._running("component_status")

    @property
    def t_simulation(self) -> float:
        """The end of the window of the simulation in progress."""
        return self._running("t_simulation")

    @property
    def last_change_planned(self) -> bool:
        """Whether the last change of the system's state, in the
        simulation in progress, was planned (see ``next_event``)."""
        return self._running("last_change_planned")

    def cost(
        self,
        t_simulation: float,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        mc_samples: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
        *,
        tolerance: Optional[float] = None,
        confidence: float = 0.95,
        max_samples: Optional[int] = None,
        antithetic: bool = False,
        n_jobs: Optional[int] = None,
        engine: str = "auto",
        state=None,
        shard_map: Optional[Callable] = None,
        shard_size: Optional[int] = None,
        control_variate: Optional[bool] = None,
        conditional: Optional[bool] = None,
    ) -> CostResult:
        """Simulate the cost of running the system for ``t_simulation``.

        Runs the ``availability`` simulation with cost accumulation and
        returns its [`CostResult`][repyability.CostResult]: the distribution
        of the window's total cost (``samples``, ``mean``,
        ``percentile(q)``), a confidence interval for the mean
        (``mean_interval()``), and per-category and per-component
        breakdowns. In each simulation ``repair_cost`` and ``replace_cost``
        are charged at every failure of their component (a fresh draw for a
        cost distribution), a preventive-maintenance cost at every
        preventive replacement, ``downtime_cost`` per unit time its
        component is down (planned outages included), and
        ``downtime_cost_rate`` per unit time the system is down.
        Only this RBD's own costs count: costs declared inside a nested
        ``RepairableRBD`` are left out. ``result.cost_rate`` converges to
        the exact ``expected_cost_rate`` as the window grows, which is the
        cross-check to reach for.

        When nothing is priced but the components' ``acquisition_cost``
        (see ``has_costs``), the result has no running cost, exactly, and
        the acquisition beside it, without a simulation; when nothing at
        all is priced there is no cost model to evaluate, and this
        refuses. (The same result is available as ``availability(...).cost``
        if you also want the availability outputs from the same
        simulations; there it is None when nothing at all is priced.)

        Parameters
        ----------
        t_simulation : float
            Length of the window each simulation covers, in the time unit
            of the component models.
        working_nodes : Collection[Hashable], optional
            Nodes held working for the whole window, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed for the whole window, by default None.
        method : str, optional
            Evaluate the system state from the minimal path sets (``"p"``
            or ``"paths"``, the default) or the minimal cut sets (``"c"``
            or ``"cuts"``); the results are identical.
        mc_samples : int, optional
            Number of simulations, each giving one sample of the window's
            total cost, by default 10_000.
        verbose : bool, optional
            If True, displays a progress bar of the simulations, by default
            False.
        seed : int, optional
            Seed for a reproducible run, by default None (see
            ``availability``). A cost given as a distribution draws from a
            stream of its own, so pricing never changes the simulated
            failures and repairs.
        tolerance : float, optional
            Simulate until the mean cost of a window is known to within
            ``tolerance`` (in the costs' currency) either side, at
            ``confidence`` (the half-width of ``mean_interval()``): as in
            ``availability``, checked after the first ``mc_samples``
            simulations and each further ``mc_samples``, up to
            ``max_samples``. By default None: exactly ``mc_samples``.
        confidence : float, optional
            The confidence level ``tolerance`` is judged at, by default
            0.95.
        max_samples : int, optional
            The most simulations a run to ``tolerance`` makes, by default
            100 times ``mc_samples``.
        antithetic : bool, optional
            Run the simulations in antithetic pairs (see ``availability``),
            by default False. The draws of costs given as distributions are
            paired too.
        n_jobs : int, optional
            Run the simulations in parallel on ``n_jobs`` CPUs (see
            ``availability``), by default None.
        engine : str, optional
            What runs the simulations: ``"python"``, ``"numba"`` or
            ``"auto"`` (the default), as in ``availability``.
        state : dict, optional
            Start each simulation from the components' current states
            rather than new, as for ``availability``: ``{node:
            NodeState}``. Costs incurred before 0 (a repair or maintenance
            going on at 0 was charged when it started) are not counted. By
            default None: every component new at 0.
        shard_map : callable, optional
            Run the simulations as shards through this map, wherever it
            sends them, as for ``availability``. By default None.
        shard_size : int, optional
            The simulations to a shard, with ``shard_map``, as for
            ``availability``.
        control_variate : bool, optional
            Control the estimate of the mean cost by the system's exact
            twin, as for ``availability``: the result's ``mean`` and
            ``mean_interval`` are then the controlled estimate's, from the
            twin's exact ``expected_cost``, and a ``tolerance`` is judged
            on it. By default None: where the exact methods work out the
            system's expected cost over the window, ``mean`` is that cost,
            with no error, and the breakdowns its split, as
            for ``availability``. False forces a plain simulation, whose
            ``mean`` is ``sample_mean``.
        conditional : bool, optional
            Take the expected cost given the histories of the dependent
            modules, as for ``availability``: each simulation's
            expected cost given them is the modules' own costs as
            simulated, the other nodes' exact expected costs and the
            system downtime's expected cost. By default None: where a
            system has modules, ``mean``, its interval and the breakdowns
            are those of these expected costs, while ``samples``,
            ``sample_mean``, ``std`` and ``percentile`` are the
            simulations' own. False keeps the simulations' own means. True
            simulates only the modules: ``samples`` are then those
            expected costs, so ``sample_mean`` is ``mean``, and
            ``percentile`` and ``std`` refuse.

        Returns
        -------
        CostResult
            The simulated costs.

        Raises
        ------
        ValueError
            If nothing at all is priced (see ``has_costs``; as
            ``routes.Refused``), or as for ``availability`` (with only an
            ``acquisition_cost``, only ``mc_samples`` is checked).
        NotImplementedError
            As for ``availability``.
        ImportError
            As for ``availability``.

        Examples
        --------
        One component with MTTF 10 and MTTR 1, at 100 per repair, and 50 per
        hour of system downtime:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {
        ...         "c": {
        ...             "reliability": surv.Exponential.from_params([0.1]),
        ...             "repairability": surv.Exponential.from_params([1.0]),
        ...             "repair_cost": 100.0,
        ...         }
        ...     },
        ...     downtime_cost_rate=50.0,
        ... )
        >>> result = rbd.cost(t_simulation=100.0, mc_samples=200, seed=0)
        >>> round(result.mean, 2)  # expected cost of a 100-hour window: exact
        1360.33
        >>> round(result.sample_mean, 2)  # the 200 windows' own
        1387.42
        >>> round(result.percentile(90), 2)  # 9 windows in 10 cost less
        1897.0
        >>> round(result.cost_rate, 2), round(rbd.expected_cost_rate(), 2)
        (13.6, 13.64)
        """
        return _runs.cost(
            self,
            t_simulation=t_simulation,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            mc_samples=mc_samples,
            verbose=verbose,
            seed=seed,
            tolerance=tolerance,
            confidence=confidence,
            max_samples=max_samples,
            antithetic=antithetic,
            n_jobs=n_jobs,
            engine=engine,
            state=state,
            shard_map=shard_map,
            shard_size=shard_size,
            control_variate=control_variate,
            conditional=conditional,
        )

    @_long_run.follows_upgrades
    def node_availability(self) -> dict[Hashable, float]:
        """Returns each node's long-run (steady-state) availability.

        Exact: ``MTTF / (MTTF + MTTR)`` for each component (1.0 if it is
        repaired instantly), and a nested ``RepairableRBD``'s own
        ``mean_availability``; the components alone, as ``node_sf`` and
        the importance measures list them (the input and output nodes
        are no components). These are the availabilities the importance
        measures are evaluated at.

        A component under age replacement at ``T`` renews at a failure or
        at a preventive replacement, whichever comes first. By the
        renewal-reward theorem its availability is its mean up time per
        cycle over the mean cycle length,
        ``integral_0^T R / (integral_0^T R + F(T) * MTTR + R(T) * MTTP)``,
        with ``MTTP`` the mean maintenance time (0 for ``"instant"``).

        Under block replacement every ``T`` a unit is replaced at each
        multiple of ``T`` at which it is up, and in between it fails and is
        repaired as usual; a replacement due while it is down is skipped.
        The block times at which it is up are its renewals, so its
        availability is its mean up time between two of them over their
        mean distance apart. That needs the expected up time and number of
        failures of an alternating renewal process of lives and repairs
        within an interval, and what a repair still going on at a block time
        carries into the next: they are computed numerically, with an error
        falling as the square of the grid step. With
        instant repair and replacement the unit is always up, and it fails
        ``M(T)`` times per interval, ``M`` the renewal function of its
        lives.

        A component with hidden failures, a constant failure rate
        ``lambda``, inspected every ``tau`` with instant tests and instant
        repair, is up a fraction ``(1 - exp(-lambda * tau)) / (lambda *
        tau)`` of the time, about ``1 - lambda * tau / 2``: it is down, from
        a failure until the next inspection, half an interval on average.
        With another life, tests or repairs that take time, or tests that
        can miss a failure, the time from one test that finds a failure to
        the next is followed test by test, on a grid.

        With limited ``repair_crews``, a component's is its long-run
        probability of being up in the crews' Markov chain (see
        ``mean_availability``): waiting for a crew, it is down.

        Returns
        -------
        dict[Hashable, float]
            Node name -> long-run availability, in ``[0, 1]``.

        Raises
        ------
        NotImplementedError
            If a component is under block replacement with models its exact
            values do not cover (a lifetime that is not a surpyval
            parametric model with a density, dead-on-arrival units, repairs
            that may never end, or repairs or maintenance far longer than
            the interval), or has hidden failures its numerical values do
            not cover (see ``mean_availability``); or, while a component can
            wait for a repair crew, as for ``mean_availability``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": "instant"},
        ...     },
        ... )
        >>> availability = rbd.node_availability()
        >>> {node: round(a, 4) for node, a in availability.items()}
        {'a': 0.8333, 'b': 1.0}
        """
        return _long_run.node_availability(self)

    @_long_run.follows_upgrades
    def node_action_rates(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> Dict[Hashable, NodeActionRates]:
        """Each component's corrective and preventive actions per unit
        time, in the long run.

        Its failures per unit time (each a repair or replacement) and its
        preventive replacements per unit time: the long-run frequencies
        [`expected_cost_rate`][repyability.RepairableRBD.expected_cost_rate]
        prices, for pricing your own way or planning the work. They need
        each component's long-run availability, which is worked out here:
        from its own models, or with limited ``repair_crews`` from their
        Markov chain (waiting for a crew, a component cannot fail). A
        standby group's actions are its units' failures. A component held
        working or broken never changes state, so it takes none.

        Parameters
        ----------
        working_nodes : collection, optional
            Nodes held working, by default none.
        broken_nodes : collection, optional
            Nodes held broken, by default none.

        Returns
        -------
        dict
            ``{node: NodeActionRates}`` for each component: its
            ``corrective`` and ``preventive`` actions per unit time (see
            [`NodeActionRates`][repyability.NodeActionRates]).

        Raises
        ------
        ValueError
            If a held node is unknown, or in both sets.
        NotImplementedError
            Where the long-run values are not worked out exactly or
            numerically (see
            [`node_availability`][repyability.RepairableRBD.node_availability]),
            or a common-cause group's are not.

        Examples
        --------
        A pump replaced at age 400 or at failure, whichever comes first:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Weibull.from_params([1000.0, 3.0]),
        ...     "repairability": surv.Exponential.from_params([0.5]),
        ...     "preventive": {"interval": 400.0},
        ... }
        >>> rbd = RepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
        >>> actions = rbd.node_action_rates()["p"]
        >>> round(actions.corrective, 6), round(actions.preventive, 6)
        (0.000157, 0.002382)

        Most of its renewals are planned: about one in 16 is a failure.
        """
        return _costs.node_action_rates(self, working_nodes, broken_nodes)

    @_long_run.follows_upgrades
    def availability_kinds(self) -> AvailabilityKinds:
        """The long-run availability by its named kinds, inherent, achieved
        and operational, of the system and of each component, with the mean
        up and down times each is made of.

        The three kinds count more and more of the downtime:

        - **inherent**: the repairs alone, each started as its failure
          happens. Planned work is done, in no time.
        - **achieved**: the repairs, and the planned work that takes time
          (preventive maintenance, shutdowns).
        - **operational**: all of it, which is
          [`mean_availability`][repyability.RepairableRBD.mean_availability]:
          those, and what a job waits for before work on it starts, a
          component's own ``"repair_delay"``, one of the limited
          ``repair_crews`` and that crew's delay and working hours, or the
          test that finds a hidden failure.

        Each is the long-run availability of a diagram, exact or numerical
        as that is: this one, or this one with the time its kind leaves out
        taking none, so that the components fail and their tasks come due as
        they do here. A system's follows from its structure over its
        components' of the same kind. The definitions are those of
        MIL-HDBK-338B and of the US Department of Defense's primer (DoD
        3235.1-H); other sources divide the downtime differently (see the
        guide's [availability by its named
        kinds](../guide/repairable.md#availability-by-its-named-kinds)).

        Returns
        -------
        AvailabilityKinds
            The ``system``'s three availabilities and each of its
            ``nodes``', and the kinds' ``definitions``.

        Raises
        ------
        NotImplementedError
            Where the long-run values are not worked out exactly or
            numerically (see
            [`mean_availability`][repyability.RepairableRBD.mean_availability]),
            or a component's tests take time of their own.

        Examples
        --------
        A pump that takes about 10 hours to repair, once a part has come,
        which takes a day, and is replaced at 500 hours of age in 4:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Weibull.from_params([1000.0, 2.5]),
        ...     "repairability": surv.Exponential.from_params([0.1]),
        ...     "repair_delay": 24.0,
        ...     "preventive": {"interval": 500.0, "duration": 4.0},
        ... }
        >>> rbd = RepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
        >>> kinds = rbd.availability_kinds()
        >>> round(kinds.system.inherent.availability, 4)
        0.9966
        >>> round(kinds.system.achieved.availability, 4)
        0.9897
        >>> round(kinds.system.operational.availability, 4)
        0.9817
        >>> round(kinds.system.operational.mean_down_time, 1)  # of an outage
        8.9
        """
        return _availability_kinds.availability_kinds(self)

    def crews_couple(self) -> bool:
        """Whether a component can wait for a repair crew behind another
        component's job.

        It can when ``repair_crews`` are fewer than the jobs (see
        [`crew_jobs`][repyability.RepairableRBD.crew_jobs]) and those jobs
        are more than one component's. The components then no longer fail
        and recover independently, so a long-run value is not worked out
        from each one's own availability: it comes from the crews' Markov
        chain, whose states
        [`crew_states`][repyability.RepairableRBD.crew_states] gives. So it
        does where the crews have a delay before they start, or working
        hours, which a component's own models do not say.

        Returns
        -------
        bool
            True if the crews tie components together, or have a delay or
            working hours; False if each component is on its own: a crew
            for every job, or a single standby group's units the only
            jobs, whose waiting stays in the group.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> pump = {"reliability": E([0.1]), "repairability": E([1.0])}
        >>> pair = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
        >>> [
        ...     RepairableRBD(
        ...         pair, {"a": pump, "b": pump}, repair_crews=crews
        ...     ).crews_couple()
        ...     for crews in (1, 2)
        ... ]
        [True, False]
        """
        return self._crews_couple()

    def crew_jobs(self) -> List[CrewJob]:
        """The jobs the repair crews work on.

        Each component of this diagram is a job; a standby group's units
        are a job each; a nested RBD is none, as it has crews of its own.
        With ``repair_crews`` fewer than these jobs, a job can wait for a
        crew.

        Returns
        -------
        list of CrewJob
            The jobs, in the order of the components: ``CrewJob(node,
            None)`` for a plain component, ``CrewJob(node, unit)`` for
            each unit of a standby group (see
            [`CrewJob`][repyability.CrewJob]).

        Examples
        --------
        A motor, and a standby group of two pumps:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> unit = {
        ...     "reliability": surv.Exponential.from_params([0.01]),
        ...     "repairability": surv.Exponential.from_params([0.5]),
        ... }
        >>> rbd = RepairableRBD(
        ...     [("s", "motor"), ("motor", "pumps"), ("pumps", "t")],
        ...     {"motor": unit, "pumps": {**unit, "standby": {"units": 2}}},
        ...     repair_crews=1,
        ... )
        >>> [(job.node, job.unit) for job in rbd.crew_jobs()]
        [('motor', None), ('pumps', 0), ('pumps', 1)]
        """
        return _crews.crew_jobs(self)

    def crew_states(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> CrewStates:
        """With limited repair crews, the states of their Markov chain in
        the long run: each node's availability in each state, and each
        state's probability.

        With fewer ``repair_crews`` than jobs (see
        [`crew_jobs`][repyability.RepairableRBD.crew_jobs]), a failed
        component may wait for a crew, so components no longer fail and
        recover independently. The exact long-run values then come from a
        Markov chain of which components are up and which jobs wait (and,
        with a ``crew_delay``, how far each crew has come), and
        each is an average over its states. (How far the lives and repairs
        that are not exponential have gone is followed, and summed over: the
        states are the same.) These are the states, to work
        out a long-run value of your own: a node's availability is
        ``probabilities @ node_availability[node]``.

        Parameters
        ----------
        working_nodes : collection, optional
            Nodes held working, by default none: never failing, they need
            no crew.
        broken_nodes : collection, optional
            Nodes held broken, by default none: never repaired, they need
            no crew either.

        Returns
        -------
        CrewStates
            ``node_availability`` (each node's, 1 or 0, in each state) and
            the states' ``probabilities`` (see
            [`CrewStates`][repyability.CrewStates]).

        Raises
        ------
        ValueError
            If a held node is unknown, or in both sets; or (as
            ``routes.Refused``) if no job can wait for a crew behind
            another component's, so there is no chain.
        NotImplementedError
            If the chain does not cover the diagram (see
            ``mean_availability``): maintenance or inspections, standby
            groups, or more than 200,000 states.

        Examples
        --------
        Two pumps in parallel, one crew to repair them:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([0.1]),
        ...     "repairability": surv.Exponential.from_params([1.0]),
        ... }
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": pump, "b": pump},
        ...     repair_crews=1,
        ... )
        >>> states = rbd.crew_states()
        >>> a = states.node_availability["a"]
        >>> round(float(states.probabilities @ a), 4)
        0.9016

        The chain's five states are both pumps up, either one being
        repaired, and either one repaired while the other waits, with
        long-run probabilities in the ratio ``1 : lambda / mu`` (each)
        ``: lambda^2 / mu^2`` (each); pump ``a`` is up in the first and
        while ``b`` alone is repaired, ``1.1 / 1.22`` of the time.
        """
        _shutdowns.refuse(self, "crew_states")
        return _crews.crew_states(self, working_nodes, broken_nodes)

    @_long_run.follows_upgrades
    def replacement_cycle(self, node: Hashable) -> ReplacementCycle:
        """The renewal cycle of a component under block replacement or
        replaced on condition, in the long run.

        Under block replacement every ``T`` a unit is replaced at each
        multiple of ``T`` at which it is up; replaced on condition, it is
        inspected every ``T`` and replaced when found worn. Either way its
        long-run behaviour repeats over each interval: how long it is up
        and how often it fails in a cycle, its availability and failure
        intensity across the interval, and whether it is up just before
        and just after a block time or inspection. These are what
        [`node_availability`][repyability.RepairableRBD.node_availability]
        and the costs are made of.

        Parameters
        ----------
        node : Hashable
            The component, under block replacement or replaced on
            condition (``"policy": "block"`` or ``"condition"``).

        Returns
        -------
        ReplacementCycle
            The cycle (see [`ReplacementCycle`][repyability.ReplacementCycle]).

        Raises
        ------
        ValueError
            If ``node`` is not a component, or (as ``routes.Refused``) is
            not under block replacement or replaced on condition.
        NotImplementedError
            If its models are not covered (as for ``node_availability``).

        Examples
        --------
        A pump replaced every 400 hours, and at failures in between:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Weibull.from_params([1000.0, 3.0]),
        ...     "repairability": surv.Exponential.from_params([0.5]),
        ...     "preventive": {"interval": 400.0, "policy": "block"},
        ... }
        >>> rbd = RepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
        >>> cycle = rbd.replacement_cycle("p")
        >>> round(cycle.failures, 4), round(cycle.before, 4)
        (0.0622, 0.9991)
        """
        return _long_run.replacement_cycle(self, node)

    def simulation_samples(
        self,
        t_simulation: float,
        mc_samples: Optional[int] = None,
        *,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        seed: Optional[int] = None,
        entropy: Optional[int] = None,
    ) -> SimulationSamples:
        """Each simulation's availability and cost over a window, drawn
        from common random numbers.

        The simulations
        [`availability`][repyability.RepairableRBD.availability] and
        [`cost`][repyability.RepairableRBD.cost] run, each value kept,
        with every draw from a stream named by the component it is for:
        a component in the same place in two diagrams draws the same
        numbers in both when they are run with the same ``seed`` (or
        ``entropy``), as [`compare`][repyability.RepairableRBD.compare]
        runs them. Use it to compare designs your own way (held nodes,
        several measures, batches): the differences between two diagrams'
        samples, simulation by simulation, come from how they differ
        rather than from chance. Simulation ``r`` of a run is the same
        whatever the run's size, so a run can be made in batches, each
        from its own entropy.

        Parameters
        ----------
        t_simulation : float
            The window each simulation covers, from 0, every component
            new.
        mc_samples : int, optional
            The number of simulations, by default 10_000.
        working_nodes : collection, optional
            Nodes held working, by default none.
        broken_nodes : collection, optional
            Nodes held broken, by default none.
        seed : int, optional
            Seeds the run, by default None: a number drawn from numpy's
            global random number generator.
        entropy : int, optional
            The streams' entropy itself, in place of a seed (see
            [`seed_entropy`][repyability.seed_entropy], which gives the
            one a seed makes).

        Returns
        -------
        SimulationSamples
            Each simulation's fraction of the window up
            (``availability``) and running cost (``cost``, ``None`` with
            nothing priced): see
            [`SimulationSamples`][repyability.SimulationSamples].

        Raises
        ------
        ValueError
            If ``t_simulation``, ``mc_samples``, ``seed`` or ``entropy`` is
            invalid, both ``seed`` and ``entropy`` are given, or a held
            node is unknown; or if a common-cause group's member is held
            or the groups cannot be simulated.
        NotImplementedError
            If a component's draws cannot come from a stream of its own (a
            model sampled its own way).

        Examples
        --------
        A pump whose repairs take 1 hour on average against one whose
        take 2, on the same failures:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def pump(mttr):
        ...     spec = {
        ...         "reliability": surv.Exponential.from_params([0.1]),
        ...         "repairability": surv.Exponential.from_params([1 / mttr]),
        ...     }
        ...     return RepairableRBD([("s", "p"), ("p", "t")], {"p": spec})
        >>> fast = pump(1.0).simulation_samples(100.0, 1000, seed=1)
        >>> slow = pump(2.0).simulation_samples(100.0, 1000, seed=1)
        >>> bool((fast.availability >= slow.availability).all())
        True
        """
        return _runs.simulation_samples(
            self,
            t_simulation,
            mc_samples,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            seed=seed,
            entropy=entropy,
        )

    @_long_run.follows_upgrades
    def system_failure_frequency(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """Returns the system's long-run failure frequency (failures per unit
        time), by the Birnbaum/Vesely formula.

        In steady state the system failure frequency is

        ```text
        omega_sys = sum_i I_B(i) * omega_i
        ```

        where ``I_B(i)`` is node i's Birnbaum importance evaluated at the
        nodes' long-run availabilities (see ``birnbaum_importance``) and
        ``omega_i`` is node i's long-run failure frequency: ``1 / (MTTF_i +
        MTTR_i)`` for a component, ``F(T) / C`` for one under age
        replacement at ``T`` (``C`` its mean renewal cycle, see
        ``expected_cost_rate``), its mean failures per renewal cycle over
        the cycle's mean length for one under block replacement, and a
        nested ``RepairableRBD``'s own
        ``system_failure_frequency``. Exact for independent repairable
        nodes, with no simulation. Each Birnbaum importance is a sum of
        products of the node availabilities and unavailabilities, so a small
        frequency (a reliable redundant system's, say) keeps its full
        relative precision. Every system failure counts, including
        the zero-length outages an instantly repaired component causes;
        planned outages (preventive maintenance) are not failures.

        With limited ``repair_crews`` the formula is summed over the states
        of the crews' Markov chain (see ``mean_availability``): in each, a
        component that is up fails at its constant rate, and takes the
        system down if it is critical there.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always working (they contribute no
            failures), by default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed (they contribute no
            failures), by default None.

        Returns
        -------
        float
            Expected number of system failures per unit time, in the long
            run.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            If a component is under block replacement with models its exact
            values do not cover (see ``node_availability``); or, while a
            component can wait for a repair crew, as for
            ``mean_availability``.

        Examples
        --------
        Two components in series, with MTTFs 5 and 2 and MTTRs of 1:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> round(rbd.system_failure_frequency(), 4)  # 2/3 * 1/6 + 5/6 * 1/3
        0.3889
        >>> round(rbd.system_failure_frequency(working_nodes=["a"]), 4)
        0.3333
        """
        return _long_run.system_failure_frequency(
            self, working_nodes=working_nodes, broken_nodes=broken_nodes
        )

    @_long_run.follows_upgrades
    def mean_time_between_failures(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """Returns the system's long-run Mean Time Between Failures.

        Exact, to full precision however rare the failures:
        ``MTBF = 1 / system_failure_frequency`` — the mean length of
        one full up-down cycle, i.e. ``MTBF = MUT + MDT`` (when there are
        no planned outages: preventive maintenance that takes time also
        ends up periods, so MTBF is then longer). Infinite if the system
        never fails (e.g. a node held working keeps it up, or one held
        broken keeps it down).

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always working, by default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.

        Returns
        -------
        float
            The mean time between system failures, possibly ``inf``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        Two components in series, with MTTFs 5 and 2 and MTTRs of 1:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> round(rbd.mean_up_time(), 4)  # 1 / (0.2 + 0.5)
        1.4286
        >>> round(rbd.mean_down_time(), 4)
        1.1429
        >>> round(rbd.mean_time_between_failures(), 4)  # MUT + MDT
        2.5714
        """
        return _long_run.mean_time_between_failures(
            self, working_nodes=working_nodes, broken_nodes=broken_nodes
        )

    @_long_run.follows_upgrades
    def mean_up_time(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """Returns the system's long-run Mean Up Time.

        Exact: the mean duration of an uninterrupted working period of the
        system (sometimes called the repairable-system MTTF),
        ``MUT = mean_availability / system_failure_frequency``, to full
        precision however rare the failures. A planned
        outage (preventive maintenance that takes time) also ends a working
        period, so its frequency is added to the failure frequency. If the
        system never goes down it is infinite when the system is up and
        0.0 when it is always down.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always working, by default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.

        Returns
        -------
        float
            The mean up time, possibly ``inf``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        For exponential failures in series, MUT is one over the sum of the
        failure rates:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> round(rbd.mean_up_time(), 4)  # 1 / (0.2 + 0.5)
        1.4286
        >>> round(rbd.mean_up_time(working_nodes=["a"]), 4)  # b alone
        2.0
        """
        return _long_run.mean_up_time(
            self, working_nodes=working_nodes, broken_nodes=broken_nodes
        )

    @_long_run.follows_upgrades
    def mean_down_time(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """Returns the system's long-run Mean Down Time.

        Exact: the mean duration of a system outage (the repairable-system
        MTTR), ``MDT = mean_unavailability / system_failure_frequency``,
        both worked out in their own right, so a reliable system's keeps
        its precision. Planned outages (preventive maintenance that takes
        time) count as
        outages, so their frequency is added to the failure frequency. If
        the system never goes down it is 0.0 when the system is always up
        and infinite when it is down.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes always working, by default None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.

        Returns
        -------
        float
            The mean down time, possibly ``inf``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        A parallel pair is down only while both are, and the outage ends
        when either is repaired:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> round(rbd.mean_down_time(), 4)  # 1 / (1.0 + 1.0)
        0.5
        >>> rbd.mean_down_time(working_nodes=["a"])  # never down
        0.0
        """
        return _long_run.mean_down_time(
            self, working_nodes=working_nodes, broken_nodes=broken_nodes
        )

    @_times_first()
    @_long_run.follows_upgrades
    def vesely_rate(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        state=None,
    ):
        """How often the system fails while it is up (the Vesely rate, or
        conditional failure intensity): its expected failures per unit of
        time at each time ``x``, given that it is up then; with no ``x``, in
        the long run. With no simulation.

        It is the failure frequency over the availability,

        ```text
        lambda_V(x) = w(x) / A(x)
        ```

        ``failure_frequency`` over ``point_availability``, and in the long
        run ``system_failure_frequency`` over ``mean_availability``: the
        failures per unit of the time spent up, ``1 / mean_up_time()``
        where no outage is planned.

        It is not the hazard rate, which is given that the system has not
        failed at all since 0: this asks only that it is up at ``x``,
        whatever has failed and been repaired before. They are one for a
        system that is not repaired (``NonRepairableRBD.hf``), and a single
        component of constant failure rate has that rate at every time by
        either. (In IEC 61703 this is the conditional failure intensity, or
        Vesely failure rate, ``failure_frequency`` the instantaneous failure
        intensity and the hazard rate the instantaneous failure rate.)

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Nodes that always work, and never fail, by default None.
        broken_nodes : Collection[Hashable], optional
            Nodes that are always failed, by default None.
        x : float or array-like, optional
            Times, from 0 (every component new, or in its ``state``), which
            may be given first. By default None: the long-run rate.
        state : dict or str, optional
            Start from the components' current states rather than new, as
            for ``point_availability``: ``{node: NodeState}`` or
            ``"stationary"``. By default None: every component new at 0.

        Returns
        -------
        float or numpy.ndarray
            The rate, per unit of the time the system is up: a float for a
            number ``x`` (or none), an array for an array; ``nan`` where it
            is never up, and, with a warning, at a time ``x`` where its
            chance of being up (below some 1e-12) is lost in rounding.

        Raises
        ------
        ValueError
            As for ``failure_frequency``; or if ``state`` is given with no
            ``x``.
        NotImplementedError
            As for ``failure_frequency`` at times, and as for
            ``system_failure_frequency`` in the long run.

        Examples
        --------
        Two pumps in parallel, each failing at rate 0.1 and repaired at rate
        1. In the long run each is down 1/11 of the time, and of the time
        the pair is up it fails ``2 * 0.1**2 / (1 + 2 * 0.1)`` times an
        hour:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([0.1]),
        ...     "repairability": surv.Exponential.from_params([1.0]),
        ... }
        >>> pair = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": pump, "b": pump},
        ... )
        >>> round(pair.vesely_rate(), 5)
        0.01667
        >>> pair.vesely_rate(x=[0.0, 1.0, 100.0]).round(5).tolist()
        [0.0, 0.01144, 0.01667]

        With one pump out for good, the other fails at 0.1 an hour whenever
        it is up:

        >>> round(pair.vesely_rate(x=1.0, broken_nodes=["b"]), 5)
        0.1
        """
        return _windows.vesely_rate(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            state=state,
        )

    def importances(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
        simulate: bool = False,
    ) -> ImportanceTable:
        """Every importance measure in one table.

        Calls each importance method of this model in turn (Birnbaum,
        improvement potential, risk achievement and reduction worth,
        criticality, Fussell-Vesely, differential, joint, Barlow-Proschan
        and structural, those the model has) with the arguments given, and
        gathers what they return. Each entry of ``measures`` is exactly
        the method's own result; nothing is computed a second way. A
        measure this model cannot work out is named under ``refused`` with
        the reason its method gives (as
        [`analysis_routes`][repyability.RepairableRBD.analysis_routes]
        has it), and a measure only a simulation gives is listed there as
        simulated unless ``simulate=True``.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Nodes conditioned on as working, as for each measure.
        broken_nodes : Collection[Hashable], optional
            Nodes conditioned on as failed, as for each measure.
        x : optional
            The time/s, as for each measure that takes it (the Barlow-
            Proschan importance does not).
        window : optional
            The window, as for each measure.
        state : optional
            The starting state, as for each measure.
        simulate : bool, optional
            Whether to run the measures that are simulated. By default
            False: they are listed under ``refused`` with ``"simulated:
            pass simulate=True"``.

        Returns
        -------
        ImportanceTable
            [`ImportanceTable`][repyability.ImportanceTable]: ``measures``
            (``{method name: {component: value}}``), ``refused``
            (``{method name: reason}``) and ``rows()``, one plain dict
            per component for a table. The joint importance, which is per
            pair, is in ``measures`` and not in ``rows()``.

        Raises
        ------
        NotImplementedError
            If no measure can be worked out here; the message gives each
            one's reason.
        ValueError
            If ``simulate`` is not a bool.
        """
        return _repairable_importance.importances(
            self, working_nodes, broken_nodes, x, window, state, simulate
        )

    @_times_first()
    @_long_run.follows_upgrades
    def birnbaum_importance(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
    ) -> dict[Any, Any]:
        """Returns the Birnbaum measure of importance for all nodes,
        evaluated at the nodes' long-run availabilities.

        In the guide's Greeks it is *delta*: how far the system moves with each
        component (see [Sensitivities: the Greeks](../guide/greeks.md)).

        Exact, with no simulation: ``I_B(i) = A_sys(A_i = 1) -
        A_sys(A_i = 0)``, the system's long-run availability with node i
        always working minus that with node i always failed. It is the
        probability that node i is critical (the system works if and only
        if node i does), and how much the system availability changes per
        unit change in node i's availability. The node availabilities are
        those of ``node_availability``, with ``working_nodes`` and
        ``broken_nodes`` held at 1 and 0. It is worked out for every node
        at once, as the derivative of the system availability: a sum of
        products of the node availabilities and unavailabilities (each
        worked out in its own right, see ``mean_unavailability``), so a
        small one keeps its full relative precision, where the difference
        above would cancel in a reliable system.

        Note: Birnbaum's measure of importance assumes all nodes are
        independent. With common-cause groups, a member's values with it
        working and failed are the system's availability *given* its state
        at each long-run time (the groups' Markov chains give the members'
        joint states), averaged over the times as every node's are; a node
        outside the groups is held up and down, as without them. The other
        measures are built on the same values, and ``beta = 0`` gives them
        as without the group.

        With limited ``repair_crews``, under which a component can wait for
        a crew, the components are not independent: node i is then held
        working and failed in the crews' Markov chain, which is solved
        without it (held either way, it needs no crew), and ``I_B(i)`` is
        the difference of the system's long-run availabilities so held. The
        improvement potential, RAW and RRW are built on the same values;
        the criticality and Fussell-Vesely measures are probabilities over
        the chain's states. With a crew for each component they are the
        independent ones.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes being always available, by default
            None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.

        x : float or array-like, optional
            Times from new (or from ``state``) to evaluate it at instead of
            the long run, by default None: at each, the nodes are up with
            their point availabilities then (see ``point_availability``),
            and with limited repair crews the crews' chain is followed to
            it. At the instant of a test or a scheduled replacement the
            measure is of the state just after it (as the point
            availability is): where that state cannot be down (a pair
            tested together, both just found working), a ratio measure
            is 0/0, NaN; evaluate just before the instant for the state
            before it.
        window : float or array-like, optional
            The length of a window ``[0, window)`` to evaluate it over
            instead, by default None: a ratio measure is then the ratio of
            the system's means over the window (as ``mission_availability``
            is its mean availability), not the mean of the ratio. Not with
            ``x``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states to
            start from, as for ``point_availability``; by default None,
            every component new at 0.

        Returns
        -------
        dict[Any, float or numpy.ndarray]
            Dictionary with node names as keys and Birnbaum importances as
            values, for every node except the input and output nodes.
            Floats in the long run, at a single time or over a single
            window; else arrays in the shape of ``x`` or ``window``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        In series, a node is critical exactly when the others work:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> importance = rbd.birnbaum_importance()
        >>> {node: round(i, 4) for node, i in importance.items()}
        {'a': 0.6667, 'b': 0.8333}
        >>> round(rbd.birnbaum_importance(working_nodes=["a"])["b"], 4)
        1.0
        """
        _shutdowns.refuse(self, "birnbaum_importance")
        return _repairable_importance.birnbaum_importance(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            window=window,
            state=state,
        )

    @_times_first()
    @_long_run.follows_upgrades
    def improvement_potential(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
    ) -> dict[Any, Any]:
        """Returns the improvement potential of all nodes, evaluated at the
        nodes' long-run availabilities.

        Exact, with no simulation: ``A_sys(A_i = 1) - A_sys``, the gain in
        the system's long-run availability if node i never failed, worked
        out as ``I_B(i) * (1 - A_i)`` (see ``birnbaum_importance``) so that
        a small one keeps its precision. The node availabilities are those
        of ``node_availability``, with ``working_nodes`` and
        ``broken_nodes`` held at 1 and 0.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes being always available, by default
            None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.

        x : float or array-like, optional
            Times from new (or from ``state``) to evaluate it at instead of
            the long run, by default None: at each, the nodes are up with
            their point availabilities then (see ``point_availability``),
            and with limited repair crews the crews' chain is followed to
            it. At the instant of a test or a scheduled replacement the
            measure is of the state just after it (as the point
            availability is): where that state cannot be down (a pair
            tested together, both just found working), a ratio measure
            is 0/0, NaN; evaluate just before the instant for the state
            before it.
        window : float or array-like, optional
            The length of a window ``[0, window)`` to evaluate it over
            instead, by default None: a ratio measure is then the ratio of
            the system's means over the window (as ``mission_availability``
            is its mean availability), not the mean of the ratio. Not with
            ``x``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states to
            start from, as for ``point_availability``; by default None,
            every component new at 0.

        Returns
        -------
        dict[Any, float or numpy.ndarray]
            Dictionary with node names as keys and improvement potentials as
            values, for every node except the input and output nodes.
            Floats in the long run, at a single time or over a single
            window; else arrays in the shape of ``x`` or ``window``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> potential = rbd.improvement_potential()
        >>> {node: round(p, 4) for node, p in potential.items()}
        {'a': 0.1111, 'b': 0.2778}
        """
        _shutdowns.refuse(self, "improvement_potential")
        return _repairable_importance.improvement_potential(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            window=window,
            state=state,
        )

    @_times_first()
    @_long_run.follows_upgrades
    def risk_achievement_worth(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
    ) -> dict[Any, Any]:
        """Returns the RAW importance per Modarres & Kaminskiy, evaluated at
        the nodes' long-run availabilities. That is RAW_i =
        (unavailability of system given i failed) /
        (nominal system unavailability).

        Exact, with no simulation: ``RAW_i = U_sys(A_i = 0) / U_sys``,
        where ``U = 1 - A`` is long-run unavailability: the factor by which
        the system's unavailability grows if node i is always failed. The
        node availabilities are those of ``node_availability``, with
        ``working_nodes`` and ``broken_nodes`` held at 1 and 0. Where the
        nominal unavailability is 0 (e.g. every component is repaired
        instantly), the ratio is ``inf`` or ``nan``, with a numpy warning.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes being always available, by default
            None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.

        x : float or array-like, optional
            Times from new (or from ``state``) to evaluate it at instead of
            the long run, by default None: at each, the nodes are up with
            their point availabilities then (see ``point_availability``),
            and with limited repair crews the crews' chain is followed to
            it. At the instant of a test or a scheduled replacement the
            measure is of the state just after it (as the point
            availability is): where that state cannot be down (a pair
            tested together, both just found working), a ratio measure
            is 0/0, NaN; evaluate just before the instant for the state
            before it.
        window : float or array-like, optional
            The length of a window ``[0, window)`` to evaluate it over
            instead, by default None: a ratio measure is then the ratio of
            the system's means over the window (as ``mission_availability``
            is its mean availability), not the mean of the ratio. Not with
            ``x``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states to
            start from, as for ``point_availability``; by default None,
            every component new at 0.

        Returns
        -------
        dict[Any, float or numpy.ndarray]
            Dictionary with node names as keys and RAW importances as
            values, for every node except the input and output nodes.
            Floats in the long run, at a single time or over a single
            window; else arrays in the shape of ``x`` or ``window``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        In series the system is down whenever a node is, so failing any
        node multiplies the unavailability by ``1 / U_sys``:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> raw = rbd.risk_achievement_worth()
        >>> {node: round(r, 4) for node, r in raw.items()}
        {'a': 2.25, 'b': 2.25}
        """
        _shutdowns.refuse(self, "risk_achievement_worth")
        return _repairable_importance.risk_achievement_worth(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            window=window,
            state=state,
        )

    @_times_first()
    @_long_run.follows_upgrades
    def risk_reduction_worth(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
    ) -> dict[Any, Any]:
        """Returns the RRW importance per Modarres & Kaminskiy, evaluated at
        the nodes' long-run availabilities. That is RRW_i =
        (nominal unavailability of system) /
        (unavailability of system given i is working).

        Exact, with no simulation: ``RRW_i = U_sys / U_sys(A_i = 1)``,
        where ``U = 1 - A`` is long-run unavailability: the factor by which
        the system's unavailability would fall if node i never failed. The
        node availabilities are those of ``node_availability``, with
        ``working_nodes`` and ``broken_nodes`` held at 1 and 0. It is
        ``inf`` (with a numpy warning) where making node i perfect would
        make the system perfect, as for either node of a parallel pair, and
        ``nan`` if the system is already never down.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes being always available, by default
            None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.

        x : float or array-like, optional
            Times from new (or from ``state``) to evaluate it at instead of
            the long run, by default None: at each, the nodes are up with
            their point availabilities then (see ``point_availability``),
            and with limited repair crews the crews' chain is followed to
            it. At the instant of a test or a scheduled replacement the
            measure is of the state just after it (as the point
            availability is): where that state cannot be down (a pair
            tested together, both just found working), a ratio measure
            is 0/0, NaN; evaluate just before the instant for the state
            before it.
        window : float or array-like, optional
            The length of a window ``[0, window)`` to evaluate it over
            instead, by default None: a ratio measure is then the ratio of
            the system's means over the window (as ``mission_availability``
            is its mean availability), not the mean of the ratio. Not with
            ``x``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states to
            start from, as for ``point_availability``; by default None,
            every component new at 0.

        Returns
        -------
        dict[Any, float or numpy.ndarray]
            Dictionary with node names as keys and RRW importances as
            values, for every node except the input and output nodes.
            Floats in the long run, at a single time or over a single
            window; else arrays in the shape of ``x`` or ``window``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> rrw = rbd.risk_reduction_worth()
        >>> {node: round(r, 4) for node, r in rrw.items()}
        {'a': 1.3333, 'b': 2.6667}
        """
        _shutdowns.refuse(self, "risk_reduction_worth")
        return _repairable_importance.risk_reduction_worth(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            window=window,
            state=state,
        )

    @_times_first()
    @_long_run.follows_upgrades
    def criticality_importance(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        kind: str = "failure",
        *,
        x=None,
        window=None,
        state=None,
    ) -> dict[Any, Any]:
        """Returns the criticality importance of all nodes, evaluated at the
        nodes' long-run availabilities.

        Exact, with no simulation. With ``I_B(i)`` the Birnbaum importance,
        ``A_i`` node i's availability and ``A_sys`` the system's:

        - ``kind="failure"`` (the default) gives the failure-oriented form
          (Rausand & Høyland), ``I_B(i) * (1 - A_i) / (1 - A_sys)``: the
          probability that node i is down and critical, given that the
          system is down -- the share of the system's downtime that node i
          accounts for. It ranks nodes in series by their unavailability.
          It is computed from the node unavailabilities, through the
          minimal cut sets, so the system unavailability is not lost to
          cancellation in ``1 - A_sys`` however available the system is.
          It is ``nan`` if the system is never down.
        - ``kind="success"`` gives the success-oriented form,
          ``I_B(i) * A_i / A_sys``: the probability that node i is working
          and critical, given that the system is working. It is 1 for every
          node in series with the rest of the system, so it cannot rank
          them. It is ``nan`` if the system is never up.

        The node availabilities are those of ``node_availability``, with
        ``working_nodes`` and ``broken_nodes`` held at 1 and 0.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Condition on these nodes being always available, by default
            None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.
        kind : str, optional
            ``"failure"`` (the default) or ``"success"``.

        x : float or array-like, optional
            Times from new (or from ``state``) to evaluate it at instead of
            the long run, by default None: at each, the nodes are up with
            their point availabilities then (see ``point_availability``),
            and with limited repair crews the crews' chain is followed to
            it. At the instant of a test or a scheduled replacement the
            measure is of the state just after it (as the point
            availability is): where that state cannot be down (a pair
            tested together, both just found working), a ratio measure
            is 0/0, NaN; evaluate just before the instant for the state
            before it.
        window : float or array-like, optional
            The length of a window ``[0, window)`` to evaluate it over
            instead, by default None: a ratio measure is then the ratio of
            the system's means over the window (as ``mission_availability``
            is its mean availability), not the mean of the ratio. Not with
            ``x``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states to
            start from, as for ``point_availability``; by default None,
            every component new at 0.

        Returns
        -------
        dict[Any, float or numpy.ndarray]
            Dictionary with node names as keys and criticality importances
            as values, for every node except the input and output nodes.
            Floats in the long run, at a single time or over a single
            window; else arrays in the shape of ``x`` or ``window``.

        Raises
        ------
        ValueError
            If a working/broken node is unknown, is the input or output
            node, or is in both sets; or if ``kind`` is neither
            ``"failure"`` nor ``"success"``.
        NotImplementedError
            As for ``mean_availability``.

        References
        ----------
        M. Rausand and A. Høyland, System Reliability Theory: Models,
        Statistical Methods, and Applications, 2nd edition, Wiley, 2004.

        Examples
        --------
        Two nodes in series, ``b`` down twice as often as ``a``: ``b``
        accounts for more of the system's downtime (the shares add to less
        than 1, as neither is critical while both are down):

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> criticality = rbd.criticality_importance()
        >>> {node: round(c, 4) for node, c in criticality.items()}
        {'a': 0.25, 'b': 0.625}

        The success-oriented form cannot tell them apart:

        >>> criticality = rbd.criticality_importance(kind="success")
        >>> {node: round(c, 4) for node, c in criticality.items()}
        {'a': 1.0, 'b': 1.0}
        """
        _shutdowns.refuse(self, "criticality_importance")
        return _repairable_importance.criticality_importance(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            kind=kind,
            x=x,
            window=window,
            state=state,
        )

    @_times_first()
    @_long_run.follows_upgrades
    def fussell_vesely(
        self,
        fv_type: str = "c",
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "exact",
        *,
        x=None,
        window=None,
        state=None,
    ) -> dict[Any, Any]:
        """Calculate Fussell-Vesely importance of all nodes, evaluated at the
        nodes' long-run availabilities.

        The Fussell-Vesely importance of node i is the probability that
        some minimal cut set containing node i has failed (all its nodes
        down), over the probability that the system has failed: the share
        of the system's unavailability that involves node i. Here a node's
        probability of having failed is its long-run unavailability,
        ``1 - A_i``, from ``node_availability`` (with ``working_nodes`` and
        ``broken_nodes`` held at availability 1 and 0), and the system's is
        ``1 - A_sys``; both are exact, with no simulation, and worked out
        in their own right (see ``mean_unavailability``), so small ones
        keep their precision. ``method="exact"`` (the default) works out
        the probability that some cut set containing node i has failed
        exactly, from the exact engine, so the measure is between 0 and 1.
        ``method="rare_event"`` sums the cut sets' probabilities instead,
        the usual rare-event approximation, which with large
        unavailabilities can exceed 1. If the system never fails, the ratio
        is ``nan`` or ``inf``, with a numpy warning.

        Typically this measure is implemented using cut-sets as mentioned
        above, although it can be implemented using path-sets. Both are
        implemented here, selected by ``fv_type``: ``"c"`` takes the
        minimal cut sets containing node i, ``"p"`` the minimal path sets
        containing it. Either way a set has failed when all of its nodes
        have, and the probability that one of them has (or, with
        ``"rare_event"``, the sum of their probabilities) is divided by the
        system's unavailability.

        Parameters
        ----------
        fv_type : str, optional
            Dictates the method of calculation, "c" = cut-set and
            "p" = path-set, by default "c".
        working_nodes : Collection[Hashable], optional
            Condition on these nodes being always available, by default
            None.
        broken_nodes : Collection[Hashable], optional
            Condition on these nodes being failed, by default None.
        method : str, optional
            ``"exact"`` (the default) or ``"rare_event"``.

        x : float or array-like, optional
            Times from new (or from ``state``) to evaluate it at instead of
            the long run, by default None: at each, the nodes are up with
            their point availabilities then (see ``point_availability``),
            and with limited repair crews the crews' chain is followed to
            it. At the instant of a test or a scheduled replacement the
            measure is of the state just after it (as the point
            availability is): where that state cannot be down (a pair
            tested together, both just found working), a ratio measure
            is 0/0, NaN; evaluate just before the instant for the state
            before it.
        window : float or array-like, optional
            The length of a window ``[0, window)`` to evaluate it over
            instead, by default None: a ratio measure is then the ratio of
            the system's means over the window (as ``mission_availability``
            is its mean availability), not the mean of the ratio. Not with
            ``x``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states to
            start from, as for ``point_availability``; by default None,
            every component new at 0.

        Returns
        -------
        dict[Any, float or numpy.ndarray]
            Dictionary with node names as keys and Fussell-Vesely importances
            as values, for every node except the input and output nodes.
            Floats in the long run, at a single time or over a single
            window; else arrays in the shape of ``x`` or ``window``.

        Raises
        ------
        ValueError
            If ``fv_type`` is not 'c' (cut-set) or 'p' (path-set), or
            ``method`` not 'exact' or 'rare_event'; if a working/broken node
            is unknown, is the input or output node, or is in both sets.
        NotImplementedError
            As for ``mean_availability``.

        Examples
        --------
        In series each node is a cut set on its own, so its importance is
        its unavailability over the system's:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> fv = rbd.fussell_vesely()
        >>> {node: round(v, 4) for node, v in fv.items()}
        {'a': 0.375, 'b': 0.75}
        """
        _shutdowns.refuse(self, "fussell_vesely")
        return _repairable_importance.fussell_vesely(
            self,
            fv_type=fv_type,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            x=x,
            window=window,
            state=state,
        )

    @_times_first()
    def parameter_sensitivity(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
        rel_step: Optional[float] = None,
        of="availability",
        unit_costs: Optional[dict] = None,
    ) -> dict:
        """How the system's availability (or its cost rate) moves with each
        lever: the derivative in each of its components' parameters, and
        the change one more standby unit or repair crew makes.

        In the guide's Greeks it is the levers' *deltas* (see [Sensitivities:
        the Greeks](../guide/greeks.md)).

        The levers are each component's life and repair models'
        parameters (``"reliability.alpha"``, ``"repairability.beta"``,
        ... with surpyval's names), its preventive maintenance's
        (``"preventive.interval"``, ``"preventive.threshold"``,
        ``"preventive.opportunity"`` and ``"preventive.duration.<name>"``),
        its tests' (``"inspection.interval"``, ``"inspection.coverage"``,
        ``"inspection.offset"`` and ``"inspection.duration.<name>"``), its
        standby group's (``"standby.dormancy_factor"``,
        ``"standby.switching_probability"``, and ``"standby.units"``, one
        more unit), its imperfect repair's (``"repair.q"``), a common-cause
        group's (its members' parameters, moved together, and its model's
        ``"ccf_beta"``, ``"ccf_gamma"``, ...), and, under the key None, a
        cascade's factor (``"dependencies.0.factor"`` that of
        ``dependencies[0]``) and the repair crews (``"repair_crews"``, one
        more). ``levers()``
        lists them, with their values and ranges, and ``with_levers``
        builds the RBD with them moved, as they are moved here.

        A continuous lever's derivative is the slope that differences of the
        system's own value settle on: with the lever moved a little either
        way, the diagram rebuilt with the changed spec, then a quarter as
        far, and so on, until the slopes agree to 0.1%, or to a change of
        ``1e-5`` of the value for one of the lever by the whole of its
        size. They are one-sided where one side is not a valid value (a
        coverage past 1, say). Where they settle on none the derivative is
        nan, with a warning that names the lever and the time: a test
        interval has no slope at the very time of a test, which any change
        of it moves past. So is that of a lever with which changed no value
        can be worked out, as one more standby unit where only pairs can be.

        In the long run (the default) what is differenced is the exact
        long-run value, worked out as an unavailability so that a small one
        keeps its precision. A component whose own is the same at every
        time and whatever the others do (nothing of its own on a calendar
        and no maintenance group; and in the diagram no repair crews to
        wait for, no common-cause group and no shutdowns) moves the system
        through itself alone, so its levers' derivatives are its own, on a
        diagram of it alone, times its long-run Birnbaum importance (for
        the cost rate, with its own costs), which keeps the digits that a
        difference of the whole system's values would lose. At times ``x``
        (from new, or from ``state``) or over ``[0, window)``, with
        independent components, a component's lever moves its own curve
        alone, and the system's availability is linear in each
        component's: the derivative is the component's Birnbaum importance
        at each time (see ``birnbaum_importance``) times the slope of its
        own point availability, worked out on the component alone,
        and over a window the same averaged on the window's quadrature
        points (but for a lever that moves its curve's breaks, an interval,
        an offset or a fixed length of time, differenced on the system).
        With limited repair crews, the long-run availability's slopes in all
        the rates of the crews' Markov chain come from one more solution of
        it, each times the slope of the rate in the lever; the cost rate's,
        and the values over time, are differenced on the system itself, as
        every one is with common-cause groups and no crews to wait for.

        In the long run, a block replacement's or a test's interval of a
        component whose schedule shares a calendar with others' (other
        block replacements or tests) would move it off their common
        calendar, where the long-run values jump (they are averages over
        the schedules' common period, and the components' outages fall
        together or apart): its derivative takes the component's schedule
        as apart from the others', its long-run Birnbaum importance times
        the change in its own long-run availability (and its own cost
        rate). A test interval moves the full tests with it, every so many
        tests as before. A common-cause group's interval there is NaN.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Nodes held working, as for ``mean_availability``: a held node's
            levers report 0.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, likewise.
        x : float or array-like, optional
            Times from new (or from ``state``) to take the point
            availability's sensitivity at, by default None: the long-run
            availability's.
        window : float, optional
            Take the sensitivity of the mean availability over
            ``[0, window)`` (``mission_availability``) instead. Not with
            ``x``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states to
            start from, as for ``point_availability``.
        rel_step : float, optional
            The first and largest change of each continuous lever, as a
            share of its size (its value; 1 for the log of a time; for one
            at 0 the end of its range, or 1), by default 0.01. The
            derivatives do not turn on it.
        of : str or tuple of str, optional
            ``"availability"`` (the default), ``"cost_rate"`` (the long-run
            ``expected_cost_rate``, or over a window the expected cost per
            unit time, ``expected_cost(window).mean / window``; not at
            times), or a tuple of both, for both from the same rebuilt
            diagrams.
        unit_costs : dict, optional
            The cost of a unit change of each lever to rank, by ``(key,
            lever)`` (the key as the result has it): only those levers are
            reported, each as its sensitivity per unit of that cost (the
            availability gained per unit spent, say).

        Returns
        -------
        dict
            ``{key: {lever: sensitivity}}``, the key a node, a
            common-cause group's tuple of members, or None for the repair
            crews; floats, but for an array ``x`` arrays in its shape.
            With a tuple ``of``, a dict of these by quantity. Over time
            (``x`` or ``window``) the ``repair.q`` lever of a component
            minimally repaired by Kijima II (``q = 1``) is left out: the
            values are not worked out just below 1 (``levers()`` still
            lists it, for ``with_levers``).

        Raises
        ------
        ValueError
            For both ``x`` and ``window``, a cost at times, ``state``
            without either, a ``rel_step`` outside ``(0, 0.5)``, an
            unknown ``of``, or a ``unit_costs`` key that is no lever.
        NotImplementedError
            As the value differenced refuses (``mean_unavailability``,
            ``point_availability``, ``mission_availability``,
            ``expected_cost_rate`` or ``expected_cost``).

        Examples
        --------
        A component that fails at the rate 0.01 and is repaired at the
        rate 0.1 is up ``0.1 / 0.11`` of the time in the long run: its
        availability falls by ``0.1 / 0.11 ** 2`` per unit of the failure
        rate, about 8.264, and rises by ``0.01 / 0.11 ** 2``, about
        0.8264, per unit of the repair rate:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": {"reliability": E([0.01]), "repairability": E([0.1])}},
        ... )
        >>> sensitivity = rbd.parameter_sensitivity()["c"]
        >>> round(sensitivity["reliability.failure_rate"], 3)
        -8.264
        >>> round(sensitivity["repairability.failure_rate"], 4)
        0.8264
        """
        return _sensitivity.parameter_sensitivity(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            window=window,
            state=state,
            rel_step=rel_step,
            of=of,
            unit_costs=unit_costs,
        )

    def levers(self) -> List[Lever]:
        """The levers that ``parameter_sensitivity`` moves, in the order it
        reports them: each component's life and repair models'
        parameters, its maintenance's and tests' options, its standby
        group's and its imperfect repair's, each common-cause group's, its
        cascades' factors, and the repair crews.

        Each is a [`Lever`][repyability.Lever]: whose it is and its name, as
        ``parameter_sensitivity`` keys them, its value, the range of its
        values, whether it is discrete (one more standby unit or repair
        crew), and whether it moves a calendar its component shares with
        others. Nothing is worked out, so a report can name the levers and
        show their values without the sensitivities;
        [`with_levers`][repyability.RepairableRBD.with_levers] sets them.
        The levers are the components' own models' parameters and
        options: those of the units inside a composite life model (a
        ``StandbyModel``, a ``LoadSharingModel``, a ``DegradingNode``) or
        of a nested diagram are not reached (see the guide's Greeks).

        Returns
        -------
        list of Lever
            The levers, in ``parameter_sensitivity``'s order.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": {"reliability": E([0.01]), "repairability": E([0.1])}},
        ... )
        >>> for lever in rbd.levers():
        ...     print(lever.key, lever.name, lever.value, lever.bounds)
        c reliability.failure_rate 0.01 (0.0, inf)
        c repairability.failure_rate 0.1 (0.0, inf)
        """
        return _sensitivity.public_levers(self)

    def with_levers(self, values) -> "RepairableRBD":
        """A copy of this RBD with levers at new values, each moved
        as ``parameter_sensitivity`` moves it, so that a what-if agrees
        with the sensitivities: a test interval takes the full tests with it
        (every so many tests, as before), and a common-cause group's
        members' parameter moves for every member. ``levers()`` lists the
        levers.

        Parameters
        ----------
        values : dict
            Each lever's new value, by its [`Lever`][repyability.Lever]
            (from ``levers()``) or by its ``(key, name)``, as
            ``parameter_sensitivity`` reports it; a discrete lever's (the
            standby units, the repair crews) a whole number.

        Returns
        -------
        RepairableRBD
            The new RBD, built as this one was with the levers moved; this
            one is unchanged.

        Raises
        ------
        ValueError
            For a lever the RBD does not have (with the closest name), a
            discrete lever given a fraction, or a value the RBD refuses
            (one outside the lever's ``bounds``, say).
        TypeError
            If ``values`` is not a dict, a lever is neither a ``Lever`` nor
            a ``(key, name)``, or a value is not a number.

        Examples
        --------
        Repairs in 8 rather than 10, on average: the availability rises
        from ``100 / 110`` to ``100 / 108``:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": {"reliability": E([0.01]), "repairability": E([0.1])}},
        ... )
        >>> repair = ("c", "repairability.failure_rate")
        >>> faster = rbd.with_levers({repair: 1 / 8})
        >>> round(float(faster.mean_availability()), 4)
        0.9259
        >>> float(faster.repairability["c"].mean())
        8.0
        """
        return _sensitivity.with_levers(self, values)

    def tornado(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
        quantity: str = "availability",
        ranges: Optional[dict] = None,
        relative: float = _sensitivity.TORNADO_RELATIVE,
    ) -> TornadoResult:
        """The numbers of a tornado chart: the system's availability (or
        cost rate) with each lever at its low and at its high, every other
        lever at its value, the levers sorted by how far they swing it.

        Where ``parameter_sensitivity`` gives each lever's slope at its
        value, this gives what a range of it does. Each end is the
        diagram rebuilt with the lever there (as ``with_levers`` builds
        it), its value worked out as by default: in the long run (exact,
        or numerical as its components' are), or at the time ``x`` or over
        ``[0, window)`` (from new, or from ``state``). A quantity that
        could only be simulated is refused: a difference of two
        simulations is mostly their noise (``compare`` the diagram with
        ``with_levers``' takes common draws).

        A lever's range is ``ranges[lever]`` where given, and otherwise a
        share ``relative`` of its scale either way: of its value (a
        scale, a rate, a shape, an interval), or for a parameter on a log
        scale (a LogNormal's ``mu``) of 1, which moves the time it is the
        log of by that share; a lever that counts (standby units, repair
        crews) one fewer and one more. A range is cut to the lever's
        range of values (``Lever.bounds``), and its row says so. A
        regression node's covariate has no relative change (its zero is
        its unit's), nor has a lever at 0, so without a range they are
        listed in ``skipped``, as is a lever whose diagram cannot be
        built or worked out at an end, with the reason.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Nodes held working, as for ``mean_availability``.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, as for ``mean_availability``.
        x : float, optional
            One time, for the point availability then.
        window : float, optional
            A window's length, for the mission availability (or the mean
            cost per unit time) over ``[0, window)``.
        state : optional
            Where the components start from, with ``x`` or ``window``.
        quantity : str, optional
            ``"availability"`` (the default) or ``"cost_rate"`` (in the
            long run or over a window).
        ranges : dict, optional
            ``{lever: (low, high)}``, each lever by its
            [`Lever`][repyability.Lever] (from ``levers()``) or its
            ``(key, name)``.
        relative : float, optional
            The share of each lever's scale it moves either way where no
            range is given, in ``(0, 1)``; by default 0.1.

        Returns
        -------
        TornadoResult
            The base value, a [`TornadoRow`][repyability.TornadoRow] for
            each lever (its low and high, the values there and the swing),
            the largest swing first, and the levers skipped.

        Raises
        ------
        ValueError
            For a quantity, time, window, range or share that is not
            valid, or a lever the diagram does not have.
        NotImplementedError
            Where the quantity is not worked out exactly or numerically
            for this diagram (as ``mean_availability`` and the rest
            refuse it).

        Examples
        --------
        A unit failing at 0.01 an hour, repaired at 0.1 an hour,
        available ``100 / 110`` of the time. A tenth more or less on its
        repair rate swings that from 0.9 to 0.9167, a little more than
        the same on its failure rate does:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": {"reliability": E([0.01]), "repairability": E([0.1])}},
        ... )
        >>> result = rbd.tornado()
        >>> round(result.base_value, 4)
        0.9091
        >>> for row in result.rows:
        ...     print(row.name, round(row.value_low, 4),
        ...           round(row.value_high, 4))
        repairability.failure_rate 0.9 0.9167
        reliability.failure_rate 0.9174 0.9009
        """
        return _sensitivity.tornado(
            self,
            working_nodes,
            broken_nodes,
            x=x,
            window=window,
            state=state,
            quantity=quantity,
            ranges=ranges,
            relative=relative,
        )

    @_long_run.follows_upgrades
    def mean_availability_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """The long-run availability over plausible models of the components
        (parameter uncertainty).

        A component's models are estimated from data, so their parameters
        are uncertain: *epistemic* uncertainty, about what the models are,
        as opposed to the aleatory variability they describe. Each of the
        ``n_draws`` draws gives every uncertain model a plausible value, and
        the diagram, rebuilt with them, its long-run availability, worked
        out as ``mean_availability`` works it out (exactly, or numerically
        with maintenance): the spread of the draws, and its percentiles
        (``interval``), say how well the availability is known.

        A component has several models: its life (``"reliability"``), its
        repair (``"repairability"``), and the durations of its preventive
        maintenance and of its tests (``"preventive.duration"``,
        ``"inspection.duration"``), named as ``parameter_sensitivity``'s
        levers. ``uncertainty`` maps an input to its uncertainty: a node; a
        tuple of nodes of one population, sharing a model, which each draw
        gives them alike; or a common-cause group (the
        [`CCFGroup`][repyability.CCFGroup] itself), whose model's
        parameters, or alternative models, are drawn as for
        ``NonRepairableRBD.sf_uncertainty``. A node may come under several
        inputs, a role of it under one: a fleet's life fit, shared by two
        pumps whose repairs were recorded apart, is ``{("a", "b"):
        {"reliability": "fit"}, "a": {"repairability": "fit"}, "b":
        {"repairability": "fit"}}``, the life drawn once a draw. An
        input drawn without other nodes that hold the same model object,
        which then keep it as fitted, is warned about. A node's uncertainty
        is

        - ``"fit"``: every one of its models that is a surpyval fit with a
          parameter covariance (``covariance()``), drawn from its normal
          approximation (on the log scale for a positive parameter, the
          logit scale for one in (0, 1)), and every one that is a Bayesian
          fit, drawn from its posterior (a point picked by its
          probability, the model in that draw the plain distribution at
          it; the nominal value stays the posterior predictive's);
        - ``{role: uncertainty}``: each model named drawn as its
          uncertainty says (``"fit"``, ``{parameter: distribution}`` or a
          list of models), the others kept;
        - ``{parameter: distribution}`` or a list of models: its life's.

        Parameters
        ----------
        uncertainty : dict, optional
            ``{node, tuple of nodes or CCFGroup: uncertainty}`` (see above).
            By default, every model that is a fit with a parameter
            covariance or a Bayesian fit, drawn once for all the nodes
            holding that fitted
            object in that role, and for one common-cause group's members
            together. The models inside a nested ``RepairableRBD`` are
            not drawn, by default or given: the nested diagram's own
            uncertainty methods take them.
        n_draws : int, optional
            The number of draws, by default 1000: one evaluation each.
        seed : int, optional
            Seed for the draws.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"``: the draws from the
            points of a scrambled Sobol sequence, which cover the
            parameters more evenly and shrink the error of the summaries for
            the same number of draws.

        Returns
        -------
        UncertaintyResult
            The availability of every draw (``samples``), the ``nominal``
            value with the components' own models, summaries (``mean``,
            ``median``, ``std``, ``percentile``, ``interval``), and what
            the band is (``band``: credible, from Bayesian fits;
            confidence, from fits' covariances; or mixed).

        Raises
        ------
        ValueError
            If ``uncertainty`` names an unknown node, a nested RBD or a
            junction, a node twice, nodes of a population with different
            models, a model a node does not have, or a common-cause group's
            members apart; if no ``uncertainty`` is given and no
            component's model is a fit (as ``routes.Refused``); if a
            model's uncertainty cannot be drawn; if ``n_draws`` or
            ``sampling`` is invalid; or as ``mean_availability`` does for
            a draw.

        Examples
        --------
        A pump whose repair time was fitted to 12 repairs, in series with a
        valve: the repair's uncertainty is the availability's.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> repairs = surv.LogNormal.fit(
        ...     np.exp(1.5 + 0.4 * np.linspace(-1.6, 1.6, 12))
        ... )
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "valve"), ("valve", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([0.01]),
        ...             "repairability": repairs,
        ...         },
        ...         "valve": {
        ...             "reliability": surv.Exponential.from_params([0.002]),
        ...             "repairability": surv.Exponential.from_params([0.5]),
        ...         },
        ...     },
        ... )
        >>> result = rbd.mean_availability_uncertainty(n_draws=2000, seed=0)
        >>> round(result.nominal, 4)
        0.9499
        >>> lower, upper = result.interval(0.9)
        >>> round(lower, 4), round(upper, 4)
        (0.9392, 0.9577)
        """
        _shutdowns.refuse(self, "mean_availability_uncertainty")
        return _repairable_uncertainty.mean_availability_uncertainty(
            self,
            uncertainty=uncertainty,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
        )

    def point_availability_uncertainty(
        self,
        x,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        state=None,
    ) -> UncertaintyResult:
        """The point availability at times ``x`` (from new, or from
        ``state``) over plausible models of the components, each draw
        worked out as ``point_availability`` works it out: the inputs and
        their uncertainty as for ``mean_availability_uncertainty``.

        Parameters
        ----------
        x : float or array-like
            Times.
        uncertainty : dict, optional
            As for ``mean_availability_uncertainty``.
        n_draws : int, optional
            The number of draws, by default 1000: one evaluation of the
            availability over time each.
        seed : int, optional
            Seed for the draws.
        sampling : str, optional
            ``"random"`` (the default) or ``"sobol"`` (see
            ``mean_availability_uncertainty``).
        state : dict or str, optional
            The components' current states, as for ``point_availability``,
            but none that gives a unit a model of its own, which the draws
            would take as certain.

        Returns
        -------
        UncertaintyResult
            Per draw, the availability at each time (``samples``: one value
            a draw for a number ``x``, else one row a draw), the
            ``nominal`` values and their summaries.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``mean_availability_uncertainty`` and
            ``point_availability``.
        """
        _shutdowns.refuse(self, "point_availability_uncertainty")
        return _repairable_uncertainty.point_availability_uncertainty(
            self,
            x=x,
            uncertainty=uncertainty,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            state=state,
        )

    def mission_availability_uncertainty(
        self,
        t,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        state=None,
    ) -> UncertaintyResult:
        """The mission availability over ``[0, t]`` (from new, or from
        ``state``) over plausible models of the components, each draw
        worked out as ``mission_availability`` works it out: the inputs and
        their uncertainty as for ``mean_availability_uncertainty``.

        Parameters
        ----------
        t : float or array-like
            The missions' lengths.
        uncertainty : dict, optional
            As for ``mean_availability_uncertainty``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws.
        sampling : str, optional
            ``"random"`` (the default) or ``"sobol"``.
        state : dict or str, optional
            The components' current states, as for
            ``mission_availability``, but none that gives a unit a model of
            its own, which the draws would take as certain.

        Returns
        -------
        UncertaintyResult
            Per draw, the mission availability of each mission, the
            ``nominal`` values and their summaries.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``mean_availability_uncertainty`` and
            ``mission_availability``.
        """
        _shutdowns.refuse(self, "mission_availability_uncertainty")
        return _repairable_uncertainty.mission_availability_uncertainty(
            self,
            t=t,
            uncertainty=uncertainty,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            state=state,
        )

    @_long_run.follows_upgrades
    def expected_cost_rate_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """The long-run cost rate over plausible models of the components,
        each draw worked out as ``expected_cost_rate`` works it
        out: the inputs and their uncertainty as for
        ``mean_availability_uncertainty``.

        Parameters
        ----------
        uncertainty : dict, optional
            As for ``mean_availability_uncertainty``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws.
        sampling : str, optional
            ``"random"`` (the default) or ``"sobol"``.

        Returns
        -------
        UncertaintyResult
            The cost rate of every draw, the ``nominal`` value and their
            summaries.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``mean_availability_uncertainty`` and
            ``expected_cost_rate``.
        """
        _shutdowns.refuse(self, "expected_cost_rate_uncertainty")
        return _repairable_uncertainty.expected_cost_rate_uncertainty(
            self,
            uncertainty=uncertainty,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
        )

    def expected_npv_uncertainty(
        self,
        horizon,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        discount_rate: float = 0.0,
        value_rate: float = 0.0,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
        state=None,
        retire_at=None,
        salvage=None,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        shares: bool = True,
    ) -> NPVUncertainty:
        """The expected net present value over plausible models of the
        components: how unsure the NPV is because the fitted models are
        estimates. Each draw gives the uncertain components plausible
        models, as ``mean_availability_uncertainty`` draws them, and values
        the plan exactly as
        [`expected_npv`][repyability.RepairableRBD.expected_npv] does.

        The models no input draws (a model given by hand, with no fit
        behind it, or one left out of ``uncertainty``) are held as they
        are in every draw, and listed in the result's ``held_fixed``: the
        spread leaves out their uncertainty. Each input's share of the
        NPV's variance is worked out by the delta method (the NPV's
        derivatives in the input's parameters, by central differences of
        1% of each, against their covariance), as
        ``uncertainty_importance(method="delta")`` splits the other
        quantities'.

        Parameters
        ----------
        horizon : float
            The length of time to value, as for ``expected_npv``.
        uncertainty : dict, optional
            The uncertain inputs, as for
            ``mean_availability_uncertainty``. By default every fitted
            model.
        discount_rate : float, optional
            As for ``expected_npv``.
        value_rate : float, optional
            As for ``expected_npv``.
        working_nodes : Collection[Hashable], optional
            As for ``expected_npv``.
        broken_nodes : Collection[Hashable], optional
            As for ``expected_npv``.
        method : str, optional
            As for ``expected_npv``.
        state : dict or str, optional
            As for ``expected_npv``, but none that gives a unit a model of
            its own, which the draws would take as certain.
        retire_at : float, optional
            As for ``expected_npv``.
        salvage : float or dict, optional
            As for ``expected_npv``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws.
        sampling : str, optional
            ``"random"`` (the default) or ``"sobol"``.
        shares : bool, optional
            Split the variance among the inputs (``variance_shares``), by
            default True: two more valuations for each parameter drawn.

        Returns
        -------
        NPVUncertainty
            The NPV of every draw, the ``nominal`` NPV, the intervals
            (``interval(level)``), each input's share of the variance and
            the models held fixed.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``mean_availability_uncertainty`` and
            ``expected_npv``.

        Examples
        --------
        A pump whose life was fitted to 30 failures, earning 10 an hour
        while it works, over 5 years at 8% a year:

        >>> import math
        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> life = surv.Weibull.fit(np.linspace(400.0, 1800.0, 30))
        >>> rbd = RepairableRBD(
        ...     [("s", "p"), ("p", "t")],
        ...     {
        ...         "p": {
        ...             "reliability": life,
        ...             "repairability": surv.Exponential.from_params([0.1]),
        ...             "repair_cost": 500.0,
        ...         }
        ...     },
        ... )
        >>> result = rbd.expected_npv_uncertainty(
        ...     5 * 8760.0,
        ...     discount_rate=math.log(1.08) / 8760,
        ...     value_rate=10.0,
        ...     n_draws=50,
        ...     seed=1,
        ... )
        >>> lower, upper = result.interval(0.9)
        >>> round(result.nominal), round(lower), round(upper)
        (344241, 342538, 345967)
        >>> result.variance_shares
        {'p': 1.0}
        >>> result.held_fixed
        [{'node': 'p', 'role': 'repairability'}]
        """
        return _repairable_uncertainty.expected_npv_uncertainty(
            self,
            horizon,
            uncertainty,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            shares=shares,
            discount_rate=discount_rate,
            value_rate=value_rate,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
            retire_at=retire_at,
            salvage=salvage,
        )

    @_long_run.follows_upgrades
    def uncertainty_importance(
        self,
        x=None,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        of: str = "mean_availability",
        method: str = "delta",
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        rel_step: Optional[float] = None,
        state=None,
    ) -> UncertaintyImportance:
        """Which input's parameter uncertainty makes the availability (or
        the cost rate) uncertain: each uncertain input's share of its
        variance (vega), the inputs as for
        ``mean_availability_uncertainty``.

        In the guide's Greeks it is *vega*: whose uncertainty widens the answer
        (see [Sensitivities: the Greeks](../guide/greeks.md)).

        ``of`` is the quantity: ``"mean_availability"`` (the default, the
        long run), ``"point_availability"`` at the times ``x``,
        ``"mission_availability"`` over ``[0, x]``, or
        ``"expected_cost_rate"`` (or ``"cost_rate"``, as
        ``parameter_sensitivity`` names it).

        ``method="delta"`` (the default) linearises the quantity in the
        inputs' parameters: ``Var(Q) ~ sum_k g_k^T Sigma_k g_k``, ``g_k``
        its derivatives in input ``k``'s parameters (``parameter_
        sensitivity``'s, of every one of its uncertain models; a
        population's summed over its nodes, which move together) and
        ``Sigma_k`` their covariance (a fit's ``covariance()``, or the
        variances of the distributions given). The inputs are independent,
        so each one's part is its own term, and the shares add up to 1. A
        list of models has no parameters to move, nor a Bayesian fit one
        value of them (its posterior need not be near a normal): they
        need ``method="sobol"``.

        ``method="sobol"`` draws the inputs as
        ``mean_availability_uncertainty`` does and estimates the first-order
        and total Sobol indices: ``n_draws`` draws of two independent sets,
        and one more set for each input with it taken from the second
        (Jansen's estimators), ``n_draws * (inputs + 2)`` evaluations in
        all, at the cost of sampling error, which ``sampling="sobol"``
        shrinks.

        Parameters
        ----------
        x : float or array-like, optional
            The times for ``"point_availability"``, the missions' lengths
            for ``"mission_availability"``; none for the long run.
        uncertainty : dict, optional
            As for ``mean_availability_uncertainty``.
        of : str, optional
            The quantity (see above).
        method : str, optional
            ``"delta"`` (the default) or ``"sobol"``.
        n_draws : int, optional
            With ``method="sobol"``, the draws of each set, by default
            1000.
        seed : int, optional
            With ``method="sobol"``, the seed of the draws.
        sampling : str, optional
            With ``method="sobol"``, ``"random"`` (the default) or
            ``"sobol"`` (see ``mean_availability_uncertainty``).
        rel_step : float, optional
            With ``method="delta"``, ``parameter_sensitivity``'s first
            step.
        state : dict or str, optional
            For the values over time, the components' current states; none
            that gives a unit a model of its own, which would be taken as
            certain.

        Returns
        -------
        UncertaintyImportance
            The ``method``, the quantity's ``variance``, and each input's
            ``first_order`` and ``total`` shares, by the key it was given
            under: floats, or arrays for an array ``x``.

        Raises
        ------
        ValueError
            For an unknown ``of`` or ``method``, an ``x`` or ``state`` the
            quantity does not take, a list of models with the delta method,
            or as ``mean_availability_uncertainty`` does.

        Examples
        --------
        A pump whose repair was fitted to 12 repairs, in series with a valve
        failing half as often, whose repair was fitted to 8: the pump's,
        down twice as often, makes three quarters of the availability's
        uncertainty.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def fitted(median, n):
        ...     spread = 0.4 * np.linspace(-1.6, 1.6, n)
        ...     return surv.LogNormal.fit(median * np.exp(spread))
        >>> rbd = RepairableRBD(
        ...     [("s", "pump"), ("pump", "valve"), ("valve", "t")],
        ...     {
        ...         "pump": {
        ...             "reliability": surv.Exponential.from_params([0.01]),
        ...             "repairability": fitted(4.5, 12),
        ...         },
        ...         "valve": {
        ...             "reliability": surv.Exponential.from_params([0.005]),
        ...             "repairability": fitted(4.0, 8),
        ...         },
        ...     },
        ... )
        >>> parts = rbd.uncertainty_importance()
        >>> {n: round(s, 2) for n, s in parts.first_order.items()}
        {'pump': 0.74, 'valve': 0.26}
        """
        _shutdowns.refuse(self, "uncertainty_importance")
        return _repairable_uncertainty.uncertainty_importance(
            self,
            x=x,
            uncertainty=uncertainty,
            of=of,
            method=method,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            rel_step=rel_step,
            state=state,
        )

    @_times_first()
    @_long_run.follows_upgrades
    def differential_importance(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
        over: str = "components",
        change: str = "uniform",
        kind: str = "failure",
        improving: bool = False,
        groups: Optional[Mapping[Hashable, Collection[Hashable]]] = None,
        rel_step: Optional[float] = None,
    ) -> dict:
        """Each node's (or lever's) share of the change in the system's
        availability when they all change together: the differential
        importance measure (DIM, Borgonovo & Apostolakis, 2001), in
        the long run, at times ``x`` or over a window.

        In the guide's Greeks it is *DIM*, the shares of a change (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        ``DIM_i = dA/dtheta_i dtheta_i / sum_j dA/dtheta_j dtheta_j``, so
        the shares add up to 1, and a group's share is the sum of its
        members' (``groups``): what share of a possible gain lies in the
        repair times, say, or in the maintenance intervals.
        ``change="uniform"`` moves every ``theta`` by as much;
        ``"proportional"`` each by the same fraction of itself.

        Over the nodes (``over="components"``), ``theta`` is each node's
        unavailability (``kind="failure"``) or availability
        (``kind="success"``). A uniform change shares out the Birnbaum
        importance, either way; a proportional one the criticality
        importance of that ``kind`` (the failure-oriented one is the
        improvement potential over the system's unavailability). Each is
        as ``birnbaum_importance`` and ``criticality_importance`` work it
        out, with ``x``, ``window`` and ``state``. A node held working or
        failed takes no part (its share is 0).

        Over the levers (``over="parameters"``), the derivatives are
        ``parameter_sensitivity``'s, keyed ``(key, lever)``, and a
        proportional change moves each lever by the same fraction of its
        value. One more standby unit or repair crew is no derivative, and
        takes no part.

        Effects that oppose (a failure rate that lowers the
        availability, a repair rate that raises it) give shares of either
        sign, and some beyond 1; where they cancel (an exponential unit's
        failure and repair rates, moved in proportion), there is nothing
        to share out, and the shares are NaN. ``improving=True`` moves
        each lever instead the way that raises the availability (a
        failure rate down, a repair rate up), so that every share is of a
        gain, between 0 and 1: what share of the gain from improving
        every lever by the same fraction lies in each. A uniform change
        adds the same amount to levers of different units (an interval in
        hours, a rate per hour): over levers, the proportional change is
        usually the one to ask for.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Nodes held working, as for ``birnbaum_importance``.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, likewise.
        x : float or array-like, optional
            Times from new (or from ``state``), as for
            ``birnbaum_importance`` (at a test's instant, of the state
            just after it); by default the long run.
        window : float or array-like, optional
            Over ``[0, window)`` instead, as for ``birnbaum_importance``
            (over the nodes, one share per window of several).
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states.
        over : str, optional
            ``"components"`` (the default) or ``"parameters"``.
        change : str, optional
            ``"uniform"`` (the default) or ``"proportional"``.
        kind : str, optional
            Over the nodes, with a proportional change, which of each
            node's probabilities moves in proportion: ``"failure"`` (the
            default), of being down, or ``"success"``, of being up.
        improving : bool, optional
            Move each lever the way that raises the availability, so that
            the shares are of a gain (each one's size, shared out),
            instead of every one up together (the default, the measure as
            defined). The nodes' shares are the same either way.
        groups : dict, optional
            ``{name: keys}``: each group's share, the sum of its keys'
            (nodes, or ``(key, lever)`` pairs), instead of each key's.
        rel_step : float, optional
            The levers' first step, as for ``parameter_sensitivity``.

        Returns
        -------
        dict
            The shares, by node, ``(key, lever)`` or group name: floats
            but for an array ``x`` or ``window`` (NaN where the total is
            0).

        Raises
        ------
        ValueError
            For an unknown ``over``, ``change`` or ``kind``, a group naming
            an unknown key, or as ``birnbaum_importance`` and
            ``parameter_sensitivity`` do.
        NotImplementedError
            As they do.

        Examples
        --------
        Two units in series, up 10/11 and 4/5 of the time: a uniform change
        of their unavailabilities moves the system's by ``0.8 dU_a +
        (10/11) dU_b`` (the Birnbaum importances):

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.1]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.25]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> shares = rbd.differential_importance()
        >>> {node: round(share, 4) for node, share in shares.items()}
        {'a': 0.4681, 'b': 0.5319}

        A proportional change weighs each by its unavailability, ``0.8 /
        11`` against ``(10/11) / 5``:

        >>> shares = rbd.differential_importance(change="proportional")
        >>> round(shares["b"], 4)
        0.7143
        """
        _shutdowns.refuse(self, "differential_importance")
        return _repairable_importance.differential_importance(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            window=window,
            state=state,
            over=over,
            change=change,
            kind=kind,
            improving=improving,
            groups=groups,
            rel_step=rel_step,
        )

    _MAX_PLAYERS = _repairable_importance._MAX_PLAYERS

    def availability_rate(
        self,
        x,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        state=None,
    ) -> RateBreakdown:
        """How fast the system's availability is changing at each time
        ``x`` from new (or from the components' ``state``), and which
        components are moving it.

        In the guide's Greeks it is *theta*: what is moving the system now (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        The components failing and recovering independently, the system's
        point availability is multilinear in theirs, so

        ``dA/dt = sum_i I_B^i(t) dA_i/dt``

        exactly, ``I_B^i(t)`` component ``i``'s Birnbaum importance at the
        components' point availabilities then: each term is what that
        component is doing to the system, pulling it down (negative) as it
        wears or fails, or up as it is restored, and the terms add up to
        the system's rate. A component's ``dA_i/dt`` is the rate of change
        of its point availability (see ``point_availability``), by
        differences on the grid that is worked out on, so the rates are
        numerical. The down times kept off the
        grid (a repair or maintenance that starts at a known time) are
        differentiated on their own scale, however short, so the
        rates just after a scheduled event are as close.

        At a scheduled event a component's availability can jump: a block
        replacement or test that takes it off line, maintenance due at a
        fixed age from new. The system's jumps there are reported apart,
        each split among the components that jump together along the
        straight path between their values before and after, which, the
        system being multilinear, gives parts that add up to the jump.

        At 0, and at the time of a jump or of any other scheduled event, or
        when the first units to fail are back from a repair of a fixed length,
        it is the limit of the rate just after it. Where there is none, as
        units put in at one time with a life of shape under 1 start to fail at
        a rate without end, it is nan, with a warning that names the
        components.

        With limited repair crews or common-cause groups the components no
        longer fail and recover independently, and the parts come from
        the crews' or the groups' Markov chains. The system's rate
        is ``p(t) Q u``, ``p(t)`` the chain's states' probabilities,
        ``Q`` its generator and ``u`` the system up in each state; each
        transition is one component's failure or repair (a crew finishing
        a repair and taking the next job belongs to the repair that freed
        it), so ``Q`` splits into each component's transitions, and each
        part, ``p(t) Q_i u``, is exact. A nested RBD, with crews of its
        own, takes its part as an independent component does. In a
        common-cause group, a member's own cause and its repairs are its
        part, and the causes that strike more than one member are the
        group's, under the tuple of its members. A hidden group's members
        are found at their tests, where the system jumps: as tests change
        the members' joint states, which are not independent, a jump with
        a test in it is split by the Shapley value of each test and node
        that changes then, worked out exactly (for independent nodes alone,
        the same as the path).

        Parameters
        ----------
        x : float or array-like
            Times from new (or from ``state``).
        working_nodes : Collection[Hashable], optional
            Nodes held working: their part is 0.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, likewise.
        state : dict or str, optional
            The components' current states, as for ``point_availability``.

        Returns
        -------
        RateBreakdown
            The system's ``rate`` (a float for a number ``x``, else an array
            in its shape) and each component's part in it (``node_rate``;
            a common-cause group's shared causes' under the tuple of its
            members), and the jumps after 0 and up to the last of ``x``
            (``jump_times``, ``jumps``, ``node_jumps``).

        Raises
        ------
        ValueError
            For a negative or non-finite time, or as
            ``point_availability`` does.
        NotImplementedError
            As ``point_availability`` does, or with more than 12 tests and
            nodes changing at one instant, a common-cause group's tests
            among them.

        Examples
        --------
        Two pumps in parallel, wearing out, and a valve after them that
        fails at a constant rate. Early on it is the valve that pulls the
        system down; by 8, it has settled, and the pumps' wear does:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> def unit(life):
        ...     return {
        ...         "reliability": life,
        ...         "repairability": surv.Exponential.from_params([1.0]),
        ...     }
        >>> rbd = RepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": unit(surv.Weibull.from_params([10, 3])),
        ...         "p2": unit(surv.Weibull.from_params([10, 3])),
        ...         "v": unit(surv.Exponential.from_params([0.02])),
        ...     },
        ... )
        >>> rate = rbd.availability_rate([2.0, 8.0])
        >>> rate.node_rate["v"].round(5).tolist()
        [-0.0026, -1e-05]
        >>> rate.node_rate["p1"].round(5).tolist()
        [-3e-05, -0.00156]
        """
        _shutdowns.refuse(self, "availability_rate")
        return _repairable_importance.availability_rate(
            self,
            x=x,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            state=state,
        )

    @_times_first("window")
    @_long_run.follows_upgrades
    def barlow_proschan_importance(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        window=None,
        state=None,
    ) -> dict:
        """Each component's share of the system's failures: the probability
        that a system failure is caused by the component's (Barlow &
        Proschan, 1975), in the long run or over a window from new
        (or from the components' ``state``).

        In the guide's Greeks it is *theta*, integrated: who caused the
        failures (see [Sensitivities: the Greeks](../guide/greeks.md)).

        A component's failure fails the system when the component is
        critical then, which it is with probability ``I_B^i(t)``, so the
        system's failures are ``sum_i integral I_B^i(t) dM_i(t)``,
        ``M_i(t)`` the component's expected failures by ``t``: each term is
        the system failures that component causes, and its share of the sum
        is its Barlow-Proschan importance. In the long run it is its share
        of ``system_failure_frequency``; over a window, of
        ``expected_failures`` (the exact counterpart of the simulated
        ``failure_criticality_index.per_system_failure``). Failures of
        several components at one instant (exact lifetimes, units dead on
        arrival) are taken one at a time, in the diagram's order, as the
        simulation takes them: of two units in parallel that fail at once,
        the later in ``components`` fails the system.

        With common-cause groups, a cause that strikes several members at
        once is counted for the group, under the tuple of its members, and
        one that strikes a member alone for that member; with limited
        repair crews, the shares come from the crews' chain, its
        components' failures at their rates in each state, over a window
        from its transient probabilities.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Nodes held working (they cause nothing).
        broken_nodes : Collection[Hashable], optional
            Nodes held failed (likewise).
        window : float or array-like, optional
            Over ``[0, window)`` (one share for each window); by default
            the long run.
        state : dict or str, optional
            With ``window``, the components' current states, as for
            ``expected_failures``.

        Returns
        -------
        dict
            Each component's share (and each common-cause group's, under
            the tuple of its members), adding up to 1: floats in the long
            run or for one window, else arrays in the windows' shape. NaN
            where the system cannot fail.

        Raises
        ------
        ValueError
            For ``state`` without a window, a window that is not a positive
            length, or as ``system_failure_frequency`` and
            ``expected_failures`` do.
        NotImplementedError
            As ``system_failure_frequency`` and ``expected_failures`` do.

        Examples
        --------
        Two units in series, failing at rates 0.2 and 0.5 and repaired at
        rate 1: in the long run a share of the system's failures in
        proportion to each one's rate, while the system is up:

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": {"reliability": E([0.2]), "repairability": E([1.0])},
        ...         "b": {"reliability": E([0.5]), "repairability": E([1.0])},
        ...     },
        ... )
        >>> shares = rbd.barlow_proschan_importance()
        >>> {node: round(share, 4) for node, share in shares.items()}
        {'a': 0.2857, 'b': 0.7143}
        """
        _shutdowns.refuse(self, "barlow_proschan_importance")
        return _repairable_importance.barlow_proschan_importance(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            window=window,
            state=state,
        )

    @_long_run.follows_upgrades
    def pfd_breakdown(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> PFDBreakdown:
        """Where a safety function's average probability of failure on
        demand (PFDavg) comes from: each component's share, and each
        common-cause group's, adding up to the PFDavg.

        For a protective function tested periodically, the long-run
        unavailability (``mean_unavailability``) is its PFDavg; for any
        other diagram this splits its long-run unavailability the same way.

        In plain words: the function is down whenever every component of
        some minimal cut set is down. The **common-cause share** is what
        the PFDavg would fall by if the groups' shared causes never struck
        (each member keeping its own failures), split among the groups by
        their Shapley value where there are several. The rest, the
        **independent part**, is the PFDavg of the diagram without shared
        causes, and is shared among the components: each moment the
        function is down because a set of components is down together is
        shared equally among them, so a single element in series takes
        all of its own downtime and a redundant pair splits its
        coincident downtime half and half (overlaps of cut sets are
        corrected by inclusion-exclusion, and the corrections shared out
        the same way, so nothing is counted twice).

        As a formula: at each time ``t`` of the test schedules' period the
        components of the diagram without shared causes are independent,
        the system down with probability ``Q(q(t))``, multilinear in the
        components' ``q``; component ``i`` takes its Aumann-Shapley value
        ``q_i(t) integral_0^1 dQ/dq_i(s q(t)) ds``, averaged over the
        period. The shares add up to ``Q`` at every time, so to the
        PFDavg; each term ``c q_A q_B ...`` of ``Q`` gives ``1/k`` of
        itself to each of its ``k`` components; and to first order (rare
        failures) a component's share is the sum, over its minimal cut
        sets, of each set's own PFDavg over its size. See [where the
        PFDavg comes
        from](../guide/system-maintenance.md#where-the-pfdavg-comes-from).

        Exact (or numerical) as ``mean_unavailability`` is, and refused
        where it is; see ``analysis_routes()``.

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Nodes held working (they take no share).
        broken_nodes : Collection[Hashable], optional
            Nodes held failed (they take their share of the downtime they
            are part of).

        Returns
        -------
        PFDBreakdown
            The PFDavg, its independent and common-cause parts, each
            component's and group's share, and each as a fraction.

        Raises
        ------
        NotImplementedError
            As ``mean_unavailability`` does, or with more than eight
            common-cause groups.

        Examples
        --------
        Two shutdown valves in parallel (1oo2), proof-tested yearly, with a
        5% common cause: the shared failures are most of the PFDavg.

        >>> import surpyval as surv
        >>> from repyability import BetaFactor, CCFGroup, RepairableRBD
        >>> valve = {
        ...     "reliability": surv.Exponential.from_params([2e-6]),
        ...     "repairability": "instant",
        ...     "inspection": {"interval": 8760.0},
        ... }
        >>> rbd = RepairableRBD(
        ...     [("s", "v1"), ("s", "v2"), ("v1", "t"), ("v2", "t")],
        ...     {"v1": valve, "v2": valve},
        ...     ccf_groups=[CCFGroup(["v1", "v2"], BetaFactor(0.05))],
        ... )
        >>> result = rbd.pfd_breakdown()
        >>> f"{result.pfd_avg:.4e}"
        '5.2901e-04'
        >>> {key: round(share, 3) for key, share in result.fractions.items()}
        {'v1': 0.086, 'v2': 0.086, ('v1', 'v2'): 0.828}
        """
        return _repairable_importance.pfd_breakdown(
            self, working_nodes=working_nodes, broken_nodes=broken_nodes
        )

    @_times_first()
    @_long_run.follows_upgrades
    def joint_importance(
        self,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        x=None,
        window=None,
        state=None,
    ) -> dict:
        """The joint (second-order) importance of each pair of components:
        whether improving the two together is worth more than improving
        each, in the long run, at times ``x`` or over a window.

        In the guide's Greeks it is *gamma*: complements or substitutes (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        ``JRI(i, j) = d2A / dA_i dA_j = A(1_i, 1_j) - A(1_i, 0_j) -
        A(0_i, 1_j) + A(0_i, 0_j)``, the system's availability with
        component ``i`` up or down and ``j`` up or down: how much ``j``'s
        Birnbaum importance rises when ``i`` goes from down to up. Positive,
        the two are complements, as in series: improving either makes
        improving the other worth more. Negative, they are substitutes, as
        in parallel. It is each component's Birnbaum importance with the
        other held up, less that with it held down, as
        ``birnbaum_importance`` works them out, with ``x``, ``window`` and
        ``state``; with limited repair crews, each pair held in the crews'
        chain. With common-cause groups, the system's availability given
        each of the pair up and down is conditioned on their states, as
        ``birnbaum_importance`` conditions on one: two members of one
        group on their joint state, from the group's chain, and a
        component outside the groups held (see [Common-cause
        failures](../guide/common-cause.md)).

        Parameters
        ----------
        working_nodes : Collection[Hashable], optional
            Components held up: their pairs are 0.
        broken_nodes : Collection[Hashable], optional
            Components held down, likewise.
        x : float or array-like, optional
            Times from new (or from ``state``), as for
            ``birnbaum_importance`` (at a test's instant, of the state
            just after it); by default the long run.
        window : float, optional
            Over ``[0, window)`` instead, as for ``birnbaum_importance``.
        state : dict or str, optional
            With ``x`` or ``window``, the components' current states.

        Returns
        -------
        dict
            ``{(i, j): JRI}`` for each pair once, its components' names
            in order as text, and found either way round (the measure is
            symmetric): floats but for an array ``x``.

        Raises
        ------
        ValueError
            As ``birnbaum_importance`` does.
        NotImplementedError
            As ``birnbaum_importance`` does.

        Examples
        --------
        Two units in parallel, then a third, each up 10/11 of the time: the
        pair are substitutes, and each is a complement of the third.

        >>> import surpyval as surv
        >>> from repyability import RepairableRBD
        >>> E = surv.Exponential.from_params
        >>> unit = {"reliability": E([0.1]), "repairability": E([1.0])}
        >>> rbd = RepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        ...     {"a": unit, "b": unit, "c": unit},
        ... )
        >>> {pair: round(v, 4) for pair, v in rbd.joint_importance().items()}
        {('a', 'b'): -0.9091, ('a', 'c'): 0.0909, ('b', 'c'): 0.0909}
        """
        _shutdowns.refuse(self, "joint_importance")
        return _repairable_importance.joint_importance(
            self,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            x=x,
            window=window,
            state=state,
        )
