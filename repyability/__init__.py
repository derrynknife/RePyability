"""RePyability: the reliability of systems, built from fitted component
models.

A system is a reliability block diagram over its components' lifetime
models (surpyval's fits, or anything with ``sf`` and ``ff``), worked out
exactly or numerically where it can be, and simulated on request:

- ``NonRepairableRBD``: reliability over time, the MTTF, B-lives,
  importance and the Greeks, allocation, and uncertainty from fitted models.
- ``RepairableRBD``: availability (long run, over time and over a mission,
  and the unavailability to its own precision), failures and costs,
  maintenance, inspections, spares, repair crews, and simulated histories.
- ``FaultTree``, ``Network``, ``PhasedMission`` and ``EventTree``: the other
  ways to draw a system, and ``MarkovModel`` a system given by its states;
  ``StandbyModel``, ``LoadSharingModel``, ``RepeatedNode``, ``CCFGroup``,
  ``FunctionalDependency`` and ``Cascade`` the dependencies within one.
- ``stress_strength`` and ``stress_strength_over_time``: the chance a
  strength exceeds a stress (interference), exact or numerical.

Every class and function here is imported from the top-level package::

    from repyability import NonRepairableRBD, RepairableRBD

Each analysis says whether it is exact, numerical, simulated or refused for
a diagram: ``rbd.analysis_routes()``. Each result class has ``to_dict()``,
for ``json.dumps``.

The user guide, the course and the API reference:
https://derrynknife.github.io/RePyability/
"""

from repyability._version import __version__
from repyability.event_tree import EventTree
from repyability.fault_tree import FaultTree
from repyability.maintenance import (
    AgePolicy,
    AgeReplacementValue,
    AtShutdown,
    BlockPolicy,
    CalendarPolicy,
    CalendarReplacement,
    ConditionPolicy,
    CostDistribution,
    CountDistribution,
    DatedChoice,
    DatedReplacement,
    DelayEffect,
    FailureFinding,
    FailureFindingWindow,
    FailureLimitPolicy,
    ImperfectRepair,
    Inspection,
    InspectionRounds,
    LayeredVisits,
    MaintenancePolicy,
    NextReplacement,
    NextReplacementOnDates,
    OnCondition,
    OnRule,
    Opportunities,
    Opportunity,
    OpportunityPrice,
    OpportunityPrices,
    OptionValue,
    OverhaulReplacePolicy,
    PlannedReplacement,
    Prices,
    RatioChoice,
    RenewalForecast,
    RepairOrReplace,
    RepairOrReplacePolicy,
    ReplacementChoice,
    ReplacementComparison,
    ReplacementRule,
    Restoration,
    RuleCost,
    RunToFailure,
    ScheduledReplacement,
    ScheduleValue,
    ShutdownPolicy,
    ShutdownRoute,
    SkipValue,
    SlackEffect,
    SlowSolverWarning,
    SwitchTime,
    TotalCostDistribution,
    TotalWindowCosts,
    UnitDecision,
    UnitPlan,
    Upgrade,
    WindowCosts,
    WindowCounts,
    best_switch_time,
    failure_finding,
    failure_finding_window,
    layered_cost_rate,
    on_condition,
    operating_schedule_value,
    optimal_failure_finding_interval,
    optimal_layered_visits,
    optimal_on_condition_interval,
    run_to_failure,
    scheduled_replacement,
    total_cost_by_window,
)
from repyability.markov_model import MarkovModel
from repyability.network import Network
from repyability.non_repairable import NonRepairable
from repyability.rbd._bayesian_life import PosteriorPredictive
from repyability.rbd._contract import value_plan
from repyability.rbd._mission_results import (
    MissionDrivers,
    MissionPhaseSummary,
    MissionSummary,
)
from repyability.rbd._mission_settings import BlockSetting, MissionPhase
from repyability.rbd._model_utils import model_parameters
from repyability.rbd._processes import process_spec
from repyability.rbd._streams import seed_entropy
from repyability.rbd._value_now import PlanEvent
from repyability.rbd.campaign import Campaign, Leg
from repyability.rbd.ccf import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    Shocks,
)
from repyability.rbd.chunks import SimulationChunk
from repyability.rbd.contracts import AvailabilityContract
from repyability.rbd.degrading_node import DegradingNode
from repyability.rbd.demand import DemandSchedule
from repyability.rbd.dependencies import Cascade, FunctionalDependency
from repyability.rbd.engines import warm_up
from repyability.rbd.helper_classes import (
    PerfectReliability,
    PerfectUnreliability,
)
from repyability.rbd.joint_node import JointNode
from repyability.rbd.load_sharing_node import LoadSharingModel
from repyability.rbd.markov_node import MarkovComponent
from repyability.rbd.node_state import NodeState
from repyability.rbd.non_repairable_rbd import NonRepairableRBD
from repyability.rbd.phased_mission import PhasedMission
from repyability.rbd.programme import MissionProgramme, ProgrammeTask
from repyability.rbd.rbd import RBD
from repyability.rbd.redundancy_allocation import ComponentOption
from repyability.rbd.regression_node import RegressionNode, covariate_count
from repyability.rbd.repairable_rbd import RepairableRBD
from repyability.rbd.repeated_node import RepeatedNode
from repyability.rbd.repeated_standby_node import RepeatedStandbyNode
from repyability.rbd.results import (
    ActionValue,
    ArchitecturalConstraints,
    AvailabilityAllocation,
    AvailabilityKinds,
    AvailabilityResult,
    CampaignCompletion,
    CampaignFailures,
    CampaignMissions,
    CampaignState,
    CampaignStates,
    CapacityDistribution,
    ConditionalProbabilities,
    ConditionalRun,
    ConfidenceInterval,
    ControlVariate,
    CoreStructure,
    CostByWindow,
    CostResult,
    CrewJob,
    CrewStates,
    Criticalities,
    Delivery,
    DowntimeDesign,
    DowntimeRiskResult,
    EventsByWindow,
    ExceedanceFrequencies,
    ExpectedConsequence,
    ExpectedCost,
    ExpectedEvents,
    ExpectedNPV,
    ExpectedVisits,
    FailureCriticalityIndex,
    FailureForecast,
    FirstFailureBounds,
    ImportanceTable,
    ItemAvailability,
    Lever,
    MaintenanceEffect,
    MaintenancePlan,
    MarkovCost,
    ModelParameters,
    NextActions,
    NodeActionRates,
    NPVComparison,
    NPVDistribution,
    NPVUncertainty,
    OutcomeFrequencies,
    PFDBreakdown,
    PlanRobustness,
    PlanVsActual,
    PrimeImplicant,
    ProgrammeResult,
    ProgrammeSpares,
    ProgrammeStock,
    RankedCutSet,
    RateBreakdown,
    RedundancyAllocation,
    ReliabilityAllocation,
    ReliabilityRedundancyAllocation,
    RepairLevels,
    ReplacementCycle,
    RestorationCriticalityIndex,
    SafetyFunctionResult,
    SequenceFrequencies,
    SequenceProbabilities,
    SILBand,
    SimplifiedSafetyFormulas,
    SimulatedSparesStock,
    SimulatedSwitchTime,
    SimulationSamples,
    SparesAllocation,
    SparesDemand,
    SparesStock,
    StressStrengthCurve,
    StressStrengthResult,
    StructureSummary,
    TimelineSimulation,
    TornadoResult,
    TornadoRow,
    TotalCostAllocation,
    UncertaintyImportance,
    UncertaintyResult,
    UpAndDownTimes,
    UpDownImportance,
    ValueChange,
    ValueNow,
)
from repyability.rbd.routes import AnalysisRoute, AnalysisRoutes
from repyability.rbd.safety_function import (
    SafetyChannel,
    SafetyFunction,
    architectural_sil,
    sil_band,
)
from repyability.rbd.shards import run_shard
from repyability.rbd.shocks import shock_nodes
from repyability.rbd.standby_node import StandbyModel
from repyability.rbd.uncertainty import error_factor
from repyability.repairable import (
    Repairable,
    minimal_repair_time_to_nth_failure,
)
from repyability.schemas import npv_schema
from repyability.stress_strength import (
    stress_strength,
    stress_strength_over_time,
)
from repyability.timelines import Timeline, Timelines
from repyability.value import ValueSchedule

__all__ = [
    "__version__",
    # System models
    "RBD",
    "NonRepairableRBD",
    "RepairableRBD",
    "FaultTree",
    "PhasedMission",
    "MissionPhase",
    "BlockSetting",
    "MissionSummary",
    "MissionPhaseSummary",
    "MissionDrivers",
    "Campaign",
    "Leg",
    "CampaignState",
    "CampaignCompletion",
    "CampaignMissions",
    "CampaignFailures",
    "CampaignStates",
    "MissionProgramme",
    "ProgrammeTask",
    "ProgrammeSpares",
    "ProgrammeStock",
    "ProgrammeResult",
    "Network",
    # Component models
    "NonRepairable",
    "Repairable",
    "RepairOrReplace",
    "StandbyModel",
    "DegradingNode",
    "LoadSharingModel",
    "MarkovComponent",
    "MarkovModel",
    "ExpectedVisits",
    "MarkovCost",
    "RepeatedNode",
    "RepeatedStandbyNode",
    # Helpers
    "PerfectReliability",
    "PerfectUnreliability",
    "NodeState",
    "RegressionNode",
    "JointNode",
    "PosteriorPredictive",
    "BetaFactor",
    "MGL",
    "AlphaFactor",
    "CCFGroup",
    "Shocks",
    "shock_nodes",
    "FunctionalDependency",
    "Cascade",
    "minimal_repair_time_to_nth_failure",
    "error_factor",
    "ComponentOption",
    # Stress-strength interference
    "stress_strength",
    "stress_strength_over_time",
    # Maintenance planning
    "Opportunity",
    "Opportunities",
    "OpportunityPrices",
    "OpportunityPrice",
    "SlowSolverWarning",
    # Up/down histories
    "Timeline",
    "Timelines",
    # Result types
    "AnalysisRoute",
    "AnalysisRoutes",
    "AvailabilityResult",
    "CapacityDistribution",
    "Delivery",
    "DemandSchedule",
    "ConditionalRun",
    "ConfidenceInterval",
    "ControlVariate",
    "CostResult",
    "ExpectedCost",
    "ExpectedEvents",
    "FirstFailureBounds",
    "ExpectedNPV",
    "NPVDistribution",
    "SimulatedSwitchTime",
    "DowntimeDesign",
    "DowntimeRiskResult",
    "NPVComparison",
    "NPVUncertainty",
    "AvailabilityContract",
    "ValueSchedule",
    "MaintenanceEffect",
    "AvailabilityKinds",
    "ItemAvailability",
    "UpAndDownTimes",
    "PlanVsActual",
    "PlanEvent",
    "ValueNow",
    "ValueChange",
    "NextActions",
    "ActionValue",
    "EventsByWindow",
    "CostByWindow",
    "StructureSummary",
    "CoreStructure",
    "NodeActionRates",
    "CrewJob",
    "CrewStates",
    "ReplacementCycle",
    "SimulationSamples",
    "ConditionalProbabilities",
    "ImportanceTable",
    "PrimeImplicant",
    "RankedCutSet",
    "ModelParameters",
    "Lever",
    "TornadoResult",
    "TornadoRow",
    "RedundancyAllocation",
    "ReliabilityRedundancyAllocation",
    "TotalCostAllocation",
    "UncertaintyResult",
    "UncertaintyImportance",
    "Criticalities",
    "StressStrengthResult",
    "StressStrengthCurve",
    "UpDownImportance",
    "FailureCriticalityIndex",
    "RestorationCriticalityIndex",
    "MaintenancePolicy",
    # A unit's maintenance plan and its parts (UC-63)
    "AgePolicy",
    "AtShutdown",
    "BlockPolicy",
    "CalendarReplacement",
    "ConditionPolicy",
    "ImperfectRepair",
    "Inspection",
    "InspectionRounds",
    "OnRule",
    "UnitPlan",
    "Prices",
    "Restoration",
    "Upgrade",
    "FailureLimitPolicy",
    "OverhaulReplacePolicy",
    "RepairOrReplacePolicy",
    "UnitDecision",
    "FailureForecast",
    "SkipValue",
    "ReplacementComparison",
    "OptionValue",
    "DelayEffect",
    "AgeReplacementValue",
    "SlackEffect",
    "RenewalForecast",
    "CostDistribution",
    "WindowCosts",
    "CountDistribution",
    "WindowCounts",
    "TotalCostDistribution",
    "TotalWindowCosts",
    "total_cost_by_window",
    "LayeredVisits",
    "RatioChoice",
    "optimal_layered_visits",
    "layered_cost_rate",
    "RunToFailure",
    "ScheduledReplacement",
    "FailureFinding",
    "FailureFindingWindow",
    "OnCondition",
    "run_to_failure",
    "scheduled_replacement",
    "failure_finding",
    "failure_finding_window",
    "optimal_failure_finding_interval",
    "on_condition",
    "optimal_on_condition_interval",
    "NextReplacement",
    "ReplacementChoice",
    "CalendarPolicy",
    "ShutdownPolicy",
    "ShutdownRoute",
    "ReplacementRule",
    "RuleCost",
    "DatedReplacement",
    "DatedChoice",
    "NextReplacementOnDates",
    "PlannedReplacement",
    "ScheduleValue",
    "SwitchTime",
    "operating_schedule_value",
    "best_switch_time",
    "MaintenancePlan",
    "PlanRobustness",
    "RateBreakdown",
    "PFDBreakdown",
    "EventTree",
    "SequenceProbabilities",
    "SequenceFrequencies",
    "OutcomeFrequencies",
    "ExpectedConsequence",
    "ExceedanceFrequencies",
    "SafetyChannel",
    "SafetyFunction",
    "SafetyFunctionResult",
    "SILBand",
    "SimplifiedSafetyFormulas",
    "ArchitecturalConstraints",
    "sil_band",
    "architectural_sil",
    "AvailabilityAllocation",
    "ReliabilityAllocation",
    "SparesDemand",
    "SimulatedSparesStock",
    "SparesAllocation",
    "RepairLevels",
    "SparesStock",
    "TimelineSimulation",
    "SimulationChunk",
    "run_shard",
    "warm_up",
    "value_plan",
    "npv_schema",
    "seed_entropy",
    "model_parameters",
    "covariate_count",
    "process_spec",
]


def _readable_help() -> None:
    # The API reference's cross-references read as names in help() (#238).
    from repyability.rbd.rbd import Pairs
    from repyability.utils.docs import readable_docstrings

    readable_docstrings([globals()[name] for name in __all__[1:]] + [Pairs])


_readable_help()
