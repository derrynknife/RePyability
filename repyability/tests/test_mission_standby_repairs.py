"""Missions whose blocks are repaired while others stand by (the rules of
the phased missions guide's "Repair with blocks on standby").

The simulation is held to the rules played one mission at a time, from
the guide's words, with lives and repairs on a coarse grid so that events
fall at one instant too. The Markov chain is held to closed forms, to
chains written out by hand, to ``RepairableRBD.first_failure_sf`` for a
phase whose blocks are one standby group, and to the simulation.
"""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import (
    BlockSetting,
    MissionPhase,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RepairableRBD,
)
from repyability.rbd import _mission_chain, _mission_runs
from repyability.tests.accuracy.missions_repairs import Mission, Phase
from repyability.tests.accuracy.systems import Stages
from repyability.tests.catalogue import mission_kinds


def E(rate: float):
    return surv.Exponential.from_params([rate])


def spare(start: float = 1.0, dormancy: float = 0.0) -> BlockSetting:
    return BlockSetting(
        state="standby", start_probability=start, dormancy_factor=dormancy
    )


PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def pair(la: float, lb: float) -> NonRepairableRBD:
    return NonRepairableRBD(PARALLEL, {"a": E(la), "b": E(lb)})


# ----------------------------------------------------------------------
# The rules, one mission at a time
# ----------------------------------------------------------------------


def by_the_rules(phases, works, lives, repairs, answers, answers_again):
    """One mission played an event at a time from the guide's rules, which
    its comments number.

    ``phases``: each its duration and its settings, the state and the
    dormancy of each block it names, in order (any other is working).
    ``works``: whether the diagram works with a set of blocks up.
    ``lives``: each block's lives in turn. ``repairs``: each repaired
    block's repair times in turn. ``answers[j, node]``: whether the unit
    on standby as phase ``j`` starts would start in it;
    ``answers_again[node][k]``, whether the block does back from its
    ``k``-th repair. Returns the number of the phase it fails in and when
    (``None`` if it gets through), and the blocks on standby started in
    each phase."""
    nodes = list(lives)
    turn = dict.fromkeys(nodes, 0)
    left = {n: lives[n][0] for n in nodes}
    state = dict.fromkeys(nodes, "running")
    back = {}
    started = []
    t = 0.0

    def found_failed(n):
        state[n] = "failed"
        if n in repairs:
            back[n] = t + repairs[n][turn[n]]

    for j, (duration, settings) in enumerate(phases):
        stop = t + duration
        spares = [n for n, (how, _) in settings.items() if how == "standby"]
        ages = {n: settings[n][1] for n in spares}
        unneeded = {n for n, (how, _) in settings.items() if n not in spares}
        starts = {n: answers[j, n] for n in spares}
        started.append(set())

        def up(*without):
            return {n for n in nodes if state[n] == "running"} - {*without}

        def meets(blocks):
            return works(blocks | unneeded)

        # 3 (a phase that has it running finds it), and 4.
        for n in nodes:
            if state[n] == "unseen" and n not in spares:
                found_failed(n)
            elif state[n] in ("running", "idle"):
                state[n] = "idle" if n in spares else "running"
        while True:
            if not meets(up()):
                # 1. First the repaired blocks that wait, then the spares.
                waiting = [
                    n for n in nodes if n in repairs and n not in spares
                ]
                fresh = []
                for n in waiting + spares:
                    if state[n] == "unseen":
                        found_failed(n)
                    elif state[n] == "idle" and not starts.get(n, True):
                        found_failed(n)
                    elif state[n] == "idle":
                        state[n] = "running"
                        fresh.append(n)
                        if meets(up()):
                            break
                if not meets(up()):
                    return j, t, started
                for n in reversed(fresh):
                    if meets(up(n)):
                        state[n] = "idle"
                    elif n in spares:
                        started[j].add(n)
            # On to whatever is next: a failure, a block back or the end.
            fails = {
                n: t
                + (left[n] if state[n] == "running" else left[n] / ages[n])
                for n in nodes
                if state[n] == "running"
                or (state[n] == "idle" and ages.get(n, 0.0) > 0.0)
            }
            then = min([stop, *fails.values(), *back.values()])
            for n in nodes:
                if state[n] == "running":
                    left[n] -= then - t
                elif state[n] == "idle":
                    left[n] -= ages.get(n, 0.0) * (then - t)
            t = then
            failing = [n for n, when in fails.items() if when == t]
            for n in failing:
                if state[n] == "running":
                    found_failed(n)
                else:
                    state[n] = "unseen"
            # 5. The diagram is read after the failures, before the rest.
            if failing:
                continue
            if t == stop:
                break
            # 2.
            n = next(n for n in nodes if back.get(n) == t)
            del back[n]
            turn[n] += 1
            left[n] = lives[n][turn[n]]
            if n in spares:
                state[n] = "idle"
                starts[n] = answers_again[n][turn[n] - 1]
                continue
            in_its_place = [
                k
                for k in spares
                if state[k] == "running"
                and meets(up(k) | {n})
                and not meets(up(k))
            ]
            state[n] = "idle" if in_its_place else "running"
    return None, None, started


class Given:
    """The repaired blocks' later lives, their repairs and whether they
    start (as uniforms: under a half, they do), as given: a row for each
    of a block's units, a column for each mission."""

    def __init__(self, lives, repairs, answers):
        self.lives, self.repairs, self.answers = lives, repairs, answers

    def life(self, node, k):
        return self.lives[node][k]

    def repair(self, node, k):
        return self.repairs[node][k]

    def start(self, node, k):
        return np.where(self.answers[node][k - 1], 0.25, 0.75)


VOTED = [("s", "a"), ("s", "b"), ("s", "c"), ("a", "v"), ("b", "v")]
VOTED += [("c", "v"), ("v", "d"), ("d", "t")]
PAIRS = [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "c")]
PAIRS += [("v", "d"), ("c", "t"), ("d", "t")]
BRIDGE = [("s", "a"), ("s", "b"), ("a", "c"), ("a", "e"), ("b", "e")]
BRIDGE += [("e", "c"), ("b", "d"), ("e", "d"), ("c", "t"), ("d", "t")]

#: Diagrams, and whether each works with a set of blocks up, by hand.
DIAGRAMS = {
    "pair": (PARALLEL, {}, lambda up: bool(up & {"a", "b"})),
    "vote": (
        VOTED,
        {"v": 2},
        lambda up: "d" in up and len(up & {"a", "b", "c"}) >= 2,
    ),
    "pairs": (
        PAIRS,
        {},
        lambda up: bool(up & {"a", "b"}) and bool(up & {"c", "d"}),
    ),
    "bridge": (
        BRIDGE,
        {},
        lambda up: any(
            path <= up
            for path in (
                {"a", "c"},
                {"b", "d"},
                {"a", "e", "d"},
                {"b", "e", "c"},
            )
        ),
    ),
}


def drawn_on_a_grid(name, rng):
    """A random mission on the diagram ``name``: the mission, and its
    phases as ``by_the_rules`` reads them."""
    edges, k, _ = DIAGRAMS[name]
    nodes = sorted({n for edge in edges for n in edge} - {"s", "t", "v"})
    models = {n: E(0.1) for n in nodes}
    if any("v" in edge for edge in edges):
        models["v"] = PerfectReliability
    rbd = NonRepairableRBD(edges, models, k)
    read, phases = [], []
    for j in range(int(rng.integers(1, 4))):
        blocks, settings = {}, {}
        for n in map(str, rng.permutation(nodes)):
            u = rng.random()
            if u < 0.55:
                dormancy = float(rng.choice([0.0, 0.5, 1.0]))
                blocks[n] = spare(0.5, dormancy)
                settings[n] = ("standby", dormancy)
            elif u < 0.65 and j:
                blocks[n] = "not_needed"
                settings[n] = ("not_needed", 0.0)
        duration = float(rng.integers(0, 11))
        phases.append(MissionPhase(f"phase {j}", duration, blocks=blocks))
        read.append((duration, settings))
    repaired = [n for n in nodes if rng.random() < 0.7] or nodes[:1]
    mission = PhasedMission.from_diagram(
        rbd, phases, repairability={n: E(0.5) for n in repaired}
    )
    return mission, read


@pytest.mark.parametrize("name", sorted(DIAGRAMS))
def test_the_simulation_plays_each_mission_by_the_rules(name):
    works = DIAGRAMS[name][2]
    rng = np.random.default_rng(sorted(DIAGRAMS).index(name))
    size, turns = 40, 24
    outcomes = set()
    for _ in range(40):
        mission, phases = drawn_on_a_grid(name, rng)
        nodes = list(mission.components)
        lives = {n: rng.integers(1, 9, (turns, size)) * 1.0 for n in nodes}
        repairs = {
            n: rng.integers(1, 6, (turns, size)) * 1.0
            for n in mission.repairability
        }
        answers = {
            (j, n): rng.random(size) < 0.7
            for j in range(len(phases))
            for n in nodes
        }
        again = {n: rng.random((turns, size)) < 0.7 for n in nodes}
        runs = _mission_runs.play(
            mission,
            {n: lives[n][0] for n in nodes},
            size,
            switches=answers,
            source=Given(lives, repairs, again),
        )
        for m in range(size):
            phase, when, started = by_the_rules(
                phases,
                works,
                {n: v[:, m] for n, v in lives.items()},
                {n: v[:, m] for n, v in repairs.items()},
                {key: v[m] for key, v in answers.items()},
                {n: v[:, m] for n, v in again.items()},
            )
            if phase is None:
                phase, when = len(phases), np.inf
            assert (runs.phase[m], runs.time[m]) == (phase, when)
            seen = [set() for _ in started]
            for (j, n), began in runs.started.items():
                if began[m]:
                    seen[j].add(n)
            assert seen == started
            outcomes.add((phase == len(phases), any(started)))
    # Missions got through and failed, with take-overs and without.
    assert len(outcomes) == 4


# ----------------------------------------------------------------------
# The chain: closed forms and chains written out
# ----------------------------------------------------------------------


def cold_pair(rate: float, repair: float, duration: float) -> PhasedMission:
    """One of two like units running, the other on cold standby, each
    repaired."""
    return PhasedMission.from_diagram(
        pair(rate, rate),
        [MissionPhase("watch", duration, blocks={"b": "standby"})],
        repairability={"a": E(repair), "b": E(repair)},
    )


@pytest.mark.parametrize("repair", [0.001, 0.1, 5.0])
def test_a_cold_pair_against_its_closed_form(repair):
    # Failures at one rate whichever unit runs, and the mission fails when
    # one comes while the other unit is under repair: R satisfies
    # R'' + (2 l + m) R' + l^2 R = 0 with R(0) = 1 and R'(0) = 0.
    rate, t = 0.01, 500.0
    mission = cold_pair(rate, repair, t)
    middle = -(2.0 * rate + repair) / 2.0
    spread = math.sqrt(repair**2 + 4.0 * rate * repair) / 2.0
    s1, s2 = middle + spread, middle - spread

    def closed(x):
        return (s1 * np.exp(s2 * x) - s2 * np.exp(s1 * x)) / (s1 - s2)

    times = np.linspace(0.0, t, 11)
    np.testing.assert_allclose(
        mission.reliability_over_time(times), closed(times), rtol=1e-12
    )
    assert mission.unreliability() == pytest.approx(1.0 - closed(t), rel=1e-11)


def test_a_cold_pair_s_mean_time_to_failure():
    # Of a mission so long that it surely fails: (2 l + m) / l^2.
    rate, repair = 0.01, 0.1
    mean = (2.0 * rate + repair) / rate**2
    long = cold_pair(rate, repair, 30.0 * mean)
    assert long.mean_time_to_failure() == pytest.approx(mean, rel=1e-9)


@pytest.mark.parametrize("k, units", [(1, 2), (1, 3), (2, 3), (2, 4)])
def test_one_phase_is_the_first_failure_of_a_standby_group(k, units):
    # Like units, k running and the rest cold spares: a repairable
    # diagram's standby group, to its first failure.
    rate, repair, t = 0.02, 0.25, 200.0
    names = [f"u{i}" for i in range(units)]
    rbd = NonRepairableRBD(
        [("s", n) for n in names] + [(n, "v") for n in names] + [("v", "t")],
        {**{n: E(rate) for n in names}, "v": PerfectReliability},
        k={"v": k},
    )
    mission = PhasedMission.from_diagram(
        rbd,
        [MissionPhase("on", t, blocks={n: "standby" for n in names[k:]})],
        repairability={n: E(repair) for n in names},
    )
    group = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": {
                "reliability": E(rate),
                "repairability": E(repair),
                "standby": {"units": units, "k": k},
            }
        },
    )
    times = np.linspace(20.0, t, 10)
    np.testing.assert_allclose(
        mission.reliability_over_time(times),
        group.first_failure_sf(times),
        rtol=1e-10,
    )


def carried(start, generators, times, between):
    """The states' probabilities at the end of each phase: ``start``
    carried by each generator for its time, and by the matrices
    ``between`` across the phases' boundaries."""
    out = [np.asarray(start, dtype=float)]
    for j, (generator, t) in enumerate(zip(generators, times)):
        if j:
            out[-1] = out[-1] @ between[j - 1]
        out.append(out[-1] @ expm(np.asarray(generator, dtype=float) * t))
        out[-2] = out[-1]
    return out[:-1]


def closed_out(rates, states, failed="lost"):
    """The generator on ``states`` with the ``rates`` from one to
    another, and ``failed`` its last."""
    out = np.zeros((len(states) + 1, len(states) + 1))
    index = {s: i for i, s in enumerate([*states, failed])}
    for (one, other), rate in rates.items():
        out[index[one], index[other]] += rate
        out[index[one], index[one]] -= rate
    return out


def test_a_warm_pair_through_two_phases_against_its_chain():
    # a runs and b stands by, warm, starting with probability p; then b
    # runs and a stands by, cold, starting with q. Both are repaired. A
    # state is what a and b are doing: (r)unning, (i)dle, under (m)ending
    # or failed (u)nseen.
    la, lb, ma, mb, f, p, q = 0.03, 0.05, 0.2, 0.4, 0.5, 0.8, 0.7
    first = closed_out(
        {
            ("ri", "ru"): f * lb,
            ("ri", "mr"): la * p,
            ("ri", "lost"): la * (1.0 - p),
            # b is found to have failed idle, and there is no other.
            ("ru", "lost"): la,
            # a, back, waits while b runs in its place, and then starts.
            ("mr", "ir"): ma,
            ("mr", "lost"): lb,
            ("ir", "rm"): lb,
            ("rm", "ri"): mb,
            ("rm", "lost"): la,
        },
        ["ri", "ru", "mr", "ir", "rm"],
    )
    second = closed_out(
        {
            ("ir", "rm"): lb * q,
            ("ir", "lost"): lb * (1.0 - q),
            ("rm", "ri"): mb,
            ("rm", "lost"): la,
            ("ri", "mr"): la,
            ("mr", "ir"): ma,
            ("mr", "lost"): lb,
        },
        ["ir", "rm", "ri", "mr"],
    )
    # The second phase starts: a goes idle and b runs. A b failed unseen
    # is found, and a b under repair goes on so: a is called on.
    called_on = {"rm": q, "lost": 1.0 - q}
    into = {
        "ri": {"ir": 1.0},
        "ru": called_on,
        "mr": {"mr": 1.0},
        "ir": {"ir": 1.0},
        "rm": called_on,
        "lost": {},
    }
    after = ["ir", "rm", "ri", "mr", "lost"]
    between = np.array(
        [[row.get(s, 0.0) for s in after] for row in into.values()]
    )
    ends = carried([1, 0, 0, 0, 0, 0], [first, second], [12.0, 9.0], [between])
    lost_first = ends[0][-1]
    # Of the missions still going, those lost by the second's end.
    lost_second = ends[1][-1]

    mission = PhasedMission.from_diagram(
        pair(la, lb),
        [
            MissionPhase("one", 12.0, blocks={"b": spare(p, f)}),
            MissionPhase("two", 9.0, blocks={"a": spare(q)}),
        ],
        repairability={"a": E(ma), "b": E(mb)},
    )
    failing = mission.phase_failure_probabilities()
    assert failing["one"] == pytest.approx(lost_first, rel=1e-11)
    assert failing["two"] == pytest.approx(lost_second, rel=1e-11)
    assert mission.reliability() == pytest.approx(
        1.0 - lost_first - lost_second, rel=1e-12
    )
    # What each block's part would be, its failures left out: b never
    # failing, only its first start could be missed, and it does not miss.
    without_b = mission.failure_drivers().totals["b"]
    assert mission.unreliability() - without_b == pytest.approx(0.0, abs=1e-12)


def test_a_spare_that_is_not_repaired_fails_once():
    # The duty unit is repaired, its cold spare is not: once the spare has
    # failed, in the duty unit's place, the duty unit carries on alone.
    la, lb, ma, t = 0.05, 0.02, 0.3, 60.0
    chain = closed_out(
        {
            ("ri", "mr"): la,
            ("mr", "ir"): ma,
            ("mr", "lost"): lb,
            ("ir", "r-"): lb,
            ("r-", "lost"): la,
        },
        ["ri", "mr", "ir", "r-"],
    )
    end = np.array([1.0, 0, 0, 0, 0]) @ expm(chain * t)
    mission = PhasedMission.from_diagram(
        pair(la, lb),
        [MissionPhase("on", t, blocks={"b": "standby"})],
        repairability={"a": E(ma)},
    )
    assert mission.unreliability() == pytest.approx(end[-1], rel=1e-11)


def test_a_block_back_runs_beside_a_spare_that_is_not_in_its_place():
    # a and b in parallel, both running, with c on standby for d, in
    # series with them: c running for d keeps neither a nor b waiting.
    models = {n: E(r) for n, r in zip("abcd", (0.05, 0.04, 0.01, 0.2))}
    rbd = NonRepairableRBD(PAIRS, {**models, "v": PerfectReliability})
    phases = [MissionPhase("on", 40.0, blocks={"c": "standby"})]
    mission = PhasedMission.from_diagram(
        rbd, phases, repairability={"a": E(0.5), "b": E(0.5)}
    )
    # c never fails and stands in for d for good, so what is left is the
    # pair, whose failures and repairs are its own.
    held = mission._chain_values(held={"c": True})
    alone = PhasedMission(
        [("on", 40.0, pair(0.05, 0.04))],
        repairability={"a": E(0.5), "b": E(0.5)},
    )
    assert sum(held.failing) == pytest.approx(alone.unreliability(), rel=1e-11)


def test_a_block_is_back_exactly_when_it_is_needed_too_late():
    # a fails at 2, b takes over and fails at 5: a back at 5 is too late,
    # back at 4 it waits for b, runs from 5 and fails at 7, b back at 6.
    mission = PhasedMission.from_diagram(
        pair(0.1, 0.1),
        [MissionPhase("on", 20.0, blocks={"b": "standby"})],
        repairability={"a": E(1.0), "b": E(1.0)},
    )

    def fails_at(repair):
        lives = {"a": [2.0, 2.0, 100.0], "b": [3.0, 100.0, 100.0]}
        rows = {n: np.array(v)[:, None] for n, v in lives.items()}
        mended = {"a": [repair, 9.0, 9.0], "b": [1.0, 9.0, 9.0]}
        source = Given(
            rows, {n: np.array(v)[:, None] for n, v in mended.items()}, {}
        )
        runs = _mission_runs.play(
            mission, {n: v[0] for n, v in rows.items()}, 1, source=source
        )
        return float(runs.time[0])

    assert fails_at(3.0) == 5.0
    assert fails_at(2.0) == math.inf


# ----------------------------------------------------------------------
# The chain and the simulation, together
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["standby_repair_exact", "demands_standby_repair_exact"]
)
def test_the_simulation_against_the_chain(name):
    # The phases' failures, the take-overs and each block's part: the
    # same rules, one drawn and one worked out.
    mission, n = mission_kinds()[name], 100_000
    exact = mission.summary()
    played = mission.summary(method="simulate", mc_samples=n, seed=5)
    assert (exact.method, played.method) == ("exact", "simulated")

    def within(value, simulated, error=None):
        error = error or math.sqrt(max(value * (1.0 - value), 1e-12) / n)
        assert abs(simulated - value) < 4.0 * error, (value, simulated, error)

    for one, other in zip(exact.phases, played.phases):
        within(one.failure_probability, other.failure_probability)
        assert one.takeovers.keys() == other.takeovers.keys()
        for node, value in one.takeovers.items():
            within(value, other.takeovers[node])
    for node, value in exact.drivers.totals.items():
        error = played.drivers.standard_errors[node]
        within(value, played.drivers.totals[node], error)


def test_seeded_draws_are_kept_for_every_play():
    # Common random numbers: each block held never failing meets the draws
    # of the mission as it is, and antithetic pairs are drawn throughout.
    mission = mission_kinds()["standby_repair"]
    one = mission.failure_drivers(mc_samples=5000, seed=3)
    two = mission.failure_drivers(mc_samples=5000, seed=3)
    assert one.totals == two.totals
    assert mission.compare(mission, mc_samples=500, seed=2).estimate == 0.0
    exact = mission_kinds()["standby_repair_exact"]
    paired = exact.reliability_interval(20_000, seed=4, antithetic=True)
    assert abs(paired.estimate - exact.reliability()) < (
        4.0 * paired.standard_error
    )


def test_measures_hold_a_block_in_the_chain():
    # Birnbaum: the mission with a block working throughout, less the
    # mission with it failed from the start and never repaired.
    mission = cold_pair(0.02, 0.2, 50.0)
    lone = math.exp(-0.02 * 50.0)
    # b failed and never repaired: a alone fails the mission at once. a
    # failed: b, started at once, alone.
    importance = mission.birnbaum_importance()
    assert importance["a"] == pytest.approx(1.0 - lone, rel=1e-12)
    assert importance["b"] == pytest.approx(1.0 - lone, rel=1e-12)


# ----------------------------------------------------------------------
# What it says of itself
# ----------------------------------------------------------------------


def test_the_mission_names_what_makes_it_a_chain():
    mission = mission_kinds()["standby_repair_exact"]
    with pytest.raises(NotImplementedError) as refused:
        mission.minimal_cut_sets()
    assert (
        "blocks on standby ('b', 'c') and blocks repaired during its phases "
        "('a', 'c')"
    ) in str(refused.value)
    why = mission_kinds()["standby_repair"].analysis_routes()["reliability"]
    assert why.route == "refused" and "repaired ones come back" in why.reason
    exact = mission.analysis_routes()["reliability"]
    assert exact.route == "exact" and "coming back in it" in exact.reason


def test_a_spare_no_longer_needed_holds_no_block_back():
    # a alone works, or b and c in line, c standing by. Once a has failed
    # (c started), come back (it waits) and been called on as b failed, c
    # still runs but is not needed: b, back, then runs at once. Against
    # every state followed, by the guide's rules written out.
    lives, repairs = (
        {b: Stages(((1.0, 1, rate),)) for b, rate in zip("abc", rates)}
        for rates in ((0.01, 0.02, 0.03), (0.1, 0.2, 0.05))
    )
    phases = [Phase(20, {"c": (0.0, 1.0)}), Phase(30, {"c": (0.4, 0.9)})]
    mission = Mission("one, or two in line", lives, repairs, phases, 10.0)
    package = mission.package()
    right = mission.follow([50])
    assert package.unreliability() == pytest.approx(right.lost[0], rel=1e-11)
    assert list(package.phase_failure_probabilities().values()) == (
        pytest.approx(right.in_phase, rel=1e-11)
    )


def test_the_levers_and_the_saved_form_keep_both():
    mission = mission_kinds()["standby_repair_exact"]
    again = PhasedMission.from_json(mission.to_json())
    assert again.reliability() == mission.reliability()
    lever = ("c", "repairability.failure_rate")
    assert lever in {(found.key, found.name) for found in mission.levers()}
    faster = mission.with_levers({lever: 2.0})
    assert faster.reliability() > mission.reliability()


def test_too_many_states_name_the_simulation(monkeypatch):
    monkeypatch.setattr(_mission_chain, "MAX_STATES", 3)
    mission = cold_pair(0.02, 0.2, 50.0)
    with pytest.raises(NotImplementedError, match="simulate"):
        mission.reliability()
