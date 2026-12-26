"""The spares to hold for a mission programme to meet a target
(``MissionProgramme.spares_stock``, UC-155 of the maintenance README):
against a chain over the last missions, the repairable diagram's own stock,
and every stock tried.
"""

import itertools
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    MissionProgramme,
    NonRepairableRBD,
    PhasedMission,
    RepairableRBD,
)
from repyability.rbd import _programme_stock
from repyability.tests.test_programme import a_flight, flown, near

E = surv.Exponential.from_params


def one_aircraft(q, lead, **given):
    """One aircraft that flies every hour it can, its pump failing in a
    flight with the chance ``q`` and a new one there ``lead`` flights
    later."""
    return MissionProgramme(
        a_flight(1.0, pump=E([-math.log1p(-q)])),
        1,
        1,
        per=1.0,
        lead_time=float(lead),
        **given,
    )


# -- a chain -----------------------------------------------------------------


def test_the_stock_of_one_aircraft_is_the_chain_s():
    # With ``s`` spares a flight is lost when ``s + 1`` of the last 12
    # flights' pumps are on order, as with ``s + 1`` aircraft each out for
    # 12 flights: the share flown over 100 is known for each stock.
    shares = [np.mean(flown(0.12, 12, s + 1, 100)) for s in range(6)]
    assert shares == sorted(shares)
    programme = one_aircraft(0.12, 12)
    for s in (1, 3):
        # A target half way to the stock's share needs that stock.
        target = 0.5 * (shares[s - 1] + shares[s])
        found = programme.spares_stock(
            100.0, flown=target, mc_samples=1000, seed=11
        )
        assert found.stock == {"pump": s} and found.cheapest
        assert found.spend == s
        near(found.result, "flown_share", shares[s])
        assert found.share == found.result.flown_share
        assert found.target == {"flown": target}
        assert found.at_hand.flown_share == 1.0


def test_the_stock_agrees_with_the_repairable_diagram_s():
    # A pump of rate 0.01 an hour and a lead time of 300 hours, 3 on order
    # on average: one system that runs whenever it has a pump, and one
    # aircraft that flies an hour every hour it has one.
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "t")],
        {"pump": {"reliability": E([0.01]), "repairability": "instant"}},
    )
    exact = rbd.spares_stock(300.0, fill_rate=0.95)["pump"]
    assert exact.stock == 7 and exact.exact
    aircraft = NonRepairableRBD(
        [("s", "pump"), ("pump", "t")], {"pump": E([0.01])}
    )
    for stock in (3, 7):
        programme = MissionProgramme(
            PhasedMission([("flight", 1.0, aircraft)]),
            1,
            1,
            per=1.0,
            lead_time=300.0,
            stock={"pump": stock},
        )
        # The long run, two lead times on.
        result = programme.simulate([600.0, 1500.0], mc_samples=2000, seed=12)
        fill, error = (
            values["pump"][1]
            for values in (
                result.fill_rates,
                result.standard_errors["fill_rates"],
            )
        )
        # A pump lost in a flight is asked for as the flight ends, not in
        # it: a hundredth part of a life, which moves these by less.
        expected = exact.fill_rate_for(stock)
        assert abs(fill - expected) <= 4.0 * error + 0.01 * (1 - expected)
        # Lost with every pump on order, as Erlang's loss formula has it.
        terms = [3.0**k / math.factorial(k) for k in range(stock + 2)]
        lost = terms[-1] / sum(terms)
        share = result.flown_share[1]
        error = result.standard_errors["flown_share"][1]
        assert abs(share - (1.0 - lost)) <= 4.0 * error + 0.02 * lost


# -- every stock tried -------------------------------------------------------


def three_parts(crews=None):
    """Three aircraft of three parts, few of which are ever wanted."""
    lives = {
        "engine": surv.Weibull.from_params([30.0, 2.0]),
        "pump": E([0.05]),
        "radio": E([0.03], f0=0.1),
    }
    return MissionProgramme(
        a_flight(2.0, **lives),
        3,
        6,
        per=24.0,
        repair_time={"engine": 6.0},
        repair_crews=crews,
        lead_time={"engine": 60.0, "pump": 40.0, "radio": 90.0},
    )


@pytest.mark.parametrize(
    "target, prices",
    [
        ({"flown": 0.9}, None),
        ({"flown": 0.9}, {"engine": 10.0, "pump": 1.0, "radio": 2.5}),
        ({"completed": 0.75}, {"engine": 3.0, "pump": 2.0, "radio": 1.0}),
        ({"fit": 0.8}, {"engine": 1.0, "pump": 4.0, "radio": 4.0}),
    ],
)
def test_the_cheapest_of_every_stock(target, prices):
    programme = three_parts()
    given = dict(mc_samples=60, seed=13)
    found = programme.spares_stock(
        96.0, **target, prices=prices, tries=1000, **given
    )
    ((of, least),) = target.items()
    cost = prices or dict.fromkeys(programme.lead_time, 1.0)
    parts = list(programme.lead_time)
    best = math.inf
    for counts in itertools.product(range(6), repeat=3):
        stock = dict(zip(parts, counts))
        spend = sum(cost[part] * n for part, n in stock.items())
        if spend >= found.spend:
            continue
        held = MissionProgramme(
            programme.mission,
            3,
            6,
            per=24.0,
            repair_time={"engine": 6.0},
            lead_time=programme.lead_time,
            stock=stock,
        )
        result = held.simulate(96.0, **given)
        if getattr(result, f"{of}_share") >= least:
            best = min(best, spend)
    # None that costs less meets the target, and it does.
    assert best == math.inf
    assert found.cheapest and found.share >= least
    assert found.spend == pytest.approx(
        sum(cost[part] * n for part, n in found.stock.items())
    )
    held = MissionProgramme(
        programme.mission,
        3,
        6,
        per=24.0,
        repair_time={"engine": 6.0},
        lead_time=programme.lead_time,
        stock=found.stock,
    )
    again = held.simulate(96.0, **given)
    assert getattr(again, f"{of}_share") == found.share
    assert found.tried[0]["share"] < least or len(found.tried) == 1


class Made:
    """A programme whose share on each stock is a made-up function, for
    the search alone."""

    def __init__(self, parts):
        self.lead_time = dict.fromkeys(parts, 1.0)


def search(share, prices, target, most=8):
    """The search on the made-up ``share`` of a stock, with what it
    played."""
    parts = list(prices)

    class Search(_programme_stock.Search):
        def play(self, stock):
            # (Each stock once, and the same again after, as the programme's
            # own is: the search tells by it that it starts from none.)
            key = frozenset(stock.items())
            if key not in self._played:
                self._played[key] = self.made(stock)
            return self._played[key]

        def made(self, stock):
            asked.append(dict(stock))
            # No programme uses more than ``most``, half of them planned.
            full = {p: min(stock.get(p, most), most) for p in parts}
            waits = {p: (most - n) / (1.0 + n) for p, n in full.items()}
            used = {
                (kind, p): np.full((1, 1), most // 2)
                for p in parts
                for kind in ("failures", "planned")
            }
            return _programme_stock.Played(stock, share(full), waits, used)

    asked = []
    found = Search(Made(parts), None, "flown", target, prices, 1, 1)
    return found, asked


@pytest.mark.parametrize("case", range(60))
def test_the_search_finds_the_cheapest(case):
    # Shares that rise with each part's stock, by any amounts, so that the
    # spare most waited for is often the wrong one to add.
    rng = np.random.default_rng([1550, case])
    parts = "abcd"[: int(rng.integers(1, 5))]
    most = int(rng.integers(1, 7)) // 2 * 2 + 2
    gains = {
        p: np.concatenate(
            [[0.0], np.cumsum(rng.random(most) ** rng.integers(1, 6))]
        )
        for p in parts
    }

    def share(stock):
        lost = 1.0
        for p, n in stock.items():
            lost *= math.exp(-gains[p][n])
        return 1.0 - lost

    choice = [1.0, 1.0, 2.5, 7.0, 0.1, 1e4]
    prices = {p: float(rng.choice(choice)) for p in parts}
    target = share(dict.fromkeys(parts, most)) * rng.uniform(0.3, 1.0)
    found, asked = search(share, prices, target, most)
    result = found.cheapest(10**6)
    assert result.cheapest and result.best.share >= target
    costs = [
        math.fsum(prices[p] * n for p, n in zip(parts, counts))
        for counts in itertools.product(range(most + 1), repeat=len(parts))
        if share(dict(zip(parts, counts))) >= target
    ]
    spend = math.fsum(prices[p] * n for p, n in result.best.stock.items())
    assert spend == pytest.approx(min(costs), rel=1e-12)


def test_the_next_spare_is_the_one_waited_for_most_for_its_price():
    # Any seven spares do. Waits of 8, 7 / 2, 6 / 3, 5 / 4, ... with 0, 1, 2,
    # 3, ... held of a part put two of "a" before a "b" of three times its
    # price, and so on.
    def share(stock):
        return 1.0 - 0.5 ** sum(stock.values())

    found, _ = search(share, {"a": 1.0, "b": 3.0}, 0.99, 8)
    path = [tuple(p.stock.values()) for p in found.cheapest(0).tried]
    up = [(0, 0), (1, 0), (2, 0), (2, 1), (3, 1), (4, 1), (4, 2), (5, 2)]
    assert path == up


def test_few_tries_say_so():
    def share(stock):
        return 1.0 - 0.5 ** min(sum(stock.values()), 9)

    prices = {"a": 1.0, "b": 1.0, "c": 1.0}
    found, _ = search(share, prices, 0.99, 8)
    none = found.cheapest(0)
    assert not none.cheapest and none.best.share >= 0.99
    # The first ones tried are the stock found with a spare fewer, where
    # the way up to it has not been by them.
    found, asked = search(share, prices, 0.99, 8)
    few = found.cheapest(3)
    assert not few.cheapest and few.best.stock == none.best.stock
    best = none.best.stock
    tried = [stock for stock in asked if len(stock) == 3 and stock != best]
    for part in prices:
        fewer = {**best, part: best[part] - 1}
        assert any(
            all(stock[p] >= n for p, n in fewer.items()) for stock in tried
        )


def test_a_part_that_no_one_waits_for_is_not_held():
    # Spares there at once, and a part that never fails.
    lives = {"pump": E([0.1]), "wing": surv.Weibull.from_params([1e9, 9.0])}
    programme = MissionProgramme(
        a_flight(2.0, **lives),
        2,
        6,
        per=24.0,
        lead_time={"pump": 0.0, "wing": 500.0},
    )
    found = programme.spares_stock(96.0, flown=1.0, mc_samples=50, seed=1)
    assert found.stock == {"pump": 0, "wing": 0}
    assert found.spend == 0.0 and found.cheapest and found.share == 1.0


def test_a_fleet_that_is_fit_for_longer_with_no_spares():
    # A part that fails in every flight, 10 hours to fit another, and one
    # for it to come. With spares the aircraft is back at 2, ready at 12 for
    # the next flight and down from 14: fit for 4 hours of the 24. With none
    # it is ready at 13, too late to fly again, and fit for all but 11.
    programme = MissionProgramme(
        a_flight(2.0, part=surv.ExactEventTime.from_params(1.0)),
        1,
        [0.0, 12.0],
        repair_time=10.0,
        lead_time=1.0,
    )
    found = programme.spares_stock(24.0, fit=0.5, mc_samples=2, seed=1)
    assert found.stock == {"part": 0} and found.cheapest
    assert found.share == pytest.approx(13 / 24)
    assert found.at_hand.fit_share == pytest.approx(4 / 24)


# -- what is refused ---------------------------------------------------------


def test_a_target_out_of_reach_says_what_is_in_it():
    # Repairs alone lose missions, whatever is on the shelf.
    programme = MissionProgramme(
        a_flight(2.0, pump=E([0.1])),
        1,
        6,
        per=24.0,
        repair_time=12.0,
        lead_time=50.0,
    )
    with pytest.raises(ValueError, match="No stock of spares was") as said:
        programme.spares_stock(240.0, flown=0.95, mc_samples=100, seed=0)
    hand = MissionProgramme(
        programme.mission, 1, 6, per=24.0, repair_time=12.0
    ).simulate(240.0, mc_samples=100, seed=0)
    assert f"at hand, {hand.flown_share:.4g} of the missions" in str(
        said.value
    )


@pytest.mark.parametrize(
    "given, message",
    [
        ({}, "Give one target"),
        ({"flown": 0.9, "fit": 0.9}, "Give one target"),
        ({"flown": 0.0}, "flown must be a share"),
        ({"fit": 1.5}, "fit must be a share"),
        ({"completed": "most"}, "completed must be a share"),
        ({"flown": 0.9, "prices": {}}, "prices must give"),
        ({"flown": 0.9, "prices": {"pump": 0.0}}, "The price of part 'pump'"),
        ({"flown": 0.9, "tries": -1}, "tries must be"),
        ({"flown": 0.9, "horizon": 0.0}, "horizon must be"),
        ({"flown": 0.9, "mc_samples": 1}, "mc_samples"),
    ],
)
def test_what_is_out_of_range_is_named(given, message):
    programme = one_aircraft(0.1, 5)
    given = {"horizon": 10.0, **given}
    with pytest.raises(ValueError, match=message):
        programme.spares_stock(**given)


def test_nothing_to_stock_or_to_fly():
    mission = a_flight(1.0, pump=E([0.1]))
    with pytest.raises(ValueError, match="No part has a lead time"):
        MissionProgramme(mission, 1, 1, per=2.0).spares_stock(9.0, flown=0.9)
    late = MissionProgramme(mission, 1, [50.0], lead_time=1.0)
    with pytest.raises(ValueError, match="No mission falls due before"):
        late.spares_stock(9.0, flown=0.9)
