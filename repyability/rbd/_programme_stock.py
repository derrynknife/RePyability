"""The spares to hold for a mission programme to meet a target (UC-155 of
the maintenance README): the cheapest stock on which enough of the missions
are flown (or completed), or the fleet is fit to fly enough of the time.

Each stock is played out on the same draws (``_programme_play``), so two of
them differ by what the spares do and not by luck, and one more spare is
taken to do no harm. (Now and then it does: a member that waits for a part
does not fly, and so neither fails nor takes the spare that another needs.)
The search is then five steps:

1. no spares at all: if that meets the target, nothing costs less;
2. every part always at hand: if that misses the target, no stock meets it;
3. for each part, the fewest that meet it with every other part at hand. A
   stock that meets it holds no fewer of any part, as holding fewer of the
   others can only do harm;
4. from those, one more spare at a time, of the part the fleet waits for
   most for its price, until the target is met;
5. every stock that costs less than the one found, but for those that hold
   no more of anything than one that has missed the target. The nearest is
   tried first, so the first few are the stock found with a spare fewer. If
   one meets the target the search goes on from it, less what it can do
   without of the cheapest part.

Once step 5 has nothing left to try, the stock is the cheapest that meets
the target on the programmes simulated. With many parts there can be more
to try than there is time for, so it stops after so many (``tries``), and
the result says so.
"""

import math
from collections import deque
from fractions import Fraction
from typing import (
    Deque,
    Dict,
    Hashable,
    Iterator,
    List,
    NamedTuple,
    Set,
    Tuple,
)

from repyability.rbd import _programme_play
from repyability.rbd._programme_play import Plan, Tally

#: What a target can be for, a share of the missions due or of the fleet's
#: time, with what it says of them.
TARGETS = {
    "flown": "of the missions are flown",
    "completed": "of the missions are completed",
    "fit": "of the fleet's time is spent fit to fly",
}

Stock = Dict[Hashable, int]


class Played(NamedTuple):
    """The programmes played out with a stock."""

    stock: Stock
    #: What share of the missions, or of the time, it gives.
    share: float
    #: How long each part is waited for, summed over the units.
    waits: Dict[Hashable, float]
    tally: Tally


class Found(NamedTuple):
    """What a search finds: the stock, whether every cheaper one was tried
    or ruled out, the stocks tried in turn, and every part at hand."""

    best: Played
    cheapest: bool
    tried: List[Played]
    at_hand: Played


class Search:
    """The stocks of a ``programme`` played over ``plan``, on ``size``
    programmes drawn from ``entropy``, for the share ``of`` its missions or
    time to be ``target`` or more, each spare at its part's price."""

    def __init__(
        self,
        programme,
        plan: Plan,
        of: str,
        target: float,
        prices: Dict[Hashable, float],
        size: int,
        entropy: int,
    ):
        self.programme, self.plan = programme, plan
        self.of, self.target, self.prices = of, target, prices
        self.size, self.entropy = size, entropy
        self.parts: List[Hashable] = list(programme.lead_time)
        self.by_price = sorted(self.parts, key=prices.__getitem__)[::-1]
        self._played: Dict[Tuple, Played] = {}

    def play(self, stock: Stock) -> Played:
        """The programmes with ``stock``, a part not in it always being at
        hand."""
        key = tuple(sorted((self.parts.index(p), n) for p, n in stock.items()))
        if key not in self._played:
            tally = _programme_play.simulate(
                self.programme, self.plan, stock, self.size, self.entropy
            )
            if self.of == "fit":
                time = len(self.programme.fleet) * float(self.plan.ends[-1])
                shares = 1.0 - tally["unfit"].sum(axis=1) / time
            else:
                shares = tally[self.of].sum(axis=1) / len(self.plan.due)
            waits = {
                part: float(tally["backorders", part].sum())
                for part in self.parts
            }
            self._played[key] = Played(
                stock, float(shares.mean()), waits, tally
            )
        return self._played[key]

    def meets(self, stock: Stock) -> bool:
        """Whether ``stock`` meets the target."""
        return self.play(stock).share >= self.target

    def least(self, part: Hashable, met: Played, low: int = 0) -> int:
        """The fewest of ``part``, and no fewer than ``low``, that meet the
        target with the other parts as ``met`` has them, which does."""
        used = met.tally["failures", part] + met.tally["planned", part]
        # No programme was short with as many as any of them used.
        most = int(used.sum(axis=1).max())
        most = max(min(most, met.stock.get(part, most)), low)
        missed = low - 1
        while most - missed > 1:
            # Half way, but the least first: many a part needs none.
            count = low if missed < low else (missed + most) // 2
            if self.meets({**met.stock, part: count}):
                most = count
            else:
                missed = count
        return most

    def cheapest(self, tries: int) -> Found:
        """The cheapest stock that meets the target (see the module)."""
        none = self.play(dict.fromkeys(self.parts, 0))
        at_hand = self.play({})
        if none.share >= self.target:
            return Found(none, True, [none], at_hand)
        if at_hand.share < self.target:
            raise ValueError(
                f"No stock of spares was found to meet {self.of}="
                f"{self.target:g}: with every part always at hand, "
                f"{at_hand.share:.4g} {TARGETS[self.of]}, and with no spares "
                f"{none.share:.4g}. Give a lower target, or change what else "
                "holds the fleet back (more members or repair crews, a "
                "shorter turnaround or repairs, fewer missions)."
            )
        low = {part: self.least(part, at_hand) for part in self.parts}
        last = self.by_price[-1]
        best = self.play(dict(low))
        tried = [none, best] if any(low.values()) else [none]
        while best.share < self.target:
            waits = best.waits
            part = max(self.parts, key=lambda p: waits[p] / self.prices[p])
            best = self.play({**best.stock, part: best.stock[part] + 1})
            tried.append(best)
        while True:
            for stock in self.cheaper(best.stock, low):
                if self.ruled_out(stock, tried):
                    continue
                if not tries:
                    return Found(best, False, tried, at_hand)
                tries -= 1
                played = self.play(stock)
                tried.append(played)
                if self.meets(stock):
                    count = self.least(last, played, low[last])
                    best = self.play({**stock, last: count})
                    tried.append(best)
                    break
            else:
                return Found(best, True, tried, at_hand)

    def ruled_out(self, stock: Stock, tried: List[Played]) -> bool:
        """Whether a stock ``tried`` that holds as many of each part as
        ``stock`` has missed the target."""
        return any(
            played.share < self.target
            and all(played.stock[p] >= count for p, count in stock.items())
            for played in tried
        )

    def cheaper(self, best: Stock, low: Stock) -> Iterator[Stock]:
        """The stocks that cost less than ``best`` and hold no fewer of any
        part than ``low``, the nearest to ``best`` first. Each holds as
        many of the last of ``by_price``, the cheapest, as it has room for:
        any other is short of one of these."""
        *others, last = self.by_price
        price = {part: Fraction(self.prices[part]) for part in self.parts}
        spend = sum(price[part] * count for part, count in best.items())
        start = tuple(best[part] for part in others)
        seen: Set[Tuple[int, ...]] = {start}
        queue: Deque[Tuple[int, ...]] = deque([start])
        while queue:
            held = queue.popleft()
            room = spend - sum(price[p] * n for p, n in zip(others, held))
            most = math.ceil(room / price[last]) - 1
            if most >= low[last]:
                counts = {**dict(zip(others, held)), last: most}
                yield {part: counts[part] for part in self.parts}
            elif held != start:
                continue  # Holding more of the others leaves less room.
            for step in (-1, 1):
                for k, part in enumerate(others):
                    near = (*held[:k], held[k] + step, *held[k + 1 :])
                    if near[k] >= low[part] and near not in seen:
                        seen.add(near)
                        queue.append(near)
