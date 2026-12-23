# Markov models: a system given by its states

Most systems are best drawn as a diagram of their components. Some are
not: a pair whose spare is only repaired once both have failed, a computer
that recovers from a fault ninety-nine times in a hundred, a plant that
runs at half load after a trip. What is known of them is the **states** the
whole system can be in and the **rates** it moves between them at. That is
a Markov model (IEC 61165), and [`MarkovModel`][repyability.MarkovModel]
takes it as it is drawn: the states, a rate for each arrow, and the states
the system is up in.

Its results have the names they have on a
[`RepairableRBD`][repyability.RepairableRBD], and all of them are exact.

| Use | When |
|---|---|
| A [diagram](repairable.md) | Components fail and are repaired each by its own rules, or share crews, spares or a cause. The states are found for you, and lives and repairs need not be exponential |
| A `MarkovModel` | You know the system's states and the rates between them, or its rules are none a diagram has |
| A [`MarkovComponent`](repairable.md#markov-components) | One component is given by its states, and the rest of the system is a diagram |

## Two generators

Two generators each fail every 2,000 h on average and take 200 h to repair,
with a repair team each. Either carries the load. The system has three
states: both work, one does, none does.

```python
from repyability import MarkovModel

power = MarkovModel(
    ["both", "one", "none"],
    {
        ("both", "one"): 2 / 2000,   # either of the two fails
        ("one", "both"): 1 / 200,    # and is repaired,
        ("one", "none"): 1 / 2000,   # or the other fails too
        ("none", "one"): 2 / 200,    # both are under repair
    },
    up=["both", "one"],
)
```

A rate is in events per unit of time, whatever unit you use throughout. The
system starts in the first state unless `start=` names another (or gives
the probability of each).

In the long run:

```python
power.steady_state()["none"]          # -> 0.008264   0.1 / 1.1, squared
power.mean_unavailability()           # -> 0.008264
power.mean_time_between_failures()    # -> 12100 h
power.mean_up_time()                  # -> 12000
power.mean_down_time()                # -> 100
```

By hand: each generator is down for 200 h of every 2,200, a share 1/11 of
the time, and both for (1/11)² = 1/121. The system fails at 1/2,000 while
one works, which is 20/121 of the time, so every 12,100 h.

Over time, from both working:

```python
power.point_unavailability([24, 168, 8760])   # -> [1.264e-04, 3.006e-03, 8.264e-03]
power.mission_unavailability(8760)    # -> 0.008007   the first year's mean
power.expected_failures(8760)         # -> 0.7097
```

And until the first failure, whose chance is summed over the states the
system fails into, so that a tiny one keeps its digits:

```python
power.first_failure_ff(24)            # -> 1.368e-04   by the first day's end
power.first_failure_sf(8760)          # -> 0.5118      a year without a failure
power.mean_time_to_first_failure()    # -> 13000
```

`expected_visits` says how long the system is in each state over a window,
how often it comes to it, and how often each transition happens:

```python
year = power.expected_visits(8760)
year.time["one"]                      # -> 1419   hours on one generator
year.visits["one"]                    # -> 7.972
year.moves[("both", "one")]           # -> 7.27   of them from both
```

These two generators are the worked example of ReliaSoft's *System Analysis
Reference* ("Markov Diagrams"), which prints 82.8%, 16.4% and 0.8% of the
first 20,000 h in the three states; the model gives the same.

## What it costs and what it delivers

Give each state's cost per unit of time in `cost_rates` and each
transition's cost in `move_costs`; a cost below 0 is an income. Give what
the system delivers in each state in `capacity`, in place of `up`: it is up
in the states that deliver something.

```python
import math

plant = MarkovModel(
    power.states,
    power.rates,
    capacity={"both": 1000, "one": 500, "none": 0},              # kW
    cost_rates={"none": 2000},                                   # an hour dark
    move_costs={("both", "one"): 1500, ("one", "none"): 1500},   # a repair
)
plant.expected_cost_rate()            # -> 17.89   an hour, in the long run
year = plant.expected_cost(8760)
year.mean                             # -> 152256
year.by_state["none"]                 # -> 140285   of it for hours dark
```

By hand, in the long run: 2,000 × 1/121 = 16.53 an hour dark, and 1,500 ×
(1/1,000 × 100/121 + 1/2,000 × 20/121) = 1.36 for repairs.

A discount rate, continuous and per unit of the model's time, gives the
present value, over a window or for ever:

```python
rate = math.log(1.07) / 8760          # 7% a year
plant.expected_cost(20 * 8760, discount_rate=rate).mean      # -> 1713480
plant.expected_cost(math.inf, discount_rate=rate).mean       # -> 2312136
```

`capacity_distribution()`, `point_capacity(x)` and `mission_capacity(t)`
give the share of time at each level, as they do for a diagram (see
[System capacity](capacity.md)):

```python
delivered = plant.capacity_distribution()
delivered.mean                        # -> 909.1   kW
delivered.meets(500)                  # -> 0.9917   the share at 500 or more
```

## Which rate matters

`parameter_sensitivity` gives how far a value moves with each rate: its
derivative, worked out as itself. Times the rate, it is what a small change
of the rate in proportion is worth, which compares rates of different
sizes:

```python
slopes = plant.parameter_sensitivity(of="cost_rate")
{
    move: round(slopes[move]["rate"] * rate, 2)
    for move, rate in plant.rates.items()
}
# -> {('both', 'one'): 14.79, ('one', 'both'): -13.55,
#     ('one', 'none'): 16.51, ('none', 'one'): -16.38}
```

So 1% more failures while on one generator cost 0.165 an hour, and 1%
faster repairs when both are down save 0.164. `of=` takes `"availability"`
(the default), `"failure_frequency"`, `"cost_rate"` and
`"mean_time_to_first_failure"`, and `x=` or `window=` the first three at a
time or over a mission. `tornado` gives the value with each rate at its low
and at its high, and `with_rates` a copy with some rates changed. With one
team for both generators:

```python
one_team = plant.with_rates({("none", "one"): 1 / 200})
one_team.expected_cost_rate()         # -> 34.14
```

## A state with no way back

A state may have no way out: a loss that ends the story. This is a flight
computer of three processors, each failing at 1e-4 an hour. The first
failure is recovered from with probability 0.99; one that is not, or a
second failure, loses the system. (The example is from R. W. Butler and
S. C. Johnson, *Techniques for Modeling the Reliability of Fault-Tolerant
Systems With the Markov State-Space Approach*, NASA RP-1348, 1995,
Figure 23.)

```python
fault, covered = 1e-4, 0.99
computer = MarkovModel(
    ["three", "two", "exhausted", "uncovered"],
    {
        ("three", "two"): 3 * covered * fault,
        ("three", "uncovered"): 3 * (1 - covered) * fault,
        ("two", "exhausted"): 2 * fault,
    },
    up=["three", "two"],
)
computer.first_failure_ff(10)         # -> 3.292e-05   on a flight of 10 h
computer.state_probabilities(10)["uncovered"]   # -> 2.996e-05
```

The report's own table gives 3.292e-05 to 3.297e-05. Nine tenths of the risk
is the one failure in a hundred that is not recovered from.

In the long run such a system ends in one of the states (or sets of states)
that it cannot leave, and `steady_state` is the chance of each:

```python
computer.steady_state()["uncovered"]   # -> 0.01
```

Its availability in the long run is then the chance that it ends up. There
is no one mean time between failures, up or down, and those are refused.

## Drawing the states

- **Merge states that are alike.** With ten pumps, count how many are down
  rather than naming which: 11 states, not 1,024. The rate from *k* down to
  *k* + 1 is then (10 − *k*) times one pump's.
- **A rate is constant.** The time to the next move does not depend on how
  long the system has been in the state. A wear-out life, or a repair that
  takes a steady time, needs its state split into stages passed through in
  turn (three stages at three times the rate have the same mean and a third
  of the variance), or a diagram, which takes any life.
- **A state is where the system is, not how it got there.** If what follows
  depends on the way in, make it two states.
- **At most 500 states.** Values over time take a second or so at that size
  and milliseconds below 100. For more, draw the system as a diagram.

## How it is worked out

The long run and the mean times come from eliminating the states one at a
time, and the values over time from the matrix exponential, by doubling the
time. Neither subtracts one number from another near it, so a probability of
1e-15 is as good as one of a half, however far apart the rates: on random
models of up to five states with rates up to 1e5 apart, every value was
within 1e-9 of itself of the same worked out in 150 digits. (A derivative is
a difference by nature: its error is that small beside the parts it is made
of.)

`to_dict`, `to_json` and `from_json` save a model, and `analysis_routes()`
says how each analysis is worked out and why any is refused.
