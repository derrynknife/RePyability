# Networks

Power lines, pipes and communication links carry flow both ways, and it is
often the links that fail. The question is whether two points of the
network stay connected: some path of working links joins them; or whether
several sites, or every node, stay connected to each other. A reliability
block diagram is directed, and its nodes fail, so a network has a model of
its own, `Network`.

## Two terminals

Each link is a name mapped to the two nodes it joins and its lifetime model
(or a `FixedEventProbability`). The network works while working links join
the `source` to the `target`. A generator `G` feeding a load `L` through a
ring with a tie line:

```python
import surpyval as surv
from repyability import Network

line = surv.Exponential.from_params([0.1])     # fails 0.1 times a year
cable = surv.Exponential.from_params([0.05])
links = {
    "GA": ("G", "A", line),
    "GB": ("G", "B", line),
    "AB": ("A", "B", cable),
    "AC": ("A", "C", line),
    "BC": ("B", "C", line),
    "CL": ("C", "L", cable),
    "BL": ("B", "L", line),
}
grid = Network(links, source="G", target="L")
grid.sf(1.0)       # -> 0.98509   connected through a year
grid.ff(1.0)       # -> 0.014910
grid.mean()        # -> 8.5180   years until the load is cut off
len(grid.path_sets())    # -> 7
```

- **Paths and cuts.** `path_sets()` gives the minimal path sets, one per
  simple path between the terminals (its links, and its nodes that can
  fail); `cut_sets()` the smallest sets of links whose failure parts the
  terminals. Here two pairs of lines cut the load off on their own,
  `{"BL", "CL"}` and `{"GA", "GB"}`. `minimal_path_sets()` and
  `minimal_cut_sets()` list the same sets smallest first, as a diagram's
  and a fault tree's do.
- **Importance.** `birnbaum_importance(x)` gives, per link, the
  reliability with it working less that with it failed: the two lines out
  of the generator and the cable into the load matter most.
- **Failing nodes.** `nodes={"B": model}` makes a node fail too: every path
  through it then needs it. The terminals can be given one as well.
- **Time.** `x` can be a scalar or an array of times; with every model a
  fixed probability it can be left out.

```python
substation = surv.Exponential.from_params([0.02])
Network(links, "G", "L", nodes={"B": substation}).sf(1.0)   # -> 0.98100
```

## Several terminals, and all of them

`terminals=[...]` names the nodes that must stay connected to each other,
two or more (K-terminal reliability), and `terminals="all"` every node of
the network (all-terminal reliability): the network works while working
links join each terminal to the others. Two terminals are the same network
as `source` and `target`.

```python
sites = Network(links, terminals=["G", "L", "A"])
sites.sf(1.0)       # -> 0.98468   the generator, the load and A connected
every = Network(links, terminals="all")
every.sf(1.0)       # -> 0.98425   no node cut off
every.ff(1.0)       # -> 0.015746
every.mean()        # -> 7.6104   years until some node is cut off
len(every.path_sets())          # -> 21   the spanning trees
every.minimal_cut_sets()[:2]    # -> the lines into L, the lines out of G
```

Every method works as for two terminals: the importance measures, the
B-lives, the parameter uncertainty, `compare`, the levers, the simulation
and saving (`to_dict` keeps the terminals). What changes:

- **Path sets.** A minimal path set is a smallest set of links (and failing
  nodes) that joins the terminals: a tree, and for `terminals="all"` a
  spanning tree. They are read off the decision diagram, up to 100,000
  (`repyability.network.MAX_PATHS`); more are refused, and nothing else
  needs them.
- **Failing nodes.** A terminal that fails parts the terminals, so with
  `terminals="all"` every failing node is in series with the rest.
- **The simulation.** A sample's lifetime is that of the link which joins
  the terminals when the links are added longest-lived first.
- **`METHOD = "paths"`** is two terminals', and refuses more.

The decision diagram is the same one, with a state saying which of the
frontier's groups hold a terminal rather than which hold the two: a 10-by-10
grid with every node a terminal has 0.8 million states (corner to corner it
has 1.9 million), and with three corners as terminals 3.0 million.

## Directed links

`directed=True` makes every link work one way only, from its first node to
its second: the network works while a path along the links leads from the
`source` to the `target`. With the ring's links one way, the tie line `AB`
carries from `A` to `B` only, and five of the seven paths are left:

```python
one_way = Network(links, source="G", target="L", directed=True)
one_way.sf(1.0)             # -> 0.98430   (0.98509 with links both ways)
len(one_way.path_sets())    # -> 5
one_way.to_rbd().sf(1.0)    # -> 0.98430   the same graph as a block diagram
```

Every method works on a directed network, and it may have cycles.
`to_rbd()` gives the `NonRepairableRBD` of the same graph, each link and
failing node a node of the diagram and the other nodes junctions, for a
network of two terminals whose links from the source to the target have no
cycle (a diagram has none). A network whose links work both ways is drawn
too where every path between the terminals crosses each link the same way
(a series-parallel network: a bridge's middle link is crossed both ways,
so it is not drawn).

Given `terminals`, a directed network works while the `source` reaches
every one of them along working links (the paths may share links, and
nothing asks for a way back): a feeder that must supply several loads, or
a broadcast that must reach every site. `terminals="all"` is every node,
and needs the `source`; a list with no `source` is reached from its first
node.

```python
fed = Network(links, source="G", terminals=["L", "C"], directed=True)
fed.sf(1.0)                 # -> 0.96951   G feeds both L and C
len(fed.path_sets())        # -> 7   the smallest sets of lines that do
every = Network(links, source="G", terminals="all", directed=True)
every.sf(1.0)               # -> 0.88834   G feeds every node
```

A directed network's decision diagram is built as an undirected one's is, but a
state says more: which of the nodes with links still to come the source has
reached, and which of the others each of the others leads to (one-way links do
not group the nodes, so who leads to whom is kept), which is what lets cycles
in. It has more states than the same network with links both ways: a 6-by-6
grid with a cable each way between neighbours (120 links, over a million simple
paths) has 0.4 million and takes less than a second, and gives 0.994761 as the
grid with links both ways does, as it must. The links are decided in the best
of a few orders, by how many nodes each has the diagram follow at once (the
nodes with links decided and links to come, and the terminals not yet reached),
so it is a network's width that counts and not its length: a grid of 30 by 3
fed in the middle, or a ring of 200 nodes that each feed the next and the one
three further on, takes a fraction of a second, every node a terminal. Past 64
nodes at once, and past `MAX_STATES`, the exact values refuse and say to
simulate. The question it does not answer is whether the terminals can all
reach each other, there and back.

## How it is computed

The exact values come from a binary decision diagram built from the network
itself (after Hardy, Lucet & Limnios, 2007). The links are decided one at a
time; after each, what is left to decide depends only on how the nodes with
links still to come are joined up by the working links so far, and which of
those groups hold a terminal. All the states before a decision are
worked out together, and equal ones merged, so the diagram grows with the
network's width rather than with its number of paths, which multiply in a
mesh. A 6-by-6 grid of cables, corner to corner, has over a million simple
paths, and is exact in a few hundredths of a second:

```python
cable = surv.Exponential.from_params([0.05])
mesh_links = {}
for i in range(6):
    for j in range(6):
        if j + 1 < 6:
            mesh_links[f"h{i}{j}"] = ((i, j), (i, j + 1), cable)
        if i + 1 < 6:
            mesh_links[f"v{i}{j}"] = ((i, j), (i + 1, j), cable)
mesh = Network(mesh_links, source=(0, 0), target=(5, 5))
mesh.sf(1.0)     # -> 0.994761
mesh.ff(1.0)     # -> 0.0052394
mesh.mean()      # -> 9.1502   years
```

A node that can fail is decided as its first link is, and a failed one takes
its links out. `ff` is worked out in its own right, so a small one keeps its
precision, `birnbaum_importance` gives every element's at once (as the
derivative of the reliability, from whichever of it and the unreliability
is the smaller), and `mean` integrates the exact reliability. The width
limits it: a 10-by-10 grid has 1.9 million states before its decisions,
and is exact in a couple of seconds, but a diagram of more than five
million (`repyability.network.MAX_STATES`), such as an 11-by-11 grid's 7.7
million, refuses the exact values, and says to simulate. Raise the limit
to try harder: the 11-by-11 grid takes some ten seconds. `path_sets()`
lists the simple paths, up to 100,000 of them. Setting
`repyability.network.METHOD = "paths"` decides the network from those
paths instead, as the exact engine decides a diagram's core from its
minimal path sets: slower beyond the smallest networks.

`method="simulate"` (for `sf`, `ff` and `mean`) draws each link's and
node's lifetime, `mc_samples` times (by default 10,000), seeded with
`seed`; `random(size)` gives the lifetimes themselves. In each sample the
connection lasts as long as its longest-lasting path, found by adding links
in order of their lives, longest first, until the terminals are joined.

```python
grid.sf(1.0, method="simulate", mc_samples=200_000, seed=1)   # -> 0.98477   simulated
```

Links fail independently, as a diagram's nodes do. Given lifetime models,
a link that fails stays failed; given a life and a repair, it comes back
(next).

## Repaired links

A line that fails is repaired, and the question becomes how much of the
time the load is connected and how often it is cut off. Give each link,
and each node that can fail, a component spec as a
[`RepairableRBD`](repairable.md) takes one, its `"reliability"` and its
`"repairability"`, every element new at 0:

```python
repair = surv.LogNormal.from_params([-5.0, 0.8])        # 81 hours on average, in years
long_repair = surv.LogNormal.from_params([-4.0, 0.8])   # 221 hours
line_spec = {"reliability": surv.Exponential.from_params([0.1]), "repairability": repair}
cable_spec = {"reliability": surv.Exponential.from_params([0.05]), "repairability": long_repair}
supply = Network(
    {name: (u, v, cable_spec if name in ("AB", "CL") else line_spec)
     for name, (u, v, _) in links.items()},
    source="G", target="L",
)
supply.point_availability(1.0)       # -> 0.99999797   connected at a year
supply.point_unavailability(1.0)     # -> 2.0289e-06
supply.mission_unavailability(1.0)   # -> 1.9862e-06   the share of the first year cut off
supply.mean_unavailability()         # -> 2.0289e-06   in the long run: 1.07 minutes a year
supply.failure_frequency(1.0)        # -> 0.00035790   losses of the connection per year, then
supply.expected_failures(10.0)       # -> 0.0035740    in the first ten years
supply.system_failure_frequency()    # -> 0.00035790   in the long run: one every 2,794 years
supply.vesely_rate(1.0)              # -> 0.00035790   the same of the time it is connected
```

- **How.** Each element's probability of being down at a time is a
  diagram's component's (in closed form for an exponential life and
  repair, else from its renewal curve), and the elements
  fail and are repaired independently, so the connection's follows from
  the same decision diagram at those probabilities, exactly. The
  unavailability is worked out as itself, a sum of products, so a small
  one keeps its digits, and the availability is one less.
- **How often.** A link's failure cuts the load off when the link is
  critical then, so the frequency is each link's failure intensity times
  its Birnbaum importance, summed; `expected_failures(t)` is its integral
  and `system_failure_frequency()` its long-run value. `vesely_rate(t)` is
  the frequency over the availability, the rate of losses given that the
  load is connected at `t` (with `t` left out, in the long run), which here
  is all but always.
- **Any connection.** Several terminals, all of them and directed links
  work the same way.
- **Importance.** The measures made of the elements' probabilities
  (`birnbaum_importance(x)`, `criticality_importance(x)`,
  `fussell_vesely(x)`, the risk worths, `joint_importance`,
  `differential_importance`, `importances(x)`) are taken at the elements'
  availabilities at `x`.
- **Hidden failures.** An element whose failures are found by periodic
  tests takes its `"inspection"` in its spec, as a diagram's component
  does (see [Repairable systems](repairable.md)): it stays down from its
  failure until the test that finds it.
- **Mixed with elements that are not repaired.** The other links and
  nodes may be probabilities (a breaker that fails to close: down with its
  probability at every time, and never the start of a loss over time) and
  lifetime models (down from their failure on). With a life that is not
  repaired the network has no long run, so `mean_availability`,
  `mean_unavailability` and `system_failure_frequency` refuse it, naming
  the values over a window.

```python
standby = Network(
    {"line": ("G", "L", line_spec), "tie": ("G", "L", 0.02)},   # the tie closes 98 times in 100
    source="G", target="L",
)
standby.mean_unavailability()        # -> 1.8541e-05   0.02 times the line's
```

- **As a block diagram.** `to_rbd()` draws a repaired network that can
  be drawn (see [Directed links](#directed-links)) as a `RepairableRBD`,
  each element a component with its spec: its values are the network's,
  and it takes what the network does not, such as costs, crews,
  maintenance and spares (give its components the fuller specs). Every
  element must then be repaired.
- **Simulated.** `availability(t)` simulates the connection over `[0, t]`
  (`mc_samples` histories, seeded with `seed`), each element failing and being
  repaired on its own (every element must be repaired), and returns a diagram's
  `AvailabilityResult`: the availability over time, the losses of the
  connection and each element's part in them. A network that can be drawn runs
  as its `RepairableRBD`; any other (a bridge, a meshed network, one too large
  to work out exactly) on the Python event loop, the connection found by a
  search along the working links. Both draw the same numbers for a seed.
- **The first loss.** `first_failure_sf(x)` is the probability that the
  connection is not lost by `x`, and `mean_time_to_first_failure()` the
  mean time to its first loss: not `sf`'s, since an element can fail and
  be repaired while the others keep the terminals joined. They are worked
  out for elements in series, and otherwise from the Markov chain of the
  elements' states, with lives and repairs that are not exponential
  followed over time: some ten seconds for the network above. What there is
  to follow grows with each element, and where it is too much they refuse:
  `method="simulate"` then reads each simulated history's first loss. Both
  need every element repaired.
- **Levers.** `levers()` lists the parameters of the elements' specs (their
  lives', repairs' and tests', named as a diagram's component's:
  `"reliability.failure_rate"`, ...), and `with_levers` sets them.
  `parameter_sensitivity(x)` gives the availability's slope in each
  at `x` (in the long run with `x` left out), an element's importance times
  the slope of its own availability, and `tornado(x)` the availability with
  each at its low and high, the network rebuilt each time, as a
  `RepairableRBD` gives them.
- **How sure an availability is.** `mean_availability_uncertainty()`,
  `point_availability_uncertainty(x)` and
  `mission_availability_uncertainty(t)` carry what the records leave
  unknown of the elements' models to the availability, as a
  `RepairableRBD`'s do (see [Repairable systems](repairable.md)): each
  draw gives every uncertain life, repair and test duration a plausible
  model, and the network's value with them is worked out as the network's
  own is. Links given in a tuple share their draws. With the five lines'
  failure rate known only to lie between 0.05 and 0.15 a year:

```python
import scipy.stats as st

rate = {"failure_rate": st.uniform(0.05, 0.1)}
sure = supply.mean_availability_uncertainty(
    {("GA", "GB", "AC", "BC", "BL"): rate}, n_draws=1000, seed=1
)
1 - sure.nominal                     # -> 2.0289e-06
low, high = sure.interval(0.9)
f"{1 - high:.2g} to {1 - low:.2g}"   # '9.1e-07 to 3.5e-06'
```

- **Not yet.** A repaired network has no time at which its terminals part
  for good, so `sf`, `mean`, the B-lives and `random` refuse it. An
  element takes a life, a repair and tests only (no preventive
  maintenance, crews or costs).

## Capacity

A line carries only so much. Give each link the most it carries with
`capacity={link: amount}`, and the network delivers the maximum flow from
the `source` to the `target`: a link carries up to its capacity while it
works (either way, unless the network is directed), a link given none
limits nothing, and a failed link, or a link at a failed node, carries
nothing (a node can have a limit of its own, below).
`capacity_distribution(x)` gives the distribution of what is
delivered at `x`, a
[`CapacityDistribution`](capacity.md) as a diagram's:

```python
rating = {"GA": 60, "GB": 60, "AB": 30, "AC": 40, "BC": 40, "CL": 70, "BL": 50}
rated = Network(links, source="G", target="L", capacity=rating)
delivered = rated.capacity_distribution(1.0)
delivered.levels.tolist()           # [0.0, 30.0, 40.0, 50.0, 60.0, 70.0, 90.0, 100.0, 120.0]
delivered.meets(100)                # -> 0.57695   a load of 100 is met at a year
delivered.delivered_fraction(100)   # -> 0.85217   the share of it delivered, on average
delivered.mean                      # -> 96.194
delivered.meets(1)                  # -> 0.98509   something is delivered: sf(1.0)
```

With repaired links, `capacity_distribution()` is the long-run
distribution (the fraction of time at each level), `point_capacity(x)` the
distribution at a time and `mission_capacity(t)` its average over
`[0, t]`:

```python
rated_supply = Network(
    {name: (u, v, cable_spec if name in ("AB", "CL") else line_spec)
     for name, (u, v, _) in links.items()},
    source="G", target="L", capacity=rating,
)
rated_supply.point_capacity(1.0).meets(100)                   # -> 0.99412
rated_supply.mission_capacity(1.0).delivered_fraction(100)    # -> 0.99819   of the first year's load
rated_supply.capacity_distribution().delivered_fraction(100)  # -> 0.99817   in the long run
rated_supply.capacity_distribution().mean                     # -> 119.67
```

- **How.** The maximum flow is worked out for the states of the links and
  nodes that change it: the elements are decided one at a time, and a
  branch ends as soon as the flow through those known to work equals the
  flow with the undecided ones working too. Each end's probability is a
  product of the elements' probabilities, so the distribution is exact
  (to the elements' own accuracy over time), and the capacity is positive
  exactly when the terminals are connected. The grid above has 59 such
  states, of its 128.
- **Larger networks.** One of more than
  `repyability.network.MAX_CAPACITY_STATES` (100,000) states refuses,
  pointing to `method="simulate"`, which draws the elements' states
  (`mc_samples` of them, by default 10,000, seeded with `seed`) and works
  out the maximum flow of each distinct one:

```python
rated.capacity_distribution(1.0, method="simulate", mc_samples=200_000, seed=1).meets(100)   # -> 0.57820   simulated
```

- **Simulated.** `availability(t)` of a network with capacities follows
  what it delivers too, as a diagram's does: the maximum flow through the
  elements that are up, in each state a history passes through. Its result
  gives the mean of what is delivered over time (`capacity`, from each time
  in `capacity_timeline`), the time spent at each level (`capacity_time`)
  and the share met of a `demand=` (by default what the network delivers
  with every element up). It works out one state at a time, so it takes a
  network too large for the exact distribution. The share is the exact one
  where `mission_capacity` works it out, and `sample_delivered_fraction` is
  the histories' own:

```python
played = rated_supply.availability(1.0, mc_samples=2000, seed=1, demand=100)
played.delivered_fraction           # -> 0.99819   as mission_capacity's
played.sample_delivered_fraction    # -> 0.99818   simulated
```

- **Nodes.** A substation or a pumping station limits too: name the node in
  `capacity`, and it passes at most that amount while it works. The
  terminals can be given one, for what the source can feed in and the target
  can take. (A name that is both a link's and a node's is the link's.)
- **Held working or failed.** `working_nodes` and `broken_nodes` hold links
  and nodes that can fail one way in any of the three methods, whatever
  their models say: a line out for the season, or one that will not be
  allowed to fail.

```python
limited = Network(links, source="G", target="L", capacity={**rating, "B": 50})
limited.capacity_distribution(1.0).meets(90)    # -> 0.63763   station B passes 50 at most
rated.capacity_distribution(1.0, broken_nodes=["GA"]).delivered_fraction(100)   # -> 0.53063
```

- **Two terminals.** A flow runs from a source to a target, so capacities
  take two terminals. `to_rbd()` passes the capacities of a network that
  can be drawn on to its diagram's nodes.

### Links that lose part of their capacity

A road with one lane closed still carries half of its traffic. Give a link
that can be at several levels the probability of each, 0 for failed: the
main road from a town to its port carries 100 vehicles a minute, has one
lane closed one day in ten, and is shut one day in fifty. An old road
carries 40, and is shut one day in twenty:

```python
roads = Network(
    {
        "main": ("town", "port", {100: 0.88, 50: 0.10, 0: 0.02}),
        "old": ("town", "port", 0.05),
    },
    source="town", target="port", capacity={"old": 40},
)
traffic = roads.capacity_distribution()
traffic.levels.tolist()    # [0.0, 40.0, 50.0, 90.0, 100.0, 140.0]
traffic.meets(90)          # -> 0.975    0.88 + 0.10 * 0.95: one lane, and the old road
traffic.mean               # -> 131.0
roads.sf()                 # -> 0.999    joined, however little is carried
```

`capacity_importance(demand)` says which loss costs the demand most once it
has happened, and so what to put right first: for each level of a link, how
much likelier the demand is to be met with the link one level better than
with it there. For a link that works or has failed it is Birnbaum's
importance; with levels it is Griffith's (*Multistate reliability models*,
Journal of Applied Probability 17, 1980, 735–744):

```python
loss = roads.capacity_importance(90)
loss["main", 0]     # -> 0.95    the main road shut, against one lane of it
loss["main", 50]    # -> 0.05    one lane of it, against all of it
loss["old", 0]      # -> 0.1     the old road shut
```

A link's levels can come from a model of how it wears instead: a
[`DegradingNode`](capacity.md#components-with-several-levels), which runs
through its stages until it fails, or a
[`MarkovComponent`](repairable.md#markov-components) with a `capacity` for
each state. The first takes a repair in a component spec, and the second is
put right by its own transitions, so it is given as it is. Here the main
road's surface lasts 8 years at full speed, 2 more with one lane closed, and
is shut for a quarter of a year to be laid again; a ferry has a small and a
large boat, and its quay lets 50 through:

```python
from repyability import DegradingNode, MarkovComponent

surface = DegradingNode([
    (100, surv.Gamma.from_params([4, 0.5])),        # 8 years on average
    (50, surv.Exponential.from_params([0.5])),      # 2 years
])
ferry = MarkovComponent(
    ["both", "small boat", "none"],
    {
        ("both", "small boat"): 6.0,       # a year
        ("small boat", "both"): 100.0,
        ("small boat", "none"): 4.0,
        ("none", "both"): 50.0,
    },
    capacity={"both": 60, "small boat": 30, "none": 0},
)
port = Network(
    {
        "main": ("town", "port", {
            "reliability": surface,
            "repairability": surv.Exponential.from_params([4.0]),
        }),
        "ferry": ("town", "quay", ferry),
        "harbour road": ("quay", "port", 0.01),
    },
    source="town", target="port", capacity={"quay": 50},
)
port.point_capacity(5.0).meets(100)                  # -> 0.97541   in five years' time
port.mission_capacity(10.0).delivered_fraction(100)  # -> 0.99063   of ten years' demand
port.capacity_distribution().meets(100)              # -> 0.96233   in the long run
port.mean_unavailability()                           # -> 0.00034881   nothing gets through
```

In the long run the main road is at 100 for 8 years in 10.25 and at 50 for
2, so a demand of 100 is met `(8 + 2 * 0.9413 * 0.99) / 10.25` of the time,
0.9413 being the ferry's share with both its boats.

- **Every form.** `capacity={link: {level: probability}}` gives the levels
  of a link *while it works*, beside its model or its probability of
  failing. A `NonRepairableRBD` with capacities brings its own too, as it
  does as a [diagram's node](capacity.md#components-with-several-levels).
  What `capacity=` says of a link stands in place of its model's levels. A
  node in `nodes` takes every form that a link does.
- **How.** A link's levels exclude each other, so the states that change
  the flow are ranges of them: each branch says of a link that it is at a
  level or better, or worse, and ends once the flow is the same however the
  links stand within their ranges. The distribution is as exact as for
  links that work or have failed.
- **The connection.** `sf`, `point_availability` and the other measures of
  the connection ask whether the terminals are joined, and a link joins its
  nodes at any level above 0.
- **Simulated.** `availability(t)` follows a Markov component through its
  states, and gives a link of `{level: probability}` each level with its
  probability while it works. It does not follow the stages of a
  `DegradingNode`: the run is then of the connection alone, and with a
  `demand`, or a capacity given to another link, it refuses until the
  degrading link is given a capacity too.
- **Not followed.** What a test finds of a link that wears, and what a
  diagram carries as the life of a repaired link: these refuse the capacity,
  and take one given in `capacity=`.

## Importance, lives, uncertainty and saving

The importance measures of a block diagram (see [Importance
measures](importance.md)) are a network's too, over its links and failing
nodes, with the same definitions: `improvement_potential`,
`risk_achievement_worth`, `risk_reduction_worth`, `criticality_importance`
(`kind="failure"` or `"success"`), `fussell_vesely` (over the cut sets or
the path sets, exact or the rare-event sum), `structural_importance`,
`differential_importance`, `joint_importance` and
`barlow_proschan_importance`. Each comes from the decision diagram replayed
with an element held working or failed (the exact Fussell-Vesely from a
decision diagram of each element's cut sets), so they are exact, and a
small one keeps its precision. The lines out of the generator account for
most of the outages:

```python
grid.criticality_importance(1.0)["GA"]        # -> 0.60334   its share of the outages at a year
grid.fussell_vesely(1.0)["GA"]                # -> 0.60991
grid.risk_achievement_worth(1.0)["GB"]        # -> 7.0029    the risk with GB down, relative
grid.barlow_proschan_importance()["GB"]       # -> 0.26291   the outages it causes, over the whole life
```

`Hf`, `df` and `hf` give the connection's cumulative hazard, failure
density and hazard rate, as a diagram's do: `Hf` is exact, `-log` of the
reliability (worked out from the unreliability while that is the smaller, so
a small one keeps its precision), and `df` and `hf` add up each element's own
density, times the probability that the connection waits for that element
alone.

```python
grid.Hf(1.0)    # -> 0.015023
grid.df(1.0)    # -> 0.029521
grid.hf(1.0)    # -> 0.029968
```

`parameter_sensitivity(x)` gives how far the reliability at `x` moves with
each parameter of each link's and node's model: its Birnbaum importance
times how far the element's own reliability moves with the parameter, as for
a diagram (see [How a slope is taken](greeks.md#how-a-slope-is-taken)). `levers()` lists the
parameters it moves, each with its value and range, and
`with_levers({("GA", "failure_rate"): 0.04})` builds the network with them
moved, so that the slope can be checked, or a design tried.

```python
grid.parameter_sensitivity(1.0)["GA"]["failure_rate"]   # -> -0.085537
grid.with_levers({("GA", "failure_rate"): 0.04}).sf(1.0)   # -> 0.99038
```

`tornado(x)` puts the parameters on one footing, as a tornado chart does:
the reliability at `x` with each parameter a tenth lower and a tenth
higher (or over a range given in `ranges`), the others at their values,
sorted by the swing.

```python
spread = grid.tornado(1.0)
spread.base_value                       # -> 0.98509
row = spread.rows[0]                    # the largest swing
row.key, row.value_low, row.value_high  # -> ("GB", 0.98599, 0.98420)
```

`bx_life(x)` and `time_to_reliability(target)` invert `sf`: the first time
by which `x` percent of connections are cut, and by which the reliability
is down to `target`.

```python
grid.bx_life(10)                 # -> 2.6804   years until a tenth of the loads have been cut off
grid.time_to_reliability(0.5)    # -> 7.4167
```

`sf_uncertainty` and `mean_uncertainty` propagate the uncertainty of the
links' and nodes' fitted models that are not repaired (repaired ones:
[Repaired links](#repaired-links)), as a diagram's do (see [Parameter
uncertainty](reliability.md#uncertainty-in-the-component-models)): each draw gives every
uncertain element a plausible model (`"fit"` from its surpyval fit's
covariance, distributions over its parameters, or a list of models), and
the reliability or the mean is worked out exactly for it. Elements given
together in a tuple share their draws, as lines of one type should. With
the five lines' failure rate known only to lie between 0.05 and 0.15 a
year:

```python
lines = ("GA", "GB", "AC", "BC", "BL")
result = grid.sf_uncertainty(1.0, {lines: rate}, n_draws=4000, seed=1)
result.nominal                       # -> 0.98509
lower, upper = result.interval(0.9)
round(lower, 4), round(upper, 4)     # (0.9721, 0.9943)
mean = grid.mean_uncertainty({lines: rate}, n_draws=400, seed=1)
round(mean.nominal, 4)               # -> 8.518
```

`bx_life_uncertainty` and `time_to_reliability_uncertainty` give a B-life
with its band the same way, each draw's time found by inverting its exact
reliability: `grid.bx_life_uncertainty(10, {lines: rate}, n_draws=400,
seed=1)`.

A network saves and loads as a diagram does (see [Saving and
loading](saving.md#saving-and-loading)): `to_dict` and `to_json` keep the
terminals, each link's two nodes and model, and the failing nodes' models, in
surpyval's own format, so a fit's covariance round-trips; `from_dict` and
`from_json` rebuild it. `analysis_routes()` says how each analysis is worked
out, without running it: exact from the decision diagram, numerical (`mean`,
`parameter_sensitivity`, the B-lives, `barlow_proschan_importance` and most
values of repaired links over time), simulated (`random` and the uncertainty's
draws), or refused, with the message the method raises, for a network too large
for its diagram.

```python
Network.from_json(grid.to_json()).sf(1.0)   # -> 0.98509
grid.analysis_routes()["mean"].route        # 'numerical'
```
