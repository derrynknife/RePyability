import time, warnings, sys
warnings.simplefilter("ignore")
import numpy as np, surpyval as surv
from repyability import RepairableRBD, NonRepairableRBD
W, E, L = surv.Weibull.from_params, surv.Exponential.from_params, surv.LogNormal.from_params

def unit(i):
    return {"reliability": W([400 + 50 * (i % 7), 1.8]), "repairability": L([2.0, 0.5])}

def pairs(n=35):
    edges = []; prev = ["s"]
    nodes = {}
    for i in range(n):
        a, b = f"a{i}", f"b{i}"
        for p in prev:
            edges += [(p, a), (p, b)]
        j = f"j{i}"
        edges += [(a, j), (b, j)]
        prev = [j]
        nodes[a] = unit(2*i); nodes[b] = unit(2*i+1)
        nodes[j] = None
    edges.append((prev[0], "t"))
    return edges, nodes

def pairs_rbd(n=35, **kw):
    from repyability import PerfectReliability
    edges, nodes = pairs(n)
    nodes = {k: (PerfectReliability() if v is None else v) for k, v in nodes.items()}
    return RepairableRBD(edges, nodes, **kw)

def bridge_vote():
    # bridge (5) feeding a 2oo3 vote (3) then 4 in series
    from repyability import PerfectReliability
    edges = [("s","a"),("s","b"),("a","c"),("b","c"),("a","d"),("c","d"),("b","e"),("c","e"),("d","m"),("e","m"),
             ("m","v1"),("m","v2"),("m","v3"),("v1","v"),("v2","v"),("v3","v"),("v","x1"),("x1","x2"),("x2","x3"),("x3","x4"),("x4","t")]
    names = ["a","b","c","d","e","v1","v2","v3","x1","x2","x3","x4"]
    nodes = {n: unit(i) for i, n in enumerate(names)}
    nodes["m"] = PerfectReliability(); nodes["v"] = PerfectReliability()
    return RepairableRBD(edges, nodes, k={"v": 2})

def timeit(name, f, n=1):
    t0 = time.perf_counter(); r = f(); dt = time.perf_counter() - t0
    print(f"{name:50s} {dt*1e3:10.1f} ms", flush=True)
    return r

if __name__ == "__main__":
    for nm, build in [("bridge_vote", bridge_vote), ("pairs35", pairs_rbd)]:
        rbd = timeit(nm + " build", build)
        ts = np.linspace(0, 5000, 201)
        timeit(nm + " mean_availability", lambda: rbd.mean_availability())
        timeit(nm + " point_availability(201)", lambda: rbd.point_availability(ts))
        timeit(nm + " point_availability again", lambda: rbd.point_availability(ts))
        timeit(nm + " mission_availability", lambda: rbd.mission_availability(5000.0))
        timeit(nm + " expected_failures", lambda: rbd.expected_failures(5000.0))
        timeit(nm + " importances", lambda: rbd.importances())
        timeit(nm + " parameter_sensitivity", lambda: rbd.parameter_sensitivity())
        timeit(nm + " sim python 200", lambda: rbd.availability(t_simulation=2000.0, mc_samples=200, seed=1, engine="python"))
        timeit(nm + " sim numba 200 (compile)", lambda: rbd.availability(t_simulation=2000.0, mc_samples=200, seed=1, engine="numba"))
        timeit(nm + " sim numba 2000", lambda: rbd.availability(t_simulation=2000.0, mc_samples=2000, seed=1, engine="numba"))
        timeit(nm + " sim numba 2000 plain", lambda: rbd.availability(t_simulation=2000.0, mc_samples=2000, seed=1, engine="numba", control_variate=False))
