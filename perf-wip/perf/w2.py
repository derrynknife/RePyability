import time, warnings, sys
warnings.simplefilter("ignore")
import numpy as np, surpyval as surv
from repyability import NonRepairableRBD, PerfectReliability
from w1 import timeit
W, E, L = surv.Weibull.from_params, surv.Exponential.from_params, surv.LogNormal.from_params

def bridges(n=10):
    edges = []; nodes = {}; prev = "s"
    for i in range(n):
        a, b, c, d, e, j = (f"{x}{i}" for x in "abcdej")
        edges += [(prev, a), (prev, b), (a, c), (b, c), (a, d), (c, d), (b, e), (c, e), (d, j), (e, j)]
        for k, x in enumerate((a, b, c, d, e)):
            nodes[x] = W([1000 + 100 * ((i + k) % 5), 1.5 + 0.1 * (k % 3)]) if k % 2 else L([7.0 + 0.1 * (i % 3), 0.6])
        nodes[j] = PerfectReliability()
        prev = j
    edges.append((prev, "t"))
    return NonRepairableRBD(edges, nodes)

if __name__ == "__main__":
    rbd = timeit("bridges build", bridges)
    ts = np.linspace(0, 2000, 201)
    for nm, f in {
        "sf(201)": lambda: rbd.sf(ts),
        "mean": lambda: rbd.mean(),
        "bx_life": lambda: rbd.bx_life(10),
        "importances(500)": lambda: rbd.importances(500.0),
        "birnbaum(201)": lambda: rbd.birnbaum_importance(ts),
        "fussell_vesely": lambda: rbd.fussell_vesely(500.0),
        "joint_importance": lambda: rbd.joint_importance(500.0),
        "barlow_proschan": lambda: rbd.barlow_proschan_importance(500.0),
        "parameter_sensitivity": lambda: rbd.parameter_sensitivity(500.0),
        "tornado": lambda: rbd.tornado(500.0),
        "mean_residual_life": lambda: rbd.mean_residual_life(state={}),
        "random 1e5": lambda: rbd.random(100_000, seed=1),
        "mttf interval": lambda: rbd.mean_time_to_failure_interval(seed=1),
        "minimal_cut_sets": lambda: rbd.minimal_cut_sets(),
        "structural_importance": lambda: rbd.structural_importance(),
        "hf(201)": lambda: rbd.hf(ts),
    }.items():
        try:
            timeit(nm, f); timeit(nm + " again", f)
        except Exception as e:
            print(nm, "ERR", type(e).__name__, str(e)[:150])
