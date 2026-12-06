"""For each repairable analysis: how many node curves are built, how many are repeats of one built earlier in the same call."""
import time, warnings, collections, sys
warnings.simplefilter("ignore")
import numpy as np
from repyability.rbd import _curves
from repyability.tests import test_analysis_routes as checks
from w1 import bridge_vote, pairs_rbd
built = []
orig = _curves._node_curve
def spy(rbd, node, component, horizon, counts, degrading, stages, start):
    t0 = time.perf_counter()
    out = orig(rbd, node, component, horizon, counts, degrading, stages, start)
    built.append(((id(rbd.components[node].reliability) if hasattr(rbd.components[node], "reliability") else node, node, float(horizon), counts, stages, repr(start)), time.perf_counter() - t0))
    return out
_curves._node_curve = spy
rbd = bridge_vote() if len(sys.argv) < 2 else pairs_rbd(8)
calls = dict(checks.REPAIRABLE_CALLS)
calls.update({
  "point_availability(x)": lambda r: r.point_availability(np.linspace(0, 2000, 51)),
  "importances(x)": lambda r: r.importances(x=1000.0),
  "importances(window)": lambda r: r.importances(window=1000.0),
  "parameter_sensitivity(x)": lambda r: r.parameter_sensitivity(x=1000.0),
  "parameter_sensitivity(window)": lambda r: r.parameter_sensitivity(window=1000.0),
  "tornado(x)": lambda r: r.tornado(x=1000.0),
  "tornado(window)": lambda r: r.tornado(window=1000.0),
  "birnbaum(x)": lambda r: r.birnbaum_importance(x=1000.0),
  "joint_importance(x)": lambda r: r.joint_importance(x=1000.0),
  "differential_importance(x)": lambda r: r.differential_importance(x=1000.0),
  "availability_rate": lambda r: r.availability_rate(1000.0),
})
rows = []
for name, call in calls.items():
    built.clear(); t0 = time.perf_counter()
    try: call(rbd); st = "ok"
    except (NotImplementedError, ValueError, TypeError) as e: st = "refused"
    except Exception as e: st = type(e).__name__
    dt = time.perf_counter() - t0
    keys = collections.Counter(k for k, _ in built)
    # ignoring 'node' in key but same model+horizon etc -> twin-able; exact repeats per node:
    repeats = sum(c - 1 for c in keys.values())
    tcurves = sum(t for _, t in built)
    seen = set(); trep = 0.0
    for k, t in built:
        if k in seen: trep += t
        seen.add(k)
    rows.append((dt, name, st, len(built), repeats, tcurves, trep))
rows.sort(reverse=True)
print(f"{'method':38s} {'st':8s} {'total s':>8s} {'curves':>6s} {'repeat':>6s} {'curve s':>8s} {'repeat s':>8s}")
for dt, name, st, n, rep, tc, tr in rows:
    if n: print(f"{name:38s} {st:8s} {dt:8.2f} {n:6d} {rep:6d} {tc:8.2f} {tr:8.2f}")
