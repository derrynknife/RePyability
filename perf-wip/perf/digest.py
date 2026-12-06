"""Run timed lever analyses on diagrams; write results with floats as hex, to compare trees bit for bit.
usage: digest.py out.json [kind-substring ...]"""
import json, sys, time, warnings, dataclasses
warnings.simplefilter("ignore")
import numpy as np
import repyability
print("tree:", repyability.__file__, flush=True)
from repyability.tests import catalogue
from collections.abc import Mapping

def plain(v):
    if isinstance(v, (float, np.floating)): return float(v).hex()
    if isinstance(v, (bool, np.bool_, int, np.integer, str)) or v is None: return v if not isinstance(v, (np.integer, np.bool_)) else v.item()
    if isinstance(v, np.ndarray): return [plain(x) for x in v.ravel().tolist()]
    if isinstance(v, Mapping): return {repr(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [plain(x) for x in v]
    if dataclasses.is_dataclass(v): return {f.name: plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if hasattr(v, "to_dict"): return plain(v.to_dict())
    return repr(v)

X = 30.0
CALLS = {
    "tornado(x)": lambda r: r.tornado(x=X),
    "tornado(window)": lambda r: r.tornado(window=X),
    "tornado(window,cost)": lambda r: r.tornado(window=X, quantity="cost_rate"),
    "sens(x)": lambda r: r.parameter_sensitivity(x=X),
    "sens(xs)": lambda r: r.parameter_sensitivity(x=np.array([5.0, X])),
    "sens(window)": lambda r: r.parameter_sensitivity(window=X),
    "sens(window,both)": lambda r: r.parameter_sensitivity(window=X, of=("availability", "cost_rate")),
    "imp(x)": lambda r: r.importances(x=X),
    "imp(window)": lambda r: r.importances(window=X),
    "sens()": lambda r: r.parameter_sensitivity(),
    "pa_unc": lambda r: r.point_availability_uncertainty(X, n_draws=6, seed=1),
    "ma_unc": lambda r: r.mission_availability_uncertainty(X, n_draws=6, seed=1),
    "npv_unc": lambda r: r.expected_npv_uncertainty(X, n_draws=4, seed=1, shares=True),
}
out_path = sys.argv[1]; only = sys.argv[2:]
names = [a for a in only if a in CALLS]; kinds_only = [a for a in only if a not in CALLS]
kinds = catalogue.repairable_kinds()
out = {}
import os
if os.path.exists(out_path): out = json.load(open(out_path))
for kind in sorted(kinds):
    if kinds_only and not any(k in kind for k in kinds_only): continue
    for name, call in CALLS.items():
        if names and name not in names: continue
        key = f"{kind} | {name}"
        if key in out: continue
        rbd = catalogue.repairable_kinds()[kind] if False else kinds[kind]
        t0 = time.perf_counter()
        try:
            res = plain(call(rbd))
        except (NotImplementedError, ValueError, TypeError) as e:
            res = f"{type(e).__name__}: {e}"
        except Exception as e:
            res = f"ERROR {type(e).__name__}: {e}"
        out[key] = [res, time.perf_counter() - t0]
    json.dump(out, open(out_path, "w"))
    print(kind, round(sum(v[1] for k,v in out.items() if k.startswith(kind+" | ")),1), flush=True)
