import warnings, contextlib, collections; warnings.simplefilter("ignore")
import numpy as np, surpyval as surv
from repyability import RepairableRBD
from repyability.rbd import _curves
W, LN = surv.Weibull.from_params, surv.LogNormal.from_params
def rbd():
    return RepairableRBD([("s","a"),("s","b"),("a","c"),("b","c"),("c","t")],
        {n: {"reliability": W([100.0+20*i, 1.6]), "repairability": LN([0.5+0.1*i, 0.6])} for i,n in enumerate("abc")})
built=[]; orig=_curves._node_curve
def spy(rbd, node, *a, **k):
    built.append(node); return orig(rbd, node, *a, **k)
_curves._node_curve=spy
calls={"tornado(x)":lambda r:r.tornado(x=30.0),"tornado(w)":lambda r:r.tornado(window=30.0),"sens(x)":lambda r:r.parameter_sensitivity(x=30.0),
 "sens(w)":lambda r:r.parameter_sensitivity(window=30.0),"imp(x)":lambda r:r.importances(x=30.0),"imp(w)":lambda r:r.importances(window=30.0),
 "unc":lambda r:r.point_availability_uncertainty(30.0,n_draws=5,seed=1) }
keep=RepairableRBD._keeping_curves
for name,c in calls.items():
    built.clear(); 
    try: a=c(rbd())
    except Exception as e: a=repr(e)[:80]
    n1=len(built); c1=collections.Counter(built)
    RepairableRBD._keeping_curves=contextlib.contextmanager(lambda self: (yield))
    built.clear()
    try: b=c(rbd())
    except Exception as e: b=repr(e)[:80]
    RepairableRBD._keeping_curves=keep
    print(name, "kept", n1, dict(c1), "plain", len(built), "same", repr(a)==repr(b), len(repr(a)))
