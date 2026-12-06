from w1 import *
from prof import prof
import sys
which = sys.argv[1]
rbd = pairs_rbd() if sys.argv[2] == "pairs" else bridge_vote()
ts = np.linspace(0, 5000, 201)
calls = {
 "pa": lambda: rbd.point_availability(ts),
 "ef": lambda: rbd.expected_failures(5000.0),
 "imp": lambda: rbd.importances(),
 "ma": lambda: rbd.mission_availability(5000.0),
 "py": lambda: rbd.availability(t_simulation=2000.0, mc_samples=200, seed=1, engine="python", control_variate=False),
 "pycv": lambda: rbd.availability(t_simulation=2000.0, mc_samples=200, seed=1, engine="python"),
 "nb": lambda: rbd.availability(t_simulation=2000.0, mc_samples=2000, seed=1, engine="numba"),
 "nbplain": lambda: rbd.availability(t_simulation=2000.0, mc_samples=20000, seed=1, engine="numba", control_variate=False),
}
prof(calls[which], int(sys.argv[3]) if len(sys.argv) > 3 else 30, sys.argv[4] if len(sys.argv) > 4 else "cumulative")
print("=========== second call")
prof(calls[which], int(sys.argv[3]) if len(sys.argv) > 3 else 30, sys.argv[4] if len(sys.argv) > 4 else "cumulative")
