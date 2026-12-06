import bisect, math, timeit, numpy as np
def old(times, t, at=False):
    k = int(np.searchsorted(times, t, side="left" if at else "right"))
    return float(times[k]) if k < len(times) else math.inf
from repyability.rbd._events import _next_time as new
rng = np.random.default_rng(1)
for n in (1, 12, 120, 1200):
    times = tuple(sorted(float(x) for x in rng.integers(0, 4*n+2, n)))  # ties too
    probes = list(times) + [float(x) for x in rng.uniform(-1, 4*n+3, 2000)] + [np.float64(times[0]), math.inf, -math.inf]
    assert all(old(times, t, at) == new(times, t, at) for t in probes for at in (False, True))
    for f, name in ((old, "old"), (new, "new")):
        best = sorted(timeit.repeat(lambda: [f(times, t) for t in probes[:1000]], number=1, repeat=7))
        print(n, name, f"{best[0]*1e3:.3f} us/call best, {best[-1]*1e3:.3f} worst")
