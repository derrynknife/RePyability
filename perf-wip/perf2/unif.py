import sys, warnings, collections, time
warnings.simplefilter("ignore")
sys.path.insert(0, "/tmp/claude-0/-home-user/7e45a2f3-a3ae-558a-887e-f118a0a0bba7/scratchpad/perf")
from docns import upto
from repyability.rbd import _ccf_chain
import numpy as np
ns, code, src = upto("docs/guide/safety-functions.md", 352)
stats = collections.Counter(); orig = None
for name, cls in vars(_ccf_chain).items():
    if isinstance(cls, type) and "_uniformized" in vars(cls):
        orig = cls._uniformized
        def spy(self, v, dt, orig=orig):
            kind = "matrix" if np.ndim(v) == 2 else "vector"
            pieces = int(np.ceil(dt * self.pace / 8.0)) if self.pace > 0 else 0
            t = time.perf_counter(); out = orig(self, v, dt); t = time.perf_counter() - t
            stats[kind, "calls"] += 1; stats[kind, "pieces"] += pieces; stats[kind, "seconds"] += t
            stats[kind, "size"] = self.size; stats[kind, "maxpieces"] = max(stats[kind, "maxpieces"], pieces)
            stats[kind, "sparse"] = type(self.step).__name__
            return out
        cls._uniformized = spy
t = time.perf_counter(); exec(code, ns); print("total", time.perf_counter() - t)
for k, v in sorted(stats.items()): print(k, v)
