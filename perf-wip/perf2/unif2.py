import sys, warnings, time
warnings.simplefilter("ignore")
sys.path.insert(0, "/tmp/claude-0/-home-user/7e45a2f3-a3ae-558a-887e-f118a0a0bba7/scratchpad/perf")
from docns import upto
from repyability.rbd import _ccf_chain
import numpy as np
ns, code, src = upto("docs/guide/safety-functions.md", 352)
def run():
    c = time.process_time(); exec(code, ns); return time.process_time() - c, ns["result"]
t0, base = run()
for name, cls in vars(_ccf_chain).items():
    if isinstance(cls, type) and "_uniformized" in vars(cls):
        orig = cls._uniformized
        def powered(self, v, dt, orig=orig):
            pace = self.pace
            if not (dt > 0.0 and pace > 0.0): return v
            piece = 8.0 / pace
            whole = int(dt // piece)
            if whole >= 2:
                full = self.__dict__.get("_full")
                if full is None:
                    full = self.__dict__["_full"] = orig(self, np.eye(self.size), piece)
                v = v @ np.linalg.matrix_power(full, whole)
                dt -= whole * piece
            return orig(self, v, dt)
        cls._uniformized = powered
t1, new = run()
a, b = np.asarray(base.samples, float), np.asarray(new.samples, float)
print("cpu before", round(t0, 2), "after", round(t1, 2), "max rel diff of samples", float(np.max(np.abs(a - b) / np.abs(a))), "nominal", base.nominal, new.nominal)
