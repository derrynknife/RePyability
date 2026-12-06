import sys, warnings, hashlib, json, time
warnings.simplefilter("ignore")
sys.path.insert(0, "/tmp/claude-0/-home-user/7e45a2f3-a3ae-558a-887e-f118a0a0bba7/scratchpad/perf")
from docns import upto
import repyability
from repyability.rbd.results import plain
ns, code, src = upto("docs/guide/system-maintenance.md", 357)
def hexed(v):
    if isinstance(v, float): return v.hex()
    if isinstance(v, dict): return {str(k): hexed(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [hexed(x) for x in v]
    return v if isinstance(v, (str, int, bool, type(None))) else repr(v)
c = time.process_time()
months = ns["plan"].events_by_period(ns["year"], cost=True, seed=11, mc_samples=2000)
print(repyability.__file__, round(time.process_time() - c, 2), hashlib.md5(json.dumps(hexed(plain(months)), sort_keys=True).encode()).hexdigest())
