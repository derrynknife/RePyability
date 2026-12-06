"""Time every routed analysis on every catalogue diagram (first and second call)."""
import json, sys, time, warnings
warnings.simplefilter("ignore")
from repyability.tests import catalogue, test_analysis_routes as checks
import repyability.tests.atlas as atlas
fam = atlas.families()
only = sys.argv[1:] 
out = []
log = open("/tmp/claude-0/-home-user/7e45a2f3-a3ae-558a-887e-f118a0a0bba7/scratchpad/perf/sweep.jsonl", "a")
for family, (kinds, calls) in fam.items():
    if only and family not in only: continue
    t0 = time.perf_counter(); ks = kinds(); build = time.perf_counter() - t0
    print(family, "build all", round(build, 2), len(ks), flush=True)
    for kind in sorted(ks):
        for method, call in calls.items():
            obj = kinds()[kind] if False else ks[kind]
            ts = []
            status = "ok"
            for _ in range(2):
                t0 = time.perf_counter()
                try:
                    call(obj)
                except (NotImplementedError, ValueError) as e:
                    status = "refused"
                except Exception as e:
                    status = "error:" + type(e).__name__
                ts.append(time.perf_counter() - t0)
            out.append((family, kind, method, status, ts[0], ts[1]))
            log.write(json.dumps(out[-1]) + "\n"); log.flush()
