"""measure.py <page> <line> [repeat]: time a docs statement (wall and CPU), digest its value."""
import ast, hashlib, json, os, sys, time, warnings, statistics
warnings.simplefilter("ignore")
sys.path.insert(0, "/tmp/claude-0/-home-user/7e45a2f3-a3ae-558a-887e-f118a0a0bba7/scratchpad/perf")
from docns import upto
import numpy as np, repyability
from repyability.rbd.results import plain
page, line = sys.argv[1], int(sys.argv[2]); repeat = int(sys.argv[3]) if len(sys.argv) > 3 else 5
ns, code, src = upto(page, line)
node = ast.parse(src).body[0]
def hexed(v):
    if isinstance(v, float): return v.hex()
    if isinstance(v, dict): return {str(k): hexed(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [hexed(x) for x in v]
    return v if isinstance(v, (str, int, bool, type(None))) else repr(v)
walls, cpus, digests = [], [], set()
for i in range(repeat + 1):
    w, c = time.perf_counter(), time.process_time()
    if isinstance(node, ast.Assign):
        exec(code, ns); value = ns[node.targets[0].id]
    else:
        value = eval(compile(ast.Expression(node.value), page, "eval"), ns)
    w, c = time.perf_counter() - w, time.process_time() - c
    if i: walls.append(w); cpus.append(c)
    else: first = (w, c)
    d = hexed(plain(value))
    if isinstance(d, dict): d.pop("engine", None)
    digests.add(hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest())
f = lambda x: f"best {min(x):.3f} median {statistics.median(x):.3f} worst {max(x):.3f}"
print(os.path.dirname(repyability.__file__), f"{page}:{line}", "load", os.getloadavg()[0])
print("  first call: wall %.3f cpu %.3f" % first); print("  wall", f(walls)); print("  cpu ", f(cpus)); print("  digest", sorted(digests), getattr(value, "engine", ""))
