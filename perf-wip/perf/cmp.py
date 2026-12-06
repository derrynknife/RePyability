import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
same = diff = 0; ta = tb = 0.0
def walk(x, y, path, found):
    if type(x) != type(y): found.append((path, x, y)); return
    if isinstance(x, dict):
        for k in set(x) | set(y):
            if k not in x or k not in y: found.append((path + [k], x.get(k), y.get(k)))
            else: walk(x[k], y[k], path + [k], found)
    elif isinstance(x, list):
        if len(x) != len(y): found.append((path, len(x), len(y))); return
        for i, (p, q) in enumerate(zip(x, y)): walk(p, q, path + [i], found)
    elif x != y: found.append((path, x, y))
gains = []
for k in sorted(set(a) & set(b)):
    found = []; walk(a[k][0], b[k][0], [], found)
    ta += a[k][1]; tb += b[k][1]
    gains.append((a[k][1] - b[k][1], a[k][1], b[k][1], k))
    if found:
        diff += 1
        print("DIFF", k, len(found))
        for path, x, y in found[:3]:
            try: fx, fy = float.fromhex(x), float.fromhex(y); print("   ", path, fx, fy, "rel", abs(fx - fy) / max(abs(fx), 1e-300))
            except Exception: print("   ", path, str(x)[:100], str(y)[:100])
    else: same += 1
print("same", same, "diff", diff, "only-a", len(set(a) - set(b)), "only-b", len(set(b) - set(a)), "time a", round(ta, 1), "b", round(tb, 1))
by = {}
for g, x, y, k in gains:
    n = k.split(" | ")[1]; by.setdefault(n, [0.0, 0.0]); by[n][0] += x; by[n][1] += y
for n, (x, y) in sorted(by.items(), key=lambda kv: -kv[1][0]): print(f"  {n:24s} {x:8.1f} -> {y:8.1f}  x{(x / y if y else 0):.1f}")
