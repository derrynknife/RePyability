import json, collections, sys
d = [json.loads(l) for l in open('sweep.jsonl')]
print(len(d), collections.Counter(r[0] for r in d))
fam = sys.argv[1] if len(sys.argv) > 1 else None
if fam: d = [r for r in d if r[0] == fam]
d.sort(key=lambda r: -r[4])
for r in d[:int(sys.argv[2]) if len(sys.argv) > 2 else 30]: print(f"{r[0][:10]:10s} {r[1][:38]:38s} {r[2]:30s} {r[3]:8s} {r[4]*1e3:9.1f} {r[5]*1e3:9.1f}")
tot = collections.Counter(); 
for r in d: tot[r[2]] += r[5]
print([(k, round(v,2)) for k,v in tot.most_common(30)])
