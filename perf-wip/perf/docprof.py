"""Profile one statement of a docs page: docprof.py <page> <line> [n] [sort]"""
import ast, re, sys, textwrap, warnings
from pathlib import Path
from prof import prof
warnings.simplefilter("ignore")
ROOT = Path("/home/user/wt-perf-bench")
page = ROOT / sys.argv[1]; target = int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
sort = sys.argv[4] if len(sys.argv) > 4 else "cumulative"
text = page.read_text(); ns = {"__name__": "__docs__"}
for m in re.finditer(r"^([ \t]*)```python\n(.*?)^[ \t]*```", text, re.S | re.M):
    src = textwrap.dedent(m.group(2)); line0 = text[: m.start(2)].count("\n") + 1
    try: tree = ast.parse(src)
    except SyntaxError: continue
    for node in tree.body:
        code = compile(ast.Module([node], []), str(page), "exec")
        if line0 + node.lineno - 1 == target:
            print(ast.get_source_segment(src, node)[:400])
            prof(lambda: exec(code, ns), n, sort)
            sys.exit()
        try: exec(code, ns)
        except Exception as e: pass
