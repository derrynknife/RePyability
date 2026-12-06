"""Run a docs page up to (not including) a line; return the namespace."""
import ast, re, sys, textwrap, warnings
from pathlib import Path
warnings.simplefilter("ignore")
ROOT = Path("/home/user/wt-perf-bench")
def upto(page, target, include=False):
    page = ROOT / page
    text = page.read_text(); ns = {"__name__": "__docs__"}
    for m in re.finditer(r"^([ \t]*)```python\n(.*?)^[ \t]*```", text, re.S | re.M):
        src = textwrap.dedent(m.group(2)); line0 = text[: m.start(2)].count("\n") + 1
        try: tree = ast.parse(src)
        except SyntaxError: continue
        for node in tree.body:
            code = compile(ast.Module([node], []), str(page), "exec")
            if line0 + node.lineno - 1 == target:
                if include: exec(code, ns)
                return ns, code, ast.get_source_segment(src, node)
            try: exec(code, ns)
            except Exception as e: pass
    raise SystemExit("line not found")
