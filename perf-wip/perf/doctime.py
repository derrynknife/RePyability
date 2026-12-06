"""Time every top-level statement of the docs' python blocks."""
import ast, json, re, sys, textwrap, time, warnings
from pathlib import Path
warnings.simplefilter("ignore")
ROOT = Path("/home/user/wt-perf-bench")
BLOCK = re.compile(r"```python\n(.*?)```", re.S)
pages = sorted((ROOT / "docs").rglob("*.md")) + [ROOT / "README.md"]
only = sys.argv[1:]
log = open("/tmp/claude-0/-home-user/7e45a2f3-a3ae-558a-887e-f118a0a0bba7/scratchpad/perf/doctime.jsonl", "a")
for page in pages:
    if only and not any(o in str(page) for o in only): continue
    text = page.read_text()
    ns = {"__name__": "__docs__"}
    t_page = time.perf_counter()
    for m in re.finditer(r"^([ \t]*)```python\n(.*?)^[ \t]*```", text, re.S | re.M):
        src = textwrap.dedent(m.group(2))
        line0 = text[: m.start(2)].count("\n") + 1
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            code = compile(ast.Module([node], []), str(page), "exec")
            t0 = time.perf_counter()
            try:
                exec(code, ns)
                st = "ok"
            except Exception as e:
                st = type(e).__name__
            dt = time.perf_counter() - t0
            if dt > 0.02:
                seg = ast.get_source_segment(src, node) or ""
                log.write(json.dumps([str(page.relative_to(ROOT)), line0 + node.lineno - 1, seg[:300], st, dt]) + "\n"); log.flush()
    print(page.relative_to(ROOT), round(time.perf_counter() - t_page, 1), flush=True)
