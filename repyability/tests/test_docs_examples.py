"""The documentation's examples run, and the values they quote are right.

Every ```python block of each page in ``docs/`` (and the README) is run in
order, in one namespace per page, as a reader pasting them would. A statement
whose last line ends in a comment of the form ``# -> <number>`` is evaluated,
and its value must equal the quoted number to the precision it is quoted at
(``0.9091`` to four decimals, ``2884.2`` to one). ``# ~> <number>`` quotes a
simulated value that varies with the simulator (surpyval's, for imperfect
repair), and must hold to within 10%. A comment that opens with a Python
literal quotes the value too (#223): ``# True`` or ``# False``, a string
(``# 'exact'``), or a tuple, list or dict (``# (0.9396, 0.9596)``), its
numbers ``inf`` and ``nan`` too, with ``->`` before it or not, running on
over the comment lines after it if it does not close on its first. An
arrow quote that opens as a value but does not parse fails. A literal's
numbers hold to the precision quoted (``15.06...`` to the digits shown),
its other items exactly; what follows the literal is the page's remark.
Blocks indented inside lists run too. A statement with no comment of its
own may have its quote on the next line, ``# -> ...``. Tracebacks point at
the page and line of the failing example.
"""

import ast
import io
import re
import textwrap
import tokenize
from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from repyability.tests.repository import CHECKOUT, ROOT

#: Every page of the documentation, but not those of the libraries that Lean
#: keeps beside the proofs once they are built.
PAGES = (
    [
        *(
            page
            for page in sorted((ROOT / "docs").rglob("*.md"))
            if ".lake" not in page.parts
        ),
        ROOT / "README.md",
    ]
    if CHECKOUT
    else []
)
BLOCK = re.compile(r"```python\n(.*?)```", re.S)
QUOTED = re.compile(r"#\s*(->|~>)\s*(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)")
#: A comment opening with a literal: True, False, a string, a tuple, a list
#: or a dict (of numbers, strings, ``inf`` and ``nan``), after ``->`` or not.
LITERAL = re.compile(r"#\s*(?:->\s*)?(True\b|False\b|'|\"|\(|\[|\{)")
#: An arrow quote that opens with a literal: one that does not parse is a
#: mistake, not a remark.
ARROW_LITERAL = re.compile(r"#\s*(->|~>)\s*['\"(\[{]")
#: A comment line that quotes what the statement before it gives.
FOLLOWING = re.compile(r"\s*#\s*(->|~>)")
#: A number quoted to the digits shown, ``15.06...``.
TRUNCATED = re.compile(r"(\d+\.\d+)\.\.\.")

#: The relative tolerance of a ``~>`` (about) quote.
ABOUT = 0.10


def tolerance(token: str) -> float:
    """Half a unit in the last quoted digit (``0.9091`` -> 5e-5)."""
    mantissa, _, exponent = token.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    scale = 10.0 ** int(exponent) if exponent else 1.0
    return 0.5 * 10.0 ** (-decimals) * scale * (1 + 1e-9)


class Number:
    """A quoted number (``# -> 0.9091``), to its precision."""

    def __init__(self, token: str, about: bool = False):
        self.token = token
        self.allowed = tolerance(token)
        if about:
            self.allowed = max(self.allowed, ABOUT * abs(float(token)))

    def holds(self, value) -> bool:
        got = float(np.asarray(value, dtype=float).reshape(-1)[0])
        return abs(got - float(self.token)) <= self.allowed

    def __str__(self) -> str:
        return self.token


class Literal:
    """A quoted literal (``# True``, ``# 'exact'``, ``# (0.93, 0.96)``):
    its numbers to the precision quoted, its other items exactly."""

    def __init__(self, source: str, tree: ast.expr, truncated: set):
        self.source, self.tree, self.truncated = source, tree, truncated

    def holds(self, value) -> bool:
        return self._matches(value, self.tree)

    def _matches(self, value, node) -> bool:
        if isinstance(node, ast.Dict):
            if not isinstance(value, Mapping):
                return False
            keys = [ast.literal_eval(key) for key in node.keys]
            return set(keys) == set(value) and all(
                self._matches(value[key], item)
                for key, item in zip(keys, node.values)
            )
        named = node.operand if isinstance(node, ast.UnaryOp) else node
        if isinstance(named, ast.Name):  # inf or nan, perhaps negative
            if isinstance(value, (bool, np.bool_, str)):
                return False
            try:
                number = float(value)
            except (TypeError, ValueError):
                return False
            if named.id == "nan":
                return bool(np.isnan(number))
            return number == (-np.inf if named is not node else np.inf)
        if isinstance(node, (ast.Tuple, ast.List)):
            if isinstance(value, (str, bytes, dict)) or not hasattr(
                value, "__len__"
            ):
                return False
            items = list(value)
            return len(items) == len(node.elts) and all(
                self._matches(item, element)
                for item, element in zip(items, node.elts)
            )
        constant = node.operand if isinstance(node, ast.UnaryOp) else node
        assert isinstance(constant, ast.Constant)
        quoted = constant.value
        if isinstance(quoted, bool):
            flag = np.asarray(value)
            return (
                flag.dtype == np.bool_
                and flag.size == 1
                and (bool(flag.reshape(-1)[0]) is quoted)
            )
        if isinstance(quoted, str):
            return isinstance(value, str) and value == quoted
        if isinstance(value, (bool, np.bool_, str)):
            return False
        token = ast.get_source_segment(self.source, node)
        assert token is not None
        allowed = tolerance(token.lstrip("-"))
        if constant.col_offset in self.truncated:
            allowed *= 2.0  # the digits shown, not rounded
        try:
            number = float(token)
            return abs(float(value) - number) <= allowed
        except (TypeError, ValueError):
            return False

    def __str__(self) -> str:
        return self.source


#: The nodes a quoted literal may be made of: constants, tuples, lists and
#: dicts of them, a minus, and ``inf`` and ``nan``.
_LITERAL_NODES = (
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.UnaryOp,
    ast.USub,
    ast.Load,
    ast.Name,
)


def _plain(tree: ast.expr) -> bool:
    """Whether ``tree`` is a quoted literal's (see ``_LITERAL_NODES``)."""
    return all(
        isinstance(node, _LITERAL_NODES)
        and (not isinstance(node, ast.Name) or node.id in ("inf", "nan"))
        and (
            not isinstance(node, ast.UnaryOp) or isinstance(node.op, ast.USub)
        )
        for node in ast.walk(tree)
    )


def literal(comment: str, more: Sequence[str] = ()):
    """The literal ``comment`` opens with, or None: the comment is a
    remark. ``more`` are the comment lines after it, which a quote that
    runs over several lines goes on into."""
    start = LITERAL.search(comment)
    if start is None:
        return None
    text = comment[start.start(1) :]
    for line in [""] + list(more):
        text = text + " " + line.strip().lstrip("#") if line else text
        found = _literal(text)
        if found is not None:
            return found
    return None


def _literal(text: str):
    """The literal ``text`` opens with (see ``literal``), or None."""
    truncated: set = set()
    cleaned, last = [], 0
    for match in TRUNCATED.finditer(text):
        cleaned.append(text[last : match.start()])
        truncated.add(sum(map(len, cleaned)))
        cleaned.append(match.group(1))
        last = match.end()
    text = "".join(cleaned) + text[last:]
    # The shortest opening of the comment that parses as a literal.
    for end in range(1, len(text) + 1):
        if text[end - 1] not in ")]}'\"e":
            continue
        source = text[:end]
        try:
            tree = ast.parse(source, mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(tree, (ast.Constant, ast.Tuple, ast.List, ast.Dict)):
            return None
        if isinstance(tree, ast.Constant) and not isinstance(
            tree.value, (bool, str)
        ):
            return None
        if not _plain(tree):
            return None
        return Literal(source, tree, truncated)
    return None


class Unparsed:
    """An arrow quote that opens as a literal but is not one: the page
    is wrong, so it never holds."""

    def __init__(self, comment: str):
        self.comment = comment

    def holds(self, value) -> bool:
        return False

    def __str__(self) -> str:
        return f"{self.comment} (which does not parse as a value)"


#: A block that opens ``# Needs surpyval's <name>`` runs only with a
#: surpyval that has ``<name>`` (one newer than the minimum, whose block
#: the minimum-dependencies run leaves out). Drop the line once the
#: minimum surpyval has it.
NEEDS = re.compile(r"\A# Needs surpyval's (\w+)")


def available(code: str) -> bool:
    """Whether a block's code runs with the surpyval installed (see
    ``NEEDS``)."""
    import surpyval

    needs = NEEDS.match(code)
    return needs is None or hasattr(surpyval, needs.group(1))


def examples(text: str):
    """Each top-level statement of each python block, in page order: its
    first line in the page, its AST node (line numbers set to the page's),
    and what it quotes, if anything: on its last line or, with no comment
    there, on the ``# -> ...`` line after it, a quote running on over the
    comment lines that follow; a ``Number``, a ``Literal``, or
    ``Unparsed`` for an arrow quote that opens as a value but is not
    one."""
    for block in BLOCK.finditer(text):
        code = textwrap.dedent(block.group(1))
        if not available(code):
            continue
        offset = text.count("\n", 0, block.start()) + 1
        lines = code.splitlines()
        for node in ast.parse(code).body:
            at = node.end_lineno - 1
            last = lines[at]
            if comment_of(last) is None and node.end_lineno < len(lines):
                # A quote on the line after the statement, as a long one
                # is written.
                after = lines[node.end_lineno]
                if FOLLOWING.match(after):
                    at, last = node.end_lineno, after
            # The comment lines after it, which a quote may run on into.
            more = []
            for line in lines[at + 1 :]:
                if not line.lstrip().startswith("#") or FOLLOWING.match(line):
                    break
                more.append(line)
            quoted = QUOTED.search(last)
            ast.increment_lineno(node, offset)
            if quoted is not None:
                arrow, number = quoted.groups()
                yield node.lineno, node, Number(number, arrow == "~>")
                continue
            comment = comment_of(last)
            check = None if comment is None else literal(comment, more)
            if check is None and comment and ARROW_LITERAL.match(comment):
                check = Unparsed(comment)
            yield node.lineno, node, check


def comment_of(line: str):
    """The comment ending ``line``, or None (a ``#`` in a string is not
    one)."""
    tokens = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(line).readline):
            tokens.append(token)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    for token in tokens:
        if token.type == tokenize.COMMENT:
            return token.string
    return None


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_examples_run_and_quoted_numbers_hold(page):
    if not page.exists():
        pytest.skip("the documentation sources are not available")
    filename = str(page)
    namespace: dict = {"__name__": "__docs__"}
    for line, node, quoted in examples(page.read_text()):
        if quoted is None or not isinstance(node, ast.Expr):
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, filename, "exec"), namespace)
            continue
        expression = ast.Expression(node.value)
        value = eval(compile(expression, filename, "eval"), namespace)
        assert quoted.holds(value), (
            f"{page.relative_to(ROOT)}:{line} gives {value!r}, but the page "
            f"quotes {quoted}"
        )


def test_every_page_is_covered():
    # Guard against the page list silently going empty (e.g. a moved docs/).
    # An installed copy has no docs: its ROOT is site-packages, which may
    # hold another package's docs/ (#167).
    if not CHECKOUT:
        pytest.skip("the documentation sources are not available")
    assert len(PAGES) > 10
    quoted = [
        check
        for page in PAGES
        for _, _, check in examples(page.read_text())
        if check is not None
    ]
    assert sum(isinstance(check, Number) for check in quoted) > 100
    assert sum(isinstance(check, Literal) for check in quoted) > 50


def test_a_block_needing_a_newer_surpyval_is_left_out_without_it():
    assert available("x = 1\n")
    assert available("# Needs surpyval's Weibull (any)\nx = 1\n")
    assert not available("# Needs surpyval's NoSuchThing (9.9)\nx = 1\n")
    page = "```python\n# Needs surpyval's NoSuchThing (9.9)\nx = 1\n```\n"
    assert list(examples(page)) == []


def test_literals_are_read_as_quoted():
    assert literal("# True: exact") is not None
    assert literal("# True").holds(np.bool_(True))
    assert not literal("# True").holds(1.0)
    assert not literal("# False").holds(True)
    assert literal("# 'exact'").holds("exact")
    assert not literal("# 'exact'").holds("simulated")
    pair = literal("# (0.9396, 0.9596)   the 5th to 95th percentile")
    assert pair.holds((0.93962, 0.95955))
    assert not pair.holds((0.9397, 0.9596))
    assert not pair.holds((0.9396,))
    assert literal("# (15.06..., False): down at 15.06").holds(
        (15.0699, False)
    )
    assert literal("# (128, 8)   128 units").holds((128, 8))
    assert literal("# [['a', 'c'], ['b']]").holds([["a", "c"], ["b"]])
    assert literal("# ('pumps',)").holds(("pumps",))
    # Remarks are not quotes.
    for remark in ("# (the default)", "# a remark", "# (a, b)", "# (1)"):
        assert literal(remark) is None


def test_a_quote_after_an_arrow_or_on_the_next_line_is_read():
    # `# -> [..]` and `# -> (..)` are quotes as `# [..]` is, and so is a
    # `# -> ...` line right after a statement with no comment of its own.
    assert literal("# -> [0.95, 0.52]").holds([0.95, 0.52])
    assert not literal("# -> [0.95, 0.52]").holds([0.95, 0.53])
    assert literal("# -> ('GB', 0.98599)").holds(("GB", 0.985991))
    assert literal("# -> 'exact'").holds("exact")
    page = (
        "```python\nx = [0.5, 0.25]\nx\n# -> [0.5, 0.25]\n"
        "x   # a remark\n# -> [9]\nx[0]   # -> 0.5\n```\n"
    )
    found = {line: quoted for line, _, quoted in examples(page)}
    assert str(found[3]) == "[0.5, 0.25]"
    assert found[5] is None  # a statement's own remark: no quote after
    assert str(found[7]) == "0.5"


def test_dicts_inf_nan_and_quotes_over_several_lines_are_read():
    assert literal("# -> ({'p': 1}, 5000.0)").holds(({"p": 1}, 5000.0))
    assert not literal("# -> ({'p': 1}, 5000.0)").holds(({"p": 2}, 5000.0))
    assert not literal("# {'a': 1.0}").holds({"a": 1.0, "s": 1.0})
    assert literal("# -> ('x', 7.3..., inf)").holds(("x", 7.31, float("inf")))
    assert literal("# -> [nan, 1.0]").holds([float("nan"), 1.0])
    assert literal("# -> (-inf, 1.0)").holds((-float("inf"), 1.0))
    assert not literal("# -> (-inf, 1.0)").holds((float("inf"), 1.0))
    assert not literal("# -> [inf]").holds(["inf"])
    assert not literal("# -> [0.5, ...]").holds([0.5, 1.0])
    quote = literal("# -> [(1.0, 'a'),", ["#     (2.0, 'b')]"])
    assert quote.holds([(1.0, "a"), (2.0, "b")])
    assert not quote.holds([(1.0, "a"), (2.5, "b")])
    # An arrow quote that opens as a value but is not one fails.
    page = "```python\nx = [1.0, 2.0]\nx   # -> [1. 2.]\n```\n"
    (_, _, quoted), *_ = [found for found in examples(page) if found[2]]
    assert isinstance(quoted, Unparsed) and not quoted.holds([1.0, 2.0])
    # A remark that opens with a bracket, without an arrow, stays one.
    assert literal("# (the default)") is None
