"""The page of how each node is worked out (``docs/nodes.md``) says what
``analysis_routes()`` says (see ``repyability.tests.node_table``, which
makes its tables), and leaves out no kind of node."""

import pathlib

import pytest

from repyability.tests import capabilities, node_table
from repyability.tests.test_catalogue import (
    NONREPAIRABLE_NODES,
    REPAIRABLE_NODES,
)

PAGE = pathlib.Path(__file__).resolve().parents[2] / "docs" / "nodes.md"


def test_the_page_s_tables_are_current():
    text = PAGE.read_text()
    start = text.index(node_table.START)
    end = text.index(node_table.END) + len(node_table.END)
    assert text[start:end] == node_table.tables(), (
        "The tables of docs/nodes.md are out of date: run "
        "`python -m repyability.tests.node_table` to write them."
    )


@pytest.mark.parametrize("nodes", [NONREPAIRABLE_NODES, REPAIRABLE_NODES])
def test_every_public_node_is_named(nodes):
    text = PAGE.read_text()
    missing = sorted(
        node.__name__ for node in nodes if f"`{node.__name__}`" not in text
    )
    assert not missing, f"Give each of these a row in node_table.py: {missing}"


@pytest.mark.parametrize(
    "model, groups",
    [
        ("NonRepairableRBD", node_table.UNREPAIRED),
        ("RepairableRBD", node_table.REPAIRED),
    ],
)
def test_every_kind_of_the_readme_s_matrices_has_a_row(model, groups):
    rows = {
        kind
        for _, group in groups
        for _, kinds, _ in group
        for kind in node_table._all(kinds)
    }
    missing = {kind for _, kind in capabilities.NODES[model]} - rows
    assert not missing, f"Give each of these a row in node_table.py: {missing}"
