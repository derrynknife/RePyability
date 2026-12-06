"""MODEL_ATLAS.md names every public class, so it cannot go stale
silently: a new public class is placed on the atlas's axes (or among
the inputs and results by question) when it is added."""

import inspect
import pathlib
import re

import repyability
import repyability.schedule
import repyability.value
from repyability.tests import atlas

ATLAS = pathlib.Path(__file__).resolve().parents[2] / "MODEL_ATLAS.md"

#: The packages whose ``__all__`` is public.
PACKAGES = (repyability, repyability.schedule, repyability.value)


def public_classes() -> set:
    return {
        name
        for package in PACKAGES
        for name in package.__all__
        if inspect.isclass(getattr(package, name))
    }


def what_exists() -> str:
    text = ATLAS.read_text()
    start = text.index("## What exists")
    return text[start : text.index("\n## ", start + 1)]


def test_the_atlas_names_every_public_class():
    named = set(re.findall(r"`([A-Za-z_]\w*)`", what_exists()))
    missing = sorted(public_classes() - named)
    assert not missing, (
        "Place each of these in MODEL_ATLAS.md's 'What exists' (the models "
        f"table on the axes, or the table by question): {missing}"
    )


def test_the_atlas_names_no_class_that_is_gone():
    # A name in the tables that looks like a class must be public.
    tables = [
        line for line in what_exists().splitlines() if line.startswith("|")
    ]
    named = {
        name
        for line in tables
        for name in re.findall(r"`([A-Z]\w*)`", line.split("|")[1])
    }
    assert named <= public_classes()


def test_the_generated_counts_have_their_place():
    text = ATLAS.read_text()
    assert text.index(atlas.START) < text.index(atlas.END)


def test_a_reason_keeps_what_is_common_to_its_diagrams():
    reason = atlas.reason(
        "sf() needs a time to the top event, which the tree's events 'a' "
        "and 'b' (repaired) do not give: ask for point_availability. More.",
        ["sf", "point_availability", "availability"],
    )
    assert reason == (
        "… needs a time to the top event, which the tree's events … and … "
        "do not give"
    )
