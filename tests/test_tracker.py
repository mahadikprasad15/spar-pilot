"""The experiment tracker: its data must be complete and every number must name its source."""
import copy

import pytest

from docs.tracker import build


def test_shipped_data_is_valid_and_page_is_current():
    data = build.load()
    build.validate(data)
    assert build.PAGE.read_text(encoding="utf-8") == build.render(data)


@pytest.mark.parametrize("breakage, message", [
    (lambda d: d["regimes"][0]["cells"].pop(), "cells"),
    (lambda d: d["regimes"][0]["cells"][0].update(status="finished"), "status"),
    (lambda d: d["results"][0].pop("source"), "source"),
    (lambda d: d["results"][0].update(source="nowhere"), "source"),
    (lambda d: d["bars"][0]["rows"][0].pop("source"), "source"),
    (lambda d: d["steps"][0]["steps"][0].update(status="?"), "status"),
    (lambda d: d["breakdown"].pop("source"), "source"),
    (lambda d: d["breakdown"]["slices"][0]["net"].append(1), "breakdown"),
    (lambda d: d["breakdown"]["slices"][0]["net"].__setitem__(0, 99), "add up"),
])
def test_validation_rejects_broken_data(breakage, message):
    data = copy.deepcopy(build.load())
    breakage(data)
    with pytest.raises(ValueError, match=message):
        build.validate(data)


def test_data_cannot_close_the_script_tag():
    data = build.load()
    data["headline"] = "</script><b>x"
    assert "</script><b>x" not in build.render(data)
