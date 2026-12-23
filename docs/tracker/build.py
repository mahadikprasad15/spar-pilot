"""Build docs/tracker/index.html from tracker.json.

Edit tracker.json, then run: python -m docs.tracker.build
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "tracker.json"
TEMPLATE = HERE / "template.html"
PAGE = HERE / "index.html"
STATUSES = {"done", "partial", "next", "open", "gated", "skipped"}


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def validate(data: dict) -> None:
    sources = set(data["sources"])

    def check(item: dict, where: str, needs_source: bool = True) -> None:
        if "status" in item and item["status"] not in STATUSES:
            raise ValueError(f"{where}: unknown status {item['status']!r}")
        if needs_source and item.get("source") not in sources:
            raise ValueError(f"{where}: source must be one of {sorted(sources)}")

    for regime in data["regimes"]:
        if len(regime["cells"]) != len(data["rungs"]):
            raise ValueError(f"{regime['name']}: needs {len(data['rungs'])} cells, one per question")
        for i, cell in enumerate(regime["cells"]):
            if "status" not in cell:
                raise ValueError(f"{regime['name']} cell {i}: missing status")
            check(cell, f"{regime['name']} cell {i}", cell["status"] in {"done", "partial"})
    for chart in data["bars"]:
        for row in chart["rows"]:
            check(row, f"{chart['title']} / {row['label']}")
    table = data["breakdown"]
    check(table, "breakdown")
    for row in table["slices"] + table["gaps"]:
        values = row["net"] if "net" in row else row["gap"]
        if len(values) != len(table["models"]):
            raise ValueError(f"breakdown {row['name']}: needs one value per model")
    for i, model in enumerate(table["models"]):
        total = sum(r["net"][i] for r in table["slices"] if r["axis"] == "Solution steps")
        if total != table["total"][i]:
            raise ValueError(f"breakdown {model}: step groups do not add up to the overall change")
    for row in data["results"]:
        check(row, f"result {row['model']}")
    for lane in data["steps"]:
        for step in lane["steps"]:
            if "status" not in step:
                raise ValueError(f"{step['name']}: missing status")
            check(step, step["name"], step["status"] in {"done", "partial"})


def render(data: dict) -> str:
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", blob)


if __name__ == "__main__":
    tracker = load()
    validate(tracker)
    PAGE.write_text(render(tracker), encoding="utf-8")
    print(f"wrote {PAGE}")
