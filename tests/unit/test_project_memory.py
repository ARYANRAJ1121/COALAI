"""Project memory tool: code graph rebuilt from source, bounded task memory."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "project_memory", Path(__file__).resolve().parents[2] / "scripts" / "project_memory.py"
)
pm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pm)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    pkg = tmp_path / "src" / "coalai"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8-sig")  # empty file with a BOM-like start
    (pkg / "sub" / "__init__.py").write_text("")
    (pkg / "util.py").write_text('"""Helpers."""\n\ndef helper():\n    return 1\n')
    (pkg / "sub" / "core.py").write_text('"""Core logic."""\nfrom coalai import util\nfrom coalai.util import helper\n\nclass Engine: ...\n')
    (pkg / "main.py").write_text('"""Entry point."""\nimport coalai.sub.core\nfrom coalai.sub import core\n')
    (pkg / "broken.py").write_text("def (:\n")  # must not stop the scan
    return tmp_path


def test_scan_builds_edges_and_survives_a_broken_file(repo: Path) -> None:
    g = pm.Memory(repo).scan()
    assert "coalai.broken" in g["modules"]
    assert ["coalai.sub.core", "coalai.util"] in g["edges"]
    assert ["coalai.main", "coalai.sub.core"] in g["edges"]
    assert g["modules"]["coalai.sub.core"]["summary"] == "Core logic."
    assert "Engine" in g["modules"]["coalai.sub.core"]["defs"]


def test_neighbours_show_both_directions(repo: Path) -> None:
    mem = pm.Memory(repo)
    mem.scan()
    uses, used_by = mem.neighbours("coalai.util")
    assert uses == [] and used_by == ["coalai.sub.core"]


def test_task_lifecycle_and_ids(repo: Path) -> None:
    mem = pm.Memory(repo)
    mem.init()
    t1 = mem.add_task("write tests", today=date(2026, 12, 1))
    t2 = mem.add_task("ship it", today=date(2026, 12, 1))
    assert (t1, t2) == ("T1", "T2")
    assert mem.done_task("T1", today=date(2026, 12, 2)) is True
    assert mem.done_task("T9") is False
    data = mem._read_tasks()
    assert len(data["Open"]) == 1 and "T2" in data["Open"][0]
    assert data["Done"][0].startswith("- [x] T1 write tests (done 2026-12-02)")
    assert mem.add_decision("use local models", today=date(2026, 12, 2)) == "D1"


def test_prune_archives_only_old_done_tasks(repo: Path) -> None:
    mem = pm.Memory(repo)
    mem.init()
    mem.add_task("old", today=date(2026, 11, 1))
    mem.add_task("recent", today=date(2026, 12, 14))
    mem.done_task("T1", today=date(2026, 11, 2))
    mem.done_task("T2", today=date(2026, 12, 14))
    assert mem.prune(days=14, today=date(2026, 12, 15)) == 1
    data = mem._read_tasks()
    assert len(data["Archive"]) == 1 and "old" in data["Archive"][0]
    assert len(data["Done"]) == 1 and "recent" in data["Done"][0]


def test_brief_is_bounded_and_focuses_on_one_module(repo: Path) -> None:
    mem = pm.Memory(repo)
    mem.init()
    mem.scan()
    for i in range(200):
        mem.add_task(f"task number {i} " + "x" * 60)
    out = mem.brief(max_tokens=300)
    assert len(out) <= 300 * pm.CHARS_PER_TOKEN + 60
    assert "truncated" in out
    capped = mem.brief(max_tokens=5000)
    assert "(+190 more" in capped  # only the first ten open tasks are listed
    focused = mem.brief(module="coalai.sub.core", max_tokens=5000)
    assert "Imports: coalai.util" in focused and "Imported by: coalai.main" in focused


def test_cli_round_trip(repo: Path, capsys) -> None:
    root = ["--root", str(repo)]
    assert pm.main([*root, "scan"]) == 0
    assert pm.main([*root, "task", "add", "do the thing"]) == 0
    assert pm.main([*root, "brief"]) == 0
    assert "do the thing" in capsys.readouterr().out
