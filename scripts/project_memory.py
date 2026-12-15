#!/usr/bin/env python
"""
COALAI project memory: a code graph plus a small task memory for coding agents.

Why it exists
  A model starting a new session knows nothing about the project or what the last model
  did. Re-reading the whole repo costs a lot of tokens. This tool keeps two things:

    * a graph of the code, rebuilt from the source on demand (never maintained by hand,
      so it cannot go stale), and
    * a short markdown task memory (open tasks, decisions, done items), edited through
      commands so the format stays small and predictable.

  `brief` prints one bounded block: the rules, open tasks, recent decisions and, when asked,
  only the neighbourhood of one module. That block is what a model reads at session start.

Commands
  init                      create .coalai/RULES.md and .coalai/TASKS.md
  scan                      rebuild the code graph (.coalai/graph.json)
  brief [--module M|--file F] [--max-tokens N]
  task add "text" | task done ID | task list
  decision "text"
  prune [--days N]          move old done tasks to the archive section
  show MODULE               one module and its direct neighbours

Everything is local files. There is no database and no network access.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

CHARS_PER_TOKEN = 3  # same pessimistic estimate the gateway uses
MAX_OPEN_SHOWN = 10


def _today() -> date:
    return datetime.now(UTC).date()

RULES_TEXT = """# Rules for any model working on this project

1. At the start of a session run: `python scripts/project_memory.py brief`
   (add `--module coalai.reliability.routing` to focus on one module).
2. Work on open tasks first. When one is finished run: `task done ID`.
3. Record a choice that future work depends on with: `decision "text"`.
4. Do not edit `.coalai/graph.json`. It is rebuilt from the code with `scan`.
5. Keep entries short, one line each. Run `prune` when the file grows.
"""

TASKS_HEADER = "# Task memory\n"
SECTIONS = ("Open", "Decisions", "Done", "Archive")


class Memory:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.dir = self.root / ".coalai"
        self.rules = self.dir / "RULES.md"
        self.tasks = self.dir / "TASKS.md"
        self.graph = self.dir / "graph.json"

    # ── setup ────────────────────────────────────────────────────────────

    def init(self) -> None:
        self.dir.mkdir(exist_ok=True)
        if not self.rules.exists():
            self.rules.write_text(RULES_TEXT, encoding="utf-8")
        if not self.tasks.exists():
            self._write_tasks({s: [] for s in SECTIONS})

    # ── task file (markdown, one line per entry) ─────────────────────────

    def _read_tasks(self) -> dict[str, list[str]]:
        data: dict[str, list[str]] = {s: [] for s in SECTIONS}
        if not self.tasks.exists():
            return data
        current = None
        for line in self.tasks.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^## (\w+)\s*$", line)
            if m and m.group(1) in data:
                current = m.group(1)
            elif current and line.startswith("- "):
                data[current].append(line)
        return data

    def _write_tasks(self, data: dict[str, list[str]]) -> None:
        self.dir.mkdir(exist_ok=True)
        out = [TASKS_HEADER]
        for s in SECTIONS:
            out.append(f"## {s}\n")
            out.extend(data.get(s, []))
            out.append("")
        self.tasks.write_text("\n".join(out), encoding="utf-8")

    def _next_id(self, data: dict[str, list[str]], prefix: str) -> int:
        ids = [int(m.group(1)) for sec in data.values() for line in sec if (m := re.search(rf"\b{prefix}(\d+)\b", line))]
        return max(ids, default=0) + 1

    def add_task(self, text: str, today: date | None = None) -> str:
        data = self._read_tasks()
        tid = f"T{self._next_id(data, 'T')}"
        data["Open"].append(f"- [ ] {tid} {text.strip()} ({(today or _today()).isoformat()})")
        self._write_tasks(data)
        return tid

    def done_task(self, tid: str, today: date | None = None) -> bool:
        data = self._read_tasks()
        for i, line in enumerate(data["Open"]):
            if re.search(rf"\b{re.escape(tid)}\b", line):
                text = re.sub(r"^- \[ \] ", "", line)
                text = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}\)$", "", text)
                data["Open"].pop(i)
                data["Done"].append(f"- [x] {text} (done {(today or _today()).isoformat()})")
                self._write_tasks(data)
                return True
        return False

    def add_decision(self, text: str, today: date | None = None) -> str:
        data = self._read_tasks()
        did = f"D{self._next_id(data, 'D')}"
        data["Decisions"].append(f"- {did} {text.strip()} ({(today or _today()).isoformat()})")
        self._write_tasks(data)
        return did

    def prune(self, days: int = 14, today: date | None = None) -> int:
        data = self._read_tasks()
        cutoff = (today or _today()) - timedelta(days=days)
        keep, moved = [], 0
        for line in data["Done"]:
            m = re.search(r"\(done (\d{4}-\d{2}-\d{2})\)$", line)
            if m and datetime.strptime(m.group(1), "%Y-%m-%d").replace(tzinfo=UTC).date() < cutoff:
                data["Archive"].append(line)
                moved += 1
            else:
                keep.append(line)
        data["Done"] = keep
        self._write_tasks(data)
        return moved

    # ── code graph (always rebuilt from source) ──────────────────────────

    def scan(self, package: str = "coalai") -> dict:
        src = self.root / "src"
        pkg_dir = src / package
        files = sorted(pkg_dir.rglob("*.py"))
        names: dict[Path, str] = {}
        for p in files:
            parts = list(p.relative_to(src).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            names[p] = ".".join(parts)
        known = set(names.values())

        modules: dict[str, dict] = {}
        edges: set[tuple[str, str]] = set()
        for p, name in names.items():
            text = p.read_text(encoding="utf-8-sig")  # tolerate a byte-order mark
            try:
                tree = ast.parse(text)
            except SyntaxError:
                tree = ast.parse("")  # keep the module listed, with no links
            doc = (ast.get_docstring(tree) or "").strip().splitlines()
            modules[name] = {
                "path": str(p.relative_to(self.root)).replace("\\", "/"),
                "summary": doc[0] if doc else "",
                "defs": [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))],
                "lines": text.count("\n") + 1,
            }
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name in known:
                            edges.add((name, a.name))
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0 and node.module.startswith(package):
                    hit = False
                    for a in node.names:
                        cand = f"{node.module}.{a.name}"
                        if cand in known:
                            edges.add((name, cand))
                            hit = True
                    if not hit and node.module in known:
                        edges.add((name, node.module))
        edges = {(a, b) for a, b in edges if a != b}
        graph = {"generated": datetime.now(UTC).isoformat(timespec="seconds"), "modules": modules, "edges": sorted(map(list, edges))}
        self.dir.mkdir(exist_ok=True)
        self.graph.write_text(json.dumps(graph, indent=1), encoding="utf-8")
        return graph

    def _load_graph(self) -> dict:
        if not self.graph.exists():
            return self.scan()
        return json.loads(self.graph.read_text(encoding="utf-8"))

    def neighbours(self, module: str) -> tuple[list[str], list[str]]:
        g = self._load_graph()
        uses = sorted(b for a, b in g["edges"] if a == module)
        used_by = sorted(a for a, b in g["edges"] if b == module)
        return uses, used_by

    def resolve_module(self, module: str | None, file: str | None) -> str | None:
        g = self._load_graph()
        if module:
            return module if module in g["modules"] else None
        if file:
            norm = file.replace("\\", "/")
            for name, info in g["modules"].items():
                if info["path"] == norm or norm.endswith(info["path"]):
                    return name
        return None

    # ── brief: the bounded block a model reads at session start ──────────

    def brief(self, module: str | None = None, max_tokens: int = 1500) -> str:
        budget = max_tokens * CHARS_PER_TOKEN
        data = self._read_tasks()
        g = self._load_graph()
        parts: list[str] = []
        if self.rules.exists():
            parts.append(self.rules.read_text(encoding="utf-8").strip())
        if module and module in g["modules"]:
            info = g["modules"][module]
            uses, used_by = self.neighbours(module)
            parts.append(
                f"## Module {module}\n{info['path']} ({info['lines']} lines). {info['summary']}\n"
                f"Defines: {', '.join(info['defs'][:15]) or '-'}\n"
                f"Imports: {', '.join(uses) or '-'}\n"
                f"Imported by: {', '.join(used_by) or '-'}"
            )
        else:
            fan_in: dict[str, int] = {}
            for _, b in g["edges"]:
                fan_in[b] = fan_in.get(b, 0) + 1
            top = sorted(fan_in, key=lambda k: -fan_in[k])[:8]
            parts.append(
                f"## Project map ({len(g['modules'])} modules, {len(g['edges'])} links)\n"
                + "\n".join(f"- {m} (used by {fan_in[m]}): {g['modules'][m]['summary']}" for m in top)
                + "\nUse `brief --module NAME` to see one module's neighbours."
            )
        shown = data["Open"][:MAX_OPEN_SHOWN]
        more = len(data["Open"]) - len(shown)
        open_text = "\n".join(shown) or "- none"
        if more > 0:
            open_text += f"\n- (+{more} more, run `task list`)"
        parts.append("## Open tasks\n" + open_text)
        parts.append("## Recent decisions\n" + ("\n".join(data["Decisions"][-5:]) or "- none"))
        text = "\n\n".join(parts) + "\n"
        if len(text) > budget:
            text = text[: max(0, budget - 40)].rstrip() + "\n[truncated to fit the token budget]\n"
        return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="COALAI project memory (code graph + task memory)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("scan")
    b = sub.add_parser("brief")
    b.add_argument("--module")
    b.add_argument("--file")
    b.add_argument("--max-tokens", type=int, default=1500)
    t = sub.add_parser("task")
    t.add_argument("action", choices=["add", "done", "list"])
    t.add_argument("arg", nargs="?")
    d = sub.add_parser("decision")
    d.add_argument("text")
    pr = sub.add_parser("prune")
    pr.add_argument("--days", type=int, default=14)
    s = sub.add_parser("show")
    s.add_argument("module")
    a = ap.parse_args(argv)

    mem = Memory(Path(a.root))
    if a.cmd == "init":
        mem.init()
        print(f"created {mem.dir}")
    elif a.cmd == "scan":
        g = mem.scan()
        print(f"{len(g['modules'])} modules, {len(g['edges'])} links")
    elif a.cmd == "brief":
        mem.init()
        module = mem.resolve_module(a.module, a.file)
        print(mem.brief(module, a.max_tokens), end="")
    elif a.cmd == "task":
        mem.init()
        if a.action == "add" and a.arg:
            print(mem.add_task(a.arg))
        elif a.action == "done" and a.arg:
            print("done" if mem.done_task(a.arg) else "no such open task")
        else:
            print("\n".join(mem._read_tasks()["Open"]) or "no open tasks")
    elif a.cmd == "decision":
        mem.init()
        print(mem.add_decision(a.text))
    elif a.cmd == "prune":
        mem.init()
        print(f"archived {mem.prune(a.days)} done task(s)")
    elif a.cmd == "show":
        uses, used_by = mem.neighbours(a.module)
        print(f"{a.module}\n  imports: {', '.join(uses) or '-'}\n  imported by: {', '.join(used_by) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
