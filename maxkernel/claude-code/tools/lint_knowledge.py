"""Keeps the TPU kernel knowledge base clean and internally consistent.

The files under `reference/design/`, `reference/strategies/`, the probe suite
and the method/catalog/hardware-facts references are read by agents as rules.
A measured number copied into them is a number from one machine and one
toolchain, quoted as if it held everywhere; a toolchain version pinned in them
goes stale on the next upgrade. Numbers come from running a probe on the
target (`tools/run_probe.py`), never from these files.

This lint fails on:

  * a jax / jaxlib / libtpu version (`jax 0.11.0`, `libtpu 0.0.47`, ...)
  * a past job id (`j-0123abcd...`)
  * `[measured: ...]` / `[verified: ...]` evidence tags
  * `cdk` job tooling (`cdk job`, `tpu-fanout`, `sync-outputs`)
  * drift between `reference/probe_catalog.md` and the probe registry
  * probe names cited in docs/agents that are not registered
  * drift between `reference/strategies/INDEX.md` and `STRAT-*.md` files
  * Section 8 drift across plan-kernel, kernel_design_method, and worker

Exit codes: 0 clean, 1 at least one violation.
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBES_DIR = ROOT / "probes"
REFERENCES_DIR = ROOT / "reference"
STRATEGIES_DIR = REFERENCES_DIR / "strategies"

TARGETS = [
  "reference/design",
  "reference/strategies",
  "reference/tpu_hardware_facts.md",
  "reference/kernel_design_method.md",
  "reference/probe_catalog.md",
  "reference/pallas_code_style.md",
  "probes",
]

RULES = [
  (
    "toolchain version pin",
    re.compile(r"\b(?:jax|jaxlib|libtpu)[ =/@-]+v?\d+\.\d+(?:\.\d+)*", re.I),
  ),
  ("past job id", re.compile(r"\bj-[0-9a-f]{8}\b")),
  ("evidence tag", re.compile(r"\[(?:measured|verified):", re.I)),
  ("cdk tooling", re.compile(r"\bcdk\b|tpu-fanout|sync-outputs")),
]

# A catalog row: | `probe_name` [**(destructive)**] | question | informs |
_CATALOG_ROW = re.compile(
  r"^\| `([a-z0-9_]+)`( \*\*\(destructive\)\*\*)? \|", re.MULTILINE
)

_CITED_PROBE_PATTERNS = [
  re.compile(r"\bprobes? `([a-z0-9_]+)`"),
  re.compile(r"^verify: probe ([a-z0-9_]+)", re.MULTILINE),
  re.compile(r"--(?:pick|refresh) ([a-z0-9_]+)"),
]


def _files() -> list[Path]:
  found = []
  for target in TARGETS:
    path = ROOT / target
    if path.is_file():
      found.append(path)
    elif path.is_dir():
      found += sorted(
        p for p in path.rglob("*") if p.suffix in (".md", ".py") and p.is_file()
      )
  return found


def _registry() -> list:
  probes_str = str(PROBES_DIR)
  added = probes_str not in sys.path
  if added:
    sys.path.insert(0, probes_str)
  try:
    import harness
    import run_probes

    with contextlib.redirect_stdout(io.StringIO()):
      run_probes._import_all_check_modules()
    return list(harness.registered_probes())
  finally:
    if added and probes_str in sys.path:
      sys.path.remove(probes_str)


def check_targets() -> list[str]:
  violations = []
  for target in TARGETS:
    path = ROOT / target
    if not path.exists():
      violations.append(f"missing target: {target}")
  files = _files()
  if len(files) <= 50:
    violations.append(f"expected >50 knowledge files, found {len(files)}")
  return violations


def check_pins_and_tags() -> list[str]:
  violations = []
  for path in _files():
    if path.resolve() == Path(__file__).resolve():
      continue
    text = path.read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), 1):
      for label, pattern in RULES:
        if pattern.search(line):
          rel = path.relative_to(ROOT)
          violations.append(f"{rel}:{number}: {label}: {line.strip()[:120]}")
  return violations


def check_probe_catalog() -> list[str]:
  catalog = (REFERENCES_DIR / "probe_catalog.md").read_text(encoding="utf-8")
  rows = {m.group(1): bool(m.group(2)) for m in _CATALOG_ROW.finditer(catalog)}
  probes = {p.name: p.destructive for p in _registry()}
  violations = []
  missing = sorted(set(probes) - set(rows))
  extra = sorted(set(rows) - set(probes))
  wrong_flag = sorted(n for n in probes if n in rows and probes[n] != rows[n])
  if missing:
    violations.append(
      f"reference/probe_catalog.md: missing registered probes: {missing}"
    )
  if extra:
    violations.append(
      f"reference/probe_catalog.md: catalog rows naming no probe: {extra}"
    )
  if wrong_flag:
    violations.append(
      f"reference/probe_catalog.md: destructive flag mismatch: {wrong_flag}"
    )
  return violations


def check_cited_probes() -> list[str]:
  names = {p.name for p in _registry()}
  doc_files = [p for p in _files() if p.suffix == ".md"]
  doc_files += sorted((ROOT / "agents").glob("*.md"))
  doc_files += sorted((ROOT / "skill").rglob("*.md"))
  violations = []
  seen = set()
  for path in doc_files:
    if path in seen:
      continue
    seen.add(path)
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(ROOT)
    for pattern in _CITED_PROBE_PATTERNS:
      for match in pattern.finditer(text):
        probe_name = match.group(1)
        if probe_name not in names:
          violations.append(f"{rel}: unknown cited probe: {probe_name}")
  return violations


def check_strategy_index() -> list[str]:
  pages = sorted(p.name for p in STRATEGIES_DIR.glob("STRAT-*.md"))
  index_text = (STRATEGIES_DIR / "INDEX.md").read_text(encoding="utf-8")
  violations = []
  if len(pages) != 28:
    violations.append(
      f"reference/strategies: expected 28 STRAT-*.md files, found {len(pages)}"
    )
  for name in pages:
    if f"]({name})" not in index_text:
      violations.append(
        f"reference/strategies/INDEX.md: missing link to {name}"
      )
  linked = sorted(set(re.findall(r"\]\((STRAT-[^)]+\.md)\)", index_text)))
  for name in linked:
    if name not in pages:
      violations.append(f"reference/strategies/INDEX.md: broken link to {name}")
  return violations


def check_section_8_consistency() -> list[str]:
  places = {
    "agents/maxkernel-plan-kernel.md": ROOT
    / "agents"
    / "maxkernel-plan-kernel.md",
    "reference/kernel_design_method.md": REFERENCES_DIR
    / "kernel_design_method.md",
    "agents/maxkernel-worker.md": ROOT / "agents" / "maxkernel-worker.md",
  }
  violations = []
  for label, path in places.items():
    text = " ".join(path.read_text(encoding="utf-8").split())
    if "strategy rules consulted" not in text.lower():
      violations.append(
        f"{label}: missing 'strategy rules consulted' in Section 8 definition"
      )
  worker_text = " ".join(
    (ROOT / "agents" / "maxkernel-worker.md")
    .read_text(encoding="utf-8")
    .split()
  )
  if "all six required parts" not in worker_text:
    violations.append(
      "agents/maxkernel-worker.md: missing 'all six required parts' check"
    )
  return violations


def main() -> int:
  violations = []
  for check in (
    check_targets,
    check_pins_and_tags,
    check_probe_catalog,
    check_cited_probes,
    check_strategy_index,
    check_section_8_consistency,
  ):
    violations.extend(check())
  for violation in violations:
    print(violation)
  if violations:
    print(f"\n{len(violations)} violation(s).")
    return 1
  print(f"lint_knowledge: {len(_files())} files clean.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
