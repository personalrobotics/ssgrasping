"""Check ssgrasping's documented public API against the package, and type-check its
documented caller.

The README's *Stability before 1.0* table classifies every public name: each name
``ssgrasping`` exports (its ``__all__``) must be in exactly one class, and the table
may name nothing else. The ``ssgrasping.sstsr`` adapter's names are checked too when
the ``sstsr`` extra is installed. With ``--typecheck``, the README's *Grasping a box*
example is checked with ``mypy --strict`` against the installed package: a caller's
types resolve through the wheel's ``py.typed``, and the example's template source
satisfies ``TemplateSource``. With ``--installed``, ssgrasping must come from an
installed wheel, not this checkout.

    python scripts/check_public_api.py [--installed] [--typecheck] [--report PATH]
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = "## Stability before 1.0"
EXAMPLE = "## Grasping a box"
CLASSES = ("Supported", "Provisional")
# Third-party modules the example imports that ship no type information.
UNTYPED = ("sscbirrt",)


def section(readme: str, heading: str) -> str:
    start = readme.index(heading + "\n")
    end = readme.find("\n## ", start + len(heading))
    return readme[start : end if end != -1 else None]


def documented(readme: str) -> dict[str, list[str]]:
    """Each class's names, from the backticked identifiers in its row's Names cell."""
    rows: dict[str, list[str]] = {}
    for line in section(readme, TABLE).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and (m := re.fullmatch(r"\*\*(\w+)\*\*", cells[0])):
            rows[m.group(1)] = re.findall(r"`([A-Za-z_][\w.]*)`", cells[1])
    if sorted(rows) != sorted(CLASSES):
        raise SystemExit(f"{TABLE}: expected rows {CLASSES}, found {sorted(rows)}")
    return rows


def example(readme: str) -> str:
    m = re.search(r"^```python\n(.*?)^```$", section(readme, EXAMPLE), re.S | re.M)
    if m is None:
        raise SystemExit(f"{EXAMPLE}: no Python block")
    return m.group(1)


def typecheck(source: str) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "example.py"
        script.write_text(source)
        config = Path(tmp) / "mypy.ini"
        config.write_text(
            "[mypy]\nstrict = True\n"
            + "".join(f"\n[mypy-{m}.*]\nignore_missing_imports = True\n" for m in UNTYPED)
        )
        run = subprocess.run(
            [sys.executable, "-m", "mypy", "--config-file", str(config), str(script)],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
    output = (run.stdout + run.stderr).strip()
    return {"ok": run.returncode == 0, "untyped": list(UNTYPED), "output": output}


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--installed", action="store_true", help="require an installed wheel")
    parser.add_argument("--typecheck", action="store_true", help="mypy --strict the example")
    parser.add_argument("--report", type=Path, help="write the findings as JSON")
    args = parser.parse_args()

    readme = (ROOT / "README.md").read_text()
    rows = documented(readme)
    names = [n for c in CLASSES for n in rows[c]]
    # The adapter's names are written relative to the package: `sstsr.profile`.
    adapter = sorted(n.removeprefix("sstsr.") for n in names if n.startswith("sstsr."))
    top = [n for n in names if "." not in n]

    ssgrasping = importlib.import_module("ssgrasping")
    origin = Path(ssgrasping.__file__ or "").resolve()
    problems: list[str] = []
    if args.installed and origin.is_relative_to(ROOT / "src"):  # a venv may sit in ROOT
        problems.append(f"ssgrasping imported from the checkout ({origin}), not a wheel")
    exported = sorted(ssgrasping.__all__)
    duplicated = sorted({n for n in top if top.count(n) > 1})
    if other := sorted(n for n in names if "." in n and not n.startswith("sstsr.")):
        problems.append(f"not a public name: {other}")
    if duplicated:
        problems.append(f"in more than one place in the table: {duplicated}")
    if missing := sorted(set(exported) - set(top)):
        problems.append(f"exported but not classified: {missing}")
    if extra := sorted(set(top) - set(exported)):
        problems.append(f"classified but not exported: {extra}")

    try:
        sstsr = importlib.import_module("ssgrasping.sstsr")
    except ImportError:
        adapter_report: dict[str, object] = {"available": False}
    else:
        documented_adapter = adapter
        adapter_report = {"available": True, "exported": sorted(sstsr.__all__)}
        if documented_adapter != sorted(sstsr.__all__):
            problems.append(
                f"ssgrasping.sstsr exports {sorted(sstsr.__all__)}, "
                f"the table names {documented_adapter}"
            )

    report: dict[str, object] = {
        "ssgrasping": str(origin),
        "classes": {c: rows[c] for c in CLASSES},
        "exported": exported,
        "sstsr": adapter_report,
    }
    if args.typecheck:
        checked = typecheck(example(readme))
        report["typecheck"] = checked
        if not checked["ok"]:
            problems.append(f"the README example fails mypy --strict:\n{checked['output']}")
    report["problems"] = problems

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    for p in problems:
        print(p, file=sys.stderr)
    if not problems:
        print(f"{len(exported)} names classified; adapter {adapter_report}")
        if args.typecheck:
            print("README example passes mypy --strict")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
