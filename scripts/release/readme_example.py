"""Run the README's "Grasping a box" example with an installed ssgrasping, outside the checkout.

Usage: python3 scripts/release/readme_example.py PYTHON OUT_DIR

PYTHON is the interpreter of an environment that installed ssgrasping and
``ssrobot[mujoco,planning]``, and nothing from this checkout. The section's Python block
is written to OUT_DIR/example.py and run there with ``PYTHON -I``; its output must be
exactly the section's text block. Writes OUT_DIR/readme-example.json: the output, whether
it matched, the interpreter's version, and every distribution installed with it. Exits
non-zero if the example fails or prints anything else. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SECTION = "## Grasping a box"

INVENTORY = """
import json, platform
from importlib.metadata import distributions
print(json.dumps({"python": platform.python_version(),
                  "distributions": {d.metadata["Name"]: d.version for d in distributions()}}))
"""


def _block(section: str, language: str) -> str:
    """The section's first fenced block in ``language``."""
    found = re.search(rf"^```{language}\n(.*?)^```$", section, re.M | re.S)
    if found is None:
        raise SystemExit(f"README.md's {SECTION!r} has no {language} block")
    return found.group(1)


def main(python: str, out_dir: str) -> None:
    python = os.path.abspath(python)  # not resolved: a venv's python is a symlink
    text = (ROOT / "README.md").read_text()
    start = text.index(f"\n{SECTION}\n") + 1
    end = text.find("\n## ", start + len(SECTION))
    section = text[start : end if end >= 0 else None]
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "example.py").write_text(_block(section, "python"))
    expected = _block(section, "text")
    (out / "expected.txt").write_text(expected)

    run = subprocess.run(
        [python, "-I", "example.py"], cwd=out, capture_output=True, text=True, check=False
    )
    (out / "output.txt").write_text(run.stdout)
    print(run.stdout, run.stderr, sep="\n")
    inventory = json.loads(
        subprocess.run(
            [python, "-I", "-c", INVENTORY], capture_output=True, text=True, check=True
        ).stdout
    )
    result = {
        "section": SECTION,
        "exit": run.returncode,
        "matches_readme": run.returncode == 0 and run.stdout == expected,
        "output": run.stdout.splitlines(),
        "python": inventory["python"],
        "distributions": dict(sorted(inventory["distributions"].items())),
    }
    (out / "readme-example.json").write_text(json.dumps(result, indent=2) + "\n")
    if run.returncode:
        raise SystemExit(f"the README example exited {run.returncode}")
    if not result["matches_readme"]:
        raise SystemExit("the README example's output is not the one README.md states")
    print(f"OK: the README example printed what README.md states ({len(result['output'])} lines)")


if __name__ == "__main__":
    main(*sys.argv[1:])
