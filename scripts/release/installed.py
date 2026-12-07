"""After publication: ssgrasping installed from the index passes its boundary check and runs
the README example.

Usage: python scripts/release/installed.py RELEASE_REPORT_JSON PUBLISHED_JSON RUN_DIR

RUN_DIR holds the checks the release workflow ran in fresh environments that installed
ssgrasping from the index: ``boundary.json`` (the base install), ``boundary-sstsr.json``
(with the ``sstsr`` extra), and ``readme-example/readme-example.json``
(scripts/release/readme_example.py, with ``ssrobot[mujoco,planning]`` from PyPI). Checks
that the index's files are the report's (PUBLISHED_JSON, from scripts/release/published.py),
that each check passed with the released version installed, and adds the results to the
release report. Standard library only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


def main(report_path: str, published_path: str, run_dir: str) -> None:
    report = json.loads(Path(report_path).read_text())
    published = json.loads(Path(published_path).read_text())
    if published["version"] != report["version"] or published["files"] != report["artifacts"]:
        raise SystemExit(
            f"the index's files {published} are not the report's {report['artifacts']}"
        )
    run = Path(run_dir)
    boundaries = {name: _load(run / f"{name}.json") for name in ("boundary", "boundary-sstsr")}
    for name, boundary in boundaries.items():
        if boundary["failures"] or boundary["from_checkout"]:
            raise SystemExit(f"{name} from the index failed: {boundary['failures']}")
    example = _load(run / "readme-example" / "readme-example.json")
    installed = example["distributions"].get("ssgrasping")
    if installed != report["version"]:
        raise SystemExit(f"the README example ran ssgrasping {installed}, not {report['version']}")
    if not example["matches_readme"]:
        raise SystemExit("the README example from the index did not print what README.md states")
    report["installed_from_index"] = {
        "index": os.environ.get("INDEX", report["index"]),
        "version": installed,
        "boundary": boundaries["boundary"],
        "boundary_sstsr": boundaries["boundary-sstsr"],
        "readme_example": example,
        "index_files": published["files"],
    }
    Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["installed_from_index"], indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
