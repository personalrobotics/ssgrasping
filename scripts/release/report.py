"""The release report: what a release run verified, and exactly what it will upload (#62).

Usage: python scripts/release/report.py ARTIFACTS_DIR OUT_JSON

ARTIFACTS_DIR holds the run's artifacts, one directory each (as actions/download-artifact
writes them). Reads VERSION, TAG, and INDEX (the guard's decision) and GitHub's run
variables from the environment. Refuses unless every check that installed ssgrasping
installed the wheel or sdist that will be uploaded, and each check reported and passed.
The report names the source commit, the artifacts and their hashes, the declared
dependencies and the versions each check installed, the boundary reports, the public API
checks, the README example's output, ADA's grasp-and-lift evidence from the tests, the
resolution on each supported Python, and the known limitations from CHANGELOG.md.
Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INDEX_URLS = {
    "testpypi": "https://test.pypi.org/project/ssgrasping/",
    "pypi": "https://pypi.org/project/ssgrasping/",
}


def _load(path: Path) -> Any:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


def _same(where: str, got: object, expected: dict[str, str]) -> None:
    if got != expected:
        raise SystemExit(f"{where} checked {got}, not {expected}")


def _boundary(where: str, report: dict[str, Any]) -> dict[str, Any]:
    if report["failures"] or report["from_checkout"]:
        raise SystemExit(f"{where}: the boundary check failed: {report['failures']}")
    return report


def _example(where: str, report: dict[str, Any]) -> dict[str, Any]:
    if not report["matches_readme"]:
        raise SystemExit(f"{where}: the README example did not print what README.md states")
    return report


def _api(where: str, report: dict[str, Any]) -> dict[str, Any]:
    typecheck = report.get("typecheck", {})
    if report["problems"] or not typecheck.get("ok"):
        raise SystemExit(f"{where}: the public API check failed: {report['problems']}")
    return report


ADA = "test_ada_grasps_and_lifts_under_its_declaration/ada_grasp.json"


def _ada(root: Path) -> dict[str, Any]:
    """The second robot's evidence: ADA's bare-hand grasp and lift, as each Python's run of
    the tests on this commit recorded it (#47). Its ``assumed`` case must succeed."""
    runs: dict[str, Any] = {}
    for evidence in sorted(root.glob("evidence-py*")):
        path = evidence / ADA
        if not path.is_file():
            raise SystemExit(f"{evidence.name} has no {ADA}")
        record = _load(path)
        if record["assumed"]["state"] != "succeeded":
            raise SystemExit(f"{evidence.name}: ADA's assumed grasp {record['assumed']['state']}")
        runs[evidence.name.removeprefix("evidence-py")] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "package": record["package"],
            "cases": {
                case: {
                    "state": record[case]["state"],
                    "stages": [stage["name"] for stage in record[case]["stages"]],
                    "assumed": record[case]["assumed"],
                }
                for case in ("default", "refused", "assumed")
            },
        }
    if not runs:
        raise SystemExit("no test evidence: ADA's grasp and lift did not run")
    # The outcomes must agree across Pythons. The files themselves may not: a criterion's
    # value can differ in its last digits between interpreters' dependency sets, and the
    # hashes keep that visible.
    if len({json.dumps(run["cases"], sort_keys=True) for run in runs.values()}) != 1:
        raise SystemExit("ADA's grasp outcomes differ between Python versions")
    return {"evidence": ADA, "python": runs}


def _limitations(version: str, index: str) -> tuple[str, list[str]]:
    """The changelog section's heading, and the bullets under its "Known limitations".

    A release or release candidate reads its version's section. A run that publishes
    nothing reads ``## Unreleased`` when the version has no section yet.
    """
    base = re.sub(r"(rc|\.dev)\d+$", "", version)
    text = (ROOT / "CHANGELOG.md").read_text()
    section = re.search(rf"^(## {re.escape(base)} — .*?)$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if section is None and index == "none":
        section = re.search(r"^(## Unreleased)$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if section is None:
        raise SystemExit(f"CHANGELOG.md has no section for {base}")
    known = re.search(r"^### Known limitations$(.*?)(?=^#|\Z)", section.group(2), re.M | re.S)
    if known is None:
        raise SystemExit(f"CHANGELOG.md's {section.group(1)!r} names no known limitations")
    items = re.split(r"^- ", known.group(1).strip(), flags=re.M)
    return section.group(1), [" ".join(item.split()) for item in items if item.strip()]


def main(artifacts_dir: str, out: str) -> None:
    root = Path(artifacts_dir)
    version, tag, index = os.environ["VERSION"], os.environ.get("TAG", ""), os.environ["INDEX"]
    sums = dict(
        line.split()[::-1] for line in (root / "dist" / "SHA256SUMS").read_text().splitlines()
    )
    wheel, sdist = f"ssgrasping-{version}-py3-none-any.whl", f"ssgrasping-{version}.tar.gz"
    for name in (wheel, sdist):
        if hashlib.sha256((root / "dist" / name).read_bytes()).hexdigest() != sums.get(name):
            raise SystemExit(f"{name} does not match SHA256SUMS")
    the_wheel = {"wheel": wheel, "sha256": sums[wheel]}
    the_sdist = {"sdist": sdist, "sha256": sums[sdist]}

    installed = root / "installed-wheel"
    _same("the wheel job", _load(installed / "installed-wheel.json"), the_wheel)
    wheel_checks = {
        "boundary": _boundary("the wheel", _load(installed / "boundary.json")),
        "boundary_sstsr": _boundary("the wheel [sstsr]", _load(installed / "boundary-sstsr.json")),
        "public_api": _api("the wheel", _load(installed / "public-api.json")),
        "readme_example": _example(
            "the wheel", _load(installed / "readme-example" / "readme-example.json")
        ),
    }

    checked = root / "sdist-check"
    sdist_check = _load(checked / "sdist.json")
    _same("the sdist check", sdist_check["sdist"], the_sdist)
    sdist_checks = {
        "python": sdist_check["python"],
        "boundary": _boundary("the sdist", _load(checked / "boundary.json")),
        "boundary_sstsr": _boundary("the sdist [sstsr]", _load(checked / "boundary-sstsr.json")),
        "public_api": _api("the sdist", _load(checked / "public-api.json")),
        "readme_example": _example(
            "the sdist", _load(checked / "readme-example" / "readme-example.json")
        ),
    }

    resolution = _load(root / "resolve" / "resolve.json")
    _same("the resolution check", resolution["wheel"], the_wheel)
    readme = _load(root / "readme" / "readme.json")
    if readme["failures"]:
        raise SystemExit(f"the README as PyPI shows it has failures: {readme['failures']}")

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    section, limitations = _limitations(version, index)
    server, repo, run = (
        os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    )
    report = {
        "tag": tag,
        "commit": os.environ.get("GITHUB_SHA", ""),
        "version": version,
        "run": f"{server}/{repo}/actions/runs/{run}" if run else "",
        "artifacts": {name: sums[name] for name in (wheel, sdist)},
        "compatibility": {
            "requires_python": project["requires-python"],
            "dependencies": project["dependencies"],
            "extras": project["optional-dependencies"],
            "resolved": resolution["resolved"],
        },
        "checks": {
            "wheel": {"wheel": the_wheel, **wheel_checks},
            "sdist": {"sdist": the_sdist, **sdist_checks},
            "readme": {"images": len(readme["images"]), "links": len(readme["links"])},
            "ada": _ada(root),
        },
        "known_limitations": limitations,
        "known_limitations_from": section,
        "index": index,
        "index_url": INDEX_URLS[index] + f"{version}/" if index in INDEX_URLS else "",
    }
    Path(out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("tag", "version", "index", "artifacts")}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
