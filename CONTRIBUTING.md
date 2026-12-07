# Contributing

## Development setup

```bash
git clone https://github.com/personalrobotics/ssgrasping
cd ssgrasping
uv sync
```

`uv sync` installs the development group: ssrobot with its MuJoCo and planning
integrations, and the Geodude and ADA robot packages at the commits ssrobot's
reference-robot gate pins. They are test fixtures, never runtime dependencies.

## Checks

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
uv run python scripts/check_boundary.py
uv run python scripts/check_public_api.py --typecheck
```

CI also builds the sdist and wheel once, checks the wheel's long description as PyPI
will show it, and runs the boundary check and the README's box example from the built
files in clean environments:

```bash
uv build --out-dir dist
uv run --no-project --with "readme-renderer[md]==44.0" python scripts/release/check_readme.py dist
```

## Pull requests

- Branch from `main`, and open a PR with a clear summary and test plan.
- CI must pass. Review is by [@siddhss5](https://github.com/siddhss5), enforced through
  CODEOWNERS.

## Releasing

Releases are tag-driven (`.github/workflows/release.yml`):

- A `vX.Y.ZrcN` tag verifies, publishes to TestPyPI, and installs the release back from
  there.
- A `vX.Y.Z` tag verifies, publishes to PyPI, installs the release back from there, then
  creates the GitHub Release with the files, their checksums (`SHA256SUMS`), and the
  release report.
- A manual run verifies only, and publishes a pre-release to TestPyPI only when asked.

To release, in a pull request:

1. Set the version in `pyproject.toml`, and the tag its PyPI description links to (`v`
   plus the version, in the `fancy-pypi-readme` substitutions).
2. Relock (`uv lock`).
3. Name CHANGELOG.md's `## Unreleased` for the version, keeping its
   `### Known limitations`: `## X.Y.Z — Unreleased` for a release candidate, whose
   report reads that section, and `## X.Y.Z — YYYY-MM-DD` for a release.

After it merges, tag that commit on `main` with an annotated tag
(`git tag -a vX.Y.Z[rcN]`) and push the tag. Each publish job waits in its protected
environment (`testpypi` or `pypi`) until a maintainer approves it.

Verification is CI itself (`ci.yml`) on the tagged commit. It builds the sdist and the
wheel once, and every check that installs ssgrasping installs that wheel. The sdist is
then installed and checked, and `ssgrasping` and `ssgrasping[sstsr]` are resolved from
released wheels for every supported Python. The publish jobs upload those verified
bytes, never a rebuild, with Trusted Publishing: no stored token.

## Package manager

Use [uv](https://docs.astral.sh/uv/) only. The lockfile is committed and CI uses it as
is (`uv sync --locked`).

## License

By contributing, you agree that your contributions are licensed under the MIT License
(see [LICENSE](LICENSE)).
