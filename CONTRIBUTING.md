# Contributing

Bug reports and pull requests are welcome. For anything larger than a small
fix, open an issue first so we can agree on the approach.

## Reporting a bug

Open an issue with the bug report form. Include the mvport, Python and NumPy
versions, and a minimal snippet that reproduces the problem.

Security problems should not go in public issues. See [SECURITY.md](https://github.com/condereis/mean-variance-portfolio/blob/master/SECURITY.md).

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) for environments and
dependencies.

```console
$ git clone https://github.com/condereis/mean-variance-portfolio
$ cd mean-variance-portfolio
$ uv sync
$ uvx pre-commit install
```

`uv sync` creates `.venv` with the package in editable mode and the
development tools. `pre-commit install` runs ruff and the file checks on
every commit.

## Everyday commands

| Command | What it does |
|---|---|
| `make test` | Runs the test suite with coverage. The build fails below 100%. |
| `make lint` | Runs the pre-commit hooks and mypy in strict mode. |
| `make docs` | Builds the documentation into `docs/_build/html`. |
| `make build` | Builds the sdist and wheel into `dist/`. |

The test suite also runs every example in `README.md` and `docs/`, so keep
their outputs exact. Warnings fail the tests on purpose.

To test against another Python version:

```console
$ uv run --python 3.10 pytest
```

## Pull requests

- Branch from `master` and keep each pull request to one change.
- Add or update tests for any behavior change.
- Add an entry under `Unreleased` in [CHANGELOG.md](https://github.com/condereis/mean-variance-portfolio/blob/master/CHANGELOG.md) when users
  would notice the change.
- CI must pass: lint, type check, tests on Linux, macOS and Windows for
  Python 3.10 to 3.14, and the package build.
