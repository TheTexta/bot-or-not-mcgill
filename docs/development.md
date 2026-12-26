# Local development

Use Python 3.11 and install `requirements.lock` as shown in the
[quick start](../README.md#quick-start). The project declares Python 3.11+,
but the lockfile and CI use 3.11; older Python versions are out of scope.
Commands below run from the repository root. On Windows replace
`.venv/bin/python` with `.\.venv\Scripts\python`.

## Localhost GUI

The root quick start selects `--runner mock` for UI work without executing
training, evaluation or prediction. Mock jobs generate demonstration artifacts
in a temporary directory, not usable model bundles.

To execute real workflows intentionally:

```bash
.venv/bin/python -m bot_or_not.gui serve \
  --runner live --host 127.0.0.1 --port 8000 --workspace .
```

Open <http://127.0.0.1:8000>. The stdlib GUI exposes Train, Optimize, Practice
and Final sections, previews the exact CLI command, streams logs and offers
downloads of artifacts reported by the submitted job. Live is the default
runner, and submission requires the explicit **Confirm this expensive local
run** checkbox. One live job is allowed at a time; job status is kept in memory.
Stop the server with Ctrl+C.

Keep the server on loopback: it is a local command runner, not an authenticated
public service. `--workspace` supplies the relative-path base and CLI working
directory; it is not a filesystem sandbox. Load only trusted model bundles.

### GUI modules

- `gui.py` owns the HTTP routes, server setup, and CLI entry point.
- `gui_workflows.py` validates forms and builds CLI arguments.
- `gui_jobs.py` manages job state, artifacts, and the live and mock runners.
- `gui_page.py` renders the packaged `gui_page.html` template with escaped values.

## Windows batch helper

After creating the Windows virtual environment, the
[`run_windows_workflows.bat`](../run_windows_workflows.bat) helper wraps the
same CLIs:

```powershell
.\run_windows_workflows.bat help
```

Even `help` checks the virtual environment and creates `models\` and `runs\`
if needed. Other actions can execute real model work, for example:

```powershell
.\run_windows_workflows.bat optimize-both
.\run_windows_workflows.bat final-both my-team
```

Before final scoring, set `EN_FINAL_MODEL` and `FR_FINAL_MODEL` near the top of
the batch file to the selected optimize-run bundles. Their initial values point
to `models\english-best.joblib` and `models\french-best.joblib`, not automatically
to the newest optimize run. Default final inputs are the root datasets
`dataset.posts&users.7.json` and `dataset.posts&users.8.json`.

Training/evaluation actions use the checked-in practice paths, models go to
`models\`, and orchestration artifacts go to `runs\`. `train-en-aux`,
`practice-en-aux` and `train-both` require [normalized PAN data](../data/self_collected/english/pan19-en/README.md).
`train-both` trains English with auxiliary data, then French; `optimize-both`
uses the official-first path without a PAN sweep. See the
[workflow guide](workflows.md) for the underlying flags.

## Testing

```bash
.venv/bin/python -m pytest
```

With `BOT_OR_NOT_ENABLE_LIVE_SMOKE` unset, the suite uses mocked CLI/GUI
workflows and skips real end-to-end model runs. CI installs the lockfile and runs
this non-live suite on Python 3.11. It is not evidence of a completed live
competition evaluation.

The following **opt-in** smoke command performs real training, prediction and
evaluation on the shipped English practice dataset; do not use it as a routine
documentation or setup check:

```bash
BOT_OR_NOT_ENABLE_LIVE_SMOKE=1 .venv/bin/python -m pytest tests/test_live_smoke.py
```

No Markdown formatter or documentation-check command is configured in the
project manifest.

## Maintaining the lockfile

`pyproject.toml` is the dependency source of truth. For dependency maintenance
only, install pip-tools and regenerate `requirements.lock` with the `dev` extra
under Python 3.11:

```bash
python3.11 -m pip install "pip-tools>=7.5,<8"
python3.11 -m piptools compile pyproject.toml --extra dev --strip-extras --output-file requirements.lock
```

Normal users should install the checked-in lockfile rather than regenerate it.
