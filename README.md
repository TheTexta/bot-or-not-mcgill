# bot-or-not-mcgill

Account-level bot detection for the McGill Bot or Not challenge, with separate
English and French models.

## Capabilities

- Train and select among five scikit-learn model tracks using competition utility.
- Optimize on labeled official shards and report labeled practice evaluation.
- Evaluate saved bundles and generate `team.detections.en.txt` / `.fr.txt` files.
- Run single-language or bilingual workflows with timestamped reports, or control
  them through a localhost GUI with live and mock runners.

## Quick start

Use Python **3.11**, the lockfile and CI baseline (`pyproject.toml` allows 3.11+).
Dependencies are NumPy, SciPy, scikit-learn and joblib; the lockfile also includes
pytest. These are local CPU workflows: no GPU, service credentials or environment
file is required. Run commands from the repository root.

macOS/Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m bot_or_not.gui serve --runner mock --host 127.0.0.1 --port 8000 --workspace .
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.lock
.\.venv\Scripts\python -m bot_or_not.gui serve --runner mock --host 127.0.0.1 --port 8000 --workspace .
```

Open <http://127.0.0.1:8000>; stop with Ctrl+C. Mock mode produces demonstration
artifacts, **not trained models**. Keep this local control panel on loopback.
Live execution is the default if `--runner mock` is omitted and requires explicit
confirmation in the GUI.

For real competition training, the checked-in official and practice data support:

```bash
.venv/bin/python -m bot_or_not.compete optimize --lang both --data-root data --run-dir runs
```

This runs model selection for both languages and writes bundles/reports under
`runs/`; it is compute-intensive, not a setup check. See the
[workflow guide](docs/workflows.md) for final scoring and optional auxiliary data.

## Design

- `bot_or_not/data.py` validates account/post joins and keeps official, practice
  and auxiliary sources distinct; see the [data guide](data/README.md).
- Text and behavioral features feed classical model tracks; each language keeps
  its own saved model and threshold, not a joint multilingual model.
- `compete` orchestrates existing train/evaluate/predict logic; bilingual jobs
  run English then French and aggregate their artifacts.
- The stdlib GUI wraps the same CLI rather than implementing another model path.

## Documentation

- [Workflows](docs/workflows.md): optimize, practice, train, evaluate, submissions.
- [Model design and evaluation](docs/model-design.md): features, validation, caveats.
- [Local development](docs/development.md): live GUI, Windows helper, tests, lockfile.
- [Data layout and schema](data/README.md): shipped inputs and source-specific guides.
- Background: [competition outline](docs/Bot%20or%20Not%20Competition%20Outline.pdf),
  [research report](docs/Bot%20Text%20Detection%20Research%20Report.md), and
  [broader task plan](docs/Implementation-ready%20task%20plan%20for%20a%20complete%20%E2%80%9Cbot-or-not%E2%80%9D%20programme.md).
  The research and plan describe possibilities beyond the implemented system.
