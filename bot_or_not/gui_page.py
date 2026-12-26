"""Local dashboard presentation; no workflow parsing, jobs, or HTTP state."""
from __future__ import annotations

import html
import re
from importlib.resources import files
from pathlib import Path
from typing import Iterable


def render_page(
    *, workspace: Path, runner_name: str, train_model_types: Iterable[str],
) -> str:
    values = {
        "WORKSPACE": html.escape(str(workspace)),
        "RUNNER_NAME": html.escape(runner_name),
        "TRAIN_MODEL_OPTIONS": "\n".join(
            f'<option value="{html.escape(model_type)}">{html.escape(model_type)}</option>'
            for model_type in train_model_types
        ),
    }
    template = files("bot_or_not").joinpath("gui_page.html").read_text(encoding="utf-8")
    # One substitution pass: inserted user strings are never template syntax.
    return re.sub(
        r"@@(WORKSPACE|RUNNER_NAME|TRAIN_MODEL_OPTIONS)@@",
        lambda match: values[match.group(1)], template,
    )
