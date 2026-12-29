import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
SETTING = "XLA_PYTHON_CLIENT_PREALLOCATE"


def _main_preallocation_setting(value):
    env = os.environ.copy()
    if value is None:
        env.pop(SETTING, None)
    else:
        env[SETTING] = value

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import os; import src.main; print(os.environ[{SETTING!r}])",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def test_main_disables_jax_preallocation_by_default_and_preserves_override():
    assert _main_preallocation_setting(None) == "false"
    assert _main_preallocation_setting("true") == "true"
