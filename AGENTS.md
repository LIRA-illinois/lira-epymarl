# Agent environment notes

Activate the repository virtual environment before running Python commands:

```bash
source .venv/bin/activate
```

The activation applies only to the current shell. For a fresh shell or a command
runner that does not preserve shell state, use the interpreter and tools from
`.venv/bin` (for example, `.venv/bin/python` and `.venv/bin/pytest`).

## Experiment outcome analysis

- Call these documents experiment analysis reports and name them
  `<experiment_run_id>_analysis_report.md`, for example
  `exp_56_26-12-11_13-11-08_analysis_report.md`.
- State the scope and evaluation coverage near the top, then give broad
  takeaways immediately afterward. Follow with detailed results and caveats.
- Support each substantive inference with sufficient plots. Show relevant
  settings, seeds, contexts, and variability so aggregate results do not hide
  important differences. Embed plots with relative links and link the actual
  plot files and underlying data used.
- Identify data sources and disclose relevant omissions, sampling limits, and
  uncertainties; do not imply that unexamined data supports a conclusion.
