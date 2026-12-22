# AI-use disclosure

## Tool
Claude (Anthropic), used as a coding assistant (Claude Code in VS Code) throughout the project.

## What the AI assistant did
- **Code:** drafted the project structure and the Python code in `src/`, `experiments/`, `app/` and
  `report/build_report.py`. This covers data loading, the preprocessing pipeline, the NumPy KNN and its
  verification, the experiments E1–E5, the final evaluation script and the Streamlit app.
- **Execution:** ran the scripts in the project environment and reported their outputs. Every number and
  figure comes from those script outputs under `reports/`; none was typed by hand.
- **Writing:** drafted the README, data dictionary, experiment log, the student's personal defense-preparation
  notes (in Arabic, not part of the submission) and the technical report. The report is generated from the saved tables by `report/build_report.py`.
- **Debugging:** found and fixed problems as they came up, all logged in `EXPERIMENT_LOG.md`. Examples: KNN
  neighbour differences traced to distance ties, a crash on missing `SeniorCitizen` values in E5, and
  deprecated scikit-learn parameters.

## What the student decided and checked
- Confirmed the problem framing, the intended user and the 5:1 error-cost assumption, and asked for the
  cost-sensitivity analysis (FN cost 3 / 5 / 10).
- Chose the KNN-from-scratch option, asked for the `--quick` hand example for the defense, and asked to use
  sklearn KNN inside the experiments once the two implementations were shown to agree.
- Chose the final model (logistic regression, alpha = 10) from the candidates and the robustness results.
- Ran and tested the Streamlit app, took the screenshots used in the report, and reported issues to fix
  (e.g. overlapping labels in the calibration figure).
- Reviewed, ran and can explain every part of the code, the experiments and the report, including tracing a
  KNN prediction by hand and changing parameters (K, max_depth, threshold, features, scaling) live.

## Limits of the assistance
The AI assistant did not choose the final model or the cost assumption, and it did not write the contribution
statement. `CONTRIBUTIONS.md` contains only what the team members stated themselves. AI suggestions that
turned out to be wrong are recorded in `EXPERIMENT_LOG.md` together with the correction. Examples: an
early claim about EDA results made before the output was seen, and an automatic model pick in the first E4
version.
