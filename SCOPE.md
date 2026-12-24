Follow this file. Do not add features, files or dependencies not listed here without asking me.
Project: open-source Python package for ML fairness auditing, published on PyPI as fairness-report (import fairness_report).
Niche: one function call returns a plain-language fairness report with confidence intervals and small-sample warnings, for students and beginners.
Signature: audit(y_true, y_pred, sensitive, *, n_boot=1000, confidence=0.95, random_state=None) -> Report
Report has .to_markdown(), .to_text(), .metrics (dict).
Scope: binary classifiers on tabular data; hard 0/1 predictions only (no scores); ONE sensitive attribute only.
Metrics (5): selection rate gap, disparate impact ratio, TPR gap, FPR gap, precision gap.
Must-have: the 5 metrics, bootstrap confidence intervals, small-sample warnings, text/markdown report, tests comparing against Fairlearn, README, 1 example notebook on a public dataset, installable from GitHub and verified with a clean wheel install.
Stretch only if everything else is done: drift checks.
NOT in scope: dashboard, web app, CLI, plots, multiclass, regression, intersectional groups, any extra feature, PyPI/TestPyPI publishing.
