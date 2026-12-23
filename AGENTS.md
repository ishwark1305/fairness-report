PROJECT
Open-source Python package "fairness-report" (import name: fairness_report), to be published on PyPI. Goal: one function call, audit(y_true, y_pred, sensitive, *, n_boot=1000, confidence=0.95, random_state=None) -> Report, returns a plain-language fairness report with bootstrap confidence intervals and small-sample warnings, aimed at students and beginners. Binary classifiers on tabular data only, hard 0/1 predictions only, ONE sensitive attribute only. SCOPE.md is the source of truth. Do not add features, files or dependencies not listed there without asking me.

FIVE METRICS (all in src/fairness_report/_metrics.py)
selection rate gap, disparate impact ratio (min rate / max rate, nan if nobody selected), TPR gap, FPR gap, precision gap. Gap = max minus min across groups. A rate whose denominator is 0 is float("nan"); _gap ignores nan values and returns nan if fewer than 2 remain. compute_metrics() returns {"summary": {...five numbers...}, "by_group": {...per-group rates...}} and does no validation itself; audit() will call validate_inputs (src/fairness_report/_validation.py) once at the top.

CURRENT STATE
Done: project setup, input validation, all five metrics, compute_metrics, and a test comparing all five numbers against Fairlearn (passes). Repo is on GitHub (public), branch main, remote origin. Windows machine, Python 3.14 venv in .venv.
Remaining plan: Day 3 bootstrap confidence intervals and small-sample warnings; Day 4 plain-language report and more tests; Day 5 README and one example notebook on a public dataset; Day 6 packaging and PyPI publishing; Day 7 demo video and polish. Stretch only if all done: drift checks.

WORKING RULES
- Do ONLY the task I give you in each prompt, one step at a time. Stop when it is done.
- No new dependencies, no extra features, no CLI, plots or dashboards.
- Never change expected values or tolerances in a test just to make it pass. If a test fails, show me the exact numbers and stop, unless I told you the expected value was wrong.
- Write simple-language comments in code (I am a student and must be able to explain every line).
- Show me full command output. If a command fails, show the exact error and stop.
- Never use --force with git.
