# fairness-report

[![tests](https://github.com/ishwark1305/fairness-report/actions/workflows/tests.yml/badge.svg)](https://github.com/ishwark1305/fairness-report/actions/workflows/tests.yml)

A one-call fairness check for binary classifiers that reports how big the gaps between groups are and how much to trust each number. It gives students and beginners metric estimates, ranges, and small-sample warnings in one report.

Status: early release (version 0.1.0). Requires Python 3.11 or newer; tested in CI on Python 3.11, 3.12, 3.13 and 3.14.

## Install

This package is not published on PyPI; install it from GitHub.

```bash
pip install git+https://github.com/ishwark1305/fairness-report.git
```

For development:

```bash
pip install -e ".[dev]"
```

## Quick start

```python
import numpy as np
from fairness_report import audit

rng = np.random.default_rng(0)
group = rng.choice(["a", "b"], size=500, p=[0.8, 0.2])
y_true = rng.integers(0, 2, size=500)
accuracy = np.where(group == "a", 0.85, 0.65)
y_pred = np.where(rng.random(500) < accuracy, y_true, 1 - y_true)

report = audit(y_true, y_pred, group, random_state=0)
print(report)
```

Output (excerpt):

```text
Fairness report

Audited 500 rows across 2 groups (a, b). Ranges are 95% confidence intervals from 1,000 bootstrap resamples.

Reliability warnings
- No small-sample warnings.

Selection rate (how often the model says "yes")
- Group 'a': 49% (plausible range 44% to 54%)
- Group 'b': 46% (plausible range 38% to 55%)
- Gap between groups: 3 percentage points (plausible range 0 to 13). Highest: 'a', lowest: 'b'.
- Disparate impact ratio: 0.94 (plausible range 0.75 to 1.00).

True positive rate (of people who truly were positive, how many did the model catch?)
- Group 'a': 87% (plausible range 82% to 92%)
- Group 'b': 67% (plausible range 54% to 79%)
- Gap between groups: 20 percentage points (plausible range 7 to 33). Highest: 'a', lowest: 'b'.
...
```

Using the same `random_state` makes the bootstrap ranges reproducible.

## Worked example

The full [notebook](https://github.com/ishwark1305/fairness-report/blob/main/examples/ilpd_fairness_audit.ipynb) trains a simple model on the Indian Liver Patient Dataset (583 patient records from north-east Andhra Pradesh, India; CC BY 4.0), audits its predictions by gender, and walks through reading the report. This is a teaching demo, not a clinical tool.

Dataset credit: Ramana, B. & Venkateswarlu, N. (2022). ILPD (Indian Liver Patient Dataset) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5D02C

## What it measures

- **Selection rate:** how often the model predicts yes in each group, along with the selection rate gap and disparate impact ratio.
- **True positive rate gap:** the difference in how often the model catches true positive cases across groups.
- **False positive rate gap:** the difference in how often the model wrongly flags true negative cases across groups.
- **Precision gap:** the difference in how often positive predictions are correct across groups.

Each rate is computed per group and summarised as a gap (highest group minus lowest group) or, for the ratio, lowest divided by highest.

## How reliable are the numbers?

- Defined metric estimates come with a plausible range from a bootstrap that resamples inside each group.
- A count of zero is reported as undefined. Counts from 1 to 9 are marked as very unreliable, and counts from 10 to 29 should be read with caution. These cutoffs are rules of thumb, not guarantees.
- The cases counted differ by metric: selection rate counts everyone in the group; true positive rate counts people whose true outcome was positive; false positive rate counts people whose true outcome was negative; and precision counts people the model predicted as positive.

## Input requirements

- `y_true` and `y_pred` must contain 0/1 values. Booleans and `0.0`/`1.0` values are accepted.
- `sensitive` must be one column of group labels, such as strings, integers, booleans, or categoricals. It cannot contain missing values and must have at least two groups.
- Inputs can be lists, NumPy arrays, or pandas Series. Values are matched by position, not by index label.
- If your model outputs probabilities, apply a threshold first. For example: `(probs >= 0.5).astype(int)`.

## The report object

```python
audit(y_true, y_pred, sensitive, *, n_boot=1000, confidence=0.95, random_state=None)
```

The returned `Report` offers:

- `.to_text()` for a plain-text report.
- `.to_markdown()` for a Markdown report.
- `.metrics`, a dictionary of estimates and ranges.
- `.warnings`, a list of small-sample warnings.
- `.settings`, a dictionary of the audit settings and group labels.

`print(report)` shows the text version. Jupyter displays the Markdown version.

## Limitations

- This package covers binary classification on tabular data and hard 0/1 predictions only.
- It checks one sensitive attribute at a time, not combinations of attributes.
- The audit compares predictions with the labels you give it. It cannot tell whether those labels or the data are themselves flawed.
- A gap is never negative. Random variation can make it higher than zero even when the group rates are equal; a gap above zero is not proof of unequal treatment.
- The different measures can disagree with each other.
- Results depend on your threshold.
- It does not include drift checks, plots, or mitigation.
- This report is not a legal test or a certificate of fairness.

## How it relates to Fairlearn

The five numbers were checked against Fairlearn on random data; see `tests/test_vs_fairlearn.py`. This package presents those measures in a plain-language report with uncertainty for beginners.

## Development

```bash
pip install -e ".[dev]"
pytest
pytest --cov=fairness_report --cov-branch --cov-report=term-missing
```

## License

MIT.
