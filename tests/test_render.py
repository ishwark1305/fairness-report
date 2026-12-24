import math
import re

import numpy as np

from fairness_report import Report, audit
from fairness_report._render import READING_GUIDE_BULLETS


def _hand_report(ratio=0.76, nan_values=False):
    groups = {
        "a": {"estimate": 0.60, "low": 0.55, "high": 0.65, "n_valid": 200, "n": 100},
        "b": {"estimate": 0.48, "low": 0.44, "high": 0.53, "n_valid": 200, "n": 8},
    }
    if nan_values:
        groups["b"]["estimate"] = float("nan")
        groups["b"]["low"] = float("nan")
        groups["b"]["high"] = float("nan")

    tpr_gap = {
        "estimate": 0.12,
        "low": 0.05,
        "high": 0.20,
        "n_valid": 200,
    }
    ratio_values = {"estimate": ratio, "low": 0.62, "high": 0.91, "n_valid": 200}
    if nan_values:
        tpr_gap = {"estimate": float("nan"), "low": float("nan"), "high": float("nan"), "n_valid": 0}
        ratio_values = {
            "estimate": float("nan"),
            "low": float("nan"),
            "high": float("nan"),
            "n_valid": 0,
        }

    summary = {
        "selection_rate_gap": {"estimate": 0.12, "low": 0.05, "high": 0.20, "n_valid": 200},
        "disparate_impact_ratio": ratio_values,
        "tpr_gap": tpr_gap,
        "fpr_gap": {"estimate": 0.08, "low": 0.02, "high": 0.15, "n_valid": 200},
        "precision_gap": {"estimate": 0.10, "low": 0.04, "high": 0.18, "n_valid": 200},
    }
    by_group = {
        "selection_rate": groups,
        "tpr": {
            "a": {"estimate": 0.72, "low": 0.66, "high": 0.78, "n_valid": 200, "n": 50},
            "b": {
                "estimate": float("nan") if nan_values else 0.60,
                "low": float("nan") if nan_values else 0.52,
                "high": float("nan") if nan_values else 0.68,
                "n_valid": 0 if nan_values else 200,
                "n": 0 if nan_values else 8,
            },
        },
        "fpr": {
            "a": {"estimate": 0.20, "low": 0.15, "high": 0.25, "n_valid": 200, "n": 50},
            "b": {"estimate": 0.28, "low": 0.18, "high": 0.38, "n_valid": 200, "n": 8},
        },
        "precision": {
            "a": {"estimate": 0.80, "low": 0.74, "high": 0.85, "n_valid": 200, "n": 50},
            "b": {"estimate": 0.70, "low": 0.58, "high": 0.82, "n_valid": 200, "n": 8},
        },
    }
    warnings = [
        {
            "metric": "selection_rate",
            "group": "b",
            "n": 8,
            "level": "very_small",
            "message": "Only 8 people in group b, so this estimate is very unreliable.",
        }
    ]
    return Report(
        settings={
            "n_rows": 108,
            "groups": ["a", "b"],
            "n_boot": 200,
            "confidence": 0.95,
            "random_state": 0,
        },
        metrics={"summary": summary, "by_group": by_group},
        warnings=warnings,
    )


def test_hand_report_contains_expected_warning_group_gap_and_ratio_lines():
    markdown = _hand_report().to_markdown()

    assert "Audited 108 rows across 2 groups (a, b). Ranges are 95% confidence intervals from 200 bootstrap resamples." in markdown
    assert "- Only 8 people in group b, so this estimate is very unreliable." in markdown
    assert "- Group 'b': 48% (plausible range 44% to 53%) [very small sample, n=8]" in markdown
    assert "- Gap between groups: 12 percentage points (plausible range 5 to 20). Highest: 'a', lowest: 'b'." in markdown
    assert (
        '- Disparate impact ratio: 0.76 (plausible range 0.62 to 0.91). This is below 0.8, '
        'the "four-fifths" rule of thumb. It is a rough guide, not a legal or statistical test.'
    ) in markdown

    ratio_090 = _hand_report(ratio=0.90).to_markdown()
    assert "Disparate impact ratio: 0.90" in ratio_090
    assert '"four-fifths"' not in ratio_090


def test_nan_estimates_have_plain_explanations_and_never_print_nan_or_inf():
    markdown = _hand_report(nan_values=True).to_markdown()

    assert "- Group 'b': cannot be computed [no data for this number, n=0]" in markdown
    assert "- Gap between groups: cannot be computed (fewer than two groups have enough data for this number)." in markdown
    assert "- Disparate impact ratio: cannot be computed (nobody was selected in any group)." in markdown
    assert re.search(r"\bnan\b|\binf\b", markdown, flags=re.IGNORECASE) is None


def test_finite_estimates_with_missing_intervals_use_plain_fallbacks():
    report = _hand_report()
    report.metrics["by_group"]["selection_rate"]["a"]["low"] = float("nan")
    report.metrics["summary"]["tpr_gap"]["high"] = float("nan")
    report.metrics["summary"]["disparate_impact_ratio"]["low"] = float("nan")

    markdown = report.to_markdown()

    assert "Group 'a': 60% (plausible range could not be computed)" in markdown
    assert "Gap between groups: 12 percentage points (plausible range could not be computed)." in markdown
    assert "Disparate impact ratio: 0.76 (plausible range could not be computed)." in markdown


def test_plain_text_removes_markdown_markers_and_keeps_group_bullets():
    text = _hand_report().to_text()

    assert "#" not in text
    assert "**" not in text
    assert "- Group 'a': 60%" in text
    assert "- Group 'b': 48%" in text


def test_end_to_end_audit_render_and_report_string_methods():
    rng = np.random.default_rng(0)
    sensitive = rng.choice(["a", "b"], size=2000)
    y_true = rng.integers(0, 2, size=2000)
    agree = rng.random(size=2000) < 0.75
    y_pred = np.where(agree, y_true, 1 - y_true)
    report = audit(y_true, y_pred, sensitive, n_boot=200, random_state=0)

    markdown = report.to_markdown()
    assert "Audited 2,000 rows across 2 groups (a, b)" in markdown
    assert "## Selection rate (how often the model says \"yes\")" in markdown
    assert "## True positive rate (of people who truly were positive, how many did the model catch?)" in markdown
    assert "## False positive rate (of people who truly were negative, how many did the model wrongly flag?)" in markdown
    assert "## Precision (when the model says \"yes\", how often is it right?)" in markdown
    assert str(report) == report.to_text()
    assert report._repr_markdown_() == markdown


def test_generated_markdown_does_not_use_banned_words():
    rng = np.random.default_rng(0)
    sensitive = rng.choice(["a", "b"], size=2000)
    y_true = rng.integers(0, 2, size=2000)
    y_pred = rng.integers(0, 2, size=2000)
    outputs = [
        _hand_report().to_markdown().lower(),
        audit(y_true, y_pred, sensitive, n_boot=200, random_state=0).to_markdown().lower(),
    ]
    banned = ("significant", "biased", "unfair", "discriminat")

    assert all(not any(word in output for word in banned) for output in outputs)


def test_reading_guide_is_last_and_present_verbatim_in_hand_and_audit_reports():
    rng = np.random.default_rng(0)
    sensitive = rng.choice(["a", "b"], size=2000)
    y_true = rng.integers(0, 2, size=2000)
    y_pred = rng.integers(0, 2, size=2000)
    reports = [
        _hand_report(),
        audit(y_true, y_pred, sensitive, n_boot=200, random_state=0),
    ]
    section_headings = (
        "## Selection rate (how often the model says \"yes\")",
        "## True positive rate (of people who truly were positive, how many did the model catch?)",
        "## False positive rate (of people who truly were negative, how many did the model wrongly flag?)",
        "## Precision (when the model says \"yes\", how often is it right?)",
    )

    for report in reports:
        markdown = report.to_markdown()
        heading_position = markdown.index("## How to read this report")
        assert all(markdown.index(heading) < heading_position for heading in section_headings)
        assert all(bullet in markdown for bullet in READING_GUIDE_BULLETS)
        assert markdown.strip().endswith(READING_GUIDE_BULLETS[-1])


def test_reading_guide_is_plain_text_without_markdown_markers():
    text = _hand_report().to_text()

    assert "How to read this report" in text
    assert "#" not in text
    assert "**" not in text
    assert "A gap is never negative." in text
    assert "These measures can disagree." in text
