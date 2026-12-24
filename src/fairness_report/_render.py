import math


# Keep the report's fixed wording together so it is easy to review and update.
TITLE = "# Fairness report"
WARNINGS_HEADING = "## Reliability warnings"
METRIC_SECTIONS = (
    (
        "## Selection rate (how often the model says \"yes\")",
        "selection_rate",
        "selection_rate_gap",
    ),
    (
        "## True positive rate (of people who truly were positive, how many did the model catch?)",
        "tpr",
        "tpr_gap",
    ),
    (
        "## False positive rate (of people who truly were negative, how many did the model wrongly flag?)",
        "fpr",
        "fpr_gap",
    ),
    (
        "## Precision (when the model says \"yes\", how often is it right?)",
        "precision",
        "precision_gap",
    ),
)
NO_WARNINGS = "- No small-sample warnings."
NO_GROUP_DATA = "cannot be computed [no data for this number, n={n}]"
NO_GAP_DATA = "- Gap between groups: cannot be computed (fewer than two groups have enough data for this number)."
NO_RANGE = "plausible range could not be computed"
RATIO_NO_SELECTION = "- Disparate impact ratio: cannot be computed (nobody was selected in any group)."
FOUR_FIFTHS_NOTE = (
    ' This is below 0.8, the "four-fifths" rule of thumb. '
    "It is a rough guide, not a legal or statistical test."
)
READING_GUIDE_HEADING = "## How to read this report"
READING_GUIDE_BULLETS = [
    "- **Plausible range** means: if we had collected a different sample of similar people, the number would probably land in this range. A wider range means less data behind the number. The ranges are approximate, and less trustworthy when a warning above says the sample is small.",
    "- **A gap is never negative.** It is the highest group minus the lowest group, so random noise alone makes it bigger than zero. A gap above zero is not proof that the model treats groups differently, and a wide range means the true gap could be small or large.",
    "- **These measures can disagree.** Selection rate, true positive rate, false positive rate and precision describe different ideas of fairness. When groups differ in how often the true outcome is positive, an imperfect model usually cannot make all of them equal at once. Decide which one matters most for how your model will be used.",
    "- **The audit only sees what you give it.** It compares the model's yes/no predictions with the true labels you supplied. If those labels reflect past human decisions that treated groups differently, or if the data does not represent the people the model will meet, this report cannot tell.",
    "- **Results depend on your threshold.** If your model outputs scores, the yes/no cut-off you chose affects every number here.",
    "- **This is a starting point, not a verdict.** It is not a certificate that a model is fair or safe to deploy, and it is not a legal test.",
]


def _is_finite(value) -> bool:
    """Check whether a number can be shown without printing nan or inf."""
    return math.isfinite(float(value))


def _rate_range(low, high) -> str:
    """Format a rate interval as whole percentages."""
    if not _is_finite(low) or not _is_finite(high):
        return NO_RANGE
    return f"plausible range {low * 100:.0f}% to {high * 100:.0f}%"


def _gap_range(low, high) -> str:
    """Format a gap interval in whole percentage points."""
    if not _is_finite(low) or not _is_finite(high):
        return NO_RANGE
    return f"plausible range {low * 100:.0f} to {high * 100:.0f}"


def _warning_levels(report) -> dict:
    """Find small-sample labels for each metric and group."""
    return {
        (warning["metric"], warning["group"]): warning["level"]
        for warning in report.warnings
    }


def _metric_lines(report, heading, metric_name, gap_name, warning_levels):
    """Build one metric section from the stored estimates and intervals."""
    lines = [heading]
    group_values = report.metrics["by_group"][metric_name]

    # Show each group's estimate and uncertainty in the stored group order.
    for group, values in group_values.items():
        estimate = values["estimate"]
        if not _is_finite(estimate):
            lines.append(f"- Group '{group}': " + NO_GROUP_DATA.format(n=values["n"]))
            continue

        line = f"- Group '{group}': {estimate * 100:.0f}% ({_rate_range(values['low'], values['high'])})"
        level = warning_levels.get((metric_name, group))
        if level in ("very_small", "small"):
            label = "very small sample" if level == "very_small" else "small sample"
            line += f" [{label}, n={values['n']}]"
        lines.append(line)

    # Show the overall gap and identify groups only when the estimate exists.
    gap = report.metrics["summary"][gap_name]
    if not _is_finite(gap["estimate"]):
        lines.append(NO_GAP_DATA)
    else:
        valid_groups = [
            (group, values["estimate"])
            for group, values in group_values.items()
            if _is_finite(values["estimate"])
        ]
        highest = max(valid_groups, key=lambda item: item[1])[0]
        lowest = min(valid_groups, key=lambda item: item[1])[0]
        lines.append(
            f"- Gap between groups: {gap['estimate'] * 100:.0f} percentage points "
            f"({_gap_range(gap['low'], gap['high'])}). Highest: '{highest}', lowest: '{lowest}'."
        )

    return lines


def _ratio_line(report) -> str:
    """Format the selection-rate ratio and its optional plain-language note."""
    ratio = report.metrics["summary"]["disparate_impact_ratio"]
    if not _is_finite(ratio["estimate"]):
        return RATIO_NO_SELECTION

    if _is_finite(ratio["low"]) and _is_finite(ratio["high"]):
        interval = f"plausible range {ratio['low']:.2f} to {ratio['high']:.2f}"
    else:
        interval = NO_RANGE
    line = f"- Disparate impact ratio: {ratio['estimate']:.2f} ({interval})."
    if ratio["estimate"] < 0.8:
        line += FOUR_FIFTHS_NOTE
    return line


def render_markdown(report) -> str:
    """Render a report as Markdown using only its saved fields."""
    settings = report.settings
    groups = settings["groups"]
    confidence_percent = settings["confidence"] * 100
    headline = (
        f"Audited {settings['n_rows']:,} rows across {len(groups)} groups "
        f"({', '.join(groups)}). Ranges are {confidence_percent:.0f}% confidence "
        f"intervals from {settings['n_boot']:,} bootstrap resamples."
    )

    # Warnings use their saved messages, so this step adds no new calculations.
    warning_lines = [WARNINGS_HEADING]
    if report.warnings:
        warning_lines.extend(f"- {warning['message']}" for warning in report.warnings)
    else:
        warning_lines.append(NO_WARNINGS)

    blocks = [TITLE, headline, "\n".join(warning_lines)]
    warning_levels = _warning_levels(report)
    for heading, metric_name, gap_name in METRIC_SECTIONS:
        section = _metric_lines(report, heading, metric_name, gap_name, warning_levels)
        if metric_name == "selection_rate":
            section.append(_ratio_line(report))
        blocks.append("\n".join(section))

    # End with the fixed guide so readers can interpret the numbers and ranges.
    blocks.append(READING_GUIDE_HEADING)
    blocks.append("\n".join(READING_GUIDE_BULLETS))

    return "\n\n".join(blocks)


def render_text(report) -> str:
    """Render the same report content without Markdown heading or bold marks."""
    markdown = render_markdown(report)
    return markdown.replace("## ", "").replace("# ", "").replace("**", "")
