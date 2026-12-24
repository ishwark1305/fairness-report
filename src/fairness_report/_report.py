from dataclasses import dataclass


@dataclass
class Report:
    """Store audit settings, metric results, and small-sample warnings.

    settings holds the options and group information used for the audit.
    metrics has this shape: {"summary": {name: {"estimate", "low", "high",
    "n_valid"}}, "by_group": {metric: {group: {"estimate", "low", "high",
    "n_valid", "n"}}}}. warnings is a list of plain-language warning dictionaries.
    """

    settings: dict
    metrics: dict
    warnings: list

    def to_markdown(self) -> str:
        """Return this report as Markdown text."""
        from fairness_report._render import render_markdown

        return render_markdown(self)

    def to_text(self) -> str:
        """Return this report as plain text."""
        from fairness_report._render import render_text

        return render_text(self)

    def __str__(self) -> str:
        """Show the plain-text report when converted to a string."""
        return self.to_text()

    def _repr_markdown_(self) -> str:
        """Let notebook displays show the formatted Markdown report."""
        return self.to_markdown()
