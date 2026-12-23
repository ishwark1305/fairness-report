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
