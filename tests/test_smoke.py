import importlib.metadata

import fairness_report


def test_version():
    assert fairness_report.__version__ == importlib.metadata.version("fairness-report")
    assert fairness_report.__version__ == "0.1.0"
