import contextlib
import io
import re
from pathlib import Path


def test_quick_start_runs_and_output_excerpt_matches():
    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    code_blocks = re.findall(r"```python\s*\n(.*?)\n```", readme, flags=re.DOTALL)
    assert code_blocks

    captured = io.StringIO()
    namespace = {}
    with contextlib.redirect_stdout(captured):
        exec(code_blocks[0], namespace)
    output = captured.getvalue()

    excerpt = re.search(
        r"Output \(excerpt\):\s*```text\s*\n(.*?)\n```", readme, flags=re.DOTALL
    )
    assert excerpt
    for line in excerpt.group(1).splitlines():
        if line.strip() and line.strip() != "...":
            assert line in output


def test_readme_links_to_the_worked_notebook():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert "/blob/main/examples/ilpd_fairness_audit.ipynb" in readme
    assert (root / "examples" / "ilpd_fairness_audit.ipynb").is_file()
