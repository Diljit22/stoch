import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


README = Path(__file__).resolve().parents[1] / "README.md"


def _python_blocks(markdown: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", markdown, flags=re.DOTALL)


def test_readme_python_examples_run_and_match_printed_output(capsys):
    blocks = _python_blocks(README.read_text())
    assert len(blocks) >= 3

    namespace: dict = {"__name__": "__main__"}
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="FigureCanvasAgg is non-interactive, and thus cannot be shown",
        )
        for block in blocks:
            exec(compile(block, str(README), "exec"), namespace, namespace)
    plt.close("all")

    captured = capsys.readouterr().out
    readme = README.read_text()

    ito_line = "dY_1 = (mu - 0.5*sigma**2)*dt + (sigma)*dW_1"
    strato_line = "dx = (x*(mu - 0.5*sigma**2))*dt + (sigma*x)*o_dW_1"
    price_line = "Fourier COS European Call Price: 10.45058"

    assert ito_line in captured
    assert strato_line in captured
    assert price_line in captured
    assert ito_line in readme
    assert strato_line in readme
    assert price_line in readme
    assert "o_dW_1" in readme
