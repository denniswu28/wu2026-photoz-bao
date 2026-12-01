"""Execute maintained notebook cells directly in renderer contract tests."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def assert_saved_rows_match(actual, expected, *, rtol=1e-9, atol=1e-14, where="rows"):
    """Re-formed rows equal the saved rows: same keys, lengths, strings, flags and integers.

    Floats are compared to a relative tolerance because re-forming repeats the producer's linear
    algebra, whose last digit depends on the machine's floating-point library.
    """
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), where
        for key in expected:
            assert_saved_rows_match(
                actual[key], expected[key], rtol=rtol, atol=atol, where=f"{where}.{key}"
            )
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), where
        for index, (item, saved) in enumerate(zip(actual, expected)):
            assert_saved_rows_match(item, saved, rtol=rtol, atol=atol, where=f"{where}[{index}]")
    elif isinstance(expected, float):
        assert isinstance(actual, float), where
        same = (math.isnan(actual) and math.isnan(expected)) or math.isclose(
            actual, expected, rel_tol=rtol, abs_tol=atol
        )
        assert same, f"{where}: {actual!r} != {expected!r}"
    else:
        assert type(actual) is type(expected) and actual == expected, where


def notebook_namespace(name, *, cells=None):
    notebook = json.loads((ROOT / "pzbao/figures" / (name + ".ipynb")).read_text())
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and (cells is None or cell["id"] in cells):
            assert cell["outputs"] == [] and cell["execution_count"] is None
            exec(compile("".join(cell["source"]), name + ":" + cell["id"], "exec"), namespace)
    return namespace
