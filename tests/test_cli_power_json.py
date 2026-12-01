import json

import pytest

from mikan.eval.cli import main
from mikan.eval.power import analytic_power, min_detectable_margin, required_n, simulated_power

BASE = ["power", "--n", "3080", "--disagreement", "0.08", "--delta", "0.02", "--sims", "2000"]


def _json_result(capsys, argv):
    assert main(argv) == 0
    return json.loads(capsys.readouterr().out)


def test_power_json_reports_inputs_and_computed_values(capsys):
    out = _json_result(capsys, BASE + ["--json"])

    assert out["n"] == 3080
    assert out["disagreement"] == pytest.approx(0.08)
    assert out["delta"] == pytest.approx(0.02)
    assert out["true_diff"] == 0.0
    assert out["confidence"] == pytest.approx(0.95)
    assert out["target_power"] == pytest.approx(0.8)
    assert out["sims"] == 2000
    assert out["seed"] == 0

    assert out["analytic_power"] == pytest.approx(analytic_power(3080, 0.08, 0.02))
    assert out["simulated_power"] == pytest.approx(
        simulated_power(3080, 0.08, 0.02, 0.0, 0.95, 2000, 0)
    )
    assert out["min_detectable_margin"] == pytest.approx(min_detectable_margin(3080, 0.08))
    assert out["required_n"] == required_n(0.08, 0.02)


def test_required_n_is_null_when_the_margin_cannot_clear_the_gap(capsys):
    out = _json_result(
        capsys,
        ["power", "--n", "3080", "--disagreement", "0.08", "--delta", "0.02",
         "--true-diff", "0.03", "--sims", "500", "--json"],
    )

    assert out["required_n"] is None


def test_default_output_stays_human_readable(capsys):
    assert main(BASE) == 0
    text = capsys.readouterr().out

    assert "analytic power" in text
    assert "simulated power" in text
    assert "{" not in text
