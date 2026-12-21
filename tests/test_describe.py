"""The production model's document, from made-up stored files: no hub, no network."""
import json

import numpy as np

from nba_depth_chart import chart as C, describe
from nba_depth_chart.replacement import VACANCY


def stored(root, version, chart, scores=None):
    """A version directory and IN_SERVICE.json as scripts/fit.py and scripts/promote.py leave them."""
    d = root / "chart" / version; d.mkdir(parents=True); chart.save(d / "chart.json")
    prov = dict(created_at="2026-12-20T20:40:48+00:00", code=dict(tree_sha256="ab" * 32, commit="7581c43" + "0" * 33, dirty=True), environment=dict(python="3.11", packages={}),
                inputs=[dict(name="nba.games", rows=8289, sha256="x")], settings=dict(fitted_to="2018-19 to 2023-24", ridge=0.01, n_openings=14117, mean_loss=1.25, converged=True),
                scores=scores or {}, outputs={"chart.json": "cd" * 32})
    (d / "provenance.json").write_text(json.dumps(prov))
    (root / "IN_SERVICE.json").write_text(json.dumps(dict(output="chart", version=version, promoted_at="2026-12-20T21:05:13+00:00", reason="the user's decision", history=[])))


def test_every_learned_number_to_the_last_digit(tmp_path):
    rng = np.random.default_rng(0); c = C.Chart(rng.normal(size=len(C.PRIORITY)), rng.normal(size=len(VACANCY)), rng.normal(size=3), rng.normal(size=len(C.PAIR)), rng.normal(size=3))
    stored(tmp_path, "v1", c, {"2024-25 season: all": dict(n=2460, log_loss=1.25, five_right=0.686, starters_right=4.65)}); text = describe.document(artifacts=tmp_path)
    for x in np.concatenate([c.priority, c.vacancy, c.opponent, c.pair, c.opponent_mean]):
        assert f"`{describe.exact(x)}`" in text and float(describe.exact(x)) == x                  # reads back as the same number
    for name in C.PRIORITY + VACANCY + C.OPPONENT + C.PAIR:
        assert f"`{name}`" in text and describe.INPUTS[name]
    n = len(C.PRIORITY) + len(VACANCY) + 3 + len(C.PAIR)
    assert f"{n} weights and the 3 numbers of δ̄: {n + 3} numbers" in text and "## In service" in text and "| 2,460 | 1.2500 | 68.6% |" in text
    assert "chart = C.fit([o for o in ops if o.season <= 2024])" in text and 'Inputs.read("2025-07-01")' in text


def test_an_earlier_form_and_a_version_not_in_service(tmp_path):
    rng = np.random.default_rng(1); full = C.Chart(rng.normal(size=len(C.PRIORITY)), rng.normal(size=len(VACANCY)), rng.normal(size=3), rng.normal(size=len(C.PAIR)), rng.normal(size=3))
    stored(tmp_path, "full", full); d = json.loads((tmp_path / "chart" / "full" / "chart.json").read_text())
    for part, n in (("priority", 11), ("vacancy", 6)):
        d[part] = dict(list(d[part].items())[:n])
    d["vacancy"]["starts_gained_missing"] = 0.0                                                    # an input left out of the fit has a weight of exactly zero
    (tmp_path / "chart" / "old").mkdir(); (tmp_path / "chart" / "old" / "chart.json").write_text(json.dumps(d))
    (tmp_path / "chart" / "old" / "provenance.json").write_text((tmp_path / "chart" / "full" / "provenance.json").read_text())
    text = describe.document("old", artifacts=tmp_path)
    assert "## Version" in text and "| in service | no: `full` is |" in text and "(11)" in text and "(6)" in text
    assert "priority=C.PRIORITY[:11], vacancy=['place_open', 'fills_missing', 'filled_by_missing', 'starts_gained_returning', 'starts_like_context']" in text
    out = describe.write("old", tmp_path / "doc.md", artifacts=tmp_path); assert out.read_text() == text
