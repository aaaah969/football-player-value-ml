"""The frozen test sets stay locked: no PIPELINE.md line may read as permission to score them again.

guard.final_test refuses a second scoring unless PIPELINE.md has a non-negated line with
"override" and "final test". These checks run on the real PIPELINE.md files and never score anything.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml_pipeline import guard  # noqa: E402

PIPELINES = [ROOT / "ml_pipeline" / "PIPELINE.md", ROOT / "ml_pipeline" / "iteration3" / "PIPELINE.md"]


@pytest.mark.parametrize("md", PIPELINES, ids=["iteration1", "iteration3"])
def test_pipeline_md_grants_no_new_final_test(md):
    assert not guard._override_allows(md, "final test")


def test_2026_test_set_used_once():
    state = json.loads((ROOT / "ml_pipeline" / "iteration3" / ".guard_state.json").read_text())
    assert state["test_touches"] == 1


def test_second_scoring_is_refused_with_the_real_pipeline_md(tmp_path):
    # A stand-in frame (the frozen 2026 file is not in the repo) with the real lock state and PIPELINE.md text.
    real = json.loads((ROOT / "ml_pipeline" / "iteration3" / ".guard_state.json").read_text())
    test = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    (tmp_path / ".guard_state.json").write_text(json.dumps(dict(real, test_fingerprint=guard._fingerprint(test))))
    md = tmp_path / "PIPELINE.md"
    md.write_text(PIPELINES[1].read_text())

    def never(_):
        raise AssertionError("the test set was scored")

    with pytest.raises(guard.TestSetAlreadyUsed):
        guard.final_test(never, test, target="y", metric_fn=lambda a, b: 0.0, state_dir=tmp_path, pipeline_md=md)
