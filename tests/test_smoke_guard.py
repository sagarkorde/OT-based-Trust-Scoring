"""Smoke outputs under results/_smoke/ must not block paper tables; test-only results anywhere else must."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))


def test_smoke_subfolder_is_ignored_but_test_only_elsewhere_refuses(tmp_path):
    from make_tables import refuse_smoke_into_paper
    res = tmp_path / "results"
    (res / "_smoke/e1/scores").mkdir(parents=True)
    (res / "_smoke/e1/scores/hashing-test-only__seed0.csv.gz").write_text("x")
    (res / "e1/scores").mkdir(parents=True)
    (res / "e1/scores/bge-base-en-v1.5__seed0.csv.gz").write_text("x")
    paper = REPO / "paper" / "tables"
    refuse_smoke_into_paper(res, paper)                        # smoke folder alone: allowed
    (res / "e1/scores/hashing-test-only__seed1.csv.gz").write_text("x")
    with pytest.raises(SystemExit):
        refuse_smoke_into_paper(res, paper)                    # test-only outside _smoke: refused
    with pytest.raises(SystemExit):
        refuse_smoke_into_paper(res / "_smoke", paper)         # reading smoke results directly: refused
