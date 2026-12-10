import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vericlaim.contract import ClauseIndex  # noqa: E402
from vericlaim.ingest import load_claims  # noqa: E402

SYN = ROOT / "data" / "synthetic-dataset"


@pytest.fixture(scope="session")
def index():
    return ClauseIndex.from_markdown()


@pytest.fixture(scope="session")
def jury_claims():
    return {c.claim_id: c for c in load_claims(SYN / "claims.json")}


@pytest.fixture
def workdir(tmp_path):
    """Isolated copy of the synthetic dataset + sample claim (for perturbations)."""
    shutil.copytree(ROOT / "data" / "synthetic-dataset", tmp_path / "synthetic-dataset")
    shutil.copytree(ROOT / "data" / "sample-claim", tmp_path / "sample-claim")
    return tmp_path


def load_one(workdir: Path, claim_id: str, mutate=None):
    path = workdir / "synthetic-dataset" / "claims.json"
    claims = json.loads(path.read_text(encoding="utf-8"))
    claim = next(c for c in claims if c["claim_id"] == claim_id)
    if mutate:
        mutate(claim)
    path.write_text(json.dumps([claim]), encoding="utf-8")
    return load_claims(path)[0]
