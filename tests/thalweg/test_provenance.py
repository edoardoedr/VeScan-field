"""vescan_thalweg.provenance (the software block of the summaries) and statistics_scripts/run_software.py."""
import json
import sys
from pathlib import Path

from vescan_thalweg import provenance

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "statistics_scripts"))
import run_software  # noqa: E402


def test_software_block():
    sw = provenance.software()
    assert sw["python"].count(".") == 2
    pk = sw["packages"]
    assert {"vescan-field", "thalweg", "vtk", "numpy"} <= set(pk)
    # thalweg is identified by a commit (its __version__ never changes), wherever it comes from
    assert len(pk["thalweg"].get("commit", "")) >= 7
    json.dumps(sw)                                     # goes into the JSON summaries as it is


def test_run_software_groups_patients(tmp_path):
    a = {"python": "3.12.0", "packages": {"thalweg": {"commit": "aaa"}}}
    b = {"python": "3.12.0", "packages": {"thalweg": {"commit": "bbb"}}}
    for name, sw in [("p1", a), ("p2", a), ("p3", b), ("p4", None)]:
        (tmp_path / name).mkdir()
        doc = {"patient": name} | ({"software": sw} if sw else {})
        (tmp_path / name / "patient_summary.json").write_text(json.dumps(doc))
    r = run_software.of_inputs({"ds": {"run": str(tmp_path), "gone": str(tmp_path / "nope")}})
    run = r["ds"]["run"]
    assert (run["patients"], run["without_record"]) == (4, 1)
    assert [v["patients"] for v in run["versions"]] == [2, 1]
    assert run["versions"][0]["packages"]["thalweg"]["commit"] == "aaa"
    assert r["ds"]["gone"] is None
