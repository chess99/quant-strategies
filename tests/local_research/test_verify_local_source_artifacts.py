import hashlib
import json
import subprocess
import sys
from pathlib import Path


def test_source_inventory_and_legacy_paths(tmp_path):
    script = Path(__file__).resolve().parents[2] / "tools/verify_local_source_artifacts.py"
    raw = tmp_path / "raw.txt"
    raw.write_bytes(b"original")
    artifact = {
        "path": r"D:\data\quant-research\raw.txt",
        "bytes": 8,
        "sha256": hashlib.sha256(b"original").hexdigest(),
    }
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"artifacts": [artifact]}))
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps({"source_files": [
        {**artifact, "path": "raw.txt"}, {**artifact, "path": "missing.txt"},
    ]}))
    command = [sys.executable, str(script), "--data-root", str(tmp_path)]
    passed = subprocess.run([*command, str(inventory)], capture_output=True, text=True, check=True)
    assert json.loads(passed.stdout) == {"verified": 1, "failures": []}

    raw.write_bytes(b"modified")
    failed = subprocess.run([*command, str(dataset)], capture_output=True, text=True)
    assert failed.returncode == 2
    report = json.loads(failed.stdout)
    assert report["verified"] == 0
    assert report["failures"][0]["reason"] == "SHA-256 missing or mismatched"
    assert report["failures"][1]["artifact"] == "missing.txt"
