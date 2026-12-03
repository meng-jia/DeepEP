"""Pin the source-only composition to exact measured component identities."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def test_exact_forward_backward_component_identity_and_frozen_models():
    identity = json.loads((ROOT / "experiments/megamoe/docs/ep16_lookahead_borrow_fix_source_identity.json").read_text())
    forward = "402393edd6f96e72f6430e0c2c262bc5d7d60cb3"
    backward = "7ce4267b828f118e5f93c99610dec40d1814b8f8"
    assert identity["parent"] == identity["forward_component"] == forward
    assert identity["backward_component"] == backward
    assert len(identity["production_files"]) == 6
    counts = {forward:0, backward:0}
    for path, expected in identity["production_files"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected["sha256"]
        counts[expected["component_commit"]] += 1
        assert len(expected["git_blob"]) == 40
    assert counts == {forward:3, backward:3}
    for model, expected in identity["model_receipt_sha256"].items():
        receipt = ROOT.parents[2] / "model" / model / "check-results.json"
        assert hashlib.sha256(receipt.read_bytes()).hexdigest() == expected
    assert identity["combination_native"] == identity["combination_bitwise"] == "NOT_RUN"
    assert identity["combination_performance_MFU"] == "NOT_RUN"
