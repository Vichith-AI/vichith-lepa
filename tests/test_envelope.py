"""Tests for the standard JSON response envelope and diagnostics."""

from lepa.diagnostics import Diagnostic, make_response


def test_response_envelope_success_shape():
    resp = make_response(ok=True, data={"material": "stone"}, diagnostics=[], cost={"ms": 1.2})
    assert set(resp.keys()) == {"ok", "data", "diagnostics", "cost"}
    assert resp["ok"] is True
    assert resp["data"] == {"material": "stone"}
    assert resp["diagnostics"] == []
    assert resp["cost"] == {"ms": 1.2}


def test_response_envelope_diagnostic_fields():
    diag = Diagnostic(
        code="MISSING_ASSET",
        path="layers[0].source",
        message="Asset 'brick_01' was not found in the ledger.",
        expected="registered asset id",
        got="brick_01",
        fix="Ingest 'brick_01' with `lepa ingest <folder> --source ...` first.",
    )
    resp = make_response(ok=False, data=None, diagnostics=[diag], cost={"ms": 0.5})
    assert resp["ok"] is False
    assert len(resp["diagnostics"]) == 1
    d = resp["diagnostics"][0]
    assert set(d.keys()) == {"code", "path", "message", "expected", "got", "fix"}
    assert d["code"] == "MISSING_ASSET"
    assert d["path"] == "layers[0].source"
