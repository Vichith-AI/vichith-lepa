# Lepa

Lepa is a deterministic material builder that layers scanned, CC0, and owned PBR materials with mesh-derived masks, outputs self-contained MaterialX/OpenPBR packages plus baked 4K maps, and checks outputs with deterministic material judge diagnostics.

## Clean-Machine Setup

1. Install Python 3.11 or 3.13 and `git`.
2. Clone the repository and create a fresh virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

3. Install the exact hash-pinned dependencies from `requirements.lock` and install `lepa`:

```bash
python -m pip install --upgrade pip
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-deps -e .
```

4. Run the test suite and verify the CLI:

```bash
pytest -q
lepa --help
```

## Provenance & Licence

- Software licence: `LicenseRef-Proprietary` (all rights reserved; see `LICENSE`).
- Third-party dependency versions and licences: `DEPENDENCIES.md`.
- Every asset source is resolved by SHA-256 against an authoritative ledger (`polyhaven`, `ambientcg`, `capture`, `user-fab`, or `synthetic`).
