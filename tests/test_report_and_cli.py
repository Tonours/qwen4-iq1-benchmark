"""Unit tests for Markdown report generation and CLI commands."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from qwen4_bench.cli import main
from qwen4_bench.report import (
    check_engine_parity,
    compute_determinism,
    find_paired_disagreements,
    generate_report,
)
from qwen4_bench.schema import BenchmarkArtifact


def test_report_disagreements_parity_determinism_and_cli_roundtrip(
    tmp_path: Path, sample_artifact: BenchmarkArtifact
) -> None:
    disagreements = find_paired_disagreements(sample_artifact)
    assert len(disagreements) == 1
    assert disagreements[0]["mode"] == "think_off"

    parity_ok, parity_msg = check_engine_parity(sample_artifact)
    assert parity_ok is True
    assert "Verified engine parity" in parity_msg

    # Non-parity build ID must trigger explicit warning
    mismatched = dataclasses.replace(
        sample_artifact,
        series=(
            sample_artifact.series[0],
            dataclasses.replace(sample_artifact.series[1], engine_build_id="other-build"),
        ),
    )
    assert check_engine_parity(mismatched)[0] is False
    assert "Engine parity NOT verified" in generate_report(mismatched)

    # Errored repeats must not count as exact determinism matches
    err_runs = tuple(
        dataclasses.replace(r, error="TimeoutError", content="") if r.mode == "think_low" else r
        for r in sample_artifact.series[0].runs
    )
    err_series = dataclasses.replace(sample_artifact.series[0], runs=err_runs)
    assert compute_determinism(err_series) == (0, 0, 1)

    md = generate_report(sample_artifact)
    assert "UD-IQ1_M" in md and "UD-IQ1_S" in md
    assert "Paired Disagreements" in md
    assert "logic_02_culture_tripling" in md

    art_path = tmp_path / "bench.json"
    rep_path = tmp_path / "REPORT.md"
    art_path.write_text(json.dumps(sample_artifact.to_dict(), indent=2), encoding="utf-8")

    assert main(["validate", str(art_path)]) == 0
    assert main(["report", str(art_path), "--output", str(rep_path)]) == 0
    assert main(["report", str(art_path), "--output", str(rep_path), "--check"]) == 0
    rep_path.write_text("tampered", encoding="utf-8")
    assert main(["report", str(art_path), "--output", str(rep_path), "--check"]) == 1


def test_mixed_request_protocols_cannot_claim_parity(
    tmp_path: Path, sample_artifact: BenchmarkArtifact
) -> None:
    data = sample_artifact.to_dict()
    data["series"][0].pop("request_protocol", None)
    data["series"][1]["request_protocol"] = "splash-cold-v2"
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(data))
    assert main(["validate", str(path), "--allow-cache-hits"]) == 1
    assert not check_engine_parity(BenchmarkArtifact.from_dict(data))[0]
    data["series"][0]["request_protocol"] = "splash-cold-v2"
    path.write_text(json.dumps(data))
    assert main(["validate", str(path)]) == 0
    assert check_engine_parity(BenchmarkArtifact.from_dict(data))[0]
