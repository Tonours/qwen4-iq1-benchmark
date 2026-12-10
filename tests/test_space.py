"""Smoke and callback tests for the Gradio Space app."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from qwen4_bench.schema import BenchmarkArtifact

SPACE_APP_PATH = Path(__file__).resolve().parent.parent / "space" / "app.py"
SUITE_PATH = Path(__file__).resolve().parent.parent / "suites" / "qwen4_core_v1.json"


def _load_space_module():
    spec = importlib.util.spec_from_file_location("qwen4_space_app", SPACE_APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_builders_and_blocks_mount(
    tmp_path: Path, sample_artifact: BenchmarkArtifact
) -> None:
    mod = _load_space_module()
    art_path = tmp_path / "benchmark_v1.json"
    art_path.write_text(json.dumps(sample_artifact.to_dict(), indent=2), encoding="utf-8")

    raw = mod.load_artifact_raw(art_path)
    summary = mod.build_summary_rows(raw)
    assert len(summary) == 6  # 2 quants * (think_low, think_off, ALL)

    cats = mod.build_category_rows(raw)
    assert len(cats) == 2

    health = mod.build_health_rows(raw)
    assert len(health) == 2

    disagree = mod.filter_task_ids(raw, category="ALL", mode="think_off", disagreements_only=True)
    assert disagree == ["logic_02_culture_tripling"]
    no_disagree = mod.filter_task_ids(
        raw, category="ALL", mode="think_low", disagreements_only=True
    )
    assert no_disagree == []

    demo = mod.build_demo(artifact_path=art_path, suite_path=SUITE_PATH)
    assert demo is not None
    assert "Qwen4-35B-A3B" in (demo.title or "")


def test_space_loads_real_benchmark_artifact_if_present() -> None:
    real_artifact = Path(__file__).resolve().parent.parent / "results" / "benchmark_v1.json"
    if not real_artifact.exists():
        return
    mod = _load_space_module()
    raw = mod.load_artifact_raw(real_artifact)
    assert len(mod.build_summary_rows(raw)) == 6
    assert len(mod.build_category_rows(raw)) == 10
    titles, suite_sha = mod.load_task_titles(SUITE_PATH)
    assert suite_sha
    assert "{{CONTEXT}}" not in titles["ctx_01_needle_start_end"]["prompt"]
    assert "Synthetic Technical Log" in titles["ctx_01_needle_start_end"]["prompt"]

    demo = mod.build_demo(artifact_path=real_artifact, suite_path=SUITE_PATH)
    assert demo is not None
