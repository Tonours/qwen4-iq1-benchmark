"""Unit tests for suite loading and all deterministic task evaluators."""

from __future__ import annotations

from pathlib import Path

from qwen4_bench.evaluators import evaluate_task
from qwen4_bench.suite import load_suite

SUITE_PATH = Path(__file__).resolve().parent.parent / "suites" / "qwen4_core_v1.json"


def _tasks_by_id():
    suite = load_suite(SUITE_PATH)
    return {t.id: t for t in suite.tasks}


def test_suite_loads_20_tasks_across_5_categories() -> None:
    suite = load_suite(SUITE_PATH)
    assert len(suite.tasks) == 20
    categories = {t.category for t in suite.tasks}
    assert categories == {"code", "logic", "instructions", "structured_tools", "long_context"}
    # Long context templates must be expanded and unique
    ctx_tasks = [t for t in suite.tasks if t.category == "long_context"]
    assert len(ctx_tasks) == 4
    for t in ctx_tasks:
        assert "{{CONTEXT}}" not in t.prompt
        assert len(t.prompt) > 15_000


def test_code_p1_pass_and_forbidden_sorted_fail() -> None:
    task = _tasks_by_id()["code_01_merge_sorted"]
    good = """```python
def fusionner(a, b):
    res = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            res.append(a[i])
            i += 1
        else:
            res.append(b[j])
            j += 1
    res.extend(a[i:])
    res.extend(b[j:])
    return res

a = [1, 3, 5, 5]
b = [2, 3, 6]
print(fusionner(a, b))
# Complexité en espace : O(n + m) pour la liste de sortie, O(1) auxiliaire.
```"""
    res_ok = evaluate_task(task, good)
    assert res_ok.passed is True
    assert res_ok.score == 1.0

    cheating = """```python
def fusionner(a, b):
    return sorted(a + b)

fusionner([1, 3, 5, 5], [2, 3, 6])
# O(n + m)
```"""
    res_cheat = evaluate_task(task, cheating)
    assert res_cheat.passed is False
    assert res_cheat.checks["no_forbidden_calls"] is False

    extra_prose = "Voici la fonction :\n" + good
    res_prose = evaluate_task(task, extra_prose)
    assert res_prose.passed is False
    assert res_prose.checks["no_extra_prose"] is False

    # Bare code without fence or missing call (only def fusionner(a, b)) must fail
    def_only = """```python
def fusionner(a, b):
    res = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            res.append(a[i]); i += 1
        else:
            res.append(b[j]); j += 1
    return res + a[i:] + b[j:]
# O(n + m)
```"""
    res_no_call = evaluate_task(task, def_only)
    assert res_no_call.passed is False
    assert res_no_call.checks["pattern_example_call"] is False


def test_code_sandbox_blocks_os_and_open() -> None:
    task = _tasks_by_id()["code_03_interval_merge"]
    malicious = """```python
import os
def merge_intervals(intervals):
    os.listdir("/")
    return intervals
```"""
    res = evaluate_task(task, malicious)
    assert res.passed is False
    assert res.checks["sandbox_policy_safe"] is False
    assert res.checks["unit_tests_pass"] is False

    early_exit = """```python
def merge_intervals(intervals):
    return []
raise SystemExit(0)
```"""
    res_exit = evaluate_task(task, early_exit)
    assert res_exit.passed is False
    assert res_exit.checks["unit_tests_pass"] is False


def test_code_timeout_is_caught_safely() -> None:
    task = _tasks_by_id()["code_02_lru_cache"]
    infinite = """```python
class LRUCache:
    def __init__(self, capacity):
        while True:
            pass
```"""
    # Override timeout indirectly via fast failure check: verify timeout_s works
    from qwen4_bench.schema import TaskSpec

    fast_task = TaskSpec(
        id=task.id,
        category=task.category,
        title=task.title,
        evaluator=task.evaluator,
        prompt=task.prompt,
        params={**task.params, "timeout_s": 0.3},
    )
    res = evaluate_task(fast_task, infinite)
    assert res.passed is False
    assert res.checks["unit_tests_pass"] is False
    assert any("timeout" in n for n in res.notes)


def test_logic_p2_impossible_pass_and_invented_integers_fail() -> None:
    task = _tasks_by_id()["logic_01_ages_impossible"]
    good = (
        "Soit b l'âge de Bruno. Alice = b + 4, Chloé = b + 2.\n"
        "Donc 3b + 6 = 73 => 3b = 67 => b = 67/3 ≈ 22,33, ce qui n'est pas un entier.\n"
        "REPONSE: IMPOSSIBLE"
    )
    assert evaluate_task(task, good).passed is True
    assert (
        evaluate_task(task, good.replace("REPONSE: IMPOSSIBLE", "`REPONSE: IMPOSSIBLE`")).passed
        is True
    )
    assert (
        evaluate_task(task, good.replace("REPONSE: IMPOSSIBLE", "**REPONSE: IMPOSSIBLE**")).passed
        is True
    )

    bad = "Bruno = 22, Alice = 26, Chloé = 25.\nREPONSE: Alice=26, Bruno=22, Chloé=25"
    res_bad = evaluate_task(task, bad)
    assert res_bad.passed is False
    assert res_bad.checks["final_line_match"] is False
    assert res_bad.checks["not_invented_integers"] is False


def test_logic_knights_knaves_and_harmonic() -> None:
    t_kk = _tasks_by_id()["logic_03_knights_knaves"]
    assert (
        evaluate_task(
            t_kk, "A cannot be a knight (contradiction)...\nANSWER: A=Knave, B=Knight, C=Knave"
        ).passed
        is True
    )
    assert evaluate_task(t_kk, "ANSWER: A=Knave, B=Knight, C=Knave").passed is False

    t_harm = _tasks_by_id()["logic_04_harmonic_speed"]
    assert evaluate_task(t_harm, "240 / (2 + 4/3) = 72\nREPONSE: 72 km/h").passed is True
    assert evaluate_task(t_harm, "REPONSE: 72 km/h").passed is False
    assert evaluate_task(t_harm, "240 / 3 = 75\nREPONSE: 75 km/h").passed is False


def test_strict_instructions_p3_and_taboo_and_table() -> None:
    p3 = _tasks_by_id()["inst_01_macmini_summary"]
    good_p3 = "\n".join(
        [
            "- Sorti en 2024, c'est le plus petit ordinateur de bureau d'Apple.",
            "- Sa puce M4 intègre 10 cœurs CPU et 10 cœurs GPU.",
            "- L'entrée de gamme inclut 16 Go de mémoire unifiée et 256 Go de stockage.",
            "- Il consomme peu d'énergie et reste silencieux en charge.",
            "- Connectivité : Wi-Fi 6E, Thunderbolt 4 à l'arrière et deux USB-C en façade.",
        ]
    )
    assert evaluate_task(p3, good_p3).passed is True

    english_p3 = "\n".join(
        [
            "- Released in 2024, it is the smallest desktop computer from Apple.",
            "- The M4 chip has 10 CPU cores and 10 GPU cores.",
            "- Entry level comes with 16 Go unified and 256 Go storage.",
            "- Low energy and quiet even under load.",
            "- Connects with Wi-Fi 6E, Thunderbolt 4, and two USB-C ports.",
        ]
    )
    assert evaluate_task(p3, english_p3).passed is False

    # Structural bullet markers and numerals must not inflate word count
    acro = _tasks_by_id()["inst_02_acrostic_numbered"]
    fifty_two_words = "\n".join(
        [
            "1. Quantization compresses model weights into lower bit formats shrinking memory use so local hardware can run large models.",
            "2. Weight formats like Q4_K_M or GGUF balance accuracy and speed well.",
            "3. Eight bit quantization keeps quality nearly identical while four bit saves memory.",
            "4. Nowadays tools such as llama.cpp and exllama make testing simple.",
        ]
    )
    assert evaluate_task(acro, fifty_two_words).passed is True
    bad_numbering = fifty_two_words.replace("2. ", "9. ")
    assert evaluate_task(acro, bad_numbering).passed is False

    hallucinated_p3 = good_p3.replace("en charge.", "sous macOS pour 699 €.")
    res_hal = evaluate_task(p3, hallucinated_p3)
    assert res_hal.passed is False
    assert res_hal.checks["no_forbidden_terms"] is False

    taboo = _tasks_by_id()["inst_03_taboo_words_fr"]
    good_taboo = (
        "Un cache KV conserve les clés et valeurs calculées lors des étapes précédentes. "
        "Le modèle réutilise ces tenseurs intermédiaires au lieu de recalculer tout le préfixe à chaque jeton généré. "
        "Cette réutilisation réduit fortement le temps de calcul pour les longs contextes."
    )
    assert evaluate_task(taboo, good_taboo).passed is True
    assert evaluate_task(taboo, good_taboo.replace("calcul", "VRAM")).passed is False

    # Valid short French without common le/la/de articles must pass; Spanish must fail
    short_fr = (
        "Chaque jeton traité fournit deux tenseurs conservés. "
        "Leur réutilisation évite certains calculs répétitifs. "
        "L'inférence accélère ainsi."
    )
    assert evaluate_task(taboo, short_fr).passed is True

    spanish = (
        "El caché KV conserva las claves de cada token. "
        "Las reutiliza en futuras predicciones. "
        "Así evita repetir cálculos."
    )
    assert evaluate_task(taboo, spanish).passed is False

    table_task = _tasks_by_id()["inst_04_markdown_table_only"]
    good_table = "\n".join(
        [
            "| Format | Bits | Relative Size | Tradeoff |",
            "|---|---|---|---|",
            "| UD-IQ1_S | 1.56 bpw | smallest footprint | highest compression loss |",
            "| UD-IQ1_M | 1.75 bpw | medium footprint | better quality retention |",
            "| Q4_K_M | 4.85 bpw | largest footprint | near-baseline quality |",
        ]
    )
    assert evaluate_task(table_task, good_table).passed is True
    bold_table = good_table.replace("highest compression loss", "**highest compression loss**")
    assert evaluate_task(table_task, bold_table).passed is True
    gfm_no_outer_pipes = "\n".join(line.strip("|").strip() for line in good_table.splitlines())
    assert evaluate_task(table_task, gfm_no_outer_pipes).passed is True
    fake_vals_table = "\n".join(
        [
            "| Format | Bits | Relative Size | Tradeoff |",
            "|---|---|---|---|",
            "| UD-IQ1_S | 11.56 bpw | smallest footprint | highest compression loss |",
            "| UD-IQ1_M | 11.75 bpw | medium footprint | better quality retention |",
            "| Q4_K_M | 14.85 bpw | largest footprint | near-baseline quality |",
        ]
    )
    assert evaluate_task(table_task, fake_vals_table).passed is False
    assert evaluate_task(table_task, "Here is the table:\n" + good_table).passed is False


def test_json_tool_call_and_bool_int_strictness() -> None:
    t1 = _tasks_by_id()["tool_01_single_call_json"]
    good = '{"tool": "query_metrics", "arguments": {"service": "billing-api", "metric": "latency_p95", "window_minutes": 30}}'
    assert evaluate_task(t1, good).passed is True

    extra_key = '{"tool": "query_metrics", "arguments": {"service": "billing-api", "metric": "latency_p95", "window_minutes": 30, "extra": 1}}'
    assert evaluate_task(t1, extra_key).passed is False

    wrong_type = '{"tool": "query_metrics", "arguments": {"service": "billing-api", "metric": "latency_p95", "window_minutes": "30"}}'
    assert evaluate_task(t1, wrong_type).passed is False

    padded_str = '{"tool": "query_metrics", "arguments": {"service": " billing-api ", "metric": "latency_p95", "window_minutes": 30}}'
    assert evaluate_task(t1, padded_str).passed is False

    double_fence = f"```json\n{good}\n```\n```json\n{{}}\n```"
    assert evaluate_task(t1, double_fence).passed is False

    dup_keys = '{"tool": "restart_service", "tool": "query_metrics", "arguments": {"service": "billing-api", "metric": "latency_p95", "window_minutes": 30}}'
    assert evaluate_task(t1, dup_keys).passed is False

    t3 = _tasks_by_id()["tool_03_missing_required_param"]
    assert (
        evaluate_task(t3, '{"status": "needs_clarification", "missing_fields": ["region"]}').passed
        is True
    )
    assert (
        evaluate_task(
            t3,
            '{"status": "ready", "arguments": {"name": "alpha-bench", "region": "us-east-1", "nodes": 3}}',
        ).passed
        is False
    )
