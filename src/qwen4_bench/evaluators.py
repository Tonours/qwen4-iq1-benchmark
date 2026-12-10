"""Deterministic, sandboxed auto-evaluators for all benchmark task categories."""

from __future__ import annotations

import ast
import contextlib
import json
import re
import resource
import secrets
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from qwen4_bench.schema import EvaluationResult, TaskSpec

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"\w+(?:['’-]\w+)*", re.UNICODE)

_SAFE_IMPORT_MODULES = frozenset(
    {
        "bisect",
        "collections",
        "dataclasses",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "re",
        "string",
        "typing",
    }
)

_FORBIDDEN_BUILTINS = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "globals",
        "input",
        "locals",
        "open",
        "vars",
    }
)


def _extract_python_code(text: str) -> tuple[str, int, bool]:
    """Extract Python source, returning (code, fence_count, has_prose_outside)."""
    stripped = text.strip()
    matches = list(_CODE_FENCE_RE.finditer(stripped))
    if matches:
        code = "\n\n".join(m.group(1).strip() for m in matches)
        outside = _CODE_FENCE_RE.sub("", stripped).strip()
        return code, len(matches), bool(outside)
    return stripped, 0, False


def _ast_check(
    code: str,
    *,
    required_symbol: str,
    forbidden_calls: list[str],
) -> tuple[bool, bool, bool, bool, list[str]]:
    """Parse code AST and check required symbol, forbidden calls, and sandbox import safety."""
    notes: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, False, False, False, [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    defined_names: set[str] = set()
    used_forbidden: list[str] = []
    unsafe_ops: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _SAFE_IMPORT_MODULES:
                    unsafe_ops.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root not in _SAFE_IMPORT_MODULES:
                unsafe_ops.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in forbidden_calls:
                    used_forbidden.append(node.func.id)
                if node.func.id in _FORBIDDEN_BUILTINS:
                    unsafe_ops.append(f"builtin {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_calls:
                used_forbidden.append(f".{node.func.attr}")

    has_symbol = required_symbol in defined_names
    no_forbidden = len(used_forbidden) == 0
    sandbox_safe = len(unsafe_ops) == 0
    if not has_symbol:
        notes.append(f"missing required symbol '{required_symbol}'")
    if used_forbidden:
        notes.append(f"forbidden calls used: {', '.join(sorted(set(used_forbidden)))}")
    if unsafe_ops:
        notes.append(f"blocked by sandbox policy: {', '.join(sorted(set(unsafe_ops)))}")
    return True, has_symbol, no_forbidden, sandbox_safe, notes


def _apply_child_rlimits(timeout_s: float) -> None:
    """Apply tight POSIX CPU/memory/file/fsize limits in the child worker."""
    cpu_limit = max(1, int(timeout_s) + 1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
    mem_bytes = 512 * 1024 * 1024
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))


class SandboxUnavailableError(RuntimeError):
    """Raised when OS-isolated Python code grading cannot be established."""


def _build_sandboxed_python_argv(script_path: Path, tmpdir: str) -> list[str] | None:
    """Require OS-level network & filesystem isolation (`bwrap` on Linux, `sandbox-exec` on macOS)."""
    bwrap = shutil.which("bwrap")
    system_python = Path("/usr/bin/python3")
    if bwrap and sys.platform == "linux" and system_python.exists():
        argv = [
            bwrap,
            "--unshare-net",
            "--unshare-pid",
            "--die-with-parent",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
        ]
        if Path("/lib64").exists():
            argv.extend(["--ro-bind", "/lib64", "/lib64"])
        argv.extend(
            [
                "--tmpfs",
                "/tmp",
                "--bind",
                tmpdir,
                "/work",
                "--chdir",
                "/work",
                str(system_python),
                "-I",
                f"/work/{script_path.name}",
            ]
        )
        return argv
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec and sys.platform == "darwin":
        real_tmp = str(Path(tmpdir).resolve()).replace('"', '\\"')
        py_real = str(Path(sys.executable).resolve())
        py_prefix = str(Path(sys.base_prefix).resolve()).replace('"', '\\"')
        profile = (
            "(version 1)(allow default)"
            "(deny network*)"
            "(deny file-write*)"
            f'(allow file-write* (subpath "{real_tmp}"))'
            "(deny file-read-data)"
            f'(allow file-read-data (literal "/")(subpath "/usr")(subpath "/System")'
            f'(subpath "/Library")(subpath "/opt/homebrew")(subpath "/dev")'
            f'(subpath "/private/var/db")(subpath "{py_prefix}")(subpath "{real_tmp}"))'
        )
        return [sandbox_exec, "-p", profile, py_real, "-I", str(script_path)]
    return None


def preflight_python_sandbox() -> None:
    """Verify OS-isolated Python execution works before grading any code task."""
    ok, msg = _run_python_tests("x = 1", "assert x == 1", timeout_s=5.0)
    if not ok:
        raise SandboxUnavailableError(f"Python grading sandbox preflight failed: {msg}")


def _run_python_tests(code: str, test_harness: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Execute model code + harness in an OS-isolated worker and require start & finish sentinels."""
    start_sentinel = f"__QWEN4_WORKER_START_{secrets.token_hex(8)}__"
    done_sentinel = f"__QWEN4_HARNESS_OK_{secrets.token_hex(12)}__"
    combined = (
        f"print({start_sentinel!r}, flush=True)\n"
        f"{code}\n\n"
        f"# --- BENCHMARK TEST HARNESS ---\n"
        f"{textwrap.dedent(test_harness)}\n"
        f"print({done_sentinel!r}, flush=True)\n"
    )
    with tempfile.TemporaryDirectory(prefix="qwen4_eval_") as tmpdir:
        script_path = Path(tmpdir) / "solution_test.py"
        script_path.write_text(combined, encoding="utf-8")
        argv = _build_sandboxed_python_argv(script_path, tmpdir)
        if argv is None:
            raise SandboxUnavailableError(
                "OS sandbox unavailable: require bwrap (Linux) or sandbox-exec (macOS)"
            )
        try:
            proc = subprocess.run(
                argv,
                cwd=tmpdir,
                env={"PATH": ""},
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=lambda: _apply_child_rlimits(timeout_s),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout_s:.1f}s"
        stdout_lines = proc.stdout.splitlines()
        if start_sentinel not in stdout_lines:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            detail = err[-1] if err else f"exit code {proc.returncode}"
            raise SandboxUnavailableError(
                f"sandbox worker failed to start Python runtime: {detail[:200]}"
            )
        if proc.returncode == 0 and done_sentinel in stdout_lines:
            return True, "ok"
        if proc.returncode == 0:
            return False, "harness did not complete (early exit before assertions finished)"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        summary = err[-1] if err else f"exit code {proc.returncode}"
        return False, summary[:200]


def _eval_python_code(task: TaskSpec, content: str) -> EvaluationResult:
    params = task.params
    checks: dict[str, bool] = {}
    notes: list[str] = []

    if not content.strip():
        return EvaluationResult(
            passed=False,
            score=0.0,
            checks={"non_empty": False},
            notes=["empty output"],
        )

    code, fence_count, has_prose_outside = _extract_python_code(content)
    syntax_ok, has_symbol, no_forbidden, sandbox_safe, ast_notes = _ast_check(
        code,
        required_symbol=str(params["required_symbol"]),
        forbidden_calls=[str(c) for c in params.get("forbidden_calls", [])],
    )
    notes.extend(ast_notes)
    checks["syntax_valid"] = syntax_ok
    checks["defines_symbol"] = has_symbol
    checks["sandbox_policy_safe"] = sandbox_safe
    if params.get("forbidden_calls"):
        checks["no_forbidden_calls"] = no_forbidden

    if syntax_ok and has_symbol and sandbox_safe:
        tests_ok, test_msg = _run_python_tests(
            code,
            str(params["test_harness"]),
            timeout_s=float(params.get("timeout_s", 5.0)),
        )
        checks["unit_tests_pass"] = tests_ok
        if not tests_ok:
            notes.append(f"test failure: {test_msg}")
    else:
        checks["unit_tests_pass"] = False

    if params.get("require_no_prose_outside_code"):
        single_clean_fence = fence_count == 1 and not has_prose_outside
        checks["no_extra_prose"] = single_clean_fence
        if fence_count != 1:
            notes.append(f"expected exactly 1 Python code block, got {fence_count}")
        elif has_prose_outside:
            notes.append("extra prose found outside code block")

    for pat_name, pattern in (params.get("required_patterns") or {}).items():
        matched = bool(re.search(str(pattern), content, flags=re.IGNORECASE))
        checks[f"pattern_{pat_name}"] = matched
        if not matched:
            notes.append(f"missing pattern '{pat_name}'")

    score = sum(1 for v in checks.values() if v) / len(checks)
    return EvaluationResult(
        passed=all(checks.values()),
        score=round(score, 4),
        checks=checks,
        notes=notes,
    )


def _eval_logic_exact(task: TaskSpec, content: str) -> EvaluationResult:
    params = task.params
    checks: dict[str, bool] = {}
    notes: list[str] = []

    stripped = content.strip()
    if not stripped:
        return EvaluationResult(
            passed=False,
            score=0.0,
            checks={"non_empty": False},
            notes=["empty output"],
        )

    non_empty_lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    raw_final = non_empty_lines[-1] if non_empty_lines else ""
    final_line = re.sub(r"^(?:\*\*|`|__)+|(?:\*\*|`|__)+$", "", raw_final).strip()

    final_pattern = str(params["final_line_regex"])
    final_ok = bool(re.search(final_pattern, final_line, flags=re.IGNORECASE))
    checks["final_line_match"] = final_ok
    if not final_ok:
        notes.append(f"final line did not match expected answer: {final_line[:100]!r}")

    for name, pattern in (params.get("body_required_regexes") or {}).items():
        ok = bool(re.search(str(pattern), stripped, flags=re.IGNORECASE))
        checks[f"reasoning_{name}"] = ok
        if not ok:
            notes.append(f"missing reasoning step '{name}'")

    for name, pattern in (params.get("forbidden_final_regexes") or {}).items():
        bad = bool(re.search(str(pattern), final_line, flags=re.IGNORECASE))
        checks[f"not_{name}"] = not bad
        if bad:
            notes.append(f"final line triggered forbidden trap '{name}'")

    score = sum(1 for v in checks.values() if v) / len(checks)
    return EvaluationResult(
        passed=all(checks.values()),
        score=round(score, 4),
        checks=checks,
        notes=notes,
    )


def _count_content_words(lines: list[str]) -> int:
    """Count prose words while excluding structural list markers (`- `, `1. `)."""
    cleaned = [re.sub(r"^(?:\d+\.\s+|[-*•]\s+)", "", ln) for ln in lines]
    return len(_WORD_RE.findall("\n".join(cleaned)))


def _eval_strict_constraints(task: TaskSpec, content: str) -> EvaluationResult:
    params = task.params
    checks: dict[str, bool] = {}
    notes: list[str] = []

    stripped = content.strip()
    if not stripped:
        return EvaluationResult(
            passed=False,
            score=0.0,
            checks={"non_empty": False},
            notes=["empty output"],
        )

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    word_count = _count_content_words(lines)

    if "exact_bullets" in params:
        expected_bullets = int(params["exact_bullets"])
        bullet_prefix = str(params.get("bullet_prefix", "-"))
        bullet_re = re.compile(rf"^{re.escape(bullet_prefix)}\s+\S")
        bullet_lines = [ln for ln in lines if bullet_re.match(ln)]
        ok = len(bullet_lines) == expected_bullets and len(lines) == expected_bullets
        checks["exact_bullet_count"] = ok
        if not ok:
            notes.append(
                f"expected {expected_bullets} '{bullet_prefix} ' bullet lines only, "
                f"got {len(bullet_lines)} matching / {len(lines)} lines"
            )

    if "exact_numbered_lines" in params:
        expected_n = int(params["exact_numbered_lines"])
        ok = len(lines) == expected_n and all(
            bool(re.match(rf"^{i}\.\s+\S", lines[i - 1])) for i in range(1, expected_n + 1)
        )
        checks["exact_numbered_lines"] = ok
        if not ok:
            notes.append(f"expected exact sequential lines 1..{expected_n}, got {len(lines)} lines")

    if "line_start_letters" in params:
        letters = [str(ch).upper() for ch in params["line_start_letters"]]
        if len(lines) == len(letters):
            stripped_items = [re.sub(r"^(?:\d+\.|[-*•])\s+", "", ln) for ln in lines]
            actual = [item[0].upper() if item else "" for item in stripped_items]
            ok = actual == letters
        else:
            ok = False
        checks["line_start_letters"] = ok
        if not ok:
            notes.append(f"line starting letters did not match {letters}")

    if "exact_sentences" in params:
        expected_s = int(params["exact_sentences"])
        single_para = len(lines) == 1 and not re.match(r"^(?:#|[-*•]|\d+\.)\s+", lines[0])
        ends_with_period = stripped.endswith(".")
        sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", stripped) if s.strip()]
        no_other_terminal = not any(ch in stripped for ch in ("?", "!"))
        all_end_period = all(s.endswith(".") for s in sentences)
        ok = (
            single_para
            and ends_with_period
            and no_other_terminal
            and all_end_period
            and len(sentences) == expected_s
        )
        checks["exact_sentence_count"] = ok
        if not ok:
            notes.append(
                f"expected single paragraph of {expected_s} period-ended sentences, "
                f"got {len(lines)} line(s) / {len(sentences)} sentence(s)"
            )

    if "max_words" in params:
        max_w = int(params["max_words"])
        ok = word_count <= max_w
        checks["max_words"] = ok
        if not ok:
            notes.append(f"word count {word_count} exceeds max {max_w}")

    if "min_words" in params:
        min_w = int(params["min_words"])
        ok = word_count >= min_w
        checks["min_words"] = ok
        if not ok:
            notes.append(f"word count {word_count} below min {min_w}")

    if "required_language" in params:
        lang = str(params["required_language"]).lower()
        if lang == "fr":
            fr_markers = re.findall(
                r"(?:\b(?:le|la|les|de|du|des|un|une|et|en|est|sont|il|elle|avec|pour|dans|sur|"
                r"qui|que|au|aux|ce|cette|ces|chaque|leur|leurs|ainsi|donc|mais|sans|très|peu|"
                r"même|plus|deux|certains?|évite)\b|\b[ldqnsc]['’][a-zàâçéèêëîïôùûü])",
                stripped,
                flags=re.IGNORECASE,
            )
            en_markers = re.findall(
                r"\b(?:the|and|with|this|that|from|which|into|their|they|have|has|is|are|for)\b",
                stripped,
                flags=re.IGNORECASE,
            )
            es_markers = re.findall(
                r"(?:\b(?:el|las|los|del|cada|para|con|por|una|uno|pero|como|más|también|así|"
                r"futuras?|cálculos?|conserva|claves?|evita|repetir)\b|[¿¡ñáíóú])",
                stripped,
                flags=re.IGNORECASE,
            )
            has_fr_diacritic = bool(re.search(r"[àâçéèêëîïôùûüœ]", stripped, flags=re.IGNORECASE))
            ok = (
                (len(fr_markers) >= 2 or (len(fr_markers) >= 1 and has_fr_diacritic))
                and len(en_markers) == 0
                and len(es_markers) == 0
            )
            checks["required_language_fr"] = ok
            if not ok:
                notes.append(
                    f"French language check failed (fr={len(fr_markers)}, en={len(en_markers)}, es={len(es_markers)})"
                )

    if "forbidden_terms" in params:
        lower = stripped.lower()
        hit_terms = [
            str(term)
            for term in params["forbidden_terms"]
            if re.search(str(term), lower, flags=re.IGNORECASE)
        ]
        ok = len(hit_terms) == 0
        checks["no_forbidden_terms"] = ok
        if not ok:
            notes.append(f"forbidden terms found: {', '.join(hit_terms)}")

    if "required_fact_groups" in params:
        groups: list[list[str]] = params["required_fact_groups"]
        min_groups = int(params.get("min_fact_groups", len(groups)))
        covered = sum(
            1
            for group in groups
            if any(re.search(str(pat), stripped, flags=re.IGNORECASE) for pat in group)
        )
        ok = covered >= min_groups
        checks["fact_coverage"] = ok
        if not ok:
            notes.append(f"covered {covered}/{len(groups)} fact groups (min {min_groups})")

    if "markdown_table" in params:
        spec = params["markdown_table"]
        expected_headers = [str(h).strip().lower() for h in spec["headers"]]
        expected_rows = int(spec["data_rows"])
        all_pipe = all("|" in ln for ln in lines)
        if all_pipe and len(lines) == expected_rows + 2:
            header_cells = [c.strip().lower() for c in lines[0].strip("|").split("|")]
            sep_cells = [c.strip() for c in lines[1].strip("|").split("|")]
            sep_ok = len(sep_cells) == len(expected_headers) and all(
                bool(re.match(r"^:?-{2,}:?$", c)) for c in sep_cells
            )
            parsed_rows = [[c.strip() for c in row.strip("|").split("|")] for row in lines[2:]]
            row_widths_ok = all(len(r) == len(expected_headers) for r in parsed_rows)
            checks["table_only_no_prose"] = True
            checks["table_headers_match"] = header_cells == expected_headers
            checks["table_separator_valid"] = sep_ok
            checks["table_row_count_and_width"] = row_widths_ok
            expected_row_specs: dict[str, list[str]] = spec.get("expected_row_patterns") or {}
            if expected_row_specs:
                by_first_col = {re.sub(r"`", "", r[0]).strip(): r for r in parsed_rows if r}
                row_vals_ok = True
                for key, col_patterns in expected_row_specs.items():
                    row = by_first_col.get(key)
                    if row is None or len(row) != len(col_patterns):
                        row_vals_ok = False
                        notes.append(f"missing or malformed table row for '{key}'")
                        continue
                    for col_idx, pat in enumerate(col_patterns):
                        cell_clean = re.sub(
                            r"^(?:\*\*|__|`|[*_])+|\s*(?:\*\*|__|`|[*_])+$", "", row[col_idx]
                        ).strip()
                        if not re.search(str(pat), cell_clean, flags=re.IGNORECASE):
                            row_vals_ok = False
                            notes.append(f"row '{key}' col {col_idx} did not match '{pat}'")
                checks["table_cell_values_match"] = row_vals_ok
        else:
            checks["table_only_no_prose"] = all_pipe
            checks["table_headers_match"] = False
            checks["table_separator_valid"] = False
            checks["table_row_count_and_width"] = False
            if spec.get("expected_row_patterns"):
                checks["table_cell_values_match"] = False
            notes.append(
                f"expected pure {expected_rows}-row markdown table, got {len(lines)} lines"
            )

    score = sum(1 for v in checks.values() if v) / len(checks)
    return EvaluationResult(
        passed=all(checks.values()),
        score=round(score, 4),
        checks=checks,
        notes=notes,
    )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON object key: {k!r}")
        obj[k] = v
    return obj


def _extract_json(text: str) -> tuple[Any | None, bool, str | None]:
    """Parse JSON from raw text or a single fenced block (rejecting extra fences & duplicate keys)."""
    stripped = text.strip()
    matches = list(_JSON_FENCE_RE.finditer(stripped))
    if matches:
        candidate = matches[0].group(1).strip()
        outside = _JSON_FENCE_RE.sub("", stripped).strip()
        has_extra = len(matches) > 1 or bool(outside)
    else:
        candidate = stripped
        has_extra = False
    try:
        return json.loads(candidate, object_pairs_hook=_reject_duplicate_json_keys), has_extra, None
    except (json.JSONDecodeError, ValueError) as exc:
        return None, has_extra, f"invalid JSON: {exc}"


def _compare_json_structure(actual: Any, expected: Any, path: str = "$") -> list[str]:
    """Strict deep structural & type comparison (distinguishing bool from int, exact strings)."""
    diffs: list[str] = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: expected object, got {type(actual).__name__}"]
        exp_keys = set(expected.keys())
        act_keys = set(actual.keys())
        missing = sorted(exp_keys - act_keys)
        extra = sorted(act_keys - exp_keys)
        if missing:
            diffs.append(f"{path}: missing keys {missing}")
        if extra:
            diffs.append(f"{path}: extra keys {extra}")
        for key in sorted(exp_keys & act_keys):
            diffs.extend(_compare_json_structure(actual[key], expected[key], f"{path}.{key}"))
    elif isinstance(expected, list):
        if not isinstance(actual, list):
            return [f"{path}: expected array, got {type(actual).__name__}"]
        if len(actual) != len(expected):
            return [f"{path}: expected len {len(expected)}, got {len(actual)}"]
        for idx, (a_item, e_item) in enumerate(zip(actual, expected, strict=True)):
            diffs.extend(_compare_json_structure(a_item, e_item, f"{path}[{idx}]"))
    elif isinstance(expected, bool):
        if not isinstance(actual, bool) or actual is not expected:
            diffs.append(f"{path}: expected {expected!r}, got {actual!r}")
    elif isinstance(expected, int):
        if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
            diffs.append(f"{path}: expected int {expected!r}, got {actual!r}")
    elif isinstance(expected, float):
        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or abs(actual - expected) > 1e-6
        ):
            diffs.append(f"{path}: expected float {expected!r}, got {actual!r}")
    elif isinstance(expected, str):
        if not isinstance(actual, str) or actual != expected:
            diffs.append(f"{path}: expected {expected!r}, got {actual!r}")
    else:
        if actual != expected:
            diffs.append(f"{path}: expected {expected!r}, got {actual!r}")
    return diffs


def _eval_json_exact(task: TaskSpec, content: str) -> EvaluationResult:
    params = task.params
    checks: dict[str, bool] = {}
    notes: list[str] = []

    if not content.strip():
        return EvaluationResult(
            passed=False,
            score=0.0,
            checks={"non_empty": False},
            notes=["empty output"],
        )

    parsed, has_extra_prose, err = _extract_json(content)
    checks["valid_json"] = err is None
    if err is not None:
        notes.append(err)
        checks["schema_and_values_match"] = False
        if params.get("require_json_only", True):
            checks["no_extra_prose"] = not has_extra_prose
        score = sum(1 for v in checks.values() if v) / len(checks)
        return EvaluationResult(passed=False, score=round(score, 4), checks=checks, notes=notes)

    if params.get("require_json_only", True):
        checks["no_extra_prose"] = not has_extra_prose
        if has_extra_prose:
            notes.append("extra prose or multiple JSON payloads found")

    expected = params["expected_json"]
    diffs = _compare_json_structure(parsed, expected)
    checks["schema_and_values_match"] = len(diffs) == 0
    notes.extend(diffs[:5])

    score = sum(1 for v in checks.values() if v) / len(checks)
    return EvaluationResult(
        passed=all(checks.values()),
        score=round(score, 4),
        checks=checks,
        notes=notes,
    )


_EVALUATORS = {
    "python_code": _eval_python_code,
    "logic_exact": _eval_logic_exact,
    "strict_constraints": _eval_strict_constraints,
    "json_tool_call": _eval_json_exact,
    "long_context_needle": _eval_json_exact,
}


def evaluate_task(task: TaskSpec, content: str) -> EvaluationResult:
    """Dispatch a model response to the task's deterministic evaluator."""
    fn = _EVALUATORS.get(task.evaluator)
    if fn is None:
        raise ValueError(f"Unknown evaluator: {task.evaluator!r}")
    return fn(task, content)
