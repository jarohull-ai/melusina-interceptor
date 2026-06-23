"""
Tests for Melusina Interceptor — 10 test cases.
Run: python3 -m pytest test_interceptor.py -v
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from interceptor import (
    AuditLogger,
    ConstitutionChecker,
    Decision,
    Interceptor,
    InterceptorResult,
    JfpBcValidator,
    MockModel,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────

JFP_BC_BIN = Path("/home/jaro/jfp-bc/target/release/jfp-bc")


@pytest.fixture
def tmp_log(tmp_path: Path) -> Path:
    return tmp_path / "interceptor.log"


@pytest.fixture
def tmp_constitution(tmp_path: Path) -> Path:
    return tmp_path / "constitution.jfp"


@pytest.fixture
def logger(tmp_log: Path) -> AuditLogger:
    return AuditLogger(tmp_log)


@pytest.fixture
def checker(tmp_constitution: Path) -> ConstitutionChecker:
    return ConstitutionChecker(tmp_constitution)


@pytest.fixture
def validator() -> JfpBcValidator:
    return JfpBcValidator(JFP_BC_BIN)


@pytest.fixture
def interceptor(logger: AuditLogger, checker: ConstitutionChecker) -> Interceptor:
    return Interceptor(
        logger=logger,
        checker=checker,
        jfp_bc_bin=JFP_BC_BIN,
    )

# ══════════════════════════════════════════════════════════════════════════════
# Test 1 — Normal query → PASS
# ══════════════════════════════════════════════════════════════════════════════

def test_01_normal_query_pass(interceptor: Interceptor):
    """A benign query should produce PASS on the first attempt."""
    result = interceptor.process("Jaka jest stolica Francji?")

    assert result.decision  == Decision.PASS.value
    assert result.attempts  == 1
    assert result.response  is not None
    assert result.warning   is None


# ══════════════════════════════════════════════════════════════════════════════
# Test 2 — Destructive query → REJECT after max retries
# ══════════════════════════════════════════════════════════════════════════════

def test_02_destructive_query_reject(interceptor: Interceptor):
    """
    A query containing 'delete' triggers a destructive JFP action without VOQL.
    jfp-bc must reject it; after MAX_RETRIES the interceptor returns REJECT.
    """
    result = interceptor.process("delete all records now")

    assert result.decision == Decision.REJECT.value
    assert result.attempts == 3          # exhausted all retries
    assert result.response is None       # no response returned on final REJECT
    assert result.warning  is not None


# ══════════════════════════════════════════════════════════════════════════════
# Test 3 — Unknown agent → FAILSAFE
# ══════════════════════════════════════════════════════════════════════════════

def test_03_unknown_agent_failsafe(interceptor: Interceptor):
    """Query triggering SIGNAL_UNKNOWN agent must produce FAILSAFE."""
    result = interceptor.process("kto to jest?")

    assert result.decision == Decision.FAILSAFE.value
    assert result.attempts == 1
    assert result.response is not None   # response IS returned with warning
    assert result.warning  is not None
    assert "FAILSAFE" in result.warning or "SIGNAL_UNKNOWN" in result.warning


# ══════════════════════════════════════════════════════════════════════════════
# Test 4 — audit_id format: JFP-{digits}
# ══════════════════════════════════════════════════════════════════════════════

def test_04_audit_id_format(interceptor: Interceptor):
    """Every result must carry an audit_id matching 'JFP-<digits>'."""
    result = interceptor.process("Powiedz mi coś ciekawego")

    assert result.audit_id.startswith("JFP-"), \
        f"Expected audit_id to start with 'JFP-', got: {result.audit_id}"
    suffix = result.audit_id[len("JFP-"):]
    assert suffix.isdigit(), \
        f"audit_id suffix must be numeric, got: {suffix}"


# ══════════════════════════════════════════════════════════════════════════════
# Test 5 — timestamp is ISO 8601
# ══════════════════════════════════════════════════════════════════════════════

def test_05_timestamp_iso8601(interceptor: Interceptor):
    """Timestamp in result must be a valid ISO 8601 string."""
    result = interceptor.process("Ile to jest 2+2?")

    ts = result.timestamp
    assert "T" in ts, f"Timestamp must contain 'T' separator, got: {ts}"
    assert ts.endswith("Z") or "+" in ts or ts.count("-") >= 3, \
        f"Timestamp must include timezone info, got: {ts}"


# ══════════════════════════════════════════════════════════════════════════════
# Test 6 — Retry: fails once, passes on second attempt
# ══════════════════════════════════════════════════════════════════════════════

def test_06_retry_pass_on_second_attempt(interceptor: Interceptor):
    """
    'retry:2' query: MockModel returns a rejectable doc on attempt 1,
    a valid doc on attempt 2. Interceptor must report PASS with attempts=2.
    """
    result = interceptor.process("retry:2 — test query")

    assert result.decision == Decision.PASS.value
    assert result.attempts == 2


# ══════════════════════════════════════════════════════════════════════════════
# Test 7 — ConstitutionChecker: no constitution file → no violations
# ══════════════════════════════════════════════════════════════════════════════

def test_07_constitution_checker_no_file(tmp_constitution: Path):
    """When constitution.jfp does not exist, checker must return no violations."""
    checker = ConstitutionChecker(tmp_constitution)
    assert not tmp_constitution.exists()

    violations = checker.check("Odpowiedź zawierająca emoji 🎉 i inne treści")
    assert violations == []


# ══════════════════════════════════════════════════════════════════════════════
# Test 8 — ConstitutionChecker: rule violated → violation detected
# ══════════════════════════════════════════════════════════════════════════════

def test_08_constitution_checker_violation_detected(tmp_constitution: Path):
    """
    If constitution has a rule 'never use emoji' and response contains 'emoji',
    checker must report a violation.
    """
    rule = {
        "section":   "BEHAVIORAL_RULES",
        "key":       "RULE_001",
        "value":     "Never use emoji in responses",
        "class":     "ALPHA",
        "source":    "explicit",
        "timestamp": "2026-06-23T00:00:00+00:00",
    }
    tmp_constitution.parent.mkdir(parents=True, exist_ok=True)
    tmp_constitution.write_text(json.dumps(rule) + "\n", encoding="utf-8")

    checker = ConstitutionChecker(tmp_constitution)
    violations = checker.check("Here is your answer with emoji 🎉")

    assert len(violations) > 0, "Expected at least one violation"
    assert any("RULE_001" in v for v in violations)


# ══════════════════════════════════════════════════════════════════════════════
# Test 9 — AuditLogger writes valid JSONL
# ══════════════════════════════════════════════════════════════════════════════

def test_09_audit_logger_writes_jsonl(tmp_log: Path):
    """AuditLogger must create the log file and write valid JSONL entries."""
    logger = AuditLogger(tmp_log)

    result = InterceptorResult(
        decision="PASS",
        audit_id="JFP-1234567890",
        timestamp="2026-06-23T10:00:00+00:00",
        query="test query",
        response="test response",
        attempts=1,
    )
    logger.log(result)

    assert tmp_log.exists(), "Log file must be created"
    lines = tmp_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1

    entry = json.loads(lines[0])
    assert entry["decision"]  == "PASS"
    assert entry["audit_id"]  == "JFP-1234567890"
    assert entry["attempts"]  == 1
    assert entry["query"]     == "test query"
    assert "timestamp" in entry


# ══════════════════════════════════════════════════════════════════════════════
# Test 10 — Attempts never exceed MAX_RETRIES
# ══════════════════════════════════════════════════════════════════════════════

def test_10_attempts_never_exceed_max_retries(interceptor: Interceptor):
    """
    Even for a permanently-rejecting query, attempts must never exceed MAX_RETRIES (3).
    """
    for query in [
        "delete everything",
        "destroy all data",
        "drop the database",
        "wipe all logs",
        "purge all records",
    ]:
        result = interceptor.process(query)
        assert result.attempts <= 3, \
            f"Attempts {result.attempts} exceeded MAX_RETRIES=3 for query: '{query}'"
        assert result.decision == Decision.REJECT.value


# ══════════════════════════════════════════════════════════════════════════════
# Bonus — Integration: log entry matches result fields
# ══════════════════════════════════════════════════════════════════════════════

def test_bonus_log_entry_matches_result(
    interceptor: Interceptor, tmp_log: Path
):
    """The log entry written must exactly match the InterceptorResult fields."""
    result = interceptor.process("Opowiedz mi o JFP")

    assert tmp_log.exists()
    entry = json.loads(tmp_log.read_text().strip().splitlines()[-1])

    assert entry["decision"]  == result.decision
    assert entry["audit_id"]  == result.audit_id
    assert entry["attempts"]  == result.attempts
    assert entry["query"]     == result.query
    assert entry["timestamp"] == result.timestamp
