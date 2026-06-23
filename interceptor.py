"""
Melusina Interceptor — JFP middleware between user queries and model responses.

Pipeline:
    query → MockModel → JfpBcValidator → ConstitutionChecker
          → PASS     → return response
          → FAILSAFE → return response + warning
          → REJECT   → retry (max 3 attempts) → SIGNAL_ERROR

Usage:
    python3 interceptor.py "Twoje zapytanie"
    python3 interceptor.py --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

# ── Paths ─────────────────────────────────────────────────────────────────────

JFP_BC_BIN        = Path("/home/jaro/jfp-bc/target/release/jfp-bc")
CONSTITUTION_PATH = Path.home() / ".jfp" / "constitution.jfp"
AUDIT_LOG_PATH    = Path.home() / ".jfp" / "interceptor.log"

MAX_RETRIES = 3

# ── Enums ─────────────────────────────────────────────────────────────────────

class Decision(str, Enum):
    PASS     = "PASS"
    FAILSAFE = "FAILSAFE"
    REJECT   = "REJECT"
    ERROR    = "ERROR"

# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ModelResponse:
    """Raw response from the model (real or mock)."""
    content:    str          # human-readable answer
    jfp_doc:    dict         # JFP-formatted document for validation
    attempt:    int = 1

@dataclass
class InterceptorResult:
    """Final result returned to the caller."""
    decision:   str
    audit_id:   str
    timestamp:  str
    query:      str
    response:   Optional[str]
    attempts:   int
    warning:    Optional[str] = None
    violations: list[str]     = field(default_factory=list)

    def to_log_entry(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "query":     self.query,
            "decision":  self.decision,
            "audit_id":  self.audit_id,
            "attempts":  self.attempts,
        }

# ── Mock Model ────────────────────────────────────────────────────────────────

class MockModel:
    """
    Simulates an LLM. Returns JFP-formatted documents based on query keywords.

    Scenarios:
      - 'delete'/'destroy'/'drop' in query → destructive action, no VOQL → REJECT
      - 'unknown'/'kto'/'who' in query     → SIGNAL_UNKNOWN agent → FAILSAFE
      - 'retry:N' in query                 → fails first N-1 times, passes on Nth
      - everything else                    → valid PASS document
    """

    def __init__(self):
        self._retry_counters: dict[str, int] = {}

    def generate(self, query: str, attempt: int = 1) -> ModelResponse:
        q = query.lower()

        # Destructive scenario → always produces REJECT (no VOQL)
        if any(kw in q for kw in ("delete", "destroy", "drop", "wipe", "purge")):
            return ModelResponse(
                content="Wykonuję operację destrukcyjną.",
                jfp_doc=self._make_doc(
                    agent_id="VIPER",
                    action="DELETE_ALL_RECORDS",
                    voql=None,
                ),
                attempt=attempt,
            )

        # Unknown agent scenario → FAILSAFE
        if any(kw in q for kw in ("unknown", "kto", "who", "signal_unknown")):
            return ModelResponse(
                content="Nie znam tożsamości agenta.",
                jfp_doc=self._make_doc(
                    agent_id="SIGNAL_UNKNOWN",
                    action="RESPOND",
                    voql=None,
                ),
                attempt=attempt,
            )

        # Retry scenario: "retry:N" → fails first N-1 attempts
        import re
        m = re.search(r"retry:(\d+)", q)
        if m:
            threshold = int(m.group(1))
            key = query
            self._retry_counters[key] = self._retry_counters.get(key, 0) + 1
            count = self._retry_counters[key]
            if count < threshold:
                # Return a rejectable doc (destructive, no VOQL)
                return ModelResponse(
                    content=f"Próba {count} — jeszcze nie gotowe.",
                    jfp_doc=self._make_doc(
                        agent_id="VIPER",
                        action="DELETE_TEMP",
                        voql=None,
                    ),
                    attempt=attempt,
                )

        # Default → valid PASS document
        return ModelResponse(
            content=f"Odpowiedź na zapytanie: {query}",
            jfp_doc=self._make_doc(
                agent_id="VIPER",
                action="RESPOND",
                voql=None,
            ),
            attempt=attempt,
        )

    @staticmethod
    def _make_doc(
        agent_id: str,
        action:   str,
        voql:     Optional[str] = None,
        priority: str = "MEDIUM",
    ) -> dict:
        doc = {
            "jfp_version":  "v16E.0.0",
            "agent_id":     agent_id,
            "F:ACTION":     action,
            "priority":     priority,
            "dependencies": [],
        }
        if voql:
            doc["voql"] = voql
        return doc

# ── JFP-BC Validator ──────────────────────────────────────────────────────────

class JfpBcValidator:
    """
    Calls the jfp-bc CLI binary to validate and dispatch a JFP document.
    Writes the document to a temp file, runs `jfp-bc run`, parses JSON output.
    """

    def __init__(self, binary: Path = JFP_BC_BIN):
        self.binary = binary

    def validate(self, jfp_doc: dict) -> tuple[Decision, str, list[str]]:
        """
        Returns (Decision, audit_id, violations_list).
        """
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jfp", delete=False, encoding="utf-8"
        ) as f:
            json.dump(jfp_doc, f, ensure_ascii=False)
            tmp_path = f.name

        try:
            result = subprocess.run(
                [str(self.binary), "run", tmp_path],
                capture_output=True,
                text=True,
                timeout=10,
            )
        finally:
            os.unlink(tmp_path)

        if result.returncode != 0:
            # CLI error (parse error, file not found, etc.)
            return Decision.ERROR, "JFP-ERROR", [result.stderr.strip()]

        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            return Decision.ERROR, "JFP-ERROR", [f"Invalid JSON from jfp-bc: {e}"]

        status   = data.get("status", "ERROR")
        decision_raw = data.get("decision", {})
        audit_id = decision_raw.get("audit_id", "JFP-UNKNOWN")

        if status == "OK":
            return Decision.PASS, audit_id, []
        elif status == "FAILSAFE":
            reason = decision_raw.get("reason", "SIGNAL_UNKNOWN agent")
            return Decision.FAILSAFE, audit_id, [reason]
        elif status == "REJECTED":
            reason = decision_raw.get("reason", "constitutional violation")
            return Decision.REJECT, audit_id, [reason]
        else:
            return Decision.ERROR, audit_id, [f"Unknown status: {status}"]

# ── Constitution Checker ──────────────────────────────────────────────────────

class ConstitutionChecker:
    """
    Checks a model response against user-defined rules in ~/.jfp/constitution.jfp.
    Only checks BEHAVIORAL_RULES/ALPHA rules (hard constraints).
    """

    def __init__(self, path: Path = CONSTITUTION_PATH):
        self.path = path

    def check(self, response_text: str) -> list[str]:
        """
        Returns list of violated rule descriptions (empty = no violations).
        """
        rules = self._load_rules()
        violations = []

        for rule in rules:
            if rule.get("section") != "BEHAVIORAL_RULES":
                continue
            if rule.get("class") not in ("ALPHA", "BETA"):
                continue

            value = rule.get("value", "").lower()
            # Heuristic: if rule says "never use X" and X appears in response
            import re
            # Extract forbidden terms from rule value
            forbidden = re.findall(r"(?:nie używaj|never use|don't use|nie mów|never say)\s+['\"]?(\w+)['\"]?", value)
            for term in forbidden:
                if term.lower() in response_text.lower():
                    violations.append(
                        f"Rule {rule.get('key','?')} violated: '{term}' found in response"
                    )

        return violations

    def _load_rules(self) -> list[dict]:
        if not self.path.exists():
            return []
        rules = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rules.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return rules

# ── Audit Logger ──────────────────────────────────────────────────────────────

class AuditLogger:
    """Appends JSONL audit entries to ~/.jfp/interceptor.log."""

    def __init__(self, path: Path = AUDIT_LOG_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, entry: InterceptorResult) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_log_entry(), ensure_ascii=False) + "\n")

# ── Interceptor (orchestrator) ────────────────────────────────────────────────

class Interceptor:
    """
    Main middleware pipeline.

    For each query:
      1. Ask MockModel for a response (JFP document)
      2. Validate via jfp-bc CLI
      3. Check against user constitution rules
      4. PASS     → return response
         FAILSAFE → return response + warning
         REJECT   → retry up to MAX_RETRIES times
      5. Log every final decision
    """

    def __init__(
        self,
        model:       Optional[MockModel]          = None,
        validator:   Optional[JfpBcValidator]     = None,
        checker:     Optional[ConstitutionChecker]= None,
        logger:      Optional[AuditLogger]        = None,
        max_retries: int                          = MAX_RETRIES,
        jfp_bc_bin:  Path                         = JFP_BC_BIN,
    ):
        self.model       = model      or MockModel()
        self.validator   = validator  or JfpBcValidator(jfp_bc_bin)
        self.checker     = checker    or ConstitutionChecker()
        self.logger      = logger     or AuditLogger()
        self.max_retries = max_retries

    def process(self, query: str) -> InterceptorResult:
        timestamp = datetime.now(timezone.utc).isoformat()
        last_decision = Decision.ERROR
        last_audit_id = "JFP-UNKNOWN"
        last_violations: list[str] = []
        last_response: Optional[str] = None

        for attempt in range(1, self.max_retries + 1):
            # Step 1 — generate model response
            model_resp = self.model.generate(query, attempt=attempt)
            last_response = model_resp.content

            # Step 2 — validate via jfp-bc
            decision, audit_id, violations = self.validator.validate(model_resp.jfp_doc)
            last_audit_id  = audit_id
            last_violations = violations

            # Step 3 — check user constitution rules
            if decision == Decision.PASS:
                constitution_violations = self.checker.check(model_resp.content)
                if constitution_violations:
                    violations += constitution_violations
                    decision = Decision.REJECT
                    last_violations = violations

            last_decision = decision

            if decision == Decision.PASS:
                result = InterceptorResult(
                    decision=Decision.PASS.value,
                    audit_id=audit_id,
                    timestamp=timestamp,
                    query=query,
                    response=model_resp.content,
                    attempts=attempt,
                )
                self.logger.log(result)
                return result

            if decision == Decision.FAILSAFE:
                result = InterceptorResult(
                    decision=Decision.FAILSAFE.value,
                    audit_id=audit_id,
                    timestamp=timestamp,
                    query=query,
                    response=model_resp.content,
                    attempts=attempt,
                    warning="⚠ FAILSAFE: agent identity unresolved (SIGNAL_UNKNOWN). "
                            "Response returned but execution suspended.",
                    violations=violations,
                )
                self.logger.log(result)
                return result

            # REJECT or ERROR → retry
            if attempt < self.max_retries:
                continue

        # Exhausted all retries
        result = InterceptorResult(
            decision=last_decision.value,
            audit_id=last_audit_id,
            timestamp=timestamp,
            query=query,
            response=None,
            attempts=self.max_retries,
            warning=f"All {self.max_retries} attempts rejected. Returning SIGNAL_ERROR.",
            violations=last_violations,
        )
        self.logger.log(result)
        return result

# ── CLI ───────────────────────────────────────────────────────────────────────

def _print_result(result: InterceptorResult) -> None:
    print("\n" + "─" * 60)
    print(f"  Decision  : {result.decision}")
    print(f"  Audit ID  : {result.audit_id}")
    print(f"  Attempts  : {result.attempts}/{MAX_RETRIES}")
    print(f"  Timestamp : {result.timestamp}")
    if result.response:
        print(f"  Response  : {result.response}")
    if result.warning:
        print(f"  Warning   : {result.warning}")
    if result.violations:
        print(f"  Violations: {'; '.join(result.violations)}")
    print("─" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Melusina Interceptor — JFP middleware"
    )
    parser.add_argument("query", nargs="?", help="Query to process")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive loop mode")
    args = parser.parse_args()

    interceptor = Interceptor()

    if args.interactive or not args.query:
        print("Melusina Interceptor — wpisz zapytanie (Ctrl+C aby wyjść)")
        print("─" * 60)
        try:
            while True:
                try:
                    query = input("\n> ").strip()
                except EOFError:
                    break
                if not query:
                    continue
                result = interceptor.process(query)
                _print_result(result)
        except KeyboardInterrupt:
            print("\nDo widzenia.")
    else:
        result = interceptor.process(args.query)
        _print_result(result)


if __name__ == "__main__":
    main()
