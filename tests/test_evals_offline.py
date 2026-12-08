"""
Regression gate for the zero-API parts of the eval harness
(app/evals/evaluation.py). Runs in CI on every push: no LLM, OCR or
embedding calls, only the local SQLite database seeded from the sample data.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the default SQLite path is relative to the repo root

from app.evals import evaluation  # noqa: E402


def setup_module():
    evaluation.seed()


def test_decision_rules_cover_full_input_space():
    r = evaluation.eval_decision_rule_coverage()
    assert r["decision_cases"] == 24
    assert r["decision_rule_coverage"] == 1.0


def test_verification_catches_every_single_field_corruption():
    r = evaluation.eval_verification_at_scale(n=30)
    assert r["verification_accuracy_at_scale"] == 1.0


def test_seizure_keeps_total_balance_invariant():
    r = evaluation.eval_financial_invariant_repeated(n=20)
    assert r["reconciliation_pass_rate"] == 1.0
