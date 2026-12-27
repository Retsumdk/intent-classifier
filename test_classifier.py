"""Tests for the intent classifier.

Every case runs the real classifier; nothing is mocked. The labelled sample at
the bottom is the one that matters: it fails if the lexicon drifts into
overlap, which is the way this kind of classifier rots.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from classifier import Classifier, Result, explain, tokenize

ROOT = Path(__file__).parent


@pytest.fixture(scope="module")
def clf():
    return Classifier()


# --- tokenizing ---------------------------------------------------------

def test_tokenize_keeps_contractions():
    assert tokenize("I don't want it") == ["i", "don't", "want", "it"]


def test_tokenize_strips_punctuation_and_case():
    assert tokenize("REFUND!!! (please)") == ["refund", "please"]


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("...!!??") == []


# --- the everyday paths -------------------------------------------------

def test_refund_is_assigned_with_evidence(clf):
    result = clf.classify("I was charged twice, please refund me")
    assert result.label == "refund_request"
    assert result.decision == "assigned"
    assert result.confidence > 0.9
    features = {e["feature"] for e in result.candidates[0]["evidence"]}
    assert {"refund", "charged twice"} <= features


def test_technical_issue(clf):
    result = clf.classify("the app crashes when I upload a file")
    assert (result.label, result.decision) == ("technical_issue", "assigned")


def test_multiword_phrase_longer_than_two_tokens(clf):
    result = clf.classify("How much does it cost for 50 seats?")
    assert result.label == "sales_inquiry"
    assert result.candidates[0]["evidence"][0]["feature"] == "how much does it cost"


def test_case_and_punctuation_do_not_change_the_label(clf):
    assert clf.classify("REFUND!!!").label == clf.classify("refund").label


# --- matching discipline ------------------------------------------------

def test_overlapping_phrases_are_not_double_counted(clf):
    result = clf.classify("cancel my order")
    features = [e["feature"] for e in result.candidates[0]["evidence"]]
    assert features == ["cancel my order"]


def test_repetition_does_not_change_the_label(clf):
    once = clf.classify("refund")
    twice = clf.classify("refund refund refund refund refund")
    assert once.label == twice.label
    assert twice.candidates[0]["score"] > once.candidates[0]["score"]


def test_specific_phrase_outranks_common_word():
    clf = Classifier({"a": ["cancel"], "b": ["cancel my order"]})
    result = clf.classify("cancel my order")
    assert result.label == "b"


# --- negation -----------------------------------------------------------

def test_negation_removes_the_intent(clf):
    result = clf.classify("I don't want a refund, I just want to cancel my order")
    assert result.label == "cancel_order"
    assert "refund_request" not in {c["intent"] for c in result.candidates}
    assert "refund" not in {e["feature"] for c in result.candidates for e in c["evidence"]}


def test_negated_phrase_is_its_own_feature(clf):
    # "can't log in" is an access problem, not a negation of "log in"
    result = clf.classify("I can't log in, the password reset email never arrives")
    assert (result.label, result.decision) == ("account_access", "assigned")
    negated = [e["negated"] for c in result.candidates for e in c["evidence"]]
    assert not any(negated)


def test_negation_window_is_bounded(clf):
    # the "no" is five tokens away from "refund" and does not reach it
    result = clf.classify("there is no way I would ever ask for a refund")
    assert result.label == "refund_request"


# --- greeting does not outshout substance ------------------------------

def test_greeting_does_not_outrank_a_real_request(clf):
    result = clf.classify("Hi there, my order hasn't arrived yet")
    assert result.label == "track_order"
    assert result.decision == "assigned"


def test_greeting_alone_still_assigns(clf):
    assert clf.classify("hello").label == "greeting"


# --- honest uncertainty -------------------------------------------------

def test_off_topic_is_unknown(clf):
    result = clf.classify("What is the weather in Brooklyn?")
    assert result.decision == "unknown"
    assert result.label == "unknown"
    assert result.candidates == []


def test_empty_text_is_unknown(clf):
    for text in ("", "   ", "????"):
        result = clf.classify(text)
        assert result.decision == "unknown"
        assert result.confidence == 0.0


def test_weak_evidence_is_reported_but_not_committed(clf):
    strict = Classifier(threshold=0.99)
    result = strict.classify("refund")
    assert result.decision == "unknown"
    assert result.candidates[0]["intent"] == "refund_request"


def test_two_intents_tie_is_ambiguous():
    clf = Classifier({"a": ["renew"], "b": ["renew"]})
    result = clf.classify("renew please")
    assert result.decision == "ambiguous"
    assert result.confidence == pytest.approx(0.5)
    assert {c["intent"] for c in result.candidates} == {"a", "b"}


def test_confidence_is_a_share_between_zero_and_one(clf):
    result = clf.classify("cancel my subscription and refund me")
    assert 0.0 < result.confidence <= 1.0
    assert result.decision in {"assigned", "ambiguous"}


def test_candidates_are_sorted_and_capped(clf):
    result = clf.classify("I can't log in, the invoice is wrong, cancel everything", top_k=2)
    scores = [c["score"] for c in result.candidates]
    assert len(result.candidates) == 2
    assert scores == sorted(scores, reverse=True)


def test_deterministic(clf):
    first = clf.classify("please cancel my subscription").as_dict()
    second = clf.classify("please cancel my subscription").as_dict()
    assert first == second


# --- custom lexicons ----------------------------------------------------

def test_add_intent_changes_the_answer():
    clf = Classifier({"refund": ["refund"]})
    assert clf.classify("ship it back").decision == "unknown"
    clf.add_intent("return", ["ship it back"])
    assert clf.classify("ship it back").label == "return"


def test_add_intent_rejects_empty_phrases():
    with pytest.raises(ValueError):
        Classifier({"a": ["x"]}).add_intent("b", ["   "])


def test_from_json(tmp_path):
    path = tmp_path / "intents.json"
    path.write_text(json.dumps({"intents": {"deploy": ["ship to prod", "rollout"]}}))
    clf = Classifier.from_json(str(path))
    assert clf.classify("please rollout tomorrow").label == "deploy"


def test_from_json_rejects_a_list(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(["not", "a", "mapping"]))
    with pytest.raises(ValueError):
        Classifier.from_json(str(path))


# --- surface ------------------------------------------------------------

def test_explain_mentions_the_winning_features(clf):
    text = explain(clf.classify("I was charged twice, please refund me"))
    assert text.startswith("refund_request")
    assert "charged twice" in text


def test_cli_prints_json():
    out = subprocess.run(
        [sys.executable, "classifier.py", "please cancel my subscription"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    payload = json.loads(out.stdout)
    assert payload["label"] == "cancel_order"
    assert payload["decision"] == "assigned"


def test_cli_batch_reads_jsonl():
    out = subprocess.run(
        [sys.executable, "classifier.py", "--batch"],
        cwd=ROOT, input="refund please\nhello\n", capture_output=True, text=True, check=True,
    )
    labels = [json.loads(line)["label"] for line in out.stdout.splitlines()]
    assert labels == ["refund_request", "greeting"]


def test_result_assigned_property():
    assert Result("x", "assigned", 1.0, "x").assigned is True
    assert Result("x", "ambiguous", 0.5, "x").assigned is False


# --- the regression that matters ---------------------------------------

LABELLED = [
    ("hi there", "greeting"),
    ("please cancel my subscription", "cancel_order"),
    ("I want a refund for the duplicate charge", "refund_request"),
    ("where is my order? it hasn't arrived", "track_order"),
    ("the app crashes when I upload a file", "technical_issue"),
    ("I can't log in to my account", "account_access"),
    ("send me the invoice for March", "billing_question"),
    ("what does the enterprise plan cost?", "sales_inquiry"),
    ("I am extremely disappointed with this service", "complaint"),
    ("thanks, this works perfectly", "praise"),
    ("what is the weather in brooklyn", "unknown"),
    ("write me a poem about the sea", "unknown"),
]


def test_labelled_sample(clf):
    wrong = []
    for text, expected in LABELLED:
        result = clf.classify(text)
        if expected == "unknown":
            good = result.decision == "unknown"
        else:
            good = result.label == expected and result.decision == "assigned"
        if not good:
            wrong.append(f"{text!r} -> {result.label}/{result.decision}, wanted {expected}")
    assert not wrong, "misclassified: " + "; ".join(wrong)
