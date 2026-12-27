"""Deterministic intent classification from weighted phrase evidence.

Zero dependencies, no model to download, no randomness. Every label comes with
the phrases that produced it, and a decision that is not clearly better than its
runner-up is reported as ambiguous instead of guessed.

    from classifier import Classifier

    clf = Classifier()
    result = clf.classify("I was charged twice, please refund me")
    result.label       # "refund_request"
    result.decision    # "assigned" | "ambiguous" | "unknown"
    result.candidates  # [{"intent": ..., "score": ..., "evidence": [...]}, ...]
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NEGATORS = frozenset(
    {"not", "no", "never", "none", "without", "neither", "nor",
     "don't", "doesn't", "didn't", "isn't", "wasn't", "can't", "cannot", "won't"}
)
UNKNOWN = "unknown"
MULTIWORD_BONUS = 1.5


DEFAULT_INTENTS: Dict[str, List[str]] = {
    "greeting": [
        "hello", "hi", "hey", "howdy", "greetings",
        "good morning", "good afternoon", "good evening",
    ],
    "goodbye": [
        "bye", "goodbye", "see you", "talk later", "that's all", "signing off",
    ],
    "refund_request": [
        "refund", "money back", "reimburse", "charge back", "charged twice",
        "double charged", "overcharged", "return the money",
    ],
    "cancel_order": [
        "cancel", "cancel my order", "cancel subscription", "cancel my account",
        "stop the subscription", "unsubscribe", "end my plan", "terminate my account",
    ],
    "track_order": [
        "track", "tracking number", "shipping status", "delivery status",
        "where is my order", "hasn't arrived", "not arrived", "still waiting",
        "when will it arrive", "delivery update",
    ],
    "technical_issue": [
        "error", "bug", "crash", "crashes", "keeps crashing", "broken", "exception",
        "stack trace", "timeout", "timed out", "not working", "doesn't work",
        "fails to load", "won't load", "won't start", "not loading", "freezes",
        "glitch", "blank screen",
    ],
    "account_access": [
        "log in", "login", "sign in", "password", "reset password", "locked out",
        "two factor", "2fa", "verify my email", "account locked", "login fails",
        "magic link", "can't log in", "cannot log in", "can't sign in",
        "locked out of my account",
    ],
    "billing_question": [
        "invoice", "billing", "receipt", "vat", "tax", "payment method",
        "update my card", "statement", "charge on my card", "billing address",
    ],
    "sales_inquiry": [
        "pricing", "price", "quote", "enterprise plan", "demo", "free trial",
        "discount", "volume license", "how much does it cost", "talk to sales",
        "seat count", "annual plan",
    ],
    "complaint": [
        "disappointed", "unacceptable", "terrible", "worst", "angry", "frustrated",
        "complaint", "escalate", "speak to a manager", "poor service", "fed up",
    ],
    "praise": [
        "thank you", "thanks", "great job", "love it", "excellent", "amazing",
        "works perfectly", "best support", "well done",
    ],
}

# Conversational scaffolding co-occurs with everything ("hi, my order hasn't
# arrived"), so it only wins when nothing substantive is present.
DEFAULT_SALIENCE: Dict[str, float] = {"greeting": 0.6, "goodbye": 0.6}


@dataclass
class Match:
    """One lexicon phrase found in the text."""

    feature: str
    weight: float
    start: int
    negated: bool

    @property
    def contribution(self) -> float:
        return -self.weight if self.negated else self.weight

    def as_dict(self) -> dict:
        return {"feature": self.feature, "weight": round(self.weight, 4),
                "negated": self.negated, "at": self.start}


@dataclass
class Result:
    """A classification, with the reasoning kept intact."""

    label: str
    decision: str
    confidence: float
    text: str
    candidates: List[dict] = field(default_factory=list)

    @property
    def assigned(self) -> bool:
        return self.decision == "assigned"

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "decision": self.decision,
            "confidence": round(self.confidence, 4),
            "text": self.text,
            "candidates": self.candidates,
        }


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens; apostrophes are kept so `don't` stays one token."""
    return TOKEN_RE.findall(text.lower())


def _phrases(intent_phrases: Iterable[str]) -> List[Tuple[str, ...]]:
    seen, out = set(), []
    for phrase in intent_phrases:
        tokens = tuple(tokenize(phrase))
        if tokens and tokens not in seen:
            seen.add(tokens)
            out.append(tokens)
    return out


class Classifier:
    """Phrase-evidence classifier over a named-intent lexicon.

    Scoring. Each phrase is a feature. A feature's weight is its inverse
    document frequency across intents, so a word most intents understand counts
    for little and a word only one intent knows ("refund", "2fa") counts for a
    lot. A multi-word feature is worth `MULTIWORD_BONUS` times its weight,
    because specificity is the signal.

    Matching is greedy leftmost-longest over the tokens, and a token consumed by
    a phrase cannot also feed a shorter one: "cancel my order" is one feature,
    not three, and "can't log in" is a phrase in its own right rather than a
    negation of "log in".

    Saturation. Evidence is passed through `1 - exp(-evidence / saturation)`, so
    one decisive phrase already means something, a second and third add steadily
    less, and no intent reaches certainty. The sum is deliberately *not* divided
    by the size of the intent's lexicon: an intent with fourteen phrases is not
    fourteen times less likely to be meant, and normalising by it would drown
    every single-phrase match.

    Decision. `assigned` only when the winner clears `threshold` and beats the
    runner-up by `margin` of its own score. Otherwise the result is `ambiguous`
    (the best candidate is still reported, because "refund or cancel" is real
    information) or `unknown`.
    """

    def __init__(
        self,
        intents: Optional[Dict[str, Sequence[str]]] = None,
        threshold: float = 0.25,
        margin: float = 0.15,
        negation_window: int = 3,
        salience: Optional[Dict[str, float]] = None,
        saturation: float = 1.6,
    ) -> None:
        self.threshold = threshold
        self.margin = margin
        self.negation_window = negation_window
        self.saturation = saturation
        self.salience = dict(DEFAULT_SALIENCE if salience is None else salience)
        self._lexicon: Dict[str, List[Tuple[str, ...]]] = {}
        self._index: Dict[Tuple[str, ...], List[str]] = {}
        self._weights: Dict[str, Dict[Tuple[str, ...], float]] = {}
        self._lengths: List[int] = []
        for name, phrases in (intents or DEFAULT_INTENTS).items():
            parsed = _phrases(phrases)
            if parsed:
                self._lexicon[name] = parsed
        self._reindex()

    # -- building ---------------------------------------------------------

    def add_intent(self, name: str, phrases: Sequence[str]) -> "Classifier":
        """Add (or extend) an intent. Calling it twice adds to the same intent."""
        parsed = _phrases(phrases)
        if not parsed:
            raise ValueError(f"intent {name!r} needs at least one non-empty phrase")
        bucket = self._lexicon.setdefault(name, [])
        for tokens in parsed:
            if tokens not in bucket:
                bucket.append(tokens)
        self._reindex()
        return self

    def _reindex(self) -> None:
        self._index = {}
        for name, phrases in self._lexicon.items():
            for tokens in phrases:
                self._index.setdefault(tokens, []).append(name)
        self._lengths = sorted({len(tokens) for tokens in self._index}, reverse=True)
        n = max(len(self._lexicon), 1)
        self._weights = {}
        for name, phrases in self._lexicon.items():
            table: Dict[Tuple[str, ...], float] = {}
            for tokens in phrases:
                df = len(self._index[tokens])
                weight = math.log(1.0 + n / df)
                if len(tokens) > 1:
                    weight *= MULTIWORD_BONUS
                table[tokens] = weight
            self._weights[name] = table

    @classmethod
    def from_json(cls, path: str, **kwargs) -> "Classifier":
        """Load intents from `{"name": ["phrase", ...]}` or `{"intents": {...}}`."""
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        intents = payload.get("intents", payload) if isinstance(payload, dict) else payload
        if not isinstance(intents, dict):
            raise ValueError("intent file must map intent names to phrase lists")
        return cls(dict(intents), **kwargs)

    # -- matching ---------------------------------------------------------

    def _matches(self, tokens: Sequence[str]) -> Dict[str, List[Match]]:
        found: Dict[str, List[Match]] = {}
        position, n = 0, len(tokens)
        while position < n:
            chosen: Optional[Tuple[str, ...]] = None
            for size in self._lengths:
                if position + size > n:
                    continue
                candidate = tuple(tokens[position:position + size])
                if candidate in self._index:
                    chosen = candidate
                    break
            if chosen is None:
                position += 1
                continue
            window = tokens[max(0, position - self.negation_window):position]
            negated = any(token in NEGATORS for token in window)
            feature = " ".join(chosen)
            for intent in self._index[chosen]:
                found.setdefault(intent, []).append(
                    Match(feature, self._weights[intent][chosen], position, negated)
                )
            position += len(chosen)
        return found

    # -- classifying ------------------------------------------------------

    def _saturate(self, evidence: float) -> float:
        """Bound evidence into (0, 1) without letting volume decide the winner."""
        return 1.0 - math.exp(-evidence / self.saturation)

    def score(self, text: str) -> Dict[str, float]:
        """Every intent with positive evidence, sorted best first."""
        matches = self._matches(tokenize(text or ""))
        scores = {}
        for intent, found in matches.items():
            evidence = sum(m.contribution for m in found)
            if evidence > 0:
                scores[intent] = self._saturate(evidence) * self.salience.get(intent, 1.0)
        return dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])))

    def classify(self, text: str, top_k: int = 3) -> Result:
        tokens = tokenize(text or "")
        matches = self._matches(tokens) if tokens else {}
        scored: List[Tuple[str, float, List[Match]]] = []
        for intent, found in matches.items():
            evidence = sum(m.contribution for m in found)
            if evidence > 0:
                value = self._saturate(evidence) * self.salience.get(intent, 1.0)
                scored.append((intent, value, found))
        scored.sort(key=lambda row: (-row[1], row[0]))

        if not scored:
            return Result(UNKNOWN, "unknown", 0.0, text, [])

        top_intent, top_score, top_matches = scored[0]
        total = sum(score for _, score, _ in scored)
        confidence = top_score / total if total else 0.0
        second = scored[1][1] if len(scored) > 1 else 0.0
        candidates = [
            {
                "intent": intent,
                "score": round(score, 4),
                "evidence": [m.as_dict() for m in sorted(found, key=lambda m: m.start)],
            }
            for intent, score, found in scored[:max(1, top_k)]
        ]

        if top_score < self.threshold:
            return Result(UNKNOWN, "unknown", confidence, text, candidates)
        if (top_score - second) / top_score < self.margin:
            return Result(top_intent, "ambiguous", confidence, text, candidates)
        return Result(top_intent, "assigned", confidence, text, candidates)


def explain(result: Result) -> str:
    """Human-readable explanation, one line per candidate."""
    if result.decision == "unknown":
        head = f"unknown — nothing cleared the threshold ({len(result.candidates)} weak candidate(s))"
    else:
        head = f"{result.label} ({result.decision}, confidence {result.confidence:.2f})"
    lines = [head]
    for cand in result.candidates:
        features = ", ".join(
            ("not " if e["negated"] else "") + e["feature"] for e in cand["evidence"]
        ) or "—"
        lines.append(f"  {cand['intent']:<18} {cand['score']:.3f}  {features}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="classifier.py", description="Classify a line of text into a named intent."
    )
    parser.add_argument("text", nargs="*", help="text to classify (stdin if omitted)")
    parser.add_argument("--intents", help="JSON file mapping intent names to phrase lists")
    parser.add_argument("--top", type=int, default=3, help="candidates to report (default 3)")
    parser.add_argument("--batch", action="store_true", help="classify every stdin line as JSONL")
    parser.add_argument("--explain", action="store_true", help="print evidence, not JSON")
    args = parser.parse_args(argv)

    clf = Classifier.from_json(args.intents) if args.intents else Classifier()

    if args.batch:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            print(json.dumps(clf.classify(line, top_k=args.top).as_dict(), ensure_ascii=False))
        return 0

    text = " ".join(args.text) or sys.stdin.read().strip()
    if not text:
        parser.error("no text to classify")
    result = clf.classify(text, top_k=args.top)
    print(explain(result) if args.explain else json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
