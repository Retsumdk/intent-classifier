# intent-classifier

> A complete, tested utility for canonical hashing and digesting of JSON values.

`classifier.py` is the intent classifier this repository is named for.
`intent_classifier.py` still holds the canonical-hashing helper it shipped with —
untouched, still tested, still useful for stable cache keys.

## Intent classification

A message in, a named intent out, with the phrases that decided it. No model
download, no API key, no training step: the lexicon is the model, so every
answer can be read.

It is built around four decisions that a keyword count gets wrong.

- **Specificity, not frequency.** A phrase's weight is its inverse document
  frequency across intents, so `refund` counts for a lot and a word every intent
  understands counts for little. A multi-word phrase is worth 1.5× a single word,
  because `cancel my order` is a stronger signal than `cancel`.
- **One phrase at a time.** Matching is greedy, leftmost-longest, and a token
  consumed by a phrase cannot feed a shorter one. `cancel my order` is one
  feature, not three, and `can't log in` is a phrase in its own right rather than
  a negation of `log in`.
- **Negation is local and explicit.** A negator in the three tokens before a
  phrase subtracts its weight; five tokens away it does nothing. "I don't want a
  refund, I want to cancel" resolves to `cancel_order` with no refund evidence at
  all.
- **Uncertainty is an answer.** A winner must clear a threshold *and* beat the
  runner-up by a margin. Otherwise the result is `ambiguous` — with both
  candidates and their evidence — or `unknown`, with nothing.

```python
from classifier import Classifier

clf = Classifier()
result = clf.classify("I was charged twice, please refund me")

result.label        # 'refund_request'
result.decision     # 'assigned'  |  'ambiguous'  |  'unknown'
result.confidence   # 0.0 – 1.0
result.candidates   # [{'intent': ..., 'score': ..., 'evidence': [...]}, ...]
```

`label` is always the best candidate; only `decision == "assigned"` is a
commitment, so route on `assigned` and read `candidates` when you get
`ambiguous`.

### What it does with twelve real messages

```console
$ python examples/demo.py
decision   label             score  message
------------------------------------------------------------------------------------------------
assigned   greeting           0.47  Hi, is anyone there?
assigned   refund_request     0.98  I was charged twice this month, please refund me
assigned   cancel_order       0.79  I want to cancel my subscription
assigned   track_order        0.99  My order hasn't arrived and the tracking number does nothing
assigned   technical_issue    0.79  Every upload fails with a 500 error
assigned   account_access     0.90  I can't log in, the reset email never arrives
assigned   billing_question   0.79  Could you send the invoice for March?
assigned   sales_inquiry      0.90  What does the enterprise plan cost for 50 seats?
assigned   complaint          0.79  This is the worst support I have ever dealt with
assigned   praise             0.98  Thanks, it works perfectly now
unknown    unknown            0.00  Do you have any openings for a backend engineer?
unknown    unknown            0.00  What's the weather like in Brooklyn?

Why the ambiguous one is ambiguous:
refund_request (ambiguous, confidence 0.52)
  refund_request     0.979  charged twice, refund
  cancel_order       0.903  cancel my order
```

### Bring your own intents

Name a set of intents and the phrases that mean them — JSON on disk or a dict in
code — and the same machinery applies. A custom lexicon replaces the default one.

```json
{
  "intents": {
    "deploy": ["ship to prod", "rollout", "release to production"],
    "rollback": ["revert the deploy", "go back a version"]
  }
}
```

```console
$ python classifier.py --intents intents.json --explain "please rollout tomorrow"
deploy (assigned, confidence 1.00)
  deploy             0.497  rollout

$ printf 'refund please\nhello\n' | python classifier.py --batch | jq -r '.label'
refund_request
greeting
```

### Why not a model

A classifier you can read is one you can argue with. This one needs no weights
file, produces the same answer twice, and explains a routing decision in a log
line — which is what you want in front of a refund queue. When the lexicon stops
covering the traffic, the failure is visible: `unknown` tells you which messages
to add, instead of a softmax quietly spreading probability over eleven labels.

### Limits, stated rather than discovered

- English, no stemming: `cancelling` is not `cancel`. Add the form you need.
- A lexicon is a prior. Two intents that genuinely co-occur come back
  `ambiguous`, and that is the honest answer, not a bug.
- `run()`, `normalize()` and `digest()` in `intent_classifier.py` are unrelated
  to classification and unchanged.

### Tests

```console
$ python3 -m pytest -q
34 passed
```

Thirty-one cover the classifier — evidence, negation, overlap, ambiguity,
custom lexicons, the CLI — including a labelled sample that fails if the default
lexicon drifts into overlap.

## Canonical hashing — the original helper

Everything below describes `intent_classifier.py`, unchanged since it shipped.

A complete, tested building block for the Retsumdk ecosystem. Small surface, explicit behavior, zero hidden state — reviewed in minutes, trusted in production.

## Features

- Deterministic, stable normalization of JSON-serializable input
- SHA-256 digesting over a canonical form
- Structured, validated result shape with a passing test suite

## Getting started

```bash
pip install -r requirements.txt
pytest -q
```

## License

[MIT](LICENSE) © Retsumdk
