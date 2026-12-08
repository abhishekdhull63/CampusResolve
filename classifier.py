"""Inference, review rules and feature contributions for CampusResolve."""
import json
import re
from dataclasses import dataclass

import joblib
import numpy as np

from generate_dataset import ROOT

MANUAL = "Manual Review"
MAX_LENGTH = 3000
MIN_TERMS = 3


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(frozen=True)
class Policy:
    confidence: float
    margin: float
    coverage: float


def signals(model, text, probabilities):
    vectorizer = model.named_steps["tfidf"]
    tokens = set(vectorizer.build_tokenizer()(normalize(text)))
    known = sum(token in vectorizer.vocabulary_ for token in tokens)
    ranked = np.sort(probabilities)
    return {
        "confidence": float(ranked[-1]),
        "margin": float(ranked[-1] - ranked[-2]),
        "coverage": known / len(tokens) if tokens else 0.0,
        "distinct_terms": len(tokens),
    }


def review_reasons(values, policy):
    reasons = []
    if values["distinct_terms"] < MIN_TERMS:
        reasons.append("The request has too few distinct words to route reliably.")
    if values["coverage"] < policy.coverage:
        reasons.append("Too few words match the model's training vocabulary.")
    if values["confidence"] < policy.confidence:
        reasons.append("The top model score is below the routing threshold.")
    if values["margin"] < policy.margin:
        reasons.append("The top two departments have similar scores.")
    return reasons


def contributions(model, text, winner, runner_up):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    weights = classifier.coef_ if hasattr(classifier, "coef_") else classifier.feature_log_prob_
    features = vectorizer.transform([text]).tocsr()
    delta = features.data * (weights[winner, features.indices] - weights[runner_up, features.indices])
    names = vectorizer.get_feature_names_out()
    positive = [(names[index], float(value)) for index, value in zip(features.indices, delta) if value > 0]
    return sorted(positive, key=lambda item: (-item[1], item[0]))[:5]


def predict(model, text, policy):
    if len(text) > MAX_LENGTH:
        raise ValueError(f"Keep the request at or below {MAX_LENGTH:,} characters.")
    text = normalize(text)
    if not text:
        raise ValueError("Enter a request before classifying.")
    probabilities = model.predict_proba([text])[0]
    winner, runner_up = np.argsort(-probabilities, kind="stable")[:2]
    values = signals(model, text, probabilities)
    reasons = review_reasons(values, policy) if policy is not None else []
    classes = model.classes_
    decision = MANUAL if reasons else str(classes[winner])
    return {
        **values,
        "decision": decision if policy is not None else None,
        "top_department": str(classes[winner]),
        "runner_up": str(classes[runner_up]),
        "probabilities": {str(label): float(p) for label, p in zip(classes, probabilities)},
        "reasons": reasons,
        "contributions": contributions(model, text, winner, runner_up),
    }


def load_deployed(root=ROOT):
    metadata = json.loads((root / "reports" / "evaluation.json").read_text())
    # Load only the locally trained artifact shipped with this project.
    model = joblib.load(root / "models" / f"{metadata['selected_model']}.joblib")
    return model, Policy(**metadata["policy"]), metadata
