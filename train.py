"""Train the two fixed classifiers and export reproducible evaluation artifacts."""
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from classifier import MANUAL, Policy, normalize, predict, review_reasons, signals
from generate_dataset import CLASSES, DATA, ROOT, SEED, generate, sha256

MODEL_NAMES = {"naive_bayes": "Multinomial Naive Bayes", "logistic_regression": "Logistic Regression"}


def make_models():
    return {
        name: Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2)),
            ("classifier", estimator),
        ])
        for name, estimator in {
            "naive_bayes": MultinomialNB(),
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        }.items()
    }


def classification_metrics(expected, predicted):
    report = classification_report(expected, predicted, labels=CLASSES, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": float(f1_score(expected, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=CLASSES).tolist(),
        "per_class": {label: report[label] for label in CLASSES},
    }


def select_policy(model, validation, development):
    """Reward correct automatic routes and review recall equally."""
    val_probabilities = model.predict_proba(validation.text)
    dev_probabilities = model.predict_proba(development.text)
    val_signals = [signals(model, text, probs) for text, probs in zip(validation.text, val_probabilities)]
    dev_signals = [signals(model, text, probs) for text, probs in zip(development.text, dev_probabilities)]
    val_correct = model.classes_[val_probabilities.argmax(axis=1)] == validation.label.to_numpy()
    best = None
    grid = product(
        [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80],
        [0.10, 0.15, 0.20, 0.25, 0.30],
        [0.40, 0.50, 0.60, 0.70, 0.80],
    )
    for confidence, margin, coverage in grid:
        policy = Policy(confidence, margin, coverage)
        accepted = np.array([not review_reasons(row, policy) for row in val_signals])
        correct = int((accepted & val_correct).sum())
        wrong = int((accepted & ~val_correct).sum())
        dev_review = sum(bool(review_reasons(row, policy)) for row in dev_signals)
        utility = ((correct - wrong) / len(validation) + dev_review / len(development)) / 2
        ranking = (round(utility, 12), -wrong, dev_review, correct, confidence, margin, coverage)
        if best is None or ranking > best[0]:
            best = ranking, policy, {
                "utility": utility,
                "validation_correct_automatic": correct,
                "validation_wrong_automatic": wrong,
                "development_sent_to_review": dev_review,
                "development_total": len(development),
                "grid_size": 200,
            }
    return best[1], best[2]


def evaluated_rows(model, table, policy, source, name):
    rows = []
    for row in table.itertuples(index=False):
        result = predict(model, row.text, policy)
        rows.append({
            "source": source, "model": name, "id": row.id, "text": row.text,
            "kind": getattr(row, "kind", "clear"),
            "expected": getattr(row, "expected", getattr(row, "label", None)),
            "predicted": result["top_department"], "decision": result["decision"],
            "confidence": result["confidence"], "margin": result["margin"], "coverage": result["coverage"],
            "reasons": " ".join(result["reasons"]),
            "features": ", ".join(feature for feature, _ in result["contributions"]),
        })
    return pd.DataFrame(rows)


def routing_metrics(frame):
    automatic = frame.decision.ne(MANUAL)
    correct = automatic & frame.decision.eq(frame.expected)
    return {
        "total": len(frame),
        "automatic": int(automatic.sum()),
        "correct_automatic": int(correct.sum()),
        "automatic_coverage": float(automatic.mean()),
        "automatic_accuracy": float(correct.sum() / automatic.sum()) if automatic.any() else None,
        "review_expected": int(frame.expected.eq(MANUAL).sum()),
        "review_detected": int((~automatic & frame.expected.eq(MANUAL)).sum()),
    }


def train(output=ROOT):
    # Refuse silent changes to the frozen CSVs, even if edited directly.
    generate(check=True)
    tickets = pd.read_csv(DATA / "tickets.csv").merge(pd.read_csv(DATA / "splits.csv"), on=["id", "family", "label"])
    fit = tickets[tickets.split == "train"]
    validation = tickets[tickets.split == "validation"]
    development = pd.read_csv(DATA / "development.csv")
    models = make_models()
    validation_metrics = {}
    for name, model in models.items():
        model.fit(fit.text, fit.label)
        validation_metrics[name] = classification_metrics(validation.label, model.predict(validation.text))

    # Dict order gives the simpler baseline priority on an exact tie.
    selected = max(models, key=lambda name: validation_metrics[name]["macro_f1"])
    policy, selection = select_policy(models[selected], validation, development)
    # No test/challenge predictions before the model and policy are chosen.
    test = tickets[tickets.split == "test"]
    challenge = pd.read_csv(DATA / "challenge.csv")
    evaluations = {}
    predictions = []
    for name, model in models.items():
        rows = evaluated_rows(model, test, policy if name == selected else None, "test", name)
        predictions.append(rows)
        evaluations[name] = {
            "name": MODEL_NAMES[name], "validation": validation_metrics[name],
            "test": classification_metrics(rows.expected, rows.predicted),
        }
    challenge_rows = evaluated_rows(models[selected], challenge, policy, "challenge", selected)
    predictions.append(challenge_rows)
    selected_test = next(frame for frame in predictions if frame.model.iloc[0] == selected)
    metadata = {
        "selected_model": selected, "models": evaluations, "classes": CLASSES, "policy": asdict(policy),
        "policy_selection": selection, "seed": SEED, "scikit_learn": sklearn.__version__,
        "split_counts": {key: int(value) for key, value in tickets.split.value_counts().items()},
        "input_hashes": {name: sha256(DATA / f"{name}.csv") for name in ("tickets", "splits", "development", "challenge")},
        "routing": {
            "test": routing_metrics(selected_test),
            "challenge": routing_metrics(challenge_rows),
            **{f"challenge_{key}": routing_metrics(group) for key, group in challenge_rows.groupby("kind")},
        },
    }
    for folder in ["models", "reports"]:
        (output / folder).mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, output / "models" / f"{name}.joblib", compress=3)
    (output / "reports" / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pd.concat(predictions, ignore_index=True).to_csv(output / "reports" / "predictions.csv", index=False)
    return metadata


if __name__ == "__main__":
    result = train()
    print(f"Selected by validation macro F1: {MODEL_NAMES[result['selected_model']]}")
    for candidate in result["models"].values():
        print(f"{candidate['name']}: test accuracy {candidate['test']['accuracy']:.1%}, macro F1 {candidate['test']['macro_f1']:.4f}")
    print("Routing policy:", result["policy"])
    print("Routing results:", json.dumps(result["routing"], indent=2))
