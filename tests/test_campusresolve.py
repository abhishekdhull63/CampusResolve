import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from classifier import MANUAL, Policy, load_deployed, predict, review_reasons
from generate_dataset import CLASSES, DATA, ROOT, audit, freeze_splits, generate, read_review_source, read_source, sha256
from train import MODEL_NAMES, train


@pytest.fixture(scope="module")
def deployed():
    return load_deployed()


def test_frozen_dataset_is_balanced_and_grouped():
    ticket = pd.read_csv(DATA / "tickets.csv")
    split = pd.read_csv(DATA / "splits.csv")
    assert len(ticket) == ticket.id.nunique() == 800
    assert ticket.label.value_counts().to_dict() == dict.fromkeys(CLASSES, 200)
    assert ticket.groupby("family").size().eq(4).all()
    assert split.groupby("family").split.nunique().eq(1).all()
    for name, counts in split.groupby("split").label.value_counts().unstack().iterrows():
        assert counts.to_dict() == dict.fromkeys(CLASSES, {"train": 128, "validation": 32, "test": 40}[name])
    pd.testing.assert_frame_equal(freeze_splits(ticket), split)
    shuffled = ticket.sample(frac=1, random_state=7)
    pd.testing.assert_frame_equal(freeze_splits(shuffled).sort_values("id").reset_index(drop=True), split.sort_values("id").reset_index(drop=True))
    assert generate(check=True)["cross_family_near_duplicates"] == 0


@pytest.mark.parametrize("violation", ["exact", "near", "family", "split"])
def test_audit_detects_introduced_violations(violation):
    tickets = read_source()
    dev, challenge = read_review_source("development"), read_review_source("challenge")
    split = freeze_splits(tickets)
    if violation == "exact":
        dev.loc[0, "text"] = tickets.loc[0, "text"].upper() + "!"
    elif violation == "near":
        dev.loc[0, "text"] = tickets.loc[0, "text"] + " today"
    elif violation == "family":
        tickets.loc[0, "label"] = "Hostel"
    else:
        split.loc[0, "split"] = "test" if split.loc[0, "split"] != "test" else "train"
    with pytest.raises(ValueError, match={
        "exact": "Duplicate", "near": "Near-duplicate", "family": "Conflicting", "split": "crosses splits"
    }[violation]):
        audit(tickets, dev, challenge, split)


def test_retrain_reload_and_recompute_artifacts(tmp_path):
    fresh = train(tmp_path)
    model, policy, metadata = load_deployed(tmp_path)
    _, shipped_policy, shipped = load_deployed()
    assert set(fresh["models"]) == set(MODEL_NAMES)
    assert model.classes_.tolist() == CLASSES
    assert metadata["selected_model"] == max(fresh["models"], key=lambda name: fresh["models"][name]["validation"]["macro_f1"])
    assert policy == shipped_policy
    for name, digest in metadata["input_hashes"].items():
        assert digest == sha256(DATA / f"{name}.csv")
    exported = pd.read_csv(tmp_path / "reports" / "predictions.csv")
    shipped_predictions = pd.read_csv(ROOT / "reports" / "predictions.csv")
    pd.testing.assert_frame_equal(exported, shipped_predictions, atol=1e-8)
    ticket = pd.read_csv(DATA / "tickets.csv")
    assignment = pd.read_csv(DATA / "splits.csv").set_index("id")
    test = ticket[ticket.id.map(assignment.split).eq("test")]
    train_rows = ticket[ticket.id.map(assignment.split).eq("train")]
    for name, result in metadata["models"].items():
        fitted = joblib.load(tmp_path / "models" / f"{name}.joblib")
        shipped_model = joblib.load(ROOT / "models" / f"{name}.joblib")
        vectorizer = fitted.named_steps["tfidf"]
        vocabulary = vectorizer.vocabulary_
        analyzer = vectorizer.build_analyzer()
        observed = {token for text in train_rows.text for token in analyzer(text)}
        assert vocabulary.keys() <= observed
        np.testing.assert_allclose(fitted.predict_proba(test.text), shipped_model.predict_proba(test.text), atol=1e-8)
        predictions = fitted.predict(test.text)
        rows = exported[(exported.source == "test") & (exported.model == name)]
        assert rows.predicted.tolist() == predictions.tolist()
        assert rows.decision.notna().all() if name == metadata["selected_model"] else rows.decision.isna().all()
        metrics = result["test"]
        assert metrics["accuracy"] == accuracy_score(test.label, predictions)
        assert metrics["macro_f1"] == f1_score(test.label, predictions, average="macro")
        assert metrics["confusion_matrix"] == confusion_matrix(test.label, predictions, labels=CLASSES).tolist()
        assert metrics["macro_f1"] == pytest.approx(shipped["models"][name]["test"]["macro_f1"])


def test_reported_routing_and_error_cases_are_real(deployed):
    model, policy, metadata = deployed
    exported = pd.read_csv(ROOT / "reports" / "predictions.csv")
    chosen = exported[exported.model.eq(metadata["selected_model"])]
    test = chosen[chosen.source.eq("test")].set_index("id")
    for ticket in json.loads((ROOT / "reports" / "error_notes.json").read_text()):
        row = test.loc[ticket]
        assert row.expected != row.predicted
        assert predict(model, row.text, policy)["confidence"] == pytest.approx(row.confidence)
    challenge = pd.read_csv(DATA / "challenge.csv")
    routes = challenge.text.map(lambda text: predict(model, text, policy)["decision"])
    automatic = routes.ne(MANUAL)
    metric = metadata["routing"]["challenge"]
    assert metric["automatic_coverage"] == automatic.mean()
    assert metric["automatic_accuracy"] == (routes[automatic] == challenge.expected[automatic]).mean()
    assert metric["review_detected"] == (routes.eq(MANUAL) & challenge.expected.eq(MANUAL)).sum()
    assert metric["review_expected"] == challenge.expected.eq(MANUAL).sum()


@pytest.mark.parametrize(("text", "label"), [
    ("My tutorial quiz marks do not match the grade the professor entered for the assessment.", "Academics"),
    ("The dorm toilet is overflowing and water is coming out under the bathroom door.", "Hostel"),
    ("The student portal keeps showing an error when I click the password reset link.", "Technical Support"),
    ("The bank asked for my signed university fee receipt for an education loan.", "Administration"),
    ("The college wifi wont conect on my laptop even after the wireless login.", "Technical Support"),
])
def test_live_routes_and_probabilities(deployed, text, label):
    model, policy, _ = deployed
    result = predict(model, text, policy)
    assert result["top_department"] == result["decision"] == label
    assert set(result["probabilities"]) == set(CLASSES)
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert all(0 <= score <= 1 for score in result["probabilities"].values())
    assert result["confidence"] == max(result["probabilities"].values())
    assert 0 < len(result["contributions"]) <= 5
    analyzer = model.named_steps["tfidf"].build_analyzer()
    assert all(term in analyzer(text) and score > 0 for term, score in result["contributions"])


@pytest.mark.parametrize("text", [
    "Can you check my request? It changed this morning.",
    "Can dogs eat blueberries?",
    "jxkro nkwp plqzm vnrst",
    "wifi",
    "Our room tap is leaking and the professor recorded the wrong quiz grade.",
    "??",
])
def test_review_cases_keep_four_model_scores(deployed, text):
    model, policy, _ = deployed
    result = predict(model, text, policy)
    assert result["decision"] == MANUAL
    assert result["top_department"] in CLASSES
    assert result["reasons"]
    assert sum(result["probabilities"].values()) == pytest.approx(1)


@pytest.mark.parametrize("text", ["", " \t\n", "x" * 3001])
def test_invalid_text(deployed, text):
    model, policy, _ = deployed
    with pytest.raises(ValueError, match="Enter a request|Keep the request"):
        predict(model, text, policy)


def test_confidence_rule_boundaries():
    thresholds = Policy(0.40, 0.20, 0.40)
    at_limits = {"confidence": 0.40, "margin": 0.20, "coverage": 0.40, "distinct_terms": 3}
    assert not review_reasons(at_limits, thresholds)
    for name, below in [("confidence", 0.3999), ("margin", 0.1999), ("coverage", 0.3999), ("distinct_terms", 2)]:
        assert len(review_reasons({**at_limits, name: below}, thresholds)) == 1


def test_contribution_matches_model_weight(deployed):
    model, policy, _ = deployed
    text = "My dorm tap is leaking and the bathroom shower will not stop running."
    decision = predict(model, text, policy)
    vectorizer = model.named_steps["tfidf"]
    estimator = model.named_steps["classifier"]
    weights = estimator.coef_ if hasattr(estimator, "coef_") else estimator.feature_log_prob_
    scores = vectorizer.transform([text])
    winner = np.where(model.classes_ == decision["top_department"])[0][0]
    runner = np.where(model.classes_ == decision["runner_up"])[0][0]
    for token, contribution in decision["contributions"]:
        feature_index = vectorizer.vocabulary_[token]
        actual = scores[0, feature_index] * (weights[winner, feature_index] - weights[runner, feature_index])
        assert contribution == pytest.approx(actual)
