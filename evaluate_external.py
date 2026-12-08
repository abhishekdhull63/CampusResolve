"""Score the frozen external synthetic benchmark using shipped model artifacts."""
import csv
import json
from collections import Counter
from dataclasses import asdict

import joblib
import pandas as pd
import sklearn

from classifier import MANUAL, MIN_TERMS, load_deployed, normalize, predict
from generate_dataset import CLASSES, DATA, ROOT, sha256
from train import classification_metrics, routing_metrics

BENCHMARK = DATA / "external_synthetic" / "complaints.csv"
OUTPUT = ROOT / "reports" / "external_synthetic"


def load_frozen_benchmark():
    manifest = json.loads(BENCHMARK.with_name("freeze.json").read_text())
    if sha256(BENCHMARK) != manifest["sha256"]:
        raise ValueError("External benchmark no longer matches the supplied frozen CSV.")
    changed = [name for name, digest in manifest["protected_sha256"].items() if sha256(ROOT / name) != digest]
    if changed:
        raise ValueError(f"Inputs differ from the frozen evaluation baseline: {', '.join(changed)}")
    with BENCHMARK.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, strict=True))
    if Counter(row["expected_label"] for row in rows) != manifest["label_counts"]:
        raise ValueError("External benchmark labels differ from the frozen counts.")
    return rows, manifest


def review_metrics(rows):
    expected = rows.expected.eq(MANUAL)
    predicted = rows.decision.eq(MANUAL)
    tp = int((expected & predicted).sum())
    fp = int((~expected & predicted).sum())
    fn = int((expected & ~predicted).sum())
    tn = int((~expected & ~predicted).sum())
    return {
        "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def overlap_counts(rows):
    external = {normalize(row["text"]) for row in rows}
    historical = {
        "training": set(), "validation": set(), "test": set(),
        "routing_development": set(), "challenge": set(),
    }
    tickets = pd.read_csv(DATA / "tickets.csv").merge(pd.read_csv(DATA / "splits.csv"), on=["id", "family", "label"])
    for split, group in tickets.groupby("split"):
        historical[{"train": "training"}.get(split, split)] = set(group.text.map(normalize))
    for split, filename in [("routing_development", "development.csv"), ("challenge", "challenge.csv")]:
        historical[split] = set(pd.read_csv(DATA / filename).text.map(normalize))
    return {name: len(external & texts) for name, texts in historical.items()}


def evaluate():
    rows, manifest = load_frozen_benchmark()
    deployed, policy, original = load_deployed()
    selected = original["selected_model"]
    models = {
        name: deployed if name == selected else joblib.load(ROOT / "models" / f"{name}.joblib")
        for name in original["models"]
    }
    predictions = []
    for index, row in enumerate(rows, 1):
        for name, model in models.items():
            result = predict(model, row["text"], policy if name == selected else None)
            predictions.append({
                "id": f"EXT-{index:02}", "model": name, "text": row["text"],
                "expected": row["expected_label"], "predicted": result["top_department"],
                "confidence": result["confidence"], "runner_up": result["runner_up"],
                "margin": result["margin"], "vocabulary_coverage": result["coverage"],
                "distinct_terms": result["distinct_terms"], "decision": result["decision"],
                "review_reasons": " ".join(result["reasons"]),
                "feature_contributions": json.dumps(result["contributions"], ensure_ascii=False),
                **{f"probability_{label}": result["probabilities"][label] for label in CLASSES},
            })

    frame = pd.DataFrame(predictions)
    departmental = frame[frame.expected.isin(CLASSES)]
    deployed_rows = frame[frame.model.eq(selected)]
    existing = pd.read_csv(ROOT / "reports" / "predictions.csv")
    existing = existing[existing.model.eq(selected)]
    primary = existing[existing.source.eq("test")]
    challenge = existing[existing.source.eq("challenge")]
    clear_challenge = challenge[challenge.expected.isin(CLASSES)]
    metrics = {
        "benchmark": manifest["benchmark"], "origin": manifest["origin"],
        "dataset_sha256": manifest["sha256"], "baseline_commit": manifest["baseline_commit"],
        "scikit_learn": sklearn.__version__, "departmental_samples": len(departmental) // len(models),
        "label_counts": manifest["label_counts"], "normalized_exact_overlaps": overlap_counts(rows),
        "deployed_model": selected, "frozen_policy": {**asdict(policy), "minimum_distinct_terms": MIN_TERMS},
        "classification": {
            name: {
                "external": classification_metrics(group.expected, group.predicted),
                "original_test": original["models"][name]["test"],
                "original_challenge_departmental": (
                    classification_metrics(clear_challenge.expected, clear_challenge.predicted)
                    if name == selected else None
                ),
            }
            for name, group in departmental.groupby("model", sort=False)
        },
        "routing": {
            label: {**routing_metrics(part), "manual_review": review_metrics(part)}
            for label, part in (
                ("external_all", deployed_rows),
                ("external_departmental", deployed_rows[deployed_rows.expected.isin(CLASSES)]),
                ("original_test", primary), ("original_challenge", challenge),
                ("original_challenge_departmental", clear_challenge),
            )
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT / "predictions.csv", index=False, lineterminator="\n")
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    scores = evaluate()
    for name, values in scores["classification"].items():
        external = values["external"]
        print(f"{name}: accuracy {external['accuracy']:.2%}, macro F1 {external['macro_f1']:.4f}")
    print(json.dumps(scores["routing"]["external_all"], indent=2))
