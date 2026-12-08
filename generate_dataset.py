"""Expand authored records, check for leakage, and freeze family-based splits."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LABELS = {
    "academics": "Academics",
    "hostel": "Hostel",
    "technical": "Technical Support",
    "administration": "Administration",
}
CLASSES = sorted(LABELS.values())
SEED = 42
NEAR_DUPLICATE_LIMIT = 0.72


def freeze_splits(tickets):
    """Stratify complete four-ticket families, so the row counts stay balanced."""
    families = tickets[["family", "label"]].drop_duplicates().sort_values("family")
    pool, test = train_test_split(
        families, test_size=0.20, stratify=families.label, random_state=SEED
    )
    train, validation = train_test_split(
        pool, test_size=0.20, stratify=pool.label, random_state=SEED
    )
    assignments = {
        family: name
        for name, table in [("train", train), ("validation", validation), ("test", test)]
        for family in table.family
    }
    return tickets[["id", "family", "label"]].assign(split=tickets.family.map(assignments))


def audit(tickets, development, challenge, splits):
    combined = pd.concat([tickets, development, challenge], ignore_index=True)
    normalized = combined.text.map(lambda s: re.sub(r"[^\w]+", " ", s.casefold()).strip())
    if normalized.duplicated().any():
        raise ValueError(f"Duplicate text: {combined.id[normalized.duplicated()].tolist()}")
    if tickets.groupby("family").label.nunique().max() != 1:
        raise ValueError("Conflicting labels within an authored scenario family.")
    if splits.groupby("family").split.nunique().max() != 1:
        raise ValueError("Scenario family crosses splits.")
    hints = re.compile(r"\b(academics|technical support|administration|hostel)\b", re.I)
    direct = r"\b(?:category|department|label|route to|send to)\s*[:=–-]?\s*(?:academics|technical support|administration|hostel)\b"
    if combined.text.str.contains(direct, case=False, regex=True).any():
        raise ValueError("Explicit department routing label in request text.")
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(normalized)
    similarities = (matrix @ matrix.T).toarray()
    unrelated = combined.family.fillna(combined.id).to_numpy()
    outside_family = unrelated[:, None] != unrelated
    collisions = np.argwhere(np.triu(outside_family & (similarities >= NEAR_DUPLICATE_LIMIT), 1))
    if collisions.size:
        pairs = [(combined.id[i], combined.id[j], round(similarities[i, j], 3)) for i, j in collisions]
        raise ValueError(f"Near-duplicate candidates across scenario families: {pairs}")
    return {
        "tickets": len(tickets),
        "families": int(tickets.family.nunique()),
        "exact_duplicates": 0,
        "cross_family_near_duplicates": 0,
        "character_tfidf_cosine_limit": NEAR_DUPLICATE_LIMIT,
        "highest_cross_family_similarity": round(float(similarities[outside_family].max()), 4),
        "natural_department_term_counts": {
            label: int(tickets.loc[tickets.label == label, "text"].map(lambda s: bool(hints.search(s))).sum())
            for label in CLASSES
        },
    }


def read_source():
    rows = []
    for subject, label in LABELS.items():
        source = (DATA / "source" / f"{subject}.txt").read_text().splitlines()
        if len(source) != 50:
            raise ValueError(f"{subject} requires 50 scenario families")
        for index, line in enumerate(source, 1):
            family = f"{subject}-{index:02d}"
            examples = [part.strip() for part in line.split("|")]
            if len(examples) != 4 or not all(examples):
                raise ValueError(f"{family} requires four separate requests")
            for version, ticket in enumerate(examples, 1):
                rows.append({"id": f"{family}-{version}", "family": family, "label": label, "text": ticket})
    return pd.DataFrame(rows)


def read_review_source(name):
    rows = []
    for index, line in enumerate((DATA / "source" / f"{name}.txt").read_text().splitlines(), 1):
        target, ticket = [part.strip() for part in line.split("|", 1)]
        if target in CLASSES and name == "challenge":
            kind, expected = "clear", target
        elif target in {"ambiguous", "irrelevant"}:
            kind, expected = target, "Manual Review"
        else:
            raise ValueError(f"Invalid {name} target: {target}")
        rows.append({"id": f"{name}-{index:02d}", "kind": kind, "expected": expected, "text": ticket})
    return pd.DataFrame(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(check=False):
    tickets = read_source()
    development = read_review_source("development")
    challenge = read_review_source("challenge")
    splits = freeze_splits(tickets)
    results = audit(tickets, development, challenge, splits)
    tables = {"tickets": tickets, "development": development, "challenge": challenge, "splits": splits}
    outputs = {f"{name}.csv": frame.to_csv(index=False, lineterminator="\n") for name, frame in tables.items()}
    outputs["audit.json"] = json.dumps(results, indent=2) + "\n"
    for name, contents in outputs.items():
        path = DATA / name
        if check:
            if not path.exists() or path.read_bytes() != contents.encode("utf-8"):
                raise ValueError(f"Frozen artifact differs: {path}.")
        else:
            path.write_text(contents, encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify files without modifying the frozen data.")
    print(json.dumps(generate(parser.parse_args().check), indent=2))
