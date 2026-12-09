"""Stage the CampusResolve reviewer demo in .vercel-demo for Vercel CLI."""
import argparse
import csv
import json
import shutil
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "vercel_demo"
STAGE = ROOT / ".vercel-demo"
RUNTIME_PACKAGES = {"joblib", "narwhals", "numpy", "pandas", "python-dateutil",
                    "scikit-learn", "scipy", "threadpoolctl", "tzdata"}


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def read_csv(relative):
    with (ROOT / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def stage():
    # Replace generated content and preserve Vercel CLI's local project link.
    for folder in ("api", "public", "models", "reports"):
        shutil.rmtree(STAGE / folder, ignore_errors=True)
        (STAGE / folder).mkdir(parents=True)
    for source, target in {
        "vercel_demo/vercel.json": "vercel.json", "vercel_demo/api/predict.py": "api/predict.py",
        "classifier.py": "classifier.py", "generate_dataset.py": "generate_dataset.py",
        "reports/evaluation.json": "reports/evaluation.json",
    }.items():
        shutil.copyfile(ROOT / source, STAGE / target)
    shutil.copytree(DEMO / "site", STAGE / "public", dirs_exist_ok=True)
    (STAGE / ".python-version").write_text("3.13\n", encoding="utf-8")
    pins = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    required = [line for line in pins if line.lower().split("==")[0] in RUNTIME_PACKAGES]
    if len(required) != len(RUNTIME_PACKAGES):
        raise ValueError("Missing an exact version in the local requirements.")
    (STAGE / "requirements.txt").write_text("\n".join(required) + "\n", encoding="utf-8")

    report = read_json("reports/evaluation.json")
    selected = report["selected_model"]
    artifact = f"models/{selected}.joblib"
    shutil.copyfile(ROOT / artifact, STAGE / artifact)
    notes = read_json("reports/error_notes.json")
    errors = [
        {key: row[key] for key in ("id", "text", "expected", "predicted", "decision", "confidence")}
        | notes[row["id"]]
        for row in read_csv("reports/predictions.csv")
        if row["id"] in notes and row["model"] == selected and row["source"] == "test"
    ]
    external = read_json("reports/external_synthetic/metrics.json")
    write_json(STAGE / "public" / "evidence.json", {
        "report": {key: report[key] for key in ("selected_model", "classes", "split_counts", "models", "routing", "policy")},
        "errors": errors,
        "external": {
            "departmental_samples": external["departmental_samples"],
            "classification": {key: {metric: model["external"][metric] for metric in ("accuracy", "macro_f1")}
                               for key, model in external["classification"].items()},
            "routing": external["routing"]["external_all"],
        },
    })
    assignments = {row["id"]: row["split"] for row in read_csv("data/splits.csv")}
    tickets = [row | {"split": assignments[row["id"]]} for row in read_csv("data/tickets.csv")]
    write_json(STAGE / "public" / "dataset.json", {"tickets": tickets, "audit": read_json("data/audit.json")})
    return STAGE


def serve(port):
    from vercel_demo.api.predict import handler

    class DemoPreview(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(STAGE / "public"), **kwargs)

        def do_POST(self):
            if self.path != "/api/predict":
                return self.send_error(404)
            return handler.do_POST(self)

        send_json = handler.send_json

    with ThreadingHTTPServer(("127.0.0.1", port), DemoPreview) as server:
        print(f"CampusResolve preview at http://127.0.0.1:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=int, metavar="PORT", help="Serve the staged demo locally.")
    args = parser.parse_args()
    print(stage())
    if args.serve:
        serve(args.serve)
