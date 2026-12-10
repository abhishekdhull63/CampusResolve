# CampusResolve

CampusResolve classifies student support requests into **Academics**, **Administration**, **Hostel**, or **Technical Support**. It recommends **Manual Review** when the model has too little evidence to route a request automatically. Built for the GDG on Campus, VIT Bhopal University AI/ML task round.

**[Open the live Vercel demo](https://campusresolve-gdgc.vercel.app/)** · [Model Lab](https://campusresolve-gdgc.vercel.app/#model-lab) · [Dataset Explorer](https://campusresolve-gdgc.vercel.app/#dataset)

## Try the demo

| Try this | What to look for |
| --- | --- |
| “The campus Wi-Fi keeps disconnecting and the network login page will not load on my laptop.” | **Technical Support**. The result includes all four department scores and the words or phrases that helped put this department first. |
| “My hostel gateway request is stuck.” | **Manual Review**. The app shows which confidence checks failed and the model’s top department. |
| Open **Model Lab** or **Dataset Explorer** from the sidebar. | Compare the two trained models and inspect real prediction errors, or browse the 800 synthetic tickets by department and split. |

Use a fictional request in the public demo. The [demo script](docs/DEMO_SCRIPT.md) covers these flows and the evaluation.

## Run locally

Use **Python 3.13**. The repository includes the fitted models and evaluation files, so the app runs as soon as the pinned dependencies are installed.

```bash
git clone https://github.com/abhishekdhull63/CampusResolve.git
cd CampusResolve
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501). Inference runs on the CPU and requires no API key.

## How requests are routed

```mermaid
flowchart LR
    A[Student request] --> B[Word unigram and bigram TF-IDF]
    B --> C[Fitted Logistic Regression]
    C --> D{Meets all routing checks?}
    D -->|Yes| E[Recommend a department]
    D -->|No| F[Flag for Manual Review]
```

The classifier lowercases text and collapses whitespace. TF-IDF weights words and adjacent word pairs using a vocabulary learned from the fitting split. The app uses Logistic Regression because it had the higher validation macro F1. It routes automatically only when **all four checks pass**:

| Check | Minimum |
| --- | ---: |
| Distinct terms | 3 |
| Top department score | 40% |
| Lead over the second department | 20 percentage points |
| Distinct terms in the fitted vocabulary | 40% |

The classifier shows up to five active features that pushed the top department ahead of the runner-up. The scores are uncalibrated. Manual Review is a recommendation for a person to look at the request.

## Data and evaluation

The main dataset contains **800 AI-assisted synthetic tickets**, 200 per department. The seed-42 split kept variants from the same scenario together: 512 fitting, 128 validation, and 160 held-out test requests. A separate 24-request development set helped select the review thresholds. The original challenge has 44 cases. The independently generated external synthetic benchmark contains 50 new complaints, including 40 with departmental labels. [Dataset methodology](docs/DATASET.md)

The classification scores below use each model’s top department before applying the review policy. External scores use the 40 departmental complaints.

| Model | Validation macro F1 | Held-out accuracy | Held-out macro F1 | External accuracy | External macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.7828 | 88.125% | 0.8816 | 85.0% | 0.8474 |
| Logistic Regression **(used in the app)** | 0.7917 | 86.250% | 0.8635 | 87.5% | 0.8710 |

Naive Bayes scored higher on the original held-out test. Logistic Regression scored higher on validation and remains the model used in the demo.

| Routing evaluation | Automatic coverage | Correct automatic routes | Expected reviews caught |
| --- | ---: | ---: | ---: |
| Original held-out test | 83/160 (51.9%) | 80/83 (96.4%) | — |
| Original challenge | 15/44 (34.1%) | 9/15 (60.0%) | 19/24 |
| External synthetic benchmark | 26/50 (52.0%) | 25/26 (96.2%) | 9/10 |

On the external benchmark, Manual Review reached **37.5% precision**, **90.0% recall**, and **0.5294 F1**. It caught all five raw Logistic Regression department errors and also deferred ten correctly classified departmental complaints. All measured results are synthetic. Performance on actual university traffic remains unmeasured, and vague, mixed-topic, or off-topic requests can still be misrouted. [Original evaluation and error analysis](reports/EVALUATION.md) · [External benchmark and all errors](reports/external_synthetic/REPORT.md)

## Reproduce and test

After installing the dependencies with the local setup above:

```bash
python generate_dataset.py --check    # Verify the checked-in dataset and splits
python train.py                       # Rebuild the models and original evaluation
python -m pytest -q
```

`python generate_dataset.py` rebuilds the original CSVs from the authored source records. The test suite compares regenerated predictions and metrics with the shipped artifacts. Serialized Joblib bytes can differ across training runs even when the fitted values and predictions match.

To rerun the external benchmark, use `python evaluate_external.py` with the shipped artifacts from a clean checkout. The evaluator checks the frozen baseline hashes before scoring. [Benchmark manifest](data/external_synthetic/freeze.json)

## Deployment

The public demo runs entirely on Vercel. Its static frontend calls `/api/predict`, a Python function that uses the same fitted pipeline and review rule as the local Streamlit app. Model Lab shows external benchmark aggregates. Individual external complaints are excluded from the deployment bundle.

Use Python 3.13 to stage the app and an authenticated Vercel CLI to deploy it. Use `python prepare_vercel.py --serve 8502` to preview the same frontend locally.

```bash
python prepare_vercel.py
vercel deploy --cwd .vercel-demo --project campusresolve-gdgc --prod
```

The staging script copies the selected fitted model, its policy, and the public assets into `.vercel-demo`. Deployment needs no training step. [Vercel Python runtime](https://vercel.com/docs/functions/runtimes/python)

## Project guide

| What you need | Where to look |
| --- | --- |
| Routing logic and model fitting | [classifier.py](classifier.py) · [train.py](train.py) |
| Local app and hosted demo | [streamlit_app.py](streamlit_app.py) · [vercel_demo/](vercel_demo/) |
| Submission requirements and walkthrough | [GDGC checklist](docs/GDGC_CHECKLIST.md) · [Demo script](docs/DEMO_SCRIPT.md) |
| Interview preparation | [Interview guide](docs/INTERVIEW_GUIDE.md) |

## Acknowledgements

OpenAI Codex assisted with design, implementation, synthetic data drafting, tests, and documentation. The project uses Python, pandas, NumPy, scikit-learn, Joblib, Streamlit, Plotly, and Pytest.
