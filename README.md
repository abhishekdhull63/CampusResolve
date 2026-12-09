# CampusResolve

CampusResolve recommends a department for a student's campus support request. It covers Academics, Hostel, Technical Support and Administration, with **Manual Review** for uncertain requests. It runs locally on a CPU without API keys.

The laptop workspace uses a collapsible sidebar. Switching views keeps the current request, result and dataset filters in the browser session.

- **Classifier** scores a new request, explains its routing outcome and shows up to five weighted model features.
- **Model Lab** compares two classifiers and shows confusion matrices, per-class metrics, review coverage and real mistakes from evaluation.
- **Dataset Explorer** lets you inspect the synthetic tickets, scenario families and split distributions.

## Run locally

Tested on an Apple Silicon Mac with Python 3.13.7. Use Python 3.13 and install the pinned environment from the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_dataset.py --check
python train.py
python -m pytest -q
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open [the local app](http://127.0.0.1:8501) and follow the [demo script](docs/DEMO_SCRIPT.md). Both fitted pipelines, the frozen CSVs and evaluation files are already included. `python generate_dataset.py` rebuilds the CSVs from the source records if needed. `python train.py` rebuilds both fitted pipelines and evaluation outputs. Load Joblib files only from a trusted checkout or rebuild them locally.

The tests compare regenerated predictions and metrics with the shipped artifacts. Joblib files may differ in serialized bytes across training processes even when the fitted values and predictions are identical.

## How it works

```mermaid
flowchart LR
    A[Authored scenario families] --> B[Frozen stratified splits]
    B -->|512 fitting tickets| C[Word unigram and bigram TF-IDF]
    C --> D[Naive Bayes and Logistic Regression]
    D --> E[Select on 128 validation tickets]
    E --> F[Use validation and 24 development requests to select review thresholds]
    F --> G[Evaluate on held-out test and challenge]
    F --> H[Streamlit scores new requests and applies review policy]
```

The model lowercases text and collapses whitespace. TF-IDF uses word unigrams and bigrams without a stop-word list. Each pipeline builds its own training-only vocabulary and retains features seen in at least two fitting requests. For a prediction, CampusResolve ranks the four departments by model probability. It auto-routes only when the top score is at least 0.40, the lead over second place is at least 0.20, at least 40% of distinct terms occur in the fitted vocabulary, and there are at least three distinct terms.

## Measured results

Both models were evaluated on the same 160 held-out synthetic tickets. The 80% train-side pool was split into 512 fitting and 128 validation requests, with entire families kept together.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.783 | 88.1% | 0.882 |
| Logistic Regression (selected) | 0.792 | 86.2% | 0.863 |

The app serves Logistic Regression because its validation macro F1 was higher. Naive Bayes leads on this test split. The policy on the 160-ticket test routed 83 automatically (51.9%), with 80 correct (96.4% of automatic routes). On the 44-case challenge, it caught 19 of the 24 intended review cases (9/12 ambiguous and 10/12 irrelevant). It routed 15 challenge requests automatically and 9 of those routes were correct (60.0%).

The 800 tickets, 24 development requests and 44 challenge requests are AI-assisted synthetic data inspired by Indian campus workflows. Results describe these sets only. Scores are uncalibrated and the model can confidently misroute vague, mixed-topic or off-topic text. [Dataset methodology](docs/DATASET.md) · [Evaluation and error analysis](reports/EVALUATION.md) · [Submission checklist](docs/GDGC_CHECKLIST.md) · [Interview guide](docs/INTERVIEW_GUIDE.md)

## Deployment

The [public reviewer demo](https://campusresolve-gdgc.vercel.app/) runs entirely on Vercel. The HTML, CSS, JavaScript and evaluation exports are served as static files. The `/api/predict` Python function uses the same fitted pipeline and review rule as the local Streamlit app. Model Lab shows aggregate results from the external benchmark. The individual external complaint records are excluded from the deployment bundle.

To preview or redeploy with Python 3.13 and an authenticated Vercel CLI:

```bash
python prepare_vercel.py --serve 8502  # local preview
# In a separate terminal or after stopping the preview
python prepare_vercel.py
vercel deploy --cwd .vercel-demo --project campusresolve-gdgc --prod
```

The staging script copies the selected model, its policy and the files used by the public demo into `.vercel-demo`. No model training is needed to deploy. [Vercel Python runtime](https://vercel.com/docs/functions/runtimes/python)

## Acknowledgements

Built for the GDG on Campus, VIT Bhopal University AI/ML task round. OpenAI Codex assisted with design, implementation, synthetic data drafting, tests and documentation. The local runtime uses Python, pandas, NumPy, scikit-learn, Joblib, Streamlit and Plotly. Tests use Pytest and Streamlit's test harness. The implementation follows scikit-learn's guidance on fitting transformations and representing text. [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) · [Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
