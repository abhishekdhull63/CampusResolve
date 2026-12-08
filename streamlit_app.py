"""CampusResolve's Streamlit classifier, Model Lab, and Dataset Explorer."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from classifier import MANUAL, MAX_LENGTH, MIN_TERMS, load_deployed, predict
from generate_dataset import DATA, ROOT

GREEN = "#245944"
SAMPLES = {
    "Academic marks": "My professor recorded the wrong mark after our calculus quiz and asked me to request a grade correction.",
    "Residence repair": "Room 204 has no running water. Our bathroom tap is dry and the shower is not working.",
    "Network outage": "The campus Wi-Fi keeps disconnecting and the network login page will not load on my laptop.",
    "Official certificate": "Please issue a signed bonafide certificate to confirm my enrollment for a bank loan.",
    "Ambiguous request": "My hostel gateway request is stuck.",
    "Unfamiliar words": "florvex spimdor rezzath twingrel",
    "Off-topic request": "How do I ripen a mango faster?",
}

CSS = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1180px; padding-top: 3.6rem; padding-bottom: 3rem;}
.brand {display:flex; align-items:center; gap: .75rem; margin-bottom:1.45rem;}
.brand-mark {background:#234c3c;color:#fff;border-radius:9px;width:42px;height:42px;
  display:grid;place-items:center;font:600 14px ui-monospace,monospace;letter-spacing:-.06em;}
.brand-name {font-size:1.18rem;font-weight:750;letter-spacing:-.04em;line-height:1.2;}
.brand-context {font-size:.75rem;color:#52635a;line-height:1.45;}
[data-testid="stTab"] {font-weight:650; min-height:47px; margin-right:1.25rem;}
[data-testid="stTabPanel"] {padding-top:1.1rem;}
.hero-title {font: 500 clamp(2.25rem,5vw,3.5rem)/1.05 Georgia,serif;
  color:#203c30;letter-spacing:-.055em;margin:0 0 .65rem;}
.hero-copy {font-size:1rem;color:#485a50;margin:0 0 .85rem;max-width:42rem;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-color:#d9ded4;}
[data-testid="stTextArea"] textarea {background:#fcfbf7;line-height:1.6;}
.result-state {display:inline-block;padding:.24rem .6rem;border-radius:6px;background:#e0ebdf;
  color:#214c3a;font-size:.77rem;font-weight:700;margin:.15rem 0 .5rem;}
.result-state.review {background:#f4e6ca;color:#64400f;}
.empty-copy {color:#516359;line-height:1.65;font-size:.95rem;}
[data-testid="stMetricLabel"] p {white-space:normal;}
@media (max-width:680px) {
  [data-testid="stMainBlockContainer"] {padding:2.9rem 1.15rem 2rem;}
  .brand {margin-bottom:1rem;}
  [data-testid="stTab"] {margin-right:.55rem;font-size:.81rem;}
}
</style>
"""


@st.cache_resource
def resources():
    return load_deployed()


@st.cache_data
def evidence():
    folders = ROOT / "reports"
    predictions = pd.read_csv(folders / "predictions.csv")
    notes = json.loads((folders / "error_notes.json").read_text())
    return predictions, notes


@st.cache_data
def dataset():
    tickets = pd.read_csv(DATA / "tickets.csv").merge(pd.read_csv(DATA / "splits.csv"), on=["id", "family", "label"])
    return tickets, json.loads((DATA / "audit.json").read_text())


def sample_selected():
    st.session_state.request_text = SAMPLES.get(st.session_state.sample_picker, "")
    st.session_state.pop("result", None)


def clear_request():
    st.session_state.request_text = ""
    st.session_state.sample_picker = None
    st.session_state.pop("result", None)


def percent(number):
    return "—" if number is None else f"{number:.1%}"


def classifier_tab(model, policy):
    st.markdown(
        '<h1 class="hero-title">Where should your request go?</h1>'
        '<p class="hero-copy">Describe your campus issue. CampusResolve suggests a department or flags '
        'the request for a person to review.</p>',
        unsafe_allow_html=True,
    )
    form, result = st.columns([1.08, 1], gap="medium")
    with form:
        with st.container(border=True):
            st.subheader("Student request")
            st.text_area(
                "What happened?", key="request_text", height=168, max_chars=MAX_LENGTH,
                placeholder="Describe the issue and what you need help with…",
                on_change=lambda: st.session_state.pop("result", None),
            )
            actions = st.columns([2, 1])
            with actions[0]:
                if st.button("Classify request", type="primary", width="stretch"):
                    try:
                        st.session_state.result = predict(model, st.session_state.request_text, policy)
                    except ValueError as error:
                        st.session_state.pop("result", None)
                        st.warning(str(error))
            with actions[1]:
                st.button("Clear", on_click=clear_request, width="stretch")
            st.divider()
            st.selectbox(
                "Try a sample", SAMPLES, index=None, placeholder="Choose a request",
                key="sample_picker", on_change=sample_selected,
            )
    with result:
        with st.container(border=True):
            st.subheader("Routing result")
            data = st.session_state.get("result")
            if data is None:
                st.markdown(
                    '<p class="empty-copy">Classify a request to see its route, model scores and the '
                    'words that influenced the result.</p>', unsafe_allow_html=True,
                )
                st.caption("Possible departments")
                for label in model.classes_:
                    st.write(label)
                return
            review = data["decision"] == MANUAL
            status = "Human review needed" if review else "Automatic Routing"
            modifier = " review" if review else ""
            st.markdown(f'<span class="result-state{modifier}">{status}</span>', unsafe_allow_html=True)
            st.markdown(f"### {data['decision']}")
            if review:
                st.caption(f"Top model match: {data['top_department']}")
                st.markdown("\n".join(f"- {reason}" for reason in data["reasons"]))
            else:
                st.write("The request meets the score, separation and vocabulary thresholds.")
            st.caption(f"Model confidence {percent(data['confidence'])} · Top-two gap {percent(data['margin'])} "
                       f"· Vocabulary match {percent(data['coverage'])}")
            st.markdown("**Department probabilities**")
            for name, score in sorted(data["probabilities"].items(), key=lambda item: -item[1]):
                st.progress(score, text=f"{name} · {percent(score)}")
            st.caption("Model scores are uncalibrated and do not measure the chance of being correct.")
            with st.expander("Model feature contributions", expanded=True):
                if data["contributions"]:
                    words = pd.DataFrame(data["contributions"], columns=["Feature", "Score contribution"])
                    st.dataframe(
                        words, hide_index=True, width="stretch",
                        column_config={"Score contribution": st.column_config.NumberColumn(format="%.3f")},
                    )
                    st.caption(f"Active features that pushed the top match ahead of {data['runner_up']}. "
                               "These scores describe how the model uses words.")
                else:
                    st.caption("No active features favour the top match over the runner-up.")


def plot(fig, x_title=None, y_title=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#26382e", margin=dict(l=5, r=12, t=12, b=12),
        legend_title_text="", xaxis_title=x_title, yaxis_title=y_title,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def model_lab(report, policy):
    st.header("Model Lab")
    selection = report["models"][report["selected_model"]]["name"]
    counts = report["split_counts"]
    st.write(
        f"{selection} was selected by validation macro F1. Both pipelines used the same "
        f"{counts['train']} training, {counts['validation']} validation and {counts['test']} held-out requests."
    )
    models = list(report["models"].values())
    for model, column in zip(models, st.columns(2, gap="medium")):
        scores = model["test"]
        with column, st.container(border=True):
            st.subheader(model["name"])
            accuracy, macro = st.columns(2)
            accuracy.metric("Test accuracy", percent(scores["accuracy"]))
            macro.metric("Test macro F1", f'{scores["macro_f1"]:.3f}')
            st.caption(f"Validation macro F1 {model['validation']['macro_f1']:.3f}")
            aliases = {"Administration": "Admin", "Technical Support": "Technical"}
            short_names = [aliases.get(label, label) for label in report["classes"]]
            fig = px.imshow(
                scores["confusion_matrix"], x=short_names, y=short_names, text_auto=True, aspect="auto",
                color_continuous_scale=["#f5f4e9", GREEN], range_color=[0, max(p["support"] for p in scores["per_class"].values())],
                height=280,
            )
            fig.update_layout(coloraxis_showscale=False)
            plot(fig, "Predicted category", "Actual category")
            with st.expander("Per-category precision, recall and F1"):
                performance = pd.DataFrame(scores["per_class"]).T.rename_axis("Department").reset_index()
                st.dataframe(performance.round(3), hide_index=True, width="stretch")
    st.subheader("Manual review policy")
    st.write(
        f"Auto-routing requires at least {MIN_TERMS} distinct words, model confidence of at least "
        f"{policy.confidence:.0%}, a top-two gap of at least {policy.margin:.0%}, and at least "
        f"{policy.coverage:.0%} of distinct words in the training vocabulary."
    )
    test, challenge = report["routing"]["test"], report["routing"]["challenge"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Test auto-routing coverage", percent(test["automatic_coverage"]))
    c2.metric("Test auto-routing accuracy", percent(test["automatic_accuracy"]))
    c3.metric("Challenge review detection", f"{challenge['review_detected']} / {challenge['review_expected']}")
    st.caption(f"{test['automatic']} of {test['total']} held-out tickets were routed automatically. "
               f"{test['correct_automatic']} of those routes were correct.")
    challenge_table = []
    for label in ("clear", "ambiguous", "irrelevant"):
        entry = report["routing"][f"challenge_{label}"]
        challenge_table.append({
            "Challenge input": label.capitalize(), "Inputs": entry["total"],
            "Automatically routed": entry["automatic"], "Correct automatic routes": entry["correct_automatic"],
            "Review detected / expected": f'{entry["review_detected"]} / {entry["review_expected"]}'
            if entry["review_expected"] else "—",
        })
    st.dataframe(challenge_table, hide_index=True, width="stretch")
    st.caption(f"Challenge overall: {challenge['automatic']} of {challenge['total']} routed automatically "
               f"({percent(challenge['automatic_coverage'])}). "
               f"{challenge['correct_automatic']} of those routes were correct ({percent(challenge['automatic_accuracy'])}).")
    predictions, notes = evidence()
    chosen = predictions[predictions.model.eq(report["selected_model"])]
    st.subheader("What the model gets wrong")
    for ticket_id, note in notes.items():
        matches = chosen[chosen.id.eq(ticket_id) & chosen.expected.ne(chosen.predicted)]
        if matches.empty:
            continue
        row = matches.iloc[0]
        with st.expander(f"{row.expected} → {row.predicted} · {row.source.title()} error", expanded=True):
            st.write(row.text)
            st.caption(f"Expected {row.expected} · Predicted {row.predicted} · "
                       f"Confidence {percent(row.confidence)} · Routing outcome {row.decision}")
            st.write(note["reason"])
            st.write(f"**Possible improvement.** {note['improvement']}")
    with st.expander("Incorrect automatic routes on the challenge set"):
        wrong = chosen[(chosen.source == "challenge") & (chosen.decision != MANUAL) & (chosen.decision != chosen.expected)]
        st.dataframe(wrong[["text", "expected", "decision", "confidence"]], hide_index=True, width="stretch")
    st.caption("All results use synthetic tickets. Real university routing performance remains unmeasured.")


def dataset_explorer():
    tickets, audit = dataset()
    st.header("Dataset Explorer")
    st.write("AI-assisted synthetic complaints inspired by Indian campus workflows. "
             "The dataset contains no real student support records.")
    a, b, c = st.columns(3)
    a.metric("Labelled requests", audit["tickets"])
    b.metric("Scenario families", audit["families"])
    c.metric("Support categories", tickets.label.nunique())
    st.subheader("Category and split distribution")
    distribution = tickets.groupby(["label", "split"]).size().reset_index(name="Requests")
    fig = px.bar(
        distribution, x="Requests", y="label", color="split", orientation="h",
        category_orders={"split": ["train", "validation", "test"]},
        color_discrete_map={"train": GREEN, "validation": "#739183", "test": "#c69b68"},
        height=260,
    )
    plot(fig, "Requests", None)
    st.subheader("Browse the requests")
    filters = st.columns([2, 1, 1])
    search = filters[0].text_input("Search request text", placeholder="Try “scholarship”")
    labels = filters[1].multiselect("Category", sorted(tickets.label.unique()))
    splits = filters[2].multiselect("Split", ["train", "validation", "test"])
    rows = tickets[tickets.text.str.contains(search.strip(), case=False, regex=False)]
    if labels:
        rows = rows[rows.label.isin(labels)]
    if splits:
        rows = rows[rows.split.isin(splits)]
    st.caption(f"{len(rows)} matching requests")
    st.dataframe(rows[["text", "label", "split", "family"]], width="stretch", hide_index=True)
    st.subheader("How the classifier learns")
    steps = st.columns(3)
    steps[0].markdown("**Split by scenario**\n\nFour related requests stay together in a single split.")
    steps[1].markdown("**Turn words into features**\n\nTF-IDF weights single words and adjacent word pairs.")
    steps[2].markdown("**Score and route**\n\nThe model ranks departments and the review rule checks the result.")
    st.caption(
        f"Audit found {audit['exact_duplicates']} exact duplicates and "
        f"{audit['cross_family_near_duplicates']} cross-family pairs above the character similarity cutoff "
        f"of {audit['character_tfidf_cosine_limit']:.2f}."
    )


def main():
    st.set_page_config(page_title="CampusResolve | Student support routing", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="brand"><div class="brand-mark" aria-hidden="true">CR</div>'
        '<div><div class="brand-name">CampusResolve</div>'
        '<div class="brand-context">Student support · GDGC technical task</div></div></div>',
        unsafe_allow_html=True,
    )
    try:
        model, policy, report = resources()
    except FileNotFoundError:
        st.error("Run python train.py from the project directory to create the model and evaluation files.")
        st.stop()
    classify, lab, explorer = st.tabs(["Classifier", "Model Lab", "Dataset Explorer"])
    with classify:
        classifier_tab(model, policy)
    with lab:
        model_lab(report, policy)
    with explorer:
        dataset_explorer()


if __name__ == "__main__":
    main()
