"""CampusResolve's Streamlit classifier, Model Lab, and Dataset Explorer."""
import json
from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from classifier import MANUAL, MAX_LENGTH, MIN_TERMS, load_deployed, predict
from generate_dataset import DATA, ROOT

COPPER = "#bf906f"
SLATE = "#91aabd"
SAMPLES = {
    "Academic marks": "My professor recorded the wrong mark after our calculus quiz and asked me to request a grade correction.",
    "Residence repair": "Room 204 has no running water. Our bathroom tap is dry and the shower is not working.",
    "Network outage": "The campus Wi-Fi keeps disconnecting and the network login page will not load on my laptop.",
    "Official certificate": "Please issue a signed bonafide certificate to confirm my enrollment for a bank loan.",
    "Ambiguous request": "My hostel gateway request is stuck.",
    "Unfamiliar words": "florvex spimdor rezzath twingrel",
    "Off-topic request": "How do I ripen a mango faster?",
}

CSS = (ROOT / "assets" / "workspace.css").read_text(encoding="utf-8")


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


def restore_widget(key, default):
    # Streamlit removes widget state on pages where the widget is absent.
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"saved_{key}", default)


def remember_widget(key):
    st.session_state[f"saved_{key}"] = st.session_state[key]


def request_changed():
    remember_widget("request_text")
    st.session_state.pop("result", None)


def sample_selected():
    remember_widget("sample_picker")
    st.session_state.request_text = SAMPLES.get(st.session_state.sample_picker, "")
    request_changed()


def clear_request():
    st.session_state.request_text = ""
    st.session_state.sample_picker = None
    remember_widget("sample_picker")
    request_changed()


def percent(number):
    return "—" if number is None else f"{number:.1%}"


def workspace_heading(title, detail):
    st.markdown(
        f'<div class="workspace-heading"><h1>{escape(title)}</h1><p>{escape(detail)}</p></div>',
        unsafe_allow_html=True,
    )


def classifier_view(model, policy):
    workspace_heading(
        "Route a student request",
        "Describe the issue to find the right campus department or flag it for manual review.",
    )
    restore_widget("request_text", "")
    restore_widget("sample_picker", None)
    form, result = st.columns([1.1, 1], gap="medium")
    with form:
        with st.container(border=True, key="request_panel"):
            st.subheader("Student request")
            st.text_area(
                "What happened?", key="request_text", height=148, max_chars=MAX_LENGTH,
                placeholder="Describe the issue and what you need help with…",
                on_change=request_changed,
            )
            with st.container(horizontal=True, gap="small"):
                if st.button("Classify request", icon=":material/arrow_forward:", type="primary"):
                    try:
                        st.session_state.result = predict(model, st.session_state.request_text, policy)
                    except ValueError as error:
                        st.session_state.pop("result", None)
                        st.warning(str(error))
                st.button("Clear", on_click=clear_request)
            st.selectbox(
                "Try a sample", SAMPLES, index=None, placeholder="Choose a request",
                key="sample_picker", on_change=sample_selected,
            )
    with result:
        with st.container(border=True, key="result_panel"):
            st.subheader("Routing result")
            data = st.session_state.get("result")
            if data is None:
                st.markdown(
                    '<div class="empty-route"><span class="empty-route-mark" aria-hidden="true">↗</span>'
                    '<strong>No request classified</strong>'
                    '<p>Classify a request to see where it should go and why.</p></div>',
                    unsafe_allow_html=True,
                )
                queues = "".join(f"<span>{escape(label)}</span>" for label in model.classes_)
                st.markdown(
                    '<div class="queue-label">Possible departments</div>'
                    f'<div class="queue-grid">{queues}</div>', unsafe_allow_html=True,
                )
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
            with st.container(key="decision_metrics"):
                confidence, margin, coverage = st.columns(3)
                confidence.metric("Model confidence", percent(data["confidence"]))
                margin.metric("Top-two gap", percent(data["margin"]))
                coverage.metric("Vocabulary match", percent(data["coverage"]))
            st.markdown("**Department probabilities**")
            for name, score in sorted(data["probabilities"].items(), key=lambda item: -item[1]):
                st.progress(score, text=f"{name} · {percent(score)}")
            st.caption("Model scores are uncalibrated and do not measure the chance of being correct.")
            with st.expander("Model feature contributions", expanded=True, icon=":material/analytics:"):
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
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e4ddd6", margin=dict(l=5, r=12, t=12, b=12),
        legend_title_text="", xaxis_title=x_title, yaxis_title=y_title,
    )
    fig.update_xaxes(gridcolor="#393532")
    fig.update_yaxes(gridcolor="#393532")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def model_lab(report, policy):
    selection = report["models"][report["selected_model"]]["name"]
    counts = report["split_counts"]
    workspace_heading(
        "Model Lab",
        f"{selection} was selected by validation macro F1. Both pipelines used the same "
        f"{counts['train']} training, {counts['validation']} validation and {counts['test']} held-out requests.",
    )
    for (model_id, model), column in zip(report["models"].items(), st.columns(2, gap="medium")):
        scores = model["test"]
        with column, st.container(border=True, key=f"model_card_{model_id}"):
            st.subheader(model["name"])
            accuracy, macro = st.columns(2)
            accuracy.metric("Test accuracy", percent(scores["accuracy"]))
            macro.metric("Test macro F1", f'{scores["macro_f1"]:.3f}')
            st.caption(f"Validation macro F1 {model['validation']['macro_f1']:.3f}")
            aliases = {"Administration": "Admin", "Technical Support": "Technical"}
            short_names = [aliases.get(label, label) for label in report["classes"]]
            fig = px.imshow(
                scores["confusion_matrix"], x=short_names, y=short_names, text_auto=True, aspect="auto",
                color_continuous_scale=["#242220", "#89573c"],
                range_color=[0, max(p["support"] for p in scores["per_class"].values())],
                height=280,
            )
            fig.update_layout(coloraxis_showscale=False)
            fig.update_traces(textfont_color="#fff6ec")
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
    workspace_heading(
        "Dataset Explorer",
        "Browse AI-assisted synthetic complaints inspired by Indian campus workflows.",
    )
    a, b, c = st.columns(3)
    a.metric("Labelled requests", audit["tickets"])
    b.metric("Scenario families", audit["families"])
    c.metric("Support categories", tickets.label.nunique())
    distribution = tickets.groupby(["label", "split"]).size().reset_index(name="Requests")
    fig = px.bar(
        distribution, x="Requests", y="label", color="split", orientation="h",
        category_orders={"split": ["train", "validation", "test"]},
        color_discrete_map={"train": SLATE, "validation": COPPER, "test": "#ebe1d1"},
        height=260,
    )
    fig.update_layout(legend_orientation="h")
    with st.container(border=True, key="split_chart"):
        st.subheader("Category and split distribution")
        plot(fig, "Requests", None)
    with st.container(border=True, key="dataset_table"):
        st.subheader("Browse the requests")
        filters = st.columns([2, 1, 1])
        restore_widget("dataset_query", "")
        restore_widget("dataset_labels", [])
        restore_widget("dataset_splits", [])
        search = filters[0].text_input(
            "Search request text", placeholder="Try “scholarship”", key="dataset_query",
            on_change=remember_widget, args=("dataset_query",),
        )
        labels = filters[1].multiselect(
            "Category", sorted(tickets.label.unique()), key="dataset_labels",
            on_change=remember_widget, args=("dataset_labels",),
        )
        splits = filters[2].multiselect(
            "Split", ["train", "validation", "test"], key="dataset_splits",
            on_change=remember_widget, args=("dataset_splits",),
        )
        rows = tickets[tickets.text.str.contains(search.strip(), case=False, regex=False)]
        if labels:
            rows = rows[rows.label.isin(labels)]
        if splits:
            rows = rows[rows.split.isin(splits)]
        st.caption(f"{len(rows)} matching requests")
        st.dataframe(
            rows[["text", "label", "split", "family"]].rename(columns={
                "text": "Request", "label": "Department", "split": "Split", "family": "Scenario family",
            }),
            width="stretch", hide_index=True,
        )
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
    st.set_page_config(page_icon=":material/route:", layout="wide", initial_sidebar_state="expanded")
    st.html(f"<style>{CSS}</style>")
    try:
        model, policy, report = resources()
    except FileNotFoundError:
        st.error("Run python train.py from the project directory to create the model and evaluation files.")
        st.stop()
    pages = [
        st.Page(lambda: classifier_view(model, policy), title="Classifier", icon=":material/route:", default=True),
        st.Page(lambda: model_lab(report, policy), title="Model Lab", icon=":material/monitoring:", url_path="model-lab"),
        st.Page(dataset_explorer, title="Dataset Explorer", icon=":material/database:", url_path="dataset"),
    ]
    selected = st.navigation(pages, position="hidden")
    st.set_page_config(page_title=f"{selected.title} | CampusResolve")
    with st.sidebar:
        st.html(
            '<div class="rail-brand"><span class="rail-mark" aria-hidden="true">CR</span>'
            '<span class="rail-name">CampusResolve</span></div>'
        )
        st.html('<div class="rail-section">Support workspace</div>')
        with st.container(key="workspace_nav"):
            for page in pages:
                if page.url_path == selected.url_path:
                    with st.container(key="current_workspace_page"):
                        st.page_link(page, width="stretch")
                else:
                    st.page_link(page, width="stretch")
        model_name = report["models"][report["selected_model"]]["name"]
        st.html(
            '<div class="rail-runtime"><span class="runtime-dot" aria-hidden="true"></span>'
            f'<strong>Model loaded</strong><br>{escape(model_name)}</div>'
        )
    st.html(
        '<div class="workspace-bar"><span>Support</span>'
        '<span class="crumb-separator" aria-hidden="true">›</span>'
        f'<strong>{escape(selected.title)}</strong></div>'
    )
    selected.run()


if __name__ == "__main__":
    main()
