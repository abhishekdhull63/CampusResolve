"use strict";

const $ = (selector) => document.querySelector(selector);
const views = {classifier: "Classifier", "model-lab": "Model Lab", dataset: "Dataset Explorer"};
const samples = {
  "Academic marks": "My professor recorded the wrong mark after our calculus quiz and asked me to request a grade correction.",
  "Residence repair": "Room 204 has no running water. Our bathroom tap is dry and the shower is not working.",
  "Network outage": "The campus Wi-Fi keeps disconnecting and the network login page will not load on my laptop.",
  "Official certificate": "Please issue a signed bonafide certificate to confirm my enrollment for a bank loan.",
  "Ambiguous request": "My hostel gateway request is stuck.",
  "Unfamiliar words": "florvex spimdor rezzath twingrel",
  "Off-topic request": "How do I ripen a mango faster?",
};
const text = (tag, value, className) => {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  if (className) element.className = className;
  return element;
};
const pct = (n) => n === null ? "—" : `${(100 * n).toFixed(1)}%`;
const decimal = (n) => n === null ? "—" : n.toFixed(3);
const metricList = (items, compact = false) => {
  const list = text("div", undefined, compact ? "metrics two" : "metrics");
  for (const [label, value] of items) {
    const entry = text("div", undefined, "metric");
    entry.append(text("span", label), text("strong", value));
    list.append(entry);
  }
  return list;
};

async function readJson(path, options) {
  const response = await fetch(path, options);
  let payload;
  try { payload = await response.json(); }
  catch { throw new Error("The demo server could not return a result. Please try again."); }
  if (!response.ok) throw new Error(payload.error || "The demo server is temporarily unavailable.");
  return payload;
}

function setSidebar(visible) {
  $("#shell").classList.toggle("sidebar-hidden", !visible);
  $("#sidebar").hidden = !visible;
  $("#show-sidebar").hidden = visible;
  $(visible ? "#hide-sidebar" : "#show-sidebar").focus();
}

$("#hide-sidebar").addEventListener("click", () => setSidebar(false));
$("#show-sidebar").addEventListener("click", () => setSidebar(true));

const resultBox = $("#result");
const emptyResult = [...resultBox.children].map((node) => node.cloneNode(true));
const ticket = $("#ticket");
const sample = $("#sample");
const classify = $("#classify-button");
const formError = $("#form-error");
let activeRequest;
for (const label of Object.keys(samples)) sample.add(new Option(label, label));

function resetResult() {
  activeRequest?.abort();
  activeRequest = undefined;
  classify.disabled = false;
  formError.hidden = true;
  resultBox.removeAttribute("aria-busy");
  resultBox.replaceChildren(...emptyResult.map((node) => node.cloneNode(true)));
}

ticket.addEventListener("input", () => {
  sample.value = "";
  resetResult();
});
sample.addEventListener("change", () => {
  ticket.value = samples[sample.value] || "";
  resetResult();
});
$("#clear").addEventListener("click", () => {
  ticket.value = "";
  sample.value = "";
  resetResult();
  ticket.focus();
});

function renderResult(data) {
  const review = data.decision === "Manual Review";
  const badge = text("span", review ? "Human review needed" : "Automatic routing", review ? "badge review" : "badge");
  resultBox.replaceChildren(badge, text("h3", data.decision));
  if (review) {
    resultBox.append(text("p", `Top model match: ${data.top_department}`, "muted"));
    const reasons = text("ul", undefined, "reasons");
    data.reasons.forEach((reason) => reasons.append(text("li", reason)));
    resultBox.append(reasons);
  } else {
    resultBox.append(text("p", "The request meets the score, separation and vocabulary thresholds.", "muted"));
  }
  resultBox.append(metricList([
    ["Model confidence", pct(data.confidence)], ["Top-two gap", pct(data.margin)], ["Vocabulary match", pct(data.coverage)],
  ]), text("h3", "Department probabilities"));
  for (const [name, score] of Object.entries(data.probabilities).sort(([, a], [, b]) => b - a)) {
    const row = text("div", undefined, "probability");
    const label = text("div");
    label.append(text("span", name), text("span", pct(score)));
    const bar = text("progress");
    bar.max = 1;
    bar.value = score;
    bar.setAttribute("aria-label", name);
    row.append(label, bar);
    resultBox.append(row);
  }
  resultBox.append(text("p", "These model scores are uncalibrated.", "muted demo-note"));
  const details = text("details");
  details.open = true;
  details.append(text("summary", "Model feature contributions"));
  if (data.contributions.length) {
    const list = text("ul", undefined, "features");
    for (const [label, weight] of data.contributions) list.append(text("li", `${label} · +${weight.toFixed(3)}`));
    details.append(list, text("p", `These features pushed the top match ahead of ${data.runner_up}.`, "muted"));
  } else {
    details.append(text("p", "No active features favoured the top department."));
  }
  resultBox.append(details);
}

$("#ticket-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  resetResult();
  if (!ticket.value.trim()) {
    formError.textContent = "Enter a request before classifying.";
    formError.hidden = false;
    ticket.focus();
    return;
  }
  const request = new AbortController();
  activeRequest = request;
  classify.disabled = true;
  resultBox.setAttribute("aria-busy", "true");
  resultBox.replaceChildren(text("p", "Classifying your request…", "muted"));
  try {
    const data = await readJson("/api/predict", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: ticket.value}), signal: request.signal,
    });
    if (activeRequest === request) renderResult(data);
  } catch (error) {
    if (activeRequest !== request) return;
    resetResult();
    formError.textContent = error.message;
    formError.hidden = false;
  } finally {
    if (activeRequest === request) {
      activeRequest = undefined;
      classify.disabled = false;
      resultBox.removeAttribute("aria-busy");
    }
  }
});

function table(headers, rows, {caption, matrix = false} = {}) {
  const wrapper = text("div", undefined, "table-wrap");
  const grid = text("table", undefined, matrix ? "matrix" : undefined);
  if (caption) grid.append(text("caption", caption));
  const head = grid.createTHead().insertRow();
  headers.forEach((value) => {
    const heading = text("th", value);
    heading.scope = "col";
    head.append(heading);
  });
  const body = grid.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    values.forEach((value, index) => {
      if (matrix && index === 0) {
        const label = text("th", value);
        label.scope = "row";
        row.append(label);
      } else {
        const cell = row.insertCell();
        cell.textContent = value;
        if (matrix) cell.style.setProperty("--heat", value / 48);
      }
    });
  }
  wrapper.append(grid);
  return wrapper;
}

function modelCard(report, model, id) {
  const card = text("article", undefined, "panel");
  const scores = model.test;
  const labels = report.classes.map((label) => ({Administration: "Admin", "Technical Support": "Technical"})[label] || label);
  card.append(text("h2", model.name));
  if (id === report.selected_model) card.append(text("span", "Used in the classifier", "badge"));
  card.append(metricList([["Test accuracy", pct(scores.accuracy)], ["Test macro F1", decimal(scores.macro_f1)]], true),
    text("p", `Validation macro F1: ${decimal(model.validation.macro_f1)}`, "muted"),
    table(["Actual / Predicted", ...labels], scores.confusion_matrix.map((row, index) => [labels[index], ...row]),
      {caption: "Held-out confusion matrix", matrix: true}));
  const detail = text("details");
  detail.append(text("summary", "Per-category precision, recall and F1"), table(
    ["Department", "Precision", "Recall", "F1"],
    Object.entries(scores.per_class).map(([key, value]) => [
      key, decimal(value.precision), decimal(value.recall), decimal(value["f1-score"]),
    ]),
  ));
  card.append(detail);
  return card;
}

function renderLab({report, errors, external}) {
  const box = $("#lab-content");
  const models = text("div", undefined, "model-grid");
  Object.entries(report.models).forEach(([id, model]) => models.append(modelCard(report, model, id)));
  box.replaceChildren(models);
  const policy = text("section", undefined, "panel section-block");
  const {test, challenge} = report.routing;
  policy.append(text("h2", "Manual review policy"), text("p",
    `Automatic routing requires at least three distinct terms, ${pct(report.policy.confidence)} model confidence, a ${pct(report.policy.margin)} top-two gap, and ${pct(report.policy.coverage)} vocabulary coverage.`, "muted"),
    metricList([["Test auto-routing coverage", pct(test.automatic_coverage)], ["Test auto-routing accuracy", pct(test.automatic_accuracy)],
      ["Challenge reviews caught", `${challenge.review_detected} / ${challenge.review_expected}`]]),
    table(["Evaluation", "Cases", "Auto-routed", "Correct routes", "Review caught"],
      [["Held-out test", test.total, test.automatic, test.correct_automatic, "—"],
        ["Original challenge", challenge.total, challenge.automatic, challenge.correct_automatic,
          `${challenge.review_detected}/${challenge.review_expected}`]]));
  box.append(policy);

  const independent = text("section", undefined, "panel section-block");
  const r = external.routing;
  independent.append(text("h2", "External synthetic benchmark"),
    text("p", `${r.total} complaints generated separately with AI. Raw classification scores use the ${external.departmental_samples} departmental complaints.`, "muted"),
    table(["Model", "Accuracy", "Macro F1"], Object.entries(external.classification)
      .map(([key, value]) => [report.models[key].name, pct(value.accuracy), decimal(value.macro_f1)])),
    metricList([["Automatic coverage", pct(r.automatic_coverage)], ["Automatic accuracy", pct(r.automatic_accuracy)],
      ["Expected reviews caught", `${r.review_detected} / ${r.review_expected}`]]));
  const review = r.manual_review;
  independent.append(text("p", `Review precision ${pct(review.precision)} · Recall ${pct(review.recall)} · F1 ${decimal(review.f1)}`, "muted"));
  box.append(independent);

  const failures = text("section", undefined, "panel section-block");
  failures.append(text("h2", "What the model gets wrong"));
  for (const error of errors) {
    const detail = text("details");
    detail.append(text("summary", `${error.expected} → ${error.predicted}`), text("p", error.text),
      text("p", `Confidence ${pct(Number(error.confidence))} · Routing outcome ${error.decision}`, "muted"),
      text("p", error.reason), text("p", error.improvement, "muted"));
    failures.append(detail);
  }
  failures.append(text("p", "The evaluations use synthetic complaints. Real campus performance remains unmeasured.", "muted demo-note"));
  box.append(failures);
}

function filterField(tag, id, label) {
  const wrapper = text("div");
  const caption = text("label", label);
  caption.htmlFor = id;
  const input = text(tag);
  input.id = id;
  wrapper.append(caption, input);
  return [wrapper, input];
}

function renderDataset({tickets, audit}) {
  const labels = [...new Set(tickets.map((row) => row.label))].sort();
  const splits = ["train", "validation", "test"];
  const dataBox = $("#dataset-content");
  const summary = text("section", undefined, "panel");
  summary.append(text("h2", "Category and split distribution"), metricList([
    ["Labelled requests", tickets.length], ["Scenario families", audit.families], ["Support categories", labels.length],
  ]));
  const distribution = text("div", undefined, "distribution");
  for (const label of labels) {
    const group = tickets.filter((row) => row.label === label);
    const row = text("div", undefined, "distribution-row");
    const bar = text("div", undefined, "bar");
    const portions = splits.map((split) => group.filter((item) => item.split === split).length);
    bar.setAttribute("role", "img");
    bar.setAttribute("aria-label", splits.map((split, index) => `${split}: ${portions[index]}`).join(", "));
    splits.forEach((split, index) => {
      const segment = text("span", undefined, split);
      segment.style.width = pct(portions[index] / group.length);
      bar.append(segment);
    });
    row.append(text("span", label), bar, text("strong", group.length));
    distribution.append(row);
  }
  const legend = text("p", undefined, "legend");
  for (const [name, color] of [["Training", "var(--slate)"], ["Validation", "var(--copper)"], ["Test", "#e8dac8"]]) {
    const key = text("span", name);
    key.style.setProperty("--key", color);
    legend.append(key);
  }
  summary.append(distribution, legend);
  const browser = text("section", undefined, "panel section-block");
  const filters = text("div", undefined, "filters");
  const [searchField, search] = filterField("input", "dataset-query", "Search request text");
  search.type = "search";
  search.placeholder = "Try “scholarship”";
  const [classField, category] = filterField("select", "dataset-category", "Category");
  const [splitField, split] = filterField("select", "dataset-split", "Split");
  category.add(new Option("All categories", ""));
  labels.forEach((label) => category.add(new Option(label, label)));
  split.add(new Option("All splits", ""));
  splits.forEach((name) => split.add(new Option(name, name)));
  filters.append(searchField, classField, splitField);
  const hits = text("p", undefined, "muted demo-note");
  hits.setAttribute("role", "status");
  const results = text("div");
  const previous = text("button", "Previous");
  const next = text("button", "Next");
  const pageStatus = text("span");
  const pager = text("div", undefined, "pagination");
  pager.append(previous, pageStatus, next);
  browser.append(text("h2", "Browse the requests"), filters, hits, results, pager);

  let page = 0;
  const pageSize = 12;
  function showTickets() {
    const needle = search.value.trim().toLowerCase();
    const matches = tickets.filter((row) =>
      row.text.toLowerCase().includes(needle) &&
      (!category.value || row.label === category.value) &&
      (!split.value || row.split === split.value),
    );
    const pageCount = Math.max(1, Math.ceil(matches.length / pageSize));
    page = Math.min(page, pageCount - 1);
    hits.textContent = `${matches.length} matching requests`;
    results.replaceChildren(table(["Request", "Department", "Split", "Scenario family"],
      matches.slice(page * pageSize, (page + 1) * pageSize).map((r) => [r.text, r.label, r.split, r.family])));
    previous.disabled = page === 0;
    next.disabled = page >= pageCount - 1;
    pager.hidden = pageCount === 1;
    pageStatus.textContent = `Page ${page + 1} of ${pageCount}`;
  }
  for (const [control, event] of [[search, "input"], [category, "change"], [split, "change"]]) {
    control.addEventListener(event, () => { page = 0; showTickets(); });
  }
  previous.addEventListener("click", () => { page -= 1; showTickets(); });
  next.addEventListener("click", () => { page += 1; showTickets(); });
  const method = text("section", undefined, "panel section-block");
  method.append(text("h2", "How the classifier learns"),
    text("p", "Related scenarios stay in one split. The model fits word and phrase weights on training requests, then scores held-out requests with the same features.", "muted"),
    text("p", `The dataset audit found ${audit.exact_duplicates} exact duplicates and ${audit.cross_family_near_duplicates} cross-family pairs over the similarity cutoff.`, "muted demo-note"));
  dataBox.replaceChildren(summary, browser, method);
  showTickets();
}

const loaded = new Set();
let evidence;
function loadEvidence() {
  evidence ||= readJson("/evidence.json").catch((error) => {
    evidence = undefined;
    throw error;
  });
  return evidence;
}
async function loadView(view) {
  if (view === "classifier" || loaded.has(view)) return;
  loaded.add(view);
  try {
    if (view === "model-lab") renderLab(await loadEvidence());
    else renderDataset(await readJson("/dataset.json"));
  } catch (error) {
    loaded.delete(view);
    const box = $(view === "dataset" ? "#dataset-content" : "#lab-content");
    const retry = text("button", "Try again");
    retry.addEventListener("click", () => loadView(view), {once: true});
    box.replaceChildren(text("p", error.message, "form-error"), retry);
  }
}

function navigation() {
  const hash = location.hash.slice(1);
  if (hash === "workspace") return;
  const view = Object.hasOwn(views, hash) ? hash : "classifier";
  for (const link of document.querySelectorAll("[data-view]")) {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  for (const name of Object.keys(views)) $(`#${name}-view`).hidden = name !== view;
  $("#location-label").textContent = views[view];
  document.title = `${views[view]} | CampusResolve`;
  loadView(view);
}

window.addEventListener("hashchange", () => {
  navigation();
  if (location.hash !== "#workspace") window.scrollTo(0, 0);
});
navigation();
loadEvidence().then(({report}) => {
  $("#model-name").textContent = report.models[report.selected_model].name;
}).catch(() => { /* The classifier can run without its evidence section. */ });
