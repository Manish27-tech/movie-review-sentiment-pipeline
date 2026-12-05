const $ = (selector) => document.querySelector(selector);

const review = $("#review");
const threshold = $("#threshold");
const thresholdValue = $("#threshold-value");
const predictButton = $("#predict");
const resultCard = $("#result");
const termList = $("#term-list");
const exampleButtons = $("#example-buttons");

let examples = [];

function setText(selector, value) {
  const element = $(selector);
  if (element) element.textContent = value;
}

function renderMetrics(metrics) {
  const strip = $("#metric-strip");
  strip.innerHTML = "";
  const entries = [
    ["accuracy", "accuracy"],
    ["macro_f1", "macro F1"],
    ["roc_auc", "ROC AUC"],
  ];
  entries.forEach(([key, label]) => {
    if (metrics[key] === undefined) return;
    const item = document.createElement("div");
    item.className = "metric";
    item.innerHTML = `<strong>${Number(metrics[key]).toFixed(3)}</strong><span>${label}</span>`;
    strip.appendChild(item);
  });
}

function renderTerms(terms) {
  termList.innerHTML = "";
  if (!terms || !terms.length) {
    termList.innerHTML = '<span class="muted small">No nonzero term contributions for this text.</span>';
    return;
  }
  terms.forEach((item) => {
    const direction = item.weight >= 0 ? "positive" : "negative";
    const term = document.createElement("span");
    term.className = `term ${direction}`;
    term.innerHTML = `<b>${item.term}</b><small>${item.weight > 0 ? "+" : ""}${Number(item.weight).toFixed(3)}</small>`;
    termList.appendChild(term);
  });
}

function renderPrediction(prediction) {
  resultCard.classList.remove("hidden");
  const sentiment = $("#sentiment");
  sentiment.textContent = prediction.sentiment;
  sentiment.className = `sentiment ${prediction.sentiment}`;
  setText("#confidence", `${(prediction.confidence * 100).toFixed(1)}% confidence at threshold ${prediction.threshold.toFixed(2)}`);
  const positive = prediction.probabilities.positive;
  const negative = prediction.probabilities.negative;
  setText("#positive-prob", `${(positive * 100).toFixed(0)}%`);
  setText("#positive-value", positive.toFixed(2));
  setText("#negative-value", negative.toFixed(2));
  $("#positive-bar").style.width = `${positive * 100}%`;
  $("#negative-bar").style.width = `${negative * 100}%`;
  const degrees = Math.round(positive * 360);
  $("#gauge-ring").style.background = `conic-gradient(var(--teal) ${degrees}deg, var(--teal-soft) ${degrees}deg)`;
  renderTerms(prediction.top_terms);
  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function predict() {
  const text = review.value.trim();
  if (!text) {
    review.focus();
    return;
  }
  predictButton.disabled = true;
  predictButton.textContent = "Reading…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, threshold: Number(threshold.value) }),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || "Prediction failed");
    }
    renderPrediction(await response.json());
  } catch (error) {
    resultCard.classList.remove("hidden");
    setText("#sentiment", "Unavailable");
    setText("#confidence", error.message);
  } finally {
    predictButton.disabled = false;
    predictButton.innerHTML = 'Analyse review <span>→</span>';
  }
}

function addExample(example) {
  const button = document.createElement("button");
  button.className = "example";
  button.type = "button";
  button.textContent = example.text.slice(0, 72) + (example.text.length > 72 ? "…" : "");
  button.title = example.text;
  button.addEventListener("click", () => {
    review.value = example.text;
    review.dispatchEvent(new Event("input"));
    review.focus();
  });
  exampleButtons.appendChild(button);
}

async function boot() {
  review.addEventListener("input", () => {
    setText("#char-count", `${review.value.length.toLocaleString()} characters`);
  });
  threshold.addEventListener("input", () => {
    thresholdValue.textContent = Number(threshold.value).toFixed(2);
  });
  predictButton.addEventListener("click", predict);
  review.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") predict();
  });

  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error("Model metadata unavailable");
    const model = await response.json();
    setText("#model-name", model.best_model.replaceAll("_", " "));
    renderMetrics(model.metrics);
    examples = model.examples || [];
    examples.forEach(addExample);
    const features = $("#feature-list");
    const labels = ["word 1–2 grams", "text statistics", "TF-IDF weighting", "linear models"];
    labels.forEach((label) => {
      const item = document.createElement("span");
      item.className = "feature";
      item.textContent = label;
      features.appendChild(item);
    });
    if (examples.length) review.value = examples[0].text;
    review.dispatchEvent(new Event("input"));
  } catch (error) {
    setText("#model-name", "model not trained");
  }
}

boot();
