const element = (id) => document.getElementById(id);
const integer = new Intl.NumberFormat("en");
const count = (value) => integer.format(Number(value));
const percent = (value) => `${(100 * Number(value)).toFixed(2)}%`;
const decimal = (value, places = 4) => Number(value).toFixed(places);
const modelNames = {
  lightgbm: "LightGBM", xgboost: "XGBoost", catboost: "CatBoost",
  logreg: "Tabular logistic regression", hist_gradient_boosting: "Histogram gradient boosting",
  pca_logreg: "PCA logistic regression", gradient_boosting: "Gradient boosting", random_forest: "Random forest",
  decision_tree: "Decision tree", adaboost: "AdaBoost", tfidf_logreg: "Ingredient TF-IDF",
  stratified_dummy: "Stratified baseline", majority: "Majority baseline",
};

function node(tag, value) {
  const item = document.createElement(tag);
  if (value !== undefined) item.textContent = value;
  return item;
}

function row(heading, values) {
  const item = node("tr");
  const label = node("th");
  label.scope = "row";
  label.append(heading);
  item.append(label, ...values.map((value) => node("td", value)));
  return item;
}

function setupBenchmark(data) {
  const chooser = element("model-select");
  const scores = Object.fromEntries(data.scores.map((score) => [score.model, score]));
  const selectors = new Map();
  element("test-count").textContent = count(data.test_count);
  element("model-count").textContent = count(data.scores.length);
  element("best-score").textContent = decimal(data.scores[0].macro_f1);

  function renderSlices() {
    const slices = data.models[chooser.value].slices.filter((item) => item.slice === element("slice-select").value);
    element("slices").replaceChildren(...slices.sort((a, b) => b.n - a.n).map((item) => {
      const label = item.value.replace(/^en:/, "").replaceAll("-", " ");
      return row(label, [count(item.n), count(item.errors), percent(item.error_rate)]);
    }));
  }

  function inspect(name) {
    chooser.value = name;
    for (const [key, button] of selectors) button.setAttribute("aria-pressed", key === name);
    const model = data.models[name];
    const score = scores[name];
    const error = model.errors[0];
    element("model-name").textContent = modelNames[name];
    element("model-detail").textContent = `${count(model.efficiency[0].fit_rows)} fit rows · ${decimal(score.weighted_f1)} weighted F1 · ${decimal(score.roc_auc_ovr_macro)} macro ROC-AUC`;
    element("error-summary").textContent = `${count(error.errors)} errors on the test set. The most frequent error was ${error.top_actual} → ${error.top_predicted} (${count(error.pair_errors)} products).`;
    element("classes").replaceChildren(...model.classes.map((item) => row(item.class, [item.precision, item.recall, item.f1].map(percent))));
    const header = node("tr");
    for (const label of ["Actual ↓", ...data.classes]) {
      const cell = node("th", label);
      cell.scope = "col";
      header.append(cell);
    }
    const head = node("thead");
    head.append(header);
    const body = node("tbody");
    model.confusion.forEach((values, i) => {
      const item = row(data.classes[i], values.map(count));
      item.cells[i + 1].className = "correct";
      body.append(item);
    });
    element("confusion").replaceChildren(head, body);
    element("roc").alt = `One-vs-rest ROC curves by class for ${modelNames[name]}`;
    element("roc").src = `/roc/${name}`;
    renderSlices();
  }

  for (const score of data.scores) {
    const name = score.model;
    const efficiency = data.models[name].efficiency[0];
    const option = node("option", modelNames[name]);
    option.value = name;
    chooser.append(option);
    const button = node("button", modelNames[name]);
    button.type = "button";
    button.addEventListener("click", () => {
      inspect(name);
      element("model-name").focus({ preventScroll: true });
      element("model-inspector").scrollIntoView();
    });
    selectors.set(name, button);
    const size = (Number(efficiency.bundle_bytes) + Number(efficiency.shared_feature_builder_bytes)) / 1048576;
    element("leaderboard").append(row(button, [decimal(score.macro_f1), percent(score.accuracy), decimal(efficiency.train_time_s, 3),
      decimal(efficiency.infer_ms_per_1k, 3), decimal(size, 3)]));
  }
  chooser.addEventListener("change", () => inspect(chooser.value));
  element("slice-select").addEventListener("change", renderSlices);
  inspect(data.scores[0].model);
  element("benchmark-content").hidden = false;
  element("benchmark-status").hidden = true;
}

function setupPrediction(data) {
  const ingredients = element("ingredients");
  const button = element("predict-button");
  const status = element("predict-status");
  button.disabled = !data.live_prediction;
  status.textContent = data.live_prediction ? "" : "Live prediction requires the saved full-run TF-IDF bundle in nova/models/full/.";
  element("example-button").addEventListener("click", () => {
    ingredients.value = "Wheat flour, sugar, palm oil, cocoa powder, glucose syrup, soy lecithin, artificial vanilla flavour";
    ingredients.focus();
  });
  element("ingredient-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!data.live_prediction || button.disabled) return;
    button.disabled = true;
    status.textContent = "Running the ingredient model…";
    element("prediction-scores").replaceChildren();
    element("predicted-group").textContent = "Model scores";
    try {
      const response = await fetch("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ingredients: ingredients.value }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      element("predicted-group").textContent = `Predicted ${result.group}`;
      for (const [index, score] of result.scores.entries()) {
        const item = node("div");
        item.className = "score-row";
        const label = data.classes[index];
        const meter = node("meter");
        meter.min = 0;
        meter.max = 1;
        meter.value = score;
        meter.setAttribute("aria-label", label);
        item.append(node("span", label), meter, node("span", percent(score)));
        element("prediction-scores").append(item);
      }
      status.textContent = "";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });
}

async function load() {
  try {
    const response = await fetch("/api/benchmark");
    if (!response.ok) throw new Error("Benchmark data was unavailable");
    const data = await response.json();
    setupBenchmark(data);
    setupPrediction(data);
  } catch {
    element("benchmark-status").textContent = "The full benchmark could not load. Check that the submission files are available.";
    element("predict-status").textContent = "The dashboard did not finish loading.";
  }
}

load();
