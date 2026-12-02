const views = ["overview", "predict", "insights", "methodology"];

function showView(name) {
  if (!views.includes(name)) return;
  document.querySelectorAll(".view").forEach((view) => {
    view.classList.toggle("active", view.id === `view-${name}`);
  });
  document.querySelectorAll("[data-view]").forEach((button) => {
    if (button.classList.contains("nav-link")) {
      button.classList.toggle("active", button.dataset.view === name);
    }
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll("[data-view]").forEach((element) => {
  element.addEventListener("click", (event) => {
    event.preventDefault();
    showView(element.dataset.view);
  });
});

const themeToggle = document.getElementById("theme-toggle");
const themeSymbol = document.getElementById("theme-symbol");
const themeWord = document.querySelector(".theme-word");

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const dark = theme === "dark";
  themeSymbol.textContent = dark ? "☀" : "☾";
  themeWord.textContent = dark ? "Light" : "Dark";
  try { localStorage.setItem("sleeplens-theme", theme); } catch (_) {}
}
applyTheme(document.documentElement.dataset.theme || "light");
themeToggle.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});

const form = document.getElementById("prediction-form");
const runButton = document.getElementById("run-prediction");
const loadingCard = document.getElementById("loading-card");
const errorCard = document.getElementById("error-card");
const resultsPanel = document.getElementById("results-panel");

const sampleProfile = {
  A2: "Public university",
  A4: "21 - 23",
  A5: "Woman",
  A6: "3rd year",
  A7: "With family",
  A8: "No",
  A9: "2 to less than 4 hours",
  A10: "1-2 days per week",
  E1: "Moderate",
  E2: "1 - 2 nights a week",
  B1: "5",
  B2: "16–30 minutes",
  B3: "3",
  B4: "2",
  B5: "1",
  B6: "No",
  B7: "Academic work / study",
  B8: "4 to less than 6 hours",
  B9: "11:00–11:59 p.m.",
  C2: "6.5"
};

function loadSampleProfile() {
  Object.entries(sampleProfile).forEach(([name, value]) => {
    const field = form.elements.namedItem(name);
    if (field) field.value = value;
  });
  resultsPanel.hidden = true;
  errorCard.hidden = true;
}
document.getElementById("reset-sample").addEventListener("click", loadSampleProfile);

function buildPayload() {
  const data = new FormData(form);
  return {
    academic: {
      A2: data.get("A2"),
      A4: data.get("A4"),
      A5: data.get("A5"),
      A6: data.get("A6"),
      A7: data.get("A7"),
      A8: data.get("A8"),
      A9: data.get("A9"),
      A10: data.get("A10"),
      E1: data.get("E1"),
      E2: data.get("E2")
    },
    phone: {
      B1: Number(data.get("B1")),
      B2: data.get("B2"),
      B3: Number(data.get("B3")),
      B4: Number(data.get("B4")),
      B5: Number(data.get("B5")),
      B6: data.get("B6"),
      B7: data.get("B7"),
      B8: data.get("B8"),
      B9: data.get("B9")
    },
    sleep: { C2: Number(data.get("C2")) }
  };
}

function showPrediction(data) {
  const e1 = data.e1;
  const e2 = data.e2;
  const e3 = data.e3;

  document.getElementById("e1-phone").textContent = `${Number(e1.phone_only_hours).toFixed(2)} h`;
  document.getElementById("e1-combined").textContent = `${Number(e1.combined_hours).toFixed(2)} h`;

  const classNode = document.getElementById("e2-class");
  classNode.textContent = e2.predicted_class;
  classNode.style.color = e2.class_code === 1 ? "var(--error)" : "var(--success)";
  const shortProb = Number(e2.short_sleep_probability) * 100;
  document.getElementById("e2-probability").textContent = `${shortProb.toFixed(1)}%`;
  document.getElementById("e2-probability-bar").style.width = `${Math.max(0, Math.min(100, shortProb))}%`;

  document.getElementById("e3-score").textContent = `${Number(e3.exhaustion_composite).toFixed(2)} / 5`;
  resultsPanel.hidden = false;
  resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;

  errorCard.hidden = true;
  resultsPanel.hidden = true;
  loadingCard.hidden = false;
  runButton.disabled = true;
  runButton.querySelector("span").textContent = "Running models…";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload())
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || "The prediction request could not be completed.");
    showPrediction(body.predictions);
  } catch (error) {
    errorCard.textContent = `${error.message} If you are viewing this page locally, run it through Vercel Dev rather than opening index.html directly.`;
    errorCard.hidden = false;
  } finally {
    loadingCard.hidden = true;
    runButton.disabled = false;
    runButton.querySelector("span").textContent = "Run all three experiments";
  }
});

async function checkApi() {
  const status = document.getElementById("api-status");
  const label = status.querySelector("span");
  try {
    const response = await fetch("/api/predict", { method: "GET" });
    if (!response.ok) throw new Error("API unavailable");
    const data = await response.json();
    status.classList.add("ready");
    label.textContent = data.status === "ready" ? "Model API ready" : "API online";
  } catch (_) {
    status.classList.add("offline");
    label.textContent = "API not connected";
  }
}
checkApi();
