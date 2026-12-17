const form = document.querySelector("#prediction-form");
const submitButton = form.querySelector("button[type='submit']");
const resultEmpty = document.querySelector("#result-empty");
const resultContent = document.querySelector("#result-content");
const riskLevel = document.querySelector("#risk-level");
const probabilities = document.querySelector("#probabilities");
const errorMessage = document.querySelector("#error-message");

function showProbabilities(values) {
  probabilities.replaceChildren();

  for (const [label, value] of Object.entries(values)) {
    const percent = Math.max(0, Math.min(100, value * 100));
    const row = document.createElement("div");
    row.className = "probability-row";

    const meta = document.createElement("div");
    meta.className = "probability-meta";
    const category = document.createElement("span");
    category.textContent = label;
    const score = document.createElement("span");
    score.textContent = `${percent.toFixed(1)}%`;
    meta.append(category, score);

    const track = document.createElement("div");
    track.className = "probability-track";
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", `${label} probability`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", percent.toFixed(1));

    const fill = document.createElement("div");
    fill.className = `probability-fill ${label.split(" ")[0]}`;
    fill.style.width = `${percent}%`;
    track.append(fill);
    row.append(meta, track);
    probabilities.append(row);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorMessage.hidden = true;
  submitButton.disabled = true;
  submitButton.querySelector("span:first-child").textContent = "Calculating…";

  const formValues = Object.fromEntries(new FormData(form).entries());
  const payload = Object.fromEntries(
    Object.entries(formValues).map(([name, value]) => [name, Number(value)]),
  );

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();

    if (!response.ok) {
      const details = Array.isArray(result.detail)
        ? result.detail.map((item) => item.msg).join("; ")
        : result.detail;
      throw new Error(details || "The prediction request could not be completed.");
    }

    riskLevel.textContent = result.risk_level;
    riskLevel.className = `risk-pill risk-${result.risk_level.split(" ")[0]}`;
    showProbabilities(result.class_probabilities);
    resultEmpty.hidden = true;
    resultContent.hidden = false;
  } catch (error) {
    errorMessage.textContent = error.message || "Unable to connect to the prediction API.";
    errorMessage.hidden = false;
    resultContent.hidden = true;
    resultEmpty.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.querySelector("span:first-child").textContent = "Estimate risk";
  }
});
