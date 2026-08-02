const EXAMPLE_CUSTOMER = {
  Gender: "Female",
  SeniorCitizen: "No",
  Partner: "Yes",
  Dependents: "No",
  tenure: 12,
  PhoneService: "Yes",
  MultipleLines: "No",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  OnlineBackup: "Yes",
  DeviceProtection: "No",
  TechSupport: "No",
  StreamingTV: "Yes",
  StreamingMovies: "No",
  Contract: "Month-to-month",
  PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
  MonthlyCharges: 70.7,
  TotalCharges: 848.4,
};

const NUMERIC_FIELDS = new Set(["tenure", "MonthlyCharges", "TotalCharges"]);

const form = document.getElementById("customer-form");
const predictButton = document.getElementById("predict-button");
const resultPlaceholder = document.getElementById("result-placeholder");
const resultContent = document.getElementById("result-content");
const resultError = document.getElementById("result-error");
const resultBadge = document.getElementById("result-badge");
const probabilityFill = document.getElementById("probability-fill");
const probabilityValue = document.getElementById("probability-value");
const confidenceValue = document.getElementById("confidence-value");

document.getElementById("fill-example").addEventListener("click", () => {
  for (const [field, value] of Object.entries(EXAMPLE_CUSTOMER)) {
    form.elements[field].value = value;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const payload = {};
  for (const [field] of Object.entries(EXAMPLE_CUSTOMER)) {
    const rawValue = form.elements[field].value;
    payload[field] = NUMERIC_FIELDS.has(field) ? Number(rawValue) : rawValue;
  }

  predictButton.disabled = true;
  predictButton.textContent = "Predicting...";
  hideError();

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();

    if (!response.ok) {
      throw new Error(formatApiError(body));
    }
    showResult(body);
  } catch (err) {
    showError(err.message || "Something went wrong contacting the API.");
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Predict Churn";
  }
});

function showResult(result) {
  resultPlaceholder.classList.add("hidden");
  resultError.classList.add("hidden");
  resultContent.classList.remove("hidden");

  const isChurn = result.predicted_class === 1;
  resultBadge.textContent = result.prediction;
  resultBadge.className = `badge ${isChurn ? "churn" : "no-churn"}`;

  const percent = Math.round(result.probability * 1000) / 10;
  probabilityFill.style.width = `${percent}%`;
  probabilityValue.textContent = `${percent}%`;
  confidenceValue.textContent = result.confidence;
}

function showError(message) {
  resultPlaceholder.classList.add("hidden");
  resultContent.classList.add("hidden");
  resultError.classList.remove("hidden");
  resultError.textContent = message;
}

function hideError() {
  resultError.classList.add("hidden");
}

function formatApiError(body) {
  if (Array.isArray(body.detail)) {
    return body.detail
      .map((item) => `${item.loc?.at(-1) ?? "field"}: ${item.msg}`)
      .join("\n");
  }
  return body.detail || body.error || "Prediction failed.";
}
