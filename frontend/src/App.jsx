import { useState } from "react";

const API_URL = "http://127.0.0.1:8000/predict";

const initialFormData = {
  age: "30",
  job: "management",
  marital: "married",
  education: "tertiary",
  default: "no",
  balance: "1476",
  housing: "yes",
  loan: "no",
  contact: "cellular",
  day: "3",
  month: "jun",
  duration: "199",
  campaign: "4",
  pdays: "-1",
  previous: "0",
  poutcome: "unknown",
};

const numericFields = new Set([
  "age",
  "balance",
  "day",
  "duration",
  "campaign",
  "pdays",
  "previous",
]);

const fields = [
  { name: "age", label: "Age", type: "number" },
  { name: "job", label: "Job" },
  { name: "marital", label: "Marital" },
  { name: "education", label: "Education" },
  { name: "default", label: "Default Credit" },
  { name: "balance", label: "Balance", type: "number" },
  { name: "housing", label: "Housing Loan" },
  { name: "loan", label: "Personal Loan" },
  { name: "contact", label: "Contact" },
  { name: "day", label: "Day", type: "number" },
  { name: "month", label: "Month" },
  { name: "duration", label: "Duration", type: "number" },
  { name: "campaign", label: "Campaign", type: "number" },
  { name: "pdays", label: "Pdays", type: "number" },
  { name: "previous", label: "Previous", type: "number" },
  { name: "poutcome", label: "Previous Outcome" },
];

function buildPayload(formData) {
  return Object.fromEntries(
    Object.entries(formData).map(([key, value]) => {
      if (numericFields.has(key)) {
        return [key, Number(value)];
      }

      return [key, value.trim().toLowerCase()];
    })
  );
}

function App() {
  const [formData, setFormData] = useState(initialFormData);
  const [prediction, setPrediction] = useState(null);
  const [probability, setProbability] = useState(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  function handleChange(event) {
    const { name, value } = event.target;
    setFormData((current) => ({
      ...current,
      [name]: value,
    }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setIsLoading(true);
    setError("");
    setPrediction(null);
    setProbability(null);

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(buildPayload(formData)),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail ? JSON.stringify(data.detail) : "Prediction failed.");
      }

      setPrediction(data.prediction);
      setProbability(data.probability);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to reach the prediction API."
      );
    } finally {
      setIsLoading(false);
    }
  }

  function loadYesExample() {
    setFormData({
      age: "60",
      job: "retired",
      marital: "married",
      education: "secondary",
      default: "no",
      balance: "2500",
      housing: "no",
      loan: "no",
      contact: "cellular",
      day: "15",
      month: "mar",
      duration: "600",
      campaign: "1",
      pdays: "90",
      previous: "2",
      poutcome: "success",
    });
    setPrediction(null);
    setProbability(null);
    setError("");
  }

  function resetForm() {
    setFormData(initialFormData);
    setPrediction(null);
    setProbability(null);
    setError("");
  }

  return (
    <main className="app-shell">
      <section className="panel">
        <div className="heading">
          <p className="eyebrow">Bank Marketing</p>
          <h1>Term Deposit Prediction</h1>
          <p className="subtext">
            Enter a customer profile and submit it to the FastAPI model endpoint.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="prediction-form">
          <div className="form-grid">
            {fields.map((field) => (
              <label className="field" key={field.name}>
                <span>{field.label}</span>
                <input
                  type={field.type ?? "text"}
                  name={field.name}
                  value={formData[field.name]}
                  onChange={handleChange}
                  required
                />
              </label>
            ))}
          </div>

          <div className="actions">
            <button type="submit" disabled={isLoading}>
              {isLoading ? "Predicting..." : "Predict"}
            </button>
            <button type="button" className="secondary" onClick={resetForm}>
              Reset
            </button>
            <button type="button" className="secondary" onClick={loadYesExample}>
              Load Yes Example
            </button>
          </div>
        </form>

        <div className="result-area" aria-live="polite">
          {prediction && (
            <div className={`result ${prediction.toLowerCase()}`}>
              <span>Prediction</span>
              <strong>{prediction}</strong>
              {probability && (
                <p>
                  No: {(probability.no * 100).toFixed(1)}% | Yes:{" "}
                  {(probability.yes * 100).toFixed(1)}%
                </p>
              )}
            </div>
          )}

          {error && <p className="error">{error}</p>}
        </div>
      </section>
    </main>
  );
}

export default App;
