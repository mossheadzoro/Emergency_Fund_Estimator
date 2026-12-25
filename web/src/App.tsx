import { FormEvent, useMemo, useState } from "react";
import { CityTier, Occupation, PredictRequestPayload, PredictResponsePayload } from "./types";
import { formatDurationMonths, formatFeatureLabel, formatINR } from "./utils/format";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

interface FormState {
  Income: string;
  Age: string;
  Dependents: string;
  Occupation: Occupation;
  City_Tier: CityTier;
  Loan_Repayment: string;
  Insurance: string;
  Eating_Out: string;
  Entertainment: string;
  Education: string;
  Miscellaneous: string;
}

const DEFAULT_FORM: FormState = {
  Income: "45000",
  Age: "34",
  Dependents: "2",
  Occupation: "Professional",
  City_Tier: "Tier_2",
  Loan_Repayment: "2500",
  Insurance: "1500",
  Eating_Out: "1200",
  Entertainment: "1000",
  Education: "2000",
  Miscellaneous: "800",
};

const PRESETS: Record<string, FormState> = {
  "Low Income": {
    Income: "15000",
    Age: "22",
    Dependents: "0",
    Occupation: "Student",
    City_Tier: "Tier_3",
    Loan_Repayment: "0",
    Insurance: "300",
    Eating_Out: "600",
    Entertainment: "400",
    Education: "1000",
    Miscellaneous: "300",
  },
  "High Income": {
    Income: "180000",
    Age: "42",
    Dependents: "2",
    Occupation: "Professional",
    City_Tier: "Tier_1",
    Loan_Repayment: "0",
    Insurance: "6500",
    Eating_Out: "5000",
    Entertainment: "4000",
    Education: "8000",
    Miscellaneous: "3000",
  },
  "With Loan": {
    Income: "65000",
    Age: "36",
    Dependents: "3",
    Occupation: "Self_Employed",
    City_Tier: "Tier_1",
    Loan_Repayment: "14500",
    Insurance: "2200",
    Eating_Out: "1800",
    Entertainment: "1400",
    Education: "3500",
    Miscellaneous: "1200",
  },
};

const MONETARY_EXPENSE_FIELDS: Array<{
  key: keyof Pick<
    FormState,
    "Loan_Repayment" | "Insurance" | "Eating_Out" | "Entertainment" | "Education" | "Miscellaneous"
  >;
  label: string;
  hint: string;
}> = [
  { key: "Loan_Repayment", label: "Loan Repayment (₹ / mo)", hint: "Monthly EMI or debt repayment" },
  { key: "Insurance", label: "Insurance (₹ / mo)", hint: "Health, life, or term premiums" },
  { key: "Eating_Out", label: "Eating Out (₹ / mo)", hint: "Dining out and food delivery" },
  { key: "Entertainment", label: "Entertainment (₹ / mo)", hint: "Streaming, outings, leisure" },
  { key: "Education", label: "Education (₹ / mo)", hint: "Tuition, courses, school fees" },
  { key: "Miscellaneous", label: "Miscellaneous (₹ / mo)", hint: "Other regular monthly outlays" },
];

export default function App() {
  const [form, setForm] = useState<FormState>(DEFAULT_FORM);
  const [monthlySaving, setMonthlySaving] = useState<string>("8000");
  const [result, setResult] = useState<PredictResponsePayload | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  const updateField = <K extends keyof FormState>(key: K, value: FormState[K]) => {
    setForm((prev) => ({ ...prev, [key]: value }));
    setFieldErrors((prev) => {
      if (!prev[key]) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  };

  const validateAndBuildPayload = (): PredictRequestPayload | null => {
    const errors: Record<string, string> = {};
    const income = Number(form.Income);
    const age = Number(form.Age);
    const dependents = Number(form.Dependents);

    if (!Number.isFinite(income) || income <= 0) {
      errors.Income = "Monthly income must be greater than ₹0.";
    }
    if (!Number.isInteger(age) || age < 18 || age > 64) {
      errors.Age = "Age must be a whole number between 18 and 64.";
    }
    if (!Number.isInteger(dependents) || dependents < 0 || dependents > 4) {
      errors.Dependents = "Dependents must be a whole number from 0 to 4.";
    }

    const expenses: Record<string, number> = {};
    for (const field of MONETARY_EXPENSE_FIELDS) {
      const val = Number(form[field.key]);
      if (!Number.isFinite(val) || val < 0) {
        errors[field.key] = `${field.label.split(" (")[0]} must be ₹0 or greater.`;
      } else {
        expenses[field.key] = val;
      }
    }

    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors);
      setErrorMsg("Please correct the highlighted input fields before calculating.");
      return null;
    }

    setFieldErrors({});
    return {
      Income: income,
      Age: age,
      Dependents: dependents,
      Occupation: form.Occupation,
      City_Tier: form.City_Tier,
      Loan_Repayment: expenses.Loan_Repayment,
      Insurance: expenses.Insurance,
      Eating_Out: expenses.Eating_Out,
      Entertainment: expenses.Entertainment,
      Education: expenses.Education,
      Miscellaneous: expenses.Miscellaneous,
    };
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    const payload = validateAndBuildPayload();
    if (!payload) return;

    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json();
      if (!res.ok) {
        const detail =
          typeof body?.detail === "string"
            ? body.detail
            : Array.isArray(body?.detail)
              ? body.detail.map((d: { loc?: unknown[]; msg?: string }) => `${d.loc?.slice(-1)[0] ?? "Input"}: ${d.msg}`).join("; ")
              : "Prediction request failed.";
        setErrorMsg(detail);
        return;
      }
      setResult(body as PredictResponsePayload);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? `Unable to reach the prediction API: ${err.message}`
          : "Unable to reach the prediction API."
      );
    } finally {
      setLoading(false);
    }
  };

  const plannerStats = useMemo(() => {
    if (!result) return null;
    const savingNum = Number(monthlySaving);
    if (!Number.isFinite(savingNum) || savingNum <= 0) {
      return { valid: false, months: 0, message: "Enter a monthly saving amount above ₹0." };
    }
    if (result.emergency_fund <= 0) {
      return { valid: true, months: 0, message: "Target emergency fund is already ₹0." };
    }
    const months = Math.ceil(result.emergency_fund / savingNum);
    return {
      valid: true,
      months,
      message: formatDurationMonths(months),
    };
  }, [result, monthlySaving]);

  const maxFactorImportance = useMemo(() => {
    if (!result || result.top_factors.length === 0) return 1;
    return Math.max(...result.top_factors.map((f) => f.permutation_mae_increase), 1);
  }, [result]);

  const enteredTotalPreview = useMemo(() => {
    return MONETARY_EXPENSE_FIELDS.reduce((sum, f) => {
      const val = Number(form[f.key]);
      return sum + (Number.isFinite(val) && val > 0 ? val : 0);
    }, 0);
  }, [form]);

  return (
    <div className="app-shell">
      <header className="hero-header">
        <div className="container">
          <div className="badge">6-Month Household Buffer Estimator</div>
          <h1>Emergency Fund Analyser</h1>
          <p className="subtitle">
            Estimate monthly household expenditure and a conformal 6-month emergency fund target from
            11 household profile and expense inputs.
          </p>
        </div>
      </header>

      <main className="container main-grid">
        <section className="card form-card" aria-labelledby="form-heading">
          <div className="card-header-row">
            <h2 id="form-heading">Household Profile &amp; Known Expenses</h2>
            <div className="preset-group" aria-label="Sample household presets">
              {Object.entries(PRESETS).map(([name, preset]) => (
                <button
                  key={name}
                  type="button"
                  className="preset-btn"
                  onClick={() => {
                    setForm(preset);
                    setFieldErrors({});
                    setErrorMsg(null);
                  }}
                >
                  {name}
                </button>
              ))}
            </div>
          </div>

          <form onSubmit={handleSubmit} noValidate>
            <div className="section-label">Demographics &amp; Income</div>
            <div className="fields-grid">
              <div className="field">
                <label htmlFor="Income">Monthly Income (₹)</label>
                <input
                  id="Income"
                  name="Income"
                  type="number"
                  step="any"
                  min="1"
                  value={form.Income}
                  onChange={(e) => updateField("Income", e.target.value)}
                  aria-invalid={Boolean(fieldErrors.Income)}
                />
                <span className="helper-text">
                  {Number(form.Income) > 0 ? formatINR(Number(form.Income)) : "Enter positive monthly income"}
                </span>
                {fieldErrors.Income && <span className="field-error">{fieldErrors.Income}</span>}
              </div>

              <div className="field">
                <label htmlFor="Age">Age (18–64)</label>
                <input
                  id="Age"
                  name="Age"
                  type="number"
                  min="18"
                  max="64"
                  step="1"
                  value={form.Age}
                  onChange={(e) => updateField("Age", e.target.value)}
                  aria-invalid={Boolean(fieldErrors.Age)}
                />
                <span className="helper-text">Primary earner age in years</span>
                {fieldErrors.Age && <span className="field-error">{fieldErrors.Age}</span>}
              </div>

              <div className="field">
                <label htmlFor="Dependents">Dependents (0–4)</label>
                <input
                  id="Dependents"
                  name="Dependents"
                  type="number"
                  min="0"
                  max="4"
                  step="1"
                  value={form.Dependents}
                  onChange={(e) => updateField("Dependents", e.target.value)}
                  aria-invalid={Boolean(fieldErrors.Dependents)}
                />
                <span className="helper-text">Household dependents supported</span>
                {fieldErrors.Dependents && <span className="field-error">{fieldErrors.Dependents}</span>}
              </div>

              <div className="field">
                <label htmlFor="Occupation">Occupation</label>
                <select
                  id="Occupation"
                  name="Occupation"
                  value={form.Occupation}
                  onChange={(e) => updateField("Occupation", e.target.value as Occupation)}
                >
                  <option value="Professional">Professional</option>
                  <option value="Self_Employed">Self Employed</option>
                  <option value="Retired">Retired</option>
                  <option value="Student">Student</option>
                </select>
                <span className="helper-text">Primary income category</span>
              </div>

              <div className="field">
                <label htmlFor="City_Tier">City Tier</label>
                <select
                  id="City_Tier"
                  name="City_Tier"
                  value={form.City_Tier}
                  onChange={(e) => updateField("City_Tier", e.target.value as CityTier)}
                >
                  <option value="Tier_1">Tier 1 (Metro)</option>
                  <option value="Tier_2">Tier 2</option>
                  <option value="Tier_3">Tier 3</option>
                </select>
                <span className="helper-text">Reflects housing &amp; living costs</span>
              </div>
            </div>

            <div className="section-label">
              Known Monthly Expenses{" "}
              <span className="section-total">Total entered: {formatINR(enteredTotalPreview)}</span>
            </div>
            <div className="fields-grid">
              {MONETARY_EXPENSE_FIELDS.map((field) => {
                const val = Number(form[field.key]);
                return (
                  <div className="field" key={field.key}>
                    <label htmlFor={field.key}>{field.label}</label>
                    <input
                      id={field.key}
                      name={field.key}
                      type="number"
                      step="any"
                      min="0"
                      value={form[field.key]}
                      onChange={(e) => updateField(field.key, e.target.value)}
                      aria-invalid={Boolean(fieldErrors[field.key])}
                    />
                    <span className="helper-text">
                      {Number.isFinite(val) && val >= 0 ? `${formatINR(val)} — ${field.hint}` : field.hint}
                    </span>
                    {fieldErrors[field.key] && (
                      <span className="field-error">{fieldErrors[field.key]}</span>
                    )}
                  </div>
                );
              })}
            </div>

            {errorMsg && (
              <div className="alert alert-error" role="alert">
                <strong>Validation / Request Error:</strong> {errorMsg}
              </div>
            )}

            <button
              type="submit"
              className="submit-btn"
              disabled={loading}
              aria-busy={loading}
            >
              {loading ? "Calculating Emergency Fund..." : "Calculate Emergency Fund"}
            </button>
          </form>
        </section>

        <section className="results-column" aria-live="polite" aria-labelledby="results-heading">
          <div className="card result-card">
            <h2 id="results-heading">Estimated Emergency Fund</h2>
            {!result ? (
              <div className="empty-state">
                <p>
                  Enter your monthly income, household profile, and known monthly expenses, then click{" "}
                  <strong>Calculate Emergency Fund</strong> to view your 6-month buffer estimate.
                </p>
              </div>
            ) : (
              <>
                <div className="hero-metric">
                  <div className="hero-metric-label">Recommended 6-Month Emergency Fund</div>
                  <div className="hero-metric-value" data-testid="emergency-fund-value">
                    {formatINR(result.emergency_fund)}
                  </div>
                  <div className="range-pill" data-testid="fund-range">
                    80% Confidence Range: <strong>{formatINR(result.fund_low)}</strong> –{" "}
                    <strong>{formatINR(result.fund_high)}</strong>
                  </div>
                </div>

                <div className="submetrics-grid">
                  <div className="submetric">
                    <span className="submetric-label">Estimated Monthly Expenditure</span>
                    <span className="submetric-value" data-testid="monthly-expenditure-value">
                      {formatINR(result.monthly_expenditure)}
                    </span>
                  </div>
                  <div className="submetric">
                    <span className="submetric-label">Predicted Disposable Income</span>
                    <span className="submetric-value" data-testid="disposable-income-value">
                      {formatINR(result.predicted_disposable_income)}
                    </span>
                  </div>
                </div>

                {result.warnings.length > 0 && (
                  <div className="alert alert-warning" role="status" data-testid="warnings-box">
                    <strong>Warnings</strong>
                    <ul>
                      {result.warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="planner-box">
                  <h3>Months-Saved Planner</h3>
                  <div className="planner-row">
                    <div className="field">
                      <label htmlFor="Monthly_Saving">Monthly Saving Capacity (₹)</label>
                      <input
                        id="Monthly_Saving"
                        type="number"
                        min="1"
                        step="500"
                        value={monthlySaving}
                        onChange={(e) => setMonthlySaving(e.target.value)}
                      />
                    </div>
                    <div className="planner-output" data-testid="planner-result">
                      <span className="planner-label">Time to Reach Target</span>
                      <span className="planner-value">
                        {plannerStats?.message ?? "—"}
                      </span>
                    </div>
                  </div>
                </div>

                {result.top_factors.length > 0 && (
                  <div className="factors-box">
                    <h3>Top Model Drivers (Global Importance)</h3>
                    <ul className="factors-list">
                      {result.top_factors.slice(0, 5).map((factor) => {
                        const pct = Math.min(
                          100,
                          Math.max(8, (factor.permutation_mae_increase / maxFactorImportance) * 100)
                        );
                        return (
                          <li key={factor.feature} className="factor-item">
                            <div className="factor-meta">
                              <span>{formatFeatureLabel(factor.feature)}</span>
                              <span className="factor-score">
                                +{formatINR(factor.permutation_mae_increase)} MAE
                              </span>
                            </div>
                            <div className="factor-bar-bg">
                              <div className="factor-bar-fill" style={{ width: `${pct}%` }} />
                            </div>
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                )}
              </>
            )}

            <p className="disclaimer">
              <strong>Disclaimer:</strong> This output is an automated statistical estimate based on
              historical synthetic household expenditure patterns and is <strong>not financial advice</strong>.
              Consult a qualified financial planner for personalized guidance.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
