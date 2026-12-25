export type Occupation = "Professional" | "Retired" | "Self_Employed" | "Student";
export type CityTier = "Tier_1" | "Tier_2" | "Tier_3";

export interface PredictRequestPayload {
  Income: number;
  Age: number;
  Dependents: number;
  Occupation: Occupation;
  City_Tier: CityTier;
  Loan_Repayment: number;
  Insurance: number;
  Eating_Out: number;
  Entertainment: number;
  Education: number;
  Miscellaneous: number;
}

export interface TopFactor {
  feature: string;
  permutation_mae_increase: number;
}

export interface PredictResponsePayload {
  predicted_disposable_income: number;
  monthly_expenditure: number;
  emergency_fund: number;
  fund_low: number;
  fund_high: number;
  entered_expenses_total: number;
  warnings: string[];
  top_factors: TopFactor[];
}
