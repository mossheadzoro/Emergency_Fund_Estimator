const inrFormatter = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

const inrPreciseFormatter = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 2,
});

export function formatINR(value: number, showDecimals = false): string {
  if (!Number.isFinite(value)) return "₹0";
  return showDecimals ? inrPreciseFormatter.format(value) : inrFormatter.format(value);
}

export function formatFeatureLabel(feature: string): string {
  return feature.replace(/_/g, " ");
}

export function formatDurationMonths(months: number): string {
  if (!Number.isFinite(months) || months <= 0) return "0 months";
  const years = Math.floor(months / 12);
  const rem = months % 12;
  if (years === 0) return `${months} ${months === 1 ? "month" : "months"}`;
  if (rem === 0) return `${months} months (${years} ${years === 1 ? "yr" : "yrs"})`;
  return `${months} months (${years} ${years === 1 ? "yr" : "yrs"} ${rem} ${rem === 1 ? "mo" : "mos"})`;
}
