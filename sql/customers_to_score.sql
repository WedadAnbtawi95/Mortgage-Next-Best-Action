-- Select the features required for batch scoring
SELECT
  customer_id,
  age,
  employment_type,
  income_monthly,
  payment_to_income,
  mortgage_balance,
  loan_age_months,
  income_change_pct,
  savings_balance,
  n_missed_12m,
  days_past_due,
  app_logins_30d,
  salary_at_bank,
  auto_debit,
  vulnerable
FROM `{project}.{dataset}.{table}`
WHERE days_past_due > 0