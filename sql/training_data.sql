-- Training sample from the randomized test
SELECT
  customer_id,
  age,
  employment_type,
  income_monthly,
  monthly_payment,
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
  vulnerable,
  action,
  propensity,
  cured
FROM `{project}.{dataset}.mortgage_arrears`
WHERE action IN ('no_action', 'app_notification', 'sms_reminder', 'phone_call', 'payment_arrangement')
  AND propensity > 0
  AND cured IS NOT NULL
  AND income_monthly > 0
  AND days_past_due > 0