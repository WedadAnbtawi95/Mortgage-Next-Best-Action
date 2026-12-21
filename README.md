# Mortgage Next Best Action

**When a mortgage customer misses a payment, what should the bank do next?**

This case study predicts how likely each customer is to get back on track after each possible action,
and recommends the action with the highest expected value for that customer, within business rules
that protect vulnerable customers. It runs locally or on Google Cloud (BigQuery and Cloud Storage),
and includes drift monitoring with retrain triggers.

## 1. Business case

### The problem
Every month, some mortgage customers miss a payment, and they miss it for different reasons:

- **They forgot.** They can pay; a cheap, friendly reminder at the right moment is usually enough.
- **They are under financial stress.** Their income dropped or their savings are gone. A reminder
  does little; they need a conversation or a payment arrangement.

Treating everyone the same wastes money in both directions: calling customers who only forgot costs
advisor time, and sending reminders to customers in real trouble delays the help they need.

### The decision
For each customer who missed a payment, choose one of five actions:

| Action | Cost (assumed) |
|---|---|
| no action | €0 |
| app notification | €0.02 |
| SMS reminder | €0.10 |
| phone call | €6 |
| payment arrangement offer | €20 |

### What success means
Not "predict who repays", but **choose the action that creates the most value for each customer**:

> **expected value of an action = P(back on track within 30 days | action) × €250 − cost**

€250 is the assumed value of a customer getting back on track: the cost avoided by not moving to a
heavier collections stage. An expensive action is only chosen when its *extra* chance of success
pays for it.

### Constraints
- Vulnerable customers and arrears over 45 days **always get personal contact**.
- **Age is not used** by the model; outcomes are checked per age group.
- Every recommendation shows the **expected value of each action**, so it can be explained.
- The model is **monitored** and retrained when the customer population changes.

## 2. The data

| File / BigQuery table | Rows | Purpose |
|---|---|---|
| `mortgage_arrears` | 40,000 | Training data: customer features, the action they got, and whether they were back on track within 30 days |
| `ground_truth` | 40,000 | True success chance per customer and action (evaluation only, never training) |
| `new_month_normal` | 8,000 | A later month with the same kind of customers |
| `new_month_downturn` | 8,000 | A later month during an economic downturn |

The actions were assigned **at random** (a randomised test, 20% each), so differences in outcome come
from the action, not from who was chosen. Features include income, payment-to-income ratio, income
change, savings, missed payments, days past due, app logins, auto debit, employment type and a
vulnerability flag. `income_change_pct` is missing when the salary isn't paid into the bank (30%),
and that missingness carries meaning.

### The key insight

| Customers (share) | none | app | SMS | call | arrangement |
|---|---|---|---|---|---|
| All customers | 44% | 57% | 54% | 61% | 59% |
| Income stable (61%) | 49% | **63%** | 60% | 64% | 59% |
| Income dropped >15% (9%) | 15% | 16% | 15% | 39% | **58%** |

*Share of customers back on track within 30 days, per action.*

For customers with a stable income, a €0.02 app notification almost matches a €6 phone call. For
customers whose income dropped, reminders barely help, while a payment arrangement gets 58% back on
track. **The best action depends on the customer**, so one action for everyone leaves value on the
table.

## 3. The solution

```mermaid
flowchart TD
    A[Customer data<br/>BigQuery or CSV] --> B[DataPreprocessor]
    B --> C[FeatureEngineer]
    C --> D[Uplift model<br/>P repaid for each action]
    D --> E[Policy<br/>expected value + business rules<br/>= best action]
    E --> F[Recommendations<br/>BigQuery table]
    S[ModelSelector<br/>6 models x 2 learners + Hyperopt] -.chooses.-> D
    V[PolicyEvaluator<br/>IPS value per customer] -.scores.-> S
    A -.new batch.-> M[DriftMonitor<br/>PSI + triggers]
    M -.RETRAIN.-> D
```

1. **Prepare:** check the data, cap outliers, transform skewed amounts, add features such as savings
   buffer and income drop.
2. **Predict:** an uplift model predicts each customer's chance of getting back on track under
   **each** of the five actions.
3. **Decide:** the policy computes the expected value per action, removes actions the business rules
   don't allow, and picks the best one.
4. **Evaluate:** policies are judged on the **value of their decisions**, estimated from the
   randomised test with inverse propensity scoring (IPS). The same score is used to choose and tune
   the model.
5. **Monitor:** each new batch is compared with the training data (PSI). Large shifts trigger a
   retrain.

### Why predicting and deciding are separate
- Costs and values change more often than customer behaviour: change the policy, no retraining.
- Business rules must hold 100% of the time, so they are explicit rules, not learned.
- Each recommendation can be explained: expected value per action, and which actions were allowed.
- The decision logic is tested on its own, and works with any model that predicts a chance per action.

### Experiment tracking

The notebook, training and scoring runs can be logged to Vertex AI Experiments.
Each model comparison, each Hyperopt trial, the final training
run and each scoring batch becomes a run with its parameters and metrics.

To enable it, set `GCP_PROJECT`, `VERTEX_EXPERIMENTS=1` and `VERTEX_LOCATION=europe-west4`.
The runs appear in the console under Agent Platform (formerly Vertex AI) → Experiments →
`mortgage-nba`. Without tracking enabled, everything still runs.

### On Google Cloud

```mermaid
flowchart LR
    T[(BigQuery<br/>mortgage_arrears<br/>new months)] -->|read_table| NB[Notebook<br/>model choice]
    NB -->|best_model.json| TR[train.py<br/>Trainer]
    T -->|training_data.sql| TR
    TR -->|model.joblib| GCS[(Cloud Storage)]
    GCS --> P[predict.py<br/>Predictor]
    T -->|customers_to_score.sql| P
    P -->|append| R[(BigQuery<br/>recommendations<br/>drift_reports)]
    NB -.runs.-> EXP[Vertex AI Experiments<br/>Agent Platform]
    TR -.runs.-> EXP
    P -.runs.-> EXP
```

## 4. Results from the latest run

I evaluated the policies on the held-out test set of 12,000 customers. The table uses the
simulated ground truth to calculate value; the IPS column is what I could estimate from the
randomly assigned actions alone. Business rules are applied to all policies.

| Policy | True net value / customer | IPS estimate | Back on track | Cost / customer |
|---|---:|---:|---:|---:|
| Always no action | €113.22 | €114.40 | 45.4% | €0.37 |
| Always payment arrangement | €125.85 | €126.17 | 58.3% | €20.00 |
| Random | €133.11 | €134.26 | 55.4% | €5.32 |
| Always SMS | €137.59 | €138.08 | 55.2% | €0.46 |
| Always app notification | €143.97 | €145.33 | 57.7% | €0.39 |
| Always phone call | €145.06 | €145.83 | 60.4% | €6.00 |
| Simple rule | €145.06 | €145.78 | 58.4% | €0.82 |
| **Next Best Action** | **€158.49** | **€162.46** | **65.1%** | **€4.27** |
| Best possible | €164.90 | €168.01 | 68.4% | €5.99 |

The model adds €13.43 per customer over the best fixed action (a phone call), capturing 68% of
the possible gain. This is a result from the simulation, not an estimate of real bank savings.

### Model selection

The best of the 12 learner/estimator combinations was the S-learner with XGBoost. Its mean
cross-validation policy value was €160.91 (standard deviation €1.75). I then ran five Hyperopt
trials. The selected parameters were:

| Parameter | Value |
|---|---:|
| `colsample_bytree` | 0.8291 |
| `learning_rate` | 0.0171 |
| `max_depth` | 6 |
| `n_estimators` | 150 |
| `subsample` | 0.6588 |

The run used three cross-validation folds and a 70/30 train/test split. Five trials is a small
search, so I would run a larger search before settling on the configuration.

### Rules and fairness

The eligibility rules changed the recommendation for 2.9% of test customers. In this run, true
net value moved from €158.30 without the rules to €158.49 with them. The rules are there to
protect customers, not to improve the value score.

For customers with an income drop of more than 15%, the model recommended a payment arrangement
84% of the time. For the stable-income segment, it recommended an app notification 56% of the
time and a call 36% of the time.

Age was excluded from training and used for the fairness review. The 65+ group received more
calls (55.4%) than the under-35 group (30.9%). This is worth investigating; excluding age does
not rule out differences driven by correlated features.

### Monitoring

The normal month returned `OK`; the downturn month returned `RETRAIN`. Savings balance had a PSI
of 0.31, income change had a PSI of 0.21, and the recommended action mix shifted (PSI 0.19).
The monitor also flagged lower cure rates for several actions. I would investigate the shift
and check the data before starting a retrain.

## 5. Project structure

The main components are:

```
data/                     the simulated data files
sql/                      BigQuery queries: training data, customers to score, data quality, EDA
src/
  config.py               Config: actions, costs, value of a repayment, rule thresholds
  data_preprocessing.py   DataPreprocessor (load, check, inspect) and FeatureEngineer
  model.py                BaseModel, MultiTLearner, MultiSLearner and ModelSelector (comparison, Hyperopt)
  experiments.py          ExperimentTracker for optional Vertex AI experiment tracking
  policy.py               Policy: expected value, business rules (eligibility), best action
  evaluation.py           PolicyEvaluator: policy value with IPS, and the true value for simulated data
  monitoring.py           DriftMonitor: PSI drift checks, prediction and performance drift, triggers
  bigquery_io.py          BigQueryIO: read from / write to BigQuery, or local files without Google Cloud
  train.py                Trainer and ModelStore (save/load locally or in Cloud Storage)
  predict.py              Predictor: drift check, recommendations, results to BigQuery
notebooks/
  mortgage_next_best_action.ipynb   the full analysis, step by step
tests/                    data, model and policy, monitoring, BigQuery and the train/predict pipeline
```

The main flow in code (the latest run selected the S-learner with XGBoost):

```python
selector = ModelSelector(X_train, action, cured, propensity)
comparison = selector.compare() # 6 models x 2 learners
best_params, trials = selector.tune(MultiSLearner, "xgboost")    # Hyperopt

learner = MultiTLearner(BaseModel("xgboost", **best_params)).fit(X_train, action, cured)
recommendations = Policy().recommend(learner.predict_cure_proba(X_new), customers=X_new)
decision = DriftMonitor(reference=X_train).check(X_new)["decision"]
```

## 6. Technical details

### Pre-processing and feature engineering
- **Checks:** required columns, known actions, valid propensities, no unexpected missing values,
  no negative amounts, 0/1 flags.
- **Missing income change** is kept: median plus a "was missing" flag for linear models; tree
  models handle it natively. The `income_dropped` feature stays missing when unknown.
- **Outliers** are capped at the 1st and 99th percentile of the training data.
- **Right-skewed amounts** (savings skew ≈ 7, balance 1.5, income 1.2) get `log1p` for the linear
  model; tree models don't need it.
- **New features:** `savings_buffer_months`, `income_dropped`, `repeat_misser`, `log_days_past_due`.
- All of this runs inside the model pipelines, learned on training data only.

### Models
- **Multi T-learner:** one model per action. **Multi S-learner:** one model with the action as
  features, scored once per action.
- **Six base models:** logistic regression, random forest, histogram gradient boosting, CatBoost,
  XGBoost, LightGBM, compared with 3-fold cross-validation on the training set.
- **Hyperopt:** tunes the best combination on the same objective.
- **The objective is policy value, not accuracy:** a model can rank well and still choose poorly.

### Evaluation with IPS
Customers whose random action matches the policy's choice show what the policy achieves; weighting
them by 1 / propensity corrects for how likely that match was. With logged data from a non-random
policy, the same method works as long as the propensities are recorded and never zero.

### Drift monitoring
| Decision | When |
|---|---|
| RETRAIN | PSI > 0.25 in a key feature, a large shift in the action mix, or a cure-rate drop of 5+ points |
| INVESTIGATE | PSI 0.10–0.25, or missing values up by 5+ points (check the source before retraining) |
| OK | nothing to do |

## 7. How to run

Locally (no Google Cloud needed):

```bash
pip install -r requirements.txt
pytest
cd notebooks && jupyter notebook mortgage_next_best_action.ipynb   # analysis; saves models/best_model.json
cd .. && python -m mortgage_nba.train                              # train the production model
python -m mortgage_nba.predict --table new_month_downturn          # results in outputs/
```

The model comparison and tuning take a while. The run shown here used `MAX_EVALS = 5` and
`N_SPLITS = 3` in the notebook.

### Experiment tracking

The notebook can log tuning runs to Vertex AI Experiments. Set `VERTEX_EXPERIMENTS=1` and
`GCP_PROJECT` to enable it. The latest run used the `mortgage-nba` experiment in `europe-west4`.
Without tracking enabled, the notebook still runs.

### On Google Cloud
1. Set the project: `export GCP_PROJECT=<project-id> BQ_DATASET=mortgage_nba BQ_LOCATION=EU`.
   Never commit project ids, keys or service-account files (`.env` is in `.gitignore`).
2. Upload the data once: `python -m mortgage_nba.bigquery_io`
3. Create a bucket: `gcloud storage buckets create gs://<project-id>-models --location=europe-west4`
4. Train and score:
   ```bash
   python -m mortgage_nba.train --output gs://<project-id>-models/model.joblib
   python -m mortgage_nba.predict --table new_month_downturn --model gs://<project-id>-models/model.joblib
   ```
   Recommendations and drift reports are appended to the BigQuery tables `recommendations` and
   `drift_reports`. `--fail-on-retrain` exits with code 1 on RETRAIN, so a scheduler can start
   retraining. With tracking enabled, the notebook, training and scoring runs are also logged to Vertex AI Experiments.

## 8. Limitations and next steps
- **Simulated data:** real effects are usually smaller and noisier.
- **One decision at one moment:** real collections is a sequence of actions, and timing matters.
- **Random test assumed:** real data usually comes from existing rules; IPS then needs logged
  propensities, and some exploration must be kept so the model can keep learning.
- **Next steps:** a pilot against a random control group; customer-specific value of a cure;
  a fairness and rules review with the business and compliance.
