# Combinatorial Quality Assurance & ML Logistics Dispatch Optimizer

An end-to-end Machine Learning Engineering and Operations Research project that combines **combinatorial probability** ($C(n, r)$ and $P(n, r)$) with **supervised machine learning** to detect Service Level Agreement (SLA) failures and optimize multi-order dispatch sequences.

---

## Project Overview
In high-volume manufacturing and delivery logistics, inspecting every unit or testing every route brute-force is computationally expensive, while post-incident reporting fails to prevent customer churn. Across **50,000 operational records** (`49,132` completed orders), this project solves three core problems:

1. **Statistical Quality Assurance (Hypergeometric Combinations):** Models late deliveries (`36.57%` baseline defect rate) using the Hypergeometric distribution to quantify audit failure risks across regional hubs (`City_A` through `City_D`).
2. **Leakage-Free SLA Failure Prediction (`0.8920` ROC-AUC):** Uses unbiased combinatorial best-subset selection ($\binom{8}{4} = 70$) to identify the leanest 4-feature predictor set (`weather_severity`, `traffic_code`, `distance_km`, and engineered `required_speed_kmh`) without post-delivery data leakage.
3. **Permutation-Based Dispatch Routing ($n!$):** Evaluates all $P(n, n) = n!$ drop-off sequences for batched orders, weighting overdue penalties by each order's ML-predicted failure probability.

---

## Key Analytical Findings
* **Weather Dominates SLA Failures:** Exploratory analysis revealed that adverse weather drives late delivery rates from **24.49%** (`Clear`) to **69.18%** (`Rain`) and **89.19%** (`Storm`), whereas traffic congestion alone shifts late rates by ~4 percentage points (`34.66%` to `38.65%`).
* **Velocity Constraints Outrank Driver Ratings:** Combinatorial subset search proved that physical transit velocity (`required_speed_kmh`) combined with weather and distance achieves **0.8920 ROC-AUC** (`80.67%` accuracy), outperforming models reliant on historical driver ratings or meal-hour flags.
* **Systemic Audit Risk:** Under a strict QA sampling plan ($n = 20$ random orders, acceptance threshold $c \le 3$ defects), every operating city exhibited less than a **6.3%** probability of passing audit—justifying automated pre-dispatch ML intervention.

| Regional Hub | Completed Orders ($N$) | Late Deliveries ($K$) | Defect Rate | Pass Probability ($P(X \le 3)$ in $n=20$) |
| :--- | :---: | :---: | :---: | :---: |
| **City_A** | 19,527 | 7,341 | 37.59% | 2.65% |
| **City_B** | 14,627 | 5,586 | 38.19% | 2.34% |
| **City_C** | 10,006 | 3,314 | 33.12% | 6.26% |
| **City_D** | 4,972 | 1,727 | 34.73% | 4.63% |

---

## Pipeline Architecture
1. **Data Cleaning:** Filtered `868` cancelled records (`100%` of target nulls), validated physical bounds, and isolated post-delivery leakage features (`actual_delivery_time_minutes`, `customer_rating`, `tip_amount`).
2. **Feature Engineering:** Created pre-dispatch physical features including `est_transit_mins`, `required_speed_kmh`, and `prep_time_ratio`.
3. **Combinatorial Subset Selection:** Stratified 80/20 train/test split (`39,305` train / `9,827` test) followed by exhaustive $\binom{8}{4}$ evaluation.
4. **Threshold Tuning & Deployment:** Tuned classification cutoffs to maximize F1-Score/Recall for QA alerts and serialized the production pipeline (`logistics_qa_sla_model.joblib`).

---

## Repository Contents
* **Analysis & Modeling Notebook:** Full exploratory data analysis, Hypergeometric QA sampling, feature selection, model training, and dispatch permutation optimization.
* **Trained Model Artifact:** Serialized Random Forest model bundled with feature mappings and the tuned QA risk threshold.
* **Standalone Inference Module:** Reusable prediction function for scoring new incoming orders before dispatch.

---

## Tools & Libraries
* **Core & Combinatorics:** Python 3, `math`, `itertools`
* **Data Analysis & Statistics:** `pandas`, `numpy`, `scipy.stats`
* **Machine Learning & Visualization:** `scikit-learn`, `matplotlib`, `joblib`
