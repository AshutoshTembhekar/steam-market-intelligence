# 🎮 Steam Market Intelligence
### Commercial Traction Prediction & Statistical Analysis of 130K+ Steam Games

> **Can a game developer identify market opportunities and improve the odds of commercial traction before launch?**

This project explores Steam's highly competitive gaming market through statistical analysis, market concentration analysis, genre-level demand–supply comparisons, and pre-launch predictive modelling.

Using a dataset of **130,100 Steam game listings**, this project investigates platform inequality, genre saturation, product attributes associated with commercial traction, and the potential predictive value of pre-release signals.

The objective is to translate market data into evidence-based insights for indie developers, publishers, and stakeholders making product and investment decisions.

---

## 📌 Executive Summary

Steam's gaming catalogue is highly competitive. A substantial portion of listings attracts little measurable review engagement, while a small number of titles capture a disproportionate share of platform attention.

This project implements an analytical and predictive workflow to:

- Quantify market concentration and inequality.
- Explore demand–supply mismatches across genres.
- Evaluate platform accessibility and commercial traction.
- Identify associations between game attributes and engagement.
- Predict commercial traction using pre-launch features.
- Benchmark models using temporal out-of-time validation.

### Project at a Glance

| Metric | Value |
|---|---:|
| Total game listings analysed | 130,100 |
| Dataset size | 414 MB |
| Mature release cohort | 62,950 |
| ML training set | 38,867 |
| ML testing set | 24,083 |
| Target | ≥100 user reviews |
| Best model | Histogram Gradient Boosting |
| Test ROC-AUC | 0.832 |
| Test PR-AUC | 0.563 |
| Precision @ Top 10% | 64.0% |
| Lift @ Top 10% | 4.15× |

---

## 📊 Key Findings

### 1. Extreme Market Concentration

<details>
<summary><strong>View market concentration findings</strong></summary>

- Review engagement exhibits a Gini coefficient of <strong>0.967</strong>.
- The top 1% of titles capture <strong>74.9%</strong> of all platform reviews.
- The bottom 80% of titles struggle to capture meaningful visibility.

The Steam market exhibits a pronounced winner-take-most distribution in review engagement.

</details>

### 2. Genre Saturation and Demand–Supply Imbalance

<details>
<summary><strong>View genre findings</strong></summary>

| Genre | Supply Share | Demand Share | Demand/Supply Ratio |
|---|---:|---:|---:|
| Indie | 70.3% | 46.3% | 0.66× |
| Casual | 43.1% | 18.4% | 0.43× |

The Casual segment also exhibits a reported hit rate of <strong>15.2%</strong>.

These findings highlight the competitive pressure within heavily represented genres and the importance of evaluating market demand relative to catalogue supply.

</details>

### 3. High-Leverage Genres

<details>
<summary><strong>View genre opportunity findings</strong></summary>

| Genre | Demand/Supply Ratio |
|---|---:|
| MMO | 5.79× |
| Action | 1.63× |
| RPG | 1.48× |

These genres demonstrate comparatively higher organic review demand relative to their representation in the analysed catalogue.

</details>

### 4. Multi-Platform Association

<details>
<summary><strong>View platform reach findings</strong></summary>

- Windows-only releases: <strong>22.2% traction rate</strong>
- Releases supporting multiple operating systems: <strong>37.5% traction rate</strong>
- Reported Odds Ratio: <strong>2.10</strong>

The association between multi-platform availability and commercial traction was statistically significant in the analysed sample.

</details>

### 5. Pre-Launch Predictive Performance

<details>
<summary><strong>View model benchmark findings</strong></summary>

The Histogram Gradient Boosting model achieved:

- <strong>ROC-AUC:</strong> 0.832
- <strong>PR-AUC:</strong> 0.563
- <strong>Precision at Top 10%:</strong> 64.0%
- <strong>Lift at Top 10%:</strong> 4.15×

The model was evaluated using a temporal holdout, with training on releases from 2014–2020 and testing on releases from 2021–2022.

</details>

---

## 🏗️ Analytical Workflow

```mermaid
flowchart TD
    A[Raw Steam Catalogue] --> B[Data Quality & Schema Repair]
    B --> C[Feature Engineering]

    C --> D[Exploratory & Statistical Analysis]
    C --> E[Temporal ML Benchmark]

    D --> F[Market Concentration]
    D --> G[Genre Demand–Supply Analysis]
    D --> H[Hypothesis Testing]

    E --> I[Logistic Regression]
    E --> J[Histogram Gradient Boosting]

    I --> K[Model Evaluation]
    J --> K

    K --> L[Permutation Feature Importance]
    F --> M[Strategic Interpretation]
    G --> M
    H --> M
    L --> M
```

---

## 🧹 Data Quality & Structural Fixes

Before analysis, the dataset required structural and analytical validation.

### CSV Schema Realignment

An unindexed schema shift in the raw CSV caused field corruption beyond the `Price` column due to an unquoted `DiscountDLC` count.

The dataset was realigned to restore the intended 40-column schema.

### Catalog Inactivity Screening

Non-commercial records, demos and internal playtests were screened.

The analysis identified:

- 19.56% of records with `0 - 0` estimated owners.
- 100% missing Movies media data within the identified inactivity group.

### Mature Cohort Selection

A mature release cohort covering 2014–2022 was selected:

- **N = 62,950**

The cohort selection was designed to allow sufficient post-launch review maturation for comparative analysis.

---

## 📈 Exploratory & Statistical Analysis

### 1. Market Concentration — Lorenz Curve

Steam review engagement exhibits substantial skewness and kurtosis:

| Statistic | Value |
|---|---:|
| Skewness | +175.21 |
| Kurtosis | 44,177.10 |
| Gini coefficient | 0.967 |

Given the extreme distribution of review engagement, the analysis uses the Lorenz Curve and Gini coefficient to quantify inequality.

The Gini coefficient is calculated as:

\[
G = 1 - 2\int_0^1 L(p)\,dp
\]

Where \(L(p)\) represents the Lorenz curve.

The resulting coefficient of **0.967** indicates highly concentrated review engagement.

### 2. Hypothesis Testing

#### Paid vs. Free-to-Play Games

| Measure | Result |
|---|---|
| Statistical test | Two-sided Mann–Whitney U |
| U statistic | 1.34 × 10⁻¹⁵⁴ |
| Probability of superiority for Free games | 0.421 |

The analysis indicates differences in review-volume distributions between paid and free-to-play titles.

Paid titles maintain higher median sustained engagement than uncurated free titles in the analysed comparison.

#### Platform Reach Impact

| Measure | Result |
|---|---|
| Comparison | Multi-platform vs. Windows-only |
| Odds Ratio | 2.10 |
| Reported significance | 8.20 × 10⁻³⁰⁸ |

Multi-platform releases exhibited higher odds of achieving the 100-review traction threshold within the analysed sample.

These results describe statistical associations and do not establish that platform availability alone causes commercial traction.

---

## 🤖 Predictive Machine Learning

### Problem Definition

Predict whether a game listing will achieve commercial traction.

<blockquote>

<strong>Commercial Traction = At least 100 total user reviews</strong>

</blockquote>

The model uses strictly pre-launch attributes intended to be available before Day 1, avoiding post-launch engagement variables in the prediction feature set.

### Temporal Holdout Design

To evaluate performance on a later release period:

| Dataset | Release Period | Games | Hit Rate |
|---|---|---:|---:|
| Training | 2014–2020 | 38,867 | 32.4% |
| Testing | 2021–2022 | 24,083 | 15.4% |

The temporal split provides a more realistic evaluation setting than a random split when the objective is to predict outcomes for future releases.

### Model Benchmark

| Model | ROC-AUC | PR-AUC | Precision @ Top 10% | Lift @ Top 10% |
|---|---:|---:|---:|---:|
| Logistic Regression (L2) | 0.780 | 0.397 | 49.7% | 3.22× |
| Histogram Gradient Boosting | 0.832 | 0.563 | 64.0% | 4.15× |

<details>
<summary><strong>Understanding the evaluation metrics</strong></summary>

- **ROC-AUC:** Measures the model's ability to rank positive and negative cases across classification thresholds.
- **PR-AUC:** Evaluates precision–recall performance, particularly useful when the positive class is relatively uncommon.
- **Precision @ Top 10%:** Measures the proportion of predicted high-priority titles that achieve the traction threshold.
- **Lift @ Top 10%:** Compares the selected group's hit rate with the overall test-set hit rate.

</details>

### Model Performance

The Histogram Gradient Boosting model outperformed Logistic Regression across the reported evaluation metrics.

Its Top 10% selection achieved:

- 64.0% precision.
- 4.15× lift over the test-set baseline.

This suggests that the model can help prioritise a subset of game listings for further market evaluation.

It is a prioritisation tool, not a guarantee of commercial success.

---

## 🔍 Feature Importance

Permutation feature importance was calculated on the test set.

| Rank | Feature | Importance (Mean) | Interpretation |
|---|---|---:|---|
| 1 | `n_languages` | +0.0830 ± 0.0028 | Localization depth |
| 2 | `n_achievements` | +0.0284 ± 0.0020 | Progression and completion features |
| 3 | `has_steam_cloud` | +0.0230 ± 0.0003 | Cloud functionality |
| 4 | `desc_len` | +0.0134 ± 0.0006 | Store-page description length |
| 5 | `n_screenshots` | +0.0123 ± 0.0008 | Store-page visual assets |

### Interpretation

Localization depth emerged as the strongest predictive feature in the benchmark.

Other features included achievements, Steam Cloud availability, description length and screenshot count.

Permutation importance reflects the contribution of a feature to the model's predictive performance under the evaluation procedure. It does not establish causal effects or prove that changing a feature will independently improve traction.

---

## 💡 Strategic Takeaways

### 1. Evaluate Genre Saturation Before Entering a Market

The Indie and Casual categories represent substantial catalogue supply relative to their share of review demand.

Developers should evaluate the competitive landscape, audience positioning and differentiation before committing to a genre solely because it is familiar or easy to develop.

### 2. Prioritise Localization as a Market-Reach Hypothesis

Localization depth emerged as the most important predictive feature in the reported benchmark.

Supporting multiple languages may expand potential audience reach, but the relationship observed in the model does not establish the causal impact of localization investment.

Localization should be evaluated alongside target-market selection, content suitability, cost and audience demand.

### 3. Consider Platform Accessibility Early

The analysed multi-platform cohort exhibited higher odds of reaching the 100-review threshold.

Platform compatibility and accessibility should be evaluated early in development where feasible, while considering the costs, technical constraints and target audience.

### 4. Use Predictive Models for Prioritisation

The model achieved 4.15× lift at the Top 10% cutoff.

This may help developers, publishers or market researchers prioritise titles for further investigation rather than treating all listings as equally likely to achieve traction.

The model is not a substitute for product validation, market research or commercial decision-making.

---

## 🗂️ Repository Structure

| File | Description |
|---|---|
| `steam_eda.py` | Data auditing, schema repair, non-parametric tests, Lorenz curve and exploratory analysis |
| `steam_ml_benchmark.py` | Feature engineering, temporal split, model benchmark and permutation importance |
| `steam_eda_dashboard.png` | EDA visualisation, Lorenz curve and genre opportunity matrix |
| `steam_model_benchmark.png` | Model evaluation, ROC/PR analysis and feature importance |
| `README.md` | Project overview, methodology, findings and reproducibility instructions |

---

## 📊 Visual Results

### Exploratory Data Analysis

![Steam EDA Dashboard](steam_eda_dashboard.png)

### Machine Learning Benchmark

![Steam Model Benchmark](steam_model_benchmark.png)

---

## ⚡ Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/AshutoshTembhekar/steam-market-intelligence.git

cd steam-market-intelligence
```

### 2. Install Dependencies

```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn
```

### 3. Run Exploratory Data Analysis

```bash
python steam_eda.py
```

### 4. Run the Machine Learning Benchmark

```bash
python steam_ml_benchmark.py
```

---

## 📦 Dependencies

- Python 3.10+
- pandas
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- Seaborn

---

## ⚠️ Limitations

- Review counts represent engagement, not verified sales.
- Review-based traction is an imperfect proxy for commercial performance.
- Steam catalogue data may contain incomplete, inconsistent or inactive listings.
- Genre demand–supply ratios are based on the analytical definitions and dataset selection used in this project.
- Observational comparisons do not establish causal relationships.
- Predictive model performance may change across release periods, genres and market conditions.
- Pre-launch feature importance does not establish that modifying a feature will independently increase traction.
- The model should be used for prioritisation and hypothesis generation rather than deterministic commercial forecasting.

---

## 👤 Author

**Ashutosh Dhananjay Tembhekar**

Data Analytics Specialist

[GitHub Profile](https://github.com/AshutoshTembhekar) · [LinkedIn](https://www.linkedin.com/in/ashutoshtembhekar/)

---

<sub>This project is an independent analytical study of the Steam gaming market. Findings represent analysis of the dataset and are not affiliated with or endorsed by Valve or Steam.</sub>
