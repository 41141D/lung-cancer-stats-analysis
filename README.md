# Lung Cancer Analysis — Probability & Statistics Project

Statistical analysis of the Kaggle **Lung Cancer** survey dataset using descriptive statistics, probability and inferential statistics,
plus an interactive Streamlit GUI (v2.0).

> This is a statistical analysis project, not a diagnostic or prediction tool. Statistical associations do not establish causation.

## Team
| Member | Main contribution |
|---|---|
| _Name 1_ | _e.g. dataset exploration & descriptive statistics_ |
| _Name 2_ | _e.g. probability & inferential statistics_ |
| _Name 3_ | _e.g. GUI app & report_ |

## Dataset
- **Real data (used for the statistical analysis):** [Lung Cancer — Kaggle (mysarahmadbhat)](https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer)
  - File: `dataset/survey lung cancer.csv` — 309 rows, 16 columns (276 rows after removing 33 duplicates)
  - Variables: gender, age, 13 yes/no lifestyle & symptom questions, and lung cancer status
- **Synthetic data (extra, approved by the course instructor):** `dataset/synthetic_lung_cancer_50k.csv` — 50,000 rows, same columns and coding
  - **Not real patients.** Generated from the 276 real respondents: lung cancer status is drawn with the real rate, then gender, age and each yes/no column are drawn one after another from models fitted to the real data (logistic regression for yes/no columns, linear regression plus real residuals for age).
  - Check against the real data: cancer rate 86.3% vs 86.2%, mean age 62.9 vs 62.9, every P(cancer | factor) within about 1 percentage point, correlation matrices agree (r = 0.999). A logistic regression trained only on the synthetic data reaches 88% balanced accuracy on the 276 real rows.
  - Caution: it only repeats patterns already in the 276 real rows, so it adds no new information about lung cancer. With 50,000 rows almost every test is significant, so effect sizes matter more than p-values.

## Repository structure
```
├── README.md
├── requirements.txt
├── analysis.ipynb          # full statistical analysis (sections 1–6)
├── app.py                  # main GUI file: page setup, sidebar, tabs
├── gui/                    # one file per tab
│   ├── tab_data_explorer.py
│   ├── tab_charts.py
│   ├── tab_probability.py
│   ├── tab_hypothesis.py
│   └── tab_prediction.py
├── calculations.py         # all the statistics (no GUI code)
├── ml_model.py             # machine learning (scikit-learn)
├── .streamlit/config.toml  # app colours and font
├── dataset/
│   └── survey lung cancer.csv
├── screenshots/            # GUI screenshots
└── report/                 # final PDF report
```

## How to run
```bash
pip install -r requirements.txt

# Notebook
jupyter notebook analysis.ipynb

# GUI (run from inside this folder)
streamlit run app.py
```

## Key findings
| Question | Result |
|---|---|
| Average age | 62.9 years (95% CI: 61.9 – 63.9) |
| % with lung cancer | 86.2% |
| Smoking vs lung cancer | No significant association (χ² p = 0.69) |
| Gender vs lung cancer | No significant association (χ² p = 0.47) |
| Age: cancer vs non-cancer | 63.3 vs 60.7 years, not significant (Welch t-test p = 0.13) |
| Strongest associations | Allergy, alcohol consumption, swallowing difficulty, coughing, wheezing |
| P(cancer \| allergy) | 0.97 (vs 0.74 without allergy) |

Key findings above are from the **real** data. Main limitation: the data is an online convenience sample with 86% cancer cases, so results describe this dataset and not the general population.

## GUI (v2.0)
Web app built with **Streamlit** and **Plotly** (interactive charts). Run it from the project folder:

```bash
streamlit run app.py
```

The code is split into small files:

| File | What it does |
|---|---|
| `app.py` | Main GUI file: page setup, sidebar, header and the 5 tabs. |
| `gui/tab_*.py` | One file per tab. Each has a `show()` function that draws that tab. |
| `calculations.py` | All the statistics: loading and cleaning the data, descriptive statistics, probability, hypothesis tests. No GUI code. |
| `ml_model.py` | The machine learning: training the model with cross-validation and predicting for one person. |
The sidebar switches between the real Kaggle data and the synthetic 50,000-row data, and sets α.

| Data Explorer | Charts |
|---|---|
| ![](screenshots/1_data_explorer.png) | ![](screenshots/2_charts.png) |

| Probability | Hypothesis Tests |
|---|---|
| ![](screenshots/3_probability.png) | ![](screenshots/4_hypothesis.png) |

| Prediction (extra) |
|---|
| ![](screenshots/5_prediction.png) |

Tabs:
1. **Data Explorer** — data table, filters (lung cancer, gender, age outliers), summary of any variable
2. **Charts** — histogram, box plot, bar chart, scatter plot, correlation heatmap
3. **Probability** — P(C), P(not C), P(A and C), P(C | A), binomial and normal distributions
4. **Hypothesis Tests** — 95% confidence interval, one-sample & independent t-tests, chi-square, ANOVA, Pearson/Spearman correlation
5. **Prediction (extra)** — scikit-learn Logistic Regression / Random Forest with 5-fold cross-validation and a form to try a prediction. For learning only, not a diagnostic tool.

## Versions
- `v1.0-notebook` — statistical analysis notebook
- `v2.0-gui` — interactive Streamlit GUI
