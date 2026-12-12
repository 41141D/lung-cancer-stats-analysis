"""
calculations.py — all the statistics for the project.

This file only CALCULATES. It has no buttons, no charts and no Streamlit.
Each function takes the data, does one calculation, and returns the result.
app.py calls these functions and shows the results on screen.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_FOLDER = Path(__file__).parent / "dataset"


# =====================================================================
# LOADING THE DATA
# =====================================================================
def load_data(file_name, remove_duplicates):
    """Read the CSV and clean it. Returns the table and the list of yes/no columns."""
    df = pd.read_csv(DATA_FOLDER / file_name)

    # "CHRONIC DISEASE" -> "CHRONIC_DISEASE", and remove spaces at the end of names
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    if remove_duplicates:
        df = df.drop_duplicates()

    # The yes/no questions use 2 = Yes and 1 = No. Change them to 1 = Yes and 0 = No.
    yes_no_columns = df.columns.drop(["GENDER", "AGE", "LUNG_CANCER"])
    df[yes_no_columns] = df[yes_no_columns] - 1

    # Two extra columns that make calculations easier
    df["CANCER"] = (df["LUNG_CANCER"] == "YES").astype(int)      # 1 = has lung cancer, 0 = not
    df["NUMBER_OF_YES"] = df[yes_no_columns].sum(axis=1)         # how many questions answered Yes

    return df.reset_index(drop=True), list(yes_no_columns)


# =====================================================================
# DESCRIPTIVE STATISTICS
# =====================================================================
def age_summary(df):
    """Mean, median, mode, spread and quartiles of AGE."""
    age = df["AGE"]
    return pd.DataFrame({
        "Statistic": ["Mean", "Median", "Mode", "Minimum", "Maximum", "Range",
                      "Variance", "Standard deviation", "Q1", "Q3", "IQR"],
        "Value": [age.mean(), age.median(), age.mode()[0], age.min(), age.max(), age.max() - age.min(),
                  age.var(), age.std(), age.quantile(0.25), age.quantile(0.75),
                  age.quantile(0.75) - age.quantile(0.25)],
    }).round(2)


def count_answers(df, column):
    """How many people gave each answer, and the percent."""
    counts = df[column].replace({1: "Yes", 0: "No"}).value_counts()
    return pd.DataFrame({"Answer": counts.index, "Count": counts.values,
                         "Percent": (100 * counts.values / counts.sum()).round(1)})


def age_outliers(df):
    """IQR rule: an age is an outlier if it is below Q1 - 1.5·IQR or above Q3 + 1.5·IQR.
    Returns True/False for every row."""
    q1, q3 = df["AGE"].quantile(0.25), df["AGE"].quantile(0.75)
    iqr = q3 - q1
    return (df["AGE"] < q1 - 1.5 * iqr) | (df["AGE"] > q3 + 1.5 * iqr)


def cancer_rates(df, yes_no_columns):
    """% with lung cancer for people who answered Yes and No to each question."""
    rows = []
    for column in yes_no_columns:
        rows.append({"Factor": column, "Answer": "Yes", "% with lung cancer": 100 * df.loc[df[column] == 1, "CANCER"].mean()})
        rows.append({"Factor": column, "Answer": "No", "% with lung cancer": 100 * df.loc[df[column] == 0, "CANCER"].mean()})
    return pd.DataFrame(rows)


def correlation_matrix(df, yes_no_columns):
    return df[["AGE", "CANCER"] + yes_no_columns].corr()


# =====================================================================
# PROBABILITY
# =====================================================================
def conditional_probability(df, event):
    """C = has lung cancer, A = answered Yes to 'event'."""
    A = df[event] == 1
    C = df["CANCER"] == 1

    p_C = C.mean()                   # P(C)
    p_A = A.mean()                   # P(A)
    p_A_and_C = (A & C).mean()       # P(A and C)
    p_C_given_A = p_A_and_C / p_A    # P(C | A) = P(A and C) / P(A)

    return {"P(C)": p_C, "P(not C)": 1 - p_C, "P(A)": p_A, "P(A and C)": p_A_and_C, "P(C | A)": p_C_given_A}


def binomial(n, p, k):
    """X ~ Binomial(n, p): pick n people, each has lung cancer with probability p."""
    X = stats.binom(n, p)
    return {
        "P(X = k)": X.pmf(k),
        "P(X ≤ k)": X.cdf(k),
        "P(X ≥ k)": X.sf(k - 1),
        "E[X]": n * p,                 # expected value
        "Var[X]": n * p * (1 - p),     # variance
        "all k": np.arange(n + 1),
        "P(X = each k)": X.pmf(np.arange(n + 1)),
    }


def normal_probability(df, low, high):
    """P(low ≤ AGE ≤ high) using a normal curve, compared with the real share of people."""
    mean, std = df["AGE"].mean(), df["AGE"].std()
    ages = np.linspace(20, 90, 300)
    return {
        "mean": mean,
        "std": std,
        "ages": ages,                                  # x values for drawing the curve
        "curve": stats.norm.pdf(ages, mean, std),      # height of the normal curve
        "normal model": stats.norm.cdf(high, mean, std) - stats.norm.cdf(low, mean, std),
        "real data": df["AGE"].between(low, high).mean(),
    }


# =====================================================================
# HYPOTHESIS TESTS
# Each one returns the numbers and the p-value. app.py decides what to show.
# =====================================================================
def confidence_interval(df, confidence=0.95):
    """Confidence interval for the average age (t distribution)."""
    return stats.t.interval(confidence, len(df) - 1, loc=df["AGE"].mean(), scale=stats.sem(df["AGE"]))


def one_sample_t_test(df, reference):
    """H0: average age = reference."""
    result = stats.ttest_1samp(df["AGE"], reference)
    return {"mean": df["AGE"].mean(), "t": result.statistic, "p": result.pvalue}


def independent_t_test(df, group):
    """H0: both groups have the same average age. Welch's version: groups can have different variances."""
    first, second = sorted(df[group].unique())
    result = stats.ttest_ind(df.loc[df[group] == first, "AGE"], df.loc[df[group] == second, "AGE"], equal_var=False)
    table = df.groupby(group)["AGE"].agg(["count", "mean", "std"]).round(2)
    return {"table": table, "t": result.statistic, "p": result.pvalue}


def chi_square_test(df, factor):
    """H0: 'factor' and lung cancer are independent."""
    observed = pd.crosstab(df[factor], df["LUNG_CANCER"])
    chi2, p, dof, expected = stats.chi2_contingency(observed)
    expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns).round(1)
    return {"observed": observed, "expected": expected, "chi2": chi2, "dof": dof, "p": p}


def anova_test(df):
    """H0: the 4 groups (smoking yes/no × alcohol yes/no) have the same average age."""
    groups = df.groupby(["SMOKING", "ALCOHOL_CONSUMING"])["AGE"]
    result = stats.f_oneway(*[ages for _, ages in groups])
    return {"table": groups.agg(["count", "mean", "std"]).round(2), "F": result.statistic, "p": result.pvalue}


def correlation_test(df):
    """H0: no correlation between the number of Yes answers and lung cancer."""
    pearson = stats.pearsonr(df["NUMBER_OF_YES"], df["CANCER"])
    spearman = stats.spearmanr(df["NUMBER_OF_YES"], df["CANCER"])
    return {"pearson r": pearson.statistic, "spearman rho": spearman.statistic, "p": pearson.pvalue}
