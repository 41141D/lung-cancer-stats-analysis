"""
gui/tab_hypothesis.py — Tab 4: Hypothesis Tests.
Confidence interval, t-tests, chi-square, ANOVA and correlation.
app.py calls show() to draw this tab.
"""
import streamlit as st

import calculations as calc


def show_decision(p_value, alpha, meaning):
    """Show the conclusion of a hypothesis test in plain words."""
    if p_value < alpha:
        st.success(f"**p = {p_value:.4g} < α = {alpha}** → Reject H0. There is significant evidence that {meaning}.")
    else:
        st.info(f"**p = {p_value:.4g} ≥ α = {alpha}** → Fail to reject H0. Not enough evidence that {meaning}.")


def show(df, YES_NO, alpha):
    """df = the data, YES_NO = names of the yes/no columns, alpha = significance level."""
    st.caption(f"Significance level α = {alpha} (change it in the sidebar)")
    if len(df) > 5000:
        st.warning("With this many rows almost every difference becomes 'significant'. Look at the size of the effect too.")

    test = st.selectbox("Choose a test", ["95% confidence interval for mean age", "One-sample t-test",
                                          "Independent t-test", "Chi-square test", "One-way ANOVA", "Correlation"])

    if test == "95% confidence interval for mean age":
        low, high = calc.confidence_interval(df, 0.95)
        st.metric("95% confidence interval", f"{low:.2f} – {high:.2f} years", border=True)
        st.write(f"We are 95% confident that the true average age is between **{low:.2f}** and **{high:.2f}**.")

    if test == "One-sample t-test":
        reference = st.number_input("Compare the average age with", value=60)
        st.markdown(f"**H0:** average age = {reference} **H1:** average age ≠ {reference}")
        r = calc.one_sample_t_test(df, reference)
        st.write(f"Sample mean = {r['mean']:.2f}, t = {r['t']:.3f}")
        show_decision(r["p"], alpha, f"the average age is different from {reference}")

    if test == "Independent t-test":
        group = st.selectbox("Compare age between", ["LUNG_CANCER", "GENDER"] + YES_NO)
        st.markdown("**H0:** both groups have the same average age **H1:** the averages are different")
        r = calc.independent_t_test(df, group)
        st.dataframe(r["table"])
        st.write(f"t = {r['t']:.3f} (Welch's t-test)")
        show_decision(r["p"], alpha, f"the average age differs between the {group} groups")

    if test == "Chi-square test":
        factor = st.selectbox("Is this related to lung cancer?", YES_NO + ["GENDER"])
        st.markdown(f"**H0:** {factor} and lung cancer are independent **H1:** they are related")
        r = calc.chi_square_test(df, factor)
        left, right = st.columns(2)
        left.write("Observed counts")
        left.dataframe(r["observed"])
        right.write("Expected counts if they were independent")
        right.dataframe(r["expected"])
        st.write(f"χ² = {r['chi2']:.3f}, degrees of freedom = {r['dof']}")
        show_decision(r["p"], alpha, f"{factor} is related to lung cancer")

    if test == "One-way ANOVA":
        st.markdown("Four groups: smoking yes/no × alcohol yes/no")
        st.markdown("**H0:** all groups have the same average age **H1:** at least one group is different")
        r = calc.anova_test(df)
        st.dataframe(r["table"])
        st.write(f"F = {r['F']:.3f}")
        show_decision(r["p"], alpha, "the average age differs between the groups")

    if test == "Correlation":
        st.markdown("**X:** number of questions answered Yes **Y:** lung cancer (1 = yes, 0 = no)")
        st.markdown("**H0:** no correlation **H1:** there is a correlation")
        r = calc.correlation_test(df)
        col1, col2 = st.columns(2)
        col1.metric("Pearson r", f"{r['pearson r']:.3f}", border=True)
        col2.metric("Spearman ρ", f"{r['spearman rho']:.3f}", border=True)
        show_decision(r["p"], alpha, "the two variables are correlated")
