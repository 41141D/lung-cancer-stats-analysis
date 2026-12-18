"""
gui/tab_prediction.py — Tab 5: Prediction (scikit-learn, extra).
Trains a model, shows how good it is, and predicts for one person.
app.py calls show() to draw this tab.
"""
import plotly.express as px
import streamlit as st

import ml_model as ml


@st.cache_resource      # train each model only once
def get_model(df, yes_no_columns, model_name):
    return ml.train_model(df, yes_no_columns, model_name)


def show(df, YES_NO, alpha):
    """df = the data, YES_NO = names of the yes/no columns, alpha = significance level."""
    st.warning("Extra feature for learning only — not a medical diagnosis tool.")
    model_name = st.radio("Model", ["Logistic Regression", "Random Forest"], horizontal=True)
    result = get_model(df, YES_NO, model_name)

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{result['accuracy']:.1%}", border=True)
    col2.metric("Balanced accuracy", f"{result['balanced accuracy']:.1%}", border=True)
    col3.metric("Always guessing YES", f"{df['CANCER'].mean():.1%}", border=True)
    st.caption("Always answering YES already scores high, because most people in the data have lung cancer. "
               "Balanced accuracy treats YES and NO equally, so it is the fairer score.")

    left, right = st.columns(2)
    with left:
        fig = px.imshow(result["confusion matrix"], text_auto=True, color_continuous_scale="Blues",
                        x=["Predicted NO", "Predicted YES"], y=["Really NO", "Really YES"], title="Confusion matrix")
        st.plotly_chart(fig)

    with right:
        st.subheader("Try a prediction")
        with st.form("prediction"):
            age = st.number_input("Age", 18, 100, 60)
            gender = st.radio("Gender", ["M", "F"], horizontal=True)
            answers = st.multiselect("The person has…", YES_NO)
            pressed = st.form_submit_button("Predict", type="primary")

        if pressed:
            chance = ml.predict_person(result["model"], YES_NO, age, gender, answers)
            if chance >= 0.5:
                st.error(f"Prediction: **lung cancer** (probability {chance:.0%})")
            else:
                st.success(f"Prediction: **no lung cancer** (probability of cancer {chance:.0%})")
