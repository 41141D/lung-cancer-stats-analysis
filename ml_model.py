"""
ml_model.py — the machine learning part (scikit-learn).

Two functions:
    train_model()      trains a model and measures how good it is
    predict_person()   predicts lung cancer for one new person
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_inputs(df, yes_no_columns):
    """The model's inputs (X): age, gender (1 = male) and the yes/no questions."""
    X = df[["AGE"] + yes_no_columns].copy()
    X["MALE"] = (df["GENDER"] == "M").astype(int)
    return X


def train_model(df, yes_no_columns, model_name):
    X = make_inputs(df, yes_no_columns)    # inputs
    y = df["CANCER"]                       # the answer we want to predict (1 = lung cancer)

    if model_name == "Logistic Regression":
        # scale the inputs first, then logistic regression
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    else:
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced",
                                       n_jobs=-1, random_state=42)
    # class_weight="balanced": the rare NO cases count more, so the model doesn't just always say YES

    # 5-fold cross-validation: train on 4/5 of the data, test on the other 1/5, five times.
    # This way the model is always tested on people it has not seen.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(model, X, y, cv=folds, scoring=["accuracy", "balanced_accuracy"])
    predictions = cross_val_predict(model, X, y, cv=folds)

    model.fit(X, y)      # the final model, trained on all the data

    return {
        "model": model,
        "accuracy": scores["test_accuracy"].mean(),
        "balanced accuracy": scores["test_balanced_accuracy"].mean(),
        "confusion matrix": confusion_matrix(y, predictions),
    }


def predict_person(model, yes_no_columns, age, gender, answers):
    """Probability of lung cancer for one person. 'answers' = the questions they answered Yes to."""
    person = {"AGE": age}
    for column in yes_no_columns:
        person[column] = 1 if column in answers else 0
    person["MALE"] = 1 if gender == "M" else 0

    return model.predict_proba(pd.DataFrame([person]))[0, 1]
