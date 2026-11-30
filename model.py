
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler


def clean_data(dataset):
    dataset = dataset.drop(
        columns=[
            "record_id", "txn_id", "shopper_id",
            "substation_zone", "merchant_category"
        ],
        errors="ignore"
    ).copy()

    for column in dataset.columns:
        dataset[column] = dataset[column].astype(str).str.strip()

        dataset[column] = dataset[column].replace(
            ["NA", "null", "--", "unknown", "error",
             "corrupt_sensor", ""],
            np.nan
        )

        dataset[column] = dataset[column].str.replace(
            r"[^0-9.\-]", "", regex=True
        )

        dataset[column] = pd.to_numeric(
            dataset[column], errors="coerce"
        )

    dataset = dataset.dropna(axis=1, how="all")

    return dataset


def train_gridvolt(training_data, target_values):
    cleaned_data = clean_data(training_data)

    target_values = target_values.astype(str).str.replace(
        r"[^0-9.\-]", "", regex=True
    )

    target_values = pd.to_numeric(
        target_values, errors="coerce"
    )

    valid_rows = target_values.notna()

    cleaned_data = cleaned_data.loc[valid_rows]
    target_values = target_values.loc[valid_rows]

    column_medians = cleaned_data.median()

    cleaned_data = cleaned_data.fillna(column_medians)

    model = LinearRegression()

    model.fit(cleaned_data, target_values)

    return model, column_medians, cleaned_data.columns.tolist()


def predict_gridvolt(trained_model, testing_data):
    model, column_medians, column_names = trained_model

    cleaned_data = clean_data(testing_data)

    cleaned_data = cleaned_data.reindex(columns=column_names)

    cleaned_data = cleaned_data.fillna(column_medians)

    predictions = model.predict(cleaned_data)

    return np.array(predictions, dtype=float)


def train_shopsphere(X_train):
    cats = ["preferred_channel", "loyalty_tier"]
    X = clean(X_train, cats)
    model = build(X, cats, KMeans(
        n_clusters=5, random_state=42, n_init=10))
    model.fit(X)
    return model, cats

def predict_shopsphere(model, X_test):
    m, cats = model
    return m.predict(clean(X_test, cats)).astype(int)