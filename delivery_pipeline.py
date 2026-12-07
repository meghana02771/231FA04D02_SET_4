
import pandas as pd
import joblib
import os

from prefect import flow, task

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score
)


@task
def load_data():
    df = pd.read_csv("set4_delivery_status.csv")
    df = df.drop_duplicates()
    print("Data loaded:", df.shape)
    return df


@task
def preprocess_data(df):
    X = df.drop("delivery_status", axis=1)
    y = df["delivery_status"]

    num_cols = [
        "delivery_distance_km",
        "items_in_order",
        "dispatch_hour"
    ]

    cat_cols = [
        "warehouse_region",
        "weather_condition",
        "shipping_priority"
    ]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ])

    return X, y, preprocessor


@task
def train_models(X, y, preprocessor):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )
    }

    trained_models = {}

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

    return trained_models, X_test, y_test


@task
def evaluate_models(trained_models, X_test, y_test):
    scores = {}

    for name, model in trained_models.items():
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions,
            pos_label="delayed",
            zero_division=0
        )
        recall = recall_score(
            y_test, predictions,
            pos_label="delayed",
            zero_division=0
        )
        f1 = f1_score(
            y_test, predictions,
            pos_label="delayed",
            zero_division=0
        )

        scores[name] = f1

        print("\nModel:", name)
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

    return scores


@flow(name="Ecommerce-Delivery-Pipeline")
def delivery_pipeline():
    df = load_data()

    X, y, preprocessor = preprocess_data(df)

    trained_models, X_test, y_test = train_models(
        X, y, preprocessor
    )

    scores = evaluate_models(
        trained_models, X_test, y_test
    )

    best_name = max(scores, key=scores.get)
    best_model = trained_models[best_name]

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        best_model,
        "models/best_delivery_model.pkl"
    )

    print("\nBest Model:", best_name)
    print("Pipeline completed successfully!")


if __name__ == "__main__":
    delivery_pipeline()
