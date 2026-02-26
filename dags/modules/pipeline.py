import os
import logging
from datetime import datetime

import dill
import pandas as pd

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ---------------------------------------------------
# Paths
# ---------------------------------------------------

DATA_PATH = "/opt/airflow/data/train/homework.csv"
MODELS_DIR = "/opt/airflow/data/models"
PRED_PATH = "/opt/airflow/data/predictions.csv"


# ---------------------------------------------------
# Data Processing Functions
# ---------------------------------------------------

def filter_data(df: pd.DataFrame) -> pd.DataFrame:
    columns_to_drop = [
        'id', 'url', 'region', 'region_url',
        'price', 'manufacturer', 'image_url',
        'description', 'posting_date', 'lat', 'long'
    ]
    return df.drop(columns=columns_to_drop, errors="ignore")


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:

    def calculate_outliers(data):
        q25 = data.quantile(0.25)
        q75 = data.quantile(0.75)
        iqr = q75 - q25
        return (q25 - 1.5 * iqr, q75 + 1.5 * iqr)

    df = df.copy()

    if 'year' in df.columns:
        bounds = calculate_outliers(df['year'])
        df.loc[df['year'] < bounds[0], 'year'] = round(bounds[0])
        df.loc[df['year'] > bounds[1], 'year'] = round(bounds[1])

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:

    def short_model(x):
        if pd.notna(x):
            return x.lower().split(' ')[0]
        return x

    df = df.copy()

    if 'model' in df.columns:
        df['short_model'] = df['model'].apply(short_model)

    if 'year' in df.columns:
        df['age_category'] = df['year'].apply(
            lambda x: 'new' if x > 2013 else (
                'old' if x < 2006 else 'average'
            )
        )

    return df


# ---------------------------------------------------
# Main Pipeline
# ---------------------------------------------------

def pipeline() -> None:

    logging.info("Reading dataset...")
    df = pd.read_csv(DATA_PATH)

    X = df.drop('price_category', axis=1)
    y = df['price_category']

    numerical_features = make_column_selector(dtype_include=['int64', 'float64'])
    categorical_features = make_column_selector(dtype_include=object)

    numerical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    column_transformer = ColumnTransformer([
        ('numerical', numerical_transformer, numerical_features),
        ('categorical', categorical_transformer, categorical_features)
    ])

    preprocessor = Pipeline([
        ('filter', FunctionTransformer(filter_data)),
        ('outlier_remover', FunctionTransformer(remove_outliers)),
        ('feature_creator', FunctionTransformer(create_features)),
        ('column_transformer', column_transformer)
    ])

    models = [
        LogisticRegression(max_iter=1000),
        RandomForestClassifier(),
        SVC()
    ]

    best_score = 0.0
    best_pipe = None

    for model in models:

        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])

        score = cross_val_score(pipe, X, y, cv=4, scoring='accuracy')

        logging.info(
            f"model: {type(model).__name__}, "
            f"acc_mean: {score.mean():.4f}, "
            f"acc_std: {score.std():.4f}"
        )

        if score.mean() > best_score:
            best_score = score.mean()
            best_pipe = pipe

    logging.info(
        f"Best model: {type(best_pipe.named_steps['classifier']).__name__}, "
        f"accuracy: {best_score:.4f}"
    )

    logging.info("Training best model on full dataset...")
    best_pipe.fit(X, y)

    # -----------------------------
    # Save model
    # -----------------------------
    os.makedirs(MODELS_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    model_filename = os.path.join(
        MODELS_DIR,
        f"cars_pipe_{timestamp}.pkl"
    )

    with open(model_filename, 'wb') as file:
        dill.dump(best_pipe, file)

    logging.info(f"Model saved to {model_filename}")

    # -----------------------------
    # Create predictions file
    # -----------------------------
    preds = best_pipe.predict(X)

    result_df = df.copy()
    result_df["prediction"] = preds

    result_df.to_csv(PRED_PATH, index=False)

    logging.info(f"Predictions saved to {PRED_PATH}")


if __name__ == '__main__':
    pipeline()