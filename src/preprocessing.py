"""Load, validate and split the data."""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CLASSES, DATA_PATH, FEATURE_NAMES, FEATURES, RANDOM_STATE, TARGET


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURE_NAMES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df.drop_duplicates().dropna(subset=[TARGET])
    unknown = set(df[TARGET]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unknown readiness labels: {sorted(unknown)}")
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    """80/20 stratified split. y is encoded as 0, 1, 2."""
    X = df[FEATURE_NAMES]
    y = df[TARGET].map({name: i for i, name in enumerate(CLASSES)})
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def validate_student(student: dict) -> pd.DataFrame:
    """Check one student's values and return a one-row DataFrame."""
    for name in FEATURE_NAMES:
        if name not in student:
            raise ValueError(f"Missing value: {name}")
        _, low, high, _, _ = FEATURES[name]
        if not low <= student[name] <= high:
            raise ValueError(f"{name}={student[name]} is outside {low} to {high}")
    return pd.DataFrame([student])[FEATURE_NAMES]
