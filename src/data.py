"""Load and split the UCI Online Shoppers Purchasing Intention dataset."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "online_shoppers_intention.csv"
TARGET = "Revenue"

# Integer-coded IDs: numerically meaningless, so they're one-hot encoded.
CATEGORICAL = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
BINARY = ["Weekend"]
NUMERIC = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates",
    "PageValues", "SpecialDay",
]


def load(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)
    return df


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Stratified hold-out split. The test set is touched exactly once, at the end."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
