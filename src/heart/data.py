"""Download the UCI Cleveland heart-disease file and write the cleaned CSV.

Run: python -m heart.data
"""

import urllib.request
from pathlib import Path

import pandas as pd

from heart.config import FEATURES, PROCESSED_PATH, RAW_COLUMNS, RAW_PATH, RAW_URL, TARGET


def download(url: str = RAW_URL, dest: Path = RAW_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    # The UCI file has no header and marks missing values with '?'.
    return pd.read_csv(path, header=None, names=RAW_COLUMNS, na_values="?")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Binary target, drop exact duplicates. Missing values are kept on purpose:
    the model pipeline fills them, so training and serving fill them the same way."""
    df = raw.drop_duplicates().copy()
    df[TARGET] = (df["num"] > 0).astype(int)  # 0 = no disease, 1-4 = disease
    return df[FEATURES + [TARGET]].reset_index(drop=True)


def load_processed(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def main() -> None:
    download()
    df = clean(load_raw())
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"wrote {PROCESSED_PATH} rows={len(df)} cols={df.shape[1]}")
    print("missing values:", df.isna().sum()[lambda s: s > 0].to_dict())
    print("class balance:", df[TARGET].value_counts().to_dict())


if __name__ == "__main__":
    main()
