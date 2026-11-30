import numpy as np
import pandas as pd

from heart.config import FEATURES, RAW_COLUMNS, TARGET
from heart.data import clean, load_raw


def test_load_raw_turns_question_marks_into_missing(tmp_path):
    path = tmp_path / "raw.data"
    path.write_text(
        "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,?,6.0,0\n"
        "67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,3.0,?,2\n"
    )
    raw = load_raw(path)
    assert list(raw.columns) == RAW_COLUMNS
    assert raw["ca"].isna().sum() == 1 and raw["thal"].isna().sum() == 1


def test_clean_makes_binary_target_and_drops_duplicates():
    raw = pd.DataFrame([[50, 1, 4, 130, 250, 0, 0, 150, 0, 1.0, 2, 0, 3, n] for n in [0, 1, 4, 4]],
                       columns=RAW_COLUMNS)  # fmt: skip
    out = clean(raw)
    assert list(out.columns) == FEATURES + [TARGET]
    assert out[TARGET].tolist() == [0, 1, 1]  # num 1-4 -> 1, duplicate row removed


def test_processed_dataset_is_sane(df):
    assert len(df) == 303
    assert set(df[TARGET].unique()) == {0, 1}
    assert df.drop(columns=["ca", "thal"]).notna().all().all()  # only ca/thal may be missing
    assert np.isclose(df[TARGET].mean(), 139 / 303)
