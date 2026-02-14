import pandas as pd


def clip_target_quantiles(df: pd.DataFrame, target: str, q_low: float = 0.01, q_high: float = 0.99) -> pd.DataFrame:
    low_q = df[target].quantile(q_low)
    high_q = df[target].quantile(q_high)
    df[target] = df[target].clip(lower=low_q, upper=high_q)
    return df


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    df["name_len"] = df["name"].str.len()
    df["name_words"] = df["name"].str.split().apply(len)
    return df


def split_by_published_at(df: pd.DataFrame, time_col: str = "published_at") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.sort_values(time_col).reset_index(drop=True)

    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df
