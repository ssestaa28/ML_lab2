import pandas as pd


def save_hh_csv(df: pd.DataFrame, path: str = "hh_data.csv") -> None:
    df.to_csv(path, index=False, sep=";", encoding="utf-8-sig")


def load_hh_csv(path: str = "hh_data.csv") -> pd.DataFrame:
    return pd.read_csv(path, sep=";")
