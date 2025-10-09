import pandas as pd


def read_pickle(file_name: str) -> pd.DataFrame:
    return pd.read_pickle(file_name)