import pandas as pd

PRICE_COLS = ["OPEN", "HIGH", "LOW", "CLOSE", "ADJ CLOSE"]


def fill_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing bars from the past only: prices carry the last close, volume is 0.

    Bars before the first known close stay missing. Expects one row per bar,
    in time order. Never interpolate or backfill prices: both leak the future.
    """
    df = df.copy()
    for col in [c for c in PRICE_COLS + ["VOLUME"] if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    for col in ("CLOSE", "ADJ CLOSE"):
        if col in df.columns:
            df[col] = df[col].ffill()
    last_close = df["CLOSE"].shift(1)
    for col in ("OPEN", "HIGH", "LOW"):
        if col in df.columns:
            df[col] = df[col].fillna(last_close)
    if "VOLUME" in df.columns:
        df["VOLUME"] = df["VOLUME"].fillna(0.0)
    return df
