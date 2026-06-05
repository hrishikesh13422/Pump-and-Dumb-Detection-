import pandas as pd
import numpy as np

def load_event_dataset(filepath):
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    # Handle pump_date: fill missing with date column
    if "pump_date" in df.columns and "date" in df.columns:
        df["pump_date"] = pd.to_datetime(df["pump_date"], errors="coerce", utc=True)
        df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
        df["pump_date"] = df["pump_date"].fillna(df["date"])
        df["pump_date"] = df["pump_date"].dt.tz_localize(None)
    elif "date" in df.columns:
        df["pump_date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_localize(None)
    elif "pump_date" in df.columns:
        df["pump_date"] = pd.to_datetime(df["pump_date"], errors="coerce", utc=True).dt.tz_localize(None)
    if "success" in df.columns:
        df["success"] = pd.to_numeric(df["success"], errors="coerce").fillna(0).astype(int)
    if "channel" in df.columns:
        df["channel"] = df["channel"].str.strip()
    if "currency" in df.columns:
        df["currency"] = df["currency"].str.strip().str.upper()
    df = df.dropna(subset=["channel", "currency"]).reset_index(drop=True)
    return df
