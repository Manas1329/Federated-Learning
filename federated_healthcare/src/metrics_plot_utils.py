import csv

import pandas as pd


def read_jagged_csv(path) -> pd.DataFrame:
    """Read CSV rows with different field counts, preserving blank fields as missing."""
    with open(path, newline="", encoding="utf-8-sig") as source:
        rows = list(csv.reader(source))
    if not rows:
        raise ValueError(f"CSV file is empty: {path}")

    data_rows = [
        [field if field != "" else None for field in row]
        for row in rows[1:]
    ]
    return pd.DataFrame(data_rows)


def latest_run_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return the final contiguous run when a metrics CSV contains appended runs."""
    rounds = pd.to_numeric(metrics["Round"], errors="raise")
    if rounds.empty:
        return metrics.copy()

    reset_positions = [
        position
        for position in range(1, len(rounds))
        if rounds.iloc[position] <= 1
        and rounds.iloc[position] <= rounds.iloc[position - 1]
    ]
    start = reset_positions[-1] if reset_positions else 0

    latest = metrics.iloc[start:].copy()
    latest["Round"] = rounds.iloc[start:].to_numpy()
    return latest.sort_values("Round", kind="stable").reset_index(drop=True)
