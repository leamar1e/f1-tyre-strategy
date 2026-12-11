"""Build one table with the clean laps of many races."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tyre_strategy.data import add_fuel_correction, clean_laps, list_races, session_laps

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_YEARS = (2023, 2024, 2025)


def dataset_path(years=DEFAULT_YEARS) -> Path:
    return DATA_DIR / f"laps_{min(years)}_{max(years)}.parquet"


def build_dataset(years=DEFAULT_YEARS, verbose: bool = True) -> pd.DataFrame:
    """Load, clean and fuel-correct every race of the given seasons.

    Races that fail to load (missing data) are skipped and reported.
    The result is saved as a parquet file in data/.
    """
    frames, skipped = [], []
    for year in years:
        for session in list_races(year):
            name = f"{year} {session['circuit_short_name']}"
            try:
                laps = add_fuel_correction(clean_laps(session_laps(session)))
            except Exception as error:  # noqa: BLE001 - one broken race must not stop the rest
                skipped.append((name, repr(error)))
                continue
            if laps.empty:
                skipped.append((name, "no clean dry laps"))
                continue
            frames.append(laps)
            if verbose:
                print(f"{name:<32} {len(laps):>5} clean laps")

    df = pd.concat(frames, ignore_index=True)
    df["RaceId"] = df["Year"].astype(str) + " " + df["Event"]
    DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(dataset_path(years), index=False)

    if verbose:
        print(f"\n{df['RaceId'].nunique()} races, {len(df)} laps")
        for name, reason in skipped:
            print(f"skipped {name}: {reason}")
    return df


def load_dataset(years=DEFAULT_YEARS) -> pd.DataFrame:
    """Read the saved dataset, building it first if it does not exist yet."""
    path = dataset_path(years)
    if path.exists():
        return pd.read_parquet(path)
    return build_dataset(years)
