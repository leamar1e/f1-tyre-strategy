"""Baseline tyre-degradation model: one straight line per compound."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_pace_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Add PaceDelta: fuel-corrected lap time minus the driver's own median.

    Fast and slow cars are then comparable, so the remaining trend over tyre
    age is mostly tyre wear.
    """
    df = df.copy()
    driver_median = df.groupby("Driver")["FuelCorrectedLapTime"].transform("median")
    df["PaceDelta"] = df["FuelCorrectedLapTime"] - driver_median
    return df


def linear_degradation(df: pd.DataFrame) -> pd.DataFrame:
    """Fit PaceDelta = intercept + slope * TyreLife for each compound.

    The slope is the degradation in seconds per lap of tyre age.
    """
    df = add_pace_delta(df)
    rows = []
    for compound, group in df.groupby("Compound"):
        if len(group) < 10:
            continue
        slope, intercept = np.polyfit(group["TyreLife"], group["PaceDelta"], 1)
        rows.append(
            {
                "Compound": compound,
                "DegSecondsPerLap": round(slope, 4),
                "Intercept": round(intercept, 3),
                "Laps": len(group),
            }
        )
    return pd.DataFrame(rows).sort_values("DegSecondsPerLap", ascending=False)
