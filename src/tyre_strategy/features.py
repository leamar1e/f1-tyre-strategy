"""Features for the degradation models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COMPOUNDS_CSV = Path(__file__).resolve().parents[2] / "reference" / "pirelli_compounds.csv"

# Softness within one race: hard = 0, medium = 1, soft = 2
SOFTNESS = {"HARD": 0, "MEDIUM": 1, "SOFT": 2}


def add_compound_number(df: pd.DataFrame) -> pd.DataFrame:
    """Add CompoundNumber: the actual Pirelli compound (1 = C1, hardest ... 6 = C6).

    "Hard" means C1 at one race and C3 at another, so the label alone does not
    say how soft a tyre really is.
    """
    table = pd.read_csv(COMPOUNDS_CSV)
    long = table.melt(
        id_vars=["Year", "Event"], value_vars=list(SOFTNESS),
        var_name="Compound", value_name="CompoundNumber",
    )
    out = df.merge(long, on=["Year", "Event", "Compound"], how="left")
    missing = out["CompoundNumber"].isna()
    if missing.any():
        races = sorted(out.loc[missing, "RaceId"].unique())
        raise ValueError(f"No Pirelli compounds for: {races}")
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """All model features in one go."""
    df = add_compound_number(df)
    df["Softness"] = df["Compound"].map(SOFTNESS)
    df["RaceProgress"] = df["LapNumber"] / df["TotalLaps"]
    return df
