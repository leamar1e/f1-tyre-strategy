"""Load race laps from the OpenF1 API and clean them for tyre-degradation modelling.

OpenF1 (https://openf1.org) is free and needs no account. Data starts in 2023.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.openf1.org/v1"
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# Fuel assumptions. Both are approximations and are documented in the README.
# A car starts with roughly 100 kg of fuel and burns it evenly over the race;
# every kilogram costs roughly 0.03 s per lap.
START_FUEL_KG = 100.0
SECONDS_PER_KG = 0.03

# Laps slower than this factor times the race's median clean lap are dropped
# (traffic, mistakes, damage, local yellow flags).
OUTLIER_FACTOR = 1.07

# OpenF1 allows 3 requests per second without an account.
_MIN_SECONDS_BETWEEN_REQUESTS = 0.4
_MAX_RETRIES = 6
_last_request = 0.0


def _get(endpoint: str, **params) -> list[dict]:
    """GET an OpenF1 endpoint, cached as JSON in data/cache."""
    global _last_request
    key = endpoint + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())

    for attempt in range(_MAX_RETRIES):
        wait = _MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        response = requests.get(f"{API_URL}/{endpoint}", params=params, timeout=60)
        _last_request = time.monotonic()
        if response.status_code != 429:
            break
        # Too many requests: back off (honour Retry-After if the server sends it).
        time.sleep(float(response.headers.get("Retry-After", 5 * (attempt + 1))))

    if response.status_code == 404:  # OpenF1 answers "No results found" with 404
        data = []
    else:
        response.raise_for_status()
        data = response.json()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def list_races(year: int) -> list[dict]:
    """All Grand Prix races of a season that took place (sprints excluded)."""
    sessions = _get("sessions", year=year, session_name="Race")
    return [s for s in sessions if not s.get("is_cancelled")]


def find_race(year: int, name: str) -> dict:
    """Session info of one race, by country or circuit.

    find_race(2024, "Bahrain") or find_race(2024, "Monza"). Countries with
    more than one race (Italy, United States) need the circuit name.
    """
    name = name.lower()
    matches = [
        s for s in list_races(year)
        if name in (s["country_name"].lower(), s["circuit_short_name"].lower())
    ]
    if len(matches) != 1:
        options = ", ".join(s["circuit_short_name"] for s in matches) or "none"
        raise ValueError(f"{len(matches)} races match {name!r} in {year} ({options})")
    return matches[0]


def _neutralised_laps(race_control: pd.DataFrame, last_lap: int) -> set[int]:
    """Lap numbers run behind the safety car or VSC, plus the restart lap.

    A red flag also ends a safety car period (the race restarts without a
    "safety car in" message). A safety car still out at the end of the race
    counts until last_lap.
    """
    laps: set[int] = set()
    if race_control.empty:
        return laps
    events = race_control[
        (race_control["category"] == "SafetyCar") | (race_control["flag"] == "RED")
    ].sort_values("date")
    start = None
    for _, msg in events.iterrows():
        text = msg["message"].upper()
        lap = int(msg["lap_number"])
        if msg["flag"] == "RED":
            laps.update(range(start if start is not None else lap, lap + 2))
            start = None
        elif "DEPLOYED" in text and start is None:
            start = lap
        elif ("IN THIS LAP" in text or "ENDING" in text) and start is not None:
            laps.update(range(start, lap + 2))
            start = None
    if start is not None:  # race finished behind the safety car
        laps.update(range(start, last_lap + 1))
    return laps


def race_laps(year: int, name: str) -> pd.DataFrame:
    """All laps of a race with tyre, pit, weather and safety-car information."""
    return session_laps(find_race(year, name))


def session_laps(session: dict) -> pd.DataFrame:
    """All laps of a race session (one entry of list_races)."""
    key = session["session_key"]

    laps = pd.DataFrame(_get("laps", session_key=key))
    stints = pd.DataFrame(_get("stints", session_key=key))
    pits = pd.DataFrame(_get("pit", session_key=key))
    weather = pd.DataFrame(_get("weather", session_key=key))
    race_control = pd.DataFrame(_get("race_control", session_key=key))
    drivers = pd.DataFrame(_get("drivers", session_key=key))

    df = laps.rename(
        columns={
            "driver_number": "DriverNumber",
            "lap_number": "LapNumber",
            "lap_duration": "LapTimeSeconds",
            "is_pit_out_lap": "IsPitOutLap",
        }
    )
    df["LapStart"] = pd.to_datetime(df["date_start"], format="ISO8601")
    df["Driver"] = df["DriverNumber"].map(
        drivers.set_index("driver_number")["name_acronym"]
    )
    df["Team"] = df["DriverNumber"].map(drivers.set_index("driver_number")["team_name"])

    # Tyre compound and age: find the stint each lap belongs to.
    df["Compound"] = None
    df["Stint"] = pd.NA
    df["TyreLife"] = pd.NA
    for _, s in stints.iterrows():
        rows = (
            (df["DriverNumber"] == s["driver_number"])
            & (df["LapNumber"] >= s["lap_start"])
            & (df["LapNumber"] <= s["lap_end"])
        )
        df.loc[rows, "Compound"] = s["compound"]
        df.loc[rows, "Stint"] = s["stint_number"]
        df.loc[rows, "TyreLife"] = (
            df.loc[rows, "LapNumber"] - s["lap_start"] + 1 + (s["tyre_age_at_start"] or 0)
        )

    # Pit entry laps (the "in-lap" before a stop).
    in_laps = set()
    if not pits.empty:
        in_laps = set(zip(pits["driver_number"], pits["lap_number"]))
    df["IsPitInLap"] = [
        (d, lap) in in_laps for d, lap in zip(df["DriverNumber"], df["LapNumber"])
    ]

    df["IsNeutralised"] = df["LapNumber"].isin(
        _neutralised_laps(race_control, last_lap=int(df["LapNumber"].max()))
    )

    # Weather: the latest reading before each lap started.
    weather["date"] = pd.to_datetime(weather["date"], format="ISO8601")
    w = weather.sort_values("date")[["date", "track_temperature", "air_temperature", "rainfall"]]
    df = df.dropna(subset=["LapStart"]).sort_values("LapStart")
    df = pd.merge_asof(df, w, left_on="LapStart", right_on="date", direction="backward")
    df = df.rename(
        columns={
            "track_temperature": "TrackTemp",
            "air_temperature": "AirTemp",
            "rainfall": "Rainfall",
        }
    )

    df["Year"] = session["year"]
    df["Event"] = session["circuit_short_name"]
    df["Country"] = session["country_name"]
    df["TotalLaps"] = int(df["LapNumber"].max())
    df["TyreLife"] = pd.to_numeric(df["TyreLife"])
    df["Stint"] = pd.to_numeric(df["Stint"])

    columns = [
        "Year", "Event", "Country", "Driver", "DriverNumber", "Team", "LapNumber", "LapTimeSeconds",
        "Compound", "Stint", "TyreLife", "IsPitInLap", "IsPitOutLap", "IsNeutralised",
        "TrackTemp", "AirTemp", "Rainfall", "TotalLaps", "LapStart",
    ]
    return df[columns].sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)


def clean_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only representative green-flag laps on dry tyres.

    Dropped: lap 1, in- and out-laps, safety car / VSC / red flag laps,
    wet tyres, rain, missing times and outliers.
    """
    keep = (
        (df["LapNumber"] > 1)
        & ~df["IsPitInLap"]
        & ~df["IsPitOutLap"].fillna(False).astype(bool)
        & ~df["IsNeutralised"]
        & df["Compound"].isin(DRY_COMPOUNDS)
        & df["LapTimeSeconds"].notna()
        & df["TyreLife"].notna()
        & (df["Rainfall"].fillna(0) == 0)
    )
    clean = df[keep].copy()
    limit = OUTLIER_FACTOR * clean["LapTimeSeconds"].median()
    return clean[clean["LapTimeSeconds"] <= limit].reset_index(drop=True)


def add_fuel_correction(df: pd.DataFrame) -> pd.DataFrame:
    """Add FuelCorrectedLapTime: the lap time the car would do with an empty tank.

    Without this, cars get faster as they burn fuel and that hides tyre wear.
    """
    df = df.copy()
    fuel_left = START_FUEL_KG * (1 - (df["LapNumber"] - 1) / df["TotalLaps"])
    df["FuelKg"] = fuel_left.clip(lower=0)
    df["FuelCorrectedLapTime"] = df["LapTimeSeconds"] - SECONDS_PER_KG * df["FuelKg"]
    return df


def prepare_race(year: int, name: str) -> pd.DataFrame:
    """Load, clean and fuel-correct one race in a single call."""
    return add_fuel_correction(clean_laps(race_laps(year, name)))
