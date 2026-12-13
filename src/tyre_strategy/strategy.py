"""Pit-stop strategy: pit loss, a degradation model per race, a race-time simulator.

Why a separate model per race: step 5 showed that a track's degradation
changes a lot from year to year, so it cannot be predicted well before a race.
The simulator therefore analyses a race with the tyre behaviour of that race:
after the race, or (later, in the dashboard) live with the laps run so far.

Why not the gradient-boosting model from step 6: it learned flat curves for
old tyres, because teams only run long stints where the tyres hold up. Here
the slope comes from laps of the same driver, mostly within a stint, and the
simulator never runs a stint longer than anyone ran on that compound.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from tyre_strategy.data import add_fuel_correction, clean_laps, find_race, session_laps

DRY = ("SOFT", "MEDIUM", "HARD")
SHORT = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}

# Laps around a stop used as the driver's normal pace
_PACE_WINDOW = 5


def load_race(year: int, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all laps, clean fuel-corrected laps) of one race."""
    raw = session_laps(find_race(year, name))
    return raw, add_fuel_correction(clean_laps(raw))


# --------------------------------------------------------------------------
# Pit loss
# --------------------------------------------------------------------------

def pit_losses(raw: pd.DataFrame) -> pd.DataFrame:
    """Time lost by every green-flag pit stop on dry tyres in a race.

    Loss = in-lap + out-lap - 2 x the driver's normal lap, where the normal
    lap is the median of clean laps within 5 laps of the stop. Stops under
    safety car or VSC are left out: they cost much less.
    """
    clean = clean_laps(raw)
    rows = []
    for _, lap in raw[raw["IsPitInLap"]].iterrows():
        driver, n = lap["DriverNumber"], lap["LapNumber"]
        laps = raw[raw["DriverNumber"] == driver].set_index("LapNumber")
        if n + 1 not in laps.index:
            continue
        out_lap = laps.loc[n + 1]
        if lap["IsNeutralised"] or out_lap["IsNeutralised"]:
            continue
        if lap["Compound"] not in DRY or out_lap["Compound"] not in DRY:
            continue  # changes to or from rain tyres happen on a wet, slow track
        nearby = clean[
            (clean["DriverNumber"] == driver)
            & (clean["LapNumber"].between(n - _PACE_WINDOW, n + 1 + _PACE_WINDOW))
        ]
        if len(nearby) < 3 or pd.isna(lap["LapTimeSeconds"]) or pd.isna(out_lap["LapTimeSeconds"]):
            continue
        normal = nearby["LapTimeSeconds"].median()
        rows.append(
            {
                "Year": lap["Year"], "Event": lap["Event"], "Driver": lap["Driver"],
                "Lap": n,
                "PitLoss": lap["LapTimeSeconds"] + out_lap["LapTimeSeconds"] - 2 * normal,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Degradation model of one race
# --------------------------------------------------------------------------

@dataclass
class RaceModel:
    """Tyre behaviour and pit loss of one race, relative to a fresh hard tyre.

    offset[c]:     how much slower a fresh tyre of compound c is than the
                   reference compound (negative = faster)
    slope[c]:      seconds lost per lap of tyre age (never below 0)
    max_stint[c]:  longest stint anyone ran on c in this race
    """

    year: int
    event: str
    total_laps: int
    pit_loss: float
    offset: dict
    slope: dict
    max_stint: dict

    @property
    def compounds(self) -> list[str]:
        return [c for c in DRY if c in self.offset]

    def lap_time(self, compound: str, age) -> np.ndarray:
        """Lap time relative to the reference, for a tyre of the given age."""
        return self.offset[compound] + self.slope[compound] * np.asarray(age)

    def stint_time(self, compound: str, laps: int, start_age: int = 0) -> float:
        ages = np.arange(start_age + 1, start_age + laps + 1)
        return float(self.lap_time(compound, ages).sum())


def fit_race_model(raw: pd.DataFrame, clean: pd.DataFrame, min_laps: int = 30) -> RaceModel:
    """Fit offsets and slopes for one race with a single regression.

    FuelCorrectedLapTime = driver pace + compound offset
                           + compound slope x tyre age + race progress

    The driver term compares each driver with themselves, so slow and fast
    cars do not mix; the slope is then learned from how one driver's laps
    change as their tyres age.
    """
    counts = clean["Compound"].value_counts()
    compounds = [c for c in DRY if counts.get(c, 0) >= min_laps]
    data = clean[clean["Compound"].isin(compounds)]
    reference = max(compounds, key=lambda c: counts[c])

    X = pd.get_dummies(data["Driver"], prefix="drv", dtype=float)
    for c in compounds:
        if c != reference:
            X[f"off_{c}"] = (data["Compound"] == c).astype(float)
        X[f"slope_{c}"] = (data["Compound"] == c) * data["TyreLife"]
    X["progress"] = data["LapNumber"] / data["TotalLaps"]
    coef, *_ = np.linalg.lstsq(X.to_numpy(), data["FuelCorrectedLapTime"].to_numpy(), rcond=None)
    coef = dict(zip(X.columns, coef))

    offset = {c: (0.0 if c == reference else coef[f"off_{c}"]) for c in compounds}
    slope = {c: max(0.0, coef[f"slope_{c}"]) for c in compounds}
    max_stint = {
        c: int(raw.loc[raw["Compound"] == c].groupby(["DriverNumber", "Stint"]).size().max())
        for c in compounds
    }

    losses = pit_losses(raw)
    pit_loss = float(losses["PitLoss"].median()) if len(losses) else np.nan

    return RaceModel(
        year=int(raw["Year"].iloc[0]), event=raw["Event"].iloc[0],
        total_laps=int(raw["LapNumber"].max()), pit_loss=pit_loss,
        offset=offset, slope=slope, max_stint=max_stint,
    )


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------

def strategy_name(stints) -> str:
    """E.g. [("MEDIUM", 20), ("HARD", 37)] -> "M20 - H37"."""
    return " - ".join(f"{SHORT[c]}{n}" for c, n in stints)


def race_time(model: RaceModel, stints) -> float:
    """Race time of a strategy relative to the reference, in seconds.

    Everything that is the same for every strategy (fuel, lap 1, base pace)
    is left out, so only differences between strategies are meaningful.
    """
    return sum(model.stint_time(c, n) for c, n in stints) + model.pit_loss * (len(stints) - 1)


def all_strategies(model: RaceModel, max_stops: int = 2, min_stint: int = 5) -> pd.DataFrame:
    """Every 1- to max_stops-stop strategy, fastest first.

    Rules: at least two different dry compounds (as in the regulations), no
    stint longer than the longest stint run on that compound in this race,
    no stint shorter than min_stint laps. New tyres for every stint.
    """
    n = model.total_laps
    # cumulative[c][k] = time of a k-lap stint on fresh compound c
    cumulative = {
        c: np.concatenate([[0.0], np.cumsum(model.lap_time(c, np.arange(1, n + 1)))])
        for c in model.compounds
    }
    rows = []
    for stops in range(1, max_stops + 1):
        for sequence in product(model.compounds, repeat=stops + 1):
            if len(set(sequence)) < 2:
                continue
            for lengths in _stint_lengths(n, stops + 1, min_stint):
                if any(k > model.max_stint[c] for c, k in zip(sequence, lengths)):
                    continue
                time = sum(cumulative[c][k] for c, k in zip(sequence, lengths))
                rows.append(
                    {
                        "Strategy": strategy_name(zip(sequence, lengths)),
                        "Stops": stops,
                        "PitLaps": tuple(np.cumsum(lengths)[:-1]),
                        "Time": time + model.pit_loss * stops,
                    }
                )
    if not rows:
        raise ValueError(
            f"No valid strategy for {model.year} {model.event}: compounds "
            f"{model.compounds}, longest stints {model.max_stint}, {n} laps"
        )
    table = pd.DataFrame(rows).sort_values("Time", kind="stable")
    # The model has no reason to prefer one order of the same stints over
    # another (e.g. S19-M19-S19 vs M19-S19-S19); keep one of each.
    table["_stints"] = table["Strategy"].map(lambda s: tuple(sorted(s.split(" - "))))
    table = table.drop_duplicates("_stints").drop(columns="_stints").reset_index(drop=True)
    table["Delta"] = (table["Time"] - table["Time"].iloc[0]).round(1)
    return table


def _stint_lengths(total: int, stints: int, minimum: int):
    """All ways to split `total` laps into `stints` stints of at least `minimum` laps."""
    if stints == 1:
        if total >= minimum:
            yield (total,)
        return
    for first in range(minimum, total - minimum * (stints - 1) + 1):
        for rest in _stint_lengths(total - first, stints - 1, minimum):
            yield (first, *rest)


def best_per_stops(table: pd.DataFrame) -> pd.DataFrame:
    """Fastest strategy for each number of stops."""
    return table.groupby("Stops", as_index=False).first()[["Stops", "Strategy", "Time", "Delta"]]


def undercut_gain(model: RaceModel, old: str, old_age: int, new: str) -> float:
    """Seconds gained by pitting one lap before a rival on the same old tyres.

    Over the two laps after the first stop: the rival does an in-lap on old
    tyres and an out-lap on new ones; we do our out-lap and a second lap on
    new tyres. Pit losses cancel out, so the gain is

        old tyre at age+1  -  new tyre at age 2.

    Ignores tyre warm-up on the out-lap and traffic.
    """
    return float(model.lap_time(old, old_age + 1) - model.lap_time(new, 2))


def is_wet(raw: pd.DataFrame) -> bool:
    """True if anyone used intermediate or wet tyres: the simulator is for dry races."""
    return bool(raw["Compound"].isin(["INTERMEDIATE", "WET"]).any())


def actual_strategies(raw: pd.DataFrame) -> pd.DataFrame:
    """The strategy each driver who finished on the lead lap actually ran."""
    total = raw["LapNumber"].max()
    finishers = raw.groupby("DriverNumber")["LapNumber"].max()
    rows = []
    for number in finishers[finishers == total].index:
        laps = raw[raw["DriverNumber"] == number].dropna(subset=["Stint"])
        stints = laps.groupby("Stint").agg(
            Compound=("Compound", "first"), Laps=("LapNumber", "size"),
            FirstAge=("TyreLife", "first"), LastAge=("TyreLife", "last"),
        )
        # OpenF1 sometimes splits one set of tyres into several stints (e.g. a
        # drive through the pit lane under safety car). Same compound and the
        # tyre age carrying on means no new tyres: merge them.
        merged = []
        for _, s in stints.iterrows():
            if merged and s["Compound"] == merged[-1][0] and s["FirstAge"] == merged[-1][2] + 1:
                merged[-1] = (s["Compound"], merged[-1][1] + s["Laps"], s["LastAge"])
            else:
                merged.append((s["Compound"], s["Laps"], s["LastAge"]))
        rows.append(
            {
                "Driver": laps["Driver"].iloc[0],
                "Strategy": strategy_name((c, n) for c, n, _ in merged),
                "Stops": len(merged) - 1,
            }
        )
    return pd.DataFrame(rows)


def season_check(year: int) -> pd.DataFrame:
    """For every dry race of a season: the simulator's best strategy vs. what
    the drivers who finished on the lead lap actually did."""
    from tyre_strategy.data import list_races

    rows = []
    for session in list_races(year):
        raw = session_laps(session)
        clean = add_fuel_correction(clean_laps(raw))
        if clean.empty or is_wet(raw):
            continue
        model = fit_race_model(raw, clean)
        table = all_strategies(model)
        best = best_per_stops(table).set_index("Stops")["Time"]
        actual = actual_strategies(raw)["Stops"].value_counts()
        rows.append(
            {
                "Race": f"{year} {model.event}",
                "SafetyCar": bool(raw["IsNeutralised"].any()),
                "PitLoss": round(model.pit_loss, 1),
                "Best": table["Strategy"].iloc[0],
                "BestStops": int(table["Stops"].iloc[0]),
                # positive: one stop is slower than two
                "OneStopVsTwo": round(best.get(1, np.nan) - best.get(2, np.nan), 1),
                "MostCommonStops": int(actual.idxmax()),
                "ActualStops": dict(sorted(actual.items())),
            }
        )
    check = pd.DataFrame(rows)
    check["Agrees"] = check["BestStops"] == check["MostCommonStops"]
    return check


def pit_loss_by_race(years=(2023, 2024, 2025)) -> pd.DataFrame:
    """Median green-flag pit loss of every race."""
    from tyre_strategy.data import list_races

    rows = []
    for year in years:
        for session in list_races(year):
            losses = pit_losses(session_laps(session))
            if len(losses):
                rows.append(
                    {"Year": year, "Event": session["circuit_short_name"],
                     "PitLoss": losses["PitLoss"].median(), "Stops": len(losses)}
                )
    return pd.DataFrame(rows)
