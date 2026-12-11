"""Evaluate degradation models on races they have never seen.

Target: PaceDelta, a lap's fuel-corrected time minus the driver's median in
that race. That assumes the car's base pace is known (in reality from
practice sessions); the model has to predict how the lap time changes with
compound and tyre age.

Split: train on earlier seasons, test on a later one. Whole races stay
together, so no lap of a test race is ever seen in training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tyre_strategy.degradation import add_pace_delta


def season_split(df: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on all seasons before test_year, test on test_year."""
    df = add_pace_delta_per_race(df)
    return df[df["Year"] < test_year].copy(), df[df["Year"] == test_year].copy()


def add_pace_delta_per_race(df: pd.DataFrame) -> pd.DataFrame:
    """PaceDelta computed separately for every race."""
    return pd.concat(
        [add_pace_delta(race) for _, race in df.groupby("RaceId")], ignore_index=True
    )


def _fit_lines(train: pd.DataFrame, keys: list[str]) -> dict:
    """One line (intercept, slope over TyreLife) per group, groups with >= 30 laps."""
    lines = {}
    for key, group in train.groupby(keys):
        if len(group) >= 30 and group["TyreLife"].nunique() > 2:
            slope, intercept = np.polyfit(group["TyreLife"], group["PaceDelta"], 1)
            lines[key if isinstance(key, tuple) else (key,)] = (intercept, slope)
    return lines


class ZeroBaseline:
    """Tyres do not wear and all compounds are equally fast: always predict 0."""

    name = "No degradation"

    def fit(self, train):
        return self

    def predict(self, test):
        return np.zeros(len(test))


class CompoundLines:
    """One straight line per compound, the same on every track."""

    name = "Line per compound"

    def fit(self, train):
        self.lines = _fit_lines(train, ["Compound"])
        return self

    def predict(self, test):
        out = []
        for compound, life in zip(test["Compound"], test["TyreLife"]):
            intercept, slope = self.lines.get((compound,), (0.0, 0.0))
            out.append(intercept + slope * life)
        return np.array(out)


class TrackCompoundLines:
    """One line per track and compound, learned from earlier seasons.

    Falls back to the compound line for tracks or compounds not seen in training.
    """

    name = "Line per track and compound"

    def fit(self, train):
        self.lines = _fit_lines(train, ["Event", "Compound"])
        self.fallback = CompoundLines().fit(train)
        return self

    def predict(self, test):
        fallback = self.fallback.predict(test)
        out = []
        for i, (event, compound, life) in enumerate(
            zip(test["Event"], test["Compound"], test["TyreLife"])
        ):
            line = self.lines.get((event, compound))
            out.append(line[0] + line[1] * life if line else fallback[i])
        return np.array(out)


class RaceCompoundLinesOracle:
    """Upper bound, not a real model: one line per race and compound, fitted on
    the test races themselves. Shows how much of the error is lap-to-lap noise
    (traffic, mistakes, driving to a target) that no tyre model can explain.
    """

    name = "Oracle: line fitted on the test race"

    def fit(self, train):
        return self

    def predict(self, test):
        lines = _fit_lines(test, ["RaceId", "Compound"])
        out = []
        for race, compound, life in zip(test["RaceId"], test["Compound"], test["TyreLife"]):
            intercept, slope = lines.get((race, compound), (0.0, 0.0))
            out.append(intercept + slope * life)
        return np.array(out)


def evaluate(models, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error in seconds per lap, overall and per compound."""
    rows = []
    for model in models:
        pred = model.fit(train).predict(test)
        error = np.abs(test["PaceDelta"].to_numpy() - pred)
        row = {"Model": model.name, "MAE (s)": error.mean()}
        for compound in ("SOFT", "MEDIUM", "HARD"):
            mask = (test["Compound"] == compound).to_numpy()
            row[f"MAE {compound.title()}"] = error[mask].mean()
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def degradation_by_track(df: pd.DataFrame, compound: str = "HARD") -> pd.DataFrame:
    """Degradation (s per lap of tyre age) per track for one compound, all seasons."""
    df = add_pace_delta_per_race(df)
    lines = _fit_lines(df[df["Compound"] == compound], ["Event"])
    table = pd.DataFrame(
        [(event, slope) for (event,), (_, slope) in lines.items()],
        columns=["Event", "DegSecondsPerLap"],
    )
    return table.sort_values("DegSecondsPerLap", ascending=False).reset_index(drop=True)


class CompoundNumberLines:
    """One straight line per Pirelli compound (C1-C6) instead of hard/medium/soft."""

    name = "Line per Pirelli compound (C1-C6)"

    def fit(self, train):
        self.lines = _fit_lines(train, ["CompoundNumber"])
        self.fallback = CompoundLines().fit(train)
        return self

    def predict(self, test):
        fallback = self.fallback.predict(test)
        out = []
        for i, (number, life) in enumerate(zip(test["CompoundNumber"], test["TyreLife"])):
            line = self.lines.get((number,))
            out.append(line[0] + line[1] * life if line else fallback[i])
        return np.array(out)


class GradientBoosting:
    """Gradient-boosted trees on tyre, weather and race features.

    Trained with absolute error, the same measure we evaluate with, so single
    very slow laps (traffic, mistakes) pull the model less.
    """

    def __init__(self, features, categorical=(), name=None, **params):
        self.features = list(features)
        self.categorical = [f for f in categorical if f in self.features]
        self.name = name or "Gradient boosting"
        self.params = {
            "loss": "absolute_error", "learning_rate": 0.05, "max_iter": 300,
            "max_leaf_nodes": 15, "min_samples_leaf": 200, "random_state": 0,
        } | params

    def _matrix(self, df):
        X = df[self.features].copy()
        for column in self.categorical:
            X[column] = pd.Categorical(X[column], categories=self.categories[column])
        return X

    def fit(self, train):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.categories = {c: sorted(train[c].unique()) for c in self.categorical}
        self.model = HistGradientBoostingRegressor(
            categorical_features="from_dtype", **self.params
        )
        self.model.fit(self._matrix(train), train["PaceDelta"])
        return self

    def predict(self, test):
        return self.model.predict(self._matrix(test))


def gap_closed(results: pd.DataFrame) -> pd.Series:
    """Share of the explainable error each model removes.

    0 = no better than "no degradation", 1 = as good as the oracle.
    Expects the first row to be the no-degradation baseline and the last the oracle.
    """
    mae = results["MAE (s)"]
    share = (mae.iloc[0] - mae) / (mae.iloc[0] - mae.iloc[-1])
    return pd.Series(share.round(2).to_numpy(), index=results["Model"], name="Gap closed")


def slopes_per_race(df: pd.DataFrame) -> pd.DataFrame:
    """Degradation (s per lap of tyre age) for every race and compound."""
    df = add_pace_delta_per_race(df) if "PaceDelta" not in df else df
    lines = _fit_lines(df, ["RaceId", "Compound", "CompoundNumber"])
    return pd.DataFrame(
        [(race, compound, number, slope)
         for (race, compound, number), (_, slope) in lines.items()],
        columns=["RaceId", "Compound", "CompoundNumber", "DegSecondsPerLap"],
    )
