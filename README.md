# F1 Tyre Strategy

How fast do Formula 1 tyres wear out, and when is the best moment to pit?
This project models tyre degradation from public timing data and uses it to compare pit-stop strategies.

> 🚧 Work in progress. Unofficial fan project, not associated with Formula 1 or the FIA.

<!-- TODO: add the degradation chart here once it is final -->

## Questions

1. How many seconds per lap does each compound (soft, medium, hard) lose as it gets older?
2. Can a model predict lap times in races it has never seen?
3. One stop or two? When does an undercut pay off?

## Approach

| Step | What | Status |
|---|---|---|
| 1 | Load races from the [OpenF1 API](https://openf1.org) | ✅ |
| 2 | Clean laps: no lap 1, no pit laps, no safety car or VSC, dry tyres, no outliers | ✅ |
| 3 | Correct for fuel burn (the car gets lighter and faster every lap) | ✅ |
| 4 | Baseline: one straight line per compound | ✅ |
| 5 | All races 2023–2025 (69 races, 62,547 clean laps), evaluation on unseen races | ✅ |
| 6 | Better model (temperature, Pirelli compound C1–C5, gradient boosting) | ⬜ |
| 7 | Strategy simulator: pit loss per track, 1-stop vs 2-stop, undercut | ⬜ |

## Results so far

Trained on 2023–2024, tested on all 2025 races. Error = mean absolute error of the predicted lap time, in seconds.

| Model | Error on 2025 races |
|---|---|
| No degradation | 0.545 s |
| One line per compound | **0.509 s** |
| One line per track and compound | 0.566 s |
| Oracle (line fitted on the test race itself) | 0.463 s |

- **Most of the error is noise.** Even a line fitted on the test race is off by 0.46 s per lap: traffic, mistakes and pace management. A tyre model can explain about 0.08 s of it.
- **One line per compound closes 44 % of that gap.** Softs lose about 0.04 s per lap of age, mediums and hards about 0.02 s.
- **Knowing the track makes it worse.** A track's degradation changes a lot between seasons (correlation 0.2–0.4), probably because Pirelli brings different compounds to the same track in different years. Sakhir is the exception: about 0.09 s per lap every year.

Details: [`02_all_races_baselines.ipynb`](notebooks/02_all_races_baselines.ipynb).

## Assumptions

- **Fuel:** about 100 kg at the start, burned evenly; each kg costs about 0.03 s per lap.
- **Pace delta:** each lap is compared to the driver's own median, so fast and slow cars are comparable.
- **Data:** OpenF1 starts in 2023. 2023–2025 share the same car generation; 2026 brought new regulations and is kept separate.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run jupyter lab notebooks/
```

The first run downloads race data into `data/` (not committed). No account or API key needed. Loading all 70 races takes about 10–15 minutes because OpenF1 limits requests; after that everything is read from disk.

## Structure

```
src/tyre_strategy/
  data.py          load (OpenF1), clean and fuel-correct race laps
  dataset.py       build one table from all races
  degradation.py   pace delta and straight-line fit
  evaluation.py    season split, baselines, error table
notebooks/
  01_explore_one_race.ipynb
  02_all_races_baselines.ipynb
```

## Data

Timing, tyre, pit, weather and race-control data via the free [OpenF1 API](https://openf1.org). Formula 1 data is the property of Formula One World Championship Limited.
