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
| 4 | Baseline: one straight line per compound | ✅ one race |
| 5 | More races (2023–2025), evaluation on held-out races | ⬜ |
| 6 | Better model (gradient boosting with track, temperature, team) | ⬜ |
| 7 | Strategy simulator: pit loss per track, 1-stop vs 2-stop, undercut | ⬜ |

## Results

_Coming soon._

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

The first run downloads race data into `data/cache/` (not committed). No account or API key needed.

## Structure

```
src/tyre_strategy/
  data.py          load (OpenF1), clean and fuel-correct race laps
  degradation.py   baseline degradation model
notebooks/
  01_explore_one_race.ipynb
```

## Data

Timing, tyre, pit, weather and race-control data via the free [OpenF1 API](https://openf1.org). Formula 1 data is the property of Formula One World Championship Limited.
