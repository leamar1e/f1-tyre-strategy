# F1 Tyre Strategy

How fast do Formula 1 tyres wear out, and when is the best moment to pit?
This project models tyre degradation from public timing data and uses it to compare pit-stop strategies.

> 🚧 Work in progress. Unofficial fan project, not associated with Formula 1 or the FIA.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hungary_2025_strategy_dark.png">
  <img alt="Chart: Hungarian Grand Prix 2025, when to change tyres mattered more than how often. It shows the time a driver loses over the race with a single tyre change, by the lap of that change, compared with the fastest plan (two tyre changes, on laps 17 and 43). Changing on lap 15 loses about 16.5 seconds; laps 31 to 35 are a sweet spot, less than 1 second slower than the fastest plan; changing on lap 40 loses about 3 seconds. Norris changed tyres once, on lap 31, and won." src="docs/hungary_2025_strategy_light.png">
</picture>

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
| 5 | All races 2023–2025 (69 races, 62,673 clean laps), evaluation on unseen races | ✅ |
| 6 | Better model: Pirelli compounds C1–C6, race progress, gradient boosting | ✅ |
| 7 | Strategy simulator: pit loss per track, 1-stop vs 2-stop, undercut | ✅ |

## Results so far

### Strategy simulator (step 7)

The simulator ranks every 1- and 2-stop strategy of a race, using pit loss and tyre wear measured in that race.

- **It picks the number of stops most drivers chose in 16 of 21 dry races of 2025.** Most misses have a clear reason: a safety car made an extra stop cheap, or the two options were within a few seconds.
- **Hungary 2025:** one and two stops are 0.8 s apart. The field split, and Norris won with one stop (M31 – H39), almost the simulator's best one-stop (M33 – H37).
- **A pit stop costs about 22 s**, from 19 s at Spa, Miami and Montreal to 29 s in Singapore.
- **Not modelled:** track position and overtaking, safety-car chances, used tyre sets, special rules (Monaco's two mandatory stops).

Details: [`04_strategy_simulator.ipynb`](notebooks/04_strategy_simulator.ipynb).

### Lap-time models (steps 5 and 6)

Trained on 2023–2024, tested once on all 2025 races (features chosen on 2024 beforehand). Error = mean absolute error of the predicted lap time, in seconds. "Gap closed" = how much of the error a tyre model can explain is actually explained.

| Model | Error on 2025 races | Gap closed |
|---|---|---|
| No degradation | 0.545 s | 0 % |
| One line per compound | 0.509 s | 44 % |
| One line per track and compound | 0.566 s | worse than nothing |
| **Gradient boosting** (tyre age, compound, Pirelli C1–C6, race progress) | **0.491 s** | **66 %** |
| Oracle (line fitted on the test race itself) | 0.463 s | 100 % |

- **Most of the error is noise.** Even a line fitted on the test race is off by 0.46 s per lap: traffic, mistakes and pace management.
- **Softer Pirelli compounds do not wear faster per lap.** C1 to C5 all lose about 0.04 s per lap in the median, because Pirelli picks softer compounds for tracks that are gentle on tyres.
- **Race progress helps, weather, track and team hurt.** With about 20 races per season, the latter let the model memorise races instead of learning how tyres behave.
- **Selection bias for old tyres.** Teams only run long stints where the tyres hold up, so a model trained across races learns that old tyres stop wearing. The simulator therefore uses a model fitted per race and never runs a stint longer than anyone did.

Details: [`02_all_races_baselines.ipynb`](notebooks/02_all_races_baselines.ipynb), [`03_better_model.ipynb`](notebooks/03_better_model.ipynb).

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

The notebooks are stored without outputs; run them to see tables and charts. The first run downloads race data into `data/` (not committed). No account or API key needed. Loading all 70 races takes about 10–15 minutes because OpenF1 limits requests; after that everything is read from disk.

## Structure

```
src/tyre_strategy/
  data.py          load (OpenF1), clean and fuel-correct race laps
  dataset.py       build one table from all races
  degradation.py   pace delta and straight-line fit
  features.py      Pirelli compound and other model features
  evaluation.py    season split, models, error table
  strategy.py      pit loss, tyre model per race, strategy simulator, undercut
notebooks/
  01_explore_one_race.ipynb
  02_all_races_baselines.ipynb
  03_better_model.ipynb
  04_strategy_simulator.ipynb
scripts/
  fetch_pirelli_compounds.py   builds reference/pirelli_compounds.csv
  make_readme_figure.py        draws the figure at the top of this README
reference/
  pirelli_compounds.csv        C1–C6 used as hard/medium/soft at each race
```

## Data

Timing, tyre, pit, weather and race-control data via the free [OpenF1 API](https://openf1.org). Pirelli compound choices per race from the races' Wikipedia articles, which cite Pirelli's press releases. Formula 1 data is the property of Formula One World Championship Limited.
