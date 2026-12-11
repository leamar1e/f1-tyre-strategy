"""Build reference/pirelli_compounds.csv: which Pirelli compounds (C1-C6) were
hard, medium and soft at each race.

Source: the "Background" section of each race's English Wikipedia article,
which cites Pirelli's own press releases. Races where the sentence cannot be
parsed are listed at the end and have to be filled in by hand.

Run: uv run python scripts/fetch_pirelli_compounds.py
"""

from __future__ import annotations

import csv
import re
import time
from pathlib import Path

import requests

from tyre_strategy.data import list_races

OUT = Path(__file__).resolve().parents[1] / "reference" / "pirelli_compounds.csv"

# OpenF1 circuit name -> Wikipedia article name (without the year)
GRAND_PRIX = {
    "Sakhir": "Bahrain Grand Prix",
    "Jeddah": "Saudi Arabian Grand Prix",
    "Melbourne": "Australian Grand Prix",
    "Suzuka": "Japanese Grand Prix",
    "Shanghai": "Chinese Grand Prix",
    "Baku": "Azerbaijan Grand Prix",
    "Miami": "Miami Grand Prix",
    "Imola": "Emilia Romagna Grand Prix",
    "Monte Carlo": "Monaco Grand Prix",
    "Catalunya": "Spanish Grand Prix",
    "Montreal": "Canadian Grand Prix",
    "Spielberg": "Austrian Grand Prix",
    "Silverstone": "British Grand Prix",
    "Hungaroring": "Hungarian Grand Prix",
    "Spa-Francorchamps": "Belgian Grand Prix",
    "Zandvoort": "Dutch Grand Prix",
    "Monza": "Italian Grand Prix",
    "Singapore": "Singapore Grand Prix",
    "Lusail": "Qatar Grand Prix",
    "Austin": "United States Grand Prix",
    "Mexico City": "Mexico City Grand Prix",
    "Interlagos": "São Paulo Grand Prix",
    "Las Vegas": "Las Vegas Grand Prix",
    "Yas Marina Circuit": "Abu Dhabi Grand Prix",
}

# "brought the C1, C2, and C3 tyre compounds" -> hardest first
PATTERN = re.compile(r"\bC([1-6]),\s*C([1-6]),?\s+and\s+C([1-6])\b")


def compounds_from_wikipedia(title: str) -> tuple[int, int, int] | None:
    url = "https://en.wikipedia.org/w/index.php"
    response = requests.get(
        url,
        params={"title": title, "action": "raw"},
        headers={"User-Agent": "tyre-strategy-research/0.1"},
        timeout=30,
    )
    response.raise_for_status()
    redirect = re.match(r"#REDIRECT \[\[([^\]]+)\]\]", response.text, re.IGNORECASE)
    if redirect:  # renamed article, e.g. "Emilia Romagna" -> "Emilia-Romagna"
        return compounds_from_wikipedia(redirect.group(1))
    match = PATTERN.search(response.text)
    if not match:
        return None
    hard, medium, soft = sorted(int(c) for c in match.groups())
    return hard, medium, soft


def main() -> None:
    rows, missing = [], []
    for year in (2023, 2024, 2025):
        for race in list_races(year):
            event = race["circuit_short_name"]
            title = f"{year} {GRAND_PRIX[event]}"
            found = compounds_from_wikipedia(title)
            time.sleep(0.5)
            if found is None:
                missing.append(title)
                continue
            hard, medium, soft = found
            rows.append(
                {"Year": year, "Event": event, "HARD": hard, "MEDIUM": medium,
                 "SOFT": soft, "Source": f"Wikipedia: {title}"}
            )
            print(f"{title:<38} C{hard} C{medium} C{soft}")

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} races written to {OUT}")
    for title in missing:
        print(f"not found, fill in by hand: {title}")


if __name__ == "__main__":
    main()
