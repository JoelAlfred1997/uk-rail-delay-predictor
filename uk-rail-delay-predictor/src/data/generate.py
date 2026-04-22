"""
Synthetic UK rail performance data generator.

Produces a dataset that mirrors the ORR punctuality data schema.
Delays are modelled with realistic distributions:
  - Right-skewed: most on-time, heavy tail for major delays
  - TOC-specific base rates
  - Hour-of-day and seasonal effects
  - Weather correlation proxy via season/month
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.utils.logging import get_logger

logger = get_logger(__name__)

# ── Station catalogue ──────────────────────────────────────────────────────────

STATIONS = {
    # London termini
    "LBG": ("London Bridge", "London"),
    "VIC": ("London Victoria", "London"),
    "PAD": ("London Paddington", "London"),
    "EUS": ("London Euston", "London"),
    "KGX": ("London Kings Cross", "London"),
    "LST": ("London Liverpool St", "London"),
    "WAT": ("London Waterloo", "London"),
    "MCV": ("Manchester Victoria", "North West"),
    "MAN": ("Manchester Piccadilly", "North West"),
    "LIV": ("Liverpool Lime Street", "North West"),
    "BHM": ("Birmingham New Street", "Midlands"),
    "COV": ("Coventry", "Midlands"),
    "LEI": ("Leicester", "Midlands"),
    "NOT": ("Nottingham", "Midlands"),
    "SHF": ("Sheffield", "Yorkshire"),
    "LDS": ("Leeds", "Yorkshire"),
    "YRK": ("York", "Yorkshire"),
    "NCL": ("Newcastle", "North East"),
    "EDB": ("Edinburgh Waverley", "Scotland"),
    "GLC": ("Glasgow Central", "Scotland"),
    "BRI": ("Bristol Temple Meads", "South West"),
    "EXD": ("Exeter St Davids", "South West"),
    "PLY": ("Plymouth", "South West"),
    "CDF": ("Cardiff Central", "Wales"),
    "SWA": ("Swansea", "Wales"),
    "NRW": ("Norwich", "East Anglia"),
    "CBG": ("Cambridge", "East Anglia"),
    "IPW": ("Ipswich", "East Anglia"),
    "OXF": ("Oxford", "South East"),
    "RDG": ("Reading", "South East"),
    "SOU": ("Southampton Central", "South East"),
    "BRH": ("Brighton", "South East"),
}

TOCS = {
    "GWR":  {"name": "Great Western Railway",     "base_delay_rate": 0.27},
    "LNER": {"name": "London North Eastern Rly",   "base_delay_rate": 0.22},
    "TPE":  {"name": "TransPennine Express",        "base_delay_rate": 0.38},
    "EMR":  {"name": "East Midlands Railway",       "base_delay_rate": 0.25},
    "AWC":  {"name": "Avanti West Coast",           "base_delay_rate": 0.35},
    "SE":   {"name": "Southeastern",                "base_delay_rate": 0.28},
    "SWR":  {"name": "South Western Railway",       "base_delay_rate": 0.30},
    "CC":   {"name": "c2c",                         "base_delay_rate": 0.20},
    "GTR":  {"name": "Govia Thameslink Railway",    "base_delay_rate": 0.32},
    "XC":   {"name": "CrossCountry",                "base_delay_rate": 0.34},
    "AW":   {"name": "Transport for Wales",         "base_delay_rate": 0.31},
    "SR":   {"name": "ScotRail",                    "base_delay_rate": 0.29},
}

ROUTE_CORRIDORS = [
    "ECML", "WCML", "GWM", "MML", "TransPennine",
    "Southeastern", "SWR_Main", "Anglia", "Wales_Main",
]

# Stations that serve specific TOCs (simplified)
TOC_STATION_MAP = {
    "GWR":  ["PAD", "BRI", "EXD", "PLY", "OXF", "RDG"],
    "LNER": ["KGX", "LDS", "YRK", "NCL", "EDB"],
    "TPE":  ["MCV", "MAN", "LIV", "LDS", "SHF", "NCL"],
    "EMR":  ["NOT", "LEI", "SHF", "EUS"],
    "AWC":  ["EUS", "MAN", "LIV", "BHM", "GLC"],
    "SE":   ["LBG", "VIC"],
    "SWR":  ["WAT", "SOU", "BRH"],
    "CC":   ["LST"],
    "GTR":  ["LBG", "VIC", "KGX"],
    "XC":   ["BHM", "BRI", "MAN", "EDB", "NCL"],
    "AW":   ["CDF", "SWA", "BHM"],
    "SR":   ["GLC", "EDB"],
}


def _hour_delay_multiplier(hour: int) -> float:
    """Return a delay probability multiplier for a given hour of day."""
    profile = {
        0: 0.5, 1: 0.4, 2: 0.4, 3: 0.4, 4: 0.5, 5: 0.7,
        6: 1.1, 7: 1.5, 8: 1.8, 9: 1.4, 10: 0.9, 11: 0.8,
        12: 0.85, 13: 0.9, 14: 0.85, 15: 1.0, 16: 1.3, 17: 1.8,
        18: 1.6, 19: 1.2, 20: 0.9, 21: 0.7, 22: 0.6, 23: 0.5,
    }
    return profile.get(hour, 1.0)


def _season_delay_multiplier(month: int) -> float:
    """Winter months have higher delay rates (frost, leaves, flooding)."""
    return {
        1: 1.3, 2: 1.25, 3: 1.1, 4: 0.9, 5: 0.85, 6: 0.85,
        7: 0.9, 8: 0.85, 9: 0.95, 10: 1.1, 11: 1.2, 12: 1.3,
    }.get(month, 1.0)


UK_BANK_HOLIDAYS_2022_2024 = {
    "2022-01-03", "2022-04-15", "2022-04-18", "2022-05-02",
    "2022-06-02", "2022-06-03", "2022-08-29", "2022-12-26", "2022-12-27",
    "2023-01-02", "2023-04-07", "2023-04-10", "2023-05-01",
    "2023-05-08", "2023-05-29", "2023-08-28", "2023-12-25", "2023-12-26",
    "2024-01-01", "2024-03-29", "2024-04-01", "2024-05-06",
    "2024-05-27", "2024-08-26", "2024-12-25", "2024-12-26",
}


def generate_dataset(n_records: int = 120_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic UK rail performance dataset.

    Schema mirrors ORR punctuality data with additional engineered columns.
    Each row represents one scheduled service.
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)

    logger.info(f"Generating {n_records:,} synthetic rail service records…")

    # ── Date range: Jan 2022 – Dec 2024 ───────────────────────────────────────
    start = pd.Timestamp("2022-01-01")
    end   = pd.Timestamp("2024-12-31 23:59:00")
    total_minutes = int((end - start).total_seconds() / 60)
    random_minutes = rng.integers(0, total_minutes, size=n_records)
    timestamps = start + pd.to_timedelta(random_minutes, unit="min")

    scheduled_departure = pd.DatetimeIndex(timestamps)
    bank_holiday_set = set(UK_BANK_HOLIDAYS_2022_2024)

    # ── TOC assignment ─────────────────────────────────────────────────────────
    toc_codes = list(TOCS.keys())
    toc_weights = np.array([1 / len(toc_codes)] * len(toc_codes))
    tocs = rng.choice(toc_codes, size=n_records, p=toc_weights)

    # ── Station pairs ──────────────────────────────────────────────────────────
    origins, destinations = [], []
    for toc in tocs:
        pool = TOC_STATION_MAP.get(toc, list(STATIONS.keys()))
        if len(pool) < 2:
            pool = list(STATIONS.keys())
        o, d = random.sample(pool, 2)
        origins.append(o)
        destinations.append(d)

    origins = np.array(origins)
    destinations = np.array(destinations)

    # ── Route distance proxy ───────────────────────────────────────────────────
    route_distances = rng.integers(20, 600, size=n_records)
    num_stops = np.maximum(1, (route_distances / 40).astype(int) + rng.integers(-1, 2, size=n_records))

    # ── Corridor assignment ────────────────────────────────────────────────────
    corridors = rng.choice(ROUTE_CORRIDORS, size=n_records)

    # ── Temporal features ──────────────────────────────────────────────────────
    hours = scheduled_departure.hour
    days_of_week = scheduled_departure.dayofweek
    months = scheduled_departure.month
    dates_str = scheduled_departure.strftime("%Y-%m-%d")

    is_weekend = (days_of_week >= 5).astype(int)
    is_bank_holiday = np.array([1 if d in bank_holiday_set else 0 for d in dates_str])

    # School term approx: not school hols = term time (higher commuter demand)
    school_holiday_months = {1, 4, 8, 12}
    is_school_holiday = np.array([1 if m in school_holiday_months else 0 for m in months])

    # ── Delay simulation ───────────────────────────────────────────────────────
    delay_probs = np.array([
        TOCS[toc]["base_delay_rate"] *
        _hour_delay_multiplier(int(h)) *
        _season_delay_multiplier(int(m))
        for toc, h, m in zip(tocs, hours, months)
    ])
    delay_probs = np.clip(delay_probs, 0.05, 0.85)

    is_delayed = (rng.random(n_records) < delay_probs).astype(int)

    # Delay minutes: gamma distribution (right-skewed, realistic)
    delay_minutes = np.where(
        is_delayed,
        rng.gamma(shape=2.5, scale=4.0, size=n_records).clip(5, 180).astype(int),
        rng.integers(0, 5, size=n_records),  # slight variation even for on-time
    )

    # Cancellation: ~5% of delayed services cancelled
    is_cancelled = np.where(
        is_delayed,
        (rng.random(n_records) < 0.05).astype(int),
        0,
    )

    # ── Build DataFrame ────────────────────────────────────────────────────────
    df = pd.DataFrame({
        "service_id":          [f"SVC{i:07d}" for i in range(n_records)],
        "scheduled_departure": scheduled_departure,
        "toc":                 tocs,
        "origin_station":      origins,
        "destination_station": destinations,
        "route_corridor":      corridors,
        "route_distance_km":   route_distances,
        "num_scheduled_stops": num_stops,
        "hour":                hours,
        "day_of_week":         days_of_week,
        "month":               months,
        "year":                scheduled_departure.year,
        "is_weekend":          is_weekend,
        "is_bank_holiday":     is_bank_holiday,
        "is_school_holiday":   is_school_holiday,
        "delay_minutes":       delay_minutes,
        "is_delayed":          is_delayed,
        "is_cancelled":        is_cancelled,
    })

    df = df.sort_values("scheduled_departure").reset_index(drop=True)

    logger.info(
        f"Dataset generated: {len(df):,} rows | "
        f"delay rate: {df['is_delayed'].mean():.1%} | "
        f"cancellation rate: {df['is_cancelled'].mean():.1%}"
    )
    return df


def save_raw_data(df: pd.DataFrame, path: str = "data/raw/rail_performance.csv") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info(f"Raw data saved → {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    df = generate_dataset(
        n_records=cfg["data"]["n_records"],
        seed=cfg["project"]["random_seed"],
    )
    save_raw_data(df, cfg["paths"]["raw_data"])
