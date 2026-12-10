import time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import requests

# Verified high-priority Nigerian LGAs (State, LGA) -> (lat, lon, nihsa_risk_tier: 2=High, 1=Moderate, 0=Low)
LGA_COORDS = {
    ("Niger", "Mokwa"): (9.2948, 5.0541, 2),
    ("Niger", "Lapai"): (9.0444, 6.5709, 2),
    ("Niger", "Lavun"): (9.2000, 5.6000, 2),
    ("Borno", "Maiduguri"): (11.8333, 13.1500, 2),
    ("Borno", "Konduga"): (11.6533, 13.4179, 2),
    ("Borno", "Jere"): (11.8833, 13.2167, 2),
    ("Kogi", "Lokoja"): (7.8023, 6.7333, 2),
    ("Kogi", "Ibaji"): (6.8667, 6.8000, 2),
    ("Benue", "Makurdi"): (7.7322, 8.5391, 2),
    ("Benue", "Guma"): (7.8833, 8.7667, 2),
    ("Bayelsa", "Yenagoa"): (4.9267, 6.2676, 2),
    ("Bayelsa", "Southern Ijaw"): (4.7667, 6.0833, 2),
    ("Anambra", "Onitsha North"): (6.1667, 6.7833, 2),
    ("Anambra", "Ogbaru"): (6.0167, 6.7167, 2),
    ("Kebbi", "Argungu"): (12.7448, 4.5251, 2),
    ("Kebbi", "Bagudo"): (11.4035, 4.2257, 2),
    ("Adamawa", "Yola South"): (9.2035, 12.4954, 2),
    ("Adamawa", "Fufore"): (9.2217, 12.6497, 2),
    ("Adamawa", "Numan"): (9.4669, 12.0328, 2),
    ("Jigawa", "Hadejia"): (12.4506, 10.0404, 2),
    ("Sokoto", "Dange/Shuni"): (12.8531, 5.3457, 1),
    ("Sokoto", "Tureta"): (12.5939, 5.5425, 1),
    ("Taraba", "Ibi"): (8.1812, 9.7443, 2),
    ("Delta", "Patani"): (5.2289, 6.1914, 2),
    ("Rivers", "Ahoada West"): (5.0833, 6.4667, 2),
    ("Kano", "Kura"): (11.7723, 8.4263, 1),
    ("Katsina", "Jibia"): (13.0938, 7.2262, 1),
}

# Verified NEMA / UN OCHA / NIIA historical flood events (2022–2025)
SEED_FLOOD_EVENTS = [
    ("Niger", "Mokwa", "2025-05-29", 3018),
    ("Niger", "Lapai", "2025-05-29", 1250),
    ("Sokoto", "Dange/Shuni", "2025-07-23", 680),
    ("Sokoto", "Tureta", "2025-07-23", 471),
    ("Borno", "Maiduguri", "2024-09-10", 215000),
    ("Borno", "Konduga", "2024-09-10", 112000),
    ("Borno", "Jere", "2024-09-10", 87176),
    ("Adamawa", "Fufore", "2024-08-28", 18400),
    ("Adamawa", "Numan", "2024-09-04", 14200),
    ("Bayelsa", "Yenagoa", "2024-09-18", 42000),
    ("Kogi", "Lokoja", "2024-09-22", 38500),
    ("Kogi", "Ibaji", "2022-10-12", 95000),
    ("Kogi", "Lokoja", "2022-10-10", 64000),
    ("Bayelsa", "Southern Ijaw", "2022-10-18", 140000),
    ("Anambra", "Ogbaru", "2022-10-08", 88000),
    ("Benue", "Makurdi", "2022-09-28", 52000),
    ("Benue", "Guma", "2022-09-25", 41000),
    ("Kebbi", "Argungu", "2022-09-14", 36000),
    ("Kebbi", "Bagudo", "2022-09-16", 29500),
    ("Jigawa", "Hadejia", "2022-08-22", 47000),
    ("Delta", "Patani", "2022-10-15", 53000),
    ("Rivers", "Ahoada West", "2022-10-16", 61000),
    ("Taraba", "Ibi", "2022-09-20", 24000),
    ("Adamawa", "Yola South", "2022-09-12", 31000),
]


def resolve_lga_coordinates(state: str, lga: str) -> tuple[float, float, int]:
    """Return (lat, lon, nihsa_risk_tier) for any Nigerian State and LGA."""
    key = (state.strip().title(), lga.strip().title())
    if key in LGA_COORDS:
        return LGA_COORDS[key]

    # Fallback: Open-Meteo free geocoding API
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": f"{lga}, {state}, Nigeria", "count": 1, "format": "json"}
    try:
        resp = requests.get(url, params=params, timeout=10)
        results = resp.json().get("results", [])
        if results:
            return float(results[0]["latitude"]), float(results[0]["longitude"]), 1
    except Exception:
        pass
    raise ValueError(f"Could not resolve coordinates for {lga}, {state}")


def load_historical_events(csv_path: str | None = None) -> pd.DataFrame:
    """
    Load dated LGA flood events from a standardized CSV (columns: state, lga, event_date, affected_pop)
    or fall back to verified NEMA/OCHA/NIIA seed events, plus balanced non-flood control dates.
    """
    if csv_path and Path(csv_path).exists():
        pos_df = pd.read_csv(csv_path)
        pos_df["event_date"] = pd.to_datetime(pos_df["event_date"]).dt.strftime("%Y-%m-%d")
    else:
        pos_df = pd.DataFrame(
            SEED_FLOOD_EVENTS, columns=["state", "lga", "event_date", "affected_pop"]
        )

    pos_df["flood_occurred"] = 1

    # Generate balanced negative (non-flood) control samples:
    # 1) 180 days prior (dry-season baseline for the exact same LGA)
    # 2) 45 days prior (early/non-peak rainy season check)
    neg_records = []
    for _, row in pos_df.iterrows():
        dt = datetime.strptime(row["event_date"], "%Y-%m-%d")
        for offset_days in (180, 45):
            ctrl_date = (dt - timedelta(days=offset_days)).strftime("%Y-%m-%d")
            neg_records.append({
                "state": row["state"],
                "lga": row["lga"],
                "event_date": ctrl_date,
                "affected_pop": 0,
                "flood_occurred": 0,
            })

    neg_df = pd.DataFrame(neg_records)
    full_df = pd.concat([pos_df, neg_df], ignore_index=True).drop_duplicates(
        subset=["state", "lga", "event_date"]
    )
    return full_df


def fetch_7day_historical_features(lat: float, lon: float, target_date: str, risk_tier: int) -> dict:
    """Fetch 7-day antecedent weather & soil moisture ending on target_date from Open-Meteo Archive."""
    end_dt = datetime.strptime(target_date, "%Y-%m-%d").date()
    start_dt = end_dt - timedelta(days=6)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "daily": "precipitation_sum,rain_sum,et0_fao_evapotranspiration,temperature_2m_max",
        "hourly": "soil_moisture_0_to_7cm",
        "timezone": "Africa/Lagos",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    daily = payload["daily"]
    precip = np.array(daily["precipitation_sum"], dtype=float)
    et0 = np.array(daily["et0_fao_evapotranspiration"], dtype=float)
    tmax = np.array(daily["temperature_2m_max"], dtype=float)
    soil = np.array(payload["hourly"]["soil_moisture_0_to_7cm"], dtype=float)

    rain_7d = float(np.nansum(precip))
    et0_7d = float(np.nansum(et0))
    month = end_dt.month

    return {
        "rain_1d": float(precip[-1]),
        "rain_3d_sum": float(np.nansum(precip[-3:])),
        "rain_7d_sum": rain_7d,
        "max_daily_rain_7d": float(np.nanmax(precip)),
        "water_balance_7d": rain_7d - et0_7d,
        "soil_moisture_7d_mean": float(np.nanmean(soil)),
        "soil_moisture_latest": float(np.nanmean(soil[-24:])),
        "temp_max_7d_mean": float(np.nanmean(tmax)),
        "basin_risk_tier": int(risk_tier),
        "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
    }


def fetch_7day_live_forecast(state: str, lga: str) -> pd.DataFrame:
    """Fetch live 7-day daily forecast for real-time LGA inference in Streamlit."""
    lat, lon, risk_tier = resolve_lga_coordinates(state, lga)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "forecast_days": 7,
        "daily": "precipitation_sum,et0_fao_evapotranspiration,temperature_2m_max",
        "hourly": "soil_moisture_0_to_7cm",
        "timezone": "Africa/Lagos",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    daily = payload["daily"]
    dates = daily["time"]
    precip = np.array(daily["precipitation_sum"], dtype=float)
    et0 = np.array(daily["et0_fao_evapotranspiration"], dtype=float)
    tmax = np.array(daily["temperature_2m_max"], dtype=float)
    hourly_soil = np.array(payload["hourly"]["soil_moisture_0_to_7cm"], dtype=float)
    daily_soil = hourly_soil.reshape(7, 24).mean(axis=1)

    rows = []
    for day_idx in range(7):
        win_start = max(0, day_idx - 6)
        p_win = precip[win_start : day_idx + 1]
        e_win = et0[win_start : day_idx + 1]
        s_win = daily_soil[win_start : day_idx + 1]
        month = datetime.strptime(dates[day_idx], "%Y-%m-%d").month

        rows.append({
            "date": dates[day_idx],
            "rain_1d": float(precip[day_idx]),
            "rain_3d_sum": float(np.nansum(precip[max(0, day_idx - 2) : day_idx + 1])),
            "rain_7d_sum": float(np.nansum(p_win)),
            "max_daily_rain_7d": float(np.nanmax(p_win)),
            "water_balance_7d": float(np.nansum(p_win) - np.nansum(e_win)),
            "soil_moisture_7d_mean": float(np.nanmean(s_win)),
            "soil_moisture_latest": float(daily_soil[day_idx]),
            "temp_max_7d_mean": float(np.nanmean(tmax[win_start : day_idx + 1])),
            "basin_risk_tier": int(risk_tier),
            "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
            "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
        })
    return pd.DataFrame(rows)


def build_training_dataset(
    events_csv: str | None = None,
    output_csv: str = "data/training_features.csv",
    sleep_sec: float = 0.25,
) -> pd.DataFrame:
    """Build and cache the full feature matrix from historical flood & control dates."""
    events_df = load_historical_events(events_csv)
    feature_rows = []

    for _, row in events_df.iterrows():
        try:
            lat, lon, tier = resolve_lga_coordinates(row["state"], row["lga"])
            feats = fetch_7day_historical_features(lat, lon, row["event_date"], tier)
            feats["state"] = row["state"]
            feats["lga"] = row["lga"]
            feats["event_date"] = row["event_date"]
            feats["flood_occurred"] = int(row["flood_occurred"])
            feature_rows.append(feats)
            time.sleep(sleep_sec)
        except Exception as exc:
            print(f"Skipping {row['lga']}, {row['state']} ({row['event_date']}): {exc}")

    df = pd.DataFrame(feature_rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
