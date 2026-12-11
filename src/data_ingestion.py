import time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import requests

# State -> list of (LGA, lat, lon, nihsa_risk_tier: 2=High, 1=Moderate, 0=Low)
STATE_LGAS = {
    "Abia": [("Umuahia North", 5.5250, 7.4944, 1), ("Ukwa West", 4.9833, 7.2500, 2)],
    "Adamawa": [
        ("Demsa", 9.4557, 12.1525, 2), ("Fufore", 9.2217, 12.6497, 2),
        ("Ganye", 8.4342, 12.0519, 1), ("Girei", 9.3653, 12.5364, 2),
        ("Gombi", 10.1676, 12.7368, 1), ("Guyuk", 9.9066, 11.9275, 2),
        ("Hong", 10.2330, 12.9281, 1), ("Jada", 8.7568, 12.1554, 1),
        ("Lamurde", 9.6083, 11.7931, 2), ("Madagali", 10.8894, 13.6283, 1),
        ("Maiha", 9.9967, 13.2167, 1), ("Mayo-Belwa", 9.0542, 12.0579, 1),
        ("Michika", 10.6204, 13.3893, 1), ("Mubi South", 10.1931, 13.3944, 1),
        ("Numan", 9.4669, 12.0328, 2), ("Shelleng", 9.8965, 12.0057, 2),
        ("Song", 9.8267, 12.6238, 1), ("Toungo", 8.1173, 12.0461, 1),
        ("Yola North", 9.2795, 12.4582, 2), ("Yola South", 9.2035, 12.4954, 2),
    ],
    "Akwa Ibom": [("Uyo", 5.0377, 7.9128, 1), ("Ibeno", 4.5687, 7.9764, 2)],
    "Anambra": [
        ("Awka South", 6.2104, 7.0741, 1), ("Ogbaru", 6.0167, 6.7167, 2),
        ("Onitsha North", 6.1667, 6.7833, 2), ("Anambra West", 6.3333, 6.8000, 2),
    ],
    "Bauchi": [("Bauchi", 10.3158, 9.8442, 1), ("Zaki", 12.2667, 10.3333, 2)],
    "Bayelsa": [
        ("Yenagoa", 4.9267, 6.2676, 2), ("Southern Ijaw", 4.7667, 6.0833, 2),
        ("Sagbama", 5.1544, 6.1925, 2), ("Ogbia", 4.6833, 6.3167, 2),
    ],
    "Benue": [
        ("Makurdi", 7.7322, 8.5391, 2), ("Guma", 7.8833, 8.7667, 2),
        ("Agatu", 7.9000, 7.8500, 2), ("Logo", 7.5500, 9.2000, 2),
    ],
    "Borno": [
        ("Abadam", 13.6119, 13.2714, 2), ("Askira/Uba", 10.6508, 12.9089, 1),
        ("Bama", 11.5214, 13.6894, 2), ("Bayo", 10.4533, 11.6811, 1),
        ("Biu", 10.6129, 12.1946, 1), ("Chibok", 10.8694, 12.8464, 1),
        ("Damboa", 11.1553, 12.7564, 1), ("Dikwa", 12.0361, 13.9186, 2),
        ("Guzamala", 12.9083, 13.1750, 1), ("Gwoza", 11.0831, 13.6958, 1),
        ("Hawul", 10.4500, 12.2167, 1), ("Jere", 11.8833, 13.2167, 2),
        ("Kaga", 11.7917, 12.4667, 1), ("Kala/Balge", 12.1833, 14.4333, 2),
        ("Konduga", 11.6533, 13.4179, 2), ("Kukawa", 12.9248, 13.5662, 2),
        ("Kwaya Kusar", 10.5064, 11.8442, 1), ("Mafa", 11.9236, 13.6003, 2),
        ("Magumeri", 12.1144, 12.8261, 1), ("Maiduguri", 11.8333, 13.1500, 2),
        ("Marte", 12.3653, 13.8294, 2), ("Mobbar", 13.2667, 12.7833, 2),
        ("Monguno", 12.6706, 13.6122, 2), ("Ngala", 12.3406, 14.1867, 2),
        ("Nganzai", 12.5000, 13.2000, 1), ("Shani", 10.2181, 12.0606, 2),
    ],
    "Cross River": [("Calabar Municipal", 4.9757, 8.3417, 2), ("Ogoja", 6.6584, 8.7992, 2)],
    "Delta": [
        ("Oshimili South", 6.1980, 6.7319, 2), ("Patani", 5.2289, 6.1914, 2),
        ("Bomadi", 5.1614, 5.9253, 2), ("Ughelli South", 5.4500, 5.9000, 2),
    ],
    "Ebonyi": [("Abakaliki", 6.3249, 8.1137, 1), ("Afikpo North", 5.8926, 7.9353, 2)],
    "Edo": [("Oredo", 6.3350, 5.6037, 1), ("Etsako Central", 7.0500, 6.4500, 2)],
    "Ekiti": [("Ado-Ekiti", 7.6211, 5.2214, 1)],
    "Enugu": [("Enugu North", 6.4584, 7.5464, 1), ("Uzo-Uwani", 6.7500, 7.1333, 2)],
    "FCT": [("Abuja Municipal", 9.0765, 7.3986, 1), ("Gwagwalada", 8.9433, 7.0819, 2)],
    "Gombe": [("Gombe", 10.2897, 11.1673, 1), ("Nafada", 11.0956, 11.3326, 2)],
    "Imo": [("Owerri Municipal", 5.4836, 7.0333, 1), ("Oguta", 5.7104, 6.8094, 2)],
    "Jigawa": [
        ("Dutse", 11.7562, 9.3389, 1), ("Hadejia", 12.4506, 10.0404, 2),
        ("Ringim", 12.1514, 9.1622, 2), ("Auyo", 12.3333, 9.9333, 2),
    ],
    "Kaduna": [("Kaduna North", 10.5105, 7.4165, 1), ("Zaria", 11.0855, 7.7199, 1)],
    "Kano": [
        ("Kano Municipal", 12.0022, 8.5920, 1), ("Warawa", 11.8667, 8.7000, 2),
        ("Wudil", 11.8094, 8.8442, 2), ("Kura", 11.7723, 8.4263, 1),
    ],
    "Katsina": [
        ("Katsina", 12.9908, 7.6018, 1), ("Jibia", 13.0938, 7.2262, 2),
        ("Funtua", 11.5233, 7.3081, 1), ("Malumfashi", 11.7894, 7.6206, 1),
        ("Bakori", 11.5567, 7.4256, 1), ("Kafur", 11.6583, 7.6944, 1),
    ],
    "Kebbi": [
        ("Birnin Kebbi", 12.4539, 4.1975, 2), ("Argungu", 12.7448, 4.5251, 2),
        ("Bagudo", 11.4035, 4.2257, 2), ("Jega", 12.2233, 4.3797, 2),
    ],
    "Kogi": [
        ("Lokoja", 7.8023, 6.7333, 2), ("Ibaji", 6.8667, 6.8000, 2),
        ("Koton Karfe", 8.0914, 6.7978, 2), ("Idah", 7.1136, 6.7386, 2),
    ],
    "Kwara": [("Ilorin West", 8.4966, 4.5421, 1), ("Edu", 9.1000, 5.2000, 2)],
    "Lagos": [("Ikeja", 6.6018, 3.3515, 1), ("Ikorodu", 6.6194, 3.5105, 2), ("Eti-Osa", 6.4589, 3.6015, 2)],
    "Nasarawa": [("Lafia", 8.4939, 8.5150, 1), ("Nasarawa", 8.5389, 7.7083, 2)],
    "Niger": [
        ("Chanchaga", 9.6139, 6.5569, 1), ("Mokwa", 9.2948, 5.0541, 2),
        ("Lapai", 9.0444, 6.5709, 2), ("Lavun", 9.2000, 5.6000, 2),
    ],
    "Ogun": [("Abeokuta South", 7.1475, 3.3619, 1), ("Ogun Waterside", 6.4833, 4.3833, 2)],
    "Ondo": [("Akure South", 7.2571, 5.2058, 1), ("Ilaje", 6.2500, 4.7500, 2)],
    "Osun": [("Osogbo", 7.7827, 4.5418, 1)],
    "Oyo": [("Ibadan North", 7.3775, 3.9470, 2)],
    "Plateau": [("Jos North", 9.8965, 8.8583, 1), ("Shendam", 8.8781, 9.5347, 2)],
    "Rivers": [
        ("Port Harcourt", 4.8156, 7.0498, 1), ("Ahoada West", 5.0833, 6.4667, 2),
        ("Ogba/Egbema/Ndoni", 5.3333, 6.6500, 2),
    ],
    "Sokoto": [
        ("Sokoto North", 13.0059, 5.2476, 1), ("Dange/Shuni", 12.8531, 5.3457, 1),
        ("Tureta", 12.5939, 5.5425, 1), ("Goronyo", 13.4423, 5.6723, 2),
    ],
    "Taraba": [
        ("Jalingo", 8.8937, 11.3596, 1), ("Ibi", 8.1812, 9.7443, 2),
        ("Lau", 9.2083, 11.2750, 2),
    ],
    "Yobe": [
        ("Damaturu", 11.7470, 11.9608, 1), ("Bade", 12.8667, 10.9667, 2),
        ("Bursari", 12.4833, 11.5000, 2), ("Fika", 11.2811, 11.3078, 1),
        ("Fune", 11.8833, 11.5000, 1), ("Geidam", 12.8944, 11.9264, 2),
        ("Gujba", 11.4997, 11.9339, 1), ("Gulani", 10.8000, 11.7000, 2),
        ("Jakusko", 12.3667, 10.7667, 2), ("Karasuwa", 13.0000, 10.8500, 1),
        ("Machina", 13.1364, 10.0492, 1), ("Nangere", 11.8500, 11.0667, 1),
        ("Nguru", 12.8792, 10.4525, 2), ("Potiskum", 11.7139, 11.0811, 1),
        ("Tarmuwa", 12.1167, 11.7500, 1), ("Yunusari", 13.1500, 11.5500, 1),
        ("Yusufari", 13.0667, 11.1667, 1),
    ],
    "Zamfara": [("Gusau", 12.1628, 6.6614, 1), ("Maradun", 12.5670, 6.2441, 2)],
}

LGA_COORDS = {
    (state, lga): (lat, lon, tier)
    for state, items in STATE_LGAS.items()
    for lga, lat, lon, tier in items
}

SEED_FLOOD_EVENTS = [
    ("Niger", "Mokwa", "2025-05-29", 3018),
    ("Niger", "Lapai", "2025-05-29", 1250),
    ("Sokoto", "Dange/Shuni", "2025-07-23", 680),
    ("Sokoto", "Tureta", "2025-07-23", 471),
    ("Borno", "Maiduguri", "2024-09-10", 215000),
    ("Borno", "Konduga", "2024-09-10", 112000),
    ("Borno", "Jere", "2024-09-10", 87176),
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
]


def resolve_lga_coordinates(state: str, lga: str) -> tuple[float, float, int]:
    key = (state.strip(), lga.strip())
    if key in LGA_COORDS:
        return LGA_COORDS[key]

    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": f"{lga}, {state}, Nigeria", "count": 1, "format": "json"}
    resp = requests.get(url, params=params, timeout=10)
    results = resp.json().get("results", [])
    if results:
        return float(results[0]["latitude"]), float(results[0]["longitude"]), 1
    raise ValueError(f"Could not resolve coordinates for {lga}, {state}")


def load_historical_events(csv_path: str | None = None) -> pd.DataFrame:
    seed_df = pd.DataFrame(
        SEED_FLOOD_EVENTS, columns=["state", "lga", "event_date", "affected_pop"]
    )
    candidates = [csv_path, "data/nema_hdx_lga_events.csv", "nema_hdx_lga_events.csv"]
    resolved_csv = next((p for p in candidates if p and Path(p).exists()), None)

    if resolved_csv:
        hdx_df = pd.read_csv(resolved_csv)
        hdx_df["event_date"] = pd.to_datetime(hdx_df["event_date"]).dt.strftime("%Y-%m-%d")
        pos_df = pd.concat([hdx_df, seed_df], ignore_index=True).drop_duplicates(
            subset=["state", "lga", "event_date"]
        )
    else:
        pos_df = seed_df

    pos_df["flood_occurred"] = 1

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

    full_df = pd.concat([pos_df, pd.DataFrame(neg_records)], ignore_index=True).drop_duplicates(
        subset=["state", "lga", "event_date"]
    )
    return full_df


def fetch_7day_historical_features(lat: float, lon: float, target_date: str, risk_tier: int) -> dict:
    end_dt = datetime.strptime(target_date, "%Y-%m-%d").date()
    start_dt = end_dt - timedelta(days=6)

    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start_dt.isoformat(),
            "end_date": end_dt.isoformat(),
            "daily": "precipitation_sum,et0_fao_evapotranspiration,temperature_2m_max",
            "hourly": "soil_moisture_0_to_7cm",
            "timezone": "Africa/Lagos",
        },
        timeout=15,
    )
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
    lat, lon, risk_tier = resolve_lga_coordinates(state, lga)
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "past_days": 6,
            "forecast_days": 7,
            "daily": "precipitation_sum,et0_fao_evapotranspiration,temperature_2m_max",
            "hourly": "soil_moisture_0_to_1cm",
            "timezone": "Africa/Lagos",
        },
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()

    daily = payload["daily"]
    dates = daily["time"]
    precip = np.array(daily["precipitation_sum"], dtype=float)
    et0 = np.array(daily["et0_fao_evapotranspiration"], dtype=float)
    tmax = np.array(daily["temperature_2m_max"], dtype=float)

    hourly_soil = np.array(payload["hourly"]["soil_moisture_0_to_1cm"], dtype=float)
    total_days = len(dates)
    reshaped = hourly_soil[: total_days * 24].reshape(total_days, 24)
    daily_soil = np.where(np.all(np.isnan(reshaped), axis=1), 0.16, np.nanmean(reshaped, axis=1))

    rows = []
    for day_idx in range(total_days - 7, total_days):
        win_start = max(0, day_idx - 6)
        p_win = precip[win_start : day_idx + 1]
        e_win = et0[win_start : day_idx + 1]
        s_win = daily_soil[win_start : day_idx + 1]
        month = datetime.strptime(dates[day_idx], "%Y-%m-%d").month

        rows.append({
            "date": dates[day_idx],
            "rain_1d": float(np.nan_to_num(precip[day_idx], nan=0.0)),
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
    sleep_sec: float = 0.2,
) -> pd.DataFrame:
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
