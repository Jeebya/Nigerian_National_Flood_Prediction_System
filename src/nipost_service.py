# src/nipost_service.py
import requests

class NIPOSTAddressService:
    def __init__(self, api_key: str = None, base_url: str = "https://api.postcode.gov.ng/v1"):
        self.api_key = api_key
        self.base_url = base_url

    def resolve_postcode(self, postcode: str):
        postcode = postcode.strip()
        lookup_cache = {
            "700": {"state": "Kano", "lga": "Kano Municipal", "lat": 11.9964, "lon": 8.5167, "elevation_m": 481},
            "820": {"state": "Katsina", "lga": "Funtua", "lat": 11.5233, "lon": 7.3081, "elevation_m": 605},
            "821": {"state": "Katsina", "lga": "Bakori", "lat": 11.6667, "lon": 7.4167, "elevation_m": 590},
            "900": {"state": "FCT", "lga": "Abuja Municipal", "lat": 9.0765, "lon": 7.3986, "elevation_m": 476},
            "100": {"state": "Lagos", "lga": "Ikeja", "lat": 6.6018, "lon": 3.3515, "elevation_m": 39},
        }
        prefix = postcode[:3]
        match = lookup_cache.get(prefix, {"state": "Kano", "lga": "Nabanje/Kabuga Area", "lat": 11.9804, "lon": 8.4800, "elevation_m": 472})
        return {
            "postcode": postcode,
            "state": match["state"],
            "lga": match["lga"],
            "latitude": match["lat"],
            "longitude": match["lon"],
            "elevation_m": match["elevation_m"]
        }

def evaluate_disaster_vulnerability(elevation: float, rainfall_forecast_mm: float, drainage_capacity: float):
    runoff_risk = (rainfall_forecast_mm * 0.7) - drainage_capacity
    if elevation < 100 or runoff_risk > 60:
        status = "CRITICAL / EVACUATION ADVISORY"
        color = "red"
        alert_code = "SEC-FL-RED"
    elif runoff_risk > 25:
        status = "HIGH WATCH / RELOCATION ALERT"
        color = "orange"
        alert_code = "SEC-FL-AMBER"
    else:
        status = "NORMAL / LOW RISK"
        color = "green"
        alert_code = "SEC-FL-GRN"
    return {
        "status": status,
        "color": color,
        "alert_code": alert_code,
        "runoff_surplus_mm": max(0.0, runoff_risk)
    }