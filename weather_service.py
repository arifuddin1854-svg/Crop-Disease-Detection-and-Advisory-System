"""
Weather-aware disease spread risk and spray timing advisory service.

Uses the free, no-API-key Open-Meteo Geocoding & Forecast APIs with
short timeouts and graceful offline fallback so diagnosis never blocks.
"""

from typing import Any, Dict, Optional

import requests

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def geocode_city(city_name: str, timeout: float = 4.0) -> Optional[Dict[str, Any]]:
    """Resolve a city/town name to latitude, longitude, and display label."""
    query = (city_name or "").strip()
    if not query:
        return None
    try:
        resp = requests.get(
            GEOCODE_URL,
            params={"name": query, "count": 1, "language": "en", "format": "json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if not results:
            return None
        top = results[0]
        parts = [top.get("name"), top.get("admin1"), top.get("country")]
        label = ", ".join([p for p in parts if p])
        return {
            "lat": float(top["latitude"]),
            "lon": float(top["longitude"]),
            "location_label": label or query,
        }
    except Exception:
        return None


def fetch_weather_advisory(
    city_name: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    is_healthy: bool = False,
    disease_name: str = "",
    timeout: float = 4.5,
) -> Optional[Dict[str, Any]]:
    """
    Fetch current conditions and next-24h rain/humidity risk from Open-Meteo
    and return practical spray timing and disease spread guidance.
    """
    location_label = "Your Field Location"
    if lat is None or lon is None:
        geo = geocode_city(city_name or "", timeout=timeout)
        if not geo:
            return None
        lat = geo["lat"]
        lon = geo["lon"]
        location_label = geo["location_label"]
    elif city_name:
        location_label = city_name.strip()

    try:
        resp = requests.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,precipitation",
                "hourly": "precipitation_probability,relative_humidity_2m",
                "forecast_days": 2,
                "timezone": "auto",
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return None

    current = data.get("current") or {}
    hourly = data.get("hourly") or {}
    temp_c = current.get("temperature_2m")
    humidity = current.get("relative_humidity_2m")
    precip_now = current.get("precipitation", 0.0)

    rain_probs = [p for p in (hourly.get("precipitation_probability") or [])[:24] if p is not None]
    max_rain_24h = max(rain_probs) if rain_probs else 0

    humid_hours = [h for h in (hourly.get("relative_humidity_2m") or [])[:24] if h is not None]
    avg_humidity_24h = round(sum(humid_hours) / len(humid_hours), 0) if humid_hours else (humidity or 0)

    # Evaluate fungal/oomycete spread risk & spray window
    lower_dis = disease_name.lower()
    is_mildew_or_mite = "powdery_mildew" in lower_dis or "mite" in lower_dis

    if max_rain_24h >= 60 or (precip_now and float(precip_now) > 0.2):
        spray_advice = (
            f"Rain expected (up to {max_rain_24h}% chance in the next 24h). "
            "Hold foliar spraying until dry weather returns so rain does not wash treatment off leaves."
        )
        spray_level = "warning"
    elif max_rain_24h >= 35:
        spray_advice = (
            f"Moderate rain risk ({max_rain_24h}% in 24h). If spraying is urgent, apply early morning "
            "and allow at least 4-6 dry hours before showers."
        )
        spray_level = "info"
    else:
        spray_advice = (
            "Dry spray window ahead (low 24h rain probability). Best applied in calm early morning "
            "or late afternoon hours."
        )
        spray_level = "success"

    if is_healthy:
        spread_risk = "Low (Keep monitoring)"
        spread_note = "Maintain morning root-level watering and routine scouting."
    elif is_mildew_or_mite:
        if (temp_c is not None and float(temp_c) >= 24) and (humidity is not None and float(humidity) < 60):
            spread_risk = "High (Warm & Dry conditions favor mites/mildew)"
            spread_note = "Ensure steady root moisture and inspect leaf undersides closely."
        else:
            spread_risk = "Moderate"
            spread_note = "Monitor foliage every 2-3 days for new spots or webbing."
    else:
        if avg_humidity_24h >= 80 or max_rain_24h >= 50:
            spread_risk = "High (Humid / Wet foliage risk)"
            spread_note = (
                "High humidity (>80%) or rain accelerates fungal and bacterial leaf disease spread. "
                "Avoid overhead watering and remove infected lower leaves promptly."
            )
        elif avg_humidity_24h >= 65:
            spread_risk = "Moderate"
            spread_note = "Keep canopy airflow open and water early in the morning only."
        else:
            spread_risk = "Low to Moderate"
            spread_note = "Drier air slows spore germination; continue preventive sanitation."

    return {
        "location_label": location_label,
        "temp_c": temp_c,
        "humidity": humidity,
        "max_rain_24h": int(max_rain_24h),
        "avg_humidity_24h": int(avg_humidity_24h),
        "spread_risk": spread_risk,
        "spread_note": spread_note,
        "spray_advice": spray_advice,
        "spray_level": spray_level,
    }
