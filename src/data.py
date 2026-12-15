"""Load and clean the Olist geolocation data (or a synthetic stand-in)."""

import numpy as np
import pandas as pd

EARTH_KM = 6371.0
# Generous bounding box around Brazil; the raw Olist file has points in Europe, Asia and the ocean.
LAT_RANGE, LNG_RANGE = (-34.0, 5.5), (-74.0, -34.5)

REGION = {  # IBGE macro-regions, a coarse "ground truth" for external validation
    "AC": "Norte", "AP": "Norte", "AM": "Norte", "PA": "Norte", "RO": "Norte", "RR": "Norte", "TO": "Norte",
    "AL": "Nordeste", "BA": "Nordeste", "CE": "Nordeste", "MA": "Nordeste", "PB": "Nordeste",
    "PE": "Nordeste", "PI": "Nordeste", "RN": "Nordeste", "SE": "Nordeste",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
    "ES": "Sudeste", "MG": "Sudeste", "RJ": "Sudeste", "SP": "Sudeste",
    "PR": "Sul", "RS": "Sul", "SC": "Sul",
}

# State capitals (approx. lat, lng) and a rough share of Olist rows, for the synthetic data only.
CAPITALS = {
    "SP": (-23.55, -46.63, 40), "RJ": (-22.91, -43.17, 12), "MG": (-19.92, -43.94, 12),
    "RS": (-30.03, -51.23, 6), "PR": (-25.43, -49.27, 6), "SC": (-27.60, -48.55, 4),
    "BA": (-12.97, -38.50, 4), "GO": (-16.68, -49.25, 2), "ES": (-20.32, -40.34, 2),
    "PE": (-8.05, -34.90, 2), "DF": (-15.79, -47.88, 2), "CE": (-3.73, -38.52, 1.5),
    "MT": (-15.60, -56.10, 1), "MS": (-20.44, -54.65, 1), "PA": (-1.46, -48.49, 1),
    "MA": (-2.53, -44.30, 0.6), "PB": (-7.12, -34.86, 0.6), "RN": (-5.79, -35.21, 0.5),
    "AL": (-9.67, -35.74, 0.4), "PI": (-5.09, -42.80, 0.4), "SE": (-10.91, -37.07, 0.4),
    "TO": (-10.18, -48.33, 0.3), "RO": (-8.76, -63.90, 0.3), "AM": (-3.12, -60.02, 0.3),
    "AC": (-9.97, -67.81, 0.1), "AP": (0.03, -51.07, 0.1), "RR": (2.82, -60.67, 0.1),
}


def synthetic(n=60_000, seed=0):
    """Olist-shaped fake data: clusters around state capitals, plus junk the cleaner must remove."""
    rng = np.random.default_rng(seed)
    states = list(CAPITALS)
    w = np.array([CAPITALS[s][2] for s in states], float)
    pick = rng.choice(len(states), size=n, p=w / w.sum())
    lat = np.array([CAPITALS[states[i]][0] for i in pick]) + rng.normal(0, 1.0, n)
    lng = np.array([CAPITALS[states[i]][1] for i in pick]) + rng.normal(0, 1.2, n)
    df = pd.DataFrame({"geolocation_zip_code_prefix": rng.integers(1000, 99999, n),
                       "geolocation_lat": lat, "geolocation_lng": lng,
                       "geolocation_city": "synthetic", "geolocation_state": [states[i] for i in pick]})
    junk = pd.DataFrame({"geolocation_zip_code_prefix": 0, "geolocation_lat": rng.uniform(30, 50, 40),
                         "geolocation_lng": rng.uniform(-10, 30, 40), "geolocation_city": "junk",
                         "geolocation_state": "SP"})
    return pd.concat([df, df.sample(n // 5, random_state=seed), junk], ignore_index=True)  # + duplicates


def load(path=None, n_sample=20_000, seed=0):
    """Return (clean sampled frame, cleaning stats). Adds x_km / y_km (equirectangular projection)."""
    raw = synthetic(seed=seed) if path is None else pd.read_csv(path, dtype={"geolocation_zip_code_prefix": str})
    stats = {"rows_raw": len(raw)}
    df = raw.dropna(subset=["geolocation_lat", "geolocation_lng"])
    inside = df.geolocation_lat.between(*LAT_RANGE) & df.geolocation_lng.between(*LNG_RANGE)
    stats["rows_outside_brazil"] = int((~inside).sum())
    df = df[inside]
    # The same coordinate is repeated many times; duplicates only re-weight dense cities.
    df = df.drop_duplicates(subset=["geolocation_lat", "geolocation_lng"])
    stats["rows_unique"] = len(df)
    if n_sample and len(df) > n_sample:
        df = df.sample(n_sample, random_state=seed)
    df = df.reset_index(drop=True).copy()
    lat0 = np.radians(df.geolocation_lat.mean())
    df["x_km"] = EARTH_KM * np.radians(df.geolocation_lng) * np.cos(lat0)
    df["y_km"] = EARTH_KM * np.radians(df.geolocation_lat)
    df["region"] = df.geolocation_state.map(REGION)
    stats["rows_used"] = len(df)
    return df, stats
