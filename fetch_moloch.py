import json
import math
import os
from datetime import datetime, timezone
import requests
import xarray as xr
import numpy as np

SPOTS = {
    "capo_feto": {"name": "Capo Feto", "lat": 37.674, "lon": 12.517},
    "petrosino": {"name": "Petrosino", "lat": 37.705, "lon": 12.463},
    "puzziteddu": {"name": "Puzziteddu", "lat": 37.614, "lon": 12.599},
    "stagnone": {"name": "Stagnone", "lat": 37.868, "lon": 12.473},
}

METEOHUB_BASE = "https://meteohub.mistralportal.it/api/datasets"
OUTPUT_FILE = "moloch_data.json"
GRIB_FILE = "moloch_latest.grib2"


def uv_to_speed_dir_knots(u: float, v: float):
    speed_ms = math.hypot(u, v)
    speed_kt = round(speed_ms * 1.94384, 1)
    direction = (math.degrees(math.atan2(-u, -v)) + 360) % 360
    return speed_kt, round(direction)


def download_latest_moloch_grib(target_path: str) -> bool:
    custom_url = os.getenv("METEOHUB_URL")
    token = os.getenv("METEOHUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    if not custom_url:
        print("Cerco il dataset MOLOCH su MeteoHub...")
        r = requests.get(f"{METEOHUB_BASE}?q=moloch", headers=headers, timeout=30)
        r.raise_for_status()
        datasets = r.json()
        if not datasets:
            print("Nessun dataset MOLOCH trovato.")
            return False
        custom_url = datasets[0].get("latest_file_url") or datasets[0].get("url")
        if not custom_url:
            print("URL del file GRIB2 non trovato automaticamente. Imposta METEOHUB_URL.")
            return False

    print(f"Scarico GRIB2 da: {custom_url}")
    with requests.get(custom_url, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(target_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
    return True


def extract_spots_from_grib(grib_path: str):
    ds = xr.open_dataset(
        grib_path,
        engine="cfgrib",
        backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 10}},
    )

    u_var = "u10" if "u10" in ds else "u"
    v_var = "v10" if "v10" in ds else "v"

    lat_vals = np.asarray(ds["latitude"].values, dtype=float)
    lon_vals = np.asarray(ds["longitude"].values, dtype=float)

    # Normalizza longitudini 0..360 in -180..180 se necessario
    lon_norm = np.where(lon_vals > 180.0, lon_vals - 360.0, lon_vals)

    if lat_vals.ndim == 1 and lon_vals.ndim == 1:
        lon_grid, lat_grid = np.meshgrid(lon_norm, lat_vals)
    else:
        lat_grid, lon_grid = lat_vals, lon_norm

    dim_y, dim_x = ds[u_var].dims[-2], ds[u_var].dims[-1]

    result = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": "CNR-ISAC MOLOCH (MeteoHub GRIB2)",
        "spots": {},
    }

    for spot_id, info in SPOTS.items():
        dist2 = (lat_grid - info["lat"]) ** 2 + (lon_grid - info["lon"]) ** 2
        iy, ix = np.unravel_index(np.argmin(dist2), dist2.shape)

        point = ds.isel({dim_y: int(iy), dim_x: int(ix)})

        if "valid_time" in point:
            times = np.atleast_1d(point["valid_time"].values)
        elif "step" in point:
            times = np.atleast_1d(point["step"].values)
        else:
            times = np.array([datetime.now(timezone.utc).isoformat()])

        u_vals = np.atleast_1d(point[u_var].values)
        v_vals = np.atleast_1d(point[v_var].values)

        series = []
        for i in range(min(len(u_vals), len(v_vals))):
            u_val = float(u_vals[i])
            v_val = float(v_vals[i])
            if math.isnan(u_val) or math.isnan(v_val):
                continue
            spd_kt, deg = uv_to_speed_dir_knots(u_val, v_val)
            ts = str(times[min(i, len(times) - 1)])[:16]
            series.append({"time": ts, "speed_kt": spd_kt, "dir_deg": deg})

        result["spots"][spot_id] = {
            "name": info["name"],
            "lat": info["lat"],
            "lon": info["lon"],
            "data": series,
        }

    return result




def main():
    if not os.path.exists(GRIB_FILE):
        ok = download_latest_moloch_grib(GRIB_FILE)
        if not ok:
            print("Download non riuscito. Nessun aggiornamento effettuato.")
            return

    data = extract_spots_from_grib(GRIB_FILE)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Salvato {OUTPUT_FILE} con successo!")


if __name__ == "__main__":
    main()
