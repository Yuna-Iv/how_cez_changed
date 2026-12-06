"""
Завантажує знімки Landsat для Main.ipynb з Microsoft Planetary Computer (USGS Collection 2 Level-2, без реєстрації).

Для кожного вікна дат бере найменш хмарну дату з повним покриттям території. Вікна, для яких знімок уже є
в data/chornobyl/, пропускає, тож скрипт можна перезапускати і докачувати.
Вихід (data/chornobyl/): YYYY-MM-DD.png (природні кольори), ndvi/, qa/ (0 чисто, 1 хмара, 2 тінь, 3 сніг),
summary.csv, rejected.csv, metadata.json.

Запуск: pip install -r requirements-data.txt && python prepare_chornobyl_data.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
from PIL import Image
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_points
from rasterio.warp import transform_bounds

OUT = Path("data/chornobyl")
BBOX = (29.60, 50.90, 30.70, 51.62)
PLANT_LONLAT = (30.099, 51.389)
PIXEL_M = 60
MAX_CLOUD = 40
MAX_NODATA = 0.02
MAX_BAD = 0.40
MAX_TRIES = 6

WINDOWS = [
    ("1985-05-20", "1985-09-10"), ("1986-05-20", "1986-09-10"), ("1987-05-20", "1987-09-10"),
    ("1989-05-20", "1989-09-10"), ("1992-05-20", "1992-09-10"), ("1995-05-20", "1995-09-10"),
    ("1998-05-20", "1998-09-10"), ("2001-01-01", "2001-03-05"), ("2003-05-20", "2003-09-10"),
    ("2006-05-20", "2006-09-10"), ("2009-05-20", "2009-09-10"), ("2010-10-01", "2010-11-15"),
    ("2013-05-20", "2013-09-10"), ("2016-04-01", "2016-04-30"), ("2018-05-20", "2018-09-10"),
    ("2021-05-20", "2021-09-10"), ("2023-05-20", "2023-09-10"), ("2025-05-20", "2025-09-10"),
]

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
EPSG = 32636
SENSOR = {"landsat-4": "TM", "landsat-5": "TM", "landsat-7": "ETM+", "landsat-8": "OLI", "landsat-9": "OLI"}
FIELDS = ["date", "sensor", "season", "scenes", "nodata_share", "cloud_share", "shadow_share", "snow_share"]

_b = transform_bounds("EPSG:4326", f"EPSG:{EPSG}", *BBOX)
MINX, MAXY = np.floor(_b[0] / PIXEL_M) * PIXEL_M, np.ceil(_b[3] / PIXEL_M) * PIXEL_M
WIDTH, HEIGHT = int((_b[2] - MINX) // PIXEL_M), int((MAXY - _b[1]) // PIXEL_M)
TRANSFORM = from_origin(MINX, MAXY, PIXEL_M, PIXEL_M)


def season_of(month):
    if month in (5, 6, 7, 8, 9):
        return "summer"
    if month in (3, 4):
        return "spring"
    if month in (10, 11):
        return "autumn"
    return "winter"


def read_band(urls, resampling, src_nodata):
    """Один канал з усіх сцен дати на спільну сітку, сусідні сцени склеюються."""
    out = np.zeros((HEIGHT, WIDTH), np.uint16)
    for url in urls:
        with rasterio.open(url) as src, WarpedVRT(src, crs=f"EPSG:{EPSG}", transform=TRANSFORM, width=WIDTH,
                                                  height=HEIGHT, resampling=resampling,
                                                  src_nodata=src_nodata, nodata=0) as vrt:
            arr = vrt.read(1)
        gap = out == 0
        out[gap] = arr[gap]
    return out


def reflectance(dn):
    refl = dn.astype(np.float32) * 0.0000275 - 0.2
    refl[dn == 0] = np.nan
    return refl


def qa_classes(qa):
    out = np.zeros(qa.shape, np.uint8)
    out[(qa & (1 << 5)) > 0] = 3
    out[(qa & (1 << 4)) > 0] = 2
    out[(qa & ((1 << 1) | (1 << 3))) > 0] = 1
    return out


def candidates(client, start, end):
    """Дати у вікні, від найменш хмарної. Landsat 7 після 31.05.2003 не беремо (смуги без даних)."""
    by_date = defaultdict(list)
    for it in client.search(collections=["landsat-c2-l2"], bbox=BBOX, datetime=f"{start}/{end}").items():
        p = it.properties
        d = it.datetime.date().isoformat()
        if p.get("platform") not in SENSOR or p.get("eo:cloud_cover", 100) > MAX_CLOUD:
            continue
        if p["platform"] == "landsat-7" and d >= "2003-05-31":
            continue
        by_date[d].append(it)
    return sorted(by_date.items(), key=lambda kv: np.mean([i.properties["eo:cloud_cover"] for i in kv[1]]))


def process(d, items):
    """Знімок однієї дати -> PNG. Повертає рядок summary або причину відмови (str)."""
    items = [planetary_computer.sign(i) for i in items]
    bands = {c: read_band([i.assets[c].href for i in items], Resampling.average, 0)
             for c in ("red", "green", "blue", "nir08")}
    qa = read_band([i.assets["qa_pixel"].href for i in items], Resampling.nearest, 1)
    nodata = (bands["red"] == 0) | (bands["green"] == 0) | (bands["blue"] == 0)
    if nodata.mean() > MAX_NODATA:
        return f"без даних {nodata.mean():.0%} території"
    cls = qa_classes(qa)
    land = (~nodata).sum()
    sh = {name: float(((cls == code) & ~nodata).sum() / land) for name, code in (("cloud", 1), ("shadow", 2), ("snow", 3))}
    if sum(sh.values()) > MAX_BAD:
        return f"хмари/тіні/сніг {sum(sh.values()):.0%} території"

    rgb = np.dstack([np.clip(reflectance(bands[c]) / 0.25, 0, 1) ** 0.6 for c in ("red", "green", "blue")])
    rgb = np.nan_to_num(rgb * 255).astype(np.uint8)
    rgb[nodata] = 0
    red, nir = reflectance(bands["red"]), reflectance(bands["nir08"])
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
    Image.fromarray(rgb).save(OUT / f"{d}.png")
    Image.fromarray(np.nan_to_num(np.clip((ndvi + 1) * 127.5, 0, 255)).astype(np.uint8)).save(OUT / "ndvi" / f"{d}.png")
    Image.fromarray(cls).save(OUT / "qa" / f"{d}.png")
    return {"date": d, "sensor": SENSOR[items[0].properties["platform"]], "season": season_of(int(d[5:7])),
            "scenes": " ".join(i.id for i in items), "nodata_share": round(float(nodata.mean()), 4),
            "cloud_share": round(sh["cloud"], 4), "shadow_share": round(sh["shadow"], 4), "snow_share": round(sh["snow"], 4)}


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    (OUT / "ndvi").mkdir(parents=True, exist_ok=True)
    (OUT / "qa").mkdir(exist_ok=True)
    have = sorted(p.stem for p in OUT.glob("????-??-??.png"))
    rows = {r["date"]: r for r in read_csv(OUT / "summary.csv")}
    rejected = read_csv(OUT / "rejected.csv")
    client = Client.open(STAC_URL)

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2"):
        for start, end in WINDOWS:
            if any(start <= d <= end for d in have):
                print(f"[{start} .. {end}] уже є, пропускаю")
                continue
            print(f"[{start} .. {end}]")
            found = candidates(client, start, end)
            if not found:
                print("  сцен немає")
                rejected.append({"date": f"{start}..{end}", "reason": f"немає сцен з хмарністю <= {MAX_CLOUD}%"})
                continue
            for d, items in found[:MAX_TRIES]:
                try:
                    res = process(d, items)
                except Exception as e:
                    res = f"помилка читання: {e}"
                if isinstance(res, dict):
                    rows[d] = res
                    print(f"  {d}: збережено ({res['sensor']})")
                    break
                print(f"  {d}: {res}")
                rejected.append({"date": d, "reason": res})

    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows[d] for d in sorted(rows))
    with open(OUT / "rejected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "reason"])
        w.writeheader()
        w.writerows(rejected)
    xs, ys = warp_points("EPSG:4326", f"EPSG:{EPSG}", [PLANT_LONLAT[0]], [PLANT_LONLAT[1]])
    (OUT / "metadata.json").write_text(json.dumps({
        "source": "USGS Landsat Collection 2 Level-2 через Microsoft Planetary Computer (колекція landsat-c2-l2)",
        "bbox_lonlat": BBOX, "crs": f"EPSG:{EPSG}", "pixel_m": PIXEL_M, "width": WIDTH, "height": HEIGHT,
        "plant_px": [float((xs[0] - MINX) / PIXEL_M), float((MAXY - ys[0]) / PIXEL_M)],
        "rgb": "clip(reflectance / 0.25, 0, 1) ** 0.6 * 255, однаково для всіх дат",
        "ndvi": "(NIR - red) / (NIR + red), PNG = (NDVI + 1) * 127.5",
        "qa": "0 чисто, 1 хмара, 2 тінь, 3 сніг",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Готово: {len(rows)} дат у {OUT}")


if __name__ == "__main__":
    main()
