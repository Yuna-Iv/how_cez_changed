"""
Готує знімки Landsat для Main.ipynb.

Вхід: сцени Landsat Collection 2 Level-2 з USGS EarthExplorer (*_SR_B*.TIF і *_QA_PIXEL.TIF) у папці landsat_raw/.
Вихід (data/chornobyl/): YYYY-MM-DD.png (природні кольори), ndvi/, qa/ (0 чисто, 1 хмара, 2 тінь, 3 сніг),
summary.csv, rejected.csv, metadata.json.

Запуск: pip install rasterio numpy pillow && python prepare_chornobyl_data.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_points
from rasterio.warp import transform_bounds

RAW = Path("landsat_raw")
OUT = Path("data/chornobyl")
BBOX = (29.60, 50.90, 30.70, 51.62)
PLANT_LONLAT = (30.099, 51.389)
PIXEL_M = 60
MAX_NODATA = 0.02
MAX_BAD = 0.40

EPSG = 32636
SENSOR = {"LT04": "TM", "LT05": "TM", "LE07": "ETM+", "LC08": "OLI", "LC09": "OLI"}
BANDS = {
    "TM": {"blue": "B1", "green": "B2", "red": "B3", "nir": "B4"},
    "ETM+": {"blue": "B1", "green": "B2", "red": "B3", "nir": "B4"},
    "OLI": {"blue": "B2", "green": "B3", "red": "B4", "nir": "B5"},
}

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


def find_scenes():
    """Сцени з RAW, згруповані за датою: {дата: [(префікс файлу, сенсор, розширення), ...]}."""
    by_date = defaultdict(list)
    for qa in sorted(RAW.rglob("*_QA_PIXEL.*")):
        if qa.suffix.lower() != ".tif":
            continue
        parts = qa.name.split("_")
        if len(parts) < 4 or parts[0] not in SENSOR or len(parts[3]) != 8:
            print("  пропущено (незвичне ім'я):", qa.name)
            continue
        d = f"{parts[3][:4]}-{parts[3][4:6]}-{parts[3][6:]}"
        if parts[0] == "LE07" and d >= "2003-05-31":
            continue
        prefix = str(qa)[: -len("_QA_PIXEL" + qa.suffix)]
        by_date[d].append((prefix, SENSOR[parts[0]], qa.suffix))
    return sorted(by_date.items())


def read_band(paths, resampling, src_nodata):
    """Один канал з усіх сцен дати на спільну сітку, сусідні сцени склеюються."""
    out = np.zeros((HEIGHT, WIDTH), np.uint16)
    for path in paths:
        with rasterio.open(path) as src, WarpedVRT(src, crs=f"EPSG:{EPSG}", transform=TRANSFORM, width=WIDTH,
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


def main():
    scenes = find_scenes()
    if not scenes:
        raise SystemExit(f"У {RAW.resolve()} немає сцен Landsat (*_QA_PIXEL.TIF). Див. README.md")
    (OUT / "ndvi").mkdir(parents=True, exist_ok=True)
    (OUT / "qa").mkdir(exist_ok=True)
    rows, rejected = [], []
    print(f"Знайдено {len(scenes)} дат: {', '.join(d for d, _ in scenes)}")

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for d, items in scenes:
            sensor = items[0][1]
            b = BANDS[sensor]
            print(f"[{d}] {sensor}, сцен: {len(items)}")
            try:
                bands = {c: read_band([f"{p}_SR_{b[c]}{ext}" for p, _, ext in items], Resampling.average, 0)
                         for c in ("red", "green", "blue", "nir")}
                qa = read_band([f"{p}_QA_PIXEL{ext}" for p, _, ext in items], Resampling.nearest, 1)
            except Exception as e:
                print("  помилка читання:", e)
                rejected.append({"date": d, "reason": f"помилка читання: {e}"})
                continue

            nodata = (bands["red"] == 0) | (bands["green"] == 0) | (bands["blue"] == 0)
            if nodata.mean() > MAX_NODATA:
                print(f"  без даних {nodata.mean():.0%} території, пропущено")
                rejected.append({"date": d, "reason": f"без даних {nodata.mean():.0%} території"})
                continue
            cls = qa_classes(qa)
            land = (~nodata).sum()
            sh = {name: float(((cls == code) & ~nodata).sum() / land)
                  for name, code in (("cloud", 1), ("shadow", 2), ("snow", 3))}
            if sum(sh.values()) > MAX_BAD:
                print(f"  хмари/тіні/сніг {sum(sh.values()):.0%}, пропущено")
                rejected.append({"date": d, "reason": f"хмари/тіні/сніг {sum(sh.values()):.0%} території"})
                continue

            rgb = np.dstack([np.clip(reflectance(bands[c]) / 0.25, 0, 1) ** 0.6 for c in ("red", "green", "blue")])
            rgb = np.nan_to_num(rgb * 255).astype(np.uint8)
            rgb[nodata] = 0
            red, nir = reflectance(bands["red"]), reflectance(bands["nir"])
            with np.errstate(invalid="ignore", divide="ignore"):
                ndvi = (nir - red) / (nir + red)
            ndvi8 = np.nan_to_num(np.clip((ndvi + 1) * 127.5, 0, 255)).astype(np.uint8)

            Image.fromarray(rgb).save(OUT / f"{d}.png")
            Image.fromarray(ndvi8).save(OUT / "ndvi" / f"{d}.png")
            Image.fromarray(cls).save(OUT / "qa" / f"{d}.png")
            rows.append({"date": d, "sensor": sensor, "season": season_of(int(d[5:7])),
                         "scenes": " ".join(Path(p).name for p, _, _ in items),
                         "nodata_share": round(float(nodata.mean()), 4), "cloud_share": round(sh["cloud"], 4),
                         "shadow_share": round(sh["shadow"], 4), "snow_share": round(sh["snow"], 4)})
            print(f"  збережено, хмари/тіні/сніг {sum(sh.values()):.1%}")

    fields = ["date", "sensor", "season", "scenes", "nodata_share", "cloud_share", "shadow_share", "snow_share"]
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "rejected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "reason"])
        w.writeheader()
        w.writerows(rejected)
    xs, ys = warp_points("EPSG:4326", f"EPSG:{EPSG}", [PLANT_LONLAT[0]], [PLANT_LONLAT[1]])
    (OUT / "metadata.json").write_text(json.dumps({
        "source": "USGS Landsat Collection 2 Level-2, EarthExplorer (earthexplorer.usgs.gov)",
        "bbox_lonlat": BBOX, "crs": f"EPSG:{EPSG}", "pixel_m": PIXEL_M, "width": WIDTH, "height": HEIGHT,
        "plant_px": [float((xs[0] - MINX) / PIXEL_M), float((MAXY - ys[0]) / PIXEL_M)],
        "rgb": "clip(reflectance / 0.25, 0, 1) ** 0.6 * 255, однаково для всіх дат",
        "ndvi": "(NIR - red) / (NIR + red), PNG = (NDVI + 1) * 127.5",
        "qa": "0 чисто, 1 хмара, 2 тінь, 3 сніг",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Готово: {len(rows)} дат у {OUT}, пропущено {len(rejected)}")


if __name__ == "__main__":
    main()
