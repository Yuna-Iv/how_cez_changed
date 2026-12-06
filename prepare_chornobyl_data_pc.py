"""
Дані для проєкту «Як змінилась Чорнобильська зона відчуження за 40 років»: ВАРІАНТ БЕЗ РЕЄСТРАЦІЇ.

Знімки Landsat (Collection 2 Level-2, поверхнева відбивна здатність, USGS) беруться з відкритого архіву
Microsoft Planetary Computer. Акаунт і логін не потрібні: пакет planetary-computer сам отримує безкоштовний
тимчасовий токен. Landsat 4/5 (TM) охоплює 1984–2012, Landsat 8/9 (OLI) — 2013 до сьогодні; саме тому для
1985 і 1986 років беремо Landsat (Sentinel-2 існує з 2015). Це ті самі дані, що й в USGS EarthExplorer.
Роздільна здатність 30 м; тут усереднюється до PIXEL_M. Потрібен інтернет.

Встановлення:  pip install pystac-client planetary-computer rasterio numpy pillow
Запуск:        python prepare_chornobyl_data_pc.py

Результат той самий, що й у prepare_chornobyl_data.py (ноутбук працює з обома):
  data/chornobyl/YYYY-MM-DD.png, ndvi/, qa/, worldcover.png, summary.csv, rejected.csv, metadata.json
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

# ============================ НАЛАШТУВАННЯ ============================
OUT = Path("data/chornobyl")
BBOX = (29.60, 50.90, 30.70, 51.62)   # lon_min, lat_min, lon_max, lat_max: майже вся зона відчуження
PLANT_LONLAT = (30.099, 51.389)       # ЧАЕС (lon, lat)
PIXEL_M = 60                          # розмір пікселя на виході, м (30 = повна якість, великі файли)
MAX_CLOUD = 40                        # % хмарності всієї сцени, щоб узагалі розглядати знімок
MAX_NODATA = 0.02                     # відкинути дату, якщо більше цієї частки території без даних
MAX_BAD = 0.40                        # відкинути, якщо хмар+тіней+снігу більше (суворіший відбір — у ноутбуці)
MAX_TRIES = 6                         # скільки дат у вікні пробувати, від найменш хмарної

# (мітка, початок, кінець, сезон). Для кожного вікна беремо найменш хмарну дату з повним покриттям.
# summer — для динаміки лісу, решта — для перевірки методу (сніг, весна, осінь). Вікна можна змінювати.
WINDOWS = [
    ("1985-summer", "1985-05-20", "1985-09-10", "summer"),   # рік ДО аварії (26.04.1986)
    ("1986-summer", "1986-05-20", "1986-09-10", "summer"),   # одразу ПІСЛЯ: Рудий ліс уже загинув
    ("1987-summer", "1987-05-20", "1987-09-10", "summer"),
    ("1989-summer", "1989-05-20", "1989-09-10", "summer"),
    ("1992-summer", "1992-05-20", "1992-09-10", "summer"),
    ("1995-summer", "1995-05-20", "1995-09-10", "summer"),
    ("1998-summer", "1998-05-20", "1998-09-10", "summer"),
    ("2001-winter", "2001-01-01", "2001-03-05", "winter"),
    ("2003-summer", "2003-05-20", "2003-09-10", "summer"),
    ("2006-summer", "2006-05-20", "2006-09-10", "summer"),
    ("2009-summer", "2009-05-20", "2009-09-10", "summer"),
    ("2010-autumn", "2010-10-01", "2010-11-15", "autumn"),
    ("2013-summer", "2013-05-20", "2013-09-10", "summer"),
    ("2016-spring", "2016-04-01", "2016-04-30", "spring"),
    ("2018-summer", "2018-05-20", "2018-09-10", "summer"),
    ("2021-summer", "2021-05-20", "2021-09-10", "summer"),
    ("2023-summer", "2023-05-20", "2023-09-10", "summer"),
    ("2025-summer", "2025-05-20", "2025-09-10", "summer"),
    ("2026-summer", "2026-05-20", "2026-09-10", "summer"),   # «зараз»
]
# ======================================================================

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"
EPSG = 32636                          # UTM 36N для всієї території
SENSOR = {"landsat-4": "TM", "landsat-5": "TM", "landsat-7": "ETM+", "landsat-8": "OLI", "landsat-9": "OLI"}
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF")

# Єдина сітка виходу: усі знімки накладаються піксель у піксель
_b = transform_bounds("EPSG:4326", f"EPSG:{EPSG}", *BBOX)
MINX, MAXY = np.floor(_b[0] / PIXEL_M) * PIXEL_M, np.ceil(_b[3] / PIXEL_M) * PIXEL_M
WIDTH, HEIGHT = int((_b[2] - MINX) // PIXEL_M), int((MAXY - _b[1]) // PIXEL_M)
TRANSFORM = from_origin(MINX, MAXY, PIXEL_M, PIXEL_M)
BOUNDS = (float(MINX), float(MAXY - HEIGHT * PIXEL_M), float(MINX + WIDTH * PIXEL_M), float(MAXY))


def read_band(urls, resampling, nodata):
    """Читає один канал з усіх сцен дати на єдину сітку (різні UTM-зони/рядки Landsat склеюються)."""
    out = np.zeros((HEIGHT, WIDTH), np.uint16)
    for url in urls:
        with rasterio.open(url) as src, WarpedVRT(src, crs=f"EPSG:{EPSG}", transform=TRANSFORM, width=WIDTH,
                                                  height=HEIGHT, resampling=resampling,
                                                  src_nodata=nodata, nodata=0) as vrt:
            arr = vrt.read(1)
        gap = out == 0
        out[gap] = arr[gap]
    return out


def reflectance(dn):
    """Landsat Collection 2 Level 2: ВІДБИВНА = DN * 0.0000275 - 0.2; DN = 0 — немає даних."""
    refl = dn.astype(np.float32) * 0.0000275 - 0.2
    refl[dn == 0] = np.nan
    return refl


def candidate_dates(client, start, end):
    """Сцени вікна, згруповані за датою зйомки; від найменш хмарної дати. Landsat 7 після 2003 не беремо (смуги)."""
    search = client.search(collections=[COLLECTION], bbox=BBOX, datetime=f"{start}/{end}", max_items=300)
    by_date = defaultdict(list)
    for it in search.items():
        p = it.properties
        if p.get("platform") not in SENSOR:
            continue
        if p["platform"] == "landsat-7" and it.datetime.date().isoformat() >= "2003-05-31":
            continue
        if p.get("eo:cloud_cover", 0) > MAX_CLOUD:
            continue
        by_date[it.datetime.date()].append(it)
    cloud = lambda items: float(np.mean([i.properties.get("eo:cloud_cover", 0) for i in items]))
    return sorted(by_date.items(), key=lambda kv: cloud(kv[1]))


def qa_classes(qa):
    """QA_PIXEL → 0 чисто, 1 хмара (+розширена), 2 тінь, 3 сніг. Пріоритет: хмара > тінь > сніг."""
    out = np.zeros(qa.shape, np.uint8)
    out[(qa & (1 << 5)) > 0] = 3
    out[(qa & (1 << 4)) > 0] = 2
    out[(qa & ((1 << 1) | (1 << 3))) > 0] = 1
    return out


def save_worldcover(client):
    """ESA WorldCover 2021 на нашу сітку; потрібен лише для перевірки лісу на сучасних знімках."""
    try:
        items = list(client.search(collections=["esa-worldcover"], bbox=BBOX, datetime="2021-01-01/2021-12-31").items())
        urls = [planetary_computer.sign(i).assets["map"].href for i in items]
        arr = np.zeros((HEIGHT, WIDTH), np.uint16)
        for url in urls:
            with rasterio.open(url) as src, WarpedVRT(src, crs=f"EPSG:{EPSG}", transform=TRANSFORM, width=WIDTH,
                                                      height=HEIGHT, resampling=Resampling.nearest,
                                                      src_nodata=0, nodata=0) as vrt:
                a = vrt.read(1)
            arr[arr == 0] = a[arr == 0]
        Image.fromarray(arr.astype(np.uint8)).save(OUT / "worldcover.png")
        print("  worldcover.png збережено")
        return True
    except Exception as e:                                       # еталон необов'язковий
        print("  WorldCover пропущено:", e)
        return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ndvi").mkdir(exist_ok=True)
    (OUT / "qa").mkdir(exist_ok=True)
    client = Client.open(STAC_URL)
    rows, rejected = [], []

    with rasterio.Env(**GDAL_ENV):
        for label, start, end, season in WINDOWS:
            print(f"\n[{label}] {start} .. {end}")
            candidates = candidate_dates(client, start, end)
            if not candidates:
                print("  сцен немає (у цей період знімків із потрібною хмарністю не знайдено)")
                rejected.append({"window": label, "date": "", "reason": "у вікні немає сцен Landsat з хмарністю ≤ %d%%" % MAX_CLOUD})
                continue
            for d, items in candidates[:MAX_TRIES]:
                items = [planetary_computer.sign(i) for i in items]        # свіжі токени
                sensor = SENSOR[items[0].properties["platform"]]
                scene_cloud = float(np.mean([i.properties.get("eo:cloud_cover", 0) for i in items]))
                print(f"  {d}: {sensor}, сцен {len(items)}, хмарність сцени {scene_cloud:.0f}%")
                try:
                    bands = {name: read_band([i.assets[name].href for i in items], Resampling.average, 0)
                             for name in ("red", "green", "blue", "nir08")}
                    qa = read_band([i.assets["qa_pixel"].href for i in items], Resampling.nearest, None)
                except Exception as e:
                    print("    помилка читання:", e)
                    rejected.append({"window": label, "date": str(d), "reason": f"помилка читання: {e}"})
                    continue
                nodata = (bands["red"] == 0) | (bands["green"] == 0) | (bands["blue"] == 0)
                nodata_share = float(nodata.mean())
                if nodata_share > MAX_NODATA:
                    print(f"    {nodata_share:.0%} території без даних, наступна дата")
                    rejected.append({"window": label, "date": str(d), "reason": f"{nodata_share:.0%} території без даних"})
                    continue
                cls = qa_classes(qa)
                shares = {k: float(((cls == v) & ~nodata).sum() / (~nodata).sum()) for k, v in
                          (("cloud", 1), ("shadow", 2), ("snow", 3))}
                bad = sum(shares.values())
                if bad > MAX_BAD:
                    print(f"    хмар/тіней/снігу {bad:.0%}, наступна дата")
                    rejected.append({"window": label, "date": str(d), "reason": f"хмари/тіні/сніг {bad:.0%} території"})
                    continue

                # справжні кольори: однакове розтягнення для всіх дат (0…0.25 → 0…255, гамма 0.6)
                rgb = np.dstack([np.clip(reflectance(bands[c]) / 0.25, 0, 1) ** 0.6 for c in ("red", "green", "blue")])
                rgb = np.nan_to_num(rgb * 255).astype(np.uint8)
                rgb[nodata] = 0
                red, nir = reflectance(bands["red"]), reflectance(bands["nir08"])
                with np.errstate(invalid="ignore", divide="ignore"):
                    ndvi = (nir - red) / (nir + red)
                ndvi8 = np.nan_to_num(np.clip((ndvi + 1) * 127.5, 0, 255)).astype(np.uint8)

                Image.fromarray(rgb).save(OUT / f"{d}.png")
                Image.fromarray(ndvi8).save(OUT / "ndvi" / f"{d}.png")
                Image.fromarray(cls).save(OUT / "qa" / f"{d}.png")
                rows.append({"label": label, "date": str(d), "sensor": sensor, "season": season,
                             "scenes": " ".join(i.id for i in items), "scene_cloud": round(scene_cloud, 1),
                             "nodata_share": round(nodata_share, 4), "cloud_share": round(shares["cloud"], 4),
                             "shadow_share": round(shares["shadow"], 4), "snow_share": round(shares["snow"], 4)})
                print(f"    збережено {d}.png  {WIDTH}x{HEIGHT} px, хмари+тіні+сніг {bad:.1%}")
                break
            else:
                print("  жодна з перевірених дат не підійшла")

    save_worldcover(client)
    if rows:
        with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["date"]))
    with open(OUT / "rejected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["window", "date", "reason"])
        w.writeheader()
        w.writerows(rejected)
    xs, ys = warp_points("EPSG:4326", f"EPSG:{EPSG}", [PLANT_LONLAT[0]], [PLANT_LONLAT[1]])
    plant_px = [float((xs[0] - MINX) / PIXEL_M), float((MAXY - ys[0]) / PIXEL_M)]
    (OUT / "metadata.json").write_text(json.dumps({
        "source": "USGS Landsat Collection 2 Level-2 (поверхнева відбивна здатність; канали red, green, blue, nir08, qa_pixel) "
                  "через Microsoft Planetary Computer STAC (collection landsat-c2-l2); ESA WorldCover 2021 (collection esa-worldcover)",
        "bbox_lonlat": BBOX, "crs": f"EPSG:{EPSG}", "bounds_utm": BOUNDS, "pixel_m": PIXEL_M,
        "width": WIDTH, "height": HEIGHT, "plant_lonlat": PLANT_LONLAT, "plant_px": plant_px,
        "rgb": "red, green, blue; clip(reflectance / 0.25, 0, 1) ** 0.6 * 255 — однаково для всіх дат",
        "ndvi": "(nir08 - red) / (nir08 + red); PNG = (NDVI + 1) * 127.5",
        "qa": "0 чисто, 1 хмара, 2 тінь, 3 сніг (QA_PIXEL)",
        "dates": [r["date"] for r in sorted(rows, key=lambda r: r["date"])],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nГотово: {len(rows)} дат у {OUT.resolve()}  |  піксель = {PIXEL_M} м  |  відкинуто: {len(rejected)}")


if __name__ == "__main__":
    main()
