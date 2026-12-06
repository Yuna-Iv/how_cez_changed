"""
НЕОБОВ'ЯЗКОВИЙ скрипт: автоматично завантажує знімки Landsat для проєкту.

Навіщо: вручну з EarthExplorer качати 12+ сцен довго. Цей скрипт бере ті самі знімки Landsat
(USGS Collection 2, рівень 2) з відкритого архіву Microsoft Planetary Computer (реєстрація не потрібна),
вирізає квадрат навколо ЧАЕС і зберігає PNG у комбінації каналів SWIR-NIR-Red — так само, як виглядає
Full Resolution Browse з EarthExplorer. Заодно сам заповнює data/images.csv.

ВАЖЛИВО: тут використано бібліотеки, яких не було на воркшопі (pystac-client, planetary-computer, rasterio).
Вони потрібні ЛИШЕ для завантаження. Увесь аналіз у Main.ipynb — тільки Pillow + OpenCV (+ numpy, pandas, matplotlib).

Запуск (найпростіше в Google Colab, там є інтернет):
    pip install -r tools/requirements-download.txt
    python tools/download_landsat.py
Займає ~10-20 хвилин (кожна сцена читається частково, по мережі).
"""
import csv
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

OUT = Path("data")
PLANT_LON, PLANT_LAT = 30.099, 51.389   # ЧАЕС
HALF_KM = 16                            # трохи більше, ніж у ноутбуці (15), щоб crop точно вліз
PIXEL_M = 30
EPSG = 32636                            # UTM зона 36N
MAX_CLOUD = 60                          # % хмарності сцени (беремо найменш хмарну у вікні)
TRIES = 4                               # скільки дат у вікні пробувати

# (назва вікна, від, до). Для кожного вікна береться одна найменш хмарна дата.
WINDOWS = [
    ("1984 літо", "1984-05-15", "1984-09-15"),
    ("1985 літо", "1985-05-15", "1985-09-15"),      # до аварії
    ("1986 квітень", "1986-04-01", "1986-05-15"),   # весна: лише для перевірки
    ("1986 літо", "1986-06-01", "1986-09-15"),      # одразу після
    ("1987 літо", "1987-05-15", "1987-09-15"),
    ("1988 літо", "1988-05-15", "1988-09-15"),
    ("1992 літо", "1992-05-15", "1992-09-15"),
    ("1997 літо", "1997-05-15", "1997-09-15"),
    ("2002 зима", "2002-01-01", "2002-03-10"),      # сніг: лише для перевірки
    ("2003 літо", "2003-05-15", "2003-09-15"),
    ("2009 літо", "2009-05-15", "2009-09-15"),
    ("2010 осінь", "2010-10-01", "2010-11-15"),     # осінь: лише для перевірки
    ("2015 літо", "2015-05-15", "2015-09-15"),
    ("2019 літо", "2019-05-15", "2019-09-15"),
    ("2021 літо", "2021-05-15", "2021-09-15"),
    ("2024 літо", "2024-05-15", "2024-09-15"),      # зараз
    ("2025 літо", "2025-05-15", "2025-09-15"),
]
SATELLITE = {"landsat-4": "Landsat 4", "landsat-5": "Landsat 5", "landsat-7": "Landsat 7",
             "landsat-8": "Landsat 8", "landsat-9": "Landsat 9"}

# сітка: квадрат навколо ЧАЕС у UTM, ЧАЕС рівно в центрі
xs, ys = warp_points("EPSG:4326", f"EPSG:{EPSG}", [PLANT_LON], [PLANT_LAT])
N = int(2 * HALF_KM * 1000 / PIXEL_M)
LEFT, TOP = xs[0] - N / 2 * PIXEL_M, ys[0] + N / 2 * PIXEL_M
TRANSFORM = from_origin(LEFT, TOP, PIXEL_M, PIXEL_M)
BBOX = (PLANT_LON - 0.25, PLANT_LAT - 0.16, PLANT_LON + 0.25, PLANT_LAT + 0.16)


def read_band(urls):
    """Один канал з усіх сцен дати на нашу сітку (якщо сцен дві — склеюються)."""
    out = np.zeros((N, N), np.uint16)
    for url in urls:
        with rasterio.open(url) as src, WarpedVRT(src, crs=f"EPSG:{EPSG}", transform=TRANSFORM, width=N, height=N,
                                                  resampling=Resampling.bilinear, src_nodata=0, nodata=0) as vrt:
            a = vrt.read(1)
        out[out == 0] = a[out == 0]
    return out


def to_byte(dn, max_refl):
    """DN Landsat C2 L2 -> відбивна здатність -> 0..255. Однаково для всіх дат, щоб кольори були порівнянні."""
    refl = dn.astype(np.float32) * 0.0000275 - 0.2
    return (np.clip(refl / max_refl, 0, 1) * 255).astype(np.uint8)


def main():
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    rows = []
    for name, start, end in WINDOWS:
        print(f"\n[{name}] {start} .. {end}")
        items = client.search(collections=["landsat-c2-l2"], bbox=BBOX, datetime=f"{start}/{end}",
                              query={"eo:cloud_cover": {"lt": MAX_CLOUD}}).item_collection()
        by_date = {}
        for it in items:
            p = it.properties["platform"]
            d = it.datetime.date().isoformat()
            if p not in SATELLITE or (p == "landsat-7" and d >= "2003-05-31"):   # у Landsat 7 після 2003 смуги
                continue
            by_date.setdefault(d, []).append(it)
        dates = sorted(by_date, key=lambda d: np.mean([i.properties["eo:cloud_cover"] for i in by_date[d]]))
        if not dates:
            print("  знімків немає")
            continue
        for d in dates[:TRIES]:
            its = [planetary_computer.sign(i) for i in by_date[d]]
            cloud = np.mean([i.properties["eo:cloud_cover"] for i in its])
            try:
                swir = read_band([i.assets["swir16"].href for i in its])
                nir = read_band([i.assets["nir08"].href for i in its])
                red = read_band([i.assets["red"].href for i in its])
            except Exception as e:
                print(f"  {d}: помилка читання {e}")
                continue
            nodata = (swir == 0) | (nir == 0) | (red == 0)
            if nodata.mean() > 0.02:
                print(f"  {d}: {nodata.mean():.0%} кадру без даних, пробуємо іншу дату")
                continue
            rgb = np.dstack([to_byte(swir, 0.35), to_byte(nir, 0.45), to_byte(red, 0.20)])
            rgb[nodata] = 0
            sat = SATELLITE[its[0].properties["platform"]]
            fname = f"{d}_{sat.replace(' ', '')}.png"
            Image.fromarray(rgb).save(OUT / "raw" / fname)
            rows.append({"file": fname, "date": d, "satellite": sat,
                         "source": "Landsat C2 L2 via Microsoft Planetary Computer (swir16, nir08, red)",
                         "pixel_m": PIXEL_M, "plant_x": N / 2, "plant_y": N / 2,
                         "scene_id": " ".join(i.id for i in its), "note": f"{name}; хмарність сцени {cloud:.0f}%"})
            print(f"  {d}: {sat}, хмарність сцени {cloud:.0f}% -> {fname}")
            break
    with open(OUT / "images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "date", "satellite", "source", "pixel_m", "plant_x", "plant_y",
                                          "scene_id", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nГотово: {len(rows)} знімків у {OUT / 'raw'}, таблиця {OUT / 'images.csv'}")


if __name__ == "__main__":
    main()
