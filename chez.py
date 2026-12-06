"""
chez.py — допоміжні функції для Main.ipynb
Проєкт «Як змінилась Чорнобильська зона відчуження за 40 років».

Сюди винесено код, який повторюється для кожного знімка, щоб ноутбук було легше читати.
Бібліотеки: Pillow, OpenCV, numpy, matplotlib (як на воркшопі).

Знімки — кольорова комбінація каналів Landsat «SWIR – NIR – червоний»
(так виглядає Full Resolution Browse з EarthExplorer):
    ліс                 — темно-зелений
    луки, поля з травою — яскраво-зелений
    голий ґрунт, рілля, пісок, забудова — рожевий / бузковий / сірий
    вода                — дуже темна (майже чорна, синювата)
    хмари               — білі
    сніг                — блакитний
"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ---------------- координати ----------------
# Усе рахуємо відносно ЧАЕС: її піксель на кожному знімку записано в data/images.csv.
# Прип'ять (центр міста) лежить приблизно на 3.1 км на захід і 1.8 км на північ від ЧАЕС.
PRYPIAT_DX_KM = -3.1
PRYPIAT_DY_KM = 1.8

# ---------------- класи ----------------
OTHER, FOREST, FIELD, OPEN, WATER, CLOUD, SNOW, NODATA = 0, 1, 2, 3, 4, 5, 6, 7
CLASS_NAMES = {
    OTHER: "інше",
    FOREST: "ліс",
    FIELD: "луки / поля з рослинністю",
    OPEN: "відкритий ґрунт / забудова",
    WATER: "вода",
    CLOUD: "хмари",
    SNOW: "сніг",
    NODATA: "немає даних",
}
CLASS_COLORS = {  # RGB для карти класів
    OTHER: (200, 200, 200),
    FOREST: (20, 100, 40),
    FIELD: (160, 210, 100),
    OPEN: (230, 140, 180),
    WATER: (40, 80, 200),
    CLOUD: (255, 255, 255),
    SNOW: (120, 230, 255),
    NODATA: (0, 0, 0),
}

# ---------------- межі HSV (OpenCV: H 0..179, S 0..255, V 0..255) ----------------
# Підібрані вручну: дивились на гістограми H, S, V і на маски (див. розділ 3.1 ноутбука).
VEG_LOW, VEG_HIGH = (35, 50, 30), (85, 255, 255)          # зелене = рослинність
WATER_V_MAX = 40                                           # дуже темне = вода
CLOUD_LOW, CLOUD_HIGH = (0, 0, 200), (179, 40, 255)        # біле і ненасичене = хмара
SNOW_LOW, SNOW_HIGH = (85, 60, 150), (115, 255, 255)       # світло-блакитне = сніг
PINK_LOW, PINK_HIGH = (130, 30, 60), (179, 255, 255)       # рожеве / бузкове = ґрунт, забудова
RED_LOW, RED_HIGH = (0, 30, 60), (20, 255, 255)            # червонувате теж ґрунт (H біля 0)
GRAY_LOW, GRAY_HIGH = (0, 0, 80), (179, 40, 199)           # сіре = бетон, асфальт, пісок


# ======================= Pillow: підготовка =======================
def crop_around_plant(path, plant_x, plant_y, pixel_m, half_km, size):
    """Відкриває знімок (Pillow), вирізає квадрат ±half_km навколо ЧАЕС і зменшує до size×size.

    plant_x, plant_y — піксель ЧАЕС на цьому знімку, pixel_m — розмір пікселя знімка в метрах.
    Якщо квадрат виходить за край знімка, Pillow заповнює зайве чорним — потім це рахується як «немає даних».
    """
    img = Image.open(path).convert("RGB")
    half_px = half_km * 1000 / pixel_m
    box = (round(plant_x - half_px), round(plant_y - half_px), round(plant_x + half_px), round(plant_y + half_px))
    img = img.crop(box)
    img = img.resize((size, size), Image.LANCZOS)
    return img


def pil_to_hsv(img):
    """Pillow-зображення (RGB) -> масив HSV OpenCV."""
    rgb = np.array(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


# ======================= OpenCV: маски =======================
def clean(mask, k=3):
    """Морфологія: OPEN прибирає поодинокі пікселі, CLOSE зашиває маленькі дірки."""
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def quality_masks(hsv):
    """Маски поганих пікселів: немає даних (чорне), хмари (біле), сніг (блакитне). Значення 0/255."""
    nodata = np.where(hsv[:, :, 2] == 0, 255, 0).astype(np.uint8)
    cloud = cv2.inRange(hsv, CLOUD_LOW, CLOUD_HIGH)
    cloud = cv2.dilate(cloud, np.ones((5, 5), np.uint8))   # краї хмар напівпрозорі, тому трохи розширюємо
    snow = cv2.inRange(hsv, SNOW_LOW, SNOW_HIGH)
    return nodata, cloud, snow


def vegetation_mask(hsv):
    """Рослинність = зелений відтінок (inRange) + морфологія."""
    veg = cv2.inRange(hsv, VEG_LOW, VEG_HIGH)
    return clean(veg)


def otsu_forest_threshold(hsv, veg):
    """Поріг Отсу по яскравості V серед пікселів рослинності: темніше за поріг — ліс, світліше — луки/поля.
    Рахуємо ОДИН раз на калібрувальному знімку, потім цей самий поріг застосовуємо до всіх дат."""
    v = hsv[:, :, 2][veg > 0]
    t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(t)


def classify(hsv, forest_v_max):
    """Карта класів для одного знімка (значення — коди OTHER, FOREST, ...).

    Порядок важливий: що записано пізніше, те й перемагає
    (хмара важливіша за рослинність, бо під хмарою ми землю не бачимо).
    """
    h, s, v = cv2.split(hsv)
    nodata, cloud, snow = quality_masks(hsv)
    veg = vegetation_mask(hsv)
    water = clean(np.where((v <= WATER_V_MAX) & (v > 0), 255, 0).astype(np.uint8))
    open_ = cv2.inRange(hsv, PINK_LOW, PINK_HIGH) | cv2.inRange(hsv, RED_LOW, RED_HIGH) | cv2.inRange(hsv, GRAY_LOW, GRAY_HIGH)
    open_ = clean(open_)

    forest = np.where((veg > 0) & (v <= forest_v_max), 255, 0).astype(np.uint8)
    forest = clean(forest)

    cls = np.full(v.shape, OTHER, np.uint8)
    cls[open_ > 0] = OPEN
    cls[veg > 0] = FIELD
    cls[forest > 0] = FOREST
    cls[water > 0] = WATER
    cls[snow > 0] = SNOW
    cls[cloud > 0] = CLOUD
    cls[nodata > 0] = NODATA
    return cls


def mask_of(cls, code):
    """Маска одного класу (0/255) з карти класів."""
    return np.where(cls == code, 255, 0).astype(np.uint8)


def valid_of(cls):
    """Маска «землю видно»: не хмара, не сніг, не немає даних (True/False)."""
    return (cls != CLOUD) & (cls != SNOW) & (cls != NODATA)


def share(cls, code, valid=None):
    """Частка класу від пікселів, де землю видно."""
    if valid is None:
        valid = valid_of(cls)
    n = valid.sum()
    if n == 0:
        return np.nan
    return float(((cls == code) & valid).sum() / n)


def contours_info(mask, px_km2, min_km2=0.0):
    """Контури білих плям маски: скільки їх, сумарна і найбільша площа (км²). Дрібніші за min_km2 відкидаємо."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in contours if cv2.contourArea(c) * px_km2 >= min_km2]
    big = sorted(big, key=cv2.contourArea, reverse=True)
    areas = [cv2.contourArea(c) * px_km2 for c in big]
    return {
        "count": len(big),
        "total_km2": float(sum(areas)),
        "largest_km2": float(areas[0]) if areas else 0.0,
        "contours": big,
    }


def box_around(cx, cy, half_px, size):
    """Квадрат (y0, y1, x0, x1) навколо точки, обрізаний краями зображення."""
    x0, x1 = max(int(cx - half_px), 0), min(int(cx + half_px), size)
    y0, y1 = max(int(cy - half_px), 0), min(int(cy + half_px), size)
    return y0, y1, x0, x1


# ======================= картинки =======================
def overlay(rgb, mask, color=(255, 0, 0), alpha=0.5):
    """Напівпрозоро зафарбовує маску на RGB-знімку."""
    layer = rgb.copy()
    layer[mask > 0] = color
    return cv2.addWeighted(layer, alpha, rgb, 1 - alpha, 0)


def class_picture(cls):
    """Карта класів у кольорах CLASS_COLORS."""
    pic = np.zeros((*cls.shape, 3), np.uint8)
    for code, color in CLASS_COLORS.items():
        pic[cls == code] = color
    return pic


def change_picture(lost, kept, gained):
    """Карта змін лісу: темно-зелений — залишився, яскраво-зелений — з'явився, помаранчевий — зник."""
    pic = np.full((*lost.shape, 3), 235, np.uint8)
    pic[kept > 0] = (30, 100, 50)
    pic[gained > 0] = (90, 220, 90)
    pic[lost > 0] = (240, 130, 30)
    return pic


def draw_box(rgb, y0, y1, x0, x1, color=(255, 255, 0), thickness=2):
    """Копія знімка з прямокутником (наприклад, межа Прип'яті)."""
    out = rgb.copy()
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, thickness)
    return out


def show(images, titles, size=5, save=None):
    """Показує кілька картинок в один ряд. save='шлях.png' — ще й зберегти у файл."""
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size))
    axes = np.atleast_1d(axes)
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap="gray" if np.ndim(img) == 2 else None)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=120, bbox_inches="tight")
    plt.show()
