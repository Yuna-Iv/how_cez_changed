"""Функції проєкту «Як змінилася ЧЗВ за 40 років». Використовуються в Main.ipynb."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

OTHER, FIELD, FOREST = 0, 1, 2
CLASS_NAMES = {OTHER: "інше", FIELD: "поле", FOREST: "ліс"}
QA_CLEAR, QA_CLOUD, QA_SHADOW, QA_SNOW = 0, 1, 2, 3


def show(*images, titles=None, size=5, save=None):
    """Показує зображення в один ряд, save - шлях, щоб ще й зберегти."""
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size * 0.8))
    axes = np.atleast_1d(axes)
    titles = titles or [""] * len(images)
    for ax, img, t in zip(axes, images, titles):
        img = np.asarray(img)
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=110, bbox_inches="tight")
    plt.show()


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def side_by_side(images, labels, gap=8):
    """Склеює Pillow-зображення однакової висоти в один ряд з підписами."""
    out = Image.new("RGB", (sum(i.width for i in images) + gap * (len(images) - 1), images[0].height), "white")
    x = 0
    for im, text in zip(images, labels):
        im = im.copy()
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 90, 22), fill="black")
        draw.text((6, 5), text, fill="white")
        out.paste(im, (x, 0))
        x += im.width + gap
    return out


def common_box(paths):
    """Прямокутник (left, upper, right, lower), де є дані на всіх знімках."""
    valid = None
    for p in paths:
        v = np.asarray(Image.open(p).convert("RGB")).max(axis=2) > 0
        valid = v if valid is None else valid & v
    x, y, w, h = cv2.boundingRect(valid.astype(np.uint8))
    if w == 0:
        raise ValueError("Немає спільної області з даними")
    return x, y, x + w, y + h


def prepare_scene(data, date, box, out_w):
    """Pillow: crop + resize знімка, NDVI і маски якості. Повертає bgr, ndvi, qa, valid."""
    data, name = Path(data), f"{date}.png"
    rgb = Image.open(data / name).convert("RGB").crop(box)
    size = (out_w, round(rgb.height * out_w / rgb.width))
    rgb = rgb.resize(size, Image.LANCZOS)
    ndvi = Image.open(data / "ndvi" / name).convert("L").crop(box).resize(size, Image.BILINEAR)
    qa = Image.open(data / "qa" / name).convert("L").crop(box).resize(size, Image.NEAREST)
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    qa = np.asarray(qa)
    white = white_mask(bgr)
    return {"bgr": bgr, "ndvi": np.asarray(ndvi).astype(np.float32) / 127.5 - 1, "qa": qa, "white": white,
            "valid": (qa == QA_CLEAR) & (white == 0) & (bgr.max(axis=2) > 0)}


def white_mask(bgr):
    """Наша маска хмар: біле й ненасичене (inRange), трохи розширене, бо QA_PIXEL пропускає частину хмар."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 190), (179, 50, 255))
    return cv2.dilate(m, np.ones((7, 7), np.uint8))


def hsv_range(bgr, veg_ref):
    """Межі для inRange: перцентилі 2-98 % H і S пікселів, які точно рослинність (veg_ref)."""
    hsv = cv2.cvtColor(cv2.medianBlur(bgr, 3), cv2.COLOR_BGR2HSV)
    core = cv2.erode(veg_ref, np.ones((5, 5), np.uint8)) > 0
    lo = np.percentile(hsv[core], 2, axis=0)
    hi = np.percentile(hsv[core], 98, axis=0)
    return (int(lo[0]), int(lo[1]), 15), (int(hi[0]), 255, 255)


def veg_mask(bgr, lower, upper):
    """Рослинність: HSV + inRange + OPEN/CLOSE. Повертає маску і hsv."""
    hsv = cv2.cvtColor(cv2.medianBlur(bgr, 3), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, lower, upper)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), hsv


def otsu_threshold(bgr, lower, upper, valid):
    """Поріг Отсу по яскравості V серед рослинності: темніше - ліс, світліше - поле."""
    veg, hsv = veg_mask(bgr, lower, upper)
    v = hsv[..., 2][(veg > 0) & valid]
    t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(t)


def calibrate(scene, ndvi_min=0.5):
    """Межі inRange і поріг Отсу за пікселями цього ж знімка, де NDVI > ndvi_min (навчальні зразки)."""
    ref = ((scene["ndvi"] > ndvi_min) & scene["valid"]).astype(np.uint8) * 255
    lo, up = hsv_range(scene["bgr"], ref)
    return lo, up, otsu_threshold(scene["bgr"], lo, up, scene["valid"])


def classify(bgr, lower, upper, t):
    """Маски veg, forest, field (0/255): рослинність inRange, ліс - темніша за поріг t."""
    veg, hsv = veg_mask(bgr, lower, upper)
    forest = ((hsv[..., 2] <= t) & (veg > 0)).astype(np.uint8) * 255
    k = np.ones((3, 3), np.uint8)
    forest = cv2.morphologyEx(cv2.morphologyEx(forest, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    forest = cv2.bitwise_and(forest, veg)
    return {"veg": veg, "forest": forest, "field": cv2.bitwise_and(veg, cv2.bitwise_not(forest))}


def class_map(res):
    cls = np.zeros(res["veg"].shape, np.uint8)
    cls[res["field"] > 0] = FIELD
    cls[res["forest"] > 0] = FOREST
    return cls


def shares(cls, valid):
    """Частки (ліс, поле, інше) від пікселів, де видно землю."""
    n = valid.sum()
    return [float(((cls == c) & valid).sum() / n) if n else np.nan for c in (FOREST, FIELD, OTHER)]


def iou(pred, ref):
    """Перетин / об'єднання двох масок, 1 = повний збіг."""
    p, r = np.asarray(pred) > 0, np.asarray(ref) > 0
    union = (p | r).sum()
    return float((p & r).sum() / union) if union else np.nan


def round_df(df, n=3):
    return df.round({c: n for c in df.select_dtypes("number").columns})


def transition_matrix(cls_a, cls_b, valid, px_km2):
    """Скільки км² перейшло з класу в клас між двома датами."""
    a, b = cls_a[valid].astype(int), cls_b[valid].astype(int)
    m = np.bincount(a * 3 + b, minlength=9).reshape(3, 3) * px_km2
    names = [CLASS_NAMES[i] for i in (OTHER, FIELD, FOREST)]
    return pd.DataFrame(m, index=[f"було: {n}" for n in names], columns=[f"стало: {n}" for n in names]).round(1)


def contour_stats(mask, px_km2, min_km2=0.1):
    """Контури плям маски, не менших за min_km2: кількість, площі, самі контури."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = sorted([c for c in cs if cv2.contourArea(c) * px_km2 >= min_km2], key=cv2.contourArea, reverse=True)
    areas = [cv2.contourArea(c) * px_km2 for c in big]
    return {"count": len(big), "total_km2": sum(areas), "largest_km2": areas[0] if areas else 0.0, "contours": big}


def overlay(bgr, mask, color=(255, 0, 0), alpha=0.5):
    rgb = to_rgb(bgr)
    layer = rgb.copy()
    layer[mask > 0] = color
    return cv2.addWeighted(layer, alpha, rgb, 1 - alpha, 0)


def qa_overlay(rgb, qa, white=None):
    """Хмари з QA жовтим, тіні фіолетовим, сніг блакитним, хмари з нашої маски (яких немає в QA) помаранчевим."""
    out = rgb.copy()
    if white is not None:
        extra = (white > 0) & (qa == QA_CLEAR)
        out[extra] = (0.55 * np.array((255, 120, 0)) + 0.45 * out[extra]).astype(np.uint8)
    for code, color in ((QA_CLOUD, (255, 235, 0)), (QA_SHADOW, (200, 0, 255)), (QA_SNOW, (0, 230, 255))):
        out[qa == code] = (0.55 * np.array(color) + 0.45 * out[qa == code]).astype(np.uint8)
    return out


def compare_to_reference(bgr, mask, ref):
    """Червоний - зайве в масці, синій - пропущене відносно еталона."""
    vis = to_rgb(bgr) // 2 + 60
    m, r = mask > 0, ref > 0
    vis[m & ~r] = (230, 40, 40)
    vis[~m & r] = (40, 90, 230)
    return vis


def change_map(lost, kept, new):
    """Синій - ліс залишився, помаранчевий - зник, зелений - з'явився."""
    vis = np.full((*lost.shape, 3), 235, np.uint8)
    vis[kept > 0] = (30, 90, 160)
    vis[lost > 0] = (220, 120, 30)
    vis[new > 0] = (40, 160, 80)
    return vis


def class_picture(cls, valid=None):
    """Ліс темно-зелений, поле світло-зелене, інше бежеве, хмари/тіні/сніг (не valid) сірі."""
    vis = np.full((*cls.shape, 3), (225, 215, 190), np.uint8)
    vis[cls == FIELD] = (170, 215, 110)
    vis[cls == FOREST] = (20, 110, 50)
    if valid is not None:
        vis[~valid] = (150, 150, 150)
    return vis


def verification_figure(rows, save=None):
    """Для кожного знімка: оригінал з хмарами | маска лісу | рослинність проти NDVI."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 3.6 * len(rows)))
    axes = np.atleast_2d(axes)
    for ax_row, r in zip(axes, rows):
        panels = [qa_overlay(to_rgb(r["bgr"]), r["qa"], r.get("white")), overlay(r["bgr"], r["forest"], (255, 0, 0), 0.55),
                  compare_to_reference(r["bgr"], r["veg"], r["ref_veg"])]
        names = [r["title"], "маска лісу (червоним)", "рослинність: червоний - зайве, синій - пропущене"]
        for ax, img, t in zip(ax_row, panels, names):
            ax.imshow(img)
            ax.set_title(t, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=90, bbox_inches="tight")
    plt.show()
