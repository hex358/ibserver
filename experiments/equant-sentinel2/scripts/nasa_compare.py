"""Рендер «как фото NASA» рядом с настоящим фото облёта: весь кадр и фрагменты фона 1:1, плюс числа — цвет океана
(тёмные 5–35 % по яркости), медиана и света, насыщенность, резкость фона (средний модуль лапласиана яркости в фрагменте,
на исходных пикселях; у настоящей камеры фон резок до пикселя).

  python scripts/nasa_compare.py results/realistic/ISS_20261118T222808_nasa_v3.jpg [--ref data/reference/photos/...jpg]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import laplace

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("render")
ap.add_argument("--ref", default=str(ROOT / "data/reference/photos/commons_ISS-56_International_Space_Station_fly-around__01_.jpg.jpg"))
ap.add_argument("--crop", type=int, default=360, help="сторона фрагмента фона, пкс")
a = ap.parse_args()


def stats(u8):
    px = u8.reshape(-1, 3).astype(float); lum = px @ [0.2126, 0.7152, 0.0722]
    dk = px[(lum >= np.percentile(lum, 5)) & (lum < np.percentile(lum, 35))]
    sat = np.median((px.max(1) - px.min(1)) / np.maximum(px.max(1), 1))
    return dict(ocean=np.median(dk, 0).round().astype(int).tolist(), median=int(np.median(lum)), p99=int(np.percentile(lum, 99)), sat=round(float(sat), 2))


def bg_crop(u8, c):
    """Фрагмент фона: из четырёх углов — с наименьшей долей «объекта» (очень ярких или очень контрастных пикселей)."""
    H, W = u8.shape[:2]; best = None
    for y0, x0 in ((0, 0), (0, W - c), (H - c, 0), (H - c, W - c)):
        q = u8[y0:y0 + c, x0:x0 + c].astype(float); lum = q @ [0.2126, 0.7152, 0.0722]
        obj = float(np.mean(np.abs(laplace(lum)) > 60))
        if best is None or obj < best[0]:
            best = (obj, q.astype(np.uint8))
    return best[1]


def sharp(q):
    lum = q.astype(float) @ [0.2126, 0.7152, 0.0722]
    return round(float(np.mean(np.abs(laplace(lum)))), 2)


R = np.asarray(Image.open(a.render).convert("RGB")); F = np.asarray(Image.open(a.ref).convert("RGB"))
sR, sF = stats(R), stats(F); cR, cF = bg_crop(R, a.crop), bg_crop(F, a.crop); sR["bg_sharp"], sF["bg_sharp"] = sharp(cR), sharp(cF)
h = 540
ims = [Image.fromarray(F).resize((int(h * F.shape[1] / F.shape[0]), h), Image.LANCZOS), Image.fromarray(R).resize((int(h * R.shape[1] / R.shape[0]), h), Image.LANCZOS)]
c2 = 2 * a.crop if 2 * a.crop <= h else h
crops = [Image.fromarray(cF).resize((c2, c2), Image.NEAREST), Image.fromarray(cR).resize((c2, c2), Image.NEAREST)]
Wt = ims[0].width + ims[1].width + 10; Ht = h + c2 + 60
sheet = Image.new("RGB", (Wt, Ht), (16, 16, 18)); d = ImageDraw.Draw(sheet)
sheet.paste(ims[0], (0, 0)); sheet.paste(ims[1], (ims[0].width + 10, 0))
sheet.paste(crops[0], (0, h + 30)); sheet.paste(crops[1], (ims[0].width + 10, h + 30))
d.text((6, h + 6), f"NASA: {sF}", fill=(230, 230, 230)); d.text((ims[0].width + 16, h + 6), f"render: {sR}", fill=(230, 230, 230))
d.text((c2 + 12, h + 36), "background 1:1 (x2)", fill=(200, 200, 200))
out = Path(a.render).with_name(Path(a.render).stem + "_vs_nasa.jpg"); sheet.save(out, quality=92)
print("NASA  :", sF); print("рендер:", sR); print("→", out)
