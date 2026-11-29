"""«Вид снимка со спутника» поверх фотореалистичного рендера: те артефакты, по которым настоящий космический снимок
отличается от чистого рендера. Величины — типичные для камер высокого разрешения, но НЕ из геометрии этого пролёта
(для физики пролёта — scripts/s2_sim.py, сверено с настоящими пикселями).

  python scripts/photo_look.py results/realistic/ISS_20261118T222808_tele.png [--strength 1.0]

Цепочка (в линейной яркости):
  1. оптика: размытие (MTF ~0,25 на частоте Найквиста), боковая хроматическая аберрация (R и B чуть разного масштаба
     от центра кадра — цветная кайма на контрастных краях к краям кадра);
  2. матрица Байера (RGGB): каждый пиксель видит один цвет, дробовой шум + шум считывания, АЦП 12 бит, насыщение
     бликов (панели, фермы);
  3. демозаика (билинейная, OpenCV): «молния» и цветной муар на мелких периодических деталях (полоски панелей);
  4. повышение резкости поставщика (нерезкое маскирование) — светлые/тёмные ореолы у кромок;
  5. JPEG q 82 (блоки 8×8 на градиентах).
"""
import argparse, io, math, sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="+"); ap.add_argument("--strength", type=float, default=1.0)
ap.add_argument("--out", default=None); ap.add_argument("--seed", type=int, default=5)
a = ap.parse_args(); rng = np.random.default_rng(a.seed); s = a.strength
import cv2


def to_lin(u8):
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


for path in a.paths:
    src = np.array(Image.open(path).convert("RGB")); H, W = src.shape[:2]
    L = to_lin(src)
    # 1. оптика: MTF + боковая хроматическая аберрация (масштаб R +0,06 %, B −0,06 % от центра кадра)
    L = np.stack([gaussian_filter(L[..., c], 0.7 * s) for c in range(3)], -1)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); cy, cx = (H - 1) / 2, (W - 1) / 2
    for c, k in ((0, 1 + 0.0006 * s), (2, 1 - 0.0006 * s)):
        L[..., c] = map_coordinates(L[..., c], [cy + (yy - cy) / k, cx + (xx - cx) / k], order=1, mode="nearest")
    # 2. Байер RGGB + шум + 12 бит + насыщение
    full = float(np.percentile(L, 99.7)) * 1.15                       # насыщение чуть выше ярких бликов
    raw = np.zeros((H, W), np.float32)
    raw[0::2, 0::2] = L[0::2, 0::2, 0]; raw[0::2, 1::2] = L[0::2, 1::2, 1]; raw[1::2, 0::2] = L[1::2, 0::2, 1]; raw[1::2, 1::2] = L[1::2, 1::2, 2]
    e_per = 6000.0 / full                                              # ёмкость ~6000 e⁻ на полную шкалу
    raw = (rng.poisson(np.clip(raw, 0, None) * e_per) + rng.normal(0, 6.0 * s, raw.shape)) / e_per
    raw = np.clip(raw, 0, full); raw = np.round(raw / full * 4095)
    # 3. демозаика
    rgb = cv2.cvtColor(raw.astype(np.uint16), cv2.COLOR_BayerBG2RGB).astype(np.float32) / 4095 * full   # OpenCV: BG == RGGB
    # 4. повышение резкости (ореолы)
    blur = np.stack([gaussian_filter(rgb[..., c], 1.4) for c in range(3)], -1)
    rgb = rgb + 0.8 * s * (rgb - blur)
    # 5. JPEG
    u8 = (to_srgb(rgb) * 255 + 0.5).astype(np.uint8)                   # rgb — в линейных единицах исходника
    buf = io.BytesIO(); Image.fromarray(u8).save(buf, "JPEG", quality=82)
    outp = Path(a.out) if a.out else Path(path).with_name(Path(path).stem + "_satlook.jpg")
    outp.write_bytes(buf.getvalue())
    # рядом: чистый рендер | вид снимка (фрагмент по центру, увеличение ×2)
    h, w = min(H, 540) // 2, min(W, 960) // 2
    A_ = Image.fromarray(src[H // 2 - h:H // 2 + h, W // 2 - w:W // 2 + w]).resize((4 * w, 4 * h), Image.NEAREST)
    B_ = Image.open(io.BytesIO(buf.getvalue())).crop((W // 2 - w, H // 2 - h, W // 2 + w, H // 2 + h)).resize((4 * w, 4 * h), Image.NEAREST)
    sbs = Image.new("RGB", (8 * w + 20, 4 * h), (20, 20, 24)); sbs.paste(A_, (0, 0)); sbs.paste(B_, (4 * w + 20, 0))
    sbs.save(outp.with_name(outp.stem + "_compare.jpg"), quality=92)
    print("готово:", outp, flush=True)
