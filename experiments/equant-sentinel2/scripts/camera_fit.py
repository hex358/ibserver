"""Подбор «фотоаппарата» (nasa_style.camera_photo) по настоящим фото облёта NASA: экспозиция, контраст, насыщенность,
баланс белого — так, чтобы у рендера Земля (океан), медиана и света совпали по статистике с эталоном.

  python scripts/camera_fit.py /tmp/realistic_work/ISS_20261118T222808_nasa_v2/linear.npy
Эталон — облёт ISS-56 (МКС над океаном с облаками, космоса в кадре нет): тёмные пиксели (5–35 % по яркости) —
океан, медиана, 99-й процентиль, насыщенность. Подобранные числа печатаются; их вносят в CAM в nasa_style.py.
"""
import itertools, json, sys
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from PIL import Image
sys.argv, lin_path = [sys.argv[0], "ISS_20261118T222808"], sys.argv[1]
import nasa_style as NS

REF = ROOT / "data/reference/photos/commons_ISS-56_International_Space_Station_fly-around__01_.jpg.jpg"


def stats(u8):
    px = u8.reshape(-1, 3).astype(float); lum = px @ [0.2126, 0.7152, 0.0722]
    dk = px[(lum >= np.percentile(lum, 5)) & (lum < np.percentile(lum, 35))]
    sat = np.median((px.max(1) - px.min(1)) / np.maximum(px.max(1), 1))
    return np.r_[np.median(dk, 0), np.median(lum), np.percentile(lum, 99), 255 * sat]


ref = stats(np.asarray(Image.open(REF).convert("RGB")))
lin = np.load(lin_path).astype(np.float32)
lin_s = lin[::3, ::3]                                       # подбор — на уменьшенном кадре
best = None
for white, contrast, sat, wb_b, wb_r in itertools.product([0.7, 0.85, 1.0, 1.2], [1.0, 1.15, 1.3, 1.45], [1.0, 1.15, 1.3, 1.5], [1.0, 1.15, 1.3, 1.5], [0.8, 0.9, 1.0]):
    P = dict(white=white, contrast=contrast, sat=sat, wb_b=wb_b, wb_r=wb_r)
    st = stats(NS.camera_photo(lin_s, P=P))
    d = float(np.sqrt(np.mean((st - ref) ** 2)))
    if best is None or d < best[0]:
        best = (d, P, st)
print("эталон NASA: океан", ref[:3].round(), "медиана", round(ref[3]), "света", round(ref[4]), "насыщенность", round(ref[5] / 255, 2))
print("лучшее:", best[1], "расхождение", round(best[0], 1))
print("рендер:  океан", best[2][:3].round(), "медиана", round(best[2][3]), "света", round(best[2][4]), "насыщенность", round(best[2][5] / 255, 2))
json.dump(dict(params=best[1], rmse=best[0], ref=ref.tolist(), render=best[2].tolist()), open(ROOT / "results/realistic/camera_fit.json", "w"), indent=1)
