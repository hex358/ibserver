"""Цветовая гамма настоящих фото облёта NASA против рендера — отдельно по фону (Земля) и по станции, в CIELAB (D65).

  python scripts/color_gamut.py [рендер.jpg --mask рендер_mask.png] [--out results/realistic/gamut.json]

Маски у фото NASA без ручной разметки:
  • «станция на чёрном космосе» (верх кадра тёмный): лимб Земли по столбцам (снизу вверх — первая длинная тёмная полоса),
    станция — всё выше лимба ярче L* 12;
  • «Земля сверху»: фон — рамка 3–15 % по краям кадра, если в ней нет резких кромок конструкций (|∇L*| > 150 — меньше
    1 % пикселей); космос (L* < 10) и подписи (L* > 99,5) исключены. Фон берётся со всех фото облётов (МКС, шаттл —
    вид Земли от объекта не зависит), станция — только с фото МКС.
Числа:
  фон — L* медиана и разброс p5–p95 (контраст), насыщенность C* медиана / p90, красочность Хаслера–Зюсструнк,
        оттенок воды (угол h° у синих пикселей), доля пикселей с C* > 20;
  станция — светлые пиксели (L* > 55): медианы a*, b* (b* > 0 — желтизна), C*; доля почти белых (L* > 92 — блики,
        «блестящая»); L* p50 / p99; локальный контраст (средний |∇L*|).
"""
import argparse, glob, json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, median_filter, sobel

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/reference/photos"


def lab(u8):
    """CIELAB из sRGB: uint8 0..255 или float 0..1."""
    x = u8.astype(np.float64) / 255.0 if u8.dtype == np.uint8 else u8.astype(np.float64)
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = x @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    L = 116 * f[..., 1] - 16; A = 500 * (f[..., 0] - f[..., 1]); B = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, A, B], -1)


def limb_curve(L, rng=np.random.default_rng(0)):
    """Лимб Земли y(x): по каждому столбцу (сглаженному медианой) снизу вверх — первая длинная тёмная полоса (космос);
    в столбцах, где станция заходит на Землю, точка уходит вверх (выброс). Дуга лимба гладкая — парабола по RANSAC
    (допуск 12 пкс: свечение атмосферы над лимбом). Столбцы без тёмной полосы (Земля во всю высоту) — помечены."""
    H, W = L.shape; Ls = median_filter(L[:, ::4], size=(5, 1)); dark = Ls < 10
    xs, ys, full = [], [], []
    for j in range(dark.shape[1]):
        col = dark[::-1, j]; run = 0; hit = False
        for i, d in enumerate(col):
            run = run + 1 if d else 0
            if run >= 12:
                xs.append(4 * j); ys.append(H - 1 - (i - 11)); hit = True; break
        if not hit:
            full.append(4 * j)
    xs, ys = np.array(xs, float), np.array(ys, float)
    if len(xs) < 10:
        return None
    best = None
    for _ in range(400):
        idx = rng.choice(len(xs), 3, replace=False)
        try:
            c = np.polyfit(xs[idx], ys[idx], 2)
        except Exception:                                   # noqa: BLE001
            continue
        inl = np.abs(np.polyval(c, xs) - ys) < 12
        if best is None or inl.sum() > best[0]:
            best = (inl.sum(), inl)
    c = np.polyfit(xs[best[1]], ys[best[1]], 2)
    y = np.polyval(c, np.arange(W))
    for x in full:                                          # Земля во всю высоту столбца — станции там не ищем
        y[max(0, x - 4):x + 4] = -1
    return y, float(best[0]) / len(xs)


def masks(u8, Lab):
    """(фон, станция, тип). «space» — станция на космосе (лимб снизу): станция — выше лимба ярче L* 12, фон не берётся
    (под лимбом станция и Земля перемешаны). «earth» — Земля сверху: фон — рамка 12 %, если в ней нет резких
    конструкций (доля пикселей с |∇L*| > 60 меньше 1 %), станция не берётся."""
    L = Lab[..., 0]; H, W = L.shape
    if float(np.mean(L[: H // 5] < 10)) > 0.5:
        lc = limb_curve(L)
        if lc is None:
            return None, None, "space"
        y, inl = lc
        above = np.arange(H)[:, None] < (y[None, :] - 15)
        st = binary_erosion(above & (L > 12), iterations=1)
        below = (np.arange(H)[:, None] > y[None, :] + 5) & (L > 10)
        # годно: дуга найдена уверенно (≥ 60 % столбцов на ней), Земля только в нижней половине кадра (станция на
        # космосе, а не поверх Земли), снимок дневной (Земля под лимбом светлая)
        # (нет столбцов, где Земля во всю высоту — сбоку кадра), станция освещена Солнцем (медиана L* > 35; ночные кадры
        # с огнями городов отпадают)
        ok = inl >= 0.6 and not np.any(y < 0) and float(np.median(y)) > 0.5 * H and (not below.any() or float(np.median(L[below])) > 30) \
            and st.any() and float(np.median(L[st])) > 35
        return None, (st if ok and st.mean() > 0.01 else None), "space"
    b, e = int(0.15 * min(H, W)), int(0.03 * min(H, W))       # рамка 3–15 % (у края бывают подписи кадра)
    frame = np.zeros((H, W), bool); frame[:b] = frame[-b:] = True; frame[:, :b] = frame[:, -b:] = True
    frame[:e] = frame[-e:] = False; frame[:, :e] = frame[:, -e:] = False
    gl = np.hypot(sobel(L, 0), sobel(L, 1))
    clean = float(np.mean(gl[frame] > 150)) < 0.01             # кромки конструкций резче кромок облаков
    return ((frame & (L > 10) & (L < 99.5)) if clean else None), None, "earth"


def colourfulness(u8, m):
    px = u8[m].astype(float); rg = px[:, 0] - px[:, 1]; yb = 0.5 * (px[:, 0] + px[:, 1]) - px[:, 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def bg_stats(u8, Lab, m):
    L, A, B = Lab[..., 0][m], Lab[..., 1][m], Lab[..., 2][m]; C = np.hypot(A, B)
    h = np.degrees(np.arctan2(B, A)) % 360; blue = (h > 200) & (h < 300) & (C > 8)
    return dict(L_med=round(float(np.median(L)), 1), L_p5_p95=[round(float(np.percentile(L, 5)), 1), round(float(np.percentile(L, 95)), 1)],
                C_med=round(float(np.median(C)), 1), C_p90=round(float(np.percentile(C, 90)), 1), colourful=round(colourfulness(u8, m), 1),
                frac_C20=round(float(np.mean(C > 20)), 2), water_hue=round(float(np.median(h[blue])), 0) if blue.any() else None,
                water_C=round(float(np.median(C[blue])), 1) if blue.any() else None,
                water_L=round(float(np.median(L[blue])), 1) if blue.any() else None,
                cloud_L=round(float(np.median(L[(L > 70) & (C < 12)])), 1) if np.any((L > 70) & (C < 12)) else None,
                cloud_b=round(float(np.median(B[(L > 70) & (C < 12)])), 1) if np.any((L > 70) & (C < 12)) else None,
                frac_cloud=round(float(np.mean((L > 70) & (C < 12))), 2),
                cloud_L90=round(float(np.percentile(L[(L > 70) & (C < 12)], 90)), 1) if np.any((L > 70) & (C < 12)) else None,
                L_p5=round(float(np.percentile(L, 5)), 1))


def st_stats(u8, Lab, m):
    L = Lab[..., 0]; br = m & (L > 55)
    gl = np.hypot(sobel(L, 0), sobel(L, 1))
    A, B = Lab[..., 1][br], Lab[..., 2][br]
    return dict(n=int(m.sum()), a_med=round(float(np.median(A)), 1), b_med=round(float(np.median(B)), 1), C_med=round(float(np.median(np.hypot(A, B))), 1),
                frac_white92=round(float(np.mean(L[m] > 92)), 3), L_p50=round(float(np.median(L[m])), 1), L_p99=round(float(np.percentile(L[m], 99)), 1),
                grad=round(float(np.mean(gl[m])), 1))


def agg(res, key, field, kind=None):
    v = [r[key][field] for r in res.values() if key in r and r[key].get(field) is not None and (kind is None or r["kind"] == kind)]
    return round(float(np.median(v)), 2) if v else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("render", nargs="?"); ap.add_argument("--mask", default=None)
    ap.add_argument("--out", default=str(ROOT / "results/realistic/gamut.json"))
    a = ap.parse_args()
    res = {}
    for f in sorted(glob.glob(str(REF / "*.jpg"))):
        if "fly-around__01_" in f:                               # то же фото, что iss056e201046
            continue
        u8 = np.asarray(Image.open(f).convert("RGB")); Lab = lab(u8); bg, st, kind = masks(u8, Lab)
        if "iss023e" in f or "sts112" in f:                      # на этих фото объект — шаттл / другой вид: только фон
            st = None
        r = dict(kind=kind)
        if bg is not None and bg.sum() > 2000:
            r["bg"] = bg_stats(u8, Lab, bg)
        if st is not None and st.sum() > 2000:
            r["station"] = st_stats(u8, Lab, st)
        res[Path(f).stem] = r


    BGK = ("L_med", "C_med", "C_p90", "colourful", "frac_C20", "water_hue", "water_C", "water_L", "cloud_L", "cloud_b", "frac_cloud", "cloud_L90", "L_p5")
    summ = {"NASA фон: Земля сверху (медиана по фото)": {k: agg(res, "bg", k, "earth") for k in BGK},
            "NASA фон: под лимбом (медиана по фото)": {k: agg(res, "bg", k, "space") for k in BGK},
            "NASA станция (медиана по фото)": {k: agg(res, "station", k) for k in ("a_med", "b_med", "C_med", "frac_white92", "L_p50", "L_p99", "grad")}}
    if a.render:
        u8 = np.asarray(Image.open(a.render).convert("RGB")); Lab = lab(u8)
        if a.mask:
            st = np.asarray(Image.open(a.mask).convert("L")) > 127
            bg = ~st
            summ["рендер фон"] = bg_stats(u8, Lab, bg & (Lab[..., 0] > 3)); summ["рендер станция"] = st_stats(u8, Lab, binary_erosion(st, iterations=1))
        else:
            bg, _, _ = masks(u8, Lab); summ["рендер фон (рамка)"] = bg_stats(u8, Lab, bg)
    for k, v in summ.items():
        print(k, v)
    for k, r in res.items():
        print(" ", k, r["kind"], r.get("bg", {}).get("C_med"), r.get("bg", {}).get("water_hue"), r.get("station", {}).get("b_med"), r.get("station", {}).get("frac_white92"))
    Path(a.out).write_text(json.dumps(dict(summary=summ, per_photo=res), ensure_ascii=False, indent=1))
