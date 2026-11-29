"""Калибровка «фотоаппарата» (nasa_style.camera_photo) по настоящим фото облёта ISS-56 — на объектах, у которых известна
физика, а не «на глаз»:

  • облака — настоящие облака Sentinel-2 в рендере против облаков на фото NASA (L*, b*);
  • глубокий океан — его яркость на верху атмосферы считается той же моделью атмосферы (nasa_style.path_trans) в
    геометрии нашего кадра с отражением чистой океанской воды (πRrs, олиготрофные воды: R 0,002, G 0,007, B 0,028) —
    против воды на фото NASA (L*, C*, оттенок). Наша прибрежная вода (по L2A она светлее и серее) потом выходит такой,
    какая она есть, — под неё не подгоняем;
  • станция — НЕ подгоняется (иначе камера прятала бы ошибки материалов): её числа по маске рендера против станции
    на космосе у NASA (медиана L*, 99-й процентиль, доля почти белых — блики, a*, b*) печатаются как проверка.
Параметры: экспозиция (white), γ тон-кривой (contrast), насыщенность, баланс белого B и R, засветка (veil — доля
средней яркости кадра, рассеянная по всему кадру: иллюминатор, объектив) — 6 чисел на 6 эталонов Земли (облака: медиана
L*, 90-й процентиль L*, b*; вода: L*, C*, оттенок). Засветка поднимает тёмное (вода у NASA L* 40–48, тёмные 5 % фона —
L* ~36) почти не трогая светов; γ одна этого не даёт — она уплощает и света. Подгонка — Левенберг–Марквардт по
невязкам, нормированным на разброс между фото NASA (MAD); якобиан — разностями.

  python scripts/camera_fit.py results/realistic/ISS_20261118T222808_nasa_v5   (берёт _linear.npy, _mask.png, .json)
Пишет results/realistic/camera_fit.json и <кадр>_cam.jpg.
"""
import json, math, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
base = Path(sys.argv[1]); name = base.name.split("_nasa")[0]
sys.argv = [sys.argv[0], name]
import nasa_style as NS
from s2sat import orbits as O
from color_gamut import lab, st_stats

meta = json.loads(base.with_suffix(".json").read_text())
lin = np.load(str(base) + "_linear.npy").astype(np.float32)
mask = np.asarray(Image.open(str(base) + "_mask.png")) > 127
gam = json.loads((ROOT / "results/realistic/gamut.json").read_text())["per_photo"]


def nasa(key, field, kind):
    v = np.array([r[key][field] for r in gam.values() if key in r and r[key].get(field) is not None and r["kind"] == kind], float)
    med = float(np.median(v)); mad = 1.4826 * float(np.median(np.abs(v - med)))
    return med, mad


floor = dict(cloud_L=2.0, cloud_L90=1.5, cloud_b=1.0, water_L=3.0, water_C=2.0, water_hue=4.0, L_p50=3.0, L_p99=1.0, frac_white92=0.03, a_med=1.0, b_med=1.0)
T = {}
for f in ("cloud_L", "cloud_L90", "cloud_b", "water_L", "water_C", "water_hue"):
    m, s = nasa("bg", f, "earth"); T[f] = (m, max(s, floor[f]))
VAL = {}                                                     # станция — не подгоняется, только проверка (материалы)
for f in ("L_p50", "L_p99", "frac_white92", "a_med", "b_med"):
    m, s = nasa("station", f, "space"); VAL[f] = (m, max(s, floor[f]))

# геометрия середины кадра: Солнце по месту и времени события, взгляд — от камеры (азимут, наклон из метаданных)
ev = json.loads(sorted((ROOT / "results").glob(f"found*/{name}.json"))[0].read_text())["event"]
lo, la = math.radians(ev["lon"]), math.radians(ev["lat"])
up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
east = np.cross([0, 0, 1.0], up); east /= np.linalg.norm(east); north = np.cross(up, east)
sun = O.sun_ecef([ev["jd"]])[0]; sun /= np.linalg.norm(sun)
az, el = math.radians(meta["az_deg"]), math.radians(meta["el_deg"])
vdir = math.cos(el) * (math.cos(az) * north + math.sin(az) * east) + math.sin(el) * up
mus, muv, cosT = max(float(up @ sun), 0.02), float(up @ vdir), float(-(vdir @ sun))
path, trans = NS.path_trans(np.array([mus]), np.array([muv]), np.array([cosT]), meta.get("aot550", 0.1))
RHO_DEEP = np.array([0.002, 0.007, 0.028])
L_deep = ((RHO_DEEP * trans[0] + path[0]) * mus).astype(np.float32)
print(f"геометрия: μs {mus:.2f}, μv {muv:.2f}, cosΘ {cosT:.2f}; глубокий океан на верху атмосферы ρ = {(L_deep / mus).round(3)}")

lin_s = lin[::2, ::2]; m_s = mask[::2, ::2]
NAMES = ("white", "contrast", "sat", "wb_b", "wb_r", "veil")


def unpack(th):
    return dict(NS.CAM, white=math.exp(th[0]), contrast=th[1], sat=th[2], wb_b=math.exp(th[3]), wb_r=math.exp(th[4]), veil=th[5])


CLOUD = {}


def measure(P):
    u8 = NS.camera_photo(lin_s, P=P, as_float=True); Lab = lab(u8)
    L, A, B = Lab[..., 0], Lab[..., 1], Lab[..., 2]; C = np.hypot(A, B)
    if "cl" not in CLOUD:                                   # набор облачных пикселей — один раз (иначе невязка ступенчатая)
        CLOUD["cl"] = (~m_s) & (L > 70) & (C < 12)
    cl = CLOUD["cl"]
    st = st_stats(u8, Lab, m_s)
    k = NS.exposure(lin_s, P)
    mx = (lin_s * np.array([P["wb_r"], 1.0, P["wb_b"]], np.float32) * k).reshape(-1, 3).mean(0)
    w = lab(NS.camera_pixel(L_deep[None], k, P, mx))[0]
    return dict(cloud_L=float(np.median(L[cl])) if cl.any() else 50.0, cloud_L90=float(np.percentile(L[cl], 90)) if cl.any() else 60.0,
                cloud_b=float(np.median(B[cl])) if cl.any() else 0.0,
                water_L=float(w[0]), water_C=float(np.hypot(w[1], w[2])), water_hue=float(np.degrees(np.arctan2(w[2], w[1])) % 360),
                L_p50=st["L_p50"], L_p99=st["L_p99"], frac_white92=st["frac_white92"], a_med=st["a_med"], b_med=st["b_med"])


def resid(th):
    m = measure(unpack(th))
    return np.array([(m[f] - T[f][0]) / T[f][1] for f in T])


th0 = np.array([math.log(NS.CAM["white"]), NS.CAM["contrast"], NS.CAM["sat"], 0.0, 0.0, 0.02])
r0 = resid(th0)
# засветка физически ограничена: у объектива с иллюминатором — до ~5 % (без ограничения подгонка уходит в 50 % засветки
# и компенсирует её насыщенностью 1,9 — такой камеры нет; с ограничением χ² 0,4 против 0,1, все эталоны в пределах 1σ)
LO = np.array([math.log(0.3), 0.3, 0.5, -0.5, -0.5, 0.0]); HI = np.array([math.log(3.0), 1.5, 2.5, 0.5, 0.5, 0.05])


def lm(th, r, it=15, h=0.02, lam=1e-2):
    """Левенберг–Марквардт: якобиан разностями (шаг h), затухание λ, границы — проекцией."""
    for _ in range(it):
        J = np.stack([(resid(th + h * e) - r) / h for e in np.eye(len(th))], 1)
        while True:
            step = np.linalg.solve(J.T @ J + lam * np.diag(np.diag(J.T @ J) + 1e-9), -J.T @ r)
            tn = np.clip(th + step, LO, HI); rn = resid(tn)
            if rn @ rn < r @ r:
                th, r, lam = tn, rn, lam / 3; break
            lam *= 4
            if lam > 1e6:
                return th, r
        if np.abs(step).max() < 1e-3:
            break
    return th, r


class _S:
    pass


sol = _S(); sol.x, sol.fun = lm(th0, r0)
P = unpack(sol.x); m = measure(P)
print("эталон NASA и рендер (до → после):")
m0 = measure(unpack(th0))
for f in T:
    print(f"  {f:13s} NASA {T[f][0]:7.2f} ± {T[f][1]:5.2f}   рендер {m0[f]:7.2f} → {m[f]:7.2f}")
print("проверка (не подгонялось) — станция:")
for f in VAL:
    print(f"  {f:13s} NASA {VAL[f][0]:7.2f} ± {VAL[f][1]:5.2f}   рендер {m0[f]:7.2f} → {m[f]:7.2f}")
print("параметры:", {k: round(P[k], 3) for k in NAMES}, f"χ² {float(r0 @ r0):.1f} → {float(sol.fun @ sol.fun):.1f}")
json.dump(dict(params={k: round(P[k], 4) for k in NAMES}, targets={f: T[f] for f in T}, check={f: VAL[f] for f in VAL}, before=m0, after=m, chi2=[float(r0 @ r0), float(sol.fun @ sol.fun)],
               deep_ocean_toa=(L_deep / mus).tolist(), geometry=dict(mus=mus, muv=muv, cosT=cosT)),
          open(ROOT / "results/realistic/camera_fit.json", "w"), ensure_ascii=False, indent=1)
out = Path(str(base) + "_cam.jpg"); Image.fromarray(NS.camera_photo(lin, P=P)).save(out, quality=92)
print("→", out)
