"""«Как снял бы настоящий спутник ДЗЗ»: фотореалистичный рендер объекта, пропущенный через съёмочную цепочку
push-broom камеры — то, что реально ожидать на снимке.

  python scripts/satphoto.py ISS_20261118T222808 [--sensor vhr|s2] [--gsd 0.5] [--spp 128]

Цепочка (в линейной яркости, до тонирования):
  1. каждая полоса снимает объект в СВОЙ момент: копия объекта в канале сдвинута на v_видимая·Δt_полосы, земля —
     совмещена (главный признак движущихся объектов на снимках со спутников; самолёты на Sentinel-2 — «радуга»);
  2. смаз за время накопления строки (TDI) вдоль видимого движения: |v|·τ;
  3. оптика: размытие (гаусс по MTF на частоте Найквиста), выборка в пиксель камеры;
  4. pan-sharpening (vhr): чёткий панхроматический канал в момент t_pan + цветные каналы с шагом ×4 в свои моменты;
     слияние по Брови: MS↑ × PAN / I(MS↑) — там, где объект есть в PAN, но не в MS, он серый; где в MS, но не в PAN —
     цветной «призрак» без деталей;
  5. шум (дробовой + считывания, ОСШ ~100 при средней яркости), АЦП 11 бит, насыщение бликов;
  6. повышение резкости поставщика (MTFC, нерезкое маскирование — ореолы у кромок) и JPEG.
Пресеты:
  s2  — Sentinel-2: 10 м, R/G/B сняты в моменты своих полос этого пролёта (настоящая геометрия), без PAN;
  vhr — коммерческая камера высокого разрешения (PAN 0,5 м, MS 2 м): MS отстают от PAN на 0,13 с, внутри MS полосы
        разнесены на 5 мс (ПРЕДПОЛОЖЕНИЕ по порядку величины; у WorldView-2 линейки MS1 и MS2 разнесены на ~0,26 с,
        PAN между ними) — параметры --lag-ms, --lag-band.
Земля — L2A той же сцены (10 м → EDSR ×4 → 2,5 м): мельче 2,5 м деталей земли нет, это предел исходных данных.
"""
import argparse, glob, io, json, math, pickle, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--sensor", choices=["vhr", "s2"], default="vhr")
ap.add_argument("--gsd", type=float, default=0.5, help="пиксель PAN на земле, м (vhr)"); ap.add_argument("--spp", type=int, default=128)
ap.add_argument("--lag-ms", type=float, default=0.13, help="отставание MS от PAN, с (vhr)")
ap.add_argument("--lag-band", type=float, default=0.005, help="шаг между полосами внутри MS, с (vhr)")
ap.add_argument("--tau", type=float, default=0.003, help="время накопления строки (TDI), с")
ap.add_argument("--W", type=int, default=1600); ap.add_argument("--H", type=int, default=1000)
ap.add_argument("--work", default="/tmp/realistic_work"); ap.add_argument("--out", default=str(ROOT / "results/satphoto"))
a = ap.parse_args()
sys.argv = [sys.argv[0], a.name]
import realistic_view as RV
import hd_models as HDM
import flyby_video as FV
from s2sat import geometry as G, imagery as I
from s2sat.orbits import dt_from_jd

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
rng = np.random.default_rng(1)

# ------------------------------------------------------------------ сцена (как в flyby_variants.setup)
e_f = sorted(glob.glob(str(ROOT / f"results/found*/{a.name}.json"))) + sorted(glob.glob(str(ROOT / f"results/events_*/{a.name}.json")))
x = json.loads(Path(e_f[0]).read_text()); e, r = x["event"], x["result"]
rc = pickle.loads((ROOT / "results/shape" / f"{a.name}.pkl").read_bytes()); epsg = int(r["epsg"])
sen, orb = RV.choose_orbits(e, rc, None)
b0 = next((b for b in ("green", "red", "blue", "nir") if b in rc["bands"]), next(iter(rc["bands"])))
db = rc["bands"][b0]; jd0 = float(db["jd"])
geo = RV.frame_geometry(sen, orb, jd0, epsg)
geo_e = RV.frame_geometry(sen, orb, jd0, epsg, inertial=False)
parts, _, smooth = HDM.parts_for(a.name, geo["sun"], int(e.get("cat", 0)))
work = Path(a.work) / f"{a.name}_sat"; work.mkdir(parents=True, exist_ok=True)
Vb = HDM.all_vertices(parts); shapes = HDM.mitsuba_shapes(parts, work / "hd", smooth=smooth)
R_ie = geo_e["A"] @ geo["A"].T
its = I.items_around(e["lon"], e["lat"], dt_from_jd(e["jd"]), e["sent"][-1], d=1.0); its.sort(key=lambda it: it.id != r.get("item"))
path, trans = RV.rayleigh(e["sun_el"]); mus = math.sin(math.radians(e["sun_el"]))
toL = lambda rho: (np.clip(rho, 0, 1.5) * trans + path) * mus
pos = {b: np.asarray(d.get("meas", d["p0"])[:2] if d.get("meas") else d["p0"], float) for b, d in rc["bands"].items()}
tb = {b: (float(d["jd"]) - jd0) * 86400.0 for b, d in rc["bands"].items()}
vapp = np.asarray(db.get("vapp", geo["vG"]), float)                          # видимая скорость объекта на земле, м/с


def object_sprite(b, rg):
    """Рендер модели, как её записал бы сканер полосы b (ортографическая камера вдоль нуль-вектора J_b), спрайт в
    пикселях rg м на земле, предумноженный RGB + альфа (линейная яркость)."""
    d = rc["bands"][b]; J = d["J"] / 1000.0 @ R_ie
    n = np.linalg.svd(J)[2][2]; n = n if n @ geo["los"] > 0 else -n
    right, up, A2b, Sb = RV.camera_basis(J, n)
    proj = Vb - np.outer(Vb @ n, n); ext = float(np.max(np.abs(np.c_[proj @ right, proj @ up]))) + 2.0
    pix = rg / float(Sb.max()) / 2; npx = int(math.ceil(2 * ext / pix)) + 8
    obj = RV.render_object(Vb, None, None, geo["sun"], n, right, up, pix, npx, np.array([0.08, 0.08, 0.09]), geo["alt"], a.spp,
                           work / f"sp_{b}_{rg:.2f}", shapes=shapes)
    return FV.make_sprite(obj, npx, pix, A2b, rg, np.zeros(2), 0.0)


def place(canvas, sp, ch, cx, cy, k_smear):
    """Объект канала ch в кадр (в пикселях), со смазом накопления."""
    sp = RV.blur(sp, k_smear)
    res = FV.paste(canvas[..., ch:ch + 1].repeat(3, -1), sp, cx, cy)
    if res:
        a0, a1, b0_, b1, win = res; canvas[a0:a1, b0_:b1, ch] = win[..., ch]


def ground(bb, rg):
    rho = FV.ground_layer(its, epsg, rc, (bb[0] - 300, bb[1] - 300, bb[2] + 300, bb[3] + 300), 10.0)
    L = toL(rho); Lsr = RV.super_res(L, float(np.percentile(L, 99.9) * 1.25))          # 2,5 м
    Hn, Wn = int(round((bb[3] - bb[1]) / rg)), int(round((bb[2] - bb[0]) / rg))
    jj, ii = np.meshgrid(np.arange(Wn), np.arange(Hn))
    gx = (bb[0] + (jj + 0.5) * rg - (bb[0] - 300)) / 2.5 - 0.5; gy = ((bb[3] + 300) - (bb[3] - (ii + 0.5) * rg)) / 2.5 - 0.5
    return np.stack([map_coordinates(Lsr[..., c], [gy, gx], order=3, mode="nearest") for c in range(3)], -1)


def sensor_noise(img, full, bits=11, snr=100.0):
    """Дробовой шум + считывания, АЦП bits, насыщение на full (линейные единицы)."""
    mean = float(np.median(img)); k = (snr ** 2) / max(mean, 1e-6)           # электронов на единицу яркости
    e_ = rng.poisson(np.clip(img, 0, None) * k) + rng.normal(0, 8.0, img.shape)
    q = np.clip(e_ / k, 0, full); step = full / (2 ** bits - 1)
    return np.round(q / step) * step


def mtfc(img, amount=0.7, radius=1.2):
    """Повышение резкости поставщика (нерезкое маскирование) — ореолы у кромок."""
    return img + amount * (img - np.stack([gaussian_filter(img[..., c], radius) for c in range(img.shape[-1])], -1))


def jpeg(u8, q=85):
    buf = io.BytesIO(); Image.fromarray(u8).save(buf, "JPEG", quality=q); return np.array(Image.open(io.BytesIO(buf.getvalue())))


# ------------------------------------------------------------------ съёмка
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
BG = {"red": 0, "green": 1, "blue": 2}
if a.sensor == "vhr":
    rg = a.gsd; rgm = 4 * rg
    t_pan = 0.0
    t_ch = {"blue": -a.lag_ms - a.lag_band, "green": -a.lag_ms, "red": -a.lag_ms + a.lag_band}
    # кадр: объект в PAN по центру; MS-копии сдвинуты на v·Δt (может быть далеко — кадр расширяется, чтобы их показать)
    c0 = pos[b0]
    shifts = {b: vapp * t for b, t in t_ch.items()}
    span = max(np.abs(np.array(list(shifts.values()))).max(0).max(), 60.0)
    halfW = max(a.W * rg / 2, span + 80.0); halfH = max(a.H * rg / 2, 80.0)
    bb = (c0[0] - halfW, c0[1] - halfH, c0[0] + halfW, c0[1] + halfH)
    Gp = ground(bb, rg)                                   # земля на сетке PAN
    print(f"{a.name}: видимая скорость объекта {np.hypot(*vapp):.0f} м/с; MS отстают на {a.lag_ms:.2f} с → цветной «призрак» в "
          f"{np.hypot(*vapp) * a.lag_ms:.0f} м от объекта; смаз за {a.tau * 1000:.1f} мс = {np.hypot(*vapp) * a.tau:.1f} м", flush=True)
    sp = object_sprite(b0, rg)
    ksm = RV.line_kernel(vapp / rg * a.tau)
    # PAN: яркость = средняя по R, G, B (широкая полоса), объект в момент t_pan
    pan_lin = Gp.copy()
    for ch in range(3):
        place(pan_lin, sp, ch, (c0[0] - bb[0]) / rg, (bb[3] - c0[1]) / rg, ksm)
    pan = pan_lin.mean(-1)
    # MS: каждый канал — объект в свой момент, на сетке PAN, затем грубее в 4 раза (интеграл по пикселю MS)
    ms = Gp.copy()
    for b, ch in BG.items():
        p = c0 + shifts[b]; place(ms, sp, ch, (p[0] - bb[0]) / rg, (bb[3] - p[1]) / rg, ksm)
    f = int(round(rgm / rg)); Hn, Wn = (ms.shape[0] // f) * f, (ms.shape[1] // f) * f
    ms_c = ms[:Hn, :Wn].reshape(Hn // f, f, Wn // f, f, 3).mean((1, 3))
    # оптика и шум — на родных сетках
    pan = gaussian_filter(pan, 0.6); ms_c = np.stack([gaussian_filter(ms_c[..., c], 0.6) for c in range(3)], -1)
    full = float(np.percentile(pan, 99.5) * 2.2)
    pan = sensor_noise(pan[..., None], full)[..., 0]; ms_c = sensor_noise(ms_c, full)
    # pan-sharpening по Брови
    ms_up = np.stack([map_coordinates(ms_c[..., c], np.meshgrid((np.arange(Hn) + 0.5) / f - 0.5, (np.arange(Wn) + 0.5) / f - 0.5, indexing="ij"),
                                      order=3, mode="nearest") for c in range(3)], -1)
    I_ = ms_up.mean(-1, keepdims=True)
    fused = ms_up * (pan[:Hn, :Wn, None] / np.maximum(I_, 1e-4))
    img = mtfc(fused)
    clean = pan_lin[:Hn, :Wn].copy()
    for ch in range(3):                                      # «идеальная» картинка для сравнения: всё в один момент
        pass
else:   # s2: 10 м, R/G/B в моменты своих полос этого пролёта
    rg = 10.0
    P = np.array([pos[b] for b in BG if b in pos]); cen = (P.min(0) + P.max(0)) / 2
    half = max(np.ptp(P, 0).max() / 2 + 400, a.W * rg / 2 / 2)
    bb = (cen[0] - half, cen[1] - half * a.H / a.W, cen[0] + half, cen[1] + half * a.H / a.W)
    Gp = ground(bb, 2.5)
    canvas = Gp.copy()
    for b, ch in BG.items():
        if b not in pos:
            continue
        sp = object_sprite(b, 2.5); ksm = RV.line_kernel(np.asarray(rc["bands"][b].get("vapp", vapp)) / 2.5 * a.tau)
        place(canvas, sp, ch, (pos[b][0] - bb[0]) / 2.5, (bb[3] - pos[b][1]) / 2.5, ksm)
    Hn, Wn = (canvas.shape[0] // 4) * 4, (canvas.shape[1] // 4) * 4
    img = canvas[:Hn, :Wn].reshape(Hn // 4, 4, Wn // 4, 4, 3).mean((1, 3))
    img = np.stack([gaussian_filter(img[..., c], 0.5) for c in range(3)], -1)
    full = float(np.percentile(img, 99.5) * 2.2); img = sensor_noise(img, full, bits=12)
expo = float(np.clip(0.18 / np.median(img @ np.array([0.2126, 0.7152, 0.0722])), 1.0, 8.0))
u8 = (FV.tone(np.clip(img, 0, None), expo) * 255 + 0.5).astype(np.uint8)
u8 = jpeg(u8, 85)
tag = f"{a.name}_{a.sensor}" + (f"_{a.gsd:g}m" if a.sensor == "vhr" else "")
Image.fromarray(u8).save(out / f"{tag}.png")
# крупный фрагмент вокруг объекта (vhr): объект в PAN и цветные «призраки»
if a.sensor == "vhr":
    cy, cx = int(round((bb[3] - c0[1]) / rg)), int(round((c0[0] - bb[0]) / rg))
    hh, ww = min(300, cy, u8.shape[0] - cy), min(500, cx, u8.shape[1] - cx)
    crop = Image.fromarray(u8[cy - hh:cy + hh, cx - ww:cx + ww]).resize((2 * ww * 2, 2 * hh * 2), Image.NEAREST)
    crop.save(out / f"{tag}_crop.png")
json.dump(dict(name=a.name, sensor=a.sensor, gsd=rg, vapp_ms=float(np.hypot(*vapp)), lag_ms=a.lag_ms, lag_band=a.lag_band, tau=a.tau),
          open(out / f"{tag}.json", "w"), ensure_ascii=False, indent=1)
print("готово:", out / f"{tag}.png", flush=True)
