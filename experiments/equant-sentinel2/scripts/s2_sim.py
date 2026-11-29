"""Симуляция кадра Sentinel-2 по рендеру объекта — в настоящей геометрии пролёта, со сверкой с настоящими пикселями.

  python scripts/s2_sim.py ISS_20261118T222808 [--spp 96] [--tau 0.0015]

Что моделируется (в единицах отражения L2A, как у снимка):
  * земля — настоящий снимок, пятна объекта заменены прогнозом фона из других полос (flyby_video.ground_layer);
  * объект — рендер Mitsuba (поза из подгонки, Солнце, свет Земли, материалы), для каждой полосы R/G/B — как его
    записал сканер этой полосы (ортографическая камера вдоль нуль-вектора J_полосы: растяжение и перекос push-broom),
    в точке, где эта полоса его поймала (свой момент съёмки → цветные пятна разнесены);
  * яркость объекта — с поправкой, измеренной по этому же снимку (photometry_check: интегральный контраст);
  * заслонение: пиксель = земля·(1 − α) + объект (α — доля пикселя, закрытая объектом);
  * смаз за время накопления строки τ: относительно сканирования земли, (v_объекта − v_скан)·τ;
  * оптика: гауссово ядро PSF полосы 10 м (σ 4,2 м), выборка в пиксели 10 м на сетке снимка;
  * шум: σ полосы, измеренный на этом снимке.
Сверка: по окну каждого пятна — корреляция «настоящее − фон» с «симуляция − фон» и отношение энергий.
Выход: results/s2_sim/<имя>.png (настоящий | симуляция | разность), <имя>_zoom.png (каждое пятно в своём канале),
<имя>.json (числа).
"""
import argparse, glob, json, math, pickle, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--spp", type=int, default=96)
ap.add_argument("--tau", type=float, default=0.0015, help="время накопления строки 10 м, с"); ap.add_argument("--margin", type=float, default=700.0)
ap.add_argument("--work", default="/tmp/realistic_work"); ap.add_argument("--out", default=str(ROOT / "results/s2_sim"))
a = ap.parse_args()
sys.argv = [sys.argv[0], a.name]
import realistic_view as RV
import hd_models as HDM
import flyby_video as FV
import physdet as PD
from s2sat import geometry as G, imagery as I
from s2sat.orbits import dt_from_jd

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; V_SCAN = 6600.0; SUB = 2.5
e_f = sorted(glob.glob(str(ROOT / f"results/found*/{a.name}.json"))) + sorted(glob.glob(str(ROOT / f"results/events_*/{a.name}.json")))
x = json.loads(Path(e_f[0]).read_text()); e, r = x["event"], x["result"]
rc = pickle.loads((ROOT / "results/shape" / f"{a.name}.pkl").read_bytes()); epsg = int(r["epsg"])
sen, orb = RV.choose_orbits(e, rc, None)
b0 = next(b for b in ("green", "red", "blue") if b in rc["bands"]); jd0 = float(rc["bands"][b0]["jd"])
geo = RV.frame_geometry(sen, orb, jd0, epsg); geo_e = RV.frame_geometry(sen, orb, jd0, epsg, inertial=False)
parts, _, smooth = HDM.parts_for(a.name, geo["sun"], int(e.get("cat", 0)))
work = Path(a.work) / f"{a.name}_s2sim"; work.mkdir(parents=True, exist_ok=True)
Vb = HDM.all_vertices(parts); shapes = HDM.mitsuba_shapes(parts, work / "hd", smooth=smooth)
R_ie = geo_e["A"] @ geo["A"].T
its = I.items_around(e["lon"], e["lat"], dt_from_jd(e["jd"]), e["sent"][-1], d=1.0); its.sort(key=lambda it: it.id != r.get("item"))
psi = G.track_azimuth(sen, jd0); a_hat = np.array([math.sin(psi), math.cos(psi)])
BG = {"red": 0, "green": 1, "blue": 2}; CH = {"red": "R", "green": "G", "blue": "B"}
pos = {b: np.asarray(rc["bands"][b].get("meas") or rc["bands"][b]["p0"], float)[:2] for b in BG if b in rc["bands"]}
phf = ROOT / "results/realistic" / f"photometry_{a.name}.json"
scale = {c: 1.0 for c in "RGB"}
if phf.exists():
    scale = {c: v.get("scale", 1.0) for c, v in json.loads(phf.read_text())["channels"].items()}
vG = np.asarray(geo["vG"], float)


def sprite(b):
    """Объект так, как его записал сканер полосы b, на сетке SUB м на земле (предумноженная яркость + α)."""
    d = rc["bands"][b]; J = d["J"] / 1000.0 @ R_ie
    n = np.linalg.svd(J)[2][2]; n = n if n @ geo["los"] > 0 else -n
    right, up, A2b, Sb = RV.camera_basis(J, n)
    proj = Vb - np.outer(Vb @ n, n); ext = float(np.max(np.abs(np.c_[proj @ right, proj @ up]))) + 2.0
    pix = SUB / float(Sb.max()) / 3; npx = int(math.ceil(2 * ext / pix)) + 8
    obj = RV.render_object(Vb, None, None, geo["sun"], n, right, up, pix, npx, np.array([0.08, 0.08, 0.09]), geo["alt"], a.spp,
                           work / f"sp_{b}", shapes=shapes)
    return FV.make_sprite(obj, npx, pix, A2b, SUB, np.zeros(2), 0.0), [float(v) for v in Sb]


# окно: все три пятна + поля, на сетке 10 м снимка
P = np.array(list(pos.values())); lo = np.floor((P.min(0) - a.margin) / 10) * 10; hi = np.ceil((P.max(0) + a.margin) / 10) * 10
bb = (lo[0], lo[1], hi[0], hi[1]); H10, W10 = int((bb[3] - bb[1]) / 10), int((bb[2] - bb[0]) / 10)
IM = PD.read_band_region(its, epsg, bb, ["red", "green", "blue"], 10.0)
real = np.stack([IM["red"], IM["green"], IM["blue"]], -1)[:H10, :W10] / 10000.0 - 0.1
gnd = FV.ground_layer(its, epsg, rc, bb, 10.0)[:H10, :W10]
noise = {b: float(rc["bands"][b]["s"]) / 10000.0 for b in BG if b in rc["bands"]}
# мелкая сетка SUB м: земля (бикубика из 10 м — деталей мельче 10 м у земли нет, после выборки они не нужны)
f = int(round(10 / SUB)); Hs, Ws = H10 * f, W10 * f
yy, xx = np.meshgrid((np.arange(Hs) + 0.5) / f - 0.5, (np.arange(Ws) + 0.5) / f - 0.5, indexing="ij")
fine = np.stack([map_coordinates(gnd[..., c], [yy, xx], order=3, mode="nearest") for c in range(3)], -1)
info = {}
rel_v = vG - V_SCAN * a_hat                                                # движение изображения объекта относительно сканирования
# объект каждой полосы — отдельным слоем (вклад = объект − заслонённая земля), чтобы подобрать по снимку то, чего мы
# не знаем: сдвиг пятна (опора ± десятки м), эффективное время накопления (смаз) и множитель яркости; форма — из рендера
# и геометрии сканера, PSF и шум — фиксированы
ground_fine = fine.copy(); objL = {}
for b, ch in BG.items():
    if b not in pos:
        continue
    sp, stretch = sprite(b); sp = sp.copy(); sp[..., :3] *= scale[CH[b]]
    objL[b] = sp; info[b] = dict(stretch=stretch, pos=pos[b].tolist())


def obj_layer(b, ch, tau):
    """Вклад объекта полосы b на мелкой сетке (после PSF), центр — опора."""
    sp = RV.blur(objL[b], RV.line_kernel(rel_v / SUB * tau))
    lay = ground_fine.copy()
    res = FV.paste(lay[..., ch:ch + 1].repeat(3, -1), sp, (pos[b][0] - bb[0]) / SUB, (bb[3] - pos[b][1]) / SUB)
    if res:
        a0, a1, c0_, c1, win = res; lay[a0:a1, c0_:c1, ch] = win[..., ch]
    return gaussian_filter(lay[..., ch] - ground_fine[..., ch], 4.2 / SUB)


def fit_band(b, ch, tau, h=9, smax=64):
    """Лучший сдвиг (до ±smax·SUB м: сначала шагом 10 м, потом ±10 м шагом SUB) и множитель яркости:
    (снимок − фон) ≈ a · вклад, по окну пятна."""
    D = obj_layer(b, ch, tau)
    cx, cy = int((pos[b][0] - bb[0]) / 10), int((bb[3] - pos[b][1]) / 10)
    best = None
    grid = [(dy, dx) for dy in range(-smax, smax + 1, f) for dx in range(-smax, smax + 1, f)]
    for stage in (0, 1):
        if stage == 1:
            _, bx, by = best[0], best[1], best[2]
            grid = [(by + dy, bx + dx) for dy in range(-f, f + 1) for dx in range(-f, f + 1)]
        for dy, dx in grid:
            Ds = np.roll(np.roll(D, dy, 0), dx, 1).reshape(H10, f, W10, f).mean((1, 3))
            cyy, cxx = cy + int(round(dy / f)), cx + int(round(dx / f))
            sl = (slice(max(0, cyy - h), cyy + h + 1), slice(max(0, cxx - h), cxx + h + 1))
            y_ = (real[..., ch] - gnd[..., ch])[sl].ravel(); m_ = Ds[sl].ravel()
            amp = max(0.0, float(m_ @ y_ / max(m_ @ m_, 1e-12))); res_ = float(np.sum((y_ - amp * m_) ** 2) / noise[b] ** 2)
            if best is None or res_ < best[0]:
                best = (res_, dx, dy, amp, sl, Ds)
    return best


taus = [0.0, 0.0003, 0.0006, 0.001, 0.0015]
tot = {}
for tau in taus:
    tot[tau] = sum(fit_band(b, ch, tau)[0] for b, ch in BG.items() if b in pos)
    print(f"   накопление {tau * 1000:.1f} мс (смаз {np.hypot(*rel_v) * tau:.0f} м): невязка {tot[tau]:.0f}", flush=True)
tau_best = min(tot, key=tot.get)
sim = gnd.copy(); fits = {}
for b, ch in BG.items():
    if b not in pos:
        continue
    res_, dx, dy, amp, sl, Ds = fit_band(b, ch, tau_best)
    sim[..., ch] = gnd[..., ch] + amp * Ds
    fits[b] = dict(shift_m=[dx * SUB, -dy * SUB], brightness_x=amp, chi2=res_, window=[sl[0].start, sl[0].stop, sl[1].start, sl[1].stop])
    print(f"   {b:6s}: сдвиг пятна ({dx * SUB:+.0f}, {-dy * SUB:+.0f}) м, множитель яркости {amp:.2f}", flush=True)
# сверка по окнам пятен
stats = {}
for b, ch in BG.items():
    if b not in pos:
        continue
    w_ = fits[b]["window"]; sl = (slice(w_[0], w_[1]), slice(w_[2], w_[3]))
    dr_ = (real[..., ch] - gnd[..., ch])[sl].ravel(); ds_ = (sim[..., ch] - gnd[..., ch])[sl].ravel()
    cor = float(np.corrcoef(dr_, ds_)[0, 1]); en = float(np.sum(ds_ ** 2) / max(np.sum(dr_ ** 2), 1e-12))
    sg = float(np.sum(ds_) / (np.sum(dr_) if abs(np.sum(dr_)) > 1e-9 else np.nan))
    stats[b] = dict(corr=cor, energy_ratio_sim_over_real=en, sum_ratio=sg, noise_refl=noise.get(b), chi2_per_px=fits[b]["chi2"] / len(dr_), **fits[b])
    print(f"   {b:6s}: корреляция пятна симуляция/снимок {cor:+.2f}; невязка на пиксель {fits[b]['chi2'] / len(dr_):.2f} σ²", flush=True)
# картинки: в симуляцию — шум снимка и квантование L2A (сверка выше — без шума)
rng = np.random.default_rng(3); sim_n = sim.copy()
for b, ch in BG.items():
    if b in noise:
        sim_n[..., ch] = np.round((sim[..., ch] + rng.normal(0, noise[b], sim[..., ch].shape) + 0.1) * 10000) / 10000 - 0.1
# картинки
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
lum = np.array([0.2126, 0.7152, 0.0722]); expo = float(np.clip(0.18 / max(np.median(real @ lum), 1e-3), 1.0, 8.0))
def u8(img):
    return (FV.tone(np.clip(img, 0, None), expo) * 255 + 0.5).astype(np.uint8)
sc = max(1, int(round(600 / W10)))
pan = [("настоящий снимок Sentinel-2", u8(real)), ("симуляция по рендеру", u8(sim_n)), ("снимок − симуляция (×4, серый = 0)",
       np.clip(128 + 4 * 255 * (real - sim_n) * expo, 0, 255).astype(np.uint8))]
Wp, Hp = W10 * sc, H10 * sc
canvas = Image.new("RGB", (3 * Wp + 40, Hp + 90), (20, 20, 24)); dr = ImageDraw.Draw(canvas); fnt = ImageFont.truetype(FONT, 18)
for i, (lab, im) in enumerate(pan):
    canvas.paste(Image.fromarray(im).resize((Wp, Hp), Image.NEAREST), (10 + i * (Wp + 10), 60)); dr.text((10 + i * (Wp + 10), 32), lab, font=fnt, fill=(230, 230, 230))
dr.text((10, 6), f"{a.name}: кадр Sentinel-2 10 м (R, G, B сняты в свои моменты — пятна разнесены); "
        + "; ".join(f"{CH[b]}: корр. {s['corr']:+.2f}" for b, s in stats.items()) + f"; накопление {tau_best * 1000:.1f} мс", font=fnt, fill=(255, 255, 255))
canvas.save(out / f"{a.name}.png")
# крупно: каждое пятно в своём канале (настоящий / симуляция)
zs = 12; h = 10; tiles = []
for b, ch in BG.items():
    if b not in pos:
        continue
    w_ = fits[b]["window"]; cy, cx = (w_[0] + w_[1]) // 2, (w_[2] + w_[3]) // 2
    sl = (slice(max(0, cy - h), cy + h + 1), slice(max(0, cx - h), cx + h + 1))
    for lab, src in (("снимок", real), ("симуляция", sim_n)):
        v = src[..., ch][sl]; lo_, hi_ = np.percentile(np.r_[real[..., ch][sl].ravel(), sim[..., ch][sl].ravel()], [1, 99.5])
        g = (np.clip((v - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * 255).astype(np.uint8)
        tint = np.array(FV.BANDC[b]) / 255.0
        tiles.append((f"{FV.BANDN[b]} — {lab}", (g[..., None] * (0.25 + 0.75 * tint)[None, None]).astype(np.uint8)))
tw = (2 * h + 1) * zs
zimg = Image.new("RGB", (2 * tw + 30, len(tiles) // 2 * (tw + 40) + 10), (20, 20, 24)); dz = ImageDraw.Draw(zimg)
for k, (lab, t) in enumerate(tiles):
    X0 = 10 + (k % 2) * (tw + 10); Y0 = 10 + (k // 2) * (tw + 40)
    zimg.paste(Image.fromarray(t).resize((t.shape[1] * zs, t.shape[0] * zs), Image.NEAREST), (X0, Y0 + 26)); dz.text((X0, Y0), lab, font=fnt, fill=(230, 230, 230))
zimg.save(out / f"{a.name}_zoom.png")
json.dump(dict(name=a.name, tau=tau_best, tau_scan=tot, rel_v_ms=rel_v.tolist(), photometry_scale=scale, bands=info, stats=stats), open(out / f"{a.name}.json", "w"),
          ensure_ascii=False, indent=1)
print("готово:", out / f"{a.name}.png", flush=True)
