"""Кадр «как фото облёта NASA»: виртуальная камера в сотнях метров от объекта (как с отходящего корабля), перспектива;
тот же момент, Солнце и поза, что в realistic_view.py (THEORY §23). Внизу — Земля из ТОЙ ЖЕ съёмки Sentinel-2 (все
гранулы пролёта, ~100 м/пкс, облака того момента) на эллипсоиде WGS84; к ней добавлены рэлеевская дымка и ослабление по
реальной геометрии луча камера → земля. Земля — протяжённый источник света: подсвечивает объект снизу своей настоящей
яркостью; за краем снимка — средняя яркость сцены ниже горизонта. Потом — фотоаппарат: экспозиция, ореол бликов,
оптика, хроматизм, виньетирование, шум сенсора, JPEG. Это рендер, не фотография (так и записано в EXIF).

  python scripts/nasa_style.py ISS_20261118T222808 --el 60
"""
import argparse, glob, json, math, pickle, sys, time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--el", type=float, default=70.0, help="камера над горизонтом объекта, °")
ap.add_argument("--az", type=float, default=None, help="азимут камеры от объекта (от севера), °; по умолчанию — в плоскости орбиты (сзади или спереди, как с отходящего корабля), где Земля за объектом покрыта снимком и объект освещён спереди")
ap.add_argument("--dist", type=float, default=None, help="м; по умолчанию 4 размера объекта")
ap.add_argument("--fov", type=float, default=None, help="горизонтальный угол поля зрения, °")
ap.add_argument("--W", type=int, default=1920); ap.add_argument("--H", type=int, default=1080); ap.add_argument("--spp", type=int, default=512)
ap.add_argument("--work", default="/tmp/realistic_work"); ap.add_argument("--out", default=str(ROOT / "results/realistic"))
ap.add_argument("--tag", default="nasa")
a = ap.parse_args()
sys.argv = [sys.argv[0], a.name]
import realistic_view as RV
import hd_models as HDM
from s2sat import geometry as G, orbits as O, imagery as I
from s2sat.orbits import dt_from_jd

WA, WF = 6378.137, 1 / 298.257223563
WE2 = WF * (2 - WF)
# атмосфера между Землёй и камерой (камера выше всей атмосферы, как Sentinel-2): однократное рассеяние
#   рэлей: τ_R(λ) по Бодхейну, λ — эффективные длины волн R, G, B фотокамеры; индикатриса 3/4·(1 + cos²Θ);
#   аэрозоль: τ_a(550) — из того же снимка (слой AOT продукта L2A, медиана по гранулам пролёта), спектр Ангстрёма
#   α = 1, альбедо однократного рассеяния 0,95, индикатриса — двойная Хеньи–Гринстейн (0,9·HG(0,75) + 0,1·HG(−0,4):
#   сильно вперёд, ~0,3 назад; постоянная 1,5 завышала серую дымку в обратном рассеянии в 4–5 раз и съедала синеву);
#   пропускание к поверхности и от неё — диффузное: exp(−(0,52·τ_R + 0,16·τ_a)/μ) (рассеянное вперёд доходит).
LAM_CAM = np.array([0.610, 0.545, 0.465])                                               # мкм, R G B
TAU_R = 0.008569 * LAM_CAM ** -4 * (1 + 0.0113 * LAM_CAM ** -2 + 0.00013 * LAM_CAM ** -4)  # 0,064 0,101 0,193


def hg2(cosT):
    hg = lambda g: (1 - g * g) / (1 + g * g - 2 * g * cosT) ** 1.5
    return 0.9 * hg(0.75) + 0.1 * hg(-0.4)


def path_trans(mus, muv, cosT, tau_a550):
    """Отражение пути (дымка) и двустороннее пропускание, массивы …×3 (R, G, B)."""
    ta = tau_a550 * (LAM_CAM / 0.55) ** -1.0
    mus, muv, cosT = mus[..., None], muv[..., None], cosT[..., None]
    m = 1 / mus + 1 / muv; tt = TAU_R + ta
    sat_ = (1 - np.exp(-tt * m)) / (tt * m)                  # насыщение однократного рассеяния по толщине
    path = (TAU_R * 0.75 * (1 + cosT ** 2) + 0.95 * ta * hg2(cosT)) / (4 * mus * muv) * sat_
    trans = np.exp(-(0.52 * TAU_R + 0.16 * ta) * m)
    return path, trans


def lla_to_ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    N = WA / np.sqrt(1 - WE2 * np.sin(la) ** 2)
    return np.stack([N * np.cos(la) * np.cos(lo), N * np.cos(la) * np.sin(lo), N * (1 - WE2) * np.sin(la)], -1)


def normal_ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def cam_rays(cam, tgt, upv, fovx, W, H, nu=48, nv=27):
    f = tgt - cam; f /= np.linalg.norm(f)
    r = np.cross(f, upv); r /= np.linalg.norm(r); u = np.cross(r, f)
    tx = math.tan(math.radians(fovx) / 2); ty = tx * H / W
    U, Vv = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv))
    d = f[None, None] + U[..., None] * tx * r + Vv[..., None] * ty * u
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def main():
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); work = Path(a.work) / f"{a.name}_{a.tag}"; work.mkdir(parents=True, exist_ok=True)
    evf = sorted(glob.glob(str(ROOT / f"results/found*/{a.name}.json"))) + sorted(glob.glob(str(ROOT / f"results/events_*/{a.name}.json")))
    x = json.loads(Path(evf[0]).read_text()); e, r = x["event"], x["result"]
    rc = pickle.loads((ROOT / "results/shape" / f"{a.name}.pkl").read_bytes())
    epsg = int(r["epsg"]); sen, orb = RV.choose_orbits(e, rc, None)
    band = next((b for b in ("green", "red", "blue", "nir") if b in rc["bands"]), next(iter(rc["bands"])))
    db = rc["bands"][band]; jd = float(db["jd"]); anchor = np.asarray(db["meas"][:2] if db.get("meas") else db["p0"], float)
    geo = RV.frame_geometry(sen, orb, jd, epsg)
    A, sun_b = geo["A"], geo["sun"]
    sun_e = O.sun_ecef([jd])[0]; sun_e = sun_e / np.linalg.norm(sun_e)
    # истинное положение объекта: на луче Sentinel → измеренная точка снимка, на дальности из орбиты
    lon_m, lat_m = G.utm_to_lonlat(anchor[0], anchor[1], epsg)
    Gm = lla_to_ecef(float(np.ravel(lon_m)[0]), float(np.ravel(lat_m)[0]))
    rS = geo["rS"]; rO = rS + geo["rng"] * (Gm - rS) / np.linalg.norm(Gm - rS)
    # модель и поза
    parts, note, smooth_ = HDM.parts_for(a.name, sun_b, int(e.get("cat", 0)))        # модель из каталога, поза — автоматически
    Vall = HDM.all_vertices(parts); size = float(np.ptp(Vall, 0).max())
    dist = a.dist or 4.0 * size
    fov = a.fov or math.degrees(2 * math.atan(0.5 * size / 0.62 / dist))
    # ось «вверх» в точке объекта, восток, север (ECEF)
    up_e = rO / np.linalg.norm(rO); east = np.cross([0, 0, 1.0], up_e); east /= np.linalg.norm(east); north = np.cross(up_e, east)
    up_b = A @ up_e
    items = I.items_around(e["lon"], e["lat"], dt_from_jd(e["jd"]), e["sent"][-1], d=4.0, minutes=8)
    from matplotlib.path import Path as MPath
    polys = []
    for it in items:                                          # контуры данных гранул (не прямоугольники тайлов)
        gm = it.geometry or {}
        rings = [gm["coordinates"][0]] if gm.get("type") == "Polygon" else [p_[0] for p_ in gm.get("coordinates", [])]
        polys += [MPath(np.asarray(rg)[:, :2]) for rg in rings]

    def footprint(az, el):
        h = math.cos(math.radians(az)) * north + math.sin(math.radians(az)) * east
        off_e = (math.cos(math.radians(el)) * h + math.sin(math.radians(el)) * up_e) * dist / 1000.0
        cam_b = A @ off_e * 1000.0
        # «верх» кадра — местная вертикаль, перпендикулярная лучу зрения (cos el·верх − sin el·h); у взгляда в надир
        # (el = 90°) это направление от камеры по горизонтали, без вырождения
        u_b = A @ (math.cos(math.radians(el)) * up_e - math.sin(math.radians(el)) * h)
        d_b = cam_rays(cam_b, np.zeros(3), u_b, fov, a.W, a.H)
        d_e = d_b @ A                                       # тело → ECEF
        rC = rO + off_e
        lam = G.ray_ellipsoid(np.broadcast_to(rC, d_e.shape), d_e)
        P = rC + lam[..., None] * d_e
        ll = np.stack(G.ecef_to_lonlat(P.reshape(-1, 3)), -1) if np.isfinite(lam).all() else None
        return cam_b, rC, off_e, lam, P, ll, u_b

    # настоящие снимки облёта делают с отходящего корабля — он в плоскости орбиты объекта (сзади или спереди, выше):
    # поперечные элементы (ферма, панели) идут поперёк кадра. Азимут — по скорости объекта (ось «вдоль» A[0])
    az_v = math.degrees(math.atan2(float(A[0] @ east), float(A[0] @ north))) % 360
    best = None
    for el, az in [(el_, az_) for el_ in ((a.el,) if a.az is not None else sorted({min(90.0, a.el + d_) for d_ in (0, 10, 20)}))
                   for az_ in ([a.az] if a.az is not None else (az_v, (az_v + 180) % 360))]:
        cam_b, rC, off_e, lam, P, ll, u_b = footprint(az, el)
        if ll is None:
            continue
        lo, la = ll[:, 0], ll[:, 1]
        pts = np.c_[lo, la]; inside = np.zeros(len(pts), bool)
        for pg in polys:
            inside |= pg.contains_points(pts)
        cov = float(inside.mean())
        front = float(off_e @ sun_e / np.linalg.norm(off_e))        # >0 — камера со стороны Солнца
        # полное покрытие важнее всего; затем освещённость спереди и наклон ближе к заданному
        score = 3.0 * min(cov, 0.995) + 0.3 * front - 0.01 * (el - a.el)
        if best is None or score > best[0]:
            best = (score, az, cov, front, el)
    _, az, cov, front, el = best
    cam_b, rC, off_e, lam, P, ll, u_b = footprint(az, el)
    side = "сзади" if abs(((az - az_v + 180) % 360) - 180) > 90 else "спереди"
    print(f"{a.name}: {note}; камера {dist:.0f} м, азимут {az:.0f}° ({side} по орбите), {el:.0f}° над горизонтом, поле зрения {fov:.1f}°; "
          f"Земля в кадре покрыта снимком на {cov * 100:.0f}%, фаза {math.degrees(math.acos(np.clip(front, -1, 1))):.0f}°", flush=True)
    # ---- Земля по правилам перспективы: разрешение в каждой точке — из следа пикселя на земле
    # сетка лучей кадра (cam_rays: 48 × 27) → точки на эллипсоиде → размер пикселя на земле по соседним лучам; тексель
    # вдвое мельче следа (Найквист), но не мельче 10 м (мельче данных Sentinel-2 нет). Земля делится на уровни 10·2^k м:
    # каждая грань сетки Земли получает уровень по требуемому разрешению в своём месте, у уровня — своя текстура; грани
    # не перекрываются. Усреднение внутри пикселя делает рендер (сотни лучей на пиксель) — фильтр по следу пикселя.
    nv_, nu_ = P.shape[:2]
    XY = np.stack([np.ravel(v) for v in G.ecef_to_utm(P.reshape(-1, 3), epsg)], -1).reshape(nv_, nu_, 2)
    sx = (a.W - 1) / (nu_ - 1); sy = (a.H - 1) / (nv_ - 1)
    fx = np.linalg.norm(np.diff(XY, axis=1), axis=-1) / sx; fy = np.linalg.norm(np.diff(XY, axis=0), axis=-1) / sy
    fxp = np.pad(fx, ((0, 0), (0, 1)), mode="edge"); fyp = np.pad(fy, ((0, 1), (0, 0)), mode="edge")
    req = np.clip(np.minimum(fxp, fyp) / 2.0, 10.0, None)                       # м на тексель, по точкам сетки лучей
    X, Y = XY[..., 0].ravel(), XY[..., 1].ravel()
    span = max(X.max() - X.min(), Y.max() - Y.min()); mg = 0.08 * span
    bb = (math.floor((X.min() - mg) / 10) * 10, math.floor((Y.min() - mg) / 10) * 10, math.ceil((X.max() + mg) / 10) * 10, math.ceil((Y.max() + mg) / 10) * 10)
    print(f"  след пикселя на земле: {float(req.min() * 2):.0f}–{float(req.max() * 2):.0f} м (тексели {float(req.min()):.0f}–{float(req.max()):.0f} м)", flush=True)
    lon0, lat0 = G.utm_to_lonlat(np.array([bb[0], bb[2]]), np.array([bb[1], bb[3]]), epsg)
    use = [it for it in items if not (it.bbox[2] < min(lon0) or it.bbox[0] > max(lon0) or it.bbox[3] < min(lat0) or it.bbox[1] > max(lat0))]
    use.sort(key=lambda it: it.properties.get("eo:cloud_cover", 50))
    t1 = time.time()
    import rasterio
    aots = []
    for it in use:                                         # τ аэрозоля 550 нм — слой AOT того же снимка (×0,001)
        try:
            with rasterio.open(it.assets["aot"].href) as ds:
                q = ds.read(1, out_shape=(max(1, ds.height // 32), max(1, ds.width // 32))).astype(float)
            aots += list(q[q > 0].ravel() / 1000.0)
        except Exception:                                  # noqa: BLE001
            pass
    tau_a = float(np.median(aots)) if aots else 0.1
    print(f"  аэрозоль по снимку: τ(550) = {tau_a:.3f} ({len(use)} гранул)", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    from pyproj import Transformer
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from scipy.interpolate import griddata
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)

    def read_level(bbl, res):
        """Отражение земли R, G, B в окне bbl на сетке res м (усреднение пикселей снимка в тексель)."""
        Hm, Wm = int(round((bbl[3] - bbl[1]) / res)), int(round((bbl[2] - bbl[0]) / res))

        def rd(job):
            it, b = job
            lo_, la_ = np.meshgrid(np.linspace(it.bbox[0], it.bbox[2], 5), np.linspace(it.bbox[1], it.bbox[3], 5))
            ux, uy = to_utm.transform(lo_.ravel(), la_.ravel())
            x0, x1 = max(bbl[0], min(ux)), min(bbl[2], max(ux)); y0, y1 = max(bbl[1], min(uy)), min(bbl[3], max(uy))
            if x1 <= x0 or y1 <= y0:
                return None
            c0, c1 = int((x0 - bbl[0]) // res), int(math.ceil((x1 - bbl[0]) / res)); r0, r1 = int((bbl[3] - y1) // res), int(math.ceil((bbl[3] - y0) / res))
            tr = from_origin(bbl[0] + c0 * res, bbl[3] - r0 * res, res, res)
            for k in range(3):
                try:
                    with rasterio.open(it.assets[b].href) as ds:
                        with WarpedVRT(ds, crs=f"EPSG:{epsg}", transform=tr, width=c1 - c0, height=r1 - r0,
                                       resampling=Resampling.average, nodata=0, src_nodata=0) as vrt:
                            return (r0, c0, vrt.read(1).astype(np.float32))
                except Exception:
                    time.sleep(2 * (k + 1))
            return None
        jobs = [(it, b) for b in ("red", "green", "blue") for it in use]
        with ThreadPoolExecutor(8) as ex_:
            wins = list(ex_.map(rd, jobs))
        RGB = []
        for b in ("red", "green", "blue"):
            acc = np.zeros((Hm, Wm), np.float32)
            for (it, bb_), w in zip(jobs, wins):
                if bb_ != b or w is None:
                    continue
                r0, c0, arr = w; h_, w_ = arr.shape
                sub = acc[r0:r0 + h_, c0:c0 + w_]
                sub[...] = np.maximum(sub, arr[:sub.shape[0], :sub.shape[1]])
            RGB.append(acc)
        valid = np.all(np.stack([c > 0 for c in RGB]), 0)
        rho = np.stack(RGB, -1) / 10000.0 - 0.1
        # вне полосы съёмки: продолжение соседней местности (нормированная свёртка), вдали от данных — открытый океан
        # заполнение гладкое по смыслу (масштабы 4–64 км) — считается на сетке ~1 км и интерполируется в тексели
        Hh, Ww = rho.shape[:2]; f_ = max(1, int(round(1000.0 / res))); hc, wc = -(-Hh // f_), -(-Ww // f_)
        pad = ((0, hc * f_ - Hh), (0, wc * f_ - Ww))
        wv_c = np.pad(valid.astype(np.float32), pad).reshape(hc, f_, wc, f_).sum((1, 3))
        rv_c = np.stack([np.pad(np.where(valid, rho[..., c], 0).astype(np.float32), pad).reshape(hc, f_, wc, f_).sum((1, 3)) for c in range(3)], -1)
        fill_c = np.zeros((hc, wc, 3), np.float32); have_c = np.zeros((hc, wc), bool); cres = res * f_
        for sg_m in (4000, 16000, 64000):
            sg = sg_m / cres; den = gaussian_filter(wv_c, sg, mode="nearest"); ok_ = (den > 0.02 * f_ * f_) & ~have_c
            for c in range(3):
                num = gaussian_filter(rv_c[..., c], sg, mode="nearest")
                fill_c[..., c] = np.where(ok_, num / np.maximum(den, 1e-6), fill_c[..., c])
            have_c |= ok_
        fill_c[~have_c] = [0.012, 0.018, 0.035]
        fill = np.stack([zoom(fill_c[..., c], f_, order=1)[:Hh, :Ww] for c in range(3)], -1)
        rho = np.clip(np.where(valid[..., None], rho, fill), 0, 1.2)
        # дымка и ослабление по геометрии луча камера → тексель (грубая сетка → интерполяция)
        Hh, Ww = rho.shape[:2]; ng_ = 24; gy, gx = np.linspace(0, Hh - 1, ng_), np.linspace(0, Ww - 1, ng_)
        GX, GY = np.meshgrid(bbl[0] + (gx + 0.5) * res, bbl[3] - (gy + 0.5) * res)
        lo, la = G.utm_to_lonlat(GX.ravel(), GY.ravel(), epsg)
        Pg = lla_to_ecef(np.asarray(lo), np.asarray(la)); ng = normal_ecef(np.asarray(lo), np.asarray(la))
        vdir = rC - Pg; vdir /= np.linalg.norm(vdir, axis=1, keepdims=True)
        mus = np.clip(ng @ sun_e, 0.02, 1); muv = np.clip(np.sum(ng * vdir, 1), 0.05, 1); cosT = -(vdir @ sun_e)
        # дымка, пропускание и косинус Солнца плавные — считаются на сетке 24 × 24 и интерполируются в тексели (float32)
        path, trans = path_trans(mus, muv, cosT, tau_a)
        up_ = lambda q: zoom(np.asarray(q, np.float32).reshape(ng_, ng_), (Hh / ng_, Ww / ng_), order=1)[:Hh, :Ww]
        L = rho.astype(np.float32)
        for c in range(3):
            L[..., c] = (L[..., c] * up_(trans[:, c]) + up_(path[:, c])) * up_(mus)
        del rho
        L = np.nan_to_num(L, nan=float(np.nanmedian(L)), posinf=1.0, neginf=0.0)
        return L, valid
    import mitsuba as mi
    mi.set_variant("llvm_ad_rgb")
    # сетка граней Земли и уровень каждой грани
    n = 260
    ex = np.linspace(bb[0], bb[2], n); ey = np.linspace(bb[3], bb[1], n)
    EX, EY = np.meshgrid(ex, ey)
    lo, la = G.utm_to_lonlat(EX.ravel(), EY.ravel(), epsg)
    Pm = lla_to_ecef(np.asarray(lo), np.asarray(la))
    Vg = ((Pm - rO) @ A.T) * 1000.0
    idx = np.arange(n * n).reshape(n, n)
    q = np.c_[idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()]
    cxy = np.c_[(EX[:-1, :-1] + EX[1:, 1:]).ravel() / 2, (EY[:-1, :-1] + EY[1:, 1:]).ravel() / 2]
    rq = griddata(XY.reshape(-1, 2), req.ravel(), cxy, method="linear")
    rq_far = float(req.max()); rq = np.where(np.isfinite(rq), rq, rq_far)          # вне кадра — грубый уровень (только свет)
    lev = np.clip(np.floor(np.log2(rq / 10.0)), 0, 9).astype(int)
    up_ok = None
    earth_shapes = {}; levels = []; Lmean = []
    for k in sorted(set(lev.tolist())):
        res_k = 10.0 * 2 ** k; sel = np.where(lev == k)[0]
        if len(sel) == 0:
            continue
        fx0 = EX[:-1, :-1].ravel()[sel]; fx1 = EX[1:, 1:].ravel()[sel]; fy0 = EY[1:, 1:].ravel()[sel]; fy1 = EY[:-1, :-1].ravel()[sel]
        bbl = (math.floor((min(fx0.min(), fx1.min()) - res_k) / res_k) * res_k, math.floor((min(fy0.min(), fy1.min()) - res_k) / res_k) * res_k,
               math.ceil((max(fx0.max(), fx1.max()) + res_k) / res_k) * res_k, math.ceil((max(fy0.max(), fy1.max()) + res_k) / res_k) * res_k)
        while (bbl[2] - bbl[0]) / res_k > 8192 or (bbl[3] - bbl[1]) / res_k > 8192:     # память: текстура ≤ 8192²
            res_k *= 2
        Lk, vk = read_level(bbl, res_k)
        mi.Bitmap(Lk).write(str(work / f"earth{k}.exr")); Lmean.append(Lk[vk].mean(0) if vk.any() else Lk.reshape(-1, 3).mean(0))
        quads = q[sel]; Fk = np.r_[quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]
        used = np.unique(Fk); remap = -np.ones(n * n, int); remap[used] = np.arange(len(used))
        Vk = Vg[used]; UVk = np.c_[(EX.ravel()[used] - bbl[0]) / (bbl[2] - bbl[0]), (EY.ravel()[used] - bbl[1]) / (bbl[3] - bbl[1])]
        Fk = remap[Fk]
        nz = np.cross(Vk[Fk[:, 1]] - Vk[Fk[:, 0]], Vk[Fk[:, 2]] - Vk[Fk[:, 0]])
        if np.mean(nz @ up_b) < 0:
            Fk = Fk[:, [0, 2, 1]]
        with open(work / f"earth{k}.obj", "w") as fh:
            fh.write("".join(f"v {p_[0]:.2f} {p_[1]:.2f} {p_[2]:.2f}\n" for p_ in Vk))
            fh.write("".join(f"vt {u:.6f} {v:.6f}\n" for u, v in UVk))
            fh.write("".join(f"f {i + 1}/{i + 1} {j + 1}/{j + 1} {kk + 1}/{kk + 1}\n" for i, j, kk in Fk))
        earth_shapes[f"earth{k}"] = {"type": "obj", "filename": str(work / f"earth{k}.obj"), "face_normals": False,
                                     "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": 0.0}},
                                     "emitter": {"type": "area", "radiance": {"type": "bitmap", "filename": str(work / f"earth{k}.exr"), "raw": True}}}
        levels.append(dict(res_m=res_k, faces=int(len(sel)), texture=[int(Lk.shape[1]), int(Lk.shape[0])]))
        print(f"  Земля, уровень {res_k:.0f} м: граней {len(sel)}, текстура {Lk.shape[1]}×{Lk.shape[0]}", flush=True)
    print(f"  Земля: {len(use)} гранул, {time.time() - t1:.0f} с", flush=True)
    res = [lv["res_m"] for lv in levels]
    L_env = np.mean(np.array(Lmean), 0)
    T = mi.ScalarTransform4f
    shapes = HDM.mitsuba_shapes(parts, work / "obj", smooth=smooth_)
    Hh2, Wh2 = 128, 256
    elv = 90.0 - (np.arange(Hh2) + 0.5) * 180.0 / Hh2
    dip = math.degrees(math.acos(6371.0 / np.linalg.norm(rO)))
    env = np.zeros((Hh2, Wh2, 3), np.float32); env[elv < -dip] = L_env
    # +Y карты окружения → «вверх» объекта (в осях тела)
    yb = up_b / np.linalg.norm(up_b); xb = np.cross(yb, [0, 0, 1.0] if abs(yb[2]) < 0.9 else [1.0, 0, 0]); xb /= np.linalg.norm(xb); zb = np.cross(xb, yb)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = xb, yb, zb
    scene = {"type": "scene", "integrator": {"type": "path", "max_depth": 7},
             "sensor": {"type": "perspective", "fov": fov, "fov_axis": "x", "near_clip": 0.5, "far_clip": 3.0e6,
                        "to_world": T().look_at(origin=list(cam_b), target=[0, 0, 0], up=list(u_b)),
                        "film": {"type": "hdrfilm", "width": a.W, "height": a.H, "rfilter": {"type": "gaussian"}},
                        "sampler": {"type": "multijitter", "sample_count": a.spp}},
             "sun": {"type": "directional", "direction": list(-sun_b), "irradiance": {"type": "rgb", "value": math.pi}},
             "sky": {"type": "envmap", "bitmap": mi.Bitmap(env), "to_world": T(M.tolist())},
             }
    scene.update(earth_shapes)
    scene.update(shapes)
    t1 = time.time()
    img = np.array(mi.render(mi.load_dict(scene)), dtype=np.float32)[..., :3]
    nbad = int((~np.isfinite(img)).sum())
    if nbad:
        print(f"  ВНИМАНИЕ: {nbad} нечисловых пикселей рендера — заменены нулём", flush=True)
        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  рендер {a.W}×{a.H}, {a.spp} выборок: {time.time() - t1:.0f} с", flush=True)
    np.save(Path(a.out) / f"{a.name}_{a.tag}_linear.npy", img.astype(np.float16))    # линейный кадр — для подбора фотоаппарата без повторного рендера
    # маска объекта (для сравнения цвета станции и фона с настоящими фото): тот же кадр, только объект, глубина > 0
    msc = {k: v for k, v in scene.items() if k not in ("sun", "sky") and not k.startswith("earth")}
    msc["integrator"] = {"type": "aov", "aovs": "dd.y:depth"}
    msc["sensor"] = dict(scene["sensor"], film=dict(scene["sensor"]["film"], rfilter={"type": "box"}), sampler={"type": "independent", "sample_count": 4})
    dep = np.array(mi.render(mi.load_dict(msc)), dtype=np.float32)[..., 0]
    from PIL import Image as _Im
    _Im.fromarray(((dep > 0) * 255).astype(np.uint8)).save(Path(a.out) / f"{a.name}_{a.tag}_mask.png")
    jpg = camera_photo(img)
    fn = out / f"{a.name}_{a.tag}.jpg"
    from PIL import Image
    im = Image.fromarray(jpg)
    ex = im.getexif(); ex[0x010E] = "Ocellus render, virtual camera (not a photograph): Sentinel-2 Earth, NASA/satvis 3D model"
    ex[0x0131] = "Mitsuba 3"
    im.save(fn, quality=92, exif=ex)
    meta = dict(name=a.name, note=note, dist_m=dist, fov_deg=fov, az_deg=az, az_velocity_deg=az_v, el_deg=el, coverage=cov, earth_res_m=res, earth_levels=levels, aot550=tau_a,
                lens_mm_fullframe=round(36 / (2 * math.tan(math.radians(fov) / 2))), file=fn.name)
    (out / f"{a.name}_{a.tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"  → {fn.name}  (≈ {meta['lens_mm_fullframe']} мм на полном кадре), всего {time.time() - t0:.0f} с", flush=True)
    import shutil
    shutil.rmtree(work, ignore_errors=True)                     # текстура Земли и сетки — сотни МБ на объект


def camera(lin, Lground, seed=1):
    """Цифровая зеркальная камера: экспозиция по Земле, ореол ярких бликов, оптика, хроматизм, виньетирование,
    шум сенсора (фотонный + считывания), плёночная кривая, лёгкая резкость камеры, sRGB."""
    rng = np.random.default_rng(seed)
    lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722])
    k = 0.22 / max(float(np.median(lum(Lground))), 1e-4)
    x = lin * k
    # ореол: только то, что ярче белого
    hi = np.clip(x - 1.0, 0, None)
    glow = sum(w * np.stack([gaussian_filter(hi[..., c], s) for c in range(3)], -1) for s, w in ((2.0, 0.10), (8.0, 0.05), (32.0, 0.03)))
    x = x + glow
    # оптика: размытие ~0.7 пкс, поперечный хроматизм ±0.08 %, виньетирование 15 % в углах
    H, W = x.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); cy, cx = (H - 1) / 2, (W - 1) / 2
    for c, s in ((0, 1.0008), (2, 0.9992)):
        x[..., c] = map_coordinates(x[..., c], [cy + (yy - cy) / s, cx + (xx - cx) / s], order=1, mode="nearest")
    x = np.stack([gaussian_filter(x[..., c], 0.7) for c in range(3)], -1)
    r2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / (cy ** 2 + cx ** 2)
    x *= (1 - 0.15 * r2)[..., None]
    # сенсор: ~6000 фотоэлектронов на «белое», шум считывания 0.0015
    x = np.clip(x, 0, None)
    x = x + rng.standard_normal(x.shape).astype(np.float32) * np.sqrt(x / 6000.0 + 0.0015 ** 2)
    y = RV.srgb(RV.aces(np.clip(x, 0, None)))
    # резкость камеры (нерезкая маска) и лёгкая насыщенность
    bl = np.stack([gaussian_filter(y[..., c], 1.2) for c in range(3)], -1)
    y = np.clip(y + 0.35 * (y - bl), 0, 1)
    g = y.mean(-1, keepdims=True); y = np.clip(g + 1.06 * (y - g), 0, 1)
    return (y * 255 + 0.5).astype(np.uint8)


# фотоаппарат, откалиброванный по фото облёта ISS-56 на объектах с известной физикой (облака Sentinel-2, глубокий
# океан по модели атмосферы; scripts/camera_fit.py → results/realistic/camera_fit.json): γ 0,66 — диапазон сжат
# (у NASA вода L* ~43 при облаках ~81), засветка 5 %, насыщенность ~1 (без усиления), баланс белого близок к дневному
CAM = dict(white=0.827, mid_gain=1.0, contrast=0.665, sat=0.98, wb_b=1.047, wb_r=0.888, veil=0.05)


def camera_photo(lin, Lground=None, seed=1, P=None, as_float=False):
    """Фотоаппарат как у настоящих снимков облёта (зеркалка, дневной баланс): экспозиция по ЯРКОМУ — 99,5-й процентиль
    (белые модули, облака) у верха шкалы, как при съёмке освещённого объекта (по медиане Земли океан пересвечивался:
    у нас (114,140,162), у NASA (67,88,128)); тон-кривая с сохранением оттенка (без обесцвечивания ACES); насыщенность и
    контраст — как у фото NASA. Затем те же оптика, хроматизм, виньетирование, шум, резкость."""
    P = dict(CAM, **(P or {})); rng = np.random.default_rng(seed)
    x = lin * np.array([P["wb_r"], 1.0, P["wb_b"]], np.float32)
    k = exposure(lin, P)
    x = x * k
    x = x + P.get("veil", 0.0) * x.reshape(-1, 3).mean(0)          # засветка: рассеянный свет кадра (иллюминатор, объектив)
    hi = np.clip(x - 1.0, 0, None)                                       # ореол: только то, что ярче белого
    glow = sum(w * np.stack([gaussian_filter(hi[..., c], s_) for c in range(3)], -1) for s_, w in ((2.0, 0.10), (8.0, 0.05), (32.0, 0.03)))
    x = x + glow
    H, W = x.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); cy, cx = (H - 1) / 2, (W - 1) / 2
    for c, s_ in ((0, 1.0008), (2, 0.9992)):
        x[..., c] = map_coordinates(x[..., c], [cy + (yy - cy) / s_, cx + (xx - cx) / s_], order=1, mode="nearest")
    x = np.stack([gaussian_filter(x[..., c], 0.45) for c in range(3)], -1)
    r2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / (cy ** 2 + cx ** 2)
    x *= (1 - 0.12 * r2)[..., None]
    x = np.clip(x, 0, None); x = x + rng.standard_normal(x.shape).astype(np.float32) * np.sqrt(x / 6000.0 + 0.0015 ** 2)
    x = np.clip(x, 0, None)
    y = tone_curve(x, P)
    bl = np.stack([gaussian_filter(y[..., c], 1.2) for c in range(3)], -1)
    y = np.clip(y + 0.35 * (y - bl), 0, 1)
    y = saturate(y, P)
    return y if as_float else (y * 255 + 0.5).astype(np.uint8)


def _lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def exposure(lin, P):
    """Множитель экспозиции: 99,5-й процентиль яркости кадра (после баланса белого) → P['white']."""
    x = lin * np.array([P["wb_r"], 1.0, P["wb_b"]], np.float32)
    return P["white"] / max(float(np.percentile(_lum(x), 99.5)), 1e-6) * P["mid_gain"]


def tone_curve(x, P):
    """Тон: яркость в степени γ = P['contrast'] (наклон в логарифмах: < 1 — диапазон сжат, тени приподняты; по фото
    NASA вода/облака ≈ 0,54) и мягкий срез к белому выше 0,8; оттенок сохраняется. На входе — линейный
    экспонированный RGB (белое — 1), на выходе sRGB 0..1."""
    Y = np.maximum(_lum(x), 1e-6)
    Yg = Y ** P["contrast"]
    Yt = np.where(Yg < 0.8, Yg, 0.8 + 0.2 * np.tanh((Yg - 0.8) / 0.2))
    return RV.srgb(np.clip(x * (Yt / Y)[..., None], 0, 1))


def saturate(y, P):
    g = y.mean(-1, keepdims=True)
    return np.clip(g + P["sat"] * (y - g), 0, 1)


def camera_pixel(L, k, P, mean_x=0.0):
    """Цвет ровного участка с линейной яркостью L (…×3) при экспозиции k — без оптики и шума (для калибровки);
    mean_x — средний экспонированный RGB кадра (для засветки)."""
    x = np.asarray(L, np.float32) * np.array([P["wb_r"], 1.0, P["wb_b"]], np.float32) * k + P.get("veil", 0.0) * np.asarray(mean_x, np.float32)
    return saturate(tone_curve(x, P), P)


if __name__ == "__main__":
    main()
