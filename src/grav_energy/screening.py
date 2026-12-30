from __future__ import annotations

import argparse
import csv
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pygmt
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
import rioxarray  # noqa: F401
import xarray as xr

from .compare_icgem import crop_geo_da
from .dem import force_cpt_nan, prep_rio_geo, save_pygmt_nc
from .filters import load_utm_grid
from .geothermal import (
    calc_mwu_p,
    compute_min_dist_km,
    extract_tdr_zero_points_utm,
    fmt_stats,
    load_geothermal_rows,
)
from .io_icgem import load_config
from .plots import compute_mercator_height_cm


def rank_average(arr: np.ndarray) -> np.ndarray:
    """Menghitung peringkat dengan rata-rata untuk nilai kembar."""
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    i = 0
    while i < arr.size:
        j = i
        while j + 1 < arr.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def roc_auc(pos_vals: np.ndarray, bg_vals: np.ndarray) -> float:
    """Menghitung ROC-AUC via statistik Mann-Whitney U tanpa pustaka tambahan."""
    vp = pos_vals[np.isfinite(pos_vals)]
    vb = bg_vals[np.isfinite(bg_vals)]
    if vp.size == 0 or vb.size == 0:
        return float("nan")
    ranks = rank_average(np.concatenate([vp, vb]))
    sum_pos = float(np.sum(ranks[: vp.size]))
    u_stat = sum_pos - vp.size * (vp.size + 1.0) / 2.0
    return float(u_stat / (vp.size * vb.size))


def spearman_r(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Menghitung korelasi peringkat Spearman pada sel valid."""
    valid = mask & np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(valid) < 5:
        return float("nan")
    ra = rank_average(a[valid])
    rb = rank_average(b[valid])
    if np.std(ra) == 0.0 or np.std(rb) == 0.0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def normalize_clipped(
    arr: np.ndarray, ref_mask: np.ndarray, p_lo: float, p_hi: float
) -> tuple[np.ndarray, float, float]:
    """Normalisasi linier [0, 1] berbasis persentil sel referensi daratan fokus."""
    ref_vals = arr[ref_mask & np.isfinite(arr)]
    lo = float(np.percentile(ref_vals, p_lo))
    hi = float(np.percentile(ref_vals, p_hi))
    span = max(hi - lo, 1e-9)
    scaled = np.clip((arr - lo) / span, 0.0, 1.0)
    return scaled, lo, hi


def sample_geo_grid(
    arr: np.ndarray,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
) -> np.ndarray:
    """Interpolasi bilinear pada grid geografis dengan cadangan nearest di tepi pantai."""
    da = (
        xr.DataArray(arr, coords={"y": y_vals, "x": x_vals}, dims=("y", "x"))
        .sortby("y", ascending=True)
        .sortby("x", ascending=True)
    )
    xq = xr.DataArray(lons, dims="pts")
    yq = xr.DataArray(lats, dims="pts")
    lin = np.asarray(da.interp(x=xq, y=yq, method="linear").values, dtype=np.float64)
    if np.any(~np.isfinite(lin)):
        near = np.asarray(da.interp(x=xq, y=yq, method="nearest").values, dtype=np.float64)
        lin = np.where(np.isfinite(lin), lin, near)
    return lin


def capture_rate(pt_vals: np.ndarray, bg_vals: np.ndarray, pct: float = 80.0) -> float:
    """Persentase titik yang masuk ke area skor di atas ambang persentil latar."""
    vp = pt_vals[np.isfinite(pt_vals)]
    vb = bg_vals[np.isfinite(bg_vals)]
    if vp.size == 0 or vb.size == 0:
        return float("nan")
    thr = float(np.percentile(vb, pct))
    return float(np.mean(vp >= thr) * 100.0)


def write_class_cpt(cpt_path: Path, water_rgb: str) -> None:
    """Menulis CPT diskret 4 kelas prioritas skrining awal."""
    lines = [
        "0.5\t232/236/239\t1.5\t232/236/239",
        "1.5\t246/226/156\t2.5\t246/226/156",
        "2.5\t240/148/62\t3.5\t240/148/62",
        "3.5\t184/40/40\t4.5\t184/40/40",
        "B\t232/236/239",
        "F\t184/40/40",
        f"N\t{water_rgb}",
    ]
    cpt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_attribute_summary(rows: list[dict]) -> None:
    """Mencetak ringkasan singkat kolom klstmp, statdikpb, remark, dan titik tepi."""
    print("=== Ringkasan Atribut CSV Panas Bumi (n=49) ===")
    for col in ("klstmp", "statdikpb", "remark"):
        vals = [str(r.get(col) or "").strip() or "(kosong)" for r in rows]
        counts = Counter(vals).most_common(8)
        summary = ", ".join(f"{k}: {v}" for k, v in counts)
        print(f"  {col:<10}: {summary}")

    border = [r for r in rows if r["lon"] < 106.35 or r["lon"] > 108.70]
    if border:
        print("  Titik tepi bbox:")
        for r in sorted(border, key=lambda d: d["lon"]):
            rem = str(r.get("remark") or "").strip() or "(kosong)"
            print(
                f"    - {r['namobj'][:24]:<24} ({r['lon']:7.3f}, {r['lat']:6.3f}) "
                f"| tahap={r['stage']:<11} | remark={rem}"
            )


def run_stratified_screening(
    config_path: Path, csv_path: Path, output_png: Path
) -> None:
    """Menjalankan analisis stratifikasi elevasi dan peta indeks skrining awal."""
    cfg = load_config(config_path)
    crs_geo = cfg["crs"]["geographic"]
    crs_proj = cfg["crs"]["projected"]
    focus_bbox = cfg["study_area"]["focus_bbox"]
    dem_cfg = cfg["dem"]
    scr_cfg = cfg.get("screening", {})

    elev_split_m = float(scr_cfg.get("elev_split_m", 500.0))
    tdr0_decay_km = float(scr_cfg.get("tdr0_decay_km", 10.0))
    p_lo, p_hi = [float(v) for v in scr_cfg.get("norm_percentiles", [5, 95])]
    c1, c2, c3 = [float(v) for v in scr_cfg.get("class_percentiles", [40, 70, 85])]
    w_cfg = scr_cfg.get("weights_screen", {})
    w_screen_raw = (
        float(w_cfg.get("thdr", 0.25)),
        float(w_cfg.get("tdr0", 0.25)),
        float(w_cfg.get("res_neg", 0.25)),
        float(w_cfg.get("elev", 0.25)),
    )
    w_sum = sum(w_screen_raw)
    if w_sum <= 0.0:
        raise ValueError("Jumlah bobot screening.weights_screen harus positif.")
    w_screen = tuple(w / w_sum for w in w_screen_raw)

    source_label = str(dem_cfg.get("source_label", "DEM"))
    altitude_deg = float(dem_cfg.get("altitude_deg", 45.0))
    stem = Path(cfg["icgem"]["input_file"]).stem

    processed_dir = Path("data/processed")
    gis_dir = Path("outputs/gis")
    gis_dir.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    rows = load_geothermal_rows(csv_path)
    print_attribute_summary(rows)

    lons = np.array([r["lon"] for r in rows], dtype=np.float64)
    lats = np.array([r["lat"] for r in rows], dtype=np.float64)
    px_l, py_l = warp_transform(crs_geo, crs_proj, lons.tolist(), lats.tolist())
    px = np.asarray(px_l, dtype=np.float64)
    py = np.asarray(py_l, dtype=np.float64)

    # Muat raster DEM/slope/hillshade dan grid filter gravitasi CSB
    dem_tif = gis_dir / "jabar_dem_utm48s.tif"
    slope_tif = gis_dir / "jabar_dem_slope_utm48s.tif"
    hs_tif = gis_dir / "jabar_dem_hillshade_utm48s.tif"
    for p in (dem_tif, slope_tif, hs_tif):
        if not p.exists():
            raise FileNotFoundError(
                f"Berkas tidak ditemukan: {p}. Jalankan dem.py terlebih dahulu."
            )

    with xr.open_dataset(processed_dir / "jabar_dem_geo.nc") as ds_dem:
        if "elevation" in ds_dem.data_vars:
            da_dem_geo = ds_dem["elevation"].load()
        else:
            vars_no_crs = [v for v in ds_dem.data_vars if v not in {"spatial_ref", "crs"}]
            if not vars_no_crs:
                raise ValueError("Tidak ada variabel elevasi di jabar_dem_geo.nc.")
            da_dem_geo = ds_dem[vars_no_crs[0]].load()
    da_dem_geo = prep_rio_geo(da_dem_geo, crs_geo)
    da_slope_utm = rioxarray.open_rasterio(slope_tif).squeeze("band", drop=True)
    da_hs_utm = rioxarray.open_rasterio(hs_tif).squeeze("band", drop=True)

    da_res_utm = load_utm_grid(processed_dir / f"{stem}_residual_utm.nc", "residual")
    da_thdr_utm = load_utm_grid(processed_dir / f"{stem}_thdr_utm.nc", "thdr")
    da_tdr_utm = load_utm_grid(processed_dir / f"{stem}_tdr_utm.nc", "tdr")
    for da_tmp in (da_res_utm, da_thdr_utm, da_tdr_utm):
        if da_tmp.rio.crs is None:
            da_tmp.rio.write_crs(crs_proj, inplace=True)

    # Kontur TDR = 0 deg pada UTM 48S dengan margin 40 km
    box_lons = [
        float(focus_bbox["lon_min"]),
        float(focus_bbox["lon_max"]),
        float(focus_bbox["lon_min"]),
        float(focus_bbox["lon_max"]),
    ]
    box_lats = [
        float(focus_bbox["lat_min"]),
        float(focus_bbox["lat_min"]),
        float(focus_bbox["lat_max"]),
        float(focus_bbox["lat_max"]),
    ]
    bx_c, by_c = warp_transform(crs_geo, crs_proj, box_lons, box_lats)
    zero_pts = extract_tdr_zero_points_utm(
        da_tdr_utm, min(bx_c), max(bx_c), min(by_c), max(by_c), margin_m=40000.0
    )

    # Proyeksi grid gravitasi ke EPSG:4326 dengan margin 0.1 deg untuk tampilan tepi utuh
    da_res_geo = da_res_utm.rio.reproject(crs_geo, resampling=Resampling.bilinear, nodata=np.nan)
    da_thdr_geo = da_thdr_utm.rio.reproject(crs_geo, resampling=Resampling.bilinear, nodata=np.nan)
    da_tdr_geo = da_tdr_utm.rio.reproject(crs_geo, resampling=Resampling.bilinear, nodata=np.nan)

    da_res_p = prep_rio_geo(crop_geo_da(da_res_geo, focus_bbox, margin_deg=0.1), crs_geo)
    da_thdr_p = prep_rio_geo(crop_geo_da(da_thdr_geo, focus_bbox, margin_deg=0.1), crs_geo).rio.reproject_match(
        da_res_p, resampling=Resampling.bilinear, nodata=np.nan
    )
    da_tdr_p = prep_rio_geo(crop_geo_da(da_tdr_geo, focus_bbox, margin_deg=0.1), crs_geo).rio.reproject_match(
        da_res_p, resampling=Resampling.bilinear, nodata=np.nan
    )
    da_elev_p = da_dem_geo.rio.reproject_match(da_res_p, resampling=Resampling.average, nodata=np.nan)
    da_slope_p = da_slope_utm.rio.reproject_match(da_res_p, resampling=Resampling.average, nodata=np.nan)

    x_g = da_res_p.coords["x"].values.astype(np.float64)
    y_g = da_res_p.coords["y"].values.astype(np.float64)
    lon_2d, lat_2d = np.meshgrid(x_g, y_g)

    g_px, g_py = warp_transform(crs_geo, crs_proj, lon_2d.ravel().tolist(), lat_2d.ravel().tolist())
    g_dist0 = compute_min_dist_km(
        np.asarray(g_px, dtype=np.float64),
        np.asarray(g_py, dtype=np.float64),
        zero_pts,
    ).reshape(lon_2d.shape)

    g_res = da_res_p.values.astype(np.float64)
    g_thdr = da_thdr_p.values.astype(np.float64)
    g_tdr = da_tdr_p.values.astype(np.float64)
    g_elev = da_elev_p.values.astype(np.float64)
    g_slope = da_slope_p.values.astype(np.float64)

    in_focus = (
        (lon_2d >= float(focus_bbox["lon_min"]))
        & (lon_2d <= float(focus_bbox["lon_max"]))
        & (lat_2d >= float(focus_bbox["lat_min"]))
        & (lat_2d <= float(focus_bbox["lat_max"]))
    )
    land_all = np.isfinite(g_elev) & (g_elev >= 0.0) & np.isfinite(g_thdr)
    mask_land = in_focus & np.isfinite(g_elev) & (g_elev > 10.0) & np.isfinite(g_thdr)
    mask_high = mask_land & (g_elev >= elev_split_m)
    mask_low = mask_land & (g_elev < elev_split_m)

    # Ekstraksi nilai pada ke-49 titik (DEM & slope dari raster 250 m, gravitasi dari grid native)
    import rasterio

    coords_xy = list(zip(px.tolist(), py.tolist()))
    with rasterio.open(dem_tif) as src:
        nd = src.nodata
        pts_elev = np.array([v[0] for v in src.sample(coords_xy)], dtype=np.float64)
        if nd is not None and not np.isnan(nd):
            pts_elev = np.where(pts_elev == nd, np.nan, pts_elev)
    with rasterio.open(slope_tif) as src:
        nd = src.nodata
        pts_slope = np.array([v[0] for v in src.sample(coords_xy)], dtype=np.float64)
        if nd is not None and not np.isnan(nd):
            pts_slope = np.where(pts_slope == nd, np.nan, pts_slope)

    pts_res = sample_geo_grid(g_res, x_g, y_g, lons, lats)
    pts_thdr = sample_geo_grid(g_thdr, x_g, y_g, lons, lats)
    pts_tdr = sample_geo_grid(g_tdr, x_g, y_g, lons, lats)
    pts_abs_tdr = np.abs(pts_tdr)
    pts_dist0 = compute_min_dist_km(px, py, zero_pts)

    pt_high = pts_elev >= elev_split_m
    pt_low = pts_elev < elev_split_m
    pt_terp = np.array([r["stage"] == "terpasang" for r in rows], dtype=bool)
    pt_cad = np.array([r["stage"] == "cadangan" for r in rows], dtype=bool)
    pt_sd = np.array([r["stage"] == "sumber_daya" for r in rows], dtype=bool)

    print(f"\n=== Analisis Stratifikasi Elevasi (Batas {elev_split_m:.0f} m) ===")
    print(
        f"Titik panas bumi : tinggi={int(np.sum(pt_high))} | rendah-sedang={int(np.sum(pt_low))} "
        f"(terpasang={int(np.sum(pt_terp))}, cadangan={int(np.sum(pt_cad))}, sumber_daya={int(np.sum(pt_sd))})"
    )
    print(
        f"Sel latar fokus  : total={int(np.sum(mask_land))} (>10 m) | tinggi={int(np.sum(mask_high))} | rendah-sedang={int(np.sum(mask_low))}"
    )

    strat_metrics = [
        ("slope_deg", pts_slope, g_slope, "deg"),
        ("residual_mgal", pts_res, g_res, "mGal"),
        ("thdr_mgal_km", pts_thdr, g_thdr, "mGal/km"),
        ("abs_tdr_deg", pts_abs_tdr, np.abs(g_tdr), "deg"),
        ("dist_tdr0_km", pts_dist0, g_dist0, "km"),
    ]
    for name, p_arr, b_arr, unit in strat_metrics:
        print(f"\n[{name} ({unit})]")
        print(f"  Tinggi (>=500 m) titik : {fmt_stats(p_arr[pt_high])}")
        print(f"  Tinggi (>=500 m) latar : {fmt_stats(b_arr[mask_high])} | p={calc_mwu_p(p_arr[pt_high], b_arr[mask_high])}")
        print(f"  Rendah (<500 m)  titik : {fmt_stats(p_arr[pt_low])}")
        print(f"  Rendah (<500 m)  latar : {fmt_stats(b_arr[mask_low])} | p={calc_mwu_p(p_arr[pt_low], b_arr[mask_low])}")

    print("\n=== Ringkasan per Tahap Pengembangan (SNI 6009:2017) ===")
    for label, smask in (
        ("terpasang", pt_terp),
        ("cadangan", pt_cad),
        ("sumber_daya", pt_sd),
    ):
        print(
            f"  {label:<11} (n={int(np.sum(smask)):>2}) | elev_med={np.nanmedian(pts_elev[smask]):6.0f} m | "
            f"res_med={np.nanmedian(pts_res[smask]):6.1f} mGal | thdr_med={np.nanmedian(pts_thdr[smask]):4.2f} mGal/km | "
            f"dTDR0_med={np.nanmedian(pts_dist0[smask]):4.1f} km | >=500m={int(np.sum(smask & pt_high)):>2}"
        )

    # Bangun komponen normalisasi [0, 1] berbasis statistik daratan focus_bbox
    s_thdr, thdr_lo, thdr_hi = normalize_clipped(g_thdr, mask_land, p_lo, p_hi)
    s_res_neg, rn_lo, rn_hi = normalize_clipped(-g_res, mask_land, p_lo, p_hi)
    s_elev, el_lo, el_hi = normalize_clipped(g_elev, mask_land, p_lo, p_hi)
    s_tdr0 = np.exp(-g_dist0 / tdr0_decay_km)

    print("\n=== Parameter Normalisasi Komponen (Daratan Focus, p05-p95) ===")
    print(f"  S_thdr    : [{thdr_lo:6.2f}, {thdr_hi:6.2f}] mGal/km")
    print(f"  S_res_neg : [{rn_lo:6.2f}, {rn_hi:6.2f}] mGal (dari -residual)")
    print(f"  S_elev    : [{el_lo:6.1f}, {el_hi:6.1f}] m")
    print(f"  S_tdr0    : exp(-dist_tdr0_km / {tdr0_decay_km:.1f} km)")
    print(
        f"  Bobot I_screen : thdr={w_screen[0]:.2f}, tdr0={w_screen[1]:.2f}, "
        f"res_neg={w_screen[2]:.2f}, elev={w_screen[3]:.2f}"
    )

    def build_index(w: tuple[float, float, float, float]) -> np.ndarray:
        idx = w[0] * s_thdr + w[1] * s_tdr0 + w[2] * s_res_neg + w[3] * s_elev
        return np.where(land_all, idx, np.nan)

    g_struct = build_index((0.50, 0.50, 0.00, 0.00))
    g_grav_arc = build_index((0.35, 0.35, 0.30, 0.00))
    g_screen = build_index(w_screen)

    # Identifikasi sel grid unik di focus_bbox yang ditempati titik panas bumi
    occ_mask = np.zeros_like(mask_land, dtype=bool)
    for lo_i, la_i in zip(lons, lats):
        ix = int(np.argmin(np.abs(x_g - lo_i)))
        iy = int(np.argmin(np.abs(y_g - la_i)))
        if mask_land[iy, ix]:
            occ_mask[iy, ix] = True
    n_occ = int(np.sum(occ_mask))

    # Uji sensitivitas lima skema bobot terhadap I_screen
    schemes = [
        ("I_screen (utama)", w_screen),
        ("Fokus struktur", (0.35, 0.35, 0.15, 0.15)),
        ("Fokus vulkanik", (0.15, 0.15, 0.35, 0.35)),
        ("I_grav_arc", (0.35, 0.35, 0.30, 0.00)),
        ("I_struct (murni)", (0.50, 0.50, 0.00, 0.00)),
    ]

    print(f"\n=== Evaluasi Indeks & Uji Sensitivitas Bobot (sel unik berisi titik: {n_occ}/{len(rows)}) ===")
    print(f"  {'Skema':<18} {'Rho':>6} {'AUC_all':>8} {'AUC_unk':>8} {'AUC>=500':>9} {'AUC<500':>8} {'AUC_trp':>8} {'Cap@p80':>8}")
    for s_name, w_vec in schemes:
        arr_i = build_index(w_vec)
        pts_i = sample_geo_grid(arr_i, x_g, y_g, lons, lats)
        rho = spearman_r(arr_i, g_screen, mask_land)
        auc_all = roc_auc(pts_i, arr_i[mask_land])
        auc_unk = roc_auc(arr_i[occ_mask], arr_i[mask_land & ~occ_mask])
        auc_hi = roc_auc(pts_i[pt_high], arr_i[mask_high])
        auc_lo = roc_auc(pts_i[pt_low], arr_i[mask_low])
        auc_trp = roc_auc(pts_i[pt_terp], arr_i[mask_land])
        cap80 = capture_rate(pts_i, arr_i[mask_land], pct=80.0)
        print(
            f"  {s_name:<18} {rho:6.3f} {auc_all:8.3f} {auc_unk:8.3f} "
            f"{auc_hi:9.3f} {auc_lo:8.3f} {auc_trp:8.3f} {cap80:7.1f}%"
        )

    # Klasifikasi 4 kelas prioritas dari I_screen berdasarkan persentil daratan fokus
    screen_ref = g_screen[mask_land & np.isfinite(g_screen)]
    t1, t2, t3 = [float(np.percentile(screen_ref, p)) for p in (c1, c2, c3)]
    g_class = np.full_like(g_screen, np.nan)
    valid_land = land_all & np.isfinite(g_screen)
    g_class[valid_land] = 1.0
    g_class[valid_land & (g_screen >= t1)] = 2.0
    g_class[valid_land & (g_screen >= t2)] = 3.0
    g_class[valid_land & (g_screen >= t3)] = 4.0

    pts_struct = sample_geo_grid(g_struct, x_g, y_g, lons, lats)
    pts_garc = sample_geo_grid(g_grav_arc, x_g, y_g, lons, lats)
    pts_screen = sample_geo_grid(g_screen, x_g, y_g, lons, lats)
    pts_cls = np.ones(len(rows), dtype=int)
    pts_cls[pts_screen >= t1] = 2
    pts_cls[pts_screen >= t2] = 3
    pts_cls[pts_screen >= t3] = 4

    cls_names = {1: "Rendah", 2: "Sedang", 3: "Tinggi", 4: "Sangat Tinggi"}
    print(
        f"\n=== Kelas Prioritas I_screen (ambang p{c1:.0f}={t1:.3f}, p{c2:.0f}={t2:.3f}, p{c3:.0f}={t3:.3f}) ==="
    )
    for k in (4, 3, 2, 1):
        n_all_k = int(np.sum(pts_cls == k))
        n_hi_k = int(np.sum((pts_cls == k) & pt_high))
        n_lo_k = int(np.sum((pts_cls == k) & pt_low))
        n_trp_k = int(np.sum((pts_cls == k) & pt_terp))
        area_pct = float(np.mean(g_class[mask_land] == k) * 100.0)
        print(
            f"  K{k} {cls_names[k]:<13} | luas={area_pct:5.1f}% | titik={n_all_k:>2}/{len(rows)} "
            f"({n_all_k / len(rows) * 100.0:4.1f}%) | >=500m={n_hi_k:>2}, <500m={n_lo_k:>2}, terpasang={n_trp_k:>2}"
        )

    # Simpan CSV hasil stratifikasi dan skor indeks per titik
    out_csv = gis_dir / "jabar_screening_points_stratified.csv"
    out_fields = [
        "idlokpb", "namobj", "lon", "lat", "stage", "regime_elev", "klstmp",
        "temprsv", "statdikpb", "remark", "elev_m", "slope_deg", "residual_mgal",
        "thdr_mgal_km", "tdr_deg", "dist_tdr0_km", "i_struct", "i_grav_arc",
        "i_screen", "kelas_prioritas",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            writer.writerow(
                {
                    "idlokpb": r["idlokpb"],
                    "namobj": r["namobj"],
                    "lon": f"{r['lon']:.5f}",
                    "lat": f"{r['lat']:.5f}",
                    "stage": r["stage"],
                    "regime_elev": "tinggi_>=500m" if pt_high[i] else "rendah_<500m",
                    "klstmp": r["klstmp"],
                    "temprsv": "" if not np.isfinite(r["temprsv"]) else f"{r['temprsv']:.1f}",
                    "statdikpb": r["statdikpb"],
                    "remark": r["remark"],
                    "elev_m": f"{pts_elev[i]:.1f}" if np.isfinite(pts_elev[i]) else "",
                    "slope_deg": f"{pts_slope[i]:.2f}" if np.isfinite(pts_slope[i]) else "",
                    "residual_mgal": f"{pts_res[i]:.2f}",
                    "thdr_mgal_km": f"{pts_thdr[i]:.3f}",
                    "tdr_deg": f"{pts_tdr[i]:.2f}",
                    "dist_tdr0_km": f"{pts_dist0[i]:.2f}",
                    "i_struct": f"{pts_struct[i]:.3f}",
                    "i_grav_arc": f"{pts_garc[i]:.3f}",
                    "i_screen": f"{pts_screen[i]:.3f}",
                    "kelas_prioritas": f"K{pts_cls[i]} ({cls_names[int(pts_cls[i])]})",
                }
            )

    # Simpan raster GeoTIFF UTM 48S pada resolusi jujur ~5000 m
    def to_geo_da(arr: np.ndarray, name: str, units: str) -> xr.DataArray:
        da = xr.DataArray(arr, coords={"y": y_g, "x": x_g}, dims=("y", "x"), name=name, attrs={"units": units})
        return prep_rio_geo(da, crs_geo)

    da_screen_geo = to_geo_da(g_screen, "screening_index", "0-1")
    da_struct_geo = to_geo_da(g_struct, "struct_index", "0-1")
    da_garc_geo = to_geo_da(g_grav_arc, "grav_arc_index", "0-1")
    da_class_geo = to_geo_da(g_class, "priority_class", "1-4")

    idx_tif = gis_dir / "jabar_screening_index_utm48s.tif"
    cls_tif = gis_dir / "jabar_screening_class_utm48s.tif"
    da_screen_geo.rio.reproject(
        crs_proj, resolution=5000.0, resampling=Resampling.bilinear, nodata=np.nan
    ).rio.to_raster(idx_tif, driver="GTiff", compress="LZW")
    da_class_geo.rio.reproject(
        crs_proj, resolution=5000.0, resampling=Resampling.nearest, nodata=np.nan
    ).rio.to_raster(cls_tif, driver="GTiff", compress="LZW")

    # Cetak 10 prospek skor tertinggi I_screen dan perbandingan terhadap I_struct
    print("\n=== 10 Titik Skor Tertinggi (I_screen) ===")
    print(f"  {'Nama':<24} {'Tahap':<11} {'Elev':>5} {'I_str':>6} {'I_gar':>6} {'I_scr':>6} {'Kelas'}")
    for i in np.argsort(-pts_screen)[:10]:
        print(
            f"  {rows[i]['namobj'][:24]:<24} {rows[i]['stage']:<11} {pts_elev[i]:5.0f} "
            f"{pts_struct[i]:6.3f} {pts_garc[i]:6.3f} {pts_screen[i]:6.3f} K{pts_cls[i]}"
        )

    # Buat peta 4 panel PyGMT dengan perluasan tepi 0.05 deg agar titik barat utuh
    region = [
        float(focus_bbox["lon_min"]) - 0.05,
        float(focus_bbox["lon_max"]) + 0.05,
        float(focus_bbox["lat_min"]) - 0.05,
        float(focus_bbox["lat_max"]) + 0.05,
    ]
    panel_w = 7.2
    panel_h = compute_mercator_height_cm(region, panel_w)
    proj = f"M{panel_w:.2f}c"
    cbar_len = panel_h * 0.76

    gap_x = 4.4
    gap_y = 2.6
    dx_step = panel_w + gap_x
    dy_step = panel_h + gap_y

    margin_left = 2.0
    margin_right = 4.2
    margin_bottom = 2.35
    title_box_y = margin_bottom + dy_step + panel_h + 1.05
    canvas_w = margin_left + dx_step + panel_w + margin_right
    canvas_h = title_box_y + 1.45
    water_rgb = "225/236/244"

    grp_pts = {
        "sumber_daya": ([r["lon"] for r in rows if r["stage"] == "sumber_daya"],
                        [r["lat"] for r in rows if r["stage"] == "sumber_daya"]),
        "cadangan": ([r["lon"] for r in rows if r["stage"] == "cadangan"],
                     [r["lat"] for r in rows if r["stage"] == "cadangan"]),
        "terpasang": ([r["lon"] for r in rows if r["stage"] == "terpasang"],
                      [r["lat"] for r in rows if r["stage"] == "terpasang"]),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        elev_crop_rio = prep_rio_geo(crop_geo_da(da_dem_geo, focus_bbox, margin_deg=0.1), crs_geo)
        land_hi_res = np.isfinite(elev_crop_rio.values) & (elev_crop_rio.values >= 0.0)
        hs_crop_rio = (
            da_hs_utm.rio.reproject_match(elev_crop_rio, resampling=Resampling.bilinear, nodata=np.nan)
            .assign_coords(y=elev_crop_rio.coords["y"], x=elev_crop_rio.coords["x"])
        )
        hs_vals = hs_crop_rio.values.astype(np.float64)
        hs_flat = float(np.sin(np.radians(altitude_deg)) * 255.0)
        raw_int = (hs_vals - hs_flat) / max(hs_flat, 1.0)
        illum_vals = np.where(
            np.isfinite(hs_vals), np.clip(raw_int * 0.55, -0.38, 0.38), 0.0
        ).astype(np.float32)

        illum_nc = tmp / "illum.nc"
        da_il = elev_crop_rio.copy(data=illum_vals)
        da_il.name = "shading"
        da_il.attrs = {}
        save_pygmt_nc(da_il, illum_nc)

        tdr_zero_nc = tmp / "tdr_zero.nc"
        save_pygmt_nc(da_tdr_p, tdr_zero_nc)

        cont_cpt = tmp / "index.cpt"
        pygmt.makecpt(cmap="batlow", series=[0.0, 1.0], background=True, output=str(cont_cpt))
        force_cpt_nan(cont_cpt, water_rgb)

        cls_cpt = tmp / "class.cpt"
        write_class_cpt(cls_cpt, water_rgb)

        panel_defs = [
            ("struct", da_struct_geo, "Indeks Struktur Murni (I_struct)", cont_cpt, False),
            ("garc", da_garc_geo, "Indeks Gravitasi-Busur (I_grav_arc)", cont_cpt, False),
            ("screen", da_screen_geo, "Indeks Skrining Gabungan (I_screen)", cont_cpt, False),
            ("class", da_class_geo, "Kelas Prioritas Skrining Awal", cls_cpt, True),
        ]
        prepared = []
        for key, da_src, title, cpt_path, is_cls in panel_defs:
            da_m = (
                da_src.rio.reproject_match(elev_crop_rio, resampling=Resampling.nearest, nodata=np.nan)
                .assign_coords(y=elev_crop_rio.coords["y"], x=elev_crop_rio.coords["x"])
            )
            masked = np.where(land_hi_res, da_m.values, np.nan)
            da_out = elev_crop_rio.copy(data=masked)
            da_out.name = key
            da_out.attrs = {}
            nc_path = tmp / f"{key}.nc"
            save_pygmt_nc(da_out, nc_path)
            prepared.append((key, title, nc_path, cpt_path, is_cls))

        fig = pygmt.Figure()
        pygmt.config(
            PS_MEDIA="a3",
            FONT_TITLE="10p,Helvetica-Bold",
            FONT_ANNOT_PRIMARY="8p,Helvetica",
            FONT_LABEL="8p,Helvetica",
            FORMAT_GEO_MAP="ddd.xF",
            MAP_FRAME_TYPE="plain",
            MAP_TITLE_OFFSET="6p",
            MAP_LABEL_OFFSET="6p",
            COLOR_NAN="white",
        )
        fig.shift_origin(xshift="1.5c", yshift="1.5c")
        fig.plot(
            x=[0, canvas_w, canvas_w, 0],
            y=[0, 0, canvas_h, canvas_h],
            region=[0, canvas_w, 0, canvas_h],
            projection=f"X{canvas_w:.2f}c/{canvas_h:.2f}c",
            close=True,
            fill="white",
            pen="0.6p,gray85",
        )

        positions = [
            (margin_left, margin_bottom + dy_step),
            (margin_left + dx_step, margin_bottom + dy_step),
            (margin_left, margin_bottom),
            (margin_left + dx_step, margin_bottom),
        ]
        cur_x, cur_y = 0.0, 0.0

        for (key, title, nc_path, cpt_path, is_cls), (tx, ty) in zip(prepared, positions):
            dx_s = tx - cur_x
            dy_s = ty - cur_y
            if abs(dx_s) > 1e-6 or abs(dy_s) > 1e-6:
                fig.shift_origin(xshift=f"{dx_s:.2f}c", yshift=f"{dy_s:.2f}c")
            cur_x, cur_y = tx, ty

            fig.grdimage(
                grid=str(nc_path),
                region=region,
                projection=proj,
                cmap=str(cpt_path),
                shading=str(illum_nc),
            )
            fig.coast(region=region, projection=proj, resolution="h", water=water_rgb)
            if key in {"struct", "screen"}:
                fig.grdcontour(
                    grid=str(tdr_zero_nc),
                    region=region,
                    projection=proj,
                    levels=[0],
                    pen="0.45p,gray20,-",
                )
            fig.coast(region=region, projection=proj, shorelines="1/0.65p,black", resolution="h")

            if grp_pts["sumber_daya"][0]:
                fig.plot(
                    x=grp_pts["sumber_daya"][0],
                    y=grp_pts["sumber_daya"][1],
                    region=region,
                    projection=proj,
                    style="c0.14c",
                    fill="black",
                    pen="0.45p,white",
                )
            if grp_pts["cadangan"][0]:
                fig.plot(
                    x=grp_pts["cadangan"][0],
                    y=grp_pts["cadangan"][1],
                    region=region,
                    projection=proj,
                    style="t0.24c",
                    fill="white",
                    pen="0.7p,black",
                )
            if grp_pts["terpasang"][0]:
                fig.plot(
                    x=grp_pts["terpasang"][0],
                    y=grp_pts["terpasang"][1],
                    region=region,
                    projection=proj,
                    style="a0.34c",
                    fill="gold",
                    pen="0.7p,black",
                )

            fig.basemap(
                region=region,
                projection=proj,
                frame=[f"WSne+t{title}", "xa0.5f0.25", "ya0.5f0.25"],
            )

            if not is_cls:
                fig.colorbar(
                    cmap=str(cpt_path),
                    position=f"JMR+o0.35c/0c+w{cbar_len:.2f}c/0.26c",
                    frame=["xa0.2f0.1+lskor (0-1)"],
                )
            else:
                leg_w = panel_w + 4.1
                lreg = [0, leg_w, 0, panel_h]
                lproj = f"X{leg_w:.2f}c/{panel_h:.2f}c"
                cls_items = [
                    ("184/40/40", f"Sangat Tinggi (>=p{c3:.0f})"),
                    ("240/148/62", f"Tinggi (p{c2:.0f}-p{c3:.0f})"),
                    ("246/226/156", f"Sedang (p{c1:.0f}-p{c2:.0f})"),
                    ("232/236/239", f"Rendah (<p{c1:.0f})"),
                ]
                y_positions = np.linspace(panel_h * 0.72, panel_h * 0.28, 4)
                x0, x1 = panel_w + 0.35, panel_w + 0.72
                for (rgb, label), yc in zip(cls_items, y_positions):
                    fig.plot(
                        x=[x0, x1, x1, x0],
                        y=[yc - 0.16, yc - 0.16, yc + 0.16, yc + 0.16],
                        region=lreg,
                        projection=lproj,
                        close=True,
                        fill=rgb,
                        pen="0.45p,gray35",
                        no_clip=True,
                    )
                    fig.text(
                        region=lreg,
                        projection=lproj,
                        x=x1 + 0.14,
                        y=yc,
                        text=label,
                        font="7.5p,Helvetica",
                        justify="LM",
                        no_clip=True,
                    )

        # Kembalikan origin ke sudut kiri-bawah kanvas
        fig.shift_origin(xshift=f"{-cur_x:.2f}c", yshift=f"{-cur_y:.2f}c")
        creg = [0, canvas_w, 0, canvas_h]
        cproj = f"X{canvas_w:.2f}c/{canvas_h:.2f}c"

        fig.text(
            region=creg,
            projection=cproj,
            x=canvas_w / 2.0,
            y=title_box_y + 0.45,
            text="Peta Indeks Skrining Awal Potensi Panas Bumi Jawa Barat (Skala Regional)",
            font="13p,Helvetica-Bold",
            justify="CM",
            no_clip=True,
        )

        y_leg = 0.96
        fig.plot(x=[2.0], y=[y_leg], region=creg, projection=cproj, style="a0.34c", fill="gold", pen="0.7p,black", no_clip=True)
        fig.text(region=creg, projection=cproj, x=2.38, y=y_leg, text=f"Terpasang (n={int(np.sum(pt_terp))})", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.plot(x=[6.2], y=[y_leg], region=creg, projection=cproj, style="t0.24c", fill="white", pen="0.7p,black", no_clip=True)
        fig.text(region=creg, projection=cproj, x=6.58, y=y_leg, text=f"Cadangan (n={int(np.sum(pt_cad))})", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.plot(x=[10.5], y=[y_leg], region=creg, projection=cproj, style="c0.14c", fill="black", pen="0.45p,white", no_clip=True)
        fig.text(region=creg, projection=cproj, x=10.88, y=y_leg, text=f"Sumber Daya (n={int(np.sum(pt_sd))})", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.plot(x=[15.8, 16.5], y=[y_leg, y_leg], region=creg, projection=cproj, pen="0.7p,gray20,-", no_clip=True)
        fig.text(region=creg, projection=cproj, x=16.7, y=y_leg, text="Kontur TDR = 0 deg", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.text(
            region=creg,
            projection=cproj,
            x=canvas_w / 2.0,
            y=0.40,
            text=f"Skrining awal regional (resolusi grid gravitasi ~0.05 deg, bukan target pengeboran) | XGM2019e_2159 CSB | {source_label} | ESDM/PSDMBP",
            font="7.5p,Helvetica,gray35",
            justify="CM",
            no_clip=True,
        )

        fig.savefig(str(output_png), dpi=300)
        print("\n=== Keluaran Tersimpan ===")
        print(f"  - {out_csv}")
        print(f"  - {idx_tif}")
        print(f"  - {cls_tif}")
        print(f"  - {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analisis stratifikasi elevasi dan peta indeks skrining awal panas bumi."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/raw/geothermal/jabar_potensi_panas_bumi.csv"),
        help="Lokasi berkas CSV potensi panas bumi.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/maps/jabar_geothermal_screening_4panel.png"),
        help="Lokasi berkas gambar PNG keluaran.",
    )
    args = parser.parse_args()
    run_stratified_screening(args.config, args.csv, args.output)


if __name__ == "__main__":
    main()
