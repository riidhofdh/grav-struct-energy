from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import pygmt
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
import rioxarray  # noqa: F401
import xarray as xr

from .compare_icgem import crop_geo_da
from .dem import force_cpt_nan, prep_rio_geo, save_pygmt_nc
from .filters import load_utm_grid
from .io_icgem import load_config
from .plots import compute_color_bounds, compute_mercator_height_cm

try:
    from scipy.stats import mannwhitneyu
except ImportError:
    mannwhitneyu = None


NUM_COLS = (
    "temprsv",
    "spekpb",
    "hippb",
    "mgkinpb",
    "tdugapb",
    "tbuktipb",
    "tpaspb",
)


def to_float(val: object) -> float:
    """Konversi aman string/angka ke float; kembalikan NaN bila tidak valid."""
    if val is None:
        return float("nan")
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "nan", "-"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        try:
            return float(s.replace(",", "."))
        except ValueError:
            return float("nan")


def classify_stage(row: dict) -> str:
    """Mengelompokkan titik berdasarkan kolom numerik SNI 6009:2017."""
    tpas = row["tpaspb"]
    if np.isfinite(tpas) and tpas > 0.0:
        return "terpasang"
    reserves = (row["tbuktipb"], row["tdugapb"], row["mgkinpb"])
    if any(np.isfinite(v) and v > 0.0 for v in reserves):
        return "cadangan"
    return "sumber_daya"


def load_geothermal_rows(csv_path: Path) -> list[dict]:
    """Membaca berkas CSV potensi panas bumi ke daftar dict terstandar."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Berkas tidak ditemukan: {csv_path}. Jalankan fetch_geothermal terlebih dahulu."
        )
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            lon = to_float(raw.get("lon"))
            lat = to_float(raw.get("lat"))
            if not (np.isfinite(lon) and np.isfinite(lat)):
                continue
            item: dict = {
                "idlokpb": str(raw.get("idlokpb") or "").strip(),
                "namobj": str(raw.get("namobj") or "").strip() or "(tanpa nama)",
                "lon": lon,
                "lat": lat,
                "klstmp": str(raw.get("klstmp") or "").strip(),
                "statdikpb": str(raw.get("statdikpb") or "").strip(),
                "remark": str(raw.get("remark") or "").strip(),
            }
            for col in NUM_COLS:
                item[col] = to_float(raw.get(col))
            item["stage"] = classify_stage(item)
            rows.append(item)
    if not rows:
        raise ValueError(f"Tidak ada baris berkoordinat valid di {csv_path}.")
    return rows


def extract_tdr_zero_points_utm(
    da_tdr_utm: xr.DataArray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    margin_m: float = 25000.0,
) -> np.ndarray:
    """Menemukan koordinat perpotongan kontur TDR = 0 deg pada grid UTM."""
    y_name = "y" if "y" in da_tdr_utm.dims else str(da_tdr_utm.dims[0])
    x_name = "x" if "x" in da_tdr_utm.dims else str(da_tdr_utm.dims[1])
    da_s = (
        da_tdr_utm.drop_vars("spatial_ref", errors="ignore")
        .sortby(y_name, ascending=True)
        .sortby(x_name, ascending=True)
        .transpose(y_name, x_name)
    )
    z = np.asarray(da_s.values, dtype=np.float64)
    x = np.asarray(da_s.coords[x_name].values, dtype=np.float64)
    y = np.asarray(da_s.coords[y_name].values, dtype=np.float64)

    parts: list[np.ndarray] = []

    z0, z1 = z[:, :-1], z[:, 1:]
    valid_h = (
        np.isfinite(z0)
        & np.isfinite(z1)
        & ((z0 * z1) <= 0.0)
        & ~((z0 == 0.0) & (z1 == 0.0))
    )
    iy_h, ix_h = np.where(valid_h)
    if iy_h.size > 0:
        d = z0[iy_h, ix_h] - z1[iy_h, ix_h]
        t = np.where(np.abs(d) > 1e-12, z0[iy_h, ix_h] / d, 0.5)
        t = np.clip(t, 0.0, 1.0)
        xh = x[ix_h] + t * (x[ix_h + 1] - x[ix_h])
        yh = y[iy_h]
        parts.append(np.column_stack([xh, yh]))

    z0, z1 = z[:-1, :], z[1:, :]
    valid_v = (
        np.isfinite(z0)
        & np.isfinite(z1)
        & ((z0 * z1) <= 0.0)
        & ~((z0 == 0.0) & (z1 == 0.0))
    )
    iy_v, ix_v = np.where(valid_v)
    if iy_v.size > 0:
        d = z0[iy_v, ix_v] - z1[iy_v, ix_v]
        t = np.where(np.abs(d) > 1e-12, z0[iy_v, ix_v] / d, 0.5)
        t = np.clip(t, 0.0, 1.0)
        xv = x[ix_v]
        yv = y[iy_v] + t * (y[iy_v + 1] - y[iy_v])
        parts.append(np.column_stack([xv, yv]))

    iy_z, ix_z = np.where(np.isfinite(z) & (z == 0.0))
    if iy_z.size > 0:
        parts.append(np.column_stack([x[ix_z], y[iy_z]]))

    if not parts:
        raise ValueError("Tidak ditemukan kontur TDR = 0 deg pada grid.")

    pts = np.vstack(parts)
    keep = (
        (pts[:, 0] >= x_min - margin_m)
        & (pts[:, 0] <= x_max + margin_m)
        & (pts[:, 1] >= y_min - margin_m)
        & (pts[:, 1] <= y_max + margin_m)
    )
    pts_sub = pts[keep]
    return pts_sub if pts_sub.shape[0] > 0 else pts


def compute_min_dist_km(
    px: np.ndarray, py: np.ndarray, zero_pts: np.ndarray
) -> np.ndarray:
    """Menghitung jarak Euclidean minimum ke titik kontur TDR = 0 deg (km)."""
    dists = np.empty(px.size, dtype=np.float64)
    for start in range(0, px.size, 250):
        end = min(start + 250, px.size)
        dx = px[start:end, None] - zero_pts[None, :, 0]
        dy = py[start:end, None] - zero_pts[None, :, 1]
        dists[start:end] = np.min(np.hypot(dx, dy), axis=1) / 1000.0
    return dists


def sample_raster_utm(tif_path: Path, coords_xy: list[tuple[float, float]]) -> np.ndarray:
    """Mengambil nilai GeoTIFF pada daftar titik koordinat UTM."""
    with rasterio.open(tif_path) as src:
        nodata = src.nodata
        vals = np.array([v[0] for v in src.sample(coords_xy)], dtype=np.float64)
        if nodata is not None and not np.isnan(nodata):
            vals = np.where(vals == nodata, np.nan, vals)
    return vals


def sample_utm_da(da: xr.DataArray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Interpolasi bilinear grid NetCDF UTM pada koordinat titik."""
    y_name = "y" if "y" in da.dims else str(da.dims[0])
    x_name = "x" if "x" in da.dims else str(da.dims[1])
    da_s = (
        da.drop_vars("spatial_ref", errors="ignore")
        .sortby(y_name, ascending=True)
        .sortby(x_name, ascending=True)
    )
    out = da_s.interp(
        {
            x_name: xr.DataArray(px, dims="pts"),
            y_name: xr.DataArray(py, dims="pts"),
        },
        method="linear",
    )
    return np.asarray(out.values, dtype=np.float64)


def fmt_stats(arr: np.ndarray) -> str:
    """Ringkasan median, IQR, dan mean untuk satu kelompok sampel."""
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return "kosong"
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return f"med={med:6.2f} [IQR {q25:6.2f}, {q75:6.2f}] | mean={np.mean(v):6.2f} (n={v.size})"


def calc_mwu_p(a: np.ndarray, b: np.ndarray) -> str:
    """Hitung p-value uji Mann-Whitney U dua sisi bila scipy tersedia."""
    if mannwhitneyu is None:
        return "n/a"
    va = a[np.isfinite(a)]
    vb = b[np.isfinite(b)]
    if va.size < 5 or vb.size < 5:
        return "n/a"
    _, pval = mannwhitneyu(va, vb, alternative="two-sided")
    return f"{pval:.4g}"


def run_geothermal_integration(
    config_path: Path, csv_path: Path, output_png: Path
) -> None:
    """Ekstraksi nilai geofisika, uji statistik, dan peta 4 panel panas bumi."""
    cfg = load_config(config_path)
    crs_geo = cfg["crs"]["geographic"]
    crs_proj = cfg["crs"]["projected"]
    focus_bbox = cfg["study_area"]["focus_bbox"]
    dem_cfg = cfg["dem"]
    source_label = str(dem_cfg.get("source_label", "DEM"))
    altitude_deg = float(dem_cfg.get("altitude_deg", 45.0))
    contour_levels = [float(v) for v in dem_cfg.get("elevation_contours_m", [500, 1000, 2000])]
    stem = Path(cfg["icgem"]["input_file"]).stem

    processed_dir = Path("data/processed")
    gis_dir = Path("outputs/gis")
    gis_dir.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    rows = load_geothermal_rows(csv_path)
    lons = np.array([r["lon"] for r in rows], dtype=np.float64)
    lats = np.array([r["lat"] for r in rows], dtype=np.float64)
    px_list, py_list = warp_transform(crs_geo, crs_proj, lons.tolist(), lats.tolist())
    px = np.asarray(px_list, dtype=np.float64)
    py = np.asarray(py_list, dtype=np.float64)
    coords_xy = list(zip(px.tolist(), py.tolist()))

    # Muat raster DEM/slope/hillshade dan grid filter gravitasi CSB
    dem_tif = gis_dir / "jabar_dem_utm48s.tif"
    slope_tif = gis_dir / "jabar_dem_slope_utm48s.tif"
    hs_tif = gis_dir / "jabar_dem_hillshade_utm48s.tif"
    for p in (dem_tif, slope_tif, hs_tif):
        if not p.exists():
            raise FileNotFoundError(f"Berkas tidak ditemukan: {p}. Jalankan dem.py terlebih dahulu.")

    da_res_utm = load_utm_grid(processed_dir / f"{stem}_residual_utm.nc", "residual")
    da_thdr_utm = load_utm_grid(processed_dir / f"{stem}_thdr_utm.nc", "thdr")
    da_tdr_utm = load_utm_grid(processed_dir / f"{stem}_tdr_utm.nc", "tdr")
    for da_tmp in (da_res_utm, da_thdr_utm, da_tdr_utm):
        if da_tmp.rio.crs is None:
            da_tmp.rio.write_crs(crs_proj, inplace=True)

    # Tentukan batas focus_bbox dalam UTM untuk memotong kontur TDR = 0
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
        da_tdr_utm, min(bx_c), max(bx_c), min(by_c), max(by_c), margin_m=25000.0
    )

    # Ekstraksi nilai pada ke-49 titik panas bumi
    pts_elev = sample_raster_utm(dem_tif, coords_xy)
    pts_slope = sample_raster_utm(slope_tif, coords_xy)
    pts_res = sample_utm_da(da_res_utm, px, py)
    pts_thdr = sample_utm_da(da_thdr_utm, px, py)
    pts_tdr = sample_utm_da(da_tdr_utm, px, py)
    pts_abs_tdr = np.abs(pts_tdr)
    pts_dist0 = compute_min_dist_km(px, py, zero_pts)

    # Grid latar daratan 0.05 deg di focus_bbox untuk perbandingan statistik
    with xr.open_dataset(processed_dir / "jabar_dem_geo.nc") as ds_dem:
        if "elevation" in ds_dem.data_vars:
            da_dem_geo = ds_dem["elevation"].load()
        else:
            vars_no_crs = [v for v in ds_dem.data_vars if v not in {"spatial_ref", "crs"}]
            if not vars_no_crs:
                raise ValueError("Tidak ada variabel raster elevasi di jabar_dem_geo.nc.")
            da_dem_geo = ds_dem[vars_no_crs[0]].load()
    da_dem_geo = prep_rio_geo(da_dem_geo, crs_geo)
    da_slope_utm = rioxarray.open_rasterio(slope_tif).squeeze("band", drop=True)
    da_hs_utm = rioxarray.open_rasterio(hs_tif).squeeze("band", drop=True)

    da_res_geo = da_res_utm.rio.reproject(crs_geo, resampling=Resampling.bilinear, nodata=np.nan)
    da_thdr_geo = da_thdr_utm.rio.reproject(crs_geo, resampling=Resampling.bilinear, nodata=np.nan)
    da_tdr_geo = da_tdr_utm.rio.reproject(crs_geo, resampling=Resampling.bilinear, nodata=np.nan)

    da_res_f = prep_rio_geo(crop_geo_da(da_res_geo, focus_bbox, margin_deg=0.0), crs_geo)
    da_thdr_f = prep_rio_geo(crop_geo_da(da_thdr_geo, focus_bbox, margin_deg=0.0), crs_geo).rio.reproject_match(
        da_res_f, resampling=Resampling.bilinear, nodata=np.nan
    )
    da_tdr_f = prep_rio_geo(crop_geo_da(da_tdr_geo, focus_bbox, margin_deg=0.0), crs_geo).rio.reproject_match(
        da_res_f, resampling=Resampling.bilinear, nodata=np.nan
    )
    bg_elev = da_dem_geo.rio.reproject_match(da_res_f, resampling=Resampling.average, nodata=np.nan).values
    bg_slope = da_slope_utm.rio.reproject_match(da_res_f, resampling=Resampling.average, nodata=np.nan).values
    bg_res = da_res_f.values
    bg_thdr = da_thdr_f.values
    bg_tdr = da_tdr_f.values

    lon_grid, lat_grid = np.meshgrid(da_res_f.coords["x"].values, da_res_f.coords["y"].values)
    bg_px_l, bg_py_l = warp_transform(crs_geo, crs_proj, lon_grid.ravel().tolist(), lat_grid.ravel().tolist())
    bg_dist0 = compute_min_dist_km(
        np.asarray(bg_px_l, dtype=np.float64),
        np.asarray(bg_py_l, dtype=np.float64),
        zero_pts,
    ).reshape(bg_elev.shape)

    mask_land = np.isfinite(bg_elev) & (bg_elev > 10.0) & np.isfinite(bg_thdr)
    mask_high = np.isfinite(bg_elev) & (bg_elev >= 500.0) & np.isfinite(bg_thdr)
    land_thdr_ref = bg_thdr[mask_land]

    pts_thdr_pct = np.array(
        [np.mean(land_thdr_ref <= v) * 100.0 if np.isfinite(v) else np.nan for v in pts_thdr],
        dtype=np.float64,
    )

    for i, r in enumerate(rows):
        r["elev_m"] = pts_elev[i]
        r["slope_deg"] = pts_slope[i]
        r["residual_mgal"] = pts_res[i]
        r["thdr_mgal_km"] = pts_thdr[i]
        r["tdr_deg"] = pts_tdr[i]
        r["abs_tdr_deg"] = pts_abs_tdr[i]
        r["dist_tdr0_km"] = pts_dist0[i]
        r["thdr_pct_land"] = pts_thdr_pct[i]

    # Simpan tabel CSV hasil ekstraksi
    out_csv = gis_dir / "jabar_geothermal_gravity_stats.csv"
    out_fields = [
        "idlokpb", "namobj", "lon", "lat", "stage", "klstmp", "temprsv",
        "statdikpb", "spekpb", "hippb", "mgkinpb", "tdugapb", "tbuktipb", "tpaspb",
        "remark", "elev_m", "slope_deg", "residual_mgal", "thdr_mgal_km",
        "tdr_deg", "abs_tdr_deg", "dist_tdr0_km", "thdr_pct_land",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for r in rows:
            out_r = {}
            for k in out_fields:
                v = r.get(k)
                if isinstance(v, float):
                    out_r[k] = "" if not np.isfinite(v) else f"{v:.4f}"
                else:
                    out_r[k] = v
            writer.writerow(out_r)

    n_terp = sum(1 for r in rows if r["stage"] == "terpasang")
    n_cad = sum(1 for r in rows if r["stage"] == "cadangan")
    n_sd = sum(1 for r in rows if r["stage"] == "sumber_daya")

    print("=== Integrasi Titik Panas Bumi & Gravitasi CSB Jawa Barat ===")
    print(f"Total titik      : {len(rows)} (terpasang={n_terp}, cadangan={n_cad}, sumber_daya={n_sd})")
    print(f"Kontur TDR=0 deg : {zero_pts.shape[0]} titik segmen (margin UTM 25 km)")
    print(f"Sel daratan uji  : {int(np.count_nonzero(mask_land))} (>10 m) | {int(np.count_nonzero(mask_high))} (>=500 m)")

    print("\n=== Perbandingan Statistik: Titik Panas Bumi vs Latar ===")
    print("(Catatan: p-value Mann-Whitney U belum mengoreksi autokorelasi spasial)")
    metrics = [
        ("elev_m", pts_elev, bg_elev, "m"),
        ("slope_deg", pts_slope, bg_slope, "deg"),
        ("residual_mgal", pts_res, bg_res, "mGal"),
        ("thdr_mgal_km", pts_thdr, bg_thdr, "mGal/km"),
        ("abs_tdr_deg", pts_abs_tdr, np.abs(bg_tdr), "deg"),
        ("dist_tdr0_km", pts_dist0, bg_dist0, "km"),
    ]
    for name, p_arr, b_arr, unit in metrics:
        print(f"\n[{name} ({unit})]")
        print(f"  Titik panas bumi : {fmt_stats(p_arr)}")
        print(f"  Daratan (>10 m)  : {fmt_stats(b_arr[mask_land])} | p={calc_mwu_p(p_arr, b_arr[mask_land])}")
        print(f"  Tinggi (>=500 m) : {fmt_stats(b_arr[mask_high])} | p={calc_mwu_p(p_arr, b_arr[mask_high])}")

    print("\n=== Daftar 49 Titik (diurutkan tahap lalu bujur) ===")
    stage_ord = {"terpasang": 0, "cadangan": 1, "sumber_daya": 2}
    print(f"{'Tahap':<11} {'Nama':<22} {'Lon':>7} {'Lat':>6} {'Elev':>6} {'Res':>6} {'THDR':>5} {'dTDR0':>5} {'%THDR':>5}")
    for r in sorted(rows, key=lambda d: (stage_ord[d["stage"]], d["lon"])):
        el = f"{r['elev_m']:6.0f}" if np.isfinite(r["elev_m"]) else "   NaN"
        print(
            f"{r['stage']:<11} {r['namobj'][:22]:<22} {r['lon']:7.3f} {r['lat']:6.3f} "
            f"{el} {r['residual_mgal']:6.1f} {r['thdr_mgal_km']:5.2f} "
            f"{r['dist_tdr0_km']:5.1f} {r['thdr_pct_land']:5.1f}"
        )

    # Buat peta 4 panel PyGMT
    region = [
        float(focus_bbox["lon_min"]),
        float(focus_bbox["lon_max"]),
        float(focus_bbox["lat_min"]),
        float(focus_bbox["lat_max"]),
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
    margin_right = 2.8
    margin_bottom = 2.25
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
        elev_crop_rio = prep_rio_geo(
            crop_geo_da(da_dem_geo, focus_bbox, margin_deg=0.1), crs_geo
        )
        hs_crop_rio = (
            da_hs_utm.rio.reproject_match(elev_crop_rio, resampling=Resampling.bilinear, nodata=np.nan)
            .assign_coords(y=elev_crop_rio.coords["y"], x=elev_crop_rio.coords["x"])
        )
        hs_vals = hs_crop_rio.values.astype(np.float64)
        hs_flat = float(np.sin(np.radians(altitude_deg)) * 255.0)
        raw_int = (hs_vals - hs_flat) / max(hs_flat, 1.0)
        illum_dem_vals = np.where(
            np.isfinite(hs_vals), np.clip(raw_int * 0.85, -0.55, 0.55), 0.0
        ).astype(np.float32)
        illum_grav_vals = np.where(
            np.isfinite(hs_vals), np.clip(raw_int * 0.60, -0.40, 0.40), 0.0
        ).astype(np.float32)

        elev_nc = tmp / "elev.nc"
        illum_dem_nc = tmp / "illum_dem.nc"
        illum_grav_nc = tmp / "illum_grav.nc"
        save_pygmt_nc(elev_crop_rio, elev_nc)

        da_id = elev_crop_rio.copy(data=illum_dem_vals)
        da_id.name = "shading"
        da_id.attrs = {}
        save_pygmt_nc(da_id, illum_dem_nc)

        da_ig = elev_crop_rio.copy(data=illum_grav_vals)
        da_ig.name = "shading"
        da_ig.attrs = {}
        save_pygmt_nc(da_ig, illum_grav_nc)

        elev_focus = crop_geo_da(da_dem_geo, focus_bbox, margin_deg=0.0).values
        elev_finite = elev_focus[np.isfinite(elev_focus)]
        elev_max = float(np.max(elev_finite))
        elev_hi = max(float(np.percentile(elev_finite, 99.8)), 500.0)
        valid_contours = [lv for lv in contour_levels if lv < elev_max]

        elev_cpt = tmp / "elev.cpt"
        pygmt.makecpt(cmap="elevation", series=[0, elev_hi], background=True, output=str(elev_cpt))
        force_cpt_nan(elev_cpt, water_rgb)

        panel_specs = [
            {
                "key": "dem",
                "title": f"Elevasi dan Titik Panas Bumi (n={len(rows)})",
                "unit": "m",
                "grid_nc": elev_nc,
                "contour_nc": elev_nc,
                "shading_nc": illum_dem_nc,
                "cpt": elev_cpt,
                "shore_pen": "1/0.7p,black",
                "cbar_frame": "xaf",
                "cbar_extra": "+e",
                "elev_contours": False,
                "zero_contour": False,
            },
        ]

        overlay_defs = [
            ("residual", da_res_geo, "Residual CSB dan Panas Bumi", "mGal", "polar", "sym98", "1/0.7p,black", "xaf", True, False),
            ("thdr", da_thdr_geo, "THDR CSB dan Panas Bumi", "mGal/km", "turbo", "zero_p98", "1/0.7p,white", "xaf", False, False),
            ("tdr", da_tdr_geo, "TDR CSB (Kontur 0 deg) dan Panas Bumi", "deg", "polar", "tdr", "1/0.7p,gray20,-", "xa45f15", False, True),
        ]
        for key, da_geo_src, title, unit, cmap, mode, shore_pen, cbar_frame, use_cont, use_zero in overlay_defs:
            da_p = crop_geo_da(da_geo_src, focus_bbox, margin_deg=0.1)
            grid_raw_nc = tmp / f"{key}.nc"
            save_pygmt_nc(da_p, grid_raw_nc)

            da_p_match = (
                prep_rio_geo(da_p, crs_geo)
                .rio.reproject_match(elev_crop_rio, resampling=Resampling.nearest, nodata=np.nan)
                .assign_coords(y=elev_crop_rio.coords["y"], x=elev_crop_rio.coords["x"])
            )
            grid_shade_nc = tmp / f"{key}_shade.nc"
            save_pygmt_nc(da_p_match, grid_shade_nc)

            vmin, vmax = compute_color_bounds(da_p.values, mode)
            cpt_path = tmp / f"{key}.cpt"
            pygmt.makecpt(cmap=cmap, series=[vmin, vmax], background=True, output=str(cpt_path))
            panel_specs.append(
                {
                    "key": key,
                    "title": title,
                    "unit": unit,
                    "grid_nc": grid_shade_nc,
                    "contour_nc": grid_raw_nc,
                    "shading_nc": illum_grav_nc,
                    "cpt": cpt_path,
                    "shore_pen": shore_pen,
                    "cbar_frame": cbar_frame,
                    "cbar_extra": "+e" if mode in {"sym98", "zero_p98"} else "",
                    "elev_contours": use_cont,
                    "zero_contour": use_zero,
                }
            )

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

        for spec, (tx, ty) in zip(panel_specs, positions):
            dx_s = tx - cur_x
            dy_s = ty - cur_y
            if abs(dx_s) > 1e-6 or abs(dy_s) > 1e-6:
                fig.shift_origin(xshift=f"{dx_s:.2f}c", yshift=f"{dy_s:.2f}c")
            cur_x, cur_y = tx, ty

            fig.grdimage(
                grid=str(spec["grid_nc"]),
                region=region,
                projection=proj,
                cmap=str(spec["cpt"]),
                shading=str(spec["shading_nc"]),
            )
            if spec["key"] == "dem":
                fig.coast(region=region, projection=proj, resolution="h", water=water_rgb)
            if spec["elev_contours"] and valid_contours:
                fig.grdcontour(
                    grid=str(elev_nc),
                    region=region,
                    projection=proj,
                    levels=valid_contours,
                    pen="0.3p,gray35",
                )
            if spec["zero_contour"]:
                fig.grdcontour(
                    grid=str(spec["contour_nc"]),
                    region=region,
                    projection=proj,
                    levels=[0],
                    pen="0.65p,black",
                )
            fig.coast(region=region, projection=proj, shorelines=spec["shore_pen"], resolution="h")

            # Gambar titik panas bumi: sumber daya -> cadangan -> terpasang (paling atas)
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
                frame=[f"WSne+t{spec['title']}", "xa0.5f0.25", "ya0.5f0.25"],
            )
            fig.colorbar(
                cmap=str(spec["cpt"]),
                position=f"JMR+o0.35c/0c+w{cbar_len:.2f}c/0.26c{spec['cbar_extra']}",
                frame=[f"{spec['cbar_frame']}+l{spec['unit']}"],
            )

        # Kembalikan origin ke sudut kiri-bawah kanvas untuk legenda & judul
        fig.shift_origin(xshift=f"{-cur_x:.2f}c", yshift=f"{-cur_y:.2f}c")
        leg_reg = [0, canvas_w, 0, canvas_h]
        leg_proj = f"X{canvas_w:.2f}c/{canvas_h:.2f}c"

        fig.text(
            region=leg_reg,
            projection=leg_proj,
            x=canvas_w / 2.0,
            y=title_box_y + 0.45,
            text="Validasi Sebaran Panas Bumi terhadap DEM dan Gravitasi Jawa Barat",
            font="13p,Helvetica-Bold",
            justify="CM",
            no_clip=True,
        )

        # Baris legenda simbol di bagian bawah kanvas
        y_leg = 0.90
        fig.plot(x=[2.0], y=[y_leg], region=leg_reg, projection=leg_proj, style="a0.34c", fill="gold", pen="0.7p,black", no_clip=True)
        fig.text(region=leg_reg, projection=leg_proj, x=2.38, y=y_leg, text=f"Terpasang (n={n_terp})", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.plot(x=[6.6], y=[y_leg], region=leg_reg, projection=leg_proj, style="t0.24c", fill="white", pen="0.7p,black", no_clip=True)
        fig.text(region=leg_reg, projection=leg_proj, x=6.98, y=y_leg, text=f"Cadangan (n={n_cad})", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.plot(x=[11.1], y=[y_leg], region=leg_reg, projection=leg_proj, style="c0.14c", fill="black", pen="0.45p,white", no_clip=True)
        fig.text(region=leg_reg, projection=leg_proj, x=11.48, y=y_leg, text=f"Sumber Daya / Lainnya (n={n_sd})", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.plot(x=[17.55, 18.25], y=[y_leg, y_leg], region=leg_reg, projection=leg_proj, pen="0.9p,black", no_clip=True)
        fig.text(region=leg_reg, projection=leg_proj, x=18.45, y=y_leg, text="Kontur TDR = 0 deg", font="8.5p,Helvetica", justify="LM", no_clip=True)

        fig.text(
            region=leg_reg,
            projection=leg_proj,
            x=canvas_w / 2.0,
            y=0.38,
            text=f"Sumber: PSDMBP/Badan Geologi (Geoportal ESDM, SNI 6009:2017) | XGM2019e_2159 CSB | {source_label}",
            font="7.5p,Helvetica,gray35",
            justify="CM",
            no_clip=True,
        )

        fig.savefig(str(output_png), dpi=300)
        print("\n=== Keluaran Tersimpan ===")
        print(f"  - {out_csv}")
        print(f"  - {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Integrasi titik panas bumi dengan DEM dan hasil filter gravitasi CSB."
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
        default=Path("outputs/maps/jabar_geothermal_gravity_overlay.png"),
        help="Lokasi berkas gambar PNG keluaran.",
    )
    args = parser.parse_args()
    run_geothermal_integration(args.config, args.csv, args.output)


if __name__ == "__main__":
    main()
