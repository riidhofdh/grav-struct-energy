from __future__ import annotations

import argparse
import contextlib
import tempfile
from pathlib import Path

import numpy as np
import pygmt
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
import rioxarray  # noqa: F401
import xarray as xr

from .compare_icgem import crop_geo_da, load_geo_grid
from .filters import load_utm_grid
from .io_icgem import load_config
from .plots import compute_color_bounds, compute_mercator_height_cm


def load_dem_mosaic(
    dem_dir: Path,
    focus_bbox: dict,
    geo_crs: str,
    target_res_m: float,
    margin_deg: float = 0.1,
) -> tuple[xr.DataArray, int]:
    """Menggabungkan seluruh ubin GeoTIFF DEM dan melakukan downsampling."""
    if not dem_dir.exists():
        raise FileNotFoundError(
            f"Folder tidak ditemukan: {dem_dir}. Simpan berkas .tif DEM ke folder tersebut."
        )
    tif_files = sorted(
        {p for p in (*dem_dir.glob("*.tif"), *dem_dir.glob("*.tiff")) if p.is_file()}
    )
    if not tif_files:
        raise FileNotFoundError(
            f"Tidak ada berkas .tif/.tiff di {dem_dir}. Unduh ubin DEM Jawa Barat terlebih dahulu."
        )

    target_crs = CRS.from_user_input(geo_crs)
    res_deg = target_res_m / 111320.0
    bounds = (
        float(focus_bbox["lon_min"]) - margin_deg,
        float(focus_bbox["lat_min"]) - margin_deg,
        float(focus_bbox["lon_max"]) + margin_deg,
        float(focus_bbox["lat_max"]) + margin_deg,
    )

    with contextlib.ExitStack() as stack:
        sources = []
        for path in tif_files:
            src = stack.enter_context(rasterio.open(path))
            if src.crs is not None and src.crs != target_crs:
                src = stack.enter_context(WarpedVRT(src, crs=target_crs))
            sources.append(src)

        mosaic, out_transform = merge(
            sources,
            bounds=bounds,
            res=(res_deg, res_deg),
            nodata=np.nan,
            dtype="float32",
            resampling=Resampling.average,
        )

    elev = mosaic[0].astype(np.float64)
    elev = np.where((elev > -500.0) & (elev < 9000.0), elev, np.nan)

    height, width = elev.shape
    lon_vals = out_transform.c + (np.arange(width) + 0.5) * out_transform.a
    lat_vals = out_transform.f + (np.arange(height) + 0.5) * out_transform.e

    da_geo = xr.DataArray(
        elev,
        coords={"y": lat_vals, "x": lon_vals},
        dims=("y", "x"),
        name="elevation",
        attrs={"units": "m"},
    )
    da_geo = (
        da_geo.sortby("y", ascending=False)
        .sortby("x", ascending=True)
        .rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=False)
        .rio.write_crs(geo_crs, inplace=False)
        .rio.write_nodata(np.nan, inplace=False)
    )
    return da_geo, len(tif_files)


def compute_terrain_derivatives(
    da_utm: xr.DataArray,
    proj_crs: str,
    azimuth_deg: float,
    altitude_deg: float,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Menghitung slope dalam derajat dan hillshade 0-255 pada grid metrik UTM."""
    da_work = (
        da_utm.drop_vars("spatial_ref", errors="ignore")
        .sortby("y", ascending=True)
        .sortby("x", ascending=True)
        .transpose("y", "x")
    )
    x_vals = da_work.coords["x"].values.astype(np.float64)
    y_vals = da_work.coords["y"].values.astype(np.float64)
    dx = float(np.median(np.diff(x_vals)))
    dy = float(np.median(np.diff(y_vals)))

    elev = da_work.values.astype(np.float64)
    dz_dy, dz_dx = np.gradient(elev, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    az = np.radians(azimuth_deg)
    alt = np.radians(altitude_deg)
    sx = np.cos(alt) * np.sin(az)
    sy = np.cos(alt) * np.cos(az)
    sz = np.sin(alt)

    norm = np.sqrt(dz_dx**2 + dz_dy**2 + 1.0)
    illum = (-dz_dx * sx - dz_dy * sy + sz) / norm
    hillshade = np.where(np.isfinite(elev), np.clip(illum, 0.0, 1.0) * 255.0, np.nan)

    def wrap_da(arr: np.ndarray, name: str, units: str) -> xr.DataArray:
        out = xr.DataArray(
            arr,
            coords={"y": y_vals, "x": x_vals},
            dims=("y", "x"),
            name=name,
            attrs={"units": units},
        )
        return (
            out.sortby("y", ascending=False)
            .sortby("x", ascending=True)
            .rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=False)
            .rio.write_crs(proj_crs, inplace=False)
            .rio.write_nodata(np.nan, inplace=False)
        )

    return wrap_da(hillshade, "hillshade", "0-255"), wrap_da(slope_deg, "slope", "deg")


def prep_rio_geo(da: xr.DataArray, geo_crs: str) -> xr.DataArray:
    """Menyiapkan DataArray geografis berdimensi y/x untuk operasi rioxarray."""
    lat_name = "lat" if "lat" in da.dims else ("latitude" if "latitude" in da.dims else "y")
    lon_name = "lon" if "lon" in da.dims else ("longitude" if "longitude" in da.dims else "x")
    out = da.drop_vars("spatial_ref", errors="ignore")
    rename_map: dict[str, str] = {}
    if lat_name != "y":
        rename_map[lat_name] = "y"
    if lon_name != "x":
        rename_map[lon_name] = "x"
    if rename_map:
        out = out.rename(rename_map)
    return (
        out.sortby("y", ascending=False)
        .sortby("x", ascending=True)
        .transpose("y", "x")
        .rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=False)
        .rio.write_crs(geo_crs, inplace=False)
        .rio.write_nodata(np.nan, inplace=False)
    )


def save_pygmt_nc(da: xr.DataArray, out_path: Path) -> None:
    """Menyimpan grid geografis berdimensi lat/lon naik untuk PyGMT."""
    lat_name = "lat" if "lat" in da.dims else "y"
    lon_name = "lon" if "lon" in da.dims else "x"
    out = da.drop_vars("spatial_ref", errors="ignore")
    rename_map: dict[str, str] = {}
    if lat_name != "lat":
        rename_map[lat_name] = "lat"
    if lon_name != "lon":
        rename_map[lon_name] = "lon"
    if rename_map:
        out = out.rename(rename_map)
    out = out.sortby("lat", ascending=True).sortby("lon", ascending=True).transpose("lat", "lon")
    out = out.copy(deep=False)
    out.attrs = {k: v for k, v in out.attrs.items() if k != "_FillValue"}
    out.encoding = {k: v for k, v in out.encoding.items() if k != "_FillValue"}
    out.to_netcdf(out_path)


def force_cpt_nan(cpt_path: Path, color: str) -> None:
    """Mengganti entri warna NaN (N) pada berkas CPT GMT."""
    lines = cpt_path.read_text(encoding="utf-8").splitlines()
    out, replaced = [], False
    for line in lines:
        s = line.lstrip()
        if s == "N" or s.startswith("N ") or s.startswith("N\t"):
            out.append(f"N\t{color}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"N\t{color}")
    cpt_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def pearson_r(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Menghitung korelasi Pearson pada sel valid."""
    valid = mask & np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(valid) < 5:
        return float("nan")
    va = a[valid]
    vb = b[valid]
    if np.std(va) == 0.0 or np.std(vb) == 0.0:
        return float("nan")
    return float(np.corrcoef(va, vb)[0, 1])


def process_dem_and_overlay(
    config_path: Path, dem_dir_override: Path | None, output_png: Path
) -> None:
    """Memproses DEM, menguji korelasi terhadap gravitasi, dan membuat peta 4 panel."""
    cfg = load_config(config_path)
    icgem_cfg = cfg["icgem"]
    crs_cfg = cfg["crs"]
    dem_cfg = cfg["dem"]
    focus_bbox = cfg["study_area"]["focus_bbox"]

    geo_crs = crs_cfg["geographic"]
    proj_crs = crs_cfg["projected"]
    dem_dir = dem_dir_override if dem_dir_override is not None else Path(dem_cfg["input_dir"])
    target_res_m = float(dem_cfg.get("target_res_m", 250.0))
    azimuth_deg = float(dem_cfg.get("azimuth_deg", 315.0))
    altitude_deg = float(dem_cfg.get("altitude_deg", 45.0))
    contour_levels = [float(v) for v in dem_cfg.get("elevation_contours_m", [500, 1000, 2000])]
    source_label = str(dem_cfg.get("source_label", "DEM"))

    stem = Path(icgem_cfg["input_file"]).stem
    processed_dir = Path("data/processed")
    gis_dir = Path("outputs/gis")
    processed_dir.mkdir(parents=True, exist_ok=True)
    gis_dir.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    # 1. Mosaik dan downsampling DEM
    da_dem_geo, n_tiles = load_dem_mosaic(
        dem_dir, focus_bbox, geo_crs, target_res_m, margin_deg=0.1
    )
    da_dem_utm = da_dem_geo.rio.reproject(
        proj_crs,
        resolution=target_res_m,
        resampling=Resampling.bilinear,
        nodata=np.nan,
    )
    da_hs_utm, da_slope_utm = compute_terrain_derivatives(
        da_dem_utm, proj_crs, azimuth_deg, altitude_deg
    )
    da_hs_geo = da_hs_utm.rio.reproject_match(
        da_dem_geo, resampling=Resampling.bilinear, nodata=np.nan
    )

    dem_tif = gis_dir / "jabar_dem_utm48s.tif"
    hs_tif = gis_dir / "jabar_dem_hillshade_utm48s.tif"
    slope_tif = gis_dir / "jabar_dem_slope_utm48s.tif"
    da_dem_utm.rio.to_raster(dem_tif, driver="GTiff", compress="LZW")
    da_hs_utm.rio.to_raster(hs_tif, driver="GTiff", compress="LZW")
    da_slope_utm.rio.to_raster(slope_tif, driver="GTiff", compress="LZW")
    da_dem_geo.to_netcdf(processed_dir / "jabar_dem_geo.nc")

    dem_vals = da_dem_utm.values
    slope_vals = da_slope_utm.values
    print(f"=== Pemrosesan DEM ({source_label}) ===")
    print(f"Jumlah ubin      : {n_tiles} berkas dari {dem_dir}")
    print(f"Dimensi UTM 48S  : {da_dem_utm.shape} (resolusi ~{target_res_m:.0f} m)")
    print(
        f"Rentang elevasi  : min={np.nanmin(dem_vals):.1f}, max={np.nanmax(dem_vals):.1f}, "
        f"mean={np.nanmean(dem_vals):.1f} m"
    )
    print(
        f"Rentang slope    : mean={np.nanmean(slope_vals):.2f}, p95={np.nanpercentile(slope_vals, 95):.2f}, "
        f"max={np.nanmax(slope_vals):.2f} deg"
    )

    # 2. Uji korelasi topografi vs anomali gravitasi di daratan focus_bbox
    csb_nc = processed_dir / f"{stem}_utm.nc"
    if not csb_nc.exists():
        raise FileNotFoundError(
            f"Berkas tidak ditemukan: {csb_nc}. Jalankan io_icgem terlebih dahulu."
        )

    da_csb_utm = load_utm_grid(csb_nc, icgem_cfg.get("functional"))
    if da_csb_utm.rio.crs is None:
        da_csb_utm = da_csb_utm.rio.write_crs(proj_crs, inplace=False)

    da_csb_focus = prep_rio_geo(
        crop_geo_da(
            da_csb_utm.rio.reproject(geo_crs, resampling=Resampling.bilinear, nodata=np.nan),
            focus_bbox,
            margin_deg=0.0,
        ),
        geo_crs,
    )
    dem_on_grav = da_dem_geo.rio.reproject_match(
        da_csb_focus, resampling=Resampling.average, nodata=np.nan
    ).values
    slope_on_grav = da_slope_utm.rio.reproject_match(
        da_csb_focus, resampling=Resampling.average, nodata=np.nan
    ).values

    land_mask = np.isfinite(dem_on_grav) & (dem_on_grav > 10.0)
    print("\n=== Korelasi Elevasi & Slope vs Gravitasi (Daratan Focus, > 10 m) ===")
    print(f"Jumlah sel uji   : {int(np.count_nonzero(land_mask))} sel (~0.05 deg)")
    print(
        f"  {'CSB (mentah)':<18} | r_elev={pearson_r(da_csb_focus.values, dem_on_grav, land_mask):7.4f} | "
        f"r_slope={pearson_r(da_csb_focus.values, slope_on_grav, land_mask):7.4f}"
    )

    bg_path = Path("data/raw/icgem/xgm2019e_jabar_bg.gdf")
    if bg_path.exists():
        da_bg_raw, _ = load_geo_grid(bg_path, "gravity_anomaly_bg", geo_crs)
        da_bg_match = da_bg_raw.rio.reproject_match(
            da_csb_focus, resampling=Resampling.bilinear, nodata=np.nan
        )
        diff_arr = da_csb_focus.values - da_bg_match.values
        diff_mean = float(np.nanmean(diff_arr[land_mask]))
        print(
            f"  {'BG (mentah)':<18} | r_elev={pearson_r(da_bg_match.values, dem_on_grav, land_mask):7.4f} | "
            f"r_slope={pearson_r(da_bg_match.values, slope_on_grav, land_mask):7.4f}"
        )
        print(
            f"  {'CSB - BG':<18} | r_elev={pearson_r(diff_arr, dem_on_grav, land_mask):7.4f} | "
            f"r_slope={pearson_r(diff_arr, slope_on_grav, land_mask):7.4f}"
        )
        print(
            f"  {'|CSB-BG - mean|':<18} | r_elev={pearson_r(np.abs(diff_arr - diff_mean), dem_on_grav, land_mask):7.4f} | "
            f"r_slope={pearson_r(np.abs(diff_arr - diff_mean), slope_on_grav, land_mask):7.4f}"
        )

    filter_grids_geo: dict[str, xr.DataArray] = {}
    for key in ("residual", "thdr", "tdr"):
        nc_path = processed_dir / f"{stem}_{key}_utm.nc"
        if not nc_path.exists():
            raise FileNotFoundError(
                f"Berkas tidak ditemukan: {nc_path}. Jalankan filters terlebih dahulu."
            )
        da_f = load_utm_grid(nc_path, preferred_var=key)
        if da_f.rio.crs is None:
            da_f = da_f.rio.write_crs(proj_crs, inplace=False)
        da_f_geo = da_f.rio.reproject(
            geo_crs, resampling=Resampling.bilinear, nodata=np.nan
        )
        da_f_focus = prep_rio_geo(
            crop_geo_da(da_f_geo, focus_bbox, margin_deg=0.0), geo_crs
        ).rio.reproject_match(da_csb_focus, resampling=Resampling.bilinear, nodata=np.nan)
        print(
            f"  {key.upper() + ' (CSB)':<18} | r_elev={pearson_r(da_f_focus.values, dem_on_grav, land_mask):7.4f} | "
            f"r_slope={pearson_r(da_f_focus.values, slope_on_grav, land_mask):7.4f}"
        )
        filter_grids_geo[key] = crop_geo_da(da_f_geo, focus_bbox, margin_deg=0.1)

    # 3. Buat peta tumpang susun 4 panel PyGMT memakai shading bawaan (-I)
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
    margin_bottom = 1.4
    title_box_y = margin_bottom + dy_step + panel_h + 1.05
    canvas_w = margin_left + dx_step + panel_w + margin_right
    canvas_h = title_box_y + 1.40

    water_rgb = "225/236/244"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        elev_crop_rio = prep_rio_geo(
            crop_geo_da(da_dem_geo, focus_bbox, margin_deg=0.1), geo_crs
        )
        hs_crop_rio = prep_rio_geo(
            crop_geo_da(da_hs_geo, focus_bbox, margin_deg=0.1), geo_crs
        ).assign_coords(y=elev_crop_rio.coords["y"], x=elev_crop_rio.coords["x"])

        hs_vals = hs_crop_rio.values.astype(np.float64)
        hs_flat = float(np.sin(np.radians(altitude_deg)) * 255.0)
        raw_int = (hs_vals - hs_flat) / max(hs_flat, 1.0)
        # Area laut (NaN) disetel 0.0 agar tidak mengubah warna dasar sama sekali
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

        da_illum_dem = elev_crop_rio.copy(data=illum_dem_vals)
        da_illum_dem.name = "shading"
        da_illum_dem.attrs = {}
        save_pygmt_nc(da_illum_dem, illum_dem_nc)

        da_illum_grav = elev_crop_rio.copy(data=illum_grav_vals)
        da_illum_grav.name = "shading"
        da_illum_grav.attrs = {}
        save_pygmt_nc(da_illum_grav, illum_grav_nc)

        elev_focus = crop_geo_da(da_dem_geo, focus_bbox, margin_deg=0.0).values
        elev_finite = elev_focus[np.isfinite(elev_focus)]
        if elev_finite.size == 0:
            raise ValueError("Grid DEM kosong pada area fokus Jawa Barat.")
        elev_max = float(np.max(elev_finite))
        elev_hi = max(float(np.percentile(elev_finite, 99.8)), 500.0)
        valid_contours = [lv for lv in contour_levels if lv < elev_max]

        elev_cpt = tmp / "elev.cpt"
        pygmt.makecpt(cmap="elevation", series=[0, elev_hi], background=True, output=str(elev_cpt))
        force_cpt_nan(elev_cpt, water_rgb)

        panel_specs = [
            {
                "key": "dem",
                "title": f"Elevasi dan Hillshade ({source_label})",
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
            ("residual", "Residual CSB dan Hillshade", "mGal", "polar", "sym98", "1/0.7p,black", "xaf", True, False),
            ("thdr", "THDR CSB dan Hillshade", "mGal/km", "turbo", "zero_p98", "1/0.7p,white", "xaf", False, False),
            ("tdr", "TDR CSB (Kontur 0 deg)", "deg", "polar", "tdr", "1/0.7p,gray20,-", "xa45f15", False, True),
        ]

        for key, title, unit, cmap, mode, shore_pen, cbar_frame, use_cont, use_zero in overlay_defs:
            da_p = filter_grids_geo[key]
            grid_raw_nc = tmp / f"{key}.nc"
            save_pygmt_nc(da_p, grid_raw_nc)

            # Samakan dimensi ke grid 250 m dengan nearest agar blok asli gravitasi tetap utuh
            da_p_match = (
                prep_rio_geo(da_p, geo_crs)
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
                fig.coast(
                    region=region,
                    projection=proj,
                    resolution="h",
                    water=water_rgb,
                )
            if spec["elev_contours"] and valid_contours:
                fig.grdcontour(
                    grid=str(elev_nc),
                    region=region,
                    projection=proj,
                    levels=valid_contours,
                    pen="0.35p,gray35",
                )
            if spec["zero_contour"]:
                fig.grdcontour(
                    grid=str(spec["contour_nc"]),
                    region=region,
                    projection=proj,
                    levels=[0],
                    pen="0.65p,black",
                )
            fig.coast(
                region=region,
                projection=proj,
                shorelines=spec["shore_pen"],
                resolution="h",
            )
            fig.basemap(
                region=region,
                projection=proj,
                frame=[
                    f"WSne+t{spec['title']}",
                    "xa0.5f0.25",
                    "ya0.5f0.25",
                ],
            )
            fig.colorbar(
                cmap=str(spec["cpt"]),
                position=f"JMR+o0.35c/0c+w{cbar_len:.2f}c/0.26c{spec['cbar_extra']}",
                frame=[f"{spec['cbar_frame']}+l{spec['unit']}"],
            )

        fig.shift_origin(
            xshift=f"{-cur_x:.2f}c",
            yshift=f"{title_box_y - cur_y:.2f}c",
        )
        fig.text(
            region=[0, canvas_w, 0, 1.0],
            projection=f"X{canvas_w:.2f}c/1.0c",
            x=canvas_w / 2.0,
            y=0.45,
            text="Integrasi Topografi DEM dan Filter Gravitasi Jawa Barat (XGM2019e_2159 CSB)",
            font="13p,Helvetica-Bold",
            justify="CM",
            no_clip=True,
        )

        fig.savefig(str(output_png), dpi=300)
        print("\n=== Keluaran Tersimpan ===")
        print(f"  - {dem_tif}")
        print(f"  - {hs_tif}")
        print(f"  - {slope_tif}")
        print(f"  - {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Integrasi mosaik DEM, hillshade, uji korelasi, dan peta overlay PyGMT."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    parser.add_argument(
        "--dem-dir",
        type=Path,
        default=None,
        help="Opsional: lokasi folder berisi ubin GeoTIFF DEM.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/maps/jabar_dem_gravity_overlay.png"),
        help="Lokasi berkas gambar PNG keluaran.",
    )
    args = parser.parse_args()
    process_dem_and_overlay(args.config, args.dem_dir, args.output)


if __name__ == "__main__":
    main()
