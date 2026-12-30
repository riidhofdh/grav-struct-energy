from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import harmonica as hm
import numpy as np
import pygmt
import rasterio.enums
import rioxarray  # noqa: F401
import xarray as xr

from .filters import (
    build_padded_dataarray,
    fill_invalid_nearest,
    format_output_da,
    unpad_array,
)
from .io_icgem import load_config, read_gdf_header, select_gravity_variable
from .plots import compute_mercator_height_cm


def load_geo_grid(
    gdf_path: Path, preferred_var: str | None, geo_crs: str
) -> tuple[xr.DataArray, dict[str, str]]:
    """Membaca grid ICGEM .gdf menjadi DataArray geografis ber-CRS."""
    if not gdf_path.exists():
        raise FileNotFoundError(f"Berkas tidak ditemukan: {gdf_path}")
    header = read_gdf_header(gdf_path)
    ds = hm.load_icgem_gdf(gdf_path)
    var_name = select_gravity_variable(ds, preferred_var)
    da = ds[var_name]

    gap_str = header.get("gapvalue")
    if gap_str is not None:
        da = da.where(da != float(gap_str))

    lat_name = "latitude" if "latitude" in da.coords else "lat"
    lon_name = "longitude" if "longitude" in da.coords else "lon"
    da_geo = da.sortby(lat_name, ascending=False).sortby(lon_name, ascending=True)
    da_geo = da_geo.rio.set_spatial_dims(x_dim=lon_name, y_dim=lat_name, inplace=False)
    da_geo = da_geo.rio.write_crs(geo_crs, inplace=False)
    da_geo = da_geo.rio.write_nodata(np.nan, inplace=False)
    return da_geo, header


def crop_geo_da(
    da: xr.DataArray, focus_bbox: dict, margin_deg: float = 0.0
) -> xr.DataArray:
    """Menyeragamkan nama dimensi lat/lon dan memotong ke sekitar focus_bbox."""
    lat_name = (
        "latitude"
        if "latitude" in da.coords
        else ("lat" if "lat" in da.coords else "y")
    )
    lon_name = (
        "longitude"
        if "longitude" in da.coords
        else ("lon" if "lon" in da.coords else "x")
    )
    da_clean = (
        da.drop_vars("spatial_ref", errors="ignore")
        .sortby(lat_name, ascending=True)
        .sortby(lon_name, ascending=True)
        .transpose(lat_name, lon_name)
    )
    rename_map: dict[str, str] = {}
    if lat_name != "lat":
        rename_map[lat_name] = "lat"
    if lon_name != "lon":
        rename_map[lon_name] = "lon"
    if rename_map:
        da_clean = da_clean.rename(rename_map)

    return da_clean.sel(
        lon=slice(
            float(focus_bbox["lon_min"]) - margin_deg,
            float(focus_bbox["lon_max"]) + margin_deg,
        ),
        lat=slice(
            float(focus_bbox["lat_min"]) - margin_deg,
            float(focus_bbox["lat_max"]) + margin_deg,
        ),
    )


def run_filter_stack(
    arr_raw: np.ndarray,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    dx: float,
    dy: float,
    uc_height_m: float,
    smooth_height_m: float,
    pad_cells: int,
) -> dict[str, np.ndarray]:
    """Menghitung regional, residual, THDR, FVD (+z ke bawah), dan TDR."""
    arr_filled = fill_invalid_nearest(arr_raw)
    da_pad = build_padded_dataarray(arr_filled, x_vals, y_vals, dx, dy, pad_cells)
    reg_pad = hm.upward_continuation(da_pad, uc_height_m)
    regional = unpad_array(np.asarray(reg_pad.values, dtype=np.float64), pad_cells)
    residual = arr_filled - regional

    da_res_pad = build_padded_dataarray(residual, x_vals, y_vals, dx, dy, pad_cells)
    if smooth_height_m > 0:
        da_res_pad = hm.upward_continuation(da_res_pad, smooth_height_m)
        res_for_deriv = unpad_array(
            np.asarray(da_res_pad.values, dtype=np.float64), pad_cells
        )
    else:
        res_for_deriv = residual

    dg_dy, dg_dx = np.gradient(res_for_deriv, dy / 1000.0, dx / 1000.0)
    thdr = np.hypot(dg_dx, dg_dy)

    fvd_up_pad = hm.derivative_upward(da_res_pad)
    fvd_up = unpad_array(np.asarray(fvd_up_pad.values, dtype=np.float64), pad_cells)
    fvd_down = -fvd_up * 1000.0
    tdr_deg = np.degrees(np.arctan2(fvd_down, thdr))

    return {
        "regional": regional,
        "residual": residual,
        "thdr": thdr,
        "fvd": fvd_down,
        "tdr": tdr_deg,
    }


def summarize_pair(
    label: str, a: np.ndarray, b: np.ndarray, unit: str
) -> dict[str, float]:
    """Mencetak statistik selisih (a - b) dan korelasi Pearson."""
    mask = np.isfinite(a) & np.isfinite(b)
    va = a[mask]
    vb = b[mask]
    d = va - vb
    corr = (
        float(np.corrcoef(va, vb)[0, 1])
        if np.std(va) > 0 and np.std(vb) > 0
        else float("nan")
    )
    stats = {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "std": float(np.std(d)),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "min": float(np.min(d)),
        "max": float(np.max(d)),
        "p05": float(np.percentile(d, 5)),
        "p95": float(np.percentile(d, 95)),
        "corr": corr,
    }
    print(
        f"  {label:<16} | r={corr:6.4f} | mean={stats['mean']:8.3f} | "
        f"std={stats['std']:7.3f} | rmse={stats['rmse']:7.3f} | "
        f"[{stats['min']:8.3f}, {stats['max']:8.3f}] {unit}"
    )
    return stats


def color_bounds(arr: np.ndarray, mode: str) -> tuple[float, float]:
    """Menentukan rentang warna panel perbandingan."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("Grid kosong setelah pemotongan focus_bbox.")
    if mode == "full":
        lo, hi = float(np.min(finite)), float(np.max(finite))
        return lo, hi if hi > lo else lo + 1e-6
    if mode == "p2_p98":
        lo, hi = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
        return lo, hi if hi > lo else lo + 1e-6
    if mode == "sym98":
        lim = max(float(np.percentile(np.abs(finite), 98)), 1e-6)
        return -lim, lim
    raise ValueError(f"Mode warna tidak dikenal: {mode}")


def compare_grids(
    config_path: Path, csb_path: Path, bg_path: Path, output_png: Path
) -> None:
    """Membandingkan grid CSB terhadap BG dari nilai mentah hingga filter."""
    cfg = load_config(config_path)
    crs_geo = cfg["crs"]["geographic"]
    crs_proj = cfg["crs"]["projected"]
    focus_bbox = cfg["study_area"]["focus_bbox"]
    filt_cfg = cfg["filters"]

    uc_height_m = float(filt_cfg["upward_continuation_height_m"])
    smooth_height_m = float(filt_cfg.get("deriv_smooth_height_m", 0.0))
    pad_cells = int(filt_cfg.get("pad_cells", 20))

    da_csb_geo, hdr_csb = load_geo_grid(csb_path, "gravity_anomaly_csb", crs_geo)
    da_bg_geo, hdr_bg = load_geo_grid(bg_path, "gravity_anomaly_bg", crs_geo)

    lat_c = "latitude" if "latitude" in da_csb_geo.coords else "lat"
    lon_c = "longitude" if "longitude" in da_csb_geo.coords else "lon"
    lat_b = "latitude" if "latitude" in da_bg_geo.coords else "lat"
    lon_b = "longitude" if "longitude" in da_bg_geo.coords else "lon"
    if not (
        da_csb_geo.shape == da_bg_geo.shape
        and np.allclose(da_csb_geo.coords[lat_c].values, da_bg_geo.coords[lat_b].values)
        and np.allclose(da_csb_geo.coords[lon_c].values, da_bg_geo.coords[lon_b].values)
    ):
        raise ValueError("Koordinat grid geografis CSB dan BG tidak selaras.")

    diff_geo_vals = da_csb_geo.values - da_bg_geo.values
    da_diff_geo = da_csb_geo.copy(data=diff_geo_vals)

    print("=== Perbandingan Grid Geografis Mentah (CSB - BG) ===")
    print(f"CSB modelname    : {hdr_csb.get('modelname', '-')}")
    print(f"BG modelname     : {hdr_bg.get('modelname', '-')}")
    print(f"Dimensi grid     : {da_csb_geo.shape}")
    full_stats = summarize_pair(
        "Full (unduhan)", da_csb_geo.values, da_bg_geo.values, "mGal"
    )
    print(
        f"  {'Full persentil':<16} | median={full_stats['median']:8.3f} | "
        f"p05={full_stats['p05']:8.3f} | p95={full_stats['p95']:8.3f} mGal"
    )

    csb_focus_raw = crop_geo_da(da_csb_geo, focus_bbox, margin_deg=0.0)
    bg_focus_raw = crop_geo_da(da_bg_geo, focus_bbox, margin_deg=0.0)
    focus_stats = summarize_pair(
        "Focus (Jabar)", csb_focus_raw.values, bg_focus_raw.values, "mGal"
    )
    print(
        f"  {'Focus persentil':<16} | median={focus_stats['median']:8.3f} | "
        f"p05={focus_stats['p05']:8.3f} | p95={focus_stats['p95']:8.3f} mGal"
    )

    # Proyeksi selaras ke UTM untuk menguji stabilitas hasil filter
    da_csb_utm = da_csb_geo.rio.reproject(
        crs_proj, resampling=rasterio.enums.Resampling.bilinear, nodata=np.nan
    )
    da_bg_utm = da_bg_geo.rio.reproject_match(
        da_csb_utm, resampling=rasterio.enums.Resampling.bilinear, nodata=np.nan
    )

    y_name = "y" if "y" in da_csb_utm.dims else str(da_csb_utm.dims[0])
    x_name = "x" if "x" in da_csb_utm.dims else str(da_csb_utm.dims[1])

    work_csb = (
        da_csb_utm.drop_vars("spatial_ref", errors="ignore")
        .sortby(y_name, ascending=True)
        .sortby(x_name, ascending=True)
        .transpose(y_name, x_name)
    )
    work_bg = (
        da_bg_utm.drop_vars("spatial_ref", errors="ignore")
        .sortby(y_name, ascending=True)
        .sortby(x_name, ascending=True)
        .transpose(y_name, x_name)
    )

    x_vals = work_csb.coords[x_name].values.astype(np.float64)
    y_vals = work_csb.coords[y_name].values.astype(np.float64)
    dx = float(np.median(np.diff(x_vals)))
    dy = float(np.median(np.diff(y_vals)))

    arr_csb = work_csb.values.astype(np.float64)
    arr_bg = work_bg.values.astype(np.float64)
    shared_mask = np.isfinite(arr_csb) & np.isfinite(arr_bg)

    filt_csb = run_filter_stack(
        arr_csb, x_vals, y_vals, dx, dy, uc_height_m, smooth_height_m, pad_cells
    )
    filt_bg = run_filter_stack(
        arr_bg, x_vals, y_vals, dx, dy, uc_height_m, smooth_height_m, pad_cells
    )

    print("\n=== Perbandingan Produk Filter pada Area Fokus Jabar (CSB - BG) ===")
    products = [
        ("regional", "mGal"),
        ("residual", "mGal"),
        ("thdr", "mGal/km"),
        ("fvd", "mGal/km"),
        ("tdr", "deg"),
    ]
    focus_diffs_plot: dict[str, xr.DataArray] = {}
    tdr_same_sign = float("nan")

    for key, unit in products:
        da_c_utm = format_output_da(
            filt_csb[key], x_vals, y_vals, x_name, y_name, shared_mask, crs_proj, key, unit
        )
        da_b_utm = format_output_da(
            filt_bg[key], x_vals, y_vals, x_name, y_name, shared_mask, crs_proj, key, unit
        )
        da_c_geo_f = crop_geo_da(
            da_c_utm.rio.reproject(
                crs_geo, resampling=rasterio.enums.Resampling.bilinear, nodata=np.nan
            ),
            focus_bbox,
            margin_deg=0.0,
        )
        da_b_geo_f = crop_geo_da(
            da_b_utm.rio.reproject(
                crs_geo, resampling=rasterio.enums.Resampling.bilinear, nodata=np.nan
            ),
            focus_bbox,
            margin_deg=0.0,
        )
        summarize_pair(key, da_c_geo_f.values, da_b_geo_f.values, unit)

        if key == "tdr":
            m = np.isfinite(da_c_geo_f.values) & np.isfinite(da_b_geo_f.values)
            tdr_same_sign = float(
                np.mean(np.sign(da_c_geo_f.values[m]) == np.sign(da_b_geo_f.values[m]))
                * 100.0
            )
            print(f"  TDR sama tanda   : {tdr_same_sign:.2f}% terhadap kontur 0 deg")

        if key in {"residual", "thdr"}:
            diff_utm = format_output_da(
                filt_csb[key] - filt_bg[key],
                x_vals,
                y_vals,
                x_name,
                y_name,
                shared_mask,
                crs_proj,
                f"diff_{key}",
                unit,
            )
            diff_geo_p = crop_geo_da(
                diff_utm.rio.reproject(
                    crs_geo, resampling=rasterio.enums.Resampling.bilinear, nodata=np.nan
                ),
                focus_bbox,
                margin_deg=0.1,
            )
            focus_diffs_plot[key] = diff_geo_p

    # Buat peta perbandingan 4 panel PyGMT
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

    panel_specs = [
        {
            "key": "bg_raw",
            "da": crop_geo_da(da_bg_geo, focus_bbox, margin_deg=0.1),
            "title": "BG (ETOPO1 Pelat Sferis)",
            "unit": "mGal",
            "cmap": "roma",
            "reverse": True,
            "scale_mode": "full",
            "shore_pen": "1/0.7p,black",
        },
        {
            "key": "diff_raw",
            "da": crop_geo_da(da_diff_geo, focus_bbox, margin_deg=0.1),
            "title": f"Selisih CSB - BG (rata2 {focus_stats['mean']:.1f})",
            "unit": "mGal",
            "cmap": "turbo",
            "reverse": False,
            "scale_mode": "p2_p98",
            "shore_pen": "1/0.7p,white",
        },
        {
            "key": "diff_residual",
            "da": focus_diffs_plot["residual"],
            "title": "Selisih Residual (CSB - BG)",
            "unit": "mGal",
            "cmap": "polar",
            "reverse": False,
            "scale_mode": "sym98",
            "shore_pen": "1/0.7p,black",
        },
        {
            "key": "diff_thdr",
            "da": focus_diffs_plot["thdr"],
            "title": "Selisih THDR (CSB - BG)",
            "unit": "mGal/km",
            "cmap": "polar",
            "reverse": False,
            "scale_mode": "sym98",
            "shore_pen": "1/0.7p,black",
        },
    ]

    output_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        prepared = []
        print("\n=== Pembuatan Peta Perbandingan PyGMT ===")
        for p in panel_specs:
            nc_geo = tmp / f"{p['key']}.nc"
            p["da"].to_netcdf(nc_geo)
            vals = p["da"].values
            vmin, vmax = color_bounds(vals, p["scale_mode"])
            cpt_path = tmp / f"{p['key']}.cpt"
            pygmt.makecpt(
                cmap=p["cmap"],
                series=[vmin, vmax],
                reverse=p["reverse"],
                background=True,
                output=str(cpt_path),
            )
            print(
                f"  {p['key']:<14} -> data [{np.nanmin(vals):7.2f}, {np.nanmax(vals):7.2f}], "
                f"warna [{vmin:7.2f}, {vmax:7.2f}] {p['unit']}"
            )
            prepared.append((p, nc_geo, cpt_path))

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

        for (p, nc_geo, cpt_path), (tx, ty) in zip(prepared, positions):
            dx_s = tx - cur_x
            dy_s = ty - cur_y
            if abs(dx_s) > 1e-6 or abs(dy_s) > 1e-6:
                fig.shift_origin(xshift=f"{dx_s:.2f}c", yshift=f"{dy_s:.2f}c")
            cur_x, cur_y = tx, ty

            fig.grdimage(
                grid=str(nc_geo),
                region=region,
                projection=proj,
                cmap=str(cpt_path),
            )
            fig.coast(
                region=region,
                projection=proj,
                shorelines=p["shore_pen"],
                resolution="h",
            )
            fig.basemap(
                region=region,
                projection=proj,
                frame=[
                    f"WSne+t{p['title']}",
                    "xa0.5f0.25",
                    "ya0.5f0.25",
                ],
            )
            cbar_extra = "+e" if p["scale_mode"] in {"sym98", "p2_p98"} else ""
            fig.colorbar(
                cmap=str(cpt_path),
                position=f"JMR+o0.35c/0c+w{cbar_len:.2f}c/0.26c{cbar_extra}",
                frame=[f"xaf+l{p['unit']}"],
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
            text="Perbandingan XGM2019e_2159: CSB vs BG (Jawa Barat)",
            font="13p,Helvetica-Bold",
            justify="CM",
            no_clip=True,
        )

        fig.savefig(str(output_png), dpi=300)
        print(f"Peta tersimpan   : {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Membandingkan grid ICGEM CSB terhadap BG beserta filter strukturnya."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    parser.add_argument(
        "--csb",
        type=Path,
        default=Path("data/raw/icgem/xgm2019e_jabar_csb.gdf"),
        help="Lokasi berkas .gdf CSB.",
    )
    parser.add_argument(
        "--bg",
        type=Path,
        default=Path("data/raw/icgem/xgm2019e_jabar_bg.gdf"),
        help="Lokasi berkas .gdf BG.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/maps/jabar_csb_vs_bg_comparison.png"),
        help="Lokasi berkas gambar PNG keluaran.",
    )
    args = parser.parse_args()
    compare_grids(args.config, args.csb, args.bg, args.output)


if __name__ == "__main__":
    main()
