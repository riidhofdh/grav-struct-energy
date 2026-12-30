from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import numpy as np
import pygmt
import rasterio.enums
import rioxarray  # noqa: F401
import xarray as xr

from .filters import load_utm_grid
from .io_icgem import load_config


def compute_mercator_height_cm(region: list[float], width_cm: float) -> float:
    """Menghitung tinggi panel Mercator yang proporsional terhadap lebar."""
    lon_min, lon_max, lat_min, lat_max = region
    dx = math.radians(lon_max - lon_min)
    y_min = math.log(math.tan(math.pi / 4.0 + math.radians(lat_min) / 2.0))
    y_max = math.log(math.tan(math.pi / 4.0 + math.radians(lat_max) / 2.0))
    dy = y_max - y_min
    return width_cm * (dy / dx)


def reproject_and_crop_geo(
    nc_path: Path,
    src_crs: str,
    dst_crs: str,
    focus_bbox: dict,
    var_name: str,
    margin_deg: float = 0.1,
) -> xr.DataArray:
    """Memproyeksikan grid UTM ke lon/lat dan memotong ke sekitar focus_bbox."""
    da = load_utm_grid(nc_path, preferred_var=var_name)
    if da.rio.crs is None:
        da = da.rio.write_crs(src_crs, inplace=False)

    da_geo = da.rio.reproject(
        dst_crs,
        resampling=rasterio.enums.Resampling.bilinear,
        nodata=np.nan,
    )
    y_name = "y" if "y" in da_geo.dims else str(da_geo.dims[0])
    x_name = "x" if "x" in da_geo.dims else str(da_geo.dims[1])

    da_clean = (
        da_geo.drop_vars("spatial_ref", errors="ignore")
        .sortby(y_name, ascending=True)
        .sortby(x_name, ascending=True)
        .transpose(y_name, x_name)
        .rename({y_name: "lat", x_name: "lon"})
    )

    lon_min = float(focus_bbox["lon_min"]) - margin_deg
    lon_max = float(focus_bbox["lon_max"]) + margin_deg
    lat_min = float(focus_bbox["lat_min"]) - margin_deg
    lat_max = float(focus_bbox["lat_max"]) + margin_deg

    return da_clean.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))


def compute_color_bounds(arr: np.ndarray, mode: str) -> tuple[float, float]:
    """Menentukan batas skala warna berbasis persentil di area fokus."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("Grid kosong setelah pemotongan focus_bbox.")
    if mode == "full":
        return float(np.min(finite)), float(np.max(finite))
    if mode == "sym98":
        lim = float(np.percentile(np.abs(finite), 98))
        lim = max(lim, 1e-6)
        return -lim, lim
    if mode == "zero_p98":
        hi = float(np.percentile(finite, 98))
        return 0.0, max(hi, 1e-6)
    if mode == "tdr":
        return -90.0, 90.0
    raise ValueError(f"Mode skala warna tidak dikenal: {mode}")


def make_four_panel_map(config_path: Path, output_png: Path) -> None:
    """Membuat peta 4 panel PyGMT (Regional, Residual, THDR, dan TDR)."""
    cfg = load_config(config_path)
    icgem_cfg = cfg["icgem"]
    crs_cfg = cfg["crs"]
    focus_bbox = cfg["study_area"]["focus_bbox"]
    uc_km = float(cfg["filters"]["upward_continuation_height_m"]) / 1000.0

    stem = Path(icgem_cfg["input_file"]).stem
    processed_dir = Path("data/processed")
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

    panels = [
        {
            "key": "regional",
            "title": f"Regional (UC {uc_km:.0f} km)",
            "unit": "mGal",
            "cmap": "roma",
            "reverse": True,
            "scale_mode": "full",
            "shore_pen": "1/0.7p,black",
            "cbar_frame": "xaf",
            "zero_contour": False,
        },
        {
            "key": "residual",
            "title": "Residual (CSB - Regional)",
            "unit": "mGal",
            "cmap": "polar",
            "reverse": False,
            "scale_mode": "sym98",
            "shore_pen": "1/0.7p,black",
            "cbar_frame": "xaf",
            "zero_contour": False,
        },
        {
            "key": "thdr",
            "title": "THDR (Residual)",
            "unit": "mGal/km",
            "cmap": "turbo",
            "reverse": False,
            "scale_mode": "zero_p98",
            "shore_pen": "1/0.7p,white",
            "cbar_frame": "xaf",
            "zero_contour": False,
        },
        {
            "key": "tdr",
            "title": "Tilt Derivative (Kontur 0 deg)",
            "unit": "deg",
            "cmap": "polar",
            "reverse": False,
            "scale_mode": "tdr",
            "shore_pen": "1/0.7p,gray25",
            "cbar_frame": "xa45f15",
            "zero_contour": True,
        },
    ]

    output_png.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        prepared = []
        print(f"Area peta fokus  : {region}")
        print(f"Ukuran panel     : {panel_w:.2f} x {panel_h:.2f} cm ({proj})")
        print(f"Ukuran kanvas    : {canvas_w:.2f} x {canvas_h:.2f} cm")
        for p in panels:
            nc_in = processed_dir / f"{stem}_{p['key']}_utm.nc"
            if not nc_in.exists():
                raise FileNotFoundError(
                    f"Berkas tidak ditemukan: {nc_in}. Jalankan filters terlebih dahulu."
                )
            da_geo = reproject_and_crop_geo(
                nc_in,
                crs_cfg["projected"],
                crs_cfg["geographic"],
                focus_bbox,
                var_name=p["key"],
            )
            nc_geo = tmp / f"{p['key']}_geo.nc"
            da_geo.to_netcdf(nc_geo)

            vals = da_geo.values
            vmin, vmax = compute_color_bounds(vals, p["scale_mode"])
            cpt_path = tmp / f"{p['key']}.cpt"
            pygmt.makecpt(
                cmap=p["cmap"],
                series=[vmin, vmax],
                reverse=p["reverse"],
                background=True,
                output=str(cpt_path),
            )
            print(
                f"  {p['key']:<8} -> data [{np.nanmin(vals):7.2f}, {np.nanmax(vals):7.2f}], "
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

        # Geser awal ke area positif kertas agar sisi kiri tidak pernah terpotong
        fig.shift_origin(xshift="1.5c", yshift="1.5c")

        # Bingkai kanvas putih bertepi halus agar margin keempat sisi terjaga saat crop
        fig.plot(
            x=[0, canvas_w, canvas_w, 0],
            y=[0, 0, canvas_h, canvas_h],
            region=[0, canvas_w, 0, canvas_h],
            projection=f"X{canvas_w:.2f}c/{canvas_h:.2f}c",
            close=True,
            fill="white",
            pen="0.6p,gray85",
        )

        # Posisi kiri-bawah tiap panel terhadap sudut kiri-bawah kanvas
        positions = [
            (margin_left, margin_bottom + dy_step),
            (margin_left + dx_step, margin_bottom + dy_step),
            (margin_left, margin_bottom),
            (margin_left + dx_step, margin_bottom),
        ]
        cur_x, cur_y = 0.0, 0.0

        for (p, nc_geo, cpt_path), (tx, ty) in zip(prepared, positions):
            dx = tx - cur_x
            dy = ty - cur_y
            if abs(dx) > 1e-6 or abs(dy) > 1e-6:
                fig.shift_origin(xshift=f"{dx:.2f}c", yshift=f"{dy:.2f}c")
            cur_x, cur_y = tx, ty

            fig.grdimage(
                grid=str(nc_geo),
                region=region,
                projection=proj,
                cmap=str(cpt_path),
            )
            if p["zero_contour"]:
                fig.grdcontour(
                    grid=str(nc_geo),
                    region=region,
                    projection=proj,
                    levels=[0],
                    pen="0.65p,black",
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
            cbar_extra = "+e" if p["scale_mode"] in {"sym98", "zero_p98"} else ""
            fig.colorbar(
                cmap=str(cpt_path),
                position=f"JMR+o0.35c/0c+w{cbar_len:.2f}c/0.26c{cbar_extra}",
                frame=[f"{p['cbar_frame']}+l{p['unit']}"],
            )

        # Judul utama terpusat terhadap lebar kanvas penuh
        fig.shift_origin(
            xshift=f"{-cur_x:.2f}c",
            yshift=f"{title_box_y - cur_y:.2f}c",
        )
        fig.text(
            region=[0, canvas_w, 0, 1.0],
            projection=f"X{canvas_w:.2f}c/1.0c",
            x=canvas_w / 2.0,
            y=0.45,
            text="Analisis Gravitasi & Filter Struktur Jawa Barat (XGM2019e_2159 CSB)",
            font="13p,Helvetica-Bold",
            justify="CM",
            no_clip=True,
        )

        fig.savefig(str(output_png), dpi=300)
        print(f"Peta tersimpan   : {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Membuat peta 4 panel PyGMT dari hasil filter gravitasi."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/maps/jabar_gravity_4panel.png"),
        help="Lokasi berkas gambar PNG keluaran.",
    )
    args = parser.parse_args()
    make_four_panel_map(args.config, args.output)


if __name__ == "__main__":
    main()
