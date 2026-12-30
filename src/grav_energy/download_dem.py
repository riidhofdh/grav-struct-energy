from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pygmt
import rioxarray  # noqa: F401

from .io_icgem import load_config


def download_earth_relief(
    config_path: Path,
    resolution: str,
    margin_deg: float,
    keep_bathymetry: bool,
) -> Path:
    """Mengunduh DEM global terbuka melalui PyGMT dan menyimpan sebagai GeoTIFF."""
    cfg = load_config(config_path)
    focus_bbox = cfg["study_area"]["focus_bbox"]
    geo_crs = cfg["crs"]["geographic"]
    dem_dir = Path(cfg["dem"]["input_dir"])

    region = [
        float(focus_bbox["lon_min"]) - margin_deg,
        float(focus_bbox["lon_max"]) + margin_deg,
        float(focus_bbox["lat_min"]) - margin_deg,
        float(focus_bbox["lat_max"]) + margin_deg,
    ]

    print(f"Mengunduh Earth Relief ({resolution}) untuk region {region} ...")
    da = pygmt.datasets.load_earth_relief(resolution=resolution, region=region)
    da = da.drop_vars("spatial_ref", errors="ignore").astype(np.float32)

    lat_name = next((c for c in ("lat", "latitude", "y") if c in da.dims), str(da.dims[0]))
    lon_name = next((c for c in ("lon", "longitude", "x") if c in da.dims), str(da.dims[1]))

    if not keep_bathymetry:
        da = da.where(da >= 0.0, np.nan).astype(np.float32)

    da = da.sortby(lat_name, ascending=False).sortby(lon_name, ascending=True)
    da = da.transpose(lat_name, lon_name)
    da.name = "elevation"
    da.attrs = {"units": "m", "source": f"GMT earth_relief_{resolution}"}

    da = da.rio.set_spatial_dims(x_dim=lon_name, y_dim=lat_name, inplace=False)
    da = da.rio.write_crs(geo_crs, inplace=False)
    da = da.rio.write_nodata(np.nan, inplace=False)

    dem_dir.mkdir(parents=True, exist_ok=True)
    out_path = dem_dir / f"jabar_earth_relief_{resolution}.tif"
    da.rio.to_raster(out_path, driver="GTiff", compress="LZW")

    vals = da.values
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Tersimpan        : {out_path} ({size_mb:.2f} MB)")
    print(f"Dimensi grid     : {da.shape}")
    print(
        f"Rentang elevasi  : min={np.nanmin(vals):.1f}, max={np.nanmax(vals):.1f}, "
        f"mean={np.nanmean(vals):.1f} m"
    )
    print(f"Mode laut        : {'disertakan' if keep_bathymetry else 'dimask ke NaN (< 0 m)'}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unduh otomatis grid elevasi global terbuka via PyGMT ke GeoTIFF."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="03s",
        help="Resolusi GMT earth_relief (contoh: 03s ~90 m, 15s ~450 m).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.15,
        help="Penyangga batas unduhan di luar focus_bbox dalam derajat.",
    )
    parser.add_argument(
        "--keep-bathymetry",
        action="store_true",
        help="Pertahankan nilai kedalaman laut (< 0 m) alih-alih mengubahnya ke NaN.",
    )
    args = parser.parse_args()
    download_earth_relief(
        args.config,
        args.resolution,
        args.margin,
        args.keep_bathymetry,
    )


if __name__ == "__main__":
    main()
