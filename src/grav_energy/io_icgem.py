from __future__ import annotations

import argparse
from pathlib import Path

import harmonica as hm
import numpy as np
import rasterio.enums
import rioxarray  # noqa: F401
import yaml


def load_config(config_path: Path) -> dict:
    """Membaca konfigurasi proyek dari berkas YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_gdf_header(gdf_path: Path) -> dict[str, str]:
    """Membaca pasangan kunci-nilai pada header .gdf sebelum end_of_head."""
    header: dict[str, str] = {}
    with gdf_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.lower().startswith("end_of_head"):
                break
            parts = line.split(None, 1)
            if len(parts) == 2:
                header[parts[0].lower()] = parts[1].strip()
    return header


def validate_header(header: dict[str, str], icgem_cfg: dict) -> list[str]:
    """Membandingkan parameter utama header .gdf terhadap konfigurasi YAML."""
    notes: list[str] = []
    checks = {
        "functional": icgem_cfg.get("functional"),
        "refsysname": icgem_cfg.get("reference_ellipsoid"),
        "tide_system": icgem_cfg.get("tide_system"),
        "unit": icgem_cfg.get("unit"),
    }
    for key, expected in checks.items():
        actual = header.get(key)
        if expected and actual and actual.lower() != str(expected).lower():
            notes.append(f"Mismatch {key}: header='{actual}', config='{expected}'")

    header_model = header.get("modelname", "")
    cfg_model = str(icgem_cfg.get("model_name", ""))
    if header_model and cfg_model and header_model.lower() != cfg_model.lower():
        notes.append(
            f"Catatan modelname: header='{header_model}', config='{cfg_model}'"
        )
    return notes


def select_gravity_variable(ds, preferred_name: str | None = None) -> str:
    """Memilih variabel anomali gravitasi dari Dataset hasil Harmonica."""
    data_vars = list(ds.data_vars)
    if not data_vars:
        raise ValueError("Tidak ada variabel data di dalam berkas .gdf.")
    if preferred_name and preferred_name in data_vars:
        return preferred_name
    non_height = [
        v for v in data_vars if "height" not in v.lower() and not v.lower().startswith("h_")
    ]
    return non_height[0] if non_height else data_vars[0]


def process_icgem_grid(config_path: Path) -> None:
    """Memuat grid ICGEM, memvalidasi header, serta mengekspor NetCDF dan GeoTIFF."""
    cfg = load_config(config_path)
    icgem_cfg = cfg["icgem"]
    crs_cfg = cfg["crs"]

    gdf_path = Path(icgem_cfg["input_file"])
    if not gdf_path.exists():
        raise FileNotFoundError(f"Berkas tidak ditemukan: {gdf_path}")

    header = read_gdf_header(gdf_path)
    notes = validate_header(header, icgem_cfg)

    ds = hm.load_icgem_gdf(gdf_path)
    var_name = select_gravity_variable(ds, icgem_cfg.get("functional"))
    da = ds[var_name]

    gap_str = header.get("gapvalue")
    if gap_str is not None:
        da = da.where(da != float(gap_str))

    lat_name = "latitude" if "latitude" in da.coords else "lat"
    lon_name = "longitude" if "longitude" in da.coords else "lon"

    da_geo = da.sortby(lat_name, ascending=False).sortby(lon_name, ascending=True)
    da_geo = da_geo.rio.set_spatial_dims(x_dim=lon_name, y_dim=lat_name, inplace=False)
    da_geo = da_geo.rio.write_crs(crs_cfg["geographic"], inplace=False)
    da_geo = da_geo.rio.write_nodata(np.nan, inplace=False)

    da_utm = da_geo.rio.reproject(
        crs_cfg["projected"],
        resampling=rasterio.enums.Resampling.bilinear,
        nodata=np.nan,
    )

    stem = gdf_path.stem
    processed_dir = Path("data/processed")
    gis_dir = Path("outputs/gis")
    processed_dir.mkdir(parents=True, exist_ok=True)
    gis_dir.mkdir(parents=True, exist_ok=True)

    nc_geo = processed_dir / f"{stem}_geo.nc"
    nc_utm = processed_dir / f"{stem}_utm.nc"
    tif_geo = gis_dir / f"{stem}_wgs84.tif"
    tif_utm = gis_dir / f"{stem}_utm48s.tif"

    da_geo.to_netcdf(nc_geo)
    da_utm.to_netcdf(nc_utm)
    da_geo.rio.to_raster(tif_geo, driver="GTiff", compress="LZW")
    da_utm.rio.to_raster(tif_utm, driver="GTiff", compress="LZW")

    vals = da_geo.values
    dx, dy = da_utm.rio.resolution()
    print(f"Variabel data    : {var_name} (semua: {list(ds.data_vars)})")
    print(f"Dimensi grid     : {da_geo.shape}")
    print(f"Rentang nilai    : min={np.nanmin(vals):.3f}, max={np.nanmax(vals):.3f} {header.get('unit', '')}")
    print(f"Rata-rata / std  : mean={np.nanmean(vals):.3f}, std={np.nanstd(vals):.3f}")
    print(f"Resolusi UTM     : dx={abs(dx):.1f} m, dy={abs(dy):.1f} m")
    print("Keluaran tersimpan:")
    for out_path in (nc_geo, nc_utm, tif_geo, tif_utm):
        print(f"  - {out_path}")
    if notes:
        print("Catatan validasi:")
        for note in notes:
            print(f"  - {note}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pembacaan, validasi, dan konversi grid gravitasi ICGEM."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    args = parser.parse_args()
    process_icgem_grid(args.config)


if __name__ == "__main__":
    main()
