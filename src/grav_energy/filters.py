from __future__ import annotations

import argparse
from pathlib import Path

import harmonica as hm
import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from scipy.ndimage import distance_transform_edt

from .io_icgem import load_config


def load_utm_grid(nc_path: Path, preferred_var: str | None = None) -> xr.DataArray:
    """Membaca variabel gravitasi dari berkas NetCDF keluaran rioxarray."""
    with xr.open_dataset(nc_path, decode_coords="all") as ds:
        data_vars = list(ds.data_vars)
        if not data_vars:
            raise ValueError(f"Tidak ada variabel data di dalam {nc_path}.")
        if preferred_var and preferred_var in data_vars:
            var_name = preferred_var
        else:
            candidates = [
                v for v in data_vars if v.lower() not in {"spatial_ref", "crs"}
            ]
            if not candidates:
                raise ValueError(
                    f"Variabel gravitasi tidak ditemukan di {nc_path}. Isi: {data_vars}"
                )
            var_name = candidates[0]
        return ds[var_name].load()


def fill_invalid_nearest(arr: np.ndarray) -> np.ndarray:
    """Mengisi sel NaN/inf sementara dengan tetangga terdekat sebelum FFT."""
    invalid_mask = ~np.isfinite(arr)
    if not np.any(invalid_mask):
        return arr.copy()
    _, indices = distance_transform_edt(
        invalid_mask, return_distances=True, return_indices=True
    )
    return arr[tuple(indices)]


def unpad_array(arr: np.ndarray, pad_cells: int) -> np.ndarray:
    """Memotong kembali penyangga refleksi setelah proses FFT."""
    if pad_cells <= 0:
        return arr
    return arr[pad_cells:-pad_cells, pad_cells:-pad_cells]


def build_padded_dataarray(
    arr: np.ndarray,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    dx: float,
    dy: float,
    pad_cells: int,
) -> xr.DataArray:
    """Membentuk DataArray berpenyangga refleksi dengan koordinat seragam."""
    arr_pad = np.pad(arr, pad_width=pad_cells, mode="reflect")
    ny_pad, nx_pad = arr_pad.shape
    x_pad = (x_vals[0] - pad_cells * dx) + np.arange(nx_pad) * dx
    y_pad = (y_vals[0] - pad_cells * dy) + np.arange(ny_pad) * dy
    return xr.DataArray(
        arr_pad,
        coords={"northing": y_pad, "easting": x_pad},
        dims=("northing", "easting"),
    )


def format_output_da(
    arr: np.ndarray,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    x_name: str,
    y_name: str,
    valid_mask: np.ndarray,
    crs: str,
    var_name: str,
    units: str,
) -> xr.DataArray:
    """Mengembalikan mask valid, urutan utara-ke-selatan, dan CRS UTM."""
    masked = np.where(valid_mask, arr, np.nan)
    out = xr.DataArray(
        masked,
        coords={y_name: y_vals, x_name: x_vals},
        dims=(y_name, x_name),
        name=var_name,
        attrs={"units": units},
    )
    out = out.sortby(y_name, ascending=False).sortby(x_name, ascending=True)
    out = out.rio.set_spatial_dims(x_dim=x_name, y_dim=y_name, inplace=False)
    out = out.rio.write_crs(crs, inplace=False)
    out = out.rio.write_nodata(np.nan, inplace=False)
    return out


def compute_filters(config_path: Path) -> None:
    """Menjalankan pemisahan regional-residual, THDR, FVD, dan TDR."""
    cfg = load_config(config_path)
    icgem_cfg = cfg["icgem"]
    crs_cfg = cfg["crs"]
    filt_cfg = cfg["filters"]

    stem = Path(icgem_cfg["input_file"]).stem
    processed_dir = Path("data/processed")
    gis_dir = Path("outputs/gis")
    input_nc = processed_dir / f"{stem}_utm.nc"
    if not input_nc.exists():
        raise FileNotFoundError(
            f"Berkas tidak ditemukan: {input_nc}. Jalankan io_icgem terlebih dahulu."
        )

    uc_height_m = float(filt_cfg["upward_continuation_height_m"])
    smooth_height_m = float(filt_cfg.get("deriv_smooth_height_m", 0.0))
    pad_cells = int(filt_cfg.get("pad_cells", 20))

    if uc_height_m <= 0:
        raise ValueError("upward_continuation_height_m harus bernilai positif.")

    da_utm = load_utm_grid(input_nc, icgem_cfg.get("functional"))
    y_name = "y" if "y" in da_utm.dims else str(da_utm.dims[0])
    x_name = "x" if "x" in da_utm.dims else str(da_utm.dims[1])

    # Urutkan selatan ke utara agar tanda turunan y positif ke arah utara
    da_work = (
        da_utm.drop_vars("spatial_ref", errors="ignore")
        .sortby(y_name, ascending=True)
        .sortby(x_name, ascending=True)
        .transpose(y_name, x_name)
    )

    x_vals = da_work.coords[x_name].values.astype(np.float64)
    y_vals = da_work.coords[y_name].values.astype(np.float64)
    dx = float(np.median(np.diff(x_vals)))
    dy = float(np.median(np.diff(y_vals)))

    arr_raw = da_work.values.astype(np.float64)
    valid_mask = np.isfinite(arr_raw)
    arr_filled = fill_invalid_nearest(arr_raw)

    # 1. Pemisahan regional-residual dengan upward continuation
    da_pad = build_padded_dataarray(arr_filled, x_vals, y_vals, dx, dy, pad_cells)
    regional_pad = hm.upward_continuation(da_pad, uc_height_m)
    regional_arr = unpad_array(
        np.asarray(regional_pad.values, dtype=np.float64), pad_cells
    )
    residual_arr = arr_filled - regional_arr

    # 2. Penyiapan grid residual untuk turunan spasial
    da_res_pad = build_padded_dataarray(residual_arr, x_vals, y_vals, dx, dy, pad_cells)
    if smooth_height_m > 0:
        da_res_pad = hm.upward_continuation(da_res_pad, smooth_height_m)
        res_for_deriv = unpad_array(
            np.asarray(da_res_pad.values, dtype=np.float64), pad_cells
        )
    else:
        res_for_deriv = residual_arr

    # 3. THDR dalam satuan mGal/km
    dg_dy, dg_dx = np.gradient(res_for_deriv, dy / 1000.0, dx / 1000.0)
    thdr_arr = np.hypot(dg_dx, dg_dy)

    # 4. FVD dalam satuan mGal/km (dikalikan -1 agar konvensi +z ke bawah)
    fvd_up_pad = hm.derivative_upward(da_res_pad)
    fvd_up_arr = unpad_array(np.asarray(fvd_up_pad.values, dtype=np.float64), pad_cells)
    fvd_down_arr = -fvd_up_arr * 1000.0

    # 5. Tilt Derivative (TDR) dalam rentang -90 hingga +90 derajat
    tdr_deg_arr = np.degrees(np.arctan2(fvd_down_arr, thdr_arr))

    products = [
        ("regional", regional_arr, "mGal"),
        ("residual", residual_arr, "mGal"),
        ("thdr", thdr_arr, "mGal/km"),
        ("fvd", fvd_down_arr, "mGal/km"),
        ("tdr", tdr_deg_arr, "degree"),
    ]

    crs_proj = crs_cfg["projected"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    gis_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input UTM        : {input_nc} (variabel: {da_utm.name})")
    print(f"Spasi grid       : dx={dx:.1f} m, dy={dy:.1f} m")
    print(f"Upward cont.     : {uc_height_m / 1000.0:.1f} km (pad={pad_cells} sel)")
    print(
        f"Statistik awal   : mean={np.nanmean(arr_raw):.3f}, std={np.nanstd(arr_raw):.3f} mGal"
    )

    for key, arr, units in products:
        out_da = format_output_da(
            arr, x_vals, y_vals, x_name, y_name, valid_mask, crs_proj, key, units
        )
        nc_out = processed_dir / f"{stem}_{key}_utm.nc"
        tif_out = gis_dir / f"{stem}_{key}_utm48s.tif"
        out_da.to_netcdf(nc_out)
        out_da.rio.to_raster(tif_out, driver="GTiff", compress="LZW")

        vals = out_da.values
        print(
            f"  {key:<8} -> min={np.nanmin(vals):8.3f}, max={np.nanmax(vals):8.3f}, "
            f"mean={np.nanmean(vals):7.3f}, std={np.nanstd(vals):6.3f} {units}"
        )

    corr = float(
        np.corrcoef(residual_arr[valid_mask], fvd_down_arr[valid_mask])[0, 1]
    )
    print(f"Korelasi res-FVD : {corr:.3f} (positif menandakan arah +z ke bawah sesuai)")
    print("Keluaran GeoTIFF tersimpan di folder outputs\\gis\\")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pemisahan regional-residual dan filter turunan gravitasi."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    args = parser.parse_args()
    compute_filters(args.config)


if __name__ == "__main__":
    main()
