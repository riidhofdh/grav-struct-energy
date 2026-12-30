from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from .io_icgem import load_config


def normalize_service_url(raw_url: str) -> str:
    """Membersihkan parameter kueri dan akhiran /query dari URL ArcGIS REST."""
    parts = urlsplit(raw_url.strip())
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"URL tidak valid: {raw_url}")
    path = parts.path.rstrip("/")
    if path.lower().endswith("/query"):
        path = path[:-6].rstrip("/")
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def fetch_json(url: str, params: dict[str, str] | None = None, timeout: int = 30) -> dict:
    """Mengambil respons JSON dari endpoint ArcGIS REST."""
    full_url = f"{url}?{urlencode(params)}" if params else url
    req = Request(full_url, headers={"User-Agent": "Mozilla/5.0 (grav-struct-energy)"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} saat mengakses {url}: {exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"Gagal terhubung ke {url}: {exc.reason}") from exc

    if raw.lstrip().startswith("<"):
        raise RuntimeError(
            "Server mengembalikan halaman HTML, bukan JSON. Kemungkinan layanan "
            "memerlukan login atau membatasi akses kueri publik."
        )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Respons server bukan JSON yang valid: {exc}") from exc

    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        raise RuntimeError(
            f"Galat ArcGIS REST ({err.get('code')}): {err.get('message')}"
        )
    return data


def resolve_layer_url(base_url: str) -> str:
    """Menentukan URL sub-lapisan jika pengguna memberikan URL .../MapServer."""
    last_seg = base_url.rsplit("/", 1)[-1]
    if last_seg.isdigit():
        return base_url

    meta = fetch_json(base_url, {"f": "json"})
    layers = meta.get("layers") or []
    if not layers:
        raise ValueError(
            f"Tidak ditemukan daftar sub-lapisan pada {base_url}. "
            "Pastikan URL berasal dari tautan 'Map Service' atau 'Potensi Panas Bumi'."
        )

    print("Sub-lapisan tersedia:")
    for lyr in layers:
        print(f"  [{lyr.get('id')}] {lyr.get('name')}")

    leaf_layers = [lyr for lyr in layers if not lyr.get("subLayerIds")]
    candidates = leaf_layers or layers
    chosen = next(
        (lyr for lyr in candidates if "panas bumi" in str(lyr.get("name", "")).lower()),
        candidates[0],
    )
    return f"{base_url}/{chosen['id']}"


def extract_features(data: dict) -> tuple[list[dict], list[dict]]:
    """Menyeragamkan hasil GeoJSON atau Esri JSON menjadi fitur titik dan baris CSV."""
    geojson_features: list[dict] = []
    csv_rows: list[dict] = []
    raw_features = data.get("features") or []

    if data.get("type") == "FeatureCollection":
        for feat in raw_features:
            geom = feat.get("geometry") or {}
            props = feat.get("properties") or {}
            lon, lat = None, None
            if geom.get("type") == "Point":
                coords = geom.get("coordinates") or []
                if len(coords) >= 2:
                    lon, lat = coords[0], coords[1]
            geojson_features.append(
                {
                    "type": "Feature",
                    "geometry": geom if geom else None,
                    "properties": props,
                }
            )
            csv_rows.append({"lon": lon, "lat": lat, **props})
    else:
        for feat in raw_features:
            geom = feat.get("geometry") or {}
            attrs = feat.get("attributes") or {}
            lon, lat = None, None
            geo_geom = None
            if "x" in geom and "y" in geom:
                lon, lat = geom["x"], geom["y"]
                geo_geom = {"type": "Point", "coordinates": [lon, lat]}
            geojson_features.append(
                {
                    "type": "Feature",
                    "geometry": geo_geom,
                    "properties": attrs,
                }
            )
            csv_rows.append({"lon": lon, "lat": lat, **attrs})

    return geojson_features, csv_rows


def fetch_geothermal_points(
    config_path: Path, raw_url: str, margin_deg: float, out_dir: Path
) -> None:
    """Mengambil titik potensi panas bumi di area focus_bbox dari ArcGIS Map Service."""
    cfg = load_config(config_path)
    bbox = cfg["study_area"]["focus_bbox"]
    lon_min = float(bbox["lon_min"]) - margin_deg
    lon_max = float(bbox["lon_max"]) + margin_deg
    lat_min = float(bbox["lat_min"]) - margin_deg
    lat_max = float(bbox["lat_max"]) + margin_deg

    base_url = normalize_service_url(raw_url)
    layer_url = resolve_layer_url(base_url)
    layer_meta = fetch_json(layer_url, {"f": "json"})

    layer_name = layer_meta.get("name", "-")
    geom_type = layer_meta.get("geometryType", "-")
    caps = str(layer_meta.get("capabilities", ""))
    formats = str(layer_meta.get("supportedQueryFormats", ""))
    fields = [f.get("name") for f in (layer_meta.get("fields") or []) if f.get("name")]

    print(f"Endpoint lapisan : {layer_url}")
    print(f"Nama lapisan     : {layer_name}")
    print(f"Tipe geometri    : {geom_type}")
    print(f"Capabilities     : {caps or '-'}")
    print(f"Format kueri     : {formats or '-'}")
    print(f"Kolom atribut    : {fields}")

    if caps and "query" not in caps.lower():
        raise RuntimeError(
            "Layanan ini tidak mengaktifkan operasi 'Query'. Gunakan opsi QGIS "
            "atau pencatatan manual dari Map Viewer."
        )

    query_url = f"{layer_url}/query"
    params = {
        "where": "1=1",
        "geometry": f"{lon_min},{lat_min},{lon_max},{lat_max}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": "4326",
    }

    data = None
    used_format = "json"
    if "geojson" in formats.lower():
        try:
            data = fetch_json(query_url, {**params, "f": "geojson"})
            used_format = "geojson"
        except RuntimeError as exc:
            print(f"Peringatan       : geojson gagal ({exc}), mencoba Esri JSON ...")

    if data is None:
        data = fetch_json(query_url, {**params, "f": "json"})
        used_format = "json"

    if data.get("exceededTransferLimit"):
        print(
            "Peringatan       : hasil mencapai batas transfer server; pertimbangkan "
            "pembagian kueri/paginasi."
        )

    features, rows = extract_features(data)
    print(f"Format dipakai   : {used_format}")
    print(
        f"BBOX kueri       : [{lon_min:.2f}, {lat_min:.2f}, {lon_max:.2f}, {lat_max:.2f}]"
    )
    print(f"Jumlah fitur     : {len(features)}")

    if not rows:
        print("Tidak ada titik ditemukan pada BBOX tersebut.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    geojson_path = out_dir / "jabar_potensi_panas_bumi.geojson"
    csv_path = out_dir / "jabar_potensi_panas_bumi.csv"

    fc = {
        "type": "FeatureCollection",
        "metadata": {
            "source_url": layer_url,
            "layer_name": layer_name,
            "bbox_epsg4326": [lon_min, lat_min, lon_max, lat_max],
        },
        "features": features,
    }
    geojson_path.write_text(json.dumps(fc, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames: list[str] = ["lon", "lat"]
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nContoh 5 baris pertama:")
    for r in rows[:5]:
        print(" ", {k: r.get(k) for k in fieldnames[:7]})

    print("\nBerkas tersimpan:")
    print(f"  - {geojson_path}")
    print(f"  - {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ambil titik potensi panas bumi Jawa Barat dari ArcGIS Map Service."
    )
    parser.add_argument(
        "--url",
        type=str,
        required=True,
        help="URL MapServer atau sub-lapisan .../MapServer/<id>.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Lokasi berkas konfigurasi YAML.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="Penyangga batas kueri di luar focus_bbox dalam derajat.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/geothermal"),
        help="Folder keluaran berkas GeoJSON dan CSV.",
    )
    args = parser.parse_args()
    fetch_geothermal_points(args.config, args.url, args.margin, args.out_dir)


if __name__ == "__main__":
    main()
