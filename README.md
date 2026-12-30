# grav-struct-energy

Alur kerja sumber terbuka berbasis Python dan PyGMT untuk skrining awal potensi panas bumi skala regional di Jawa Barat menggunakan data gravitasi satelit global (`XGM2019e_2159`), model elevasi digital (`GMT Earth Relief 03s / SRTM`), dan titik potensi panas bumi resmi dari PSDMBP/Badan Geologi (ESDM).

Proyek ini berfokus pada **evaluasi kritis berbasis data** untuk menguji sejauh mana kelurusan gravitasi regional (`THDR`, kontur `TDR = 0 deg`, dan anomali residual) selaras dengan sebaran titik panas bumi nyata, sekaligus memisahkan efek topografi gunung api dari sinyal struktur regional. Seluruh keluaran peta bersifat **skrining awal regional** dan bukan rekomendasi target pengeboran.

---

## Ringkasan Temuan Utama

- **Sensitivitas topografi pada reduksi gravitasi (`CSB` vs `BG`):** Setelah *offset* rata-rata dikurangi, selisih `|CSB - BG - mean|` berkorelasi positif terhadap elevasi (`r = 0.5329`) dan kemiringan lereng (`r = 0.3934`) pada 1.225 sel daratan. Temuan ini mengindikasikan perbedaan perlakuan model topografi antara `REQ_TOPO_2015_plusGRS80` pada `CSB` dan reduksi Bouguer sferis `BG`.
- **Dua rezim panas bumi yang terpisah:** Uji gabungan seluruh 49 titik tidak memisahkan indikator gravitasi secara tegas terhadap latar belakang (`THDR p = 0.3273`, jarak `TDR = 0 deg p = 0.0936`). Stratifikasi pada elevasi `500 m` mengungkap perilaku bimodal: prospek busur vulkanik tinggi (`>= 500 m`, `n = 21`) menempati interior residual negatif (`med = -23.82 mGal`, `p = 0.0097`) dan jauh dari kontur `TDR = 0 deg` (`med = 13.42 km`), sedangkan prospek elevasi rendah-sedang (`< 500 m`, `n = 28`) memiliki pengayaan gradien horizontal `THDR` (`med = 0.74` vs `0.52 mGal/km`, `p = 0.0031`).
- **Ketergantungan hasil skrining terhadap bobot model:** Indeks struktur murni (`I_struct`) mencatat `AUC = 0.469` secara keseluruhan dan `AUC = 0.287` pada titik terpasang. Penambahan komponen elevasi dan residual negatif menaikkan `AUC` titik terpasang menjadi `0.813` pada `I_screen` dan `0.926` pada skema `Fokus vulkanik`, tetapi korelasi peringkat Spearman antara `I_screen` dan `I_struct` hanya `0.488`.

---

## Alur Kerja Teknis

```text
ICGEM (XGM2019e_2159 CSB/BG)   GMT Earth Relief 03s (SRTM)   ESDM ArcGIS REST (n=49)
            |                               |                           |
            v                               v                           v
  io_icgem / compare_icgem            download_dem.py           fetch_geothermal.py
            |                               |                    (disimpan lokal)
            v                               v                           |
        filters.py                       dem.py                         |
 (UpCont 20 km, Residual,      (mosaik 250 m, hillshade,                |
     THDR, TDR, FVD)           slope, korelasi vs grav)                 |
            \_______________________________|___________________________/
                                            |
                                            v
                                     geothermal.py
                       (ekstraksi titik & uji agregat)
                                            |
                                            v
                                      screening.py
              (stratifikasi >=500 m vs <500 m, indeks I_screen,
                 uji sensitivitas bobot, ROC-AUC, peta 4 panel)
```

---

## Area Studi dan Parameter Konfigurasi

Seluruh parameter disimpan terpusat di `config/study_area.yaml`:

| Parameter | Nilai |
| :--- | :--- |
| Area fokus (`focus_bbox`) | `106.3 - 108.8 BT`, `-7.9 - -5.9 LS` |
| Area unduhan (`download_bbox`) | `105.5 - 109.5 BT`, `-8.6 - -5.2 LS` |
| Sistem koordinat geografis / proyeksi | `EPSG:4326` / `EPSG:32748` (UTM Zone 48S) |
| Model gravitasi | `XGM2019e_2159` (derajat maks. `2190`, langkah grid `0.05 deg`) |
| Fungsional utama & model topografi | `gravity_anomaly_csb`, `REQ_TOPO_2015_plusGRS80` (`GRS80`, `zero_tide`, `mGal`) |
| Filter regional-residual | *Upward continuation* `20.000 m`, `deriv_smooth_height_m: 0`, `pad_cells: 20` |
| DEM & turunan medan | `GMT Earth Relief 03s` di-*resample* ke `250 m`, *hillshade* azimuth `315 deg` / altitude `45 deg` |
| Stratifikasi & indeks skrining | Batas elevasi `500 m`, peluruhan jarak `TDR = 0 deg` `10.0 km`, normalisasi `p05 - p95` |

---

## Sumber Data dan Tata Kelola

| Lapisan | Sumber & Spesifikasi | Status di Repositori |
| :--- | :--- | :--- |
| Gravitasi satelit | `XGM2019e_2159` via ICGEM (`CSB` dan `BG`) | Berkas mentah `.gdf` & raster `.tif`/`.nc` disimpan lokal (diabaikan `.gitignore`) |
| Topografi (DEM) | `GMT Earth Relief 03s (SRTM)` via PyGMT (`~90 m` asli, diproses ke `250 m`) | Diunduh otomatis oleh skrip; raster GeoTIFF disimpan lokal |
| Titik panas bumi | *Potensi Sumber Daya dan Cadangan Panas Bumi* oleh PSDMBP/Badan Geologi (`bgl_bgdtu`, metadata `PANASBUMI_PT_50K.xml`, SNI 6009:2017, diperbarui 30 Juni 2026) | **Hanya lokal.** Tidak diunggah ke repositori publik untuk mematuhi ketentuan portal (`geoportal.esdm.go.id`: akses data terbatas dan publik dapat melihat di portal) |

Berkas keluaran GeoTIFF di `outputs/gis/` dan CSV titik hasil ekstraksi (`jabar_geothermal_gravity_stats.csv`, `jabar_screening_points_stratified.csv`) dapat dibuat ulang secara lokal dan sengaja tidak dilacak di GitHub publik.

---

## Struktur Repositori

```text
grav-struct-energy/
|-- config/
|   `-- study_area.yaml            # Konfigurasi bbox, CRS, filter, DEM, & skrining
|-- data/                          # Data mentah & antara (tersaring .gitignore)
|-- docs/                          # Dokumentasi tambahan
|-- notebooks/                     # Ruang eksplorasi interaktif
|-- outputs/
|   |-- figures/
|   |-- gis/                       # GeoTIFF UTM 48S & CSV ekstraksi lokal (.gitkeep di Git)
|   `-- maps/                      # Peta akhir PNG 300 DPI
|-- src/
|   `-- grav_energy/
|       |-- io_icgem.py            # Pembacaan grid ICGEM & konversi awal
|       |-- compare_icgem.py       # Perbandingan QC CSB vs BG
|       |-- filters.py             # Upward continuation, Residual, THDR, TDR, FVD
|       |-- plots.py               # Fungsi bantu pemetaan PyGMT
|       |-- download_dem.py        # Unduhan otomatis GMT Earth Relief via PyGMT
|       |-- dem.py                 # Mosaik DEM, hillshade, slope, uji korelasi & peta
|       |-- fetch_geothermal.py    # Kueri GeoJSON/JSON ke ArcGIS MapServer ESDM
|       |-- geothermal.py          # Ekstraksi titik panas bumi & uji statistik agregat
|       `-- screening.py           # Stratifikasi, indeks skrining, ROC-AUC & peta akhir
|-- .gitignore
|-- environment.yml
`-- README.md
```

---

## Cara Menjalankan Ulang

1. **Buat dan aktifkan lingkungan Conda:**

```powershell
conda env create -f environment.yml
conda activate grav-struct-energy
```

2. **Siapkan grid gravitasi ICGEM (manual):**
   Unduh `XGM2019e_2159` (`gravity_anomaly_csb`, serta `gravity_anomaly_bg` opsional untuk QC) pada `download_bbox` langkah `0.05 deg`, simpan ke `data/raw/icgem/`, lalu jalankan modul `io_icgem` dan `filters` (dan `compare_icgem` bila berkas `BG` tersedia).

3. **Unduh dan proses DEM otomatis:**

```powershell
python -m src.grav_energy.download_dem
python -m src.grav_energy.dem
```

   *(Gunakan bendera `--resolution 15s` bila koneksi ke server GMT lambat, lalu sesuaikan `source_label` di `config/study_area.yaml`.)*

4. **Ambil titik panas bumi ESDM dan jalankan integrasi:**

```powershell
python -m src.grav_energy.fetch_geothermal --url "[https://geoportal.esdm.go.id/gis4/rest/services/BGD_TU/Potensi_Sumber_Daya_dan_Cadangan_Panas_Bumi/MapServer](https://geoportal.esdm.go.id/gis4/rest/services/BGD_TU/Potensi_Sumber_Daya_dan_Cadangan_Panas_Bumi/MapServer)"
python -m src.grav_energy.geothermal
```

5. **Jalankan stratifikasi dan peta indeks skrining awal:**

```powershell
python -m src.grav_energy.screening
```

---

## Hasil Kuantitatif

### 1. Korelasi DEM terhadap Anomali Gravitasi

Evaluasi dilakukan pada `1.225` sel daratan (`> 10 m`) di `focus_bbox` pada skala grid gravitasi `~0.05 deg`. Grid DEM UTM 48S berukuran `981 x 1200` (`~250 m`) memiliki elevasi `0.0 - 2987.1 m` (rata-rata `393.8 m`) dan *slope* rata-rata `4.47 deg` (`p95 = 15.00 deg`, maks. `46.63 deg`).

| Variabel Uji | `r_elev` | `r_slope` | Interpretasi |
| :--- | :---: | :---: | :--- |
| `CSB (mentah)` | `-0.1226` | `0.0746` | Korelasi linear sangat lemah terhadap topografi |
| `BG (mentah)` | `-0.0613` | `0.1227` | Korelasi linear sangat lemah, sepola dengan `CSB` |
| `CSB - BG` | `-0.5785` | `-0.3952` | Selisih turun tajam pada pegunungan tinggi dan lereng terjal |
| `\|CSB - BG - mean\|` | `0.5329` | `0.3934` | Simpangan terhadap *offset* rata-rata membesar di area gunung api |
| `RESIDUAL (CSB)` | `-0.2982` | `-0.0717` | Wajar karena sabuk vulkanik tinggi berada di zona residual lebih rendah |
| `THDR (CSB)` | `0.1274` | `0.2532` | Pengaruh elevasi lemah; pengaruh lereng sedang-rendah |
| `TDR (CSB)` | `-0.4224` | `-0.1884` | Mengikuti tanda residual; kontur peralihan `0 deg` lebih relevan |

### 2. Stratifikasi Elevasi Titik Panas Bumi (`500 m`)

Nilai disajikan sebagai median titik dibanding median latar daratan (`>= 500 m`: `21` titik vs `467` sel; `< 500 m`: `28` titik vs `758` sel).

| Metrik | `>= 500 m` (Titik vs Latar) | `< 500 m` (Titik vs Latar) |
| :--- | :---: | :---: |
| `slope_deg` | `8.32` vs `7.83 deg` (`p = 0.7397`) | `4.43` vs `2.56 deg` (`p = 0.0046`) |
| `residual_mgal` | `-23.82` vs `-15.46 mGal` (`p = 0.0097`) | `-4.41` vs `-6.71 mGal` (`p = 0.8604`) |
| `thdr_mgal_km` | `0.41` vs `0.62 mGal/km` (`p = 0.0974`) | `0.74` vs `0.52 mGal/km` (`p = 0.0031`) |
| `abs_tdr_deg` | `66.78` vs `43.31 deg` (`p = 0.0035`) | `24.78` vs `34.09 deg` (`p = 0.1464`) |
| `dist_tdr0_km` | `13.42` vs `9.01 km` (`p = 0.0052`) | `4.76` vs `5.37 km` (`p = 0.8081`) |

Ringkasan berdasarkan tahap pengembangan (klasifikasi numerik SNI 6009:2017):

| Tahap | Jumlah | Median Elevasi | Median Residual | Median THDR | Median Jarak `TDR = 0 deg` | `>= 500 m` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `terpasang` (`tpaspb > 0`) | `6` | `1.689 m` | `-23.6 mGal` | `0.43 mGal/km` | `13.4 km` | `6` |
| `cadangan` | `12` | `952 m` | `-19.6 mGal` | `0.47 mGal/km` | `11.2 km` | `9` |
| `sumber_daya` | `31` | `312 m` | `-7.6 mGal` | `0.69 mGal/km` | `4.9 km` | `6` |

### 3. Evaluasi Indeks Skrining dan Uji Sensitivitas Bobot

Komponen dinormalisasi pada rentang `p05 - p95` sel daratan fokus: `S_thdr` (`0.16 - 1.59 mGal/km`), `S_res_neg` (`-36.75 - 26.39 mGal` dari `-residual`), `S_elev` (`17.0 - 1321.5 m`), dan `S_tdr0 = exp(-dist_tdr0_km / 10.0 km)`. Evaluasi sel unik mencakup `45/49` titik.

| Skema Indeks | Bobot (`THDR / TDR0 / ResNeg / Elev`) | `Rho` vs `I_screen` | `AUC_all` | `AUC_unk` | `AUC >=500` | `AUC <500` | `AUC_trp` | `Cap@p80` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `I_screen` (utama) | `0.25 / 0.25 / 0.25 / 0.25` | `1.000` | `0.606` | `0.604` | `0.522` | `0.677` | `0.813` | `20.4%` |
| `Fokus struktur` | `0.35 / 0.35 / 0.15 / 0.15` | `0.843` | `0.542` | `0.514` | `0.397` | `0.648` | `0.561` | `14.3%` |
| `Fokus vulkanik` | `0.15 / 0.15 / 0.35 / 0.35` | `0.887` | `0.623` | `0.636` | `0.704` | `0.660` | `0.926` | `36.7%` |
| `I_grav_arc` | `0.35 / 0.35 / 0.30 / 0.00` | `0.749` | `0.495` | `0.472` | `0.348` | `0.608` | `0.408` | `22.4%` |
| `I_struct` (murni) | `0.50 / 0.50 / 0.00 / 0.00` | `0.488` | `0.469` | `0.432` | `0.332` | `0.606` | `0.287` | `26.5%` |

Distribusi kelas prioritas `I_screen` (ambang `p40 = 0.430`, `p70 = 0.531`, `p85 = 0.599`):

| Kelas Prioritas | Luas Daratan | Titik Tertangkap | `>= 500 m` | `< 500 m` | `terpasang` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `K4 Sangat Tinggi` | `15.0%` | `9/49 (18.4%)` | `8` | `1` | `3` |
| `K3 Tinggi` | `15.0%` | `7/49 (14.3%)` | `4` | `3` | `1` |
| `K2 Sedang` | `30.0%` | `23/49 (46.9%)` | `8` | `15` | `2` |
| `K1 Rendah` | `40.0%` | `10/49 (20.4%)` | `1` | `9` | `0` |

---

## Peta Keluaran

### Integrasi Topografi DEM dan Filter Gravitasi
![Integrasi Topografi DEM dan Filter Gravitasi Jawa Barat](outputs/maps/jabar_dem_gravity_overlay.png)

### Validasi Sebaran Panas Bumi terhadap DEM dan Gravitasi
![Validasi Sebaran Panas Bumi terhadap DEM dan Gravitasi Jawa Barat](outputs/maps/jabar_geothermal_gravity_overlay.png)

### Peta Indeks Skrining Awal Potensi Panas Bumi (4 Panel)
![Peta Indeks Skrining Awal Potensi Panas Bumi Jawa Barat](outputs/maps/jabar_geothermal_screening_4panel.png)

---

## Keterbatasan Teknis dan Catatan Mutu Data

- **Resolusi gravitasi global:** `XGM2019e_2159` memiliki resolusi setengah gelombang sekitar `9 km`, sehingga umumnya menangkap kontras densitas kerak dan batas cekungan regional, bukan sesar reservoir lokal di dalam lapangan panas bumi.
- **Uji statistik bersifat deskriptif:** Nilai `p` Mann-Whitney U belum dikoreksi terhadap autokorelasi spasial maupun pengujian berganda. Nilai `ROC-AUC` juga dihitung *in-sample* pada 49 titik yang sama dengan yang dipakai membaca pola bimodal, bukan validasi silang luar sampel.
- **Sensitivitas bobot model:** Efisiensi tangkapan `I_screen` seimbang pada 20% area teratas (`20.4%`) hampir setara peluang acak, dan pergeseran bobot antar-rezim mengubah pola prioritas secara nyata (`Rho = 0.488` terhadap `I_struct`).
- **Catatan atribut dan batas administrasi:** Kolom `statdikpb` mencatat `Terpasang: 9`, sedangkan klasifikasi numerik `tpaspb > 0` menghasilkan `6` titik (kemungkinan kapasitas tercatat pada satu titik perwakilan kompleks). Selain itu, seluruh nilai `remark` berisi `-`, dan beberapa titik berada di tepi `focus_bbox` sehingga pemotongan poligon administrasi tetap diperlukan bila analisis ingin dibatasi ketat ke Provinsi Jawa Barat.
- **Ruang lingkup eksplorasi:** Peta skrining ini tidak menggantikan survei gravitasi terestris rapat, magnetotelurik, geokimia fluida, maupun pemetaan struktur geologi lokal.

---

## Pengembangan Lanjutan

- Memotong titik dan statistik menggunakan poligon batas administrasi resmi Provinsi Jawa Barat.
- Menambahkan lapisan struktur geologi regional (peta sesar aktif, densitas kelurusan DEM), anomali magnetik, atau indikator panas permukaan.
- Menerapkan validasi silang spasial berbasis blok (*spatial block cross-validation*) dengan model terpisah untuk rezim vulkanik dan rezim transisi-pesisir.

---

## Atribusi dan Pustaka Utama

- **Model Gravitasi:** `XGM2019e_2159` (ICGEM, GFZ Potsdam).
- **DEM:** `GMT Earth Relief 03s` berbasis SRTM melalui PyGMT.
- **Data Panas Bumi:** Pusat Sumber Daya Mineral, Batubara dan Panas Bumi (PSDMBP), Badan Geologi, Kementerian ESDM (`geoportal.esdm.go.id`, SNI 6009:2017).
- **Pustaka Python:** `numpy`, `xarray`, `rioxarray`, `rasterio`, `pygmt`, `scipy` (opsional untuk uji Mann-Whitney U).
