# Metadata Data Anomali Gravitasi ICGEM

- Sumber layanan: ICGEM Calculation Service, GFZ Potsdam
- Tanggal unduh: 2026/12/30
- Model gravitasi yang dipilih: XGM2019e_2159
- Derajat harmonik maksimum: 2190
- Elipsoid referensi: GRS80
- Sistem pasang surut permanen: zero_tide
- Zero degree term: included
- Satuan: mgal
- Batas grid: lintang -8.6 hingga -5.2, bujur 105.5 hingga 109.5
- Spasi grid: 0.05 derajat (69 paralel lintang x 81 paralel bujur, 5589 titik)
- Filter Gaussian: None
- Rujukan model gravitasi: Zingerle, P. et al, 2019 (DOI: isi dari halaman XGM2019e_2159 di ICGEM)

## Berkas 1 - Utama untuk Ekstraksi Struktur (CSB)

- Berkas lokal: xgm2019e_jabar_csb.gdf (tidak dilacak Git)
- Fungsional: gravity_anomaly_csb
- Model topografi yang dipilih: REQ_TOPO_2015_plusGRS80
- Catatan header: baris modelname tercatat sebagai req_topo_2015_plusgrs80
- Statistik header: min=153.563, max=459.025, weighted_mean=241.055, signal_wrms=61.569 mgal
- Rujukan metode CSB: Uz and Ince, 2026

## Berkas 2 - Pembanding Nilai Absolut & QC (BG)

- Berkas lokal: xgm2019e_jabar_bg.gdf (tidak dilacak Git)
- Fungsional: gravity_anomaly_bg (aproksimasi pelat Bouguer sferis berbasis ETOPO1)
- Densitas batuan / air laut: 2670.0 / 1025.0 kg/m**3
- Catatan header: modelname tercatat sebagai xgm2019e_2159
- Statistik header: min=-14.979, max=318.668, weighted_mean=84.879, signal_wrms=61.144 mgal

## Ringkasan Uji Perbandingan (CSB - BG, compare_icgem.py)

- Mentah penuh (69 x 81): r=0.9920, mean=156.180, std=7.787, rmse=156.374, range=[100.825, 210.927] mGal (median=155.338, p05=146.073, p95=170.318)
- Mentah fokus Jabar: r=0.9939, mean=156.212, std=6.950, rmse=156.367, range=[119.104, 190.587] mGal (median=155.741, p05=145.228, p95=167.441)
- Regional (UC 20 km): r=0.9997, mean=156.067, std=1.799, rmse=156.078, range=[153.313, 163.808] mGal
- Residual: r=0.9664, mean=0.075, std=5.489, rmse=5.489, range=[-33.500, 23.897] mGal
- THDR: r=0.5975, mean=-0.250, std=0.607, rmse=0.657, range=[-3.854, 1.815] mGal/km
- FVD (+z ke bawah): r=0.5348, mean=0.010, std=1.176, rmse=1.176, range=[-7.219, 4.164] mGal/km
- TDR: r=0.5747, mean=-2.508, std=41.431, rmse=41.507, range=[-150.431, 149.837] deg (74.00% sama tanda terhadap 0 deg)

## Keputusan Penggunaan

- Gunakan CSB untuk pemisahan regional-residual dan filter struktur (lebih bersih dari lonjakan lokal di puncak gunung api).
- Gunakan BG sebagai acuan skala absolut Bouguer dan bukti QC perbedaan reduksi topografi.
- Penafsiran kelurusan wajib divalidasi silang dengan DEMNAS/SRTM dan peta geologi regional karena turunan spasial sensitif terhadap model topografi di area berelief curam.
