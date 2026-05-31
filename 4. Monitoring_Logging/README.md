# Monitoring dan Logging — SMSML

Tahap ini memantau model serving (model Titanic dari kriteria 3) menggunakan
**Prometheus** (pengumpul metrik) dan **Grafana** (visualisasi + alerting).

Model sudah disalin keluar dari kriteria 3 ke folder `model/`, sehingga tahap
ini **berdiri sendiri** dan tidak lagi bergantung pada folder kriteria 3.

## Struktur Folder

```
4. Monitoring_Logging/
├── 1.bukti_serving/                  # screenshot bukti model serving berjalan
├── 2.prometheus.yml                  # konfigurasi Prometheus (mode lokal/localhost)
├── 3.prometheus_exporter.py          # exporter custom (13 metrik)
├── 4.bukti monitoring Prometheus/    # screenshot monitoring di Prometheus
├── 5.bukti monitoring Grafana/       # screenshot dashboard Grafana (nama = username Dicoding)
├── 6.bukti alerting Grafana/         # screenshot 3 alerting Grafana
├── 7.inference.py                    # generator traffic ke model serving
├── model/                            # artefak model Titanic (MLmodel, model.pkl, dll.)
├── requirements.txt                  # dependency Python exporter
└── README.md
```

## Daftar Metrik yang Diekspos (13 metrik, syarat minimal 10)

| # | Metrik | Tipe | Keterangan |
|---|--------|------|------------|
| 1 | `http_requests_total` | Counter | Total permintaan HTTP |
| 2 | `http_request_duration_seconds` | Histogram | Latensi permintaan |
| 3 | `http_requests_in_progress` | Gauge | Permintaan yang sedang diproses |
| 4 | `http_request_errors_total` | Counter | Total error |
| 5 | `model_predictions_total` | Counter | Total prediksi berhasil |
| 6 | `model_response_time_seconds` | Gauge | Waktu respons model terakhir |
| 7 | `system_cpu_usage_percent` | Gauge | Penggunaan CPU |
| 8 | `system_ram_usage_percent` | Gauge | Penggunaan RAM |
| 9 | `system_ram_available_bytes` | Gauge | RAM tersedia |
| 10 | `system_disk_usage_percent` | Gauge | Penggunaan disk |
| 11 | `system_network_sent_bytes` | Gauge | Network terkirim |
| 12 | `system_network_recv_bytes` | Gauge | Network diterima |
| 13 | `system_cpu_cores` | Gauge | Jumlah core CPU |

---

## Cara Menjalankan (tanpa Docker — direkomendasikan)

Semua dijalankan dengan conda env `dicoding` (sudah berisi mlflow 2.19.0,
scikit-learn 1.5.2, dll.). Jalankan tiap langkah di terminal terpisah.

### 1. Jalankan model serving
```bash
conda run -n dicoding mlflow models serve -m ./model -p 5005 --env-manager local
```
Server akan tampil: `Serving on http://127.0.0.1:5005` (memakai waitress/Flask).
Endpoint inferensi: `http://127.0.0.1:5005/invocations`.

Uji cepat (PowerShell) — kirim 1 baris fitur ke endpoint:
```powershell
$body = '{"dataframe_split":{"columns":["Pclass","Sex","Age","SibSp","Parch","Fare","FamilySize","IsAlone","Embarked_Q","Embarked_S","Title_Miss","Title_Mr","Title_Mrs","Title_Rare"],"data":[[3,0,-0.412,1.340,-0.474,0.005,0.679,0,0,1,0,1,0,0]]}}'
Invoke-RestMethod -Uri http://127.0.0.1:5005/invocations -Method Post -ContentType application/json -Body $body
# keluaran: predictions : {0}
```

### 2. Install dependency exporter & jalankan exporter
```bash
conda run -n dicoding pip install -r requirements.txt
conda run -n dicoding python "3.prometheus_exporter.py"
```
Cek metrik: http://localhost:8000/metrics

### 3. Jalankan Prometheus
Unduh Prometheus untuk Windows (zip) dari prometheus.io, ekstrak, lalu:
```bash
prometheus.exe --config.file="2.prometheus.yml"
```
Buka http://localhost:9090 → Status > Targets → target
`model_serving_exporter` harus **UP**.

### 4. Jalankan generator traffic (agar grafik bergerak)
```bash
conda run -n dicoding python "7.inference.py"
```

### 5. Jalankan Grafana
Unduh Grafana untuk Windows (zip), ekstrak, jalankan `bin\grafana-server.exe`,
lalu buka http://localhost:3000 (login awal `admin` / `admin`).

### 6. Setup dashboard Grafana
1. **Connections > Data sources > Add data source > Prometheus.**
2. URL: `http://localhost:9090` → Save & test.
3. **Dashboards > New > New dashboard.**
4. **PENTING:** beri nama dashboard dengan **username akun Dicoding Anda**
   (mis. `Dashboard Monitoring - <username_dicoding>`) lalu Save. Pastikan nama
   (kredensial) terlihat jelas saat screenshot.
5. Tambahkan minimal 10 panel, satu metrik per panel (lihat tabel di atas).
6. Screenshot dan simpan ke folder `5.bukti monitoring Grafana/`.

### 7. Membuat 3 Alerting di Grafana
Untuk tiap alert: **Alerting > Alert rules > New alert rule.**
1. Pilih data source Prometheus dan tulis query metrik.
2. Set kondisi threshold (lihat di bawah), atur evaluasi (mis. `for: 1m`).
3. Set contact point, lalu Save.

| Alert | Query | Kondisi |
|-------|-------|---------|
| CPU tinggi | `system_cpu_usage_percent` | `> 80` |
| RAM tinggi | `system_ram_usage_percent` | `> 85` |
| Latensi model tinggi | `model_response_time_seconds` | `> 1` |

Screenshot konfigurasi rule **dan** notifikasi (firing) ke folder
`6.bukti alerting Grafana/`.

> Tips memicu alert untuk screenshot: turunkan sementara threshold (mis. CPU > 5)
> agar alert berpindah ke status **Firing**, ambil screenshot, lalu kembalikan.
> Status firing dilihat di halaman **Alerting > Alert rules**
> (`http://localhost:3000/alerting/list`), bukan di dashboard.

## Catatan
- Screenshot adalah langkah manual yang harus Anda lakukan sendiri.
- Model = klasifikasi survival **Titanic (RandomForest)**, endpoint MLflow
  `/invocations`, input 14 fitur: `Pclass, Sex, Age, SibSp, Parch, Fare,
  FamilySize, IsAlone, Embarked_Q, Embarked_S, Title_Miss, Title_Mr, Title_Mrs,
  Title_Rare`. Payload contoh tersedia di dalam `7.inference.py`.
- Folder `model/` adalah hasil salinan dari kriteria 3 (run_id
  `14d3056e22fe4b94bdf589b3010bf455`), sehingga tahap monitoring tidak lagi
  bergantung pada folder kriteria 3 yang sudah dihapus.
