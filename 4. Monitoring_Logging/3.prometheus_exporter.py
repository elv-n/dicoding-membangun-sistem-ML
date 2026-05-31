"""
Endpoint:
    http://localhost:8000/metrics   -> dibaca oleh Prometheus
    http://localhost:8000/predict   -> proxy ke model serving (dipakai inference.py)
"""

import os
import time
import threading

import psutil
import requests
from flask import Flask, Response, request, jsonify
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

MODEL_SERVING_URL = os.getenv(
    "MODEL_SERVING_URL", "http://127.0.0.1:5005/invocations"
)

EXPORTER_PORT = int(os.getenv("EXPORTER_PORT", "8000"))

app = Flask(__name__)


# 1. Total seluruh permintaan HTTP yang diterima exporter.
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total jumlah permintaan HTTP yang diterima",
    ["method", "endpoint", "http_status"],
)

# 2. Distribusi durasi/latensi permintaan (histogram).
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Histogram latensi permintaan dalam detik",
    ["endpoint"],
)

# 3. Jumlah permintaan yang sedang diproses saat ini.
REQUESTS_IN_PROGRESS = Gauge(
    "http_requests_in_progress",
    "Jumlah permintaan yang sedang diproses saat ini",
)

# 4. Total error yang terjadi saat memproses permintaan.
REQUEST_ERRORS = Counter(
    "http_request_errors_total",
    "Total jumlah permintaan yang gagal/error",
    ["endpoint"],
)

# 5. Throughput: jumlah prediksi yang berhasil diproses.
PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Total jumlah prediksi yang berhasil dilakukan model",
)

# 6. Waktu respons terakhir dari model serving (detik).
MODEL_RESPONSE_TIME = Gauge(
    "model_response_time_seconds",
    "Waktu respons terakhir dari model serving (detik)",
)

# 7. Penggunaan CPU sistem (persen).
CPU_USAGE = Gauge(
    "system_cpu_usage_percent",
    "Persentase penggunaan CPU sistem",
)

# 8. Penggunaan RAM sistem (persen).
RAM_USAGE = Gauge(
    "system_ram_usage_percent",
    "Persentase penggunaan RAM sistem",
)

# 9. RAM tersedia (bytes).
RAM_AVAILABLE = Gauge(
    "system_ram_available_bytes",
    "Jumlah RAM yang masih tersedia (bytes)",
)

# 10. Penggunaan disk (persen).
DISK_USAGE = Gauge(
    "system_disk_usage_percent",
    "Persentase penggunaan disk sistem",
)

# 11. Total bytes yang dikirim melalui network.
NET_SENT = Gauge(
    "system_network_sent_bytes",
    "Total bytes yang dikirim melalui network",
)

# 12. Total bytes yang diterima melalui network.
NET_RECV = Gauge(
    "system_network_recv_bytes",
    "Total bytes yang diterima melalui network",
)

# Bonus metrik tambahan:
# 13. Jumlah inti CPU.
CPU_CORES = Gauge(
    "system_cpu_cores",
    "Jumlah inti (core) CPU yang tersedia",
)

def collect_system_metrics():
    """Memperbarui metrik sistem setiap 2 detik secara berkala."""
    CPU_CORES.set(psutil.cpu_count())
    while True:
        CPU_USAGE.set(psutil.cpu_percent(interval=None))

        mem = psutil.virtual_memory()
        RAM_USAGE.set(mem.percent)
        RAM_AVAILABLE.set(mem.available)

        DISK_USAGE.set(psutil.disk_usage("/").percent)

        net = psutil.net_io_counters()
        NET_SENT.set(net.bytes_sent)
        NET_RECV.set(net.bytes_recv)

        time.sleep(2)


# ----------------------------------------------------------------------------
# Endpoint
# ----------------------------------------------------------------------------
@app.route("/metrics", methods=["GET"])
def metrics():
    """Endpoint yang di-scrape oleh Prometheus."""
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Menerima permintaan inferensi, meneruskannya ke model serving,
    dan mencatat metrik terkait permintaan tersebut.
    """
    endpoint = "/predict"
    REQUESTS_IN_PROGRESS.inc()
    start_time = time.time()

    try:
        payload = request.get_json(force=True)

        # Teruskan ke model serving yang sebenarnya.
        resp = requests.post(
            MODEL_SERVING_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30,
        )

        duration = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
        MODEL_RESPONSE_TIME.set(duration)
        REQUEST_COUNT.labels(
            method="POST", endpoint=endpoint, http_status=resp.status_code
        ).inc()

        if resp.status_code == 200:
            PREDICTION_COUNT.inc()
            return jsonify(resp.json()), 200
        else:
            REQUEST_ERRORS.labels(endpoint=endpoint).inc()
            return jsonify({"error": resp.text}), resp.status_code

    except Exception as exc:  # noqa: BLE001
        duration = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
        REQUEST_ERRORS.labels(endpoint=endpoint).inc()
        REQUEST_COUNT.labels(
            method="POST", endpoint=endpoint, http_status=500
        ).inc()
        return jsonify({"error": str(exc)}), 500

    finally:
        REQUESTS_IN_PROGRESS.dec()


@app.route("/health", methods=["GET"])
def health():
    """Health check sederhana."""
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    # Jalankan pengumpul metrik sistem di background.
    threading.Thread(target=collect_system_metrics, daemon=True).start()

    print(f"Prometheus exporter berjalan di http://0.0.0.0:{EXPORTER_PORT}")
    print(f"Metrics tersedia di http://localhost:{EXPORTER_PORT}/metrics")
    app.run(host="0.0.0.0", port=EXPORTER_PORT, threaded=True)
