import os
import time
import random
import requests

EXPORTER_URL = os.getenv("EXPORTER_URL", "http://127.0.0.1:8000/predict")

DELAY_BETWEEN_REQUESTS = float(os.getenv("DELAY_BETWEEN_REQUESTS", "1.0"))

FEATURE_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "Embarked_Q",
    "Embarked_S",
    "Title_Miss",
    "Title_Mr",
    "Title_Mrs",
    "Title_Rare",
]

SAMPLE_ROWS = [
    [3, 0, -0.4120, 1.3401, -0.4737, 0.0050, 0.6793, 0, 0, 1, 0, 1, 0, 0],
    [3, 0, 1.1250, -0.4745, 0.7676, -0.3882, 0.0592, 0, 0, 1, 0, 1, 0, 0],
    [3, 0, -0.5657, -0.4745, -0.4737, -0.8218, -0.5610, 1, 0, 0, 0, 1, 0, 0],
    [3, 1, -0.1046, 0.4328, -0.4737, -0.4175, 0.0592, 0, 1, 0, 1, 0, 0, 0],
    [3, 1, 0.5102, 0.4328, -0.4737, -0.3247, 0.0592, 0, 0, 1, 0, 0, 1, 0],
    [2, 1, 0.5102, -0.4745, -0.4737, -0.5397, -0.5610, 1, 0, 1, 1, 0, 0, 0],
    [1, 0, 1.2018, -0.4745, -0.4737, 0.1223, -0.5610, 1, 0, 1, 0, 0, 0, 1],
]


def build_sample_payload():
    row = random.choice(SAMPLE_ROWS)
    payload = {
        "dataframe_split": {
            "columns": FEATURE_COLUMNS,
            "data": [row],
        }
    }
    return payload


def main():
    print(f"Mengirim permintaan ke {EXPORTER_URL}")
    print("Tekan Ctrl+C untuk berhenti.\n")

    request_number = 0
    while True:
        request_number += 1
        payload = build_sample_payload()

        try:
            start = time.time()
            response = requests.post(EXPORTER_URL, json=payload, timeout=30)
            elapsed = time.time() - start

            print(
                f"[{request_number}] status={response.status_code} "
                f"latency={elapsed:.3f}s response={response.text[:120]}"
            )
        except requests.exceptions.RequestException as exc:
            print(f"[{request_number}] ERROR: {exc}")

        time.sleep(DELAY_BETWEEN_REQUESTS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna.")
