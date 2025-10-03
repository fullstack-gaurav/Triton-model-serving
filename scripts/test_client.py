#!/usr/bin/env python3
"""Send dummy payloads from data/ to the FastAPI gateway."""

import argparse
import csv
import json
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Test FastAPI -> Triton flow")
    parser.add_argument(
        "--url",
        default="http://localhost:8080",
        help="FastAPI gateway base URL",
    )
    parser.add_argument(
        "--payload",
        default="data/sample_request.json",
        help="JSON payload file",
    )
    parser.add_argument(
        "--batch-csv",
        default="data/sample_batch.csv",
        help="Optional CSV file with multiple feature rows",
    )
    args = parser.parse_args()

    base = args.url.rstrip("/")

    with httpx.Client(timeout=30.0) as client:
        health = client.get(f"{base}/health")
        health.raise_for_status()
        print("Health:", health.json())

        payload_path = Path(args.payload)
        payload = json.loads(payload_path.read_text())
        response = client.post(f"{base}/predict", json=payload)
        response.raise_for_status()
        print("Single prediction:", response.json())

        csv_path = Path(args.batch_csv)
        if csv_path.exists():
            print("\nBatch predictions:")
            with csv_path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    features = [
                        float(row["feature_0"]),
                        float(row["feature_1"]),
                        float(row["feature_2"]),
                        float(row["feature_3"]),
                    ]
                    batch_response = client.post(
                        f"{base}/predict",
                        json={"features": features},
                    )
                    batch_response.raise_for_status()
                    print(f"  features={features} -> {batch_response.json()}")


if __name__ == "__main__":
    main()
