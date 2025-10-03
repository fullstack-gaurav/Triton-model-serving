#!/usr/bin/env bash
set -euo pipefail

GATEWAY_URL="${GATEWAY_URL:-http://localhost:8080}"
SAMPLE_FILE="${SAMPLE_FILE:-data/sample_request.json}"

echo "==> Checking gateway health at ${GATEWAY_URL}/health"
curl -s "${GATEWAY_URL}/health" | python3 -m json.tool

echo
echo "==> Sending prediction request from ${SAMPLE_FILE}"
curl -s -X POST "${GATEWAY_URL}/predict" \
  -H "Content-Type: application/json" \
  -d @"${SAMPLE_FILE}" | python3 -m json.tool

echo
echo "==> E2E test completed successfully"
