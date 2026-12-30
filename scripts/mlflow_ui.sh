#!/usr/bin/env bash
# Open the MLflow page, also from a GitHub Codespace.
set -euo pipefail

HOSTS="localhost:5000,127.0.0.1:5000"
ORIGINS="http://localhost:5000"
if [[ -n "${CODESPACE_NAME:-}" ]]; then
  PUBLIC="${CODESPACE_NAME}-5000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}"
  HOSTS="${HOSTS},${PUBLIC}"
  ORIGINS="${ORIGINS},https://${PUBLIC}"
  echo "Open https://${PUBLIC}"
fi

mlflow ui --backend-store-uri sqlite:///mlflow.db \
  --allowed-hosts "${HOSTS}" --cors-allowed-origins "${ORIGINS}"