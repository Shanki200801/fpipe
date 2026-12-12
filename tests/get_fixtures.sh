#!/usr/bin/env bash
# Fetch the public C2PA *test* certificate/key from the c2pa-python repo (not committed here).
# Without them the signed-manifest test is skipped.
set -euo pipefail
mkdir -p "$(dirname "$0")/fixtures" && cd "$(dirname "$0")/fixtures"
for f in es256_certs.pem es256_private.key; do
  curl -sfL -o "$f" "https://raw.githubusercontent.com/contentauth/c2pa-python/main/tests/fixtures/$f"
done
