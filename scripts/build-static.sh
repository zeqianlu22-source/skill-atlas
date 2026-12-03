#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p dist
cp index.html atlas.svg constellation.svg styles.css app.mjs catalog.mjs data.mjs particles.mjs dist/
touch dist/.nojekyll
