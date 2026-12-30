#!/bin/sh
# voice.mjs and engine.wasm.gz into the folder $1 (outside the repo; voice.bin of ../../tools/pack_voice.py goes there too). $2 = profile, default web.
# Honours CARGO_TARGET_DIR.
set -e
mkdir -p "$1"; out=$(realpath "$1"); profile=${2:-web}; cd "$(dirname "$0")/.."; cp web/voice.mjs "$out/"
cargo rustc -j4 --profile "$profile" --lib --features web --target wasm32-unknown-unknown --crate-type cdylib
gzip -9nc "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/$profile/tinyvoice.wasm" > "$out/engine.wasm.gz"
wc -c "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/$profile/tinyvoice.wasm" "$out/engine.wasm.gz" "$out/voice.mjs"
