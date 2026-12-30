#!/usr/bin/env bash
# setup.sh [--teacher]      Makes .venv (training), upstream/ and models/aligner in this folder. --teacher also makes .venv-teacher and fetches VoxCPM2 and the speech recogniser.
# Downloads: PyTorch and packages (several GB), aligner 1.2 GB; with --teacher also VoxCPM2 (about 5 GB) and Qwen3-ASR (about 4 GB). Needs uv (https://docs.astral.sh/uv/) and git.
# Tried on one PC without --teacher. The --teacher part has not been run.
set -e
cd "$(dirname "$0")"
command -v uv > /dev/null || { echo "install uv first"; exit 1; }
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.15.0 torchaudio==2.11.1 numpy==2.5.5 scipy==1.18.1 soundfile==0.14.0 librosa==1.0.1 transformers==5.27.1 huggingface-hub==2.8.0 \
  safetensors==0.8.0 tokenizers==0.23.3 torchfcpe==0.0.4 einops==0.8.2 local-attention==1.11.2 brotli==1.2.1 onnx==1.24.0 onnxruntime==1.32.0 pytest==9.2.0
uv pip install --python .venv/bin/python -r code/sprint4_tiny/stage0/frontend/requirements.txt
get() { [ -d "upstream/$2" ] || git clone "https://github.com/$1/$2" "upstream/$2"; git -C "upstream/$2" checkout -q "$3"; }
mkdir -p upstream models
get datmt tiny-voca-vi 5a9bbbcf3f1a3d95ec1f4c81804df6ff3b61fa88
get n4ze3m tiny-voca 61b258fd2f2aeaad27818fcc6f097674cd609108
fetch() { .venv/bin/python -c 'import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' "$@"; }
fetch facebook/wav2vec2-lv-60-espeak-cv-ft ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4 models/wav2vec2-lv60-espeak
if [ "$1" = --teacher ]; then
  uv venv --python 3.12 .venv-teacher
  uv pip install --python .venv-teacher/bin/python torch==2.15.0 torchaudio==2.11.1 voxcpm==2.0.3 transformers==5.27.1 soundfile==0.14.0
  fetch openbmb/VoxCPM2 7936080b41163874f38610f46f438e2c0757f9fd models/voxcpm2
  fetch Qwen/Qwen3-ASR-1.7B-hf bcd2b5b7f32b480ab5790554cfa8347f246a14f3 models/qwen3-asr
fi
echo "done. Next: ./selftest.sh"
