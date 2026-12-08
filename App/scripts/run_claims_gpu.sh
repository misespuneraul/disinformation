#!/bin/sh
# GPU wrapper for the claims analysis mode. Kept separate from run_gpu.sh
# because that one is used for the CPU (haswell) coordination analysis, where
# --nv would be wrong. Claim extraction with a 12B model needs a real GPU.
export APPTAINERENV_HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
apptainer exec --nv -B /export/projects/nlp:/export/projects/nlp /export/projects/nlp/containers/nlp_pytok.sif python3 "$@"
