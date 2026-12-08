#!/bin/sh
# GPU variant of run2.sh: pytok still needs a display (xvfb-run) for its
# browser, and Whisper needs the GPU passed through (--nv). Kept separate so
# run2.sh stays usable on the CPU partitions, where --nv would be wrong.
export APPTAINERENV_HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
apptainer exec --nv -B /export/projects/nlp:/export/projects/nlp /export/projects/nlp/containers/nlp_pytok.sif xvfb-run -a python3 "$@"
