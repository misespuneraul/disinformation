#!/bin/sh
# See run2.sh: the shared cache's token file is another user's and mode 600.
export APPTAINERENV_HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
apptainer exec --nv -B /export/projects/nlp:/export/projects/nlp /export/projects/nlp/containers/nlp_pytok.sif python3 "$@"
