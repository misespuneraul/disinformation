#!/bin/sh
# huggingface_hub reads $HF_HOME/token, but the token file in the shared cache
# belongs to another user and is mode 600, so reading it raises PermissionError
# - and hf only catches FileNotFoundError, which kills the job. Point at a path
# of our own instead; it need not exist, and the ASR models are public so
# anonymous access is what we want anyway.
export APPTAINERENV_HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
apptainer exec -B /export/projects/nlp:/export/projects/nlp /export/projects/nlp/containers/nlp_pytok.sif xvfb-run -a python3 "$@"
