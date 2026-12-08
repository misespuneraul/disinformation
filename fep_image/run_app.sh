#!/bin/sh
# Run something INSIDE nlp_pytok.sif with SLURM available.
#
# The image has flask, torch, pytok and the ASR stack, but no SLURM client:
# sbatch/squeue/sacct live on the host. Bind them in, along with the munge auth
# socket and library, /etc/slurm, and a passwd/group view that resolves BOTH
# this user (who comes from LDAP, not /etc/passwd) and the "slurm" user that
# slurm.conf names. Without all of that, every sbatch the app issues fails.
#
# Usage:
#   ./run_app.sh python3 app.py
#   ./run_app.sh squeue -u $USER
MUNGE=$(ls /usr/lib64/libmunge.so.2 2>/dev/null)

getent passwd "$USER"      >  "$HOME/.container_passwd"
cat /etc/passwd            >> "$HOME/.container_passwd"
getent group "$(id -gn)"   >  "$HOME/.container_group"
cat /etc/group             >> "$HOME/.container_group"

export APPTAINERENV_HF_TOKEN_PATH="$HOME/.cache/huggingface/token"

exec apptainer exec \
  -B /export/projects/nlp:/export/projects/nlp \
  -B /usr/bin/sbatch:/usr/bin/sbatch \
  -B /usr/bin/squeue:/usr/bin/squeue \
  -B /usr/bin/sacct:/usr/bin/sacct \
  -B /usr/bin/scancel:/usr/bin/scancel \
  -B /usr/lib64/slurm:/usr/lib64/slurm \
  -B /etc/slurm:/etc/slurm \
  -B /run/munge:/run/munge \
  -B "$HOME/.container_passwd:/etc/passwd" \
  -B "$HOME/.container_group:/etc/group" \
  -B "$MUNGE:/usr/lib/x86_64-linux-gnu/libmunge.so.2" \
  "/export/projects/nlp/containers/nlp_pytok.sif" "$@"
