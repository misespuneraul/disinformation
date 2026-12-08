#!/bin/sh
# Build nlp_pytok.sif on a COMPUTE NODE, never on the FEP login node: the login
# node caps each user at 300 MB of memory, which SIGKILLs mksquashfs while it
# packs the image (the build peaks around 33 GB RSS).
#
# Submit it, don't run it directly:
#   sbatch -A student -p haswell --time=0-2 --cpus-per-task=8 --mem=32G build_sif.sh
#
# -A student matters: the default "asc" account caps jobs at 10 minutes, so the
# build would sit in PENDING with AssocMaxWallDurationPerJobLimit forever.
# Takes ~11 minutes and produces a ~7.8 GB image.
export APPTAINER_TMPDIR=/tmp/$USER/aptmp
export APPTAINER_CACHEDIR=/tmp/$USER/apcache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
cd $HOME/apptainer_build || exit 1
rm -f nlp_pytok.sif
apptainer build --fakeroot nlp_pytok.sif nlp_pytok.def
echo "EXIT=$?"
ls -lh nlp_pytok.sif
