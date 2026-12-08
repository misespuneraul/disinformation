#!/bin/sh
# Build nlp_pytok.sif on a compute node, then publish it to the shared
# containers directory that run2.sh / run_gpu.sh point at.
#   sbatch -A student -p haswell --time=0-2 --cpus-per-task=8 --mem=32G build_deploy.sh
export APPTAINER_TMPDIR=/tmp/$USER/aptmp
export APPTAINER_CACHEDIR=/tmp/$USER/apcache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
cd $HOME/apptainer_build || exit 1
rm -f nlp_pytok.sif
apptainer build --fakeroot nlp_pytok.sif nlp_pytok.def || { echo "BUILD FAILED"; exit 1; }
echo "BUILD OK"; ls -lh nlp_pytok.sif

# publish only after a successful build, so a failure never leaves the shared
# copy broken; write beside it and rename so the swap is atomic
DEST=/export/projects/nlp/containers
cp nlp_pytok.sif $DEST/nlp_pytok.sif.new && mv -f $DEST/nlp_pytok.sif.new $DEST/nlp_pytok.sif \
  && echo "DEPLOYED to $DEST" && ls -lh $DEST/nlp_pytok.sif || echo "DEPLOY FAILED"
