# `nlp_pytok.sif` — build & deploy

One Apptainer image covering both `transcribe_hashtag_json.py` and
`dissinformation_upb/App`. Python **3.12** only (Ubuntu 24.04's system
interpreter), matching what the project runs locally.

| file | purpose |
| --- | --- |
| `nlp_pytok.def` | image definition |
| `run.sh` | GPU jobs — `--nv`, no xvfb |
| `run2.sh` | CPU jobs — `xvfb-run -a`, no `--nv` (pytok needs a display) |

---

## 1. Build the image (macOS → Lima → Apptainer)

Apptainer isn't supported natively on macOS, so it's built inside an **x86_64**
Lima VM — the arm64 default isn't compatible with the cluster.

### 1a. One-time setup

```bash
brew install lima
limactl create --name nlp-x86_64 --arch x86_64 template://ubuntu-lts
brew install lima-additional-guestagents

limactl start nlp-x86_64
limactl shell nlp-x86_64
```

Inside the VM:

```bash
sudo apt-get update
sudo apt-get install -y wget squashfs-tools uidmap
sudo apt-get -f install -y

cd ~
mkdir -p ~/downloads && cd ~/downloads
wget https://github.com/apptainer/apptainer/releases/download/v1.4.1/apptainer_1.4.1_amd64.deb
sudo dpkg -i apptainer_1.4.1_amd64.deb
apptainer --version

cd ~ && mkdir -p ~/apptainer_build && cd ~/apptainer_build

# needed for some reason
sudo dpkg --configure -a
# if it complains about dependencies:
sudo apt-get -f install -y
```

### 1b. Build (repeat whenever the image changes)

```bash
limactl start nlp-x86_64
limactl shell nlp-x86_64
```

Lima mounts your Mac home read-only at the same path, so the def file is
already visible inside the VM:

```bash
cp ~/NLP_SS/dissinformation/fep_image/nlp_pytok.def ~/apptainer_build/
cd ~/apptainer_build
```

(If the mount isn't there, `nano nlp_pytok.def`, paste the file, `Ctrl+O`,
`Ctrl+X`.)

```bash
sudo apptainer build nlp_pytok.sif nlp_pytok.def
```

Expect **~30–60 min** and **~12–15 GB** — torch + CUDA + NeMo are large. If the
VM runs out of disk, recreate it with more:
`limactl create --name nlp-x86_64 --arch x86_64 --disk 150 template://ubuntu-lts`.

### 1c. Build on FEP instead (what was actually used)

Apptainer 1.4.5 is already on FEP and `--fakeroot` works there via a
root-mapped namespace, so the Lima detour above is optional. Copy the def up
and submit the build as a job:

```bash
scp fep_image/nlp_pytok.def fep_image/build_sif.sh fep:~/apptainer_build/
ssh fep
cd ~/apptainer_build && chmod +x build_sif.sh
sbatch -A student -p haswell --time=0-2 --cpus-per-task=8 --mem=32G build_sif.sh
```

It must be a job, not a login-node command: the login node caps each user at
300 MB of memory and `mksquashfs` peaks around 33 GB, so building there dies
with `signal: killed` at "Creating SIF file...". `-A student` is required too,
or the job is refused for exceeding the default account's 10-minute wall limit.
~11 minutes, ~7.8 GB.

### 1d. Copy out and shut down (Lima path only)

From **outside** the VM (a normal Mac terminal):

```bash
limactl copy nlp-x86_64:~/apptainer_build/nlp_pytok.sif ~/Desktop/nlp_pytok.sif
```

Back inside the VM shell:

```bash
exit
limactl stop nlp-x86_64
```

---

## 2. Upload to FEP

```bash
scp ~/Desktop/nlp_pytok.sif fep:/export/projects/nlp/containers
scp run.sh run2.sh fep:~/
```

(Without the `fep` alias:
`scp ~/Desktop/nlp_pytok.sif $USER@fep.grid.pub.ro:/export/projects/nlp/containers`)

Then on FEP:

```bash
ssh fep
chmod +x run.sh run2.sh
ls /export/projects/nlp/containers   # confirm the image landed
```

---

## 3. Run

### Scraping + download + transcription (CPU)

pytok drives a real Chromium, so it needs `xvfb-run` — that's what `run2.sh`
adds, and why it must **not** carry `--nv` (no GPU is allocated on `haswell`).

```bash
sbatch -p haswell --time=1-0 --cpus-per-task=2 --mem=8G \
    run2.sh transcribe_hashtag_json.py --hashtag romania --count 25 --headless
```

Download only, transcribe later:

```bash
sbatch -p haswell --time=0-6 --cpus-per-task=2 --mem=8G \
    run2.sh transcribe_hashtag_json.py --hashtag romania --count 200 --download_only
```

### Transcription on GPU

```bash
sbatch -p dgxa100 --gres gpu:1 --time=1-0 --cpus-per-task=16 --mem=64G \
    run.sh transcribe_hashtag_json.py --hashtag romania --count 25 --device cuda
```

### Monitoring

```bash
tail -f slurm-<jobid>.out
squeue -p dgxa100,dgxh100,ucsx,hd -o "%i %.9P %.8j %.20u %.2t %.10M  %.20R %.25b %.8c %.11m"
scancel <jobid>
```

Bring results back:

```bash
scp fep:~/romania_transcriptions.json .
```

---

## Notes

- **Models are not baked in.** `HF_HOME` is set to
  `/export/projects/nlp/.cache`, the shared cache both run scripts bind-mount,
  so `large-v3`, `parakeet-tdt-0.6b-v3`, `ro-fast-conformer` and `bge-m3`
  download once and are reused. Check what's already there with
  `ls /export/projects/nlp/.cache/hub`.
- **Chromium lives inside the image** at `/opt/ms-playwright`. At runtime
  `$HOME` is your FEP home, not the container's, so a browser installed under
  `~/.cache` during the build would be invisible on a compute node.
- **`.sif` files are immutable** — nothing can be pip-installed into the image
  afterwards. Adding a package means rebuilding, so the def deliberately
  installs more than the two entry points strictly need (network analysis,
  evaluation) per the FEP guide's advice.
- **pytok is pinned** to commit `4c3bf44`, the pre-zendriver version that
  enumerates *and* downloads without a logged-in account pool. Newer `master`
  requires an account pool and will not work with these scripts.
- **The Flask app** imports itself as `dissinformation_upb.App.system.run_job`,
  so it has to be launched from the directory *above* `dissinformation_upb`
  with that on `PYTHONPATH`. It also shells out to `sbatch`, which means it
  runs on FEP, not on a compute node.
- **Max `--time` is 12 hours**, two concurrent jobs per user. Longer work needs
  checkpointing.
