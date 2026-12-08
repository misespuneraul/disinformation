# CIB analysis of Romanian TikTok

Given one or more hashtags, this project scrapes the matching TikTok videos, transcribes them, and looks for **coordinated inauthentic behaviour (CIB)** and the narratives being pushed. It does this in two ways:

* **Coordination analysis.** It builds a multi-layer network of accounts (shared posting window, shared audio, similar transcripts) and detects communities of suspected coordinated accounts.
* **Claim analysis.** An LLM extracts the verifiable factual claims from each transcript. Equivalent claims are merged across accounts and ranked by how many *distinct* accounts assert them. A claim repeated by many unrelated accounts is the coordination signal.

A Flask front end submits the whole pipeline as SLURM jobs on the UPB **FEP** cluster and shows progress and results live. Videos are deleted once they have been transcribed.

The initial version of this repository (the first commit) was built during the UPB NLP Summer School (2026); see [Credits](#credits). From here on the project is developed and maintained by Raul-Ionuț Năstasie.

---

## Pipeline

```
browser (localhost:8756) ──ssh -L──▶ Flask app on the FEP login node (App/)
                                         │ sbatch ×2, chained with --dependency=afterok
                     ┌───────────────────┴────────────────────┐
          1. download job                            2. analysis job (GPU, dgxh100)
  App/scripts/download.py                    mode = coordination → analyze.py + analyze_groups.py
  pytok (pre-zendriver) → videos             mode = claims       → analyze_claims.py
  faster-whisper large-v3 → transcripts          extract → filter → merge → rank by #accounts
  videos deleted after transcription
                     └──── all inside nlp_pytok.sif (fep_image/) ────┘
```

| stage            | what was chosen                                                           | why (details in `results/` and `Raport.docx`)                                                                                                                                                |
| ---------------- | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ASR              | **Whisper large-v3** (faster-whisper)                               | WER 12.58 % / CER 6.95 % on 94 hand-transcribed clips, against Parakeet at 25.70 % and ro-fast-conformer at 20.41 %                                                                                |
| claim extraction | **gemma-4-12B-it**, prompt **`structured`**                 | Best of the 28 model × prompt cells: 466 claims, only 8 transcripts with no claims, ~1.3 assertions per claim, perfect numeric fidelity. Qwen3.6-27B is offered as an alternative                 |
| claim filtering  | deterministic                                                             | drops deictic claims ("this", "here") and claims citing figures that are not in the transcript                                                                                                     |
| claim merging    | cosine recall ≥ 0.60 → LLM judge per pair → **complete linkage** | Cosine alone had 0.25 precision. The judge-gated version reaches F1 0.80 on hand labels. Connected components chained 153 claims into one cluster; complete linkage gave 49 multi-account clusters |

---

## Layout

```
App/                 the application (this is what runs)
  app.py             Flask server and JSON API (port 8756)
  system/run_job.py  SLURM submission, status, progress parsing, result loading
  scripts/           what the jobs execute on the cluster
    download.py        hashtag → metadata → videos → Whisper transcripts
    analyze.py         coordination mode: builds the frontend result
    analyze_groups.py  multi-layer network (temporal / audio / semantic) and communities
    analyze_claims.py  claim extraction, filtering, merging and ranking
    run2.sh / run2_gpu.sh / run_gpu.sh / run_claims_gpu.sh   apptainer wrappers
  templates/ static/ the UI
  test_app.py        offline test suite (mock mode)
fep_image/           Apptainer image: nlp_pytok.def, build and deploy scripts, wrappers, check_image.py
research/            the experiments behind the choices above, one script per decision (see below)
results/             every output that matters (benchmark matrix, merge labels, runs, experiment logs)
data/                spreadsheets and transcripts (the raw scrape and videos are not in git)
Raport.docx          project report (Romanian)
LICENSE              MIT
requirements.txt     local Python dependencies (the cluster uses the image instead)
prezentare_cib.html  final presentation (open in a browser)
```

---

## Running the app

The app runs on an **FEP login node** with the system Python, because it needs `sbatch`/`squeue`/`sacct`, and the image deliberately has no SLURM client. The jobs it submits run inside the image.

```bash
# once, on FEP
git clone https://github.com/misespuneraul/dissinformation.git ~/dissinformation
python3 -m pip install --user flask

# every time
ssh fep
cd ~/dissinformation/App && /usr/bin/python3 app.py

# on your laptop, in another terminal
ssh -L 8756:localhost:8756 fep        # then open http://localhost:8756
```

In the UI, enter hashtags and a video count, then pick a mode:

* **coordination**: choose the network layers (temporal, audio, content).
* **claims**: choose top-k claims per video. Model, prompt, backend and pacing are under advanced settings.

The sidebar filters claims by account and can re-merge just the selected accounts. Each run is stored in `App/results/runs/<id>/`, which is gitignored.

**Without the cluster**, for UI work on a laptop:

```bash
python3.12 -m pip install -r requirements.txt   # once; flask alone is enough for the UI
cd App
CIB_MOCK_RESULTS=1 python3 app.py        # fake jobs and results
CIB_MOCK_RESULTS=1 python3 test_app.py   # offline test suite, should print ALL PASS
```

`fep_image/run_app.sh` is an alternative launcher that starts the app *inside* the image, with sbatch, munge, `/etc/slurm` and a passwd view bound in.

### Cluster notes

* Jobs are submitted with `-A student`. The default `asc` account caps jobs at 10 minutes, so they would sit in PENDING.
* Downloads and analysis run on `dgxh100` with `--gres gpu:1`. The `cpu` and `gguf` backends for claims use `haswell`.
* Limits: 12 h per job and 2 concurrent jobs per user.
* The image lives at `/export/projects/nlp/containers/nlp_pytok.sif`, and the HF cache at `/export/projects/nlp/.cache`. The wrappers set `APPTAINERENV_HF_TOKEN_PATH` because the shared cache's token file belongs to another user and is mode 600.
* An unpaced 200-video scrape takes about 25 minutes. Merging claims for 200 videos with the `structured` prompt takes about 30 minutes, because the number of candidate pairs grows with the square of the claim count.

## Building the image

See [`fep_image/README.md`](fep_image/README.md). In short, build on a FEP compute node (the login node's 300 MB memory cap kills `mksquashfs`):

```bash
mkdir -p ~/apptainer_build && cp fep_image/nlp_pytok.def fep_image/build_deploy.sh ~/apptainer_build/
cd ~/apptainer_build
sbatch -A student -p haswell --time=0-2 --cpus-per-task=8 --mem=32G build_deploy.sh
```

`build_deploy.sh` builds the image and then atomically replaces the shared copy in `/export/projects/nlp/containers/`. The image pins pytok to the pre-zendriver commit `4c3bf44` and installs `transformers==5.16.1` last, because gemma-4 and Qwen3.6 need it.

---

## Research

Each script backs one decision in the table above. They are **not** part of the app, but they import its code (`App/scripts/analyze_claims.py`) so what they measure is what the app ships. `research/common.py` holds the shared paths and the claim filter, so every script runs from any directory, locally or on FEP. Where an experiment's output was only ever printed to the console, it is kept in [`results/experiment_logs.md`](results/experiment_logs.md).

### `research/asr/`: which speech-recognition model

Paths are relative to the working directory, so **run these from `data/`**, for example `cd data && python3 ../research/asr/analyze_models.py`.

| script                     | decision it backs                                                                                                                                                 |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dataset_analysis.ipynb` | how the 94-clip evaluation set was drawn (stratified by class × duration); makes `durations.png`                                                               |
| `transcribe_asr.py`      | runs Whisper, Parakeet and ro-fast-conformer on any rows of `sample_videos.xlsx`; downloads URL rows with yt-dlp first                                          |
| `analyze_models.py`      | **Whisper large-v3** chosen: WER, CER and semantic similarity per model, by author, class and length → `results/asr/model_analysis.xlsx` and the figures |
| `inter_annotator.py`     | quality of the reference transcripts: agreement between two annotators → `results/asr/inter_annotator.xlsx`                                                    |

### `research/claims/`: which model and prompt extract the claims

| script                 | decision it backs                                                                                                                                                                                                                                   |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `claim_benchmark.py` | **gemma-4-12B + `structured`** chosen. Holds the 7 prompts; `matrix` runs every model × prompt over the 94 transcripts into `claim_matrix.jsonl` (resumable); `preliminary` is the first, smaller run that excluded the older models |
| `build_summary.py`   | the metrics used to compare cells (deictic share, assertions per claim, numeric fidelity) → `matrix_summary.csv`; explains why "grounding" was dropped                                                                                           |
| `judge_eval.py`      | **no separate judge stage**: `need` shows it removes only 13.3 % of gemma-4 / structured output                                                                                                                                             |

### `research/merge/`: how equivalent claims are merged

| script                | decision it backs                                                                                                                                                                        |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `merge_methods.py`  | **LLM judge** over cosine, lexical anchors and NLI (`cosine-sweep`, `anchors`, `figures`, `nli-judge`), and why merging pays off at production density (`density`)       |
| `merge_pairs.py`    | `dump` produced the candidate pairs that were hand-labelled into `merge_labels.csv`; `show` prints what a threshold merges                                                         |
| `measure_merge.py`  | **recall floor 0.60**: the shipped merge scores F1 0.80 against the hand labels                                                                                                    |
| `merge_real_run.py` | **complete linkage** instead of connected components (`sweep`, on the 200-video run); `verify` re-merges with the shipped code; `clusters` writes `clustere_afirmatii.txt` |

The image smoke test that justified moving to transformers 5.x is now [`fep_image/check_image.py`](fep_image/check_image.py); run it after every rebuild.

---

## Results (`results/`)

| path                                                   | content                                                                                                        |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| `experiment_logs.md` | console output of the experiments that never wrote a file, with job ids and dates |
| `asr/model_analysis.xlsx`, `asr/figures/`          | the ASR comparison                                                                                             |
| `asr/inter_annotator.xlsx`                           | annotator agreement on the reference transcripts: scores and word-level differences                            |
| `claims/claim_matrix.jsonl`                          | all 28 model × prompt cells over 94 transcripts (2632 generations), one JSON object per line                  |
| `claims/matrix_summary.csv`                          | the metrics per cell                                                                                           |
| `claims/preliminary_bench.json`                      | the first benchmark: 4 older models and 4 prompts, plus the bf16 re-run (float16 emitted empty strings)        |
| `merge/merge_pairs.json`, `merge/merge_labels.csv` | candidate pairs from the benchmark corpus and their hand labels                                                |
| `merge/merge_verdicts.json`                          | LLM-judge verdicts for the 8109 candidate pairs of the 200-video run (saves hours of GPU time)                 |
| `runs/dronagalati200/`                               | the 200-video `#dronagalati` run: transcripts, merged claims (361 claims in 152 groups) and the cluster dump |

## Data (`data/`)

| path                           | content                                                                                                                                                                         |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sample_videos.xlsx`         | the 94-clip evaluation set: three ASR outputs plus the corrected reference transcript                                                                                           |
| `Date_disinfo.xlsx`          | annotation sheet (independent human transcriptions per annotator)                                                                                                               |
| `benchmark_transcripts.json` | the 94 Whisper transcripts every claims experiment reads                                                                                                                        |
| `transcripts.jsonl`          | Whisper transcripts with class and user                                                                                                                                         |
| `dataset_export/<hashtag>/`  | *local only, gitignored:* the raw scrape, i.e. videos and full TikTok metadata (`metadata_clean.jsonl`). Recreate it with `App/scripts/download.py --root dataset_export` |
| `examples/`                  | *local only, gitignored:* sample clips and their raw TikTok `metadata.json`                                                                                                 |

The `.mp4` files (~9.5 GB), `dataset_export/`, `examples/` and `*.sif` images are gitignored. `dataset_export/` and `examples/` are kept out because the raw metadata carries captions and bios with third parties' contact details.

## Privacy and pseudonymisation

Every file in `data/` and `results/` (and the saved output of `research/asr/dataset_analysis.ipynb`) is pseudonymised. TikTok usernames are replaced by `acct_NNNN`, video ids by `vid_NNNNN` and sound ids by `snd_NNNN`, everywhere they occur: JSON fields, URLs, `@handles`, spreadsheet cells and logs. The mapping is consistent across files, so every join (transcripts ↔ claims ↔ hand labels ↔ runs) still works and every number in this README reproduces from the published files. "Original sound - *name*" titles lose the name. Transcripts and claim texts are left verbatim, so this is pseudonymisation, not anonymisation: spoken content can still mention people or outlets.

The mapping back to real accounts is kept privately by the maintainer, outside the repository, and is never committed. Re-running steps that start from raw videos (`research/asr/transcribe_asr.py`, the sampling in `dataset_analysis.ipynb`) needs the original ids, so it only works with a fresh scrape or that private mapping.

Annotators are identified by initials in the transcription sheets and ASR figures: **P**, **R** and **DR**.

## Credits

* **Raul-Ionuț Năstasie**: the download and transcription pipeline, ASR evaluation, claim extraction and merging, the Apptainer image and FEP integration, the UI's claim-analysis features, the presentation, this README, and the pseudonymisation of the published data.
* **Patrick Burdun** ([@patrickburdun05](https://github.com/patrickburdun05)): the original Flask front end; the coordinated-behaviour analysis (`App/scripts/analyze.py`, `App/scripts/analyze_groups.py`: the multi-layer temporal / audio / semantic network and community detection) and its integration with the app; and reference transcriptions for the ASR evaluation set.
* **Denis Iorga** ([@DenisIorga](https://github.com/DenisIorga)): mentoring and guidance throughout the project.

## License

The code is released under the [MIT License](LICENSE). The data in `data/` and `results/` is derived from public TikTok posts and is shared, pseudonymised, for research use only; the original videos and their content belong to their creators.
