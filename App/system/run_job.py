"""
Functions to send SLURM jobs
Submit and monitor the two-stage CIB analysis pipeline.
The web app only knows about two jobs: download/transcription and analysis.

We don't put the downloading (CPU) and the analysis (GPU) in the same script/image.
We send two distinct sbatch jobs, in the same SSH session,
(linked with `--dependency=afterok:<id>`)

    1. download_job -> CPU partition (haswell), run2.sh, pytok.sif image, WITHOUT --nv
    (we don't have an allocated GPU on this partition)
    2. analysis_job -> GPU partition, run_gpu.sh, a SEPARATE image, with --nv, starts after
    download_job finishes succesfully 
One single call starts both jobs, but each job runs with its own image and correct resources, without
putting --nv in a CPU job.
"""

import json
import re
import shutil
import subprocess
import itertools
import random
import os
from pathlib import Path
from uuid import uuid4

_mock_job_counter = itertools.count(90000)
_mock_job_states = {}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "App" / "scripts"
RESULTS_DIR = PROJECT_ROOT / "App" / "results"

SBATCH_ID_RE = re.compile(r"Submitted batch job (\d+)")

# Set CIB_MOCK_RESULTS=1 for local UI development. Real cluster execution is
# the default so the application cannot silently report fake research results.
MOCK_RESULTS_TESTING = os.getenv("CIB_MOCK_RESULTS", "0").strip().lower() in {"1", "true", "yes", "on"}

# The default association ("asc") caps every job at 10 minutes, which leaves
# any real scrape stuck in PENDING with AssocMaxWallDurationPerJobLimit.
# "student" allows the 12h the guides describe, so submit against it explicitly.
SLURM_ACCOUNT = "student"

# Every job runs on GPU, in the shared image at
# /export/projects/nlp/containers/nlp_pytok.sif. Whisper and the claim
# extractor are both far faster there, and the wrappers pass --nv.
GPU_PARTITION = "dgxh100"
GPU_GRES = "gpu:1"

# Scraping pace, randomised per submission so repeated runs don't hit TikTok
# with an identical rhythm.
SLEEP_CHOICES = (3, 4, 5)          # --sleep, seconds between videos
REQUEST_DELAY_RANGE = (3, 7)       # --request_delay, seconds before each request


# ---------------------------------------------------------------------------
# Claims analysis mode: extract verifiable claims, merge them, rank by how many
# distinct accounts assert each one. Separate from the coordination analysis
# above, which runs on CPU; claim extraction with a 12B model needs a GPU.
# ---------------------------------------------------------------------------
BACKENDS = {
    "cpu":  {"partition": "haswell", "wrapper": "run_gpu.sh",        "gres": None,
             "cpus": "16", "mem": "48G", "time": "0-6"},
    "gguf": {"partition": "haswell", "wrapper": "run_gpu.sh",        "gres": None,
             "cpus": "16", "mem": "48G", "time": "0-6"},
    "gpu":  {"partition": "dgxh100", "wrapper": "run_claims_gpu.sh", "gres": "gpu:1",
             "cpus": "8",  "mem": "80G", "time": "0-6"},
}
DEFAULT_BACKEND = "gpu"

# PROVISIONAL, not settled. The benchmark ranked prompts by "grounding" (share
# of a claim's words present in the transcript), which saturates at 1.00 for
# both extractive and factual on gemma-4 and only rewards verbatim copying - so
# it cannot separate them on usefulness. Treat these as configurable defaults,
# not a conclusion; the model/prompt choice needs an evaluation that measures
# whether a claim is worth checking, not how faithfully it was copied.
# No judge stage: gemma-4's output was good enough on inspection to skip it.
#
# structured is the default prompt because it wins on every measured axis:
# best coverage (466 claims over 94 transcripts, only 8 with no result, against
# factual's 150 and 37), near-atomic claims (1.29 assertions each vs factual's
# 2.38, so a fact-checker does not have to take them apart), perfect numeric
# fidelity, and by far the least non-factual output - a judge pass rejects
# 13.3% of it against 35.4% for factual. Note that factual was written
# specifically to need no judge and does not achieve that.
#
# The cost is merge time: structured yields ~3x the claims and merge candidate
# pairs grow with the square of that, so a 200-video run spends ~30 min merging
# rather than ~4. See _cluster in analyze_claims.py.
CLAIMS_MODEL = "google/gemma-4-12B-it"
CLAIMS_PROMPT = "structured"

# Offered in the UI's advanced settings. Both were measured on all 94
# transcripts; the older models are omitted because they either fabricate
# figures or return nothing on a third of the corpus.
CLAIMS_MODELS = {
    "google/gemma-4-12B-it": "gemma-4 12B",
    "Qwen/Qwen3.6-27B": "Qwen3.6 27B",
}
CLAIMS_PROMPTS = ("baseline", "strict", "fewshot", "structured", "factual",
                  "proposition", "extractive")

# Only used when the merge judge is disabled. With the judge on (the default)
# the operative knobs live in analyze_claims: --merge_recall 0.60 as a cosine
# recall filter, then an LLM verdict per pair, then complete linkage.
#
# Cosine alone was measured at 0.25 precision at this threshold against hand
# labels; judge-gated at a 0.60 floor reaches F1 0.80 (results/merge_labels.csv).
# On a real single-hashtag run the linkage rule mattered more than either: with
# connected components 153 claims from 44 of 75 accounts collapsed into one
# cluster labelled "Drona s-a prabusit", while complete linkage on the same
# verdicts gave 49 multi-account clusters with a largest of 8.
CLAIMS_SIM_THRESHOLD = 0.65

# claims job id -> the file it writes, so fetch_claims_result can find it
_claims_files = {}


def _pacing_args(paced=False):
    """--sleep / --request_delay for a scraping job.

    Unpaced by default. Pacing exists to avoid TikTok's CDN returning 403
    Forbidden, but a 200-video scrape measured 25 minutes unpaced against
    ~85 paced, with zero 403s - so paying that cost up front is usually waste.
    A run that does hit 403s can be retried with pacing on, which is what
    retry_claims_pipeline does.
    """
    if not paced:
        return ["--sleep", "0", "--request_delay", "0"]
    return [
        "--sleep", str(random.choice(SLEEP_CHOICES)),
        "--request_delay", str(random.randint(*REQUEST_DELAY_RANGE)),
    ]


# Only a [download-fail] line counts. A bare "403" also matches inside TikTok
# video ids (7000000000000403000), which is a false positive I hit once already.
FORBIDDEN_RE = re.compile(r"^\[download-fail\].*?\b(?:403|forbidden)\b", re.I | re.M)


def download_forbidden_count(job_id):
    """How many downloads a job lost to 403 Forbidden."""
    return len(FORBIDDEN_RE.findall(_read_log(job_id)))

class JobError(RuntimeError):
    pass


# SLURM clients live in /usr/bin on the FEP login nodes. shutil.which fails if
# the app is started with a stripped PATH, on a compute node, or inside the
# Apptainer image - the image deliberately has no SLURM client, since its job
# is to run work the scheduler hands it, not to submit.
_SLURM_DIRS = ("/usr/bin", "/usr/local/bin", "/opt/slurm/bin", "/cm/shared/apps/slurm/current/bin")


def _slurm_bin(name: str) -> str:
    """Absolute path to a SLURM client, or a JobError naming the likely cause."""
    found = shutil.which(name)
    if found:
        return found
    for d in _SLURM_DIRS:
        cand = Path(d) / name
        if cand.exists():
            return str(cand)
    raise JobError(
        f"{name} not found. The app must run on a FEP login node with the "
        f"system python - not inside the Apptainer image (which has no SLURM "
        f"client) and not on a compute node. For UI work without a cluster, "
        f"start it with CIB_MOCK_RESULTS=1.")


def _run(args: list[str]) -> str:
    """Run a SLURM command, turning every failure into JobError.

    Anything that is not a JobError escapes the route handlers as an HTTP 500
    with an HTML body, which the UI can only report as "Server returned HTTP
    500". A busy controller makes sbatch/squeue slow, so the timeout is
    generous and, like a missing binary, surfaces as a readable message.
    """
    args = [_slurm_bin(args[0]), *args[1:]]
    try:
        result = subprocess.run(
            args, cwd=SCRIPTS_DIR, capture_output=True,
            text=True, timeout=120,
        )
    except subprocess.TimeoutExpired as e:
        raise JobError(
            f"{args[0]} did not respond within {e.timeout:.0f}s - the SLURM "
            f"controller is busy. Try again in a moment.") from e
    except OSError as e:
        raise JobError(f"could not run {args[0]}: {e}") from e
    if result.returncode != 0:
        raise JobError(f"Command failed ({result.returncode}): {' '.join(args)}\n{result.stderr}")
    return result.stdout.strip()
    

def _parse_job_id(sbatch_output: str) -> str:
    """Extract a numeric SLURM job id from normal or --parsable sbatch output."""
    text = sbatch_output.strip()
    # --parsable may return `12345` or `12345;cluster`.
    first = text.splitlines()[-1].strip() if text else ""
    candidate = first.split(";", 1)[0]
    if candidate.isdigit():
        return candidate
    m = SBATCH_ID_RE.search(text)
    if m:
        return m.group(1)
    raise JobError(f"couldn't extract job id from: {sbatch_output!r}")


def submit_pipeline(hashtags, count, network_types, accounts="all", top_k_claims=5):
    """
    Sends the complete pipeline: download (CPU) -> analysis (GPU, dependent).
    `network_types` is a list, ex. ["temporal", "content"] - combines automatically
    Returns {"download_job_id": ..., "analysis_job_id": ...}.
    """

    if MOCK_RESULTS_TESTING == 1:
        return _mock_submit_pipeline()

    hashtag_arg = ",".join(hashtags)
    hashtag_arg = hashtag_arg.replace("#", "")
    network_types_arg = ",".join(network_types)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_DIR / "runs" / uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)

    download_output = _run([
        "sbatch", "-A", SLURM_ACCOUNT, "-p", GPU_PARTITION, f"--gres={GPU_GRES}",
        "--time=0-6", "--parsable",
        "--cpus-per-task=8", "--mem=64G", str(SCRIPTS_DIR / "run2_gpu.sh"),
        str(SCRIPTS_DIR / "download.py"),
        "--hashtags", hashtag_arg, "--count", str(int(count)),
        "--root", str(run_dir),
        "--out_dir", str(run_dir),
        "--device", "cuda", "--compute_type", "float16",
        ] + _pacing_args())
    download_job_id = _parse_job_id(download_output)


    #analysis_job_id = "670" # wrote this for testing purpose
    #_mock_job_states[analysis_job_id] = {"stage": 0, "final": "COMPLETED"}

    analysis_output = _run([
        "sbatch", "-A", SLURM_ACCOUNT, "-p", GPU_PARTITION, f"--gres={GPU_GRES}",
        "--time=0-6", "--parsable",
        "--cpus-per-task=8", "--mem=64G", f"--dependency=afterok:{download_job_id}",
        str(SCRIPTS_DIR / "run_claims_gpu.sh"), str(SCRIPTS_DIR / "analyze.py"),
        "--network-types", network_types_arg,
        "--input-dir", str(run_dir),
        "--out", str(run_dir / "analysis.json"),
        "--accounts", accounts if isinstance(accounts, str) else ",".join(accounts),
        "--top-k-claims", str(int(top_k_claims)),
        "--device", "cuda",
    ])
    analysis_job_id = _parse_job_id(analysis_output)

    (run_dir / "job.json").write_text(json.dumps({
            "download_job_id": download_job_id, "analysis_job_id": analysis_job_id
    }), encoding="utf-8")
    return {"download_job_id": download_job_id, "analysis_job_id": analysis_job_id}

def job_status(job_id):
    """Interogates squeue/sacct for job status"""
    #if job_id == "670": # delete this after the analysis part has been implemented
        #return _mock_job_status(job_id)

    if MOCK_RESULTS_TESTING == 1:
        return _mock_job_status(job_id)

    # squeue only knows live jobs and exits 1 with "Invalid job id specified"
    # once a job ages out of the queue, so its failure is expected, not fatal:
    # fall through to sacct, which keeps finished jobs.
    try:
        out = _run(["squeue", "-j", str(job_id), "-h", "-o", "%T"])
    except JobError:
        out = ""
    if out:
        return out.splitlines()[0].strip() # PENDING / RUNNING / COMPLETING ...
    out = _run([
        "sacct", "-X", "-j", str(job_id),
        "--format=State", "--noheader", "-P",
    ])
    states = [line.strip().split("|", 1)[0] for line in out.splitlines() if line.strip()]
    return states[0].rstrip("+") if states else "UNKNOWN"



def fetch_result(analysis_job_id):
    """Reads the result"""
    # return _mock_fetch_result(analysis_job_id) # remove after the analysis part has been implemented

    if MOCK_RESULTS_TESTING == 1:
        return _mock_fetch_result(analysis_job_id)

    run_files = list((PROJECT_ROOT / "App" / "results" / "runs").glob("*/job.json"))
    path = None
    for manifest in run_files:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(data.get("analysis_job_id")) == str(analysis_job_id):
            path = manifest.parent / "analysis.json"
            break
    if path is None or not path.exists():
        raise JobError(f"the result does not exist yet for analysis job {analysis_job_id}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise JobError(f"result file is not valid JSON: {path}") from exc
    
    

# mock results (for testing purpose)

def _mock_submit_pipeline():
    dl_id = str(next(_mock_job_counter))
    an_id = str(next(_mock_job_counter))
    _mock_job_states[dl_id] = {"stage": 0, "final": "COMPLETED"}
    _mock_job_states[an_id] = {"stage": 0, "final": "COMPLETED"}
    return {"download_job_id": dl_id, "analysis_job_id": an_id}


def _mock_job_status(job_id):
    state = _mock_job_states.setdefault(job_id, {"stage": 0, "final": "COMPLETED"})
    sequence = ["PENDING", "RUNNING", state["final"]]
    idx = min(state["stage"], len(sequence) - 1)
    status = sequence[idx]
    state["stage"] += 1
    return status


_MOCK_CLAIMS_POOL = [
    "Vaccinul conține microcipuri",
    "Alegerile au fost fraudate în masă",
    "Criza climatică e o invenție",
    "Apa de la robinet e periculoasă",
    "5G provoacă boli respiratorii",
    "Guvernul ascunde adevărul despre economie",
]


def _mock_fetch_result(job_id):
    random.seed(hash(job_id) % (2**32))
    n_coordinated = random.randint(4, 8)
    n_organic = random.randint(15, 30)

    nodes, edges, groups = [], [], []

    coord_accounts = [f"coord_acc{i}" for i in range(n_coordinated)]
    for a, b in itertools.combinations(coord_accounts, 2):
        if random.random() < 0.6:
            edges.append({"source": a, "target": b, "coordinated": True})
    for a in coord_accounts:
        nodes.append({"id": a, "cluster": 0, "coordinated": True})
    groups.append({"id": 0, "accounts": coord_accounts, "coordinated": True, "size": len(coord_accounts)})

    for i in range(n_organic):
        acc = f"organic_acc{i}"
        nodes.append({"id": acc, "cluster": i + 1, "coordinated": False})
        groups.append({"id": i + 1, "accounts": [acc], "coordinated": False, "size": 1})
        if random.random() < 0.3:
            other = random.choice(nodes[:-1])["id"]
            edges.append({"source": acc, "target": other, "coordinated": False})

    claims = []
    for text in random.sample(_MOCK_CLAIMS_POOL, k=min(4, len(_MOCK_CLAIMS_POOL))):
        supporters = random.sample(coord_accounts, k=random.randint(2, len(coord_accounts)))
        claims.append({"claim": text, "frequency": len(supporters), "accounts": supporters})
    claims.sort(key=lambda c: -c["frequency"])

    return {
        "network": {"nodes": nodes, "edges": edges},
        "groups": groups,
        "claims": claims,
        "n_videos": random.randint(120, 900),
        "n_accounts": n_coordinated + n_organic,
    }


def _log_path(job_id):
    """Where slurm wrote a job's log.

    sbatch writes to its invocation cwd, which for app-submitted jobs is
    SCRIPTS_DIR. A job submitted by hand from a shell lands elsewhere, and an
    empty log silently reads as "0 done", so check the usual places and return
    the first that exists.
    """
    name = f"slurm-{int(job_id)}.out"
    for d in (SCRIPTS_DIR, PROJECT_ROOT, Path.home()):
        p = d / name
        if p.exists():
            return p
    return SCRIPTS_DIR / name


def job_log(job_id, lines=40):
    """Tail of a job's slurm output, for the live progress panel.

    A PENDING job has no log file yet; that is not an error.
    """
    try:
        return _run(["tail", "-n", str(int(lines)), str(_log_path(job_id))])
    except Exception:  # noqa: BLE001 - the log is a nicety, never fail a run
        return ""


def _read_log(job_id):
    """Whole log, carriage returns normalised.

    tqdm redraws a progress bar with \r, so a plain read leaves the last line
    of the file looking stale; splitting on \r as well as \n avoids that.
    """
    try:
        p = _log_path(job_id)
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    except Exception:  # noqa: BLE001 - progress is a nicety, never fail a run
        return ""


# Phases, in the order the pipeline runs them. Each is recognised by a marker
# the scripts already print, so nothing had to be instrumented for the UI.
_PHASES = ("downloading", "transcribing", "extracting", "merging")


def _download_progress(log, requested):
    """(phase, done, total) for the download job."""
    # one "N videos enumerated" line per hashtag; they add up
    enumerated = sum(int(n) for n in re.findall(r"(\d+) videos enumerated", log))
    got = len(re.findall(r"^\[(?:downloaded|have-file)\]", log, re.M))
    if "[loading] Initializing whisper" in log:
        done = len(re.findall(r"^\[transcribing\]", log, re.M))
        return "transcribing", done, got or done
    return "downloading", got, enumerated or int(requested or 0)


def _analysis_progress(log):
    """(phase, done, total) for the extract+merge job."""
    if "[merge]" in log:
        pairs = re.findall(r"\[merge\] (\d+) candidate pairs", log)
        if "judge accepted" in log:
            total = int(pairs[-1]) if pairs else 0
            return "merging", total, total
        if pairs:
            judged = re.findall(r"judged (\d+)/(\d+)", log)
            done = int(judged[-1][0]) if judged else 0
            return "merging", done, int(pairs[-1])
        return "merging", 0, 0          # still embedding
    claims = re.findall(r"\[claims\] (\d+)/(\d+)", log)
    if claims:
        return "extracting", int(claims[-1][0]), int(claims[-1][1])
    return "extracting", 0, 0


def pipeline_progress(download_job_id, analysis_job_id, requested=None):
    """Combined state and per-phase progress for the two chained jobs.

    The state deliberately does not mirror one job's SLURM state. The analysis
    job sits PENDING behind its dependency for the whole download, so reporting
    either job's raw state makes the UI flip between PENDING and RUNNING. The
    pipeline is PENDING only while nothing has started.
    """
    d_state = job_status(download_job_id)
    a_state = job_status(analysis_job_id)
    bad = {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL"}

    if a_state == "COMPLETED":
        state = "COMPLETED"
    elif d_state in bad or a_state in bad:
        state = "FAILED"
    elif d_state == "PENDING" and a_state == "PENDING":
        state = "PENDING"
    else:
        state = "RUNNING"

    if a_state in {"RUNNING", "COMPLETING", "COMPLETED"} or "[claims]" in _read_log(analysis_job_id):
        phase, done, total = _analysis_progress(_read_log(analysis_job_id))
    else:
        phase, done, total = _download_progress(_read_log(download_job_id), requested)

    if state == "COMPLETED":
        phase, done, total = "done", total, total
    return {
        "state": state, "phase": phase, "done": done, "total": total,
        "phases": list(_PHASES),
        "download_state": d_state, "analysis_state": a_state,
        # non-zero means the scrape is being throttled by TikTok and a paced
        # retry is worth offering
        "forbidden": download_forbidden_count(download_job_id),
    }


def submit_claims_pipeline(hashtags, count, top_k_claims=5,
                           backend=DEFAULT_BACKEND, accounts="all",
                           model=None, prompt=None, merge=True, paced=False):
    """Download + transcribe, then extract and merge verifiable claims.

    Returns {"download_job_id": ..., "analysis_job_id": ...}.
    """
    if backend not in BACKENDS:
        raise JobError(f"unknown backend {backend!r}; choose from {list(BACKENDS)}")
    model = model or CLAIMS_MODEL
    prompt = prompt or CLAIMS_PROMPT
    if model not in CLAIMS_MODELS:
        raise JobError(f"unknown model {model!r}; choose from {list(CLAIMS_MODELS)}")
    if prompt not in CLAIMS_PROMPTS:
        raise JobError(f"unknown prompt {prompt!r}; choose from {list(CLAIMS_PROMPTS)}")
    cfg = BACKENDS[backend]

    hashtags = [h.strip().lstrip("#") for h in hashtags if str(h).strip()]
    if not hashtags:
        raise JobError("no hashtag given")

    if MOCK_RESULTS_TESTING:
        return _mock_submit_pipeline()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_DIR / "runs" / uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)

    download_output = _run([
        "sbatch", "-A", SLURM_ACCOUNT, "-p", GPU_PARTITION, f"--gres={GPU_GRES}",
        "--time=0-6", "--parsable",
        "--cpus-per-task=8", "--mem=64G", str(SCRIPTS_DIR / "run2_gpu.sh"), str(SCRIPTS_DIR / "download.py"),
        "--hashtags", ",".join(hashtags), "--count", str(int(count)),
        "--root", str(run_dir), "--out_dir", str(run_dir),
        "--device", "cuda", "--compute_type", "float16",
        ] + _pacing_args(paced))
    download_job_id = _parse_job_id(download_output)

    claims_file = run_dir / "claims.json"
    cmd = [
        "sbatch", "-A", SLURM_ACCOUNT, "-p", cfg["partition"],
        f"--time={cfg['time']}", "--parsable",
        f"--cpus-per-task={cfg['cpus']}", f"--mem={cfg['mem']}",
        f"--dependency=afterok:{download_job_id}",
    ]
    if cfg["gres"]:
        cmd.append(f"--gres={cfg['gres']}")
    cmd += [
        str(SCRIPTS_DIR / cfg["wrapper"]), str(SCRIPTS_DIR / "analyze_claims.py"),
        "--input", str(run_dir),
        "--out", str(claims_file),
        "--accounts", accounts if isinstance(accounts, str) else ",".join(accounts),
        "--top_k_claims", str(int(top_k_claims)),
        "--backend", backend,
        "--model", model,
        "--prompt", prompt,
        "--sim_threshold", str(CLAIMS_SIM_THRESHOLD),
    ]
    if not merge:
        cmd.append("--no_merge")
    analysis_job_id = _parse_job_id(_run(cmd))
    _claims_files[analysis_job_id] = claims_file

    (run_dir / "job.json").write_text(json.dumps({
        "download_job_id": download_job_id,
        "analysis_job_id": analysis_job_id,
        "mode": "claims", "model": model, "prompt": prompt, "merge": bool(merge),
        # enough to resubmit the identical run with pacing on
        "hashtags": hashtags, "count": int(count), "top_k_claims": int(top_k_claims),
        "backend": backend, "accounts": accounts, "paced": bool(paced),
    }), encoding="utf-8")
    return {"download_job_id": download_job_id, "analysis_job_id": analysis_job_id}


def _run_meta(job_id):
    """The job.json for whichever run this job id belongs to."""
    for cand in sorted((RESULTS_DIR / "runs").glob("*/job.json"), reverse=True):
        try:
            meta = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(job_id) in (str(meta.get("download_job_id")),
                           str(meta.get("analysis_job_id"))):
            return meta
    return None


def retry_claims_pipeline(job_id, force=False):
    """Resubmit a run with pacing on, after it lost downloads to 403s.

    Returns {"skipped": True, ...} when nothing was blocked, so the caller can
    say "no 403s, nothing to retry" instead of silently burning an hour of
    throttled scraping for no reason.
    """
    meta = _run_meta(job_id)
    if not meta:
        raise JobError(f"no run found for job {job_id}")
    if meta.get("mode") != "claims":
        raise JobError("only claims runs can be retried")
    if meta.get("paced"):
        raise JobError("that run already used pacing; a retry would change nothing")

    n = download_forbidden_count(meta.get("download_job_id"))
    if not n and not force:
        return {"skipped": True, "forbidden": 0}
    out = submit_claims_pipeline(
        meta.get("hashtags") or [], meta.get("count") or 0,
        top_k_claims=meta.get("top_k_claims", 5),
        backend=meta.get("backend", DEFAULT_BACKEND),
        accounts=meta.get("accounts", "all"),
        model=meta.get("model"), prompt=meta.get("prompt"),
        merge=meta.get("merge", True), paced=True,
    )
    return {**out, "forbidden": n, "retry_of": str(job_id), "paced": True}


def submit_remerge(analysis_job_id, accounts, backend=DEFAULT_BACKEND):
    """Re-merge an existing run for a subset of accounts.

    Only merging is redone. Extraction does not depend on the account
    selection and is the expensive stage, so re-running it would cost minutes
    for no change in output.
    """
    if MOCK_RESULTS_TESTING:
        job_id = str(next(_mock_job_counter))
        _claims_files[job_id] = _claims_files.get(analysis_job_id)
        return {"analysis_job_id": job_id}

    src = _claims_files.get(analysis_job_id)
    if src is None:
        for cand in sorted((RESULTS_DIR / "runs").glob("*/job.json"), reverse=True):
            try:
                meta = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if str(meta.get("analysis_job_id")) == str(analysis_job_id):
                src = cand.parent / "claims.json"
                break
    if src is None or not Path(src).exists():
        raise JobError(f"no claims file for job {analysis_job_id}")

    accounts_arg = accounts if isinstance(accounts, str) else ",".join(accounts)
    if not accounts_arg.strip():
        raise JobError("no accounts selected")
    cfg = BACKENDS[backend]
    out = Path(src).parent / f"claims_remerge_{uuid4().hex[:8]}.json"
    cmd = [
        "sbatch", "-A", SLURM_ACCOUNT, "-p", cfg["partition"],
        f"--time={cfg['time']}", "--parsable",
        f"--cpus-per-task={cfg['cpus']}", f"--mem={cfg['mem']}",
    ]
    if cfg["gres"]:
        cmd.append(f"--gres={cfg['gres']}")
    cmd += [
        str(SCRIPTS_DIR / cfg["wrapper"]), str(SCRIPTS_DIR / "analyze_claims.py"),
        "--remerge", str(src), "--out", str(out),
        "--accounts", accounts_arg, "--backend", backend,
    ]
    job_id = _parse_job_id(_run(cmd))
    _claims_files[job_id] = out
    return {"analysis_job_id": job_id}


def fetch_claims_result(analysis_job_id, top_n=20):
    """The merged, account-mapped claims for a finished claims job."""
    if MOCK_RESULTS_TESTING:
        return _mock_claims_result(top_n)

    path = _claims_files.get(analysis_job_id)
    if path is None:
        for cand in sorted((RESULTS_DIR / "runs").glob("*/job.json"), reverse=True):
            try:
                meta = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if str(meta.get("analysis_job_id")) == str(analysis_job_id):
                path = cand.parent / "claims.json"
                break
    if path is None or not Path(path).exists():
        raise JobError(f"no claims file for job {analysis_job_id}")

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    claims = data.get("claims", [])
    return {
        "claims": claims[:top_n],
        "total_claims": len(claims),
        "shown": min(top_n, len(claims)),
        "per_account": data.get("per_account", {}),
        "n_videos": data.get("n_videos", 0),
        "n_accounts": data.get("n_accounts", 0),
        "funnel": data.get("funnel"),
        "params": data.get("params", {}),
    }


def _mock_claims_result(top_n=20):
    """Shape-accurate sample so the UI can be developed without the cluster."""
    sample = [
        ("Dunarea a ajuns la cel mai mic debit din ultimii 50 de ani", 4),
        ("Guvernul condus de Bolojan a fost demis prin motiune de cenzura", 3),
        ("5,7 milioane de cetateni romani traiesc in afara granitelor", 3),
        ("O drona ruseasca a explodat pe un bloc de locuinte din Galati", 2),
        ("In 2025 autoritatile au capturat 3 tone de droguri in Romania", 1),
    ]
    claims = [{"claim": c, "frequency": f,
               "accounts": [f"cont_{i}{j}" for j in range(f)],
               "video_ids": [f"vid{i}{j}" for j in range(f)],
               "n_mentions": f, "variants": [c]}
              for i, (c, f) in enumerate(sample)]
    return {"claims": claims[:top_n], "total_claims": len(claims),
            "shown": min(top_n, len(claims)),
            "per_account": {a: [c["claim"]] for c in claims for a in c["accounts"]},
            "n_videos": 12, "n_accounts": 9,
            # realistic funnel: most scraped videos have no usable speech
            "funnel": {"scraped": 40, "no_usable_speech": 25, "analysed": 12,
                       "with_claims": 9, "accounts_analysed": 9,
                       "accounts_with_claims": 7},
            "params": {"model": CLAIMS_MODEL, "prompt": CLAIMS_PROMPT, "judge": None}}
