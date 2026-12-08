import os
import re
import socket
import sys
from pathlib import Path

from flask import Flask, render_template, jsonify, request

from system import run_job

def _json_error(message, status=400):
    return jsonify({"error": message}), status


# Hashtags and account names end up as sbatch arguments and as directory names
# under the run folder, so anything that could be read as a flag ("--out ..."),
# a path ("../") or a glob is refused here, before it reaches the cluster.
# \w is Unicode-aware, so Romanian letters are fine; TikTok names also allow ".".
_NAME_RE = re.compile(r"[\w.]{1,100}")


def _clean_names(values, strip_chars, what):
    """List of validated names, or raise ValueError with a message for the UI."""
    if isinstance(values, str):
        values = values.split(",")
    if not isinstance(values, list):
        raise ValueError(f"{what} must be a list")
    out = []
    for v in values:
        v = str(v).strip().lstrip(strip_chars)
        if not v:
            continue
        if not _NAME_RE.fullmatch(v) or v.startswith("."):
            raise ValueError(f"invalid {what[:-1]} {v!r}: use letters, digits, '_' or '.'")
        out.append(v)
    return out


def _clean_accounts(accounts):
    if isinstance(accounts, str) and accounts.strip().lower() == "all":
        return "all"
    return _clean_names(accounts, "@", "accounts")

app = Flask(__name__)

# Make it obvious which source tree the running Flask process imported.
print(f"[CIB] app={__file__}")
print(f"[CIB] run_job={run_job.__file__}")
print(f"[CIB] mock_results={run_job.MOCK_RESULTS_TESTING}")
# Where am I actually running? Every "sbatch not found" so far came down to
# the app being started somewhere without a SLURM client.
print(f"[CIB] host={socket.gethostname()}  python={sys.executable}")
if run_job.MOCK_RESULTS_TESTING:
    print("[CIB] sbatch=not needed (mock mode)")
else:
    try:
        print(f"[CIB] sbatch={run_job._slurm_bin('sbatch')}")
    except run_job.JobError:
        print("[CIB] sbatch=NOT FOUND -> this process cannot submit jobs.")
        print("[CIB]        run it on a FEP login node (hostname fepNN.grid.pub.ro),")
        print("[CIB]        or use CIB_MOCK_RESULTS=1 for UI work only.")

def _asset_version():
    """Newest mtime across the static assets, used to bust the browser cache.

    Without this, an edited style.css or app.js keeps being served from cache
    (304) and the old UI looks like a live bug - which cost real debugging time
    at least once.
    """
    newest = 0.0
    static = Path(app.static_folder or "static")
    for pattern in ("css/*.css", "js/*.js"):
        for f in static.glob(pattern):
            try:
                newest = max(newest, f.stat().st_mtime)
            except OSError:
                pass
    return str(int(newest))


@app.context_processor
def _inject_asset_version():
    return {"asset_v": _asset_version()}


@app.errorhandler(Exception)
def _unhandled(e):
    """Return JSON for any unhandled error on an /api route.

    Flask's default 500 is an HTML page, so the UI could only ever say
    "Server returned HTTP 500" with no clue what broke. The traceback still
    goes to the server log.
    """
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return e
    app.logger.exception("unhandled error on %s", request.path)
    if request.path.startswith("/api/"):
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    raise e


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/jobs/submit", methods=["POST"])
def submit_jobs():
    """
    hashtags: list[str]
    count: how many videos per hashtag (k)
    network_types: list[str] from {"temporal", "audio", "content"} -
    one or more (they can combine automatically on the analysis part)
    accounts: "all" or accounts list (subselection for claims)
    top_k_claims: how many claims does the LLM extract per video
    backend: "cpu" | "gguf" | "gpu" - how the claim extraction runs
    """

    payload = request.get_json(force=True) or {}
    hashtags = payload.get("hashtags", [])
    count = payload.get("count", 200)
    network_types = payload.get("network_types") or ["temporal"]
    accounts = payload.get("accounts", "all")
    top_k_claims = payload.get("top_k_claims", 5)
    merge = payload.get("merge", True)
    backend = payload.get("backend", run_job.DEFAULT_BACKEND)
    # "coordination" is the existing network analysis; "claims" runs the
    # extraction pipeline and returns ranked verifiable claims instead.
    mode = str(payload.get("mode", "coordination")).strip().lower()
    claim_model = payload.get("model") or run_job.CLAIMS_MODEL
    claim_prompt = payload.get("prompt") or run_job.CLAIMS_PROMPT

    try:
        hashtags = _clean_names(hashtags, "#", "hashtags")
        accounts = _clean_accounts(accounts)
    except ValueError as e:
        return _json_error(str(e))
    if not hashtags:
        return jsonify({"error": "send at least one hashtag"}), 400
    if not network_types:
        return jsonify({"error": "select at least one network type"}), 400

    if not isinstance(network_types, list):
        return _json_error("network_types must be a list")
    # The UI calls the transcription similarity layer "content"; the
    # analysis module calls it "semantic". Keep that translation at the API boundary.
    network_types = ["semantic" if n == "content" else str(n) for n in network_types]
    if not network_types or any(n not in {"temporal", "audio", "semantic"} for n in network_types):
        return _json_error("network_types must contain temporal, audio and/or content")
    
    try:
        count = int(count)
        top_k_claims = int(top_k_claims)
    except (TypeError, ValueError):
        return _json_error("count and top_k_claims must be whole numbers")
    if not 1 <= count <= 1000:
        return _json_error("count must be between 1 and 1000")
    if not 1 <= top_k_claims <= 20:
        return _json_error("top_k_claims must be between 1 and 20")
    if backend not in run_job.BACKENDS:
        return _json_error(f"unknown backend {backend!r}")
    if mode not in ("coordination", "claims"):
        return _json_error(f"unknown mode {mode!r}")
    if mode == "claims":
        if claim_model not in run_job.CLAIMS_MODELS:
            return _json_error(f"unknown model {claim_model!r}")
        if claim_prompt not in run_job.CLAIMS_PROMPTS:
            return _json_error(f"unknown prompt {claim_prompt!r}")

    try:
        if mode == "claims":
            # merge only applies to the claims pipeline; the coordination
            # pipeline has no claim-merging stage
            job_ids = run_job.submit_claims_pipeline(
                hashtags, count, top_k_claims=top_k_claims,
                backend=backend, accounts=accounts,
                model=claim_model, prompt=claim_prompt, merge=bool(merge),
            )
        else:
            job_ids = run_job.submit_pipeline(
                hashtags, count, network_types,
                accounts=accounts, top_k_claims=top_k_claims,
            )
    except run_job.JobError as e:
        return jsonify({"error": str(e)}), 502

    return jsonify({**job_ids, "mode": mode})

@app.route("/api/jobs/<job_id>/status")
def job_status(job_id):
    try:
        status = run_job.job_status(job_id)
    except run_job.JobError as e:
        return jsonify({"error": str(e)}), 502
    return jsonify({"job_id": job_id, "status": status})

@app.route("/api/jobs/<job_id>/log")
def job_log(job_id):
    """Tail of the job's slurm output, polled by the loading screen."""
    try:
        log = run_job.job_log(job_id, lines=int(request.args.get("lines", 40)))
    except run_job.JobError as e:
        return jsonify({"error": str(e)}), 502
    return jsonify({"job_id": job_id, "log": log})


@app.route("/api/jobs/<job_id>/claims")
def job_claims(job_id):
    """Ranked claims for a finished claims-mode job.

    top_n bounds what the overview shows; the full count is returned alongside
    so the page can say "20 of 137".
    """
    try:
        top_n = max(1, min(200, int(request.args.get("top_n", 20))))
    except (TypeError, ValueError):
        return _json_error("top_n must be a whole number")
    try:
        return jsonify(run_job.fetch_claims_result(job_id, top_n=top_n))
    except run_job.JobError as e:
        return _json_error(str(e), 502)


@app.route("/api/jobs/<job_id>/retry", methods=["POST"])
def retry_run(job_id):
    """Resubmit a run with pacing on, after 403s throttled the scrape."""
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(run_job.retry_claims_pipeline(
            job_id, force=bool(payload.get("force"))))
    except run_job.JobError as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/jobs/<job_id>/remerge", methods=["POST"])
def remerge(job_id):
    """Re-merge a finished run for a subset of accounts (merging only)."""
    payload = request.get_json(silent=True) or {}
    accounts = payload.get("accounts")
    if not isinstance(accounts, list) or not accounts:
        return _json_error("accounts must be a non-empty list")
    try:
        accounts = _clean_names(accounts, "@", "accounts")
    except ValueError as e:
        return _json_error(str(e))
    if not accounts:
        return _json_error("accounts must be a non-empty list")
    try:
        return jsonify(run_job.submit_remerge(job_id, accounts))
    except run_job.JobError as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/jobs/<job_id>/progress")
def job_progress(job_id):
    """Combined state + phase progress for a chained download/analysis pair.

    Takes the analysis id as a query arg because the two jobs are only
    meaningful together: the analysis job is PENDING behind its dependency for
    the whole download, so neither job's own state describes the pipeline.
    """
    analysis_id = request.args.get("analysis_id", "").strip()
    if not analysis_id:
        return _json_error("analysis_id is required")
    requested = request.args.get("count", type=int)
    try:
        return jsonify(run_job.pipeline_progress(job_id, analysis_id, requested))
    except run_job.JobError as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/backends")
def backends():
    """Which claim-extraction backends the UI may offer."""
    return jsonify({"default": run_job.DEFAULT_BACKEND,
                    "backends": list(run_job.BACKENDS),
                    "models": run_job.CLAIMS_MODELS,
                    "prompts": list(run_job.CLAIMS_PROMPTS),
                    "default_model": run_job.CLAIMS_MODEL,
                    "default_prompt": run_job.CLAIMS_PROMPT})


@app.route("/api/jobs/<job_id>/result")
def job_result(job_id):
    """ Calls this only after /status returns COMPLETED for job_id."""
    try:
        result = run_job.fetch_result(job_id)
    except run_job.JobError as e:
        return jsonify({"error": str(e)}), 502
    return jsonify(result)

if __name__=="__main__":
    # Never debug on FEP: the login node is shared, 127.0.0.1 is reachable by
    # every user on it, and the Werkzeug debugger PIN can be derived from
    # world-readable host data (/etc/machine-id, MAC, username) - i.e. other
    # users could run code as you. Opt in for local UI work only.
    debug = os.environ.get("CIB_DEBUG") == "1"
    if debug and "grid.pub.ro" in socket.getfqdn():
        sys.exit("[CIB] refusing CIB_DEBUG=1 on a shared FEP node")
    app.run(debug=debug, host="127.0.0.1", port=8756)
