"""Integration checks for the claims pipeline and the Flask app.

Run offline: CIB_MOCK_RESULTS=1 python3 test_app.py
Nothing here needs a GPU, a model download, or a live SLURM connection.
"""
import json, os, subprocess, sys

os.environ.setdefault("CIB_MOCK_RESULTS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
sys.path.insert(0, os.path.join(HERE, "system"))

fails = []
def check(name, fn):
    try:
        fn()
        print(f"  ok    {name}")
    except Exception as e:            # noqa: BLE001 - a report, not a crash
        fails.append((name, e))
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")


def t_analyze_help():
    """--help must work: a NameError in the constants block only shows here."""
    r = subprocess.run([sys.executable, os.path.join(HERE, "scripts", "analyze_claims.py"),
                        "--help"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-400:]
    for flag in ("--merge_judge", "--no_merge_judge", "--merge_recall", "--prompt"):
        assert flag in r.stdout, f"{flag} missing from --help"


def t_prompts():
    import analyze_claims as AC
    assert set(AC.PROMPTS) == {"baseline", "strict", "fewshot", "structured",
                               "factual", "proposition", "extractive"}, sorted(AC.PROMPTS)
    for name, body in AC.PROMPTS.items():
        assert "{transcript}" in body, f"{name} has no transcript placeholder"


def t_deixis():
    import analyze_claims as AC
    drop = ["El este un denuntator.", "Speakerul este contabil.",
            "Speaker-ul a militat pentru Trump.", "Vorbitorul a obtinut documente.",
            "Aceasta a fost o greseala."]
    keep = ["Nicusor Dan a declarat ca aparatul de zbor era rusesc.",
            "Speakerphone-urile sunt scumpe.", "Guvernul Bolojan a fost demis."]
    for c in drop:
        assert AC.DEIXIS_RE.match(c), f"should drop: {c}"
    for c in keep:
        assert not AC.DEIXIS_RE.match(c), f"should keep: {c}"


def t_invented_numbers():
    import analyze_claims as AC
    tr = "Avem 6.300.000 de contribuabili si 16,5 milioane de beneficiari."
    assert not AC.has_invented_number("6.300.000 de romani contribuie.", tr)
    assert not AC.has_invented_number("Sunt 6,300,000 de contribuabili.", tr)
    assert AC.has_invented_number("Sunt 9.900.000 de contribuabili.", tr)


def t_filter_claims():
    import analyze_claims as AC
    per_video = [{"video_id": "v1", "user": "a",
                  "claims": ["El a spus asta.", "Guvernul a alocat 500 de lei.",
                             "Guvernul a alocat 900 de lei.", "Speakerul e contabil."]}]
    records = [{"video_id": "v1", "transcription": "Guvernul a alocat 500 de lei."}]
    out = AC.filter_claims(per_video, records)
    assert out[0]["claims"] == ["Guvernul a alocat 500 de lei."], out[0]["claims"]


def t_components():
    import analyze_claims as AC
    assert AC._components(5, [(0, 1), (1, 2), (3, 4)]) == [0, 0, 0, 1, 1]
    assert AC._components(3, []) == [0, 1, 2]


def t_merge_defaults():
    """The measured-best settings must be what the app actually ships."""
    import analyze_claims as AC
    ns = AC.build_parser().parse_args(["--input", "x"]) if hasattr(AC, "build_parser") \
        else None
    if ns is None:
        r = subprocess.run([sys.executable, os.path.join(HERE, "scripts", "analyze_claims.py"),
                            "--help"], capture_output=True, text=True, timeout=120)
        assert "0.60 measured best" in r.stdout, "merge_recall default not 0.60"
        return
    assert ns.merge_judge is True and abs(ns.merge_recall - 0.60) < 1e-9


def t_run_job_config():
    import run_job as RJ
    assert RJ.DEFAULT_BACKEND == "gpu"
    gpu = RJ.BACKENDS["gpu"]
    assert gpu["partition"] == "dgxh100" and gpu["gres"] == "gpu:1"
    assert gpu["wrapper"] == "run_claims_gpu.sh", gpu["wrapper"]
    assert RJ.CLAIMS_MODEL in RJ.CLAIMS_MODELS
    assert RJ.CLAIMS_PROMPT in RJ.CLAIMS_PROMPTS
    assert len(RJ.CLAIMS_PROMPTS) == 7


def t_pacing():
    """Unpaced by default; randomised pacing only when asked for.

    Unpaced scraping measured 25 min for 200 videos against ~85 paced, with
    zero 403s, so pacing is a retry remedy rather than a default cost.
    """
    import run_job as RJ

    def parse(a):
        flat = " ".join(a)
        return (int(flat.split("--sleep")[1].split()[0]),
                int(flat.split("--request_delay")[1].split()[0]))

    assert parse(RJ._pacing_args()) == (0, 0), RJ._pacing_args()
    for _ in range(40):
        sleep, delay = parse(RJ._pacing_args(True))
        assert sleep in (3, 4, 5), sleep
        assert 3 <= delay <= 7, delay


def t_403_detection_ignores_video_ids():
    """A bare 403 also appears inside TikTok ids, so only [download-fail] counts."""
    import run_job as RJ
    log = ("[downloaded] 7000000000000403000.mp4 (1.0 MB)\n"
           "[download-fail] 764529219: HTTPStatusError 403 Forbidden\n"
           "[download-fail] 763266189: Client error '403 Forbidden' for url\n"
           "[download-fail] 728970915: TimeoutError\n")
    assert len(RJ.FORBIDDEN_RE.findall(log)) == 2, RJ.FORBIDDEN_RE.findall(log)
    assert RJ.FORBIDDEN_RE.findall("[downloaded] 403403403.mp4\n") == []


def t_retry_uses_pacing():
    """A retry resubmits the same run with pacing on, and only when 403s occurred."""
    import json as _json, pathlib, tempfile
    import run_job as RJ
    calls = []
    prev_mock, RJ.MOCK_RESULTS_TESTING = RJ.MOCK_RESULTS_TESTING, False
    prev_run, RJ._run = RJ._run, lambda a: (calls.append(a), "88888")[1]
    prev_results = RJ.RESULTS_DIR
    try:
        RJ.RESULTS_DIR = pathlib.Path(tempfile.mkdtemp())
        run = RJ.RESULTS_DIR / "runs" / "abc"
        run.mkdir(parents=True)
        (run / "job.json").write_text(_json.dumps({
            "download_job_id": "1", "analysis_job_id": "2", "mode": "claims",
            "hashtags": ["x"], "count": 5,
            "model": "google/gemma-4-12B-it", "prompt": "structured",
            "merge": True, "paced": False, "backend": "gpu", "accounts": "all",
            "top_k_claims": 5}), encoding="utf-8")

        RJ.download_forbidden_count = lambda j: 0
        assert RJ.retry_claims_pipeline("1")["skipped"] is True, "no 403s -> no retry"

        RJ.download_forbidden_count = lambda j: 7
        calls.clear()
        out = RJ.retry_claims_pipeline("1")
        assert out["forbidden"] == 7 and out["paced"] is True, out
        dl = [c for c in calls if any("download.py" in str(x) for x in c)][0]
        flat = " ".join(dl)
        assert int(flat.split("--sleep")[1].split()[0]) in (3, 4, 5), flat
    finally:
        RJ.MOCK_RESULTS_TESTING = prev_mock
        RJ._run = prev_run
        RJ.RESULTS_DIR = prev_results


def t_wrappers_use_shared_image():
    import re
    d = os.path.join(HERE, "scripts")
    for w in ("run2.sh", "run_gpu.sh", "run_claims_gpu.sh", "run2_gpu.sh"):
        p = os.path.join(d, w)
        if not os.path.exists(p):
            continue
        body = open(p, encoding="utf-8").read()
        assert "/export/projects/nlp/containers/nlp_pytok.sif" in body, w
        # only the claims/download GPU wrappers may bind the GPU
        if w in ("run_claims_gpu.sh", "run2_gpu.sh"):
            assert "--nv" in body, f"{w} must pass --nv"
        else:
            assert "--nv" not in body, f"{w} must NOT pass --nv"


def t_flask_routes():
    import app as A
    c = A.app.test_client()
    assert c.get("/").status_code == 200
    b = c.get("/api/backends")
    assert b.status_code == 200
    data = b.get_json()
    assert "claims_models" in data or "models" in data, list(data)
    # empty hashtag list must be rejected, not queued as an empty scrape
    bad = c.post("/api/jobs/submit", json={"hashtags": [], "count": 5})
    assert bad.status_code == 400, f"empty hashtags -> {bad.status_code}"

    # A successful submit in BOTH modes. Only the 400 path was covered before,
    # which is how a kwarg meant for the claims pipeline reached the
    # coordination one and 500'd on the first real click.
    ok = c.post("/api/jobs/submit", json={
        "hashtags": ["dronagalati"], "count": 5, "mode": "claims",
        "model": "google/gemma-4-12B-it", "prompt": "structured", "merge": True})
    assert ok.status_code == 200, f"claims submit -> {ok.status_code}: {ok.get_data(as_text=True)[:200]}"
    for m in (True, False):
        r = c.post("/api/jobs/submit", json={
            "hashtags": ["x"], "count": 5, "mode": "claims", "merge": m})
        assert r.status_code == 200, f"claims merge={m} -> {r.status_code}"
    r = c.post("/api/jobs/submit", json={
        "hashtags": ["x"], "count": 5, "mode": "coordination",
        "network_types": ["temporal"]})
    assert r.status_code == 200, f"coordination submit -> {r.status_code}: {r.get_data(as_text=True)[:200]}"


def t_submit_kwargs_match_signatures():
    """Every kwarg app.py passes must exist on the function it calls."""
    import ast, inspect, run_job as RJ
    tree = ast.parse(open(os.path.join(HERE, "app.py"), encoding="utf-8").read())
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        name = node.func.attr
        fn = getattr(RJ, name, None)
        if fn is None or not callable(fn) or not name.startswith("submit"):
            continue
        params = inspect.signature(fn).parameters
        for kw in node.keywords:
            assert kw.arg in params, f"app.py passes {kw.arg!r} to {name}(), which has no such parameter"


def t_mock_claims():
    import run_job as RJ
    res = RJ._mock_claims_result(top_n=20)
    assert res["claims"], "mock returned no claims"
    top = res["claims"][0]
    for k in ("claim", "frequency", "accounts"):
        assert k in top, f"{k} missing from mock claim"
    freqs = [c["frequency"] for c in res["claims"]]
    assert freqs == sorted(freqs, reverse=True), "claims not ordered by frequency"


def t_submitted_scripts_are_absolute():
    """SLURM runs the wrapper from the submitting CWD, so a bare script name
    resolves against wherever Flask happens to be running and the job dies with
    'can't open file'. Mock mode never catches it."""
    import re
    body = open(os.path.join(HERE, "system", "run_job.py"), encoding="utf-8").read()
    # a .py string literal is fine inside SCRIPTS_DIR / "..."; bare is not
    bare = [m.group(1) for m in re.finditer(r'(?<!SCRIPTS_DIR / )"(\w+\.py)"', body)]
    assert not bare, f"passed as a bare name: {sorted(set(bare))}"


def t_progress_parsers():
    """Progress is parsed from log markers the scripts already print."""
    import run_job as RJ
    dl = ("[collect] #d: 200 videos enumerated\n"
          "[downloaded] a.mp4 (1 MB)\n[have-file] b.mp4 already downloaded, reusing.\n")
    assert RJ._download_progress(dl, 200) == ("downloading", 2, 200)
    dl2 = dl + "[loading] Initializing whisper (large-v3) on cuda...\n[transcribing] #d a.mp4\n"
    assert RJ._download_progress(dl2, 200)[0] == "transcribing"
    # no log yet: fall back to the requested count so the bar has a scale
    assert RJ._download_progress("", 50) == ("downloading", 0, 50)

    an = "[claims] 7/94 someone (100 chars)\n"
    assert RJ._analysis_progress(an) == ("extracting", 7, 94)
    an2 = an + "[merge] 400 candidate pairs at cosine >= 0.6; judging with x\n  judged 100/400 -> 8 merged\n"
    assert RJ._analysis_progress(an2) == ("merging", 100, 400)
    an3 = an2 + "[merge] judge accepted 19 of 400 pairs\n"
    assert RJ._analysis_progress(an3) == ("merging", 400, 400)


def t_model_in_main_form_prompt_in_popup():
    """Model is a top-level control; only the prompt stays behind Advanced."""
    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    pop = html.split('id="advanced-popover"', 1)[1]
    assert 'id="claim-model"' in html.split('id="advanced-popover"', 1)[0], \
        "model select must be in the main form"
    assert 'id="claim-prompt"' in pop, "prompt select must stay in the popover"
    assert 'id="claim-model"' not in pop, "model select must not also be in the popover"
    assert 'id="backend-select"' not in html, "backend picker should be gone"


def t_funnel_reported():
    """A run over 5 videos that analyses 2 must be able to explain why."""
    import run_job as RJ
    f = RJ._mock_claims_result(top_n=20).get("funnel")
    assert f, "claims result must carry a funnel"
    for k in ("scraped", "no_usable_speech", "analysed", "with_claims"):
        assert k in f, f"funnel missing {k}"
    assert f["scraped"] >= f["analysed"] >= f["with_claims"], f
    src = open(os.path.join(HERE, "scripts", "analyze_claims.py"), encoding="utf-8").read()
    assert '"funnel"' in src, "analyze_claims must write the funnel"
    js = open(os.path.join(HERE, "static", "js", "app.js"), encoding="utf-8").read()
    assert "no usable speech" in js, "UI must surface the funnel"


def t_top_three_in_page_rest_in_modal():
    """The page shows only the top few; the rest live in a scrollable modal."""
    js = open(os.path.join(HERE, "static", "js", "app.js"), encoding="utf-8").read()
    assert "const TOP_CLAIMS = 100;" in js, "still fetch up to 100 claims"
    assert "const TOP_IN_PAGE = 3;" in js, "page should show 3"
    assert "claims.slice(0, TOP_IN_PAGE)" in js, "page list must be truncated"
    assert "openClaimsModal" in js and "closeClaimsModal" in js

    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    assert 'id="show-all-claims"' in html and 'id="claims-modal"' in html
    assert 'aria-modal="true"' in html, "modal needs aria-modal"

    css = open(os.path.join(HERE, "static", "css", "style.css"), encoding="utf-8").read()
    block = css.split(".modal__list{", 1)[1].split("}", 1)[0]
    assert "overflow-y:auto" in block, "modal list must scroll"
    # the API must not clamp below what the UI asks for
    api = open(os.path.join(HERE, "app.py"), encoding="utf-8").read()
    assert "min(200" in api, "top_n clamp must allow at least 100"


def t_merge_toggle():
    """Merging can be turned off from Advanced settings, and defaults on."""
    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    pop = html.split('id="advanced-popover"', 1)[1]
    assert 'id="claim-merge"' in pop, "merge checkbox must live in the popover"
    box = pop.split('id="claim-merge"', 1)[1].split(">", 1)[0]
    assert "checked" in box, "merge must default to on"

    js = open(os.path.join(HERE, "static", "js", "app.js"), encoding="utf-8").read()
    assert "merge: claimMerge" in js, "UI must send the merge flag"

    import inspect, run_job as RJ
    sig = inspect.signature(RJ.submit_claims_pipeline)
    assert sig.parameters["merge"].default is True, "backend default must be merge=on"

    src = open(os.path.join(HERE, "scripts", "analyze_claims.py"), encoding="utf-8").read()
    assert '"--no_merge"' in src, "analyze_claims needs a --no_merge flag"
    api = open(os.path.join(HERE, "app.py"), encoding="utf-8").read()
    assert 'payload.get("merge", True)' in api, "API must default merge on"


def t_complete_linkage_blocks_chaining():
    """A-B and B-C accepted, A-C not: components chain, complete linkage must not.

    This is the failure that put 153 claims from 44 accounts into one cluster
    labelled "Drona s-a prabusit" on a real single-hashtag run.
    """
    import numpy as np
    import analyze_claims as AC
    # numpy: _complete_linkage indexes sim[i, j] the way the real run does
    sim = np.array([[1.0, 0.7, 0.5], [0.7, 1.0, 0.7], [0.5, 0.7, 1.0]])
    chain = [(0, 1), (1, 2)]
    assert len(set(AC._components(3, chain))) == 1, "components should chain"
    assert len(set(AC._complete_linkage(3, chain, sim))) == 2, \
        "complete linkage must not chain A-B-C"
    triangle = [(0, 1), (1, 2), (0, 2)]
    assert len(set(AC._complete_linkage(3, triangle, sim))) == 1, \
        "a fully accepted triangle must merge"


def t_label_is_medoid_not_shortest():
    """The shortest variant is an unsafe label; it once turned nine claims
    saying 'two injured' into a cluster labelled 'people were killed'."""
    src = open(os.path.join(HERE, "scripts", "analyze_claims.py"), encoding="utf-8").read()
    assert "def label_for" in src, "labels must go through the medoid helper"
    assert "min(variants, key=len)," not in src.split("def label_for")[0], \
        "shortest-variant labelling must be gone from merge_claims"


def t_legacy_args_object_still_works():
    """analyze.py builds its own minimal args object and calls into
    analyze_claims directly. Every option added for the claims CLI must keep
    that caller working - adding --prompt broke coordination mode in
    production with AttributeError: 'A' object has no attribute 'prompt'."""
    import analyze_claims as AC

    class A:            # exactly the attributes analyze.py sets
        pass
    a = A()
    a.max_chars = 4000
    a.top_k_claims = 5
    a.max_new_tokens = 600
    a.embed_model = "BAAI/bge-m3"
    a.device = "cpu"
    a.sim_threshold = 0.75

    records = [{"video_id": "v1", "user": "u1",
                "transcription": "Guvernul a alocat 500 de lei pentru acest program."}]
    calls = []

    def runner(prompt, max_new_tokens):
        calls.append(prompt)
        return '["Guvernul a alocat 500 de lei pentru acest program."]'

    per_video = AC.extract_claims(records, runner, a)
    assert calls, "extract_claims never called the model"
    assert per_video[0]["claims"], "no claims parsed"

    # merge_claims must also survive the minimal object; with one claim it
    # short-circuits before needing an embedder
    merged = AC.merge_claims(per_video, a)
    assert merged and merged[0]["frequency"] == 1, merged


def t_account_sidebar_contrast_and_layout():
    """The panel is a light card on a dark board, so it must set its own ink.

    Without an explicit colour the chips inherit the board's light text and
    render invisible against the card.
    """
    css = open(os.path.join(HERE, "static", "css", "style.css"), encoding="utf-8").read()
    panel = css[css.index(".accounts-filter{"):css.index('/* ---- "show all claims"')]
    assert "color:var(--ink)" in panel, "account panel must set an explicit text colour"
    assert "background:var(--paper)" in panel
    listblock = panel[panel.index(".accounts-filter__list{"):]
    assert "flex-direction:column" in listblock, "one account per row"
    assert "grid-template-columns:minmax(0,1fr) auto" in css, "claims left, accounts right"
    # a fixed second column would reserve empty space before any claims exist
    assert "232px" not in css.split(".claims-overview__body{")[1].split("}")[0], \
        "the sidebar column must collapse while hidden"
    js = open(os.path.join(HERE, "static", "js", "app.js"), encoding="utf-8").read()
    assert "accountsFilter.hidden = true" in js, \
        "the sidebar must be hidden again when a new run starts"

    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    body = html[html.index("claims-overview__body"):]
    body = body[:body.index("</section>")]
    assert body.index("accounts-filter") > body.index("claims-overview-list"), \
        "the sidebar must come after the claims list in source order"


def t_account_filter():
    """An alphabetical account list, including accounts with zero claims."""
    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    assert 'id="accounts-filter-list"' in html, "account list container missing"
    js = open(os.path.join(HERE, "static", "js", "app.js"), encoding="utf-8").read()
    assert "renderAccountsFilter" in js and "applyAccountFilter" in js
    assert 'localeCompare(b, "ro"' in js, "list must be sorted alphabetically"
    assert "data.per_account" in js, "list must come from per_account"

    # per_account is the right source: it keys every analysed account, even
    # one whose videos produced no claims
    import analyze_claims as AC
    from collections import defaultdict
    per_video = [{"video_id": "v1", "user": "zeta", "claims": ["c"]},
                 {"video_id": "v2", "user": "alpha", "claims": []}]
    per_account = defaultdict(list)
    for v in per_video:
        if v["user"]:
            per_account[v["user"]].extend(v["claims"])
    assert set(per_account) == {"zeta", "alpha"}, dict(per_account)
    assert per_account["alpha"] == [], "zero-claim account must still be listed"
    assert sorted(per_account, key=lambda x: x.lower())[0] == "alpha"


def t_remerge_selection():
    """Re-merging a subset re-runs only the merge, never the extraction."""
    js = open(os.path.join(HERE, "static", "js", "app.js"), encoding="utf-8").read()
    assert "remergeSelection" in js and "/remerge" in js
    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    assert 'id="accounts-remerge"' in html

    src = open(os.path.join(HERE, "scripts", "analyze_claims.py"), encoding="utf-8").read()
    assert '"--remerge"' in src, "analyze_claims needs a --remerge mode"

    import run_job as RJ
    calls = []
    prev, RJ.MOCK_RESULTS_TESTING = RJ.MOCK_RESULTS_TESTING, False
    prev_run, RJ._run = RJ._run, lambda a: (calls.append(a), "77777")[1]
    prev_files = dict(RJ._claims_files)
    try:
        import tempfile, json as _json, pathlib
        d = pathlib.Path(tempfile.mkdtemp())
        (d / "claims.json").write_text(_json.dumps({"per_video": []}), encoding="utf-8")
        RJ._claims_files["123"] = d / "claims.json"
        RJ.submit_remerge("123", ["alpha", "beta"])
        cmd = calls[-1]
        assert "--remerge" in cmd, cmd
        assert "--accounts" in cmd and "alpha,beta" in cmd, cmd
        # extraction must NOT be re-run
        assert "--prompt" not in cmd, "re-merge must not re-extract"
        assert "--input" not in cmd, "re-merge must not re-read the transcripts"
    finally:
        RJ.MOCK_RESULTS_TESTING = prev
        RJ._run = prev_run
        RJ._claims_files.clear(); RJ._claims_files.update(prev_files)


def t_remerge_endpoint_validates():
    import app as A
    c = A.app.test_client()
    assert c.post("/api/jobs/1/remerge", json={}).status_code == 400
    assert c.post("/api/jobs/1/remerge", json={"accounts": []}).status_code == 400
    assert c.post("/api/jobs/1/remerge", json={"accounts": ["a"]}).status_code == 200


def t_proposition_available_not_default_and_warned():
    """proposition is selectable but must not be the default, and selecting it
    must warn about merge cost: 2.8x the claims means ~8x the candidate pairs,
    which can exceed the 6 h job limit."""
    import run_job as RJ
    import analyze_claims as AC
    assert "proposition" in AC.PROMPTS and "proposition" in RJ.CLAIMS_PROMPTS
    assert RJ.CLAIMS_PROMPT != "proposition", "must not be the default"
    assert AC.DEFAULT_PROMPT != "proposition", "must not be the CLI default"

    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    assert 'value="proposition"' in html, "must be selectable"
    assert 'selected' not in html.split('value="proposition"')[1].split(">")[0]
    assert 'id="prompt-warn"' in html

    js = open(os.path.join(HERE, "static", "js", "app.js"), encoding="utf-8").read()
    assert "SLOW_MERGE_PROMPTS" in js and "proposition:" in js
    warned = js.split("SLOW_MERGE_PROMPTS = {", 1)[1].split("};", 1)[0]
    assert "structured" not in warned.split("proposition:")[0], \
        "only proposition should carry the warning"


def t_static_assets_are_cache_busted():
    """An edited stylesheet must not keep being served from browser cache."""
    import app as A
    c = A.app.test_client()
    html = c.get("/").get_data(as_text=True)
    for asset in ("css/style.css", "js/app.js"):
        assert f"{asset}?v=" in html, f"{asset} is not cache-busted"
    # the version must actually track file mtime
    v1 = A._asset_version()
    css = os.path.join(HERE, "static", "css", "style.css")
    old = os.path.getmtime(css)
    # push it past the NEWEST asset, not just past itself: the version is the
    # max mtime, so bumping an older file by a few seconds changes nothing
    os.utime(css, (os.path.getatime(css), int(v1) + 10))
    try:
        assert A._asset_version() != v1, "version must change when an asset changes"
    finally:
        os.utime(css, (os.path.getatime(css), old))


def t_account_sidebar_hidden_until_claims():
    """The sidebar must be absent AND reserve no space before claims exist."""
    html = open(os.path.join(HERE, "templates", "index.html"), encoding="utf-8").read()
    tag = html.split('id="accounts-filter"', 1)[1].split(">", 1)[0]
    assert "hidden" in tag, "sidebar must start hidden"
    css = open(os.path.join(HERE, "static", "css", "style.css"), encoding="utf-8").read()
    assert ".accounts-filter[hidden]{ display:none; }" in css, \
        "a .accounts-filter display rule would otherwise override [hidden]"
    body = css.split(".claims-overview__body{", 1)[1].split("}", 1)[0]
    assert "auto" in body and "232px" not in body, \
        "the sidebar column must collapse to zero while hidden"


def t_names_cannot_inject_arguments():
    """Hashtags/accounts become sbatch argv and directory names: no flags,
    paths or globs may get through, but real Romanian names must."""
    import app as A
    c = A.app.test_client()
    def code(**kw):
        body = {"hashtags": ["dronagalati"], "count": 5, "mode": "claims", **kw}
        return c.post("/api/jobs/submit", json=body).status_code
    assert code(hashtags=["#dunăreasecată", "Galați"]) == 200
    assert code(accounts=["@some.outlet.ro", "another_account"]) == 200
    for bad in ("x --out_dir /tmp/evil", "../../etc", "*", "-h", ".hidden"):
        assert code(hashtags=[bad]) == 400, bad
    assert code(accounts=["ok", "a --model evil/x"]) == 400
    r = c.post("/api/jobs/1/remerge", json={"accounts": ["--x"]})
    assert r.status_code == 400


def t_errors_are_json_not_html():
    """Any API failure must be readable in the UI, not an HTML 500 page."""
    import app as A
    # app.py does `from system import run_job`, which is a DIFFERENT module
    # object from `import run_job` - patch the one the app actually calls
    RJ = A.run_job
    c = A.app.test_client()
    prev = RJ.submit_claims_pipeline
    RJ.submit_claims_pipeline = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        r = c.post("/api/jobs/submit", json={"hashtags": ["x"], "count": 5, "mode": "claims"})
        assert r.status_code == 500, r.status_code
        assert r.is_json, "API errors must be JSON so the UI can show them"
        assert "boom" in r.get_json()["error"], r.get_json()
    finally:
        RJ.submit_claims_pipeline = prev


def t_slurm_timeout_becomes_joberror():
    """A slow SLURM controller must not surface as an opaque 500."""
    import subprocess, run_job as RJ
    prev = subprocess.run
    subprocess.run = lambda *a, **k: (_ for _ in ()).throw(
        subprocess.TimeoutExpired(cmd="sbatch", timeout=120))
    try:
        try:
            # "sh" so the binary resolves everywhere; the timeout is what is tested
            RJ._run(["sh", "-c", "true"])
            assert False, "should have raised"
        except RJ.JobError as e:
            assert "busy" in str(e), str(e)
    finally:
        subprocess.run = prev


def t_slurm_binaries_resolved_by_path():
    """sbatch must be found even with a stripped PATH, and say why if absent."""
    import os, run_job as RJ
    assert RJ._slurm_bin("sh") in ("/bin/sh", "/usr/bin/sh"), RJ._slurm_bin("sh")
    prev = os.environ.get("PATH", "")
    os.environ["PATH"] = ""          # simulate a stripped environment
    try:
        # still found via the known SLURM directories, if present at all
        try:
            got = RJ._slurm_bin("sh")
            assert got.startswith("/"), got
        except RJ.JobError as e:
            msg = str(e)
            for hint in ("login node", "Apptainer", "CIB_MOCK_RESULTS=1"):
                assert hint in msg, f"error should mention {hint}: {msg}"
    finally:
        os.environ["PATH"] = prev


print("integration checks")
for name, fn in list(globals().items()):
    if name.startswith("t_"):
        check(name[2:], fn)
print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
sys.exit(1 if fails else 0)
