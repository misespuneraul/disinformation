#!/usr/bin/env python3
"""False-information analysis: which accounts push which verifiable claims.

Reads the <hashtag>_transcriptions.json files produced by download.py and, for
the transcripts in them:

  1. an LLM extracts the top-k factual, VERIFIABLE claims per video
     (an opinion is not a claim; "Dunarea a scazut cu doua treimi" is);
  2. every claim is mapped to the account that posted the video;
  3. for a selection of accounts (or all), similar claims are merged with
     multilingual embeddings and ranked by how many DISTINCT accounts assert
     them - a claim repeated across many accounts is the coordination signal.

Output is one JSON whose "claims" key already matches what the front end
renders (app.js renderClaims): [{"claim": ..., "frequency": ..., "accounts": [...]}]

Everything heavy (torch / transformers / sentence-transformers) is imported
lazily so --help and --dry_run work anywhere.

Usage:
    python analyze_claims.py --input dunareasecata_transcriptions.json
    python analyze_claims.py --input a.json,b.json --accounts all --top_k_claims 5
    python analyze_claims.py --input a.json --accounts some.account,another_account --dry_run
"""

import argparse
import glob
import json
import os
import re

# transformers eagerly imports TensorFlow when it is installed; on this machine
# TF has a protobuf mismatch that kills the import. Only the PyTorch path is
# needed - same guard the evaluate_*.py scripts use.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
from collections import defaultdict
from pathlib import Path

# Romanian prompt: the transcripts are Romanian, and asking in-language keeps
# the model from drifting into English paraphrases of the claims.
# The "extractive" prompt. Chosen over three alternatives on a 3 models x 4
# prompts x 94 transcripts matrix: with gemma-3-12b it scored 0.98 grounding
# and returned nothing on only 9 of 94 transcripts, the best cell measured.
# Demanding the model reuse the transcript's own wording is what suppresses
# invented claims - the free-form prompt scored 0.66-0.84 grounding instead.
EXTRACTIVE_PROMPT = """Din transcrierea de mai jos, copiază cel mult {k} propoziții care conțin
afirmații factuale verificabile.

REGULĂ ESENȚIALĂ: fiecare afirmație trebuie să folosească aproape aceleași cuvinte
ca textul original. Nu reformula, nu explica, nu adăuga informații din afara textului.
Dacă nicio propoziție nu conține o afirmație verificabilă, întoarce listă goală.

Răspunde DOAR cu JSON: {{"claims": [...]}}

Transcriere:
\"\"\"{transcript}\"\"\""""


# The "factual" variant adds an explicit inclusion test and a list of the
# failure cases seen in real output. It rejects far more whole transcripts
# (51/94 vs 9/94) at the cost of losing some genuine claims, so it is offered
# but not the default.
FACTUAL_PROMPT = """Din transcrierea de mai jos, copiaza propozitiile care contin AFIRMATII FACTUALE VERIFICABILE.

Copiaza cuvintele din text. Nu reformula, nu explica, nu adauga informatii din afara textului.

O propozitie se pastreaza DOAR daca contine cel putin unul dintre aceste elemente concrete:
- o cifra, o suma, o data sau o durata;
- o institutie sau o persoana numita, impreuna cu o actiune a ei;
- un eveniment petrecut, care poate fi confirmat din alte surse;
- o declaratie atribuita explicit cuiva.

NU copia formule de legatura, generalitati, opinii, insulte, indemnuri,
instructiuni catre privitor sau fragmente fara inteles de sine statator.

Copiaza cel mult {k} propozitii. Daca nicio propozitie nu trece testul de mai
sus, intoarce lista goala.

Raspunde DOAR cu JSON: {{"claims": [...]}}

Transcriere:
\"\"\"{transcript}\"\"\""""

# All six benchmarked prompts, so the UI can offer any of them. The four
# extra texts are identical to the benchmark runs; only the transcript
# placeholder is renamed from {t} to {transcript}. They are emitted as
# repr() literals because the prompts contain triple quotes themselves.
PROMPTS = {
    "baseline": 'Ești un analist de dezinformare. Mai jos este transcrierea unui videoclip TikTok.\n\nExtrage cel mult {k} AFIRMAȚII FACTUALE VERIFICABILE din text.\nReguli:\n- o afirmație verificabilă poate fi confirmată sau infirmată cu date, documente sau măsurători;\n- NU include opinii, întrebări, îndemnuri sau exprimări vagi;\n- fiecare afirmație trebuie să fie o propoziție scurtă, de sine stătătoare, în română;\n- dacă textul nu conține nicio afirmație verificabilă, întoarce o listă goală.\n\nRăspunde DOAR cu JSON valid, fără alt text, folosind EXACT cheia "claims"\nși ghilimele drepte ("), nu ghilimele românești:\n{{"claims": ["afirmație 1", "afirmație 2"]}}\n\nTranscriere:\n"""{transcript}"""',
    "strict": 'Ești un fact-checker. Citește transcrierea și extrage AFIRMAȚIILE care pot fi verificate\nindependent (cifre, date, evenimente, declarații atribuite unei persoane, acțiuni ale unei instituții).\n\nINTERZIS:\n- opinii, predicții, îndemnuri, întrebări;\n- definiții sau generalități ("X este un râu", "malurile sunt maluri");\n- afirmații care nu apar în text;\n- a inventa ceva doar ca să completezi lista.\n\nEste PERFECT ACCEPTABIL să întorci o listă goală. Majoritatea clipurilor scurte\nnu conțin nicio afirmație verificabilă. Extrage cel mult {k}, dar preferă mai puține.\n\nRăspunde DOAR cu JSON: {{"claims": [...]}}\n\nTranscriere:\n"""{transcript}"""',
    "fewshot": 'Extrage afirmațiile factuale verificabile din transcrierea unui videoclip.\n\nExemplu de transcriere:\n"Dunărea a ajuns la cel mai mic debit din ultimii 50 de ani. Cred că e o rușine ce fac autoritățile."\nRăspuns corect:\n{{"claims": ["Dunărea a ajuns la cel mai mic debit din ultimii 50 de ani"]}}\n("Cred că e o rușine" este opinie, deci nu se include.)\n\nExemplu de transcriere:\n"Uite ce frumos e aici, ce zi superbă!"\nRăspuns corect:\n{{"claims": []}}\n\nAcum extrage cel mult {k} afirmații din transcrierea următoare. Răspunde DOAR cu JSON.\n\nTranscriere:\n"""{transcript}"""',
    "structured": 'You are a factual claim extraction system.\n\nYour task is to extract ALL factual claims from the transcript below that are potentially verifiable using external evidence.\n\nA factual claim is a statement that asserts something about the real world and that could, in principle, be verified as TRUE, FALSE, or PARTIALLY TRUE using reliable external sources.\n\nEXTRACT a claim if it:\n- asserts that something happened or did not happen;\n- asserts that a person, organization, government, company, product, event, place, law, study, etc. has a particular property or characteristic;\n- contains a numerical, statistical, financial, historical, scientific, geographic, legal, or biographical assertion;\n- makes a claim about a date, time, location, quantity, percentage, ranking, comparison, or causal relationship;\n- describes an action, decision, announcement, policy, event, or documented occurrence;\n- makes a claim about what a source, study, report, institution, or person said or did, if this can be externally verified.\n\nDO NOT EXTRACT:\n- opinions or subjective judgments ("X is terrible", "I think X is the best");\n- personal preferences;\n- rhetorical questions;\n- questions that do not themselves assert a fact;\n- predictions or speculation about the future;\n- hypothetical or conditional statements ("if X happens...");\n- vague statements that cannot reasonably be verified;\n- purely conversational filler;\n- instructions, requests, or commands;\n- emotional statements;\n- claims that are purely about the speaker\'s intentions, beliefs, or feelings, unless the fact that they hold that belief is itself explicitly stated and externally relevant.\n\nIMPORTANT:\n1. Extract claims independently. If one sentence contains multiple independently verifiable factual assertions, split it into separate claims.\n2. Preserve the meaning of the original statement. Do not add information that is not present in the transcript.\n3. Do not fact-check the claims. Your task is ONLY to identify and extract them.\n4. Do not rewrite a claim in a way that changes its meaning.\n5. Remove unnecessary filler words, but keep enough context to make the claim understandable.\n6. A claim does NOT need to be true to be extracted. Extract claims regardless of whether they appear correct or incorrect.\n7. Distinguish between factual claims and opinions. When in doubt, prefer extraction if the statement contains a concrete, externally verifiable assertion.\n8. Claims about what someone said should be extracted only when the statement attributes a specific, verifiable statement or action to that person/source.\n9. Do not merge unrelated claims merely because they occur in the same sentence.\n10. Do not infer unstated claims.\n11. The transcript is in Romanian. Write every "claim" and "quote" in ROMANIAN, the language of the transcript. Do not translate.\n\nFor every extracted claim, return:\n\n- "claim": the normalized factual claim, written as a standalone sentence.\n- "quote": the exact relevant passage from the transcript that supports the claim.\n- "speaker": the speaker who made the claim, if identifiable.\n- "verifiability": one of:\n    - "direct" - can be directly checked against an authoritative source or clear evidence;\n    - "indirect" - can be verified, but requires combining or interpreting multiple sources.\n- "claim_type": one of:\n    - "event", "person", "organization", "number", "date", "location", "historical",\n      "scientific", "legal", "economic", "political", "technology", "causal",\n      "comparison", "other"\n\nReturn ONLY valid JSON.\nDo not include markdown, explanations, comments, or text outside the JSON.\n\nOutput format:\n\n{{\n  "claims": [\n    {{\n      "claim": "A standalone factual claim.",\n      "quote": "Exact quote from the transcript.",\n      "speaker": "Speaker name",\n      "verifiability": "direct",\n      "claim_type": "historical"\n    }}\n  ]\n}}\n\nIf there are no factual claims, return:\n\n{{\n  "claims": []\n}}\n\nTRANSCRIPT:\n<<<\n{transcript}\n>>>',
    "factual": FACTUAL_PROMPT,
    "proposition": 'Descompune textul de mai jos in propozitii simple si de sine statatoare\n("propositions"). Fiecare trebuie sa respecte urmatoarele criterii:\n\n1. Exprima un singur fapt: fiecare propozitie enunta un singur fapt sau o\n   singura afirmatie specifica.\n2. Este inteleasa fara context: propozitia trebuie sa se sustina singura, adica\n   sa poata fi inteleasa fara informatii suplimentare.\n3. Foloseste nume complete, nu pronume: evita pronumele si referintele\n   ambigue; foloseste numele intreg al entitatilor.\n4. Include datele/calificativele relevante: daca este cazul, include datele,\n   orele si calificativele necesare pentru ca faptul sa fie precis.\n5. Contine o singura relatie subiect-predicat: un singur subiect si actiunea\n   sau atributul corespunzator, fara conjunctii sau propozitii multiple.\n\nExemplu:\nText: "In 1969, Neil Armstrong a devenit prima persoana care a pasit pe Luna,\nin cadrul misiunii Apollo 11."\nRaspuns: {{"claims": ["Neil Armstrong a fost astronaut.", "Neil Armstrong a pasit pe Luna in 1969.", "Neil Armstrong a fost prima persoana care a pasit pe Luna.", "Neil Armstrong a pasit pe Luna in cadrul misiunii Apollo 11.", "Misiunea Apollo 11 a avut loc in 1969."]}}\n\nIntoarce cel mult {k} propozitii, in romana.\nRaspunde DOAR cu JSON: {{"claims": [...]}}\n\nText:\n"""{transcript}"""',
    "extractive": EXTRACTIVE_PROMPT,
}
# gemma-4 + factual, chosen on the post-filter metrics rather than grounding:
# same zero invented figures as extractive, but denser (2.5 vs 2.0 checkable
# atoms per claim) and more self-contained (17.8 vs 12.7 words).
DEFAULT_PROMPT = "factual"


def load_records(patterns):
    """Every record from the given JSON files, tagged with its source file."""
    records = []
    expanded = []
    for pattern in patterns:
        # a directory means "every transcript file in it", which is what the app
        # passes: one run directory holding one JSON per scraped hashtag
        if os.path.isdir(pattern):
            expanded.extend(sorted(glob.glob(os.path.join(pattern, "*_transcriptions.json"))))
        else:
            expanded.extend(sorted(glob.glob(pattern)))
    for pattern in expanded:
        for path in [pattern]:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for rec in data:
                rec["_source"] = Path(path).name
                records.append(rec)
    return records


def usable(rec, min_chars):
    """Only records with a real transcript can carry claims."""
    t = rec.get("transcription")
    if not t or str(t).startswith("[Error"):
        return False
    return len(str(t).strip()) >= min_chars


def select_accounts(records, accounts):
    """`accounts` is "all" or a comma-separated subselection."""
    if not accounts or accounts.strip().lower() == "all":
        return records
    wanted = {a.strip().lstrip("@").lower() for a in accounts.split(",") if a.strip()}
    return [r for r in records if str(r.get("user") or "").lower() in wanted]


# Instruct models answer in the language of the transcript and cheerfully
# rename the JSON key: RoGemma3-4B returns {„revendicări”: [...]} with Romanian
# quotation marks, which is not valid JSON. Normalise before parsing.
SMART_QUOTES = str.maketrans({
    "\u201e": '"', "\u201d": '"', "\u201c": '"',
    "\u00ab": '"', "\u00bb": '"', "\u2019": "'", "\u2018": "'",
})


def _claims_from_obj(obj):
    """The claim list, whatever the model decided to call the key."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("claims", "afirmatii", "afirma\u021bii", "revendicari"):
            if isinstance(obj.get(key), list):
                return obj[key]
        for value in obj.values():        # key was translated to something else
            if isinstance(value, list):
                return value
    return None


THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
# A complete quoted string, i.e. one whose closing quote is followed by a comma,
# a closing bracket or the end of what we received.
QUOTED_ITEM_RE = re.compile(r'"((?:[^"\\]|\\.)*)"\s*(?=,|\]|$)', re.S)


# When the array holds objects rather than strings, only the "claim" field is
# a claim. Grabbing every quoted string would also collect "quote", "speaker"
# and "verifiability" values - which is exactly what happened before this.
CLAIM_FIELD_RE = re.compile(r'"claims?"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)


def _salvage_array(text):
    """Items from a JSON array the model started but never closed.

    Most parse failures are this: the reply opens correctly with
    {"claims": [ ... and runs into the token limit mid-array, so json.loads
    fails on an otherwise perfectly good list. Reading from the first "[" also
    keeps the outer key out of the results.
    """
    start = text.find("[")
    if start == -1:
        return []
    body = text[start + 1:]
    # objects with a "claim" field: take only that field
    fields = [m.strip() for m in CLAIM_FIELD_RE.findall(body) if m.strip()]
    if fields:
        return fields
    return [m.strip() for m in QUOTED_ITEM_RE.findall(body) if m.strip()]


def _claim_text(item):
    """One claim as text, whether the model returned a string or an object.

    A richer prompt can ask for {"claim": ..., "quote": ..., "claim_type": ...}
    per claim; the pipeline downstream only needs the claim itself, and
    stringifying the whole dict would poison the embedding merge.
    """
    if isinstance(item, dict):
        for key in ("claim", "text", "afirmatie", "afirmație"):
            if isinstance(item.get(key), str) and item[key].strip():
                return item[key].strip()
        return ""
    return str(item).strip().strip('",').strip()


def parse_claims(text, k):
    """Pull the claim list out of whatever the model actually returned.

    Instruct models wrap JSON in prose or ```json fences, rename the key, use
    typographic quotes and leave trailing commas, so a bare json.loads on the
    whole reply is not worth attempting first.
    """
    if not text:
        return []
    # Reasoning models wrap their scratchpad in <think>...</think>; an unclosed
    # block means the whole reply is scratchpad and carries no answer.
    text = THINK_RE.sub("", text)
    if "<think>" in text.lower():
        return []
    text = text.translate(SMART_QUOTES)

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)

    candidates = (re.findall(r"\{.*\}|\[.*\]", text, re.S)      # greedy: whole object
                  + re.findall(r"\{.*?\}|\[.*?\]", text, re.S))  # then innermost
    for candidate in candidates:
        cleaned = re.sub(r",\s*([\]}])", r"\1", candidate)        # trailing commas
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        claims = _claims_from_obj(obj)
        if claims:
            out = [t for t in (_claim_text(c) for c in claims) if t]
            if out:
                return out[:k]

    # The JSON was malformed - most often truncated. Recover what did arrive.
    salvaged = _salvage_array(text)
    if salvaged:
        return salvaged[:k]

    # Last resort: an explicitly marked list - a bullet, a number or a quoted
    # string. Bare prose is REJECTED on purpose: a reasoning model's commentary
    # is prose, and accepting it produced confident nonsense ("Okay, let's
    # tackle this. The user wants me to extract...") that looked like claims.
    # An empty result is the honest answer when the model ignored the format.
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        marked = re.match(r'^\s*(?:[-*\u2022]|\d+[.)])\s+(.*)$', line)
        quoted = re.match(r'^\s*"(.+)"\s*,?\s*$', stripped)
        if marked:
            claim = marked.group(1).strip().strip(',').strip('"').strip()
        elif quoted:
            claim = quoted.group(1).strip()
        else:
            continue
        if len(claim) < 15 or claim.endswith(("[", "{", ":")) or '":' in claim:
            continue
        out.append(claim)
    return out[:k]


# Three ways to run the extractor, chosen with --backend:
#
#   cpu   transformers on CPU. Works with no extra setup, but RoGemma3-4B
#         measured 1.40 tok/s on 16 haswell cores - roughly 2 min per video.
#   gguf  llama.cpp with a Q4_K_M quantisation. Several times faster on the
#         same CPU, which is what makes k=200 practical without a GPU.
#   gpu   transformers on CUDA. Fastest, and lets a bigger model be used.
BACKEND_DEFAULT_MODEL = {
    "cpu": "OpenLLM-Ro/RoGemma3-4B-Instruct",
    "gguf": "mradermacher/RoGemma2-9b-Instruct-GGUF",
    # Best extractor measured: 0.98 grounding, 9/94 empty, 2% tautologies.
    # Already in the FEP shared cache, so no gated download is triggered.
    "gpu": "google/gemma-3-12b-it",
}
# Qwen3-4B was the first choice here and was fast, but it is a REASONING model:
# it emits chain-of-thought that is not JSON, in English, and the claims came
# out as its own reasoning. Prefer a plain instruct model, Romanian-tuned to
# match the transcripts. Override with --model / --gguf_file.
GGUF_DEFAULT_FILE = "RoGemma2-9b-Instruct.Q4_K_M.gguf"


def load_llm(args, device=None):
    """A callable (prompt, max_new_tokens) -> str for the selected backend.

    Two call styles are supported on purpose: load_llm(args) returns
    (runner, model_name), while the older load_llm(model_name, device) used by
    analyze.py returns just the runner. Keeping both means analyze.py needs no
    change.
    """
    if isinstance(args, str):
        import argparse as _ap
        legacy = _ap.Namespace(
            backend="gpu" if device == "cuda" else "cpu", model=args,
            gguf_file=GGUF_DEFAULT_FILE, n_ctx=8192, n_threads=0,
            repetition_penalty=1.1, no_repeat_ngram_size=0, json_grammar=False)
        return _load_transformers(args, legacy)
    model_name = args.model or BACKEND_DEFAULT_MODEL[args.backend]
    if args.backend == "gguf":
        return _load_llama_cpp(model_name, args), model_name
    return _load_transformers(model_name, args), model_name


def _load_transformers(model_name, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # legacy callers pass args.device instead of args.backend
    device = ("cuda" if _arg(args, "backend",
              "gpu" if _arg(args, "device", "cpu") == "cuda" else "cpu")
              == "gpu" else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        # bfloat16 everywhere, not float16 on CUDA: Gemma-family models were
        # trained in bf16 and overflow to NaN in fp16, which shows up as the
        # model generating an EMPTY string rather than as an error. A100s
        # support bf16 natively, so there is nothing to gain from fp16 here.
        dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()

    def run(prompt, max_new_tokens):
        enc = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, return_tensors="pt",
        )
        # transformers 4 returns a tensor here, transformers 5 a BatchEncoding.
        # Accept both so the same code runs before and after an image rebuild.
        ids = (enc if torch.is_tensor(enc) else enc["input_ids"]).to(model.device)
        gen = dict(max_new_tokens=max_new_tokens, do_sample=False,
                   repetition_penalty=args.repetition_penalty)
        if args.no_repeat_ngram_size:
            gen["no_repeat_ngram_size"] = args.no_repeat_ngram_size
        with torch.no_grad():
            out = model.generate(ids, **gen)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    return run


def _load_llama_cpp(repo_id, args):
    """llama.cpp over a GGUF pulled from the hub into HF_HOME."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    path = hf_hub_download(repo_id=repo_id, filename=args.gguf_file)
    llm = Llama(model_path=path, n_ctx=args.n_ctx,
                n_threads=args.n_threads, verbose=False)

    # Qwen3 and friends reason by default; "/no_think" is their documented
    # opt-out. Harmless to omit for models that do not know it, so only append
    # it where it means something.
    no_think = "/no_think" if "qwen3" in repo_id.lower() else ""

    def run(prompt, max_new_tokens):
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt + no_think}],
            max_tokens=max_new_tokens, temperature=0.0,
            repeat_penalty=args.repetition_penalty,
            # llama.cpp can constrain decoding to well-formed JSON with its
            # built-in grammar, which makes a truncated or renamed object far
            # less likely. Free here; the transformers backends would need
            # lm-format-enforcer, which is not in the image.
            **({"response_format": {"type": "json_object"}} if args.json_grammar else {}),
        )
        return out["choices"][0]["message"]["content"]

    return run


def _arg(args, name, default):
    """Read an option that a caller may not supply.

    analyze.py (the coordination pipeline) builds its own minimal args object
    and calls extract_claims/merge_claims directly. Every option added for the
    claims CLI would otherwise break that caller with an AttributeError, which
    is exactly what happened when --prompt was added. Defaults here reproduce
    the behaviour that caller had before the option existed.
    """
    return getattr(args, name, default)


def extract_claims(records, run_llm, args):
    """video -> claims, keeping the account each claim came from."""
    per_video = []
    for i, rec in enumerate(records, 1):
        transcript = str(rec["transcription"]).strip()[:args.max_chars]
        prompt = PROMPTS[_arg(args, "prompt", DEFAULT_PROMPT)].format(k=args.top_k_claims, transcript=transcript)
        print(f"[claims] {i}/{len(records)} {rec.get('user')} "
              f"({len(transcript)} chars)", flush=True)
        try:
            raw = run_llm(prompt, args.max_new_tokens)
            claims = parse_claims(raw, args.top_k_claims)
        except Exception as e:  # noqa: BLE001 - one bad video must not stop the run
            print(f"[error] {rec.get('video_id')}: {e}")
            claims = []
        if not claims:
            print("  (no verifiable claim found)")
        for c in claims:
            print(f"  - {c[:110]}")
        per_video.append({
            "video_id": rec.get("video_id"),
            "user": rec.get("user"),
            "url": rec.get("url"),
            "scraped_hashtag": rec.get("scraped_hashtag"),
            "creation_date": rec.get("creation_date"),
            "claims": claims,
        })
    return per_video


# A second LLM decides whether each extracted claim is actually a verifiable
# factual assertion. This is the one failure grounding cannot catch: "Există
# romi" and "A doua întrebare este următoarea" both score 1.00 grounding
# because they ARE in the transcript - they simply are not claims. Using a
# different model from the extractor avoids a model waving through its own
# output.
JUDGE_PROMPT = """Ești un fact-checker. Mai jos este o propoziție extrasă dintr-un videoclip.

Decide dacă este o AFIRMAȚIE FACTUALĂ VERIFICABILĂ, adică ceva ce poate fi
confirmat sau infirmat cu date, cifre, documente sau surse publice.

NU este verificabilă dacă:
- este o opinie, o părere sau o judecată de valoare;
- este o întrebare, un îndemn sau o formulă de umplutură;
- este o banalitate sau o generalitate fără conținut concret;
- este prea vagă ca să poată fi verificată de cineva din exterior.

Propoziție: "{claim}"

Răspunde DOAR cu un singur cuvânt: DA sau NU."""

VERDICT_RE = re.compile(r"\b(DA|NU|YES|NO)\b", re.I)


def parse_verdict(text):
    """True/False/None from the judge's reply; None means it did not answer."""
    m = VERDICT_RE.search(text or "")
    if not m:
        return None
    return m.group(1).upper() in ("DA", "YES")


def judge_claims(per_video, args):
    """Drop claims a second LLM does not consider verifiable assertions."""
    print(f"[judge] loading {args.judge_model} (backend={args.judge_backend})...",
          flush=True)
    judge_args = argparse.Namespace(**vars(args))
    judge_args.backend = args.judge_backend
    judge_args.model = args.judge_model
    run_judge, name = load_llm(judge_args)
    print(f"[judge] {name} ready", flush=True)

    kept_total = dropped_total = unknown = 0
    for v in per_video:
        kept, verdicts = [], []
        for c in v["claims"]:
            try:
                raw = run_judge(JUDGE_PROMPT.format(claim=c), args.judge_max_tokens)
                ok = parse_verdict(raw)
            except Exception as e:  # noqa: BLE001 - a judge failure must not lose the run
                print(f"  [judge-error] {e}")
                ok = None
            verdicts.append({True: "DA", False: "NU", None: "?"}[ok])
            # An unparseable verdict keeps the claim: the judge is a filter,
            # not an oracle, and silence should not delete evidence.
            if ok is False:
                dropped_total += 1
                print(f"  [drop] {c[:88]}")
            else:
                unknown += ok is None
                kept.append(c)
                kept_total += 1
        v["verdicts"] = verdicts
        v["claims"] = kept
    print(f"[judge] kept {kept_total} (of which {unknown} unparsed verdicts), "
          f"dropped {dropped_total}", flush=True)
    return per_video


# Two deterministic drops, applied before merging. Both remove claims that
# cannot be checked by a reader, and neither guesses at what the model meant.
#
#   deictic  - the claim opens with a bare pronoun ("El este un denuntator"),
#              so its subject stayed behind in the transcript. Resolving the
#              pronoun to the nearest proper noun was tried and rejected: it
#              was right about 5 times in 7, and a wrong anchor attributes a
#              claim to the wrong person, which is worse than losing it.
#              "Speakerul/vorbitorul a ..." is the same defect in another
#              form - the structured prompt puts the word "speaker" in the
#              schema and the model adopts it as the subject - so it is
#              dropped by the same rule. The two are complementary: cells
#              that produce "Speakerul" claims produce almost no pronoun
#              ones, and vice versa.
#   invented - the claim contains a figure that does not appear in the source.
#              Unlike a rephrasing, a fabricated number is an unambiguous
#              error, and numbers are exactly what a fact-checker would chase.
DEIXIS_RE = re.compile(
    r"^\s*(el|ea|ei|ele|dânsul|dânsa|dansul|dansa|acesta|aceasta|aceștia|"
    r"acestea|acestia|ăsta|asta|ăștia|astia|"
    r"speaker(?:ul|-ul)?|vorbitor(?:ul)?|autor(?:ul)?|narator(?:ul)?)\b", re.I)
NUMBER_RE = re.compile(r"\d[\d.,]*")


def _figures(text):
    """Numbers in a string, normalised so 5.700 and 5,700 compare equal."""
    return {re.sub(r"[.,]", "", n) for n in NUMBER_RE.findall(text or "")
            if len(re.sub(r"[.,]", "", n)) >= 2}


def has_invented_number(claim, transcript):
    """True if the claim cites a figure the transcript never mentions."""
    return bool(_figures(claim) - _figures(transcript))


def filter_claims(per_video, records, keep_deictic=False, keep_invented=False):
    """Drop unanchored claims and claims citing figures absent from the source."""
    src = {r.get("video_id"): str(r.get("transcription") or "") for r in records}
    n_deictic = n_invented = 0
    for v in per_video:
        transcript = src.get(v["video_id"], "")
        kept = []
        for c in v["claims"]:
            if not keep_deictic and DEIXIS_RE.match(c):
                n_deictic += 1
                print(f"  [drop-deictic]  {c[:78]}")
                continue
            if not keep_invented and has_invented_number(c, transcript):
                n_invented += 1
                print(f"  [drop-invented] {c[:78]}")
                continue
            kept.append(c)
        v["claims"] = kept
    if n_deictic or n_invented:
        print(f"[filter] dropped {n_deictic} deictic, {n_invented} with invented "
              f"figures", flush=True)
    return per_video


def merge_claims(per_video, args):
    """Cluster near-duplicate claims and rank clusters by distinct accounts.

    Frequency counts ACCOUNTS, not repetitions: the same account repeating a
    claim across its own videos is not coordination, several accounts saying
    the same thing is.
    """
    flat = [(v["user"], v["video_id"], c)
            for v in per_video for c in v["claims"]]
    if not flat:
        return []

    texts = [c for _, _, c in flat]
    emb = None
    if not _arg(args, "merge", True):
        # Merging off: group only claims whose text is byte-identical. Nothing
        # semantic happens, so two accounts phrasing the same fact differently
        # stay separate and frequency undercounts - which is the honest
        # reading when the user has asked for no merging.
        exact = {}
        labels = [exact.setdefault(t, len(exact)) for t in texts]
    else:
        labels, emb = _cluster(texts, args)

    groups = defaultdict(list)
    for (user, vid, claim), label in zip(flat, labels):
        groups[label].append((user, vid, claim))

    index = {}
    for n, (_, _, c) in enumerate(flat):
        index.setdefault(c, n)

    def label_for(variants):
        """The medoid: the variant closest to the cluster's centre.

        The shortest variant was tried first and is actively unsafe. On a real
        run it labelled a nine-claim cluster - every member saying two people
        were INJURED - with the one short outlier claiming they were KILLED,
        because brevity correlates with dropped qualifiers rather than with
        being representative. The medoid is the claim most others agree with.
        """
        if emb is None or len(variants) == 1:
            return min(variants, key=len)
        idx = [index[v] for v in variants if v in index]
        if len(idx) < 2:
            return min(variants, key=len)
        sub = emb[idx]
        centroid = sub.mean(axis=0)
        centroid = centroid / ((centroid @ centroid) ** 0.5 or 1.0)
        return flat[idx[int((sub @ centroid).argmax())]][2]

    merged = []
    for members in groups.values():
        variants = [c for _, _, c in members]
        accounts = sorted({u for u, _, _ in members if u})
        merged.append({
            "claim": label_for(variants),
            "frequency": len(accounts),
            "accounts": accounts,
            "video_ids": sorted({v for _, v, _ in members if v}),
            "n_mentions": len(members),
            "variants": sorted(set(variants)),
        })

    merged.sort(key=lambda c: (-c["frequency"], -c["n_mentions"], c["claim"]))
    return merged


# Asked of the merge judge for one candidate pair. The negative instruction is
# the load-bearing part: cosine's failure mode is topical, not random - it pairs
# two claims about Bolojan, or two claims that merely quote a sum of money - so
# the judge is told in as many words that a shared subject is not enough.
MERGE_JUDGE_PROMPT = """Mai jos sunt doua afirmatii extrase din videoclipuri TikTok diferite.

Raspunde DA doar daca cele doua exprima ACEEASI afirmatie factuala: aceeasi
entitate, aceeasi actiune, acelasi sens, chiar daca sunt formulate diferit.

Raspunde NU daca sunt doar legate tematic: vorbesc despre aceeasi persoana sau
acelasi eveniment dar spun lucruri diferite, sau una e opinie despre fapta
celeilalte, sau contin cifre ori sume diferite.

Raspunde cu un singur cuvant: DA sau NU.

A: {a}
B: {b}"""


def _embed(texts, args):
    """Unit-normalised embeddings for the claim texts."""
    from sentence_transformers import SentenceTransformer

    print(f"[merge] embedding {len(texts)} claims with {args.embed_model}...",
          flush=True)
    # legacy callers pass args.device instead of args.backend
    device = ("cuda" if _arg(args, "backend",
              "gpu" if _arg(args, "device", "cpu") == "cuda" else "cpu")
              == "gpu" else "cpu")
    embedder = SentenceTransformer(args.embed_model, device=device)
    return embedder.encode(texts, normalize_embeddings=True,
                           show_progress_bar=False)


def _complete_linkage(n, edges, sim):
    """Cluster accepted pairs, merging two clusters only if EVERY cross pair
    was accepted.

    Connected components were tried first and fail badly at real density. On a
    single-hashtag run (361 claims, 8109 candidate pairs, 635 accepted) they
    chained A-B-C through generic claims into one cluster of 153 claims
    spanning 44 of 75 accounts, labelled "Drona s-a prabusit" - the topic, not
    a claim. B can be plausibly close to both A and C without A and C being the
    same assertion, and requiring the full bipartite set of accepted edges
    rejects exactly that.

    Measured on that run: 49 multi-account clusters with a largest of 8, versus
    16 and 153 for components.
    """
    ok = {(min(i, j), max(i, j)) for i, j in edges}
    members = [[i] for i in range(n)]
    home = list(range(n))
    # merge the most similar pairs first, so a cluster forms around its
    # tightest core rather than around whichever edge happened to come first
    for i, j in sorted(edges, key=lambda p: -sim[p[0], p[1]]):
        a, b = home[i], home[j]
        if a == b:
            continue
        A, B = members[a], members[b]
        if all((min(x, y), max(x, y)) in ok for x in A for y in B):
            members[a] = A + B
            for y in B:
                home[y] = a
            members[b] = []
    labels, nxt = [0] * n, {}
    for c in members:
        if not c:
            continue
        lab = len(nxt)
        nxt[lab] = True
        for i in c:
            labels[i] = lab
    return labels


def _components(n, edges):
    """Connected components over accepted pairs, as a label per claim.

    Kept for the no-judge path and for comparison; see _complete_linkage for
    why it is not used when the judge is on.
    """
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    roots, labels = {}, []
    for i in range(n):
        labels.append(roots.setdefault(find(i), len(roots)))
    return labels


def _cluster(texts, args):
    """Group near-duplicate claims; identity if only one claim.

    Two strategies. Plain cosine (--merge_judge off) agglomerates at
    sim_threshold. It is fast but imprecise: measured against hand labels on
    this corpus it ran near 1-in-4, because cosine cannot tell "same claim"
    from "same topic" - it happily pairs a drone strike with an opinion about
    the drone strike, or 300.000 de euro with 3.000 de lei.

    Judge-gated (the default) uses cosine for recall only, at the looser
    merge_recall, then asks an LLM about each surviving pair and keeps the
    connected components of the accepted ones. Measured against hand labels
    (results/merge_labels.csv): F1 0.80 at merge_recall 0.60, against 0.50 for
    the best cosine-only threshold.

    merge_recall is not simply a recall knob, and lowering it makes things
    worse. Real duplicates are rare - about 2 among 302 candidate pairs at
    cosine 0.50, a base rate near 0.7% - so a judge with a realistic 95%
    specificity still returns ~15 false positives and precision collapses to
    0.11. Raising the floor to 0.60 shrinks the pool to 33 pairs, lifts the
    base rate, and precision goes to 0.67 with recall intact.

    Lexical anchors were tried first as the cheap alternative and both failed:
    a shared proper noun is topical (every claim mentioning Bolojan matched
    every other) and small shared figures collide by accident ("bloc de 10
    etaje" / "in ultimii 10 ani"). Mutual NLI entailment was also tried and
    was too strict, accepting 1 pair of 229.
    """
    if len(texts) == 1:
        return [0], None
    emb = _embed(texts, args)

    if not _arg(args, "merge_judge", False):
        from sklearn.cluster import AgglomerativeClustering

        # cosine distance = 1 - cosine similarity on normalized vectors
        clustering = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average",
            distance_threshold=1 - args.sim_threshold,
        )
        return clustering.fit_predict(emb), emb

    sim = emb @ emb.T
    cand = [(i, j) for i in range(len(texts)) for j in range(i + 1, len(texts))
            if sim[i, j] >= _arg(args, "merge_recall", 0.60)]
    print(f"[merge] {len(cand)} candidate pairs at cosine >= {args.merge_recall}"
          f"; judging with {_arg(args, 'judge_model', None)}", flush=True)
    if not cand:
        return list(range(len(texts))), emb

    judge_args = argparse.Namespace(**vars(args))
    judge_args.backend = args.judge_backend
    judge_args.model = args.judge_model
    run_judge, name = load_llm(judge_args)
    print(f"[merge] judge {name} ready", flush=True)

    edges = []
    for n, (i, j) in enumerate(cand, 1):
        try:
            raw = run_judge(MERGE_JUDGE_PROMPT.format(a=texts[i], b=texts[j]),
                            args.judge_max_tokens)
            ok = parse_verdict(raw)
        except Exception as e:  # noqa: BLE001 - never lose a run to the judge
            print(f"  [merge-judge-error] {e}")
            ok = None
        # Unlike the claim judge, silence here means "do not merge": merging is
        # the destructive direction, since a wrong merge invents coordination
        # between two accounts that never said the same thing.
        if ok is True:
            edges.append((i, j))
            print(f"  [merge] cos={sim[i, j]:.2f}\n     {texts[i][:76]}\n"
                  f"     {texts[j][:76]}")
        if n % 100 == 0:
            print(f"  judged {n}/{len(cand)} -> {len(edges)} merged", flush=True)
    print(f"[merge] judge accepted {len(edges)} of {len(cand)} pairs", flush=True)
    return _complete_linkage(len(texts), edges, sim), emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remerge", default=None,
                    help="path to a previous claims.json: re-merge its claims "
                         "for --accounts without re-extracting")
    ap.add_argument("--input", default=None,
                    help="comma-separated JSON files or globs from download.py")
    ap.add_argument("--out", default="claims_analysis.json")
    ap.add_argument("--accounts", default="all",
                    help='"all" or a comma-separated subselection of users')
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, choices=list(PROMPTS),
                    help="extraction prompt; extractive scored the best "
                         "grounding of every prompt benchmarked")
    ap.add_argument("--top_k_claims", type=int, default=5,
                    help="max claims the LLM extracts per video")
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gguf", "gpu"],
                    help="cpu = transformers on CPU (~2 min/video); "
                         "gguf = quantised llama.cpp, several times faster; "
                         "gpu = transformers on CUDA")
    ap.add_argument("--model", default=None,
                    help="override the backend's default instruct LLM")
    ap.add_argument("--gguf_file", default=GGUF_DEFAULT_FILE,
                    help="quantisation file inside the --model GGUF repo")
    ap.add_argument("--n_ctx", type=int, default=8192, help="llama.cpp context")
    ap.add_argument("--json_grammar", action="store_true",
                    help="gguf backend only: constrain decoding to valid JSON")
    ap.add_argument("--n_threads", type=int, default=0,
                    help="llama.cpp threads (0 = let it decide)")
    ap.add_argument("--embed_model", default="BAAI/bge-m3",
                    help="sentence-transformers model used to merge claims")
    ap.add_argument("--merge", dest="merge", action="store_true", default=True,
                    help="cluster near-duplicate claims (default)")
    ap.add_argument("--no_merge", dest="merge", action="store_false",
                    help="skip semantic merging; group only identical claims")
    ap.add_argument("--merge_judge", dest="merge_judge",
                    action="store_true", default=True,
                    help="ask the judge LLM about each candidate merge pair "
                         "(default; cosine alone is about 1-in-4 precise)")
    ap.add_argument("--no_merge_judge", dest="merge_judge", action="store_false",
                    help="merge on cosine alone, no LLM in the loop")
    ap.add_argument("--merge_recall", type=float, default=0.60,
                    help="cosine floor for pairs the merge judge is shown. Not "
                         "just a recall knob: too low and the judge drowns in "
                         "negatives (see _cluster). 0.60 measured best, F1 0.80")
    ap.add_argument("--sim_threshold", type=float, default=0.75,
                    help="cosine similarity above which two claims are merged")
    ap.add_argument("--max_chars", type=int, default=12000,
                    help="transcript characters fed to the LLM; 4000 truncated "
                         "the longest transcripts by more than half")
    ap.add_argument("--max_new_tokens", type=int, default=600,
                    help="300 truncated ~9%% of replies mid-array, losing every "
                         "claim in them; 600 leaves room")
    ap.add_argument("--repetition_penalty", type=float, default=1.1,
                    help="one model spent its budget repeating a claim verbatim")
    ap.add_argument("--no_repeat_ngram_size", type=int, default=0,
                    help="0 = off; a small value also stops verbatim loops")
    ap.add_argument("--min_transcript_chars", type=int, default=40,
                    help="skip transcripts too short to carry a claim")
    ap.add_argument("--keep_deictic", action="store_true",
                    help="keep claims that open with a bare pronoun; they are "
                         "dropped by default as unverifiable")
    ap.add_argument("--keep_invented", action="store_true",
                    help="keep claims citing figures absent from the transcript; "
                         "they are dropped by default as fabricated")
    ap.add_argument("--judge", action="store_true",
                    help="have a second LLM drop claims that are not verifiable "
                         "factual assertions")
    ap.add_argument("--judge_model", default=None,
                    help="the judging LLM; defaults to --model. A different "
                         "model is only worth it for the non-factual filter, "
                         "where grading your own output is a weak control")
    ap.add_argument("--judge_backend", default=None,
                    choices=["cpu", "gguf", "gpu"],
                    help="defaults to the extraction backend")
    ap.add_argument("--judge_max_tokens", type=int, default=8,
                    help="the judge only has to say DA or NU")
    ap.add_argument("--dry_run", action="store_true",
                    help="report what would be analysed, load no model")
    args = ap.parse_args()
    if args.judge_backend is None:
        args.judge_backend = args.backend
    # Default the judge to the extraction model. Pinning a different one loads a
    # second set of weights for a DA/NU answer, and the merge judge was measured
    # with the extraction model, not with an older one.
    if not args.remerge and not args.input:
        ap.error("--input is required unless --remerge is given")
    if args.judge_model is None:
        args.judge_model = args.model or BACKEND_DEFAULT_MODEL[args.backend]

    if args.remerge:
        # Re-merge an existing result for a subset of accounts, without
        # re-extracting. Extraction is by far the expensive stage and its
        # output does not depend on which accounts are selected, so a
        # selection change only has to redo embedding, judging and clustering.
        prev = json.loads(Path(args.remerge).read_text(encoding="utf-8"))
        per_video = prev.get("per_video", [])
        n_scraped = (prev.get("funnel") or {}).get("scraped", len(per_video))
        kept = select_accounts(per_video, args.accounts)
        print(f"[remerge] {len(per_video)} videos -> {len(kept)} after account "
              f"selection ({len({v.get('user') for v in kept})} accounts)", flush=True)
        merged = merge_claims(kept, args)
        per_account = defaultdict(list)
        for v in kept:
            if v.get("user"):
                per_account[v["user"]].extend(v.get("claims") or [])
        out = {
            "claims": merged, "per_video": kept, "per_account": dict(per_account),
            "n_videos": len(kept), "n_accounts": len(per_account),
            "funnel": {
                "scraped": n_scraped,
                "no_usable_speech": max(0, n_scraped - len(per_video)),
                "analysed": len(kept),
                "with_claims": sum(1 for v in kept if v.get("claims")),
                "accounts_analysed": len(per_account),
                "accounts_with_claims": len([u for u, c in per_account.items() if c]),
            },
            "params": {**(prev.get("params") or {}), "remerged": True,
                       "accounts": args.accounts},
        }
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(f"[remerge] {len(merged)} groups -> {args.out}", flush=True)
        return

    records = load_records([p.strip() for p in args.input.split(",") if p.strip()])
    print(f"[input] {len(records)} records")
    n_scraped = len(records)

    records = select_accounts(records, args.accounts)
    skipped = [r for r in records if not usable(r, args.min_transcript_chars)]
    records = [r for r in records if usable(r, args.min_transcript_chars)]
    print(f"[input] {len(records)} usable transcripts "
          f"({len(skipped)} skipped: missing, errored or too short)")
    print(f"[input] {len({r.get('user') for r in records})} distinct accounts")

    if args.dry_run:
        for r in records:
            print(f"  {r.get('user')}: {len(str(r['transcription']))} chars")
        return
    if not records:
        print("nothing to analyse")
        return

    print(f"[loading] backend={args.backend} ...", flush=True)
    run_llm, model_name = load_llm(args)
    print(f"[loading] {model_name} ready", flush=True)

    per_video = extract_claims(records, run_llm, args)
    per_video = filter_claims(per_video, records,
                              keep_deictic=args.keep_deictic,
                              keep_invented=args.keep_invented)
    if args.judge:
        per_video = judge_claims(per_video, args)
    merged = merge_claims(per_video, args)

    per_account = defaultdict(list)
    for v in per_video:
        if v["user"]:
            per_account[v["user"]].extend(v["claims"])

    result = {
        "claims": merged,
        "per_video": per_video,
        "per_account": dict(per_account),
        "n_videos": len(per_video),
        "n_accounts": len(per_account),
        # The funnel, so a caller can tell "no claims" apart from "nothing to
        # work with". Most TikTok videos in a hashtag have no usable speech at
        # all, and of those that do, many are pure engagement filler ("nu
        # uitati sa dati like") that correctly yields nothing - without these
        # counts the UI shows a small n_videos and looks broken.
        "funnel": {
            "scraped": n_scraped,
            "no_usable_speech": n_scraped - len(records),
            "analysed": len(per_video),
            "with_claims": sum(1 for v in per_video if v.get("claims")),
            "accounts_analysed": len(per_account),
            "accounts_with_claims": len([u for u, c in per_account.items() if c]),
        },
        "params": {
            "backend": args.backend, "model": model_name, "prompt": args.prompt,
            "embed_model": args.embed_model,
            "top_k_claims": args.top_k_claims,
            "accounts": args.accounts,
            # record how the merge was actually done: with the judge on,
            # sim_threshold is unused and merge_recall is the operative knob,
            # so storing only the former mislabels the result.
            "merge": bool(args.merge),
            "merge_judge": bool(args.merge_judge and args.merge),
            "merge_recall": args.merge_recall if args.merge_judge else None,
            "sim_threshold": args.sim_threshold if not args.merge_judge else None,
            "merge_judge_model": args.judge_model if args.merge_judge else None,
            "judged": bool(args.judge),
            "judge_model": args.judge_model if args.judge else None,
        },
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== top claims ({len(merged)}) ===")
    for c in merged[:15]:
        print(f"  x{c['frequency']:<3} {c['claim'][:100]}")
        print(f"        {', '.join(c['accounts'][:6])}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
