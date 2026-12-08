#!/usr/bin/env python3
"""Claim-extraction benchmark: which model and which prompt extract the most
useful verifiable claims from a transcript?

Merged from prompt_bench.py (prompt table, scoring, the preliminary run) and
prompt_matrix_fep.py (the full model x prompt matrix).

Scoring is automatic and deliberately conservative - no human judgement:
  parsed      did the reply yield claims at all, and via which parser path
  grounded    share of a claim's content words that appear in the transcript.
              A fabricated definition ("Pava este un tip de suprafata rutiera")
              scores low; a quoted fact scores high. (Later dropped as the
              headline metric because it rewards copying: see build_summary.py.)
  tautology   "X este X" / claim whose words are almost all repeats of itself
  n_claims    over-production on thin transcripts is a failure, not a win

Subcommands:
  matrix       every model x prompt over all 94 transcripts, appended to
               results/claims/claim_matrix.jsonl. Each model is loaded once and
               reused across prompts; cells already in the file are skipped, so
               the run can be resumed after a crash or a kill.
  preliminary  the first, smaller benchmark (6 transcripts, 4000-char cut,
               300 new tokens), written to one JSON list. Its results are in
               results/claims/preliminary_bench.json.

Usage:
  python3 claim_benchmark.py matrix --models google/gemma-4-12B-it,Qwen/Qwen3.6-27B
  python3 claim_benchmark.py matrix --models google/gemma-4-12B-it --prompts structured
  python3 claim_benchmark.py preliminary --models OpenLLM-Ro/RoGemma3-4B-Instruct \\
      --transcripts sample.json --out prompt_bench_results.json

The proposition prompt follows Chen et al., "Dense X Retrieval" (arXiv:2312.06648),
adapted to the {"claims": [...]} output format and to Romanian.
"""
import argparse, gc, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from analyze_claims import parse_claims

PROMPTS = {
"baseline": """Ești un analist de dezinformare. Mai jos este transcrierea unui videoclip TikTok.

Extrage cel mult {k} AFIRMAȚII FACTUAL VERIFICABILE din text.
Reguli:
- o afirmație verificabilă poate fi confirmată sau infirmată cu date, documente sau măsurători;
- NU include opinii, întrebări, îndemnuri sau exprimări vagi;
- fiecare afirmație trebuie să fie o propoziție scurtă, de sine stătătoare, în română;
- dacă textul nu conține nicio afirmație verificabilă, întoarce o listă goală.

Răspunde DOAR cu JSON valid, fără alt text, folosind EXACT cheia "claims"
și ghilimele drepte ("), nu ghilimele românești:
{{"claims": ["afirmație 1", "afirmație 2"]}}

Transcriere:
\"\"\"{t}\"\"\"""",

"strict": """Ești un fact-checker. Citește transcrierea și extrage AFIRMAȚIILE care pot fi verificate
independent (cifre, date, evenimente, declarații atribuite unei persoane, acțiuni ale unei instituții).

INTERZIS:
- opinii, predicții, îndemnuri, întrebări;
- definiții sau generalități ("X este un râu", "malurile sunt maluri");
- afirmații care nu apar în text;
- a inventa ceva doar ca să completezi lista.

Este PERFECT ACCEPTABIL să întorci o listă goală. Majoritatea clipurilor scurte
nu conțin nicio afirmație verificabilă. Extrage cel mult {k}, dar preferă mai puține.

Răspunde DOAR cu JSON: {{"claims": [...]}}

Transcriere:
\"\"\"{t}\"\"\"""",

"fewshot": """Extrage afirmațiile factuale verificabile din transcrierea unui videoclip.

Exemplu de transcriere:
"Dunărea a ajuns la cel mai mic debit din ultimii 50 de ani. Cred că e o rușine ce fac autoritățile."
Răspuns corect:
{{"claims": ["Dunărea a ajuns la cel mai mic debit din ultimii 50 de ani"]}}
("Cred că e o rușine" este opinie, deci nu se include.)

Exemplu de transcriere:
"Uite ce frumos e aici, ce zi superbă!"
Răspuns corect:
{{"claims": []}}

Acum extrage cel mult {k} afirmații din transcrierea următoare. Răspunde DOAR cu JSON.

Transcriere:
\"\"\"{t}\"\"\"""",

"structured": """You are a factual claim extraction system.

Your task is to extract ALL factual claims from the transcript below that are potentially verifiable using external evidence.

A factual claim is a statement that asserts something about the real world and that could, in principle, be verified as TRUE, FALSE, or PARTIALLY TRUE using reliable external sources.

EXTRACT a claim if it:
- asserts that something happened or did not happen;
- asserts that a person, organization, government, company, product, event, place, law, study, etc. has a particular property or characteristic;
- contains a numerical, statistical, financial, historical, scientific, geographic, legal, or biographical assertion;
- makes a claim about a date, time, location, quantity, percentage, ranking, comparison, or causal relationship;
- describes an action, decision, announcement, policy, event, or documented occurrence;
- makes a claim about what a source, study, report, institution, or person said or did, if this can be externally verified.

DO NOT EXTRACT:
- opinions or subjective judgments ("X is terrible", "I think X is the best");
- personal preferences;
- rhetorical questions;
- questions that do not themselves assert a fact;
- predictions or speculation about the future;
- hypothetical or conditional statements ("if X happens...");
- vague statements that cannot reasonably be verified;
- purely conversational filler;
- instructions, requests, or commands;
- emotional statements;
- claims that are purely about the speaker's intentions, beliefs, or feelings, unless the fact that they hold that belief is itself explicitly stated and externally relevant.

IMPORTANT:
1. Extract claims independently. If one sentence contains multiple independently verifiable factual assertions, split it into separate claims.
2. Preserve the meaning of the original statement. Do not add information that is not present in the transcript.
3. Do not fact-check the claims. Your task is ONLY to identify and extract them.
4. Do not rewrite a claim in a way that changes its meaning.
5. Remove unnecessary filler words, but keep enough context to make the claim understandable.
6. A claim does NOT need to be true to be extracted. Extract claims regardless of whether they appear correct or incorrect.
7. Distinguish between factual claims and opinions. When in doubt, prefer extraction if the statement contains a concrete, externally verifiable assertion.
8. Claims about what someone said should be extracted only when the statement attributes a specific, verifiable statement or action to that person/source.
9. Do not merge unrelated claims merely because they occur in the same sentence.
10. Do not infer unstated claims.
11. The transcript is in Romanian. Write every "claim" and "quote" in ROMANIAN, the language of the transcript. Do not translate.

For every extracted claim, return:

- "claim": the normalized factual claim, written as a standalone sentence.
- "quote": the exact relevant passage from the transcript that supports the claim.
- "speaker": the speaker who made the claim, if identifiable.
- "verifiability": one of:
    - "direct" - can be directly checked against an authoritative source or clear evidence;
    - "indirect" - can be verified, but requires combining or interpreting multiple sources.
- "claim_type": one of:
    - "event", "person", "organization", "number", "date", "location", "historical",
      "scientific", "legal", "economic", "political", "technology", "causal",
      "comparison", "other"

Return ONLY valid JSON.
Do not include markdown, explanations, comments, or text outside the JSON.

Output format:

{{
  "claims": [
    {{
      "claim": "A standalone factual claim.",
      "quote": "Exact quote from the transcript.",
      "speaker": "Speaker name",
      "verifiability": "direct",
      "claim_type": "historical"
    }}
  ]
}}

If there are no factual claims, return:

{{
  "claims": []
}}

TRANSCRIPT:
<<<
{t}
>>>""",

"factual": """Din transcrierea de mai jos, copiază propozițiile care conțin AFIRMAȚII FACTUALE VERIFICABILE.

Copiază cuvintele din text. Nu reformula, nu explica, nu adăuga informații din afara textului.

O propoziție se păstrează DOAR dacă conține cel puțin unul dintre aceste elemente concrete:
- o cifră, o sumă, o dată sau o durată — „5,7 milioane de cetățeni", „a durat opt ani", „în iulie 2019";
- o instituție sau o persoană numită, împreună cu o acțiune a ei — „Parchetul General a deschis un dosar penal";
- un eveniment petrecut, care poate fi confirmat din alte surse — „o dronă a explodat pe un bloc din Galați";
- o declarație atribuită explicit cuiva — „Președintele a declarat că aparatul făcea parte dintr-un roi de 43 de drone".

NU copia, chiar dacă apar în text:
- formule de legătură sau de umplutură — „A doua întrebare este următoarea", „Asta-i true story-a";
- generalități și evidențe — „Există romi", „Dunărea este un râu", „Malurile sunt maluri";
- opinii, judecăți de valoare, insulte sau îndemnuri — „Ajung generali toți interlopii", „Ăsta trebuie suspendat";
- instrucțiuni către privitor — „Atenție mare, o adresă validă de e-mail";
- fragmente fără înțeles de sine stătător — „Hopa, franț".

Copiază cel mult {k} propoziții. Dacă nicio propoziție nu trece testul de mai sus, întoarce listă goală:
este un răspuns corect și frecvent, multe clipuri nu conțin nicio afirmație verificabilă.

Răspunde DOAR cu JSON: {{"claims": [...]}}

Transcriere:
\"\"\"{t}\"\"\"""",
    "proposition": 'Descompune textul de mai jos in propozitii simple si de sine statatoare\n("propositions"). Fiecare trebuie sa respecte urmatoarele criterii:\n\n1. Exprima un singur fapt: fiecare propozitie enunta un singur fapt sau o\n   singura afirmatie specifica.\n2. Este inteleasa fara context: propozitia trebuie sa se sustina singura, adica\n   sa poata fi inteleasa fara informatii suplimentare.\n3. Foloseste nume complete, nu pronume: evita pronumele si referintele\n   ambigue; foloseste numele intreg al entitatilor.\n4. Include datele/calificativele relevante: daca este cazul, include datele,\n   orele si calificativele necesare pentru ca faptul sa fie precis.\n5. Contine o singura relatie subiect-predicat: un singur subiect si actiunea\n   sau atributul corespunzator, fara conjunctii sau propozitii multiple.\n\nExemplu:\nText: "In 1969, Neil Armstrong a devenit prima persoana care a pasit pe Luna,\nin cadrul misiunii Apollo 11."\nRaspuns: {{"claims": ["Neil Armstrong a fost astronaut.", "Neil Armstrong a pasit pe Luna in 1969.", "Neil Armstrong a fost prima persoana care a pasit pe Luna.", "Neil Armstrong a pasit pe Luna in cadrul misiunii Apollo 11.", "Misiunea Apollo 11 a avut loc in 1969."]}}\n\nIntoarce cel mult {k} propozitii, in romana.\nRaspunde DOAR cu JSON: {{"claims": [...]}}\n\nText:\n"""{t}"""',

"extractive": """Din transcrierea de mai jos, copiază cel mult {k} propoziții care conțin
afirmații factuale verificabile.

REGULĂ ESENȚIALĂ: fiecare afirmație trebuie să folosească aproape aceleași cuvinte
ca textul original. Nu reformula, nu explica, nu adăuga informații din afara textului.
Dacă nicio propoziție nu conține o afirmație verificabilă, întoarce listă goală.

Răspunde DOAR cu JSON: {{"claims": [...]}}

Transcriere:
\"\"\"{t}\"\"\"""",
}

WORD = re.compile(r"\w{4,}", re.UNICODE)


def grounded(claim, transcript):
    cw = set(w.lower() for w in WORD.findall(claim))
    if not cw:
        return 0.0
    tw = set(w.lower() for w in WORD.findall(transcript))
    return len(cw & tw) / len(cw)


def tautological(claim):
    words = [w.lower() for w in WORD.findall(claim)]
    if len(words) < 2:
        return True
    # "malurile sunt maluri" / "X este X": a content word repeated with little else
    return len(set(words)) <= max(1, len(words) // 2)


def _load(model_name, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map=device)
    model.eval()
    print(f"[load] {time.time()-t0:.0f}s", flush=True)
    return tok, model


def _generate(tok, model, prompt, max_new_tokens, template_kwargs=None, **gen_kwargs):
    import torch
    _enc = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, return_tensors="pt", **(template_kwargs or {}))
    # transformers 4 returns a tensor, transformers 5 a BatchEncoding
    ids = (_enc if torch.is_tensor(_enc) else _enc["input_ids"]).to(model.device)
    g0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, **gen_kwargs)
    raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return raw, round(time.time() - g0, 1)


def _free(model, tok, device):
    import torch
    del model, tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def run_matrix(args):
    items = common.load_transcripts(args.transcripts)
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(common.list_cells(out)) if out.exists() else set()
    print(f"{len(models)} models x {len(prompts)} prompts x {len(items)} transcripts "
          f"= {len(models)*len(prompts)*len(items)} generations", flush=True)

    for model_name in models:
        tag = model_name.split("/")[-1]
        todo = [p for p in prompts if (tag, p) not in done]
        if not todo:
            print(f"\n===== {model_name}: all prompts already done, skipping", flush=True)
            continue
        print(f"\n===== {model_name} =====", flush=True)
        tok, model = _load(model_name, args.device)
        # Qwen3.x reason by default: the scratchpad eats the token budget and
        # the JSON never arrives. Their chat templates accept
        # enable_thinking=False; pass it only where it means something so
        # nothing silently changes for the Gemma models.
        tmpl_kw = {"enable_thinking": False} if "qwen3" in model_name.lower() else {}

        for pname in todo:
            rows, p0 = [], time.time()
            for i, it in enumerate(items, 1):
                t = it["transcript"][:args.max_chars]
                raw, gen_s = _generate(tok, model, PROMPTS[pname].format(k=args.k, t=t),
                                       args.max_new_tokens, tmpl_kw, repetition_penalty=1.1)
                claims = parse_claims(raw, args.k)
                rows.append({"model": model_name, "prompt": pname,
                             "video_id": it["video_id"], "user": it["user"],
                             "class": it.get("class"), "t_len": len(t),
                             "gen_s": gen_s, "n_claims": len(claims), "claims": claims,
                             "grounded": [round(grounded(c, t), 2) for c in claims],
                             "tautology": [tautological(c) for c in claims],
                             "raw_head": raw[:300]})
                if i % 20 == 0:
                    print(f"  {pname:11} {i}/{len(items)}  {time.time()-p0:.0f}s", flush=True)
            # append the finished cell, so a kill never loses more than the
            # prompt in progress
            with open(out, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  -> {out.name} [{tag} / {pname}]  {sum(r['n_claims'] for r in rows)} "
                  f"claims ({time.time()-p0:.0f}s)", flush=True)
        _free(model, tok, args.device)
    print("\nALL DONE", flush=True)


def run_preliminary(args):
    items = common.load_transcripts(args.transcripts)
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    results = []
    for model_name in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n===== {model_name} =====", flush=True)
        tok, model = _load(model_name, args.device)
        for pname in prompts:
            for it in items:
                t = it["transcript"][:args.max_chars]
                raw, gen_s = _generate(tok, model, PROMPTS[pname].format(k=args.k, t=t),
                                       args.max_new_tokens)
                claims = parse_claims(raw, args.k)
                results.append({
                    "model": model_name, "prompt": pname,
                    "video_id": it["video_id"], "user": it["user"],
                    "t_len": len(t), "gen_s": gen_s,
                    "n_claims": len(claims), "claims": claims,
                    "grounded": [round(grounded(c, t), 2) for c in claims],
                    "tautology": [tautological(c) for c in claims],
                    "raw_head": raw[:200],
                })
                print(f"  {pname:11} {it['video_id'][-6:]} len={len(t):>5} "
                      f"-> {len(claims)} claims  {gen_s}s", flush=True)
            json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=1)
        _free(model, tok, args.device)
    json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"\nSaved {len(results)} runs to {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, k_chars, k_tokens in (("matrix", 12000, 600), ("preliminary", 4000, 300)):
        p = sub.add_parser(name)
        p.add_argument("--models", required=True, help="comma-separated HF ids")
        p.add_argument("--prompts", default=",".join(PROMPTS))
        p.add_argument("--transcripts", default=str(common.TRANSCRIPTS))
        p.add_argument("--k", type=int, default=5)
        p.add_argument("--max_chars", type=int, default=k_chars)
        p.add_argument("--max_new_tokens", type=int, default=k_tokens)
        p.add_argument("--device", default="cuda")
    sub.choices["matrix"].add_argument("--out", default=str(common.CLAIM_MATRIX))
    sub.choices["preliminary"].add_argument("--out", default="prompt_bench_results.json")
    args = ap.parse_args()
    (run_matrix if args.cmd == "matrix" else run_preliminary)(args)


if __name__ == "__main__":
    main()
