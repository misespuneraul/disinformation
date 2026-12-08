# Experiment logs

Console output of the experiments whose results were only ever printed to the console, never saved to a file. Recovered from the SLURM logs on FEP (`~/bench`, `~/dissinformation_upb/App`). Progress bars and HF warnings were removed; nothing else was edited.

Scripts are referred to by their current location; the original file name is given where it changed.

## Claim extraction

### Why the image moved to transformers 5.x

`research/claims/claim_benchmark.py matrix (was prompt_matrix_fep.py)` · job 259700 · finished 2026-08-31 21:58

transformers 4.57 could not load the gemma-4 tokenizer (and did not recognise Qwen3.6's `qwen3_5` model type). This crash is why `nlp_pytok.def` installs `transformers==5.16.1` last; `fep_image/check_image.py` is the compatibility check that was run before rebuilding.

```
3 models x 5 prompts x 94 transcripts = 1410 generations
===== google/gemma-4-12B-it =====
Traceback (most recent call last):
  File "~/bench/prompt_matrix_fep.py", line 46, in <module>
    tok = AutoTokenizer.from_pretrained(model_name)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/venv/lib/python3.12/site-packages/transformers/models/auto/tokenization_auto.py", line 1156, in from_pretrained
    return tokenizer_class.from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/venv/lib/python3.12/site-packages/transformers/tokenization_utils_base.py", line 2113, in from_pretrained
    return cls._from_pretrained(
           ^^^^^^^^^^^^^^^^^^^^^
  File "/opt/venv/lib/python3.12/site-packages/transformers/tokenization_utils_base.py", line 2359, in _from_pretrained
    tokenizer = cls(*init_inputs, **init_kwargs)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/venv/lib/python3.12/site-packages/transformers/models/gemma/tokenization_gemma_fast.py", line 100, in __init__
    super().__init__(
  File "/opt/venv/lib/python3.12/site-packages/transformers/tokenization_utils_fast.py", line 178, in __init__
    super().__init__(**kwargs)
  File "/opt/venv/lib/python3.12/site-packages/transformers/tokenization_utils_base.py", line 1472, in __init__
    self._set_model_specific_special_tokens(special_tokens=self.extra_special_tokens)
  File "/opt/venv/lib/python3.12/site-packages/transformers/tokenization_utils_base.py", line 1210, in _set_model_specific_special_tokens
    self.SPECIAL_TOKENS_ATTRIBUTES = self.SPECIAL_TOKENS_ATTRIBUTES + list(special_tokens.keys())
                                                                           ^^^^^^^^^^^^^^^^^^^
AttributeError: 'list' object has no attribute 'keys'
```

### A generation run behind the claim matrix

`research/claims/claim_benchmark.py matrix (was prompt_matrix_fep.py)` · job 259716 · finished 2026-09-01 00:04

Representative run (gemma-4-12B and Qwen3.6-27B × 6 prompts). Per-transcript generation times for every cell are in `claims/claim_matrix.jsonl` (`gen_s`). The `structured` cell from this run (347 claims) was later found to be contaminated and was discarded; the matrix holds the clean re-run from job 259742 (466 claims). The job was cancelled during Qwen3.6; the remaining Qwen cells came from later jobs.

```
2 models x 6 prompts x 94 transcripts = 1128 generations
===== google/gemma-4-12B-it =====
[load] 84s
  -> claim_matrix/claims_gemma-4-12B-it_baseline.json  241 claims (208s)
  -> claim_matrix/claims_gemma-4-12B-it_strict.json  255 claims (263s)
  -> claim_matrix/claims_gemma-4-12B-it_fewshot.json  244 claims (255s)
  -> claim_matrix/claims_gemma-4-12B-it_structured.json  347 claims (1429s)
  -> claim_matrix/claims_gemma-4-12B-it_factual.json  150 claims (210s)
  -> claim_matrix/claims_gemma-4-12B-it_extractive.json  174 claims (174s)
===== Qwen/Qwen3.6-27B =====
[load] 171s
  -> claim_matrix/claims_Qwen3.6-27B_baseline.json  228 claims (303s)
  -> claim_matrix/claims_Qwen3.6-27B_strict.json  208 claims (373s)
  -> claim_matrix/claims_Qwen3.6-27B_fewshot.json  331 claims (431s)
[2026-09-01T00:04:24.849] error: *** JOB 259716 ON dgxh100-precis-wn02 CANCELLED AT 2026-09-01T00:04:24 DUE to SIGNAL Terminated ***
```

### Is the non-factual judge still needed?

`research/claims/judge_eval.py need (was judge_need.py)` · job 259802 · finished 2026-09-01 08:38

The judge was added because a third of gemma-3's claims were not verifiable. For gemma-4 + `structured` it removes only 13.3 %, so the stage was dropped from the pipeline.

```
judge: google/gemma-4-12B-it
cell                                      claims   kept  dropped   drop %
-------------------------------------------------------------------------
gemma-3-12b-it_factual                       131     82       49    37.4%
gemma-3-12b-it_extractive                    364    150      214    58.8%
gemma-4-12B-it_factual                       147     95       52    35.4%
gemma-4-12B-it_structured                    450    390       60    13.3%
Qwen3.6-27B_factual                          104     71       33    31.7%
Qwen3.6-27B_structured                       661    512      149    22.5%
```

## Claim merging: benchmark corpus (147 claims, 46 accounts, 4 topics)

Input: the `gemma-4-12B-it / factual` cell of `claims/claim_matrix.jsonl`.

### Cosine thresholds and shared anchors (names, figures)

`research/merge/merge_methods.py anchors (was merge_research.py)` · job 259750 · finished 2026-09-01 01:00

Shared proper nouns turned out to mean *same topic*, not *same claim*.

```
claims_gemma-4-12B-it_factual.json: 147 claims after filtering, 46 accounts
strategy                            cross-acct pairs  sample precision
------------------------------------------------------------------------
cosine >= 0.5                                    229
cosine >= 0.55                                    63
cosine >= 0.6                                     13
cosine >= 0.65                                     4
cosine >= 0.75                                     2
cosine >= 0.45 + anchor                           61
cosine >= 0.5 + anchor                            39
cosine >= 0.55 + anchor                           20
cosine >= 0.6 + anchor                             8
=== what the anchored rule at 0.50 merges (the interesting cell) ===
  sim=0.61 shared=['Galați']
    @acct_0479: O dronă rusească a explodat pe un bloc de locuințe din Galați.
    @acct_0137: distanța de la malul ucrainean și până în Galați e de 14 km până la locul unde
  sim=0.75 shared=['Galați']
    @acct_0479: O dronă rusească a explodat pe un bloc de locuințe din Galați.
    @acct_0622: drona care a intrat în blocul din Galați, azi de dimineață, e cea mai pură dov
  sim=0.55 shared=['Galați']
    @acct_0479: O dronă rusească a explodat pe un bloc de locuințe din Galați.
    @acct_0622: A vrut Rusia cumva de în Galați să le ia, nu știu ce să le ia, crama de la Hot
  sim=0.55 shared=['Ucraina']
    @acct_0479: Președintele Nicușor Dan a declarat că aparatul de zbor făcea parte dintr-un r
    @acct_0622: drona care a intrat în blocul din Galați, azi de dimineață, e cea mai pură dov
  sim=0.61 shared=['Bolojan']
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0989: Dar astăzi, premierul Ilie Bolojan a făcut exact opusul.
  sim=0.54 shared=['Bolojan']
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0989: Bolojan nu vine să mângâie sistemul pe creștet, vine să le spună că regele e g
  sim=0.57 shared=['Bolojan']
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0064: Bolojan a zis, nu e adevărat, am plătit facturile.
  sim=0.65 shared=['Bolojan']
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0184: AUR, prin moțiunea de cendură AUR, a reușit să vă scape de Bolojan și guvernul
  sim=0.63 shared=['Bolojan']
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0184: Cele mai multe voturi pentru o moțiune de cenzură va rămâne în istoria Parlame
  sim=0.51 shared=['Bolojan']
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0509: O angajare a răspunderei pentru care premierul, Ilie Bolojan, spunea că va ave
  sim=0.56 shared=['Bolojan', 'Ilie']
    @acct_1015: Ilie Bolojan le transmite diasporei că le poartă respect și recunoștință.
    @acct_0989: Dar astăzi, premierul Ilie Bolojan a făcut exact opusul.
  sim=0.53 shared=['Bolojan']
    @acct_1015: Ilie Bolojan le transmite diasporei că le poartă respect și recunoștință.
    @acct_0989: Bolojan nu vine să mângâie sistemul pe creștet, vine să le spună că regele e g
=== what plain cosine 0.55 merges that the anchored rule REJECTS ===
  sim=0.62  (no shared anchor -> rejected)
    @acct_1015: Conform datelor oficiale, 5,7 milioane de cetățeni români trăiesc în afara gra
    @acct_0898: Astăzi avem 6.300.000 de români care contribuie și asigurați care și plătesc ș
  sim=0.56  (no shared anchor -> rejected)
    @acct_0531: Te întreb așa, ca să... 300.000 de euro.
    @acct_0486: 5 euro e intrarea, apoi de banii ăștia ar putea să o și restaurez, uite, n-ara
  sim=0.57  (no shared anchor -> rejected)
    @acct_0898: Doar pe diferența care depășește 3.000 de lei, ar urma să se plătească 10% ace
    @acct_1010: în România aveam 16,5 milioane de beneficiari ai serviciilor de sănătate și pl
  sim=0.59  (no shared anchor -> rejected)
    @acct_0479: În urmă cu o lună, o dronă care... S-a prăbușit în orașul Gălația, a mai avut
    @acct_0622: drona care a intrat în blocul din Galați, azi de dimineață, e cea mai pură dov
  sim=0.56  (no shared anchor -> rejected)
    @acct_0916: Este ora 1 și 17 minute la New York.
    @acct_0284: mâine dimineața la 7 aceasta se deschide circulației
  sim=0.58  (no shared anchor -> rejected)
    @acct_0539: Partea mai nasoală este că tot pe banii noștri vor să o fac, ci că e un grant
    @acct_0486: 5 euro e intrarea, apoi de banii ăștia ar putea să o și restaurez, uite, n-ara
```

### Figures as anchors

`research/merge/merge_methods.py figures (was merge_research2.py)` · job 259768 · finished 2026-09-01 01:38

Shared figures collide by accident ("bloc de 10 etaje" / "în ultimii 10 ani").

```
147 claims, 46 accounts
claims containing a figure: 58
rule                                      cross-acct pairs
----------------------------------------------------------
cosine >= 0.45 + SHARED FIGURE                           9
cosine >= 0.5 + SHARED FIGURE                            2
cosine >= 0.55 + SHARED FIGURE                           1
cosine >= 0.6 + SHARED FIGURE                            1
cosine >= 0.65 + SHARED FIGURE                           1
=== every pair sharing a figure (any similarity) ===
  sim=0.40 shared=['10']
    @acct_0479: Drona de tip Gheran II a lovit acoperișul acestui bloc de 10 etaje.
    @acct_0196: În ultimii 10 ani, consumul de droguri a crescut cu 23%.
  sim=0.35 shared=['10']
    @acct_0479: Drona de tip Gheran II a lovit acoperișul acestui bloc de 10 etaje.
    @acct_0898: Doar pe diferența care depășește 3.000 de lei, ar urma să se plătească 10% a
  sim=0.46 shared=['12']
    @acct_0232: Pentru că este mai greu să corupi 12 jurați, oameni simpli, decât să corupi
    @acct_0165: Pentru că unul, în novembrie, a fost banii de 12 acțiuni, după aceea, al doi
  sim=0.38 shared=['20']
    @acct_0741: De vreo 20 de ani actor, de vreo 4 ani regizor.
    @acct_0934: De la anul însă, legea salarizării unitare va plafona aceste beneficii extra
  sim=0.40 shared=['20']
    @acct_0741: De vreo 20 de ani actor, de vreo 4 ani regizor.
    @acct_0934: Unul dintre principiile legii este plafonarea sporurilor la maximum 20% din
  sim=0.46 shared=['20']
    @acct_0741: De vreo 20 de ani actor, de vreo 4 ani regizor.
    @acct_0851: Nu se va mai preda 16 ore sau 18 ore pe săptămână, se va preda 20 de ore.
  sim=0.46 shared=['20']
    @acct_0741: De vreo 20 de ani actor, de vreo 4 ani regizor.
    @acct_0851: Vi s-au dat datele că suntem într-o medie europeană de 20 de ore, în Germani
  sim=0.41 shared=['20']
    @acct_0741: De vreo 20 de ani actor, de vreo 4 ani regizor.
    @acct_0355: De statului paralel, de la ora 20 și 55 de minute, numai cu Anca Alexandresc
  sim=0.52 shared=['20']
    @acct_0934: De la anul însă, legea salarizării unitare va plafona aceste beneficii extra
    @acct_0851: Nu se va mai preda 16 ore sau 18 ore pe săptămână, se va preda 20 de ore.
  sim=0.39 shared=['20']
    @acct_0934: De la anul însă, legea salarizării unitare va plafona aceste beneficii extra
    @acct_0851: Vi s-au dat datele că suntem într-o medie europeană de 20 de ore, în Germani
  total cross-account pairs sharing a figure: 30
```

### NLI mutual entailment vs LLM judge

`research/merge/merge_methods.py nli-judge (was merge_research3.py)` · job 259795 · finished 2026-09-01 08:15

NLI was too strict (1 of 229 pairs); the LLM judge was kept.

```
147 claims, 46 accounts
229 cross-account candidate pairs at cosine >= 0.5
NLI labels: {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
rule                                             pairs
------------------------------------------------------
cosine>=0.50 + mutual NLI entail >=0.5               1
cosine>=0.50 + mutual NLI entail >=0.6               0
cosine>=0.50 + mutual NLI entail >=0.7               0
cosine>=0.50 + mutual NLI entail >=0.8               0
cosine>=0.50 + mutual NLI entail >=0.9               0
=== NLI-accepted pairs (mutual entailment >= 0.7), top 14 ===
cosine>=0.5 + LLM judge DA                            3
=== LLM-judge-accepted pairs, first 14 ===
  cos=0.65 nli=0.10
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0184: AUR, prin moțiunea de cendură AUR, a reușit să vă scape de Bolojan și guvernul
  cos=0.63 nli=0.00
    @acct_1015: Guvernul condus de Bolojan a fost demis prin moțiune de cenzură, nu de dușmani
    @acct_0184: Cele mai multe voturi pentru o moțiune de cenzură va rămâne în istoria Parlame
  cos=0.75 nli=0.50
    @acct_0898: Astăzi avem 6.300.000 de români care contribuie și asigurați care și plătesc ș
    @acct_1010: în România aveam 16,5 milioane de beneficiari ai serviciilor de sănătate și pl
```

### Does merge yield grow with account density?

`research/merge/merge_methods.py density (was merge_density.py)` · job 259796 · finished 2026-09-01 08:18

Near-zero yield on the benchmark comes from sparsity, not from the method: the production case (one hashtag, many accounts) is far denser.

```
147 claims, 46 accounts, 4 topics
 accounts  claims   merge pairs (mean)  per 1k pairs
----------------------------------------------------
       12      39                 0.23         0.309
       18      58                 0.42         0.261
       25      79                 1.38         0.448
       32     101                 2.10         0.416
       39     124                 2.62         0.346
       46     147                 4.00         0.373
=== within-topic vs cross-topic (all accounts) ===
  dronagalati             15 claims    9 accounts    2 pairs
  guvernbolojan           45 claims   14 accounts    1 pairs
  justitiecapturata       53 claims   16 accounts    0 pairs
  other                   34 claims    8 accounts    0 pairs
  CROSS-topic                                         1 pairs
```

### Pairs that cosine ≥ 0.65 actually merges

`research/merge/merge_pairs.py show (was show_merges.py)` · job 259797 · finished 2026-09-01 08:18

```
147 claims -> 4 cross-account pairs at cosine >= 0.65
cos = 0.752   [dronagalati]
  @acct_0479  (vid_00834)
     O dronă rusească a explodat pe un bloc de locuințe din Galați.
  @acct_0622  (vid_00625)
     drona care a intrat în blocul din Galați, azi de dimineață, e cea mai pură dovadă că există un război în Ucraina.
cos = 0.752   [guvernbolojan]
  @acct_0898  (vid_01459)
     Astăzi avem 6.300.000 de români care contribuie și asigurați care și plătesc și avem 16.5 milioane de beneficiari.
  @acct_1010  (vid_01677)
     în România aveam 16,5 milioane de beneficiari ai serviciilor de sănătate și plăteau 6,3 milioane.
cos = 0.654   [dronagalati]
  @acct_0479  (vid_00834)
     În urmă cu o lună, o dronă care... S-a prăbușit în orașul Gălația, a mai avut loc în urmă cu o lună, însă într-un alt cartier, în cartierul Bariera Traian, la aproximativ 5 km de locul unde ne aflăm noi în prezent.
  @acct_0137  (vid_00179)
     distanța de la malul ucrainean și până în Galați e de 14 km până la locul unde a căzut această dronă.
cos = 0.651   [justitiecapturata]
  @acct_0531  (vid_01158)
     Te întreb așa, ca să... 300.000 de euro.
  @acct_0898  (vid_01459)
     Pe de-o parte, pentru pensiile care sunt peste 3.000 de lei.
```

### Shipped merge vs hand labels

`research/merge/measure_merge.py` · job 259800 · finished 2026-09-01 08:30

Scored against `merge/merge_labels.csv`. Judge-gated at a 0.60 recall floor: F1 0.80, against 0.50 for the best cosine-only threshold.

```
147 claims | gold positives: 2 | borderline: 5
rule                                pairs   TP   FP  bord   FN    prec     rec     F1   prec+b
----------------------------------------------------------------------------------------------
[merge] embedding 147 claims with BAAI/bge-m3...
cosine >= 0.55                         63    2   56     5    0    0.03    1.00   0.06     0.11
cosine >= 0.60                         13    2    8     3    0    0.15    1.00   0.27     0.38
cosine >= 0.65                          4    1    2     1    1    0.25    0.50   0.33     0.50
cosine >= 0.75                          2    1    0     1    1    0.50    0.50   0.50     1.00
[merge] embedding 147 claims with BAAI/bge-m3...
[merge] 302 candidate pairs at cosine >= 0.5; judging with google/gemma-4-12B-it
[merge] judge google/gemma-4-12B-it ready
[merge] judge accepted 19 of 302 pairs
judge, recall floor 0.50               18    2   14     2    0    0.11    1.00   0.20     0.22
[merge] embedding 147 claims with BAAI/bge-m3...
[merge] 33 candidate pairs at cosine >= 0.6; judging with google/gemma-4-12B-it
[merge] judge google/gemma-4-12B-it ready
[merge] judge accepted 8 of 33 pairs
judge, recall floor 0.60                3    2    0     1    0    0.67    1.00   0.80     1.00
[merge] embedding 147 claims with BAAI/bge-m3...
[merge] 19 candidate pairs at cosine >= 0.65; judging with google/gemma-4-12B-it
[merge] judge google/gemma-4-12B-it ready
[merge] judge accepted 5 of 19 pairs
judge, recall floor 0.65                1    1    0     0    1    1.00    0.50   0.67     1.00
[merge] embedding 147 claims with BAAI/bge-m3...
[merge] 8 candidate pairs at cosine >= 0.7; judging with google/gemma-4-12B-it
[merge] judge google/gemma-4-12B-it ready
[merge] judge accepted 4 of 8 pairs
judge, recall floor 0.70                1    1    0     0    1    1.00    0.50   0.67     1.00
```

## Claim merging: real run (`#dronagalati`, 200 videos)

### Merge strategies on a single-hashtag run

`research/merge/merge_real_run.py sweep (was merge_sweep2.py)` · job 259819 · finished 2026-09-01 10:01

Connected components chained 153 claims into one cluster; complete linkage on the same verdicts gave 49 multi-account clusters. Verdicts are cached in `merge/merge_verdicts.json`.

```
361 claims, 55 accounts
[merge] embedding 361 claims with BAAI/bge-m3...
8109 candidate pairs at cosine >= 0.6
judging 8109 pairs with google/gemma-4-12B-it
cached 8109 verdicts -> merge_verdicts.json
strategy                                multi-acct  x-pairs  biggestclustered
-----------------------------------------------------------------------------
cosine >= 0.60 (components)                      2    56594      341      348
cosine >= 0.65 (components)                      4    42538      296      330
cosine >= 0.70 (components)                      4    28374      242      300
cosine >= 0.75 (components)                     12    12821      163      251
-----------------------------------------------------------------------------
judge >= 0.60 + components                      16    11347      153      246
judge >= 0.60 + complete linkage                49      127        8      208
judge >= 0.65 + components                      16     9204      138      232
judge >= 0.65 + complete linkage                48      124        8      205
judge >= 0.70 + components                      18     5548      107      218
judge >= 0.70 + complete linkage                42       95        6      194
=== judge@0.60 + complete linkage: multi-account clusters ===
  [6 accounts, 8 claims] ['acct_0021', 'acct_0808', 'acct_0483', 'acct_0152']
      @acct_0021: Drona s-a prăbușit într-un cartier din municipiul Galați.
      @acct_0483: O dronă s-a prăbușit în Galați.
      @acct_0247: Drona s-a prăbușit în orașul Galați.
  [5 accounts, 5 claims] ['acct_0697', 'acct_0851', 'acct_0727', 'acct_0196']
      @acct_0851: Autoritățile au emis un mesaj ro-alert.
      @acct_0196: Populația din zona a fost avertizată printr-un mesaj ro-alert.
      @acct_0727: Sistemul de alertă a trimis mesaje ro-alert către cetățeni.
  [5 accounts, 6 claims] ['acct_0332', 'acct_0942', 'acct_0280', 'acct_0936']
      @acct_0280: O dronă rusească de tip Gerand 2 s-a prăbușit la sfârșitul lunii mai peste acoperișul un
      @acct_0280: O dronă rusească de tip Gerand 2 s-a prăbușit la sfârșitul lunii mai peste acoperișul un
      @acct_0196: O dronă rusească a căzut pe un bloc cu 10 etaje din centrul orașului Galați.
  [3 accounts, 3 claims] ['acct_0942', 'acct_0966', 'acct_0196']
      @acct_0966: Impactul dronului a provocat o explozie mare și un incendiu în unul dintre pisoanele sup
      @acct_0196: Impactul dronei a fost urmat de o explozie puternică și de un incendiu.
      @acct_0942: Lovitura dronei a provocat un incendiu.
  [3 accounts, 3 claims] ['acct_0851', 'acct_0196', 'acct_0247']
      @acct_0851: Drona a fost detectată ulterior deasupra județului Galați.
      @acct_0196: O dronă a fost detectată în spațiul aerian românesc în apropiere de municipiul Galați.
      @acct_0247: Drona a intrat în spațiul aerian românesc la 24 de kilometri nord de orașul Galați.
  [3 accounts, 3 claims] ['acct_0753', 'acct_0152', 'acct_0445']
      @acct_0753: O dronă s-a prăbușit pe acoperișul unui imobil de locuințe.
      @acct_0152: Drona s-a prăbușit
      @acct_0445: Drona a căzut în gospodăria unui locatar, mai precis pe un atelier de tâmplărie.
  [3 accounts, 3 claims] ['acct_0753', 'acct_0936', 'acct_0699']
      @acct_0753: Două persoane au suferit răni după incident.
      @acct_0936: Doi oameni au fost răniți în urma incidentului din Galați.
      @acct_0699: Două persoane au fost rănite în urma incidentului cu drona din Galaț.
  [3 accounts, 3 claims] ['acct_0021', 'acct_0727', 'acct_0560']
      @acct_0021: O dronă rusească a intrat în spațiul aerian al României.
      @acct_0727: O dronă rusă a intrat în spațiul aerian românesc.
      @acct_0560: O dronă folosită de Federația Rusă împotriva infrastructurii civile din Ucraina a pătrun
  [3 accounts, 3 claims] ['acct_0021', 'acct_0560', 'acct_0445']
      @acct_0021: Există pagube materiale în urma prăbușirii dronei.
      @acct_0445: Bucăți din dronă au căzut pe jos și în curțile alăturate.
      @acct_0560: Drona a avariat proprietatea privată și publică.
  [3 accounts, 3 claims] ['acct_0021', 'acct_0808', 'acct_0571']
      @acct_0021: Este instipuit un perimetru de siguranță în zonă de către poliție și jandarmerie.
      @acct_0808: Zona incidentului a fost închisă.
      @acct_0571: Accesul în zona incidentului a fost blocat.
  [3 accounts, 3 claims] ['acct_0282', 'acct_0021', 'acct_0247']
      @acct_0247: O dronă cu încărcătură explozivă s-a prăbușit într-un oraș din România pentru prima dată
      @acct_0021: Aparatul de zbor conține încărcătură explosivă.
      @acct_0282: Drona a avut explozibil.
  [3 accounts, 3 claims] ['acct_0648', 'acct_0327', 'acct_0336']
      @acct_0648: Alerta a comunicat că ceva va cădea de sus și că oamenii trebuie să rămână în casă.
      @acct_0336: Alerta indica posibilitatea ca ceva să cadă din cer.
      @acct_0327: Există posibilitatea caderii unor obiecte din spațiul aerian.
  [2 accounts, 2 claims] ['acct_0966', 'acct_0699']
      @acct_0966: Un dron de atac rus a impactat un edificiu rezidențial în Galația, în România.
      @acct_0699: O dronă rusească a intrat într-un bloc din Galaț.
  [2 accounts, 2 claims] ['acct_0966', 'acct_0196']
      @acct_0966: Echipe de intervenție au evacuat zona incidentului.
      @acct_0196: Autoritățile au evacuat oamenii din zonă.
```

### Re-merge with the shipped code path

`research/merge/merge_real_run.py verify (was verify_merge.py)` · job 259820 · finished 2026-09-01 10:04

```
[merge] embedding 361 claims with BAAI/bge-m3...
361 claims, 635 accepted edges
groups: 237   multi-account: 49   biggest: 8
=== top multi-account clusters, with the medoid label ===
  [6 accounts] O dronă s-a prăbușit în Galați.
      ~ Drona s-a prăbușit în cartierul Bariera Traian din Galați.
      ~ Drona s-a prăbușit în orașul Galați.
      ~ Drona s-a prăbușit într-un cartier din municipiul Galați.
      ~ O dronă cu încărcătură explozivă s-a prăbușit peste o casă din orașul Galați, la perif
      ~ O dronă rusească încărcată cu explozibil s-a prăbușit peste o gospodărie și un stâlp d
      ~ O dronă rusească încărcată cu explozibil s-a prăbușit peste o gospodărie și un săpt de
  [5 accounts] O dronă rusească s-a prăbușit peste un bloc în Galați.
      ~ O dronă rusească a căzut pe un bloc cu 10 etaje din centrul orașului Galați.
      ~ O dronă rusească a căzut pe un bloc din centru Galațiului.
      ~ O dronă rusească de tip Gerand 2 s-a prăbușit la sfârșitul lunii mai peste acoperișul
      ~ O dronă rusească s-a prăbușit peste un bloc de locuințe în Galați.
  [5 accounts] Autoritățile au emis un mesaj ro-alert.
      ~ Oamenii au primit mesaje Ro-Alert.
      ~ Populația din zona a fost avertizată printr-un mesaj ro-alert.
      ~ RoAlert a emis o alertă.
      ~ Sistemul de alertă a trimis mesaje ro-alert către cetățeni.
  [3 accounts] Alerta indica posibilitatea ca ceva să cadă din cer.
      ~ Alerta a comunicat că ceva va cădea de sus și că oamenii trebuie să rămână în casă.
      ~ Există posibilitatea caderii unor obiecte din spațiul aerian.
  [3 accounts] Doi oameni au fost răniți în urma incidentului din Galați.
      ~ Două persoane au fost rănite în urma incidentului cu drona din Galaț.
      ~ Două persoane au suferit răni după incident.
  [3 accounts] Drona a avut explozibil.
      ~ Aparatul de zbor conține încărcătură explosivă.
      ~ O dronă cu încărcătură explozivă s-a prăbușit într-un oraș din România pentru prima da
  [3 accounts] Există pagube materiale în urma prăbușirii dronei.
      ~ Bucăți din dronă au căzut pe jos și în curțile alăturate.
      ~ Drona a avariat proprietatea privată și publică.
  [3 accounts] Impactul dronei a fost urmat de o explozie puternică și de un incendiu.
      ~ Impactul dronului a provocat o explozie mare și un incendiu în unul dintre pisoanele s
      ~ Lovitura dronei a provocat un incendiu.
  [3 accounts] O dronă a fost detectată în spațiul aerian românesc în apropiere de municipiul Galați.
      ~ Drona a fost detectată ulterior deasupra județului Galați.
      ~ Drona a intrat în spațiul aerian românesc la 24 de kilometri nord de orașul Galați.
  [3 accounts] O dronă rusească a intrat în spațiul aerian al României.
      ~ O dronă folosită de Federația Rusă împotriva infrastructurii civile din Ucraina a pătr
      ~ O dronă rusă a intrat în spațiul aerian românesc.
```

## App runs (summary lines only)

### #dronagalati, 200 videos: download

`App/scripts/download.py` · job 259810 · finished 2026-09-01 09:18

```
[collect] #dronagalati: 200 videos enumerated
Done! #dronagalati: found=200, downloaded=200, transcribed=200, videos deleted=174, kept after failure=0
```

### #dronagalati, 200 videos: claims

`App/scripts/analyze_claims.py` · job 259811 · finished 2026-09-01 09:48

Output: `runs/dronagalati200/`.

```
[input] 200 records
[input] 99 usable transcripts (101 skipped: missing, errored or too short)
[input] 75 distinct accounts
[merge] 8109 candidate pairs at cosine >= 0.6; judging with google/gemma-4-12B-it
[merge] judge accepted 635 of 8109 pairs
```

### #dronagalati, 284 videos: download

`App/scripts/download.py` · job 259825 · finished 2026-09-01 11:25

```
[collect] #dronagalati: 284 videos enumerated (36 duplicates skipped)
Done! #dronagalati: found=284, downloaded=284, transcribed=284, videos deleted=282, kept after failure=2
```

### #dronagalati, 284 videos: claims (cancelled)

`App/scripts/analyze_claims.py` · job 259826 · finished 2026-09-01 12:04

13 666 candidate pairs at cosine ≥ 0.60. The job was cancelled about 40 minutes in, with 2 900 pairs judged.

```
[input] 284 records
[input] 146 usable transcripts (138 skipped: missing, errored or too short)
[input] 120 distinct accounts
[merge] 13666 candidate pairs at cosine >= 0.6; judging with google/gemma-4-12B-it
[2026-09-01T12:04:28.800] error: *** JOB 259826 ON dgxh100-precis-wn02 CANCELLED AT 2026-09-01T12:04:28 DUE to SIGNAL Terminated ***
```
