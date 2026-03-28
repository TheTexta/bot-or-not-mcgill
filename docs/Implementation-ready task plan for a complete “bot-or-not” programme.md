# Implementation-ready task plan for a complete “bot-or-not” programme

## Executive summary

This report specifies an ordered, implementation-ready task plan for building a complete “bot-or-not” programme, with a clear **MVP path** aligned to the attached competition constraints (time-ordered tweets → account-level bot IDs; strong penalty for false positives; one-hour final-response window), and an **extended roadmap** that generalises across realistic bot ecosystems and LLM-generated text. fileciteturn1file0

The central design decision is to treat “bot-or-not” as **account-level classification** with optional auxiliary signals from **machine-generated text detection**, delivered via a modular pipeline: data loaders → canonical storage → feature modules (lexical/syntactic/semantic/stylometric/temporal + grammar/LM-scoring) → model families (classical baselines, transformers, graph-based GNNs, hybrid ensembles) → evaluation harness (including LOBO/time-splits/cross-lingual/cross-generator) → deployment packaging and monitoring. This mirrors the evidence that graph/contextual and behavioural signals often dominate when available (e.g., TwiBot-22’s graph-based benchmark motivation) while black-box text detection remains brittle under domain/generator shift (e.g., M4 and SemEval Task 8). citeturn0search7turn0search9turn0search3

Because the competition scoring imposes **-6 per false positive** (versus +2 for a true positive), the MVP must be explicitly **precision-first**, using calibrated probabilities and threshold selection that maximises the competition utility rather than generic accuracy/F1. fileciteturn1file0

The key open decisions that must be resolved early—because they constrain architecture, datasets, and evaluation—are: (1) **target languages** (competition includes English and French; broader roadmap may be multilingual), (2) **deployment constraints** (offline batch for competition vs API service vs on-device; access to metadata/graphs), and (3) **latency targets** (real-time scoring vs offline/batched processing). fileciteturn1file0

## Scope, assumptions, and open decisions

**Primary scope (competition-aligned MVP).** Build a programme that ingests a dataset of tweets and associated user metadata and outputs a newline-delimited list of **user IDs** flagged as bots, with tight controls to avoid false positives. The competition dataset format is JSON with tweet fields such as text, timestamps, IDs, author IDs and language; plus a users list with attributes such as profile text fields and per-user tweet_count and z_score; output format is one account ID per line and strict naming conventions. fileciteturn1file0

**Assumptions (explicit).**
- The MVP must run end-to-end within the practical constraint of a short evaluation window and produce the required output files quickly and deterministically. fileciteturn1file0  
- Practice datasets are representative, but final evaluation includes **some additional bot algorithms** not seen during development; therefore generalisation testing (dataset-holdout / LOBO-style) is required even for the MVP. fileciteturn1file0turn2search2  
- For competition data, external tools like Botometer cannot be used as live lookups unless the dataset IDs correspond to real platform accounts (often they do not in synthetic corpora). Botometer remains valuable as a **design reference** for feature families and operational cautions. citeturn0search20turn2search16  

**Open decisions to track as “blocking” requirements.**
- Target languages: English-only, French-only, or bilingual; competition allows focusing on one or both, and warns effective detectors can differ by language. fileciteturn1file0  
- Deployment mode: offline CLI (competition), internal batch scoring, or public API; each dictates storage, scaling, and monitoring. fileciteturn1file0turn2search15  
- Latency/throughput: acceptable runtime per dataset and per account; required CPU/GPU constraints; whether GPU is assumed. (Unspecified by the prompt; must be decided.)  

**Success criteria (programme-level).**
- MVP: maximise competition utility (high precision) on held-out practice sets; produce valid output files with the required naming/format; run reliably within the evaluation window. fileciteturn1file0  
- Extended: demonstrate robustness across TwiBot-22-style graph datasets, LOBO generalisation tests, and multilingual MGT corpora (M4/MULTITuDE/SemEval Task 8). citeturn0search7turn0search9turn1search0turn0search3turn2search2  

## Data acquisition and schema design

This section prioritises the requested datasets and tool resources, and specifies a reconciliation scheme so a single codebase can train/evaluate across **account-level bot detection** and **text-level machine-generated detection**.

### Priority datasets and tool resources

The table below lists the datasets you requested (plus Botometer resources). Sizes and language coverage are taken from the official dataset pages/papers.

| Resource | Task focus | Unit | Headline size | Labels | Languages | Access (official / reputable) |
|---|---:|---:|---:|---|---|---|
| TwiBot-22 | social-bot detection with graph context | accounts + tweets + graph | 1,000,000 users; 88,217,457 tweets; 170,185,937 edges | bot vs human | platform-mixed | Official site + Git repo + NeurIPS paper PDF citeturn0search4turn0search0turn0search7 |
| Botometer (reference + integration) | operational bot scoring tool | platform accounts | tool/service (not a static dataset) | bot-likeness score | platform-dependent | Botometer X site + FAQ + Botometer 101 tutorial/paper + API materials citeturn0search1turn0search5turn0search20turn2search15turn2search4 |
| M4 | black-box machine-generated text detection benchmark | documents | large parallel corpus + large non-parallel pool (see paper/repo) | human vs machine (+ generator/domain metadata) | multilingual | ACL Anthology paper + official Git repo citeturn0search9turn0search2 |
| SemEval-2024 Task 8 | shared-task benchmark for MGT detection | documents | shared-task splits (multi-track) | Subtasks A/B/C (binary, multi-way generator, boundary) | English + multilingual tracks | Official task list + official Git repo + CodaBench competition page citeturn0search10turn0search3turn0search18 |
| MULTITuDE | multilingual MGT detection benchmark | news texts | 74,081 texts (7,992 human + 66,089 machine) | human vs machine (+ generator info in artefacts) | 11 languages | Zenodo record(s) + paper PDF citeturn1search0turn1search4turn1search12 |
| TweepFake | deepfake tweet detection | tweets | 25,572 tweets (balanced human vs bot-generated) | human vs machine-generated tweets | English (Twitter-like) | Kaggle dataset page + PLOS paper + arXiv citeturn1search1turn1search9turn1search5 |
| HC3 | human vs ChatGPT comparison | Q&A texts | English + Chinese splits (see repo/HF) | human vs ChatGPT | English, Chinese | Official Git repo + Hugging Face dataset card citeturn1search2turn1search14 |
| TuringBench | authorship attribution + human-vs-machine | news articles | 200K samples across 20 labels (human + many generators) | multi-class (generator) + binary | English | ACL paper + official Git repo citeturn1search15turn1search7turn1search3 |

**Botometer integration caveat (important).** Botometer X is explicitly described as an archival-mode system with coverage limited to accounts observed before mid-2023 and scores may not reflect recent activity; and API access is mediated via RapidAPI. This matters for “extended product” integration but is likely irrelevant (or unusable) for synthetic competition IDs. citeturn2search16turn2search15turn2search0  

### Canonical label and instance schema

To reconcile heterogeneous corpora cleanly, define a canonical schema with two primary instance types:

**AccountInstance (bot detection).**
- `account_id` (string), `language_profile` (distribution over languages), `posts` (list of Post), `account_metadata` (optional), `graph_context` (optional)
- `label.account_bot`: {`bot`, `human`, `unknown`}  
- Optional meta-labels: `bot_family` / `botnet_id` (if available) to support LOBO and “unseen bot” tests. LOBO is specifically motivated to test generalisation to unseen bot classes. citeturn2search2turn2search6  

**TextInstance (MGT detection).**
- `text_id`, `text`, `language`, `domain`, `generator_id` (if known), `timestamp` (if known)
- `label.text_origin`: {`human`, `machine`, `mixed`} plus `boundary_index` for mixed-text detection (SemEval Subtask C). citeturn0search3turn0search18turn0search10  

This schema enables a unified “bot-or-not” score as:
- an **account classifier** that can optionally incorporate aggregated MGT-likeness scores computed over the account’s posts (as weak signals due to brittleness under shifts reported by M4). citeturn0search9turn0search7  

## Data preprocessing, storage, and feature modules

### Preprocessing and storage plan (implementation-ready)

**Data lake layout (recommended).**
- `data/raw/<dataset_name>/<version>/...` (original downloaded artefacts)
- `data/interim/<dataset_name>/<version>/...` (parsed normalised JSON/Parquet)
- `data/processed/<task_name>/<split>/...` (model-ready tensors/features)
- `models/<model_name>/<run_id>/...` (weights + configs + metrics)
- `reports/<run_id>/...` (tables, plots, model cards)

**Storage format.**
- Use **Parquet** for tabular feature frames (fast reads, columnar, compression), and **Arrow** or **HF Datasets** for text corpora; store graph edges as Parquet edge lists and optionally convert to PyG/DGL formats for training. TwiBot-22 provides heterogeneous entities/relations and large-scale edges, so efficient formats matter. citeturn0search7turn0search0turn0search4  

**Dataset versioning.**
- Adopt DVC or similar, and record dataset hashes and upstream URLs in dataset cards. This is particularly important for Botometer-related artefacts, where coverage and scoring can change, and for shared-task datasets with evolving versions. citeturn2search16turn0search3  

### Feature extraction modules (with acceptance-friendly outputs)

The MVP should implement “cheap” features first (lexical + temporal + user metadata), then add syntax/semantics and grammar/LM scoring, and finally graph context (if data supports it). TwiBot-22 and Botometer 101 both highlight that richer context can improve detection, but also that operational limits exist (API limits in real platforms; scale limits in graphs). citeturn0search7turn0search20turn2search8  

**Feature module checklist (what to build).**
- Lexical: character/word n-grams; URL/mention/hashtag markers; emoji counts.
- Syntactic: POS n-grams; dependency summaries (optional if noisy).
- Semantic: sentence embeddings; intra-account semantic redundancy.
- Stylometric: readability, punctuation/casing profiles, lexical diversity.
- Temporal/contextual: per-account inter-post times; burstiness; diurnal entropy; reply/retweet ratios (if available); per-account activity z-scores (competition datasets explicitly provide tweet_count and z_score). fileciteturn1file0
- Grammar/perplexity: grammar error counts (LanguageTool-style) and LM scoring (perplexity/pseudo-perplexity) as auxiliary features; treat as weak/shift-sensitive. M4 emphasises that detectors struggle on unseen domains/LLMs and can misclassify machine text as human under shift, so LM-scoring should not be a single point of failure. citeturn0search9turn0search2  

### Sample pseudocode: ingest → canonical schema → per-account aggregation

```python
import json
from collections import defaultdict

def load_competition_dataset(path_posts_users_json: str):
    with open(path_posts_users_json, "r", encoding="utf-8") as f:
        blob = json.load(f)

    posts = blob["posts"]
    users = {u["id"]: u for u in blob["users"]}

    by_author = defaultdict(list)
    for p in posts:
        by_author[p["author_id"]].append(p)

    # Canonical AccountInstances
    accounts = []
    for uid, user_obj in users.items():
        accounts.append({
            "account_id": uid,
            "account_metadata": user_obj,
            "posts": sorted(by_author.get(uid, []), key=lambda x: x["created_at"]),
        })
    return accounts

def featurise_account(account):
    posts = account["posts"]
    meta = account["account_metadata"]

    # Temporal
    ts = [parse_ts(p["created_at"]) for p in posts]
    temporal = temporal_features(ts)

    # Text aggregates
    text_stats = aggregate_text_features([p["text"] for p in posts])

    # Metadata
    meta_feats = {
        "tweet_count": meta.get("tweet_count", None),
        "z_score": meta.get("z_score", None),
        "desc_len": len(meta.get("description", "") or ""),
    }
    return {**temporal, **text_stats, **meta_feats}
```

This matches the competition’s provided structures (posts + users lists, tweet_count and z_score fields, and time-ordered tweets). fileciteturn1file0  

## Modelling, training protocols, and experiments

### Model families to implement (MVP first, then extended)

**MVP (competition-grade, precision-first).**
1. **Classical baselines (fast + controllable).**  
   - Logistic regression or linear SVM on char n-gram TF–IDF + per-account aggregates.  
   - Gradient boosting (e.g., XGBoost/LightGBM) on engineered per-account features (temporal + metadata + text aggregates).  
   These are fast to train, easy to calibrate, and easier to tune for low false positives than end-to-end deep models in short timeframes. Botometer 101 discusses threshold selection and error trade-offs; this is directly relevant because the competition penalty for false positives is severe. citeturn0search20turn2search5turn2search8 fileciteturn1file0  

2. **Transformer classifier (optional in MVP if GPU available).**  
   - Fine-tune a multilingual encoder (e.g., XLM-R) or per-language encoders; then pool tweet embeddings to account-level (mean/attention pooling) and classify. Multilingual track designs in SemEval Task 8 and M4’s multilingual focus support this direction when bilingual detection (English/French) is required. citeturn0search3turn0search9 fileciteturn1file0  

**Extended (general bot ecosystem + research-grade robustness).**
3. **Graph-based GNNs (TwiBot-22 style).**  
   - Implement GCN/GAT baselines and one heterogeneous/relational model (e.g., RGCN/HGT family) for TwiBot-22-like graphs. TwiBot-22 explicitly motivates graph-based detection and provides the largest graph benchmark; BotRGCN is a canonical relational approach. citeturn0search7turn0search4turn2search7turn2search3  

4. **Hybrid ensembles (production-grade).**  
   - Stack calibrated outputs from (a) behaviour/metadata model, (b) text model, (c) MGT-likeness scorer, and optionally (d) graph model (when available) and train a light meta-classifier or use weighted averaging tuned to your utility function. This aligns with a “defence in depth” approach given the known brittleness of any single signal stream under distribution shift (M4) and evolving bots (LOBO motivation). citeturn0search9turn2search2  

5. **Botometer-style tool integration (as an optional module).**  
   - Integrate the official Python client and RapidAPI-backed scoring as a plug-in for real-platform deployments, with explicit warnings about Botometer X archival limitations and coverage gaps. citeturn2search4turn2search16turn2search15  

### Training/validation protocols (what to implement in code)

**Account-level splits (mandatory).** Split by account/user so that tweets from the same account never appear in both train and test, preventing identity/style leakage. This is fundamental for any account-based detector. fileciteturn1file0  

**Dataset-holdout generalisation (competition-focused proxy).** Treat each practice dataset as a “domain”; train on N-1 datasets, test on the held-out dataset; repeat. This approximates the competition’s statement that final data is mostly similar but includes a few new bot algorithms. fileciteturn1file0  

**LOBO tests (extended, and recommended if bot-family labels exist).** Implement Leave-One-Botnet-Out evaluation for bot datasets where bot families/botnets are identified. LOBO is explicitly proposed to evaluate generalisation to unseen bot classes. citeturn2search2turn2search6  

**Time-splits (extended).** Where timestamps are meaningful and datasets span time, evaluate train-on-past/test-on-future; Botometer resources highlight that platform dynamics and tool coverage can change over time, and Botometer X is explicitly limited by collection period. citeturn2search16turn0search20  

**Cross-generator and cross-lingual splits (MGT datasets).**  
- Cross-generator: train without certain generators and test on them (M4/SemEval).  
- Cross-lingual: train on English (and optionally related languages) and evaluate on held-out languages (MULTITuDE/M4). citeturn0search9turn0search3turn1search0turn1search4  

### Hyperparameter grids and experiment templates

**Baselines (recommended grids).**
- TF–IDF char n-grams: n ∈ {3,4,5}; min_df ∈ {2,5}; max_features ∈ {100k, 300k}.  
- Logistic regression: C ∈ {0.25, 0.5, 1, 2, 4}; class weights tuned to utility.  
- Gradient boosting: max_depth ∈ {3,5,7}; learning_rate ∈ {0.03, 0.1}; n_estimators ∈ {200, 800}; subsample ∈ {0.7, 1.0}.  

**Transformers (practical grids).**
- Encoder: XLM-R-base (bilingual) or language-specific encoders (if chosen). SemEval Task 8 explicitly supports monolingual and multilingual tracks; M4 is multilingual and multi-domain. citeturn0search3turn0search9  
- Fine-tuning: lr ∈ {1e-5, 2e-5, 5e-5}; batch ∈ {16, 32}; epochs ∈ {2, 4}; max_seq_len ∈ {128, 256}.  
- Aggregation to account-level: mean pooling vs attention pooling vs “last K tweets” truncation for runtime predictability.

**Threshold selection tuned to competition utility (important).**  
Competition scoring is: +2 TP, -2 FN, -6 FP. fileciteturn1file0  
If your model outputs calibrated probabilities \(p = P(\text{bot} \mid x)\), the expected-score-optimal decision rule (label “bot” if beneficial) yields an approximate threshold of \(p > 0.6\) under these payoffs (because choosing “bot” vs “not-bot” changes expected score by \(-6 + 10p\)). This should be verified empirically by maximising score on validation folds, but it gives a principled starting point. fileciteturn1file0  

### Experiment matrix table (models × datasets × metrics)

This matrix is designed so you can implement it as a single YAML-driven experiment runner (e.g., Hydra) and produce comparable reports.

| Model family | Datasets (priority) | Primary metrics | Required protocols |
|---|---|---|---|
| Feature baseline (LR/SVM) | Competition practice sets; TweepFake (tweet-level auxiliary); TwiBot-22 “text-only” subset | Competition score; PR-AUC; ROC-AUC; calibration (ECE/Brier) | Account splits; dataset-holdout generalisation fileciteturn1file0 |
| Boosted trees | Competition practice sets; TwiBot-22 metadata/text features | Competition score; PR-AUC; FP rate at fixed recall | Account splits; threshold tuned to utility fileciteturn1file0 |
| Transformer (account pooling) | Competition practice sets (EN/FR); MULTITuDE/M4 for MGT module pretraining | Competition score; F1; ROC-AUC; calibration | Account splits; cross-lingual tests if bilingual citeturn0search9turn1search0 fileciteturn1file0 |
| Graph GNN (extended) | TwiBot-22; TwiBot-22 benchmark suite | Accuracy/F1; ROC-AUC; scalability metrics | LOBO (if bot families available); time-split where feasible citeturn0search7turn2search2 |
| Hybrid ensemble | Competition + TwiBot-22 + M4/MULTITuDE | Utility + calibration + robustness under shift | Cross-domain + cross-generator + paraphrase/cyborg tests citeturn0search9turn1search12 |

## Evaluation, monitoring, and robustness testing

### Evaluation metrics (implementation requirements)

You requested: accuracy, F1, ROC-AUC, PR-AUC, calibration, drift detection. Implement these consistently across all tasks:

- **Competition utility score** (must-have for MVP): +2 TP, -2 FN, -6 FP summed over accounts. fileciteturn1file0  
- **PR-AUC** (preferred with rare bots) and **ROC-AUC** (threshold-independent).  
- **Calibration**: ECE and Brier score; calibrate with Platt scaling or isotonic regression on validation folds. Botometer guidance explicitly discusses choosing thresholds according to acceptable error trade-offs, which presupposes meaningful score calibration. citeturn0search20turn2search5  

### Drift detection and monitoring (extended deployment)

For deployment beyond the competition:
- Monitor feature distribution drift (population stability index or KL divergence on key features) and decision-rate drift (fraction flagged as bots per day/topic/language).  
- Monitor calibration drift (ECE over rolling windows).  
- Track language mix drift, since multilingual changes materially affect detectors; MULTITuDE and M4 are explicitly built to measure multilingual generalisation and show detectors struggle under unseen settings. citeturn1search0turn0search9  

### Adversarial and robustness tests (what to implement)

**Paraphrase attacks (text-level and account-level).** Generate paraphrases of tweets (rule-based synonym replacement for MVP; LLM paraphrasing in extended settings) and measure score stability. SemEval Task 8 includes mixed-text and multilingual tracks explicitly because naive detectors can fail under such transformations. citeturn0search3turn0search18  

**Cyborg / human-bot mixes.** Construct accounts with a blend of human texts and machine-generated texts (or bot-like timing but human text) and verify that false positive rates remain bounded—this is crucial because the competition scoring punishes false positives heavily. fileciteturn1file0  

**Watermark / white-box tests (optional extended).** If you control the generator or have token-probability access, evaluate watermark detection and likelihood-based tests; otherwise treat as out-of-scope for the competition and remain in black-box mode, consistent with M4/SemEval Task 8 framing. citeturn0search9turn0search3  

## Implementation plan, deliverables, and timeline

### Development pipeline (Mermaid flowchart)

```mermaid
flowchart TD
A[Decide scope & open decisions\n(languages, deployment, latency)] --> B[Acquire datasets & tools\n(TwiBot-22, M4, SemEval-2024, MULTITuDE,\nTweepFake, HC3, TuringBench, competition sets)]
B --> C[Parse & normalise\ncanonical schema + versioning]
C --> D[Feature modules\nlexical/syntactic/semantic/stylometric/\ntemporal + grammar/LM scoring]
D --> E[Train models\nbaselines → transformers → graph GNNs → ensembles]
E --> F[Evaluation harness\nutility score + AUCs + calibration\nLOBO/time/cross-lingual/cross-generator]
F --> G[Robustness tests\nparaphrase + cyborg mixes + OOD]
G --> H[Package & deploy\nCLI + batch + (optional) API]
H --> I[Monitoring & model cards\nreproducibility + drift checks]
```

This structure aligns: TwiBot-22 motivates graph-based evaluation for bot detection; M4/SemEval emphasise multi-domain/multi-generator/multilingual evaluation for MGT detection. citeturn0search7turn0search9turn0search3  

### Chart: dataset sizes for the prioritised corpora

(Headline sizes taken from the official pages/papers cited earlier.)

```mermaid
xychart-beta
title "Headline dataset sizes (accounts or texts)"
x-axis ["TwiBot-22(users)","M4(parallel texts)","MULTITuDE(texts)","TuringBench(texts)","TweepFake(tweets)"]
y-axis "Count" 0 --> 1000000
bar [1000000,147895,74081,200000,25572]
```

TwiBot-22 size is stated in the benchmark paper; MULTITuDE and TweepFake sizes are stated in their dataset pages/papers; TuringBench size is stated in the ACL paper; M4’s scale is described in the ACL paper and official repo. citeturn0search7turn1search0turn1search9turn1search15turn0search9turn0search2  

### Ordered task checklist (MVP first, extended second)

Effort estimates are approximate person-days for a small team (Data Engineer, ML Engineer, Researcher, DevOps). Dependencies reference earlier task IDs. Acceptance criteria are written so tasks can be closed objectively.

| Priority | Task ID | Owner | Task | Effort (pd) | Depends on | Deliverable | Acceptance criteria | Key risks & mitigations |
|---|---:|---|---|---:|---|---|---|---|
| MVP | T1 | Researcher | Confirm competition requirements and scoring utility; define optimisation target and thresholding strategy | 0.5 | – | “Requirements & objective” doc | Doc includes scoring (+2/-2/-6), output format, language plan, decision log | Risk: optimising wrong metric → mitigate by implementing utility score early fileciteturn1file0 |
| MVP | T2 | Data Engineer | Implement loaders for competition dataset format (posts&users JSON + bots list for practice) | 1 | T1 | `load_competition_dataset()` + unit tests | Parses fields; produces canonical AccountInstances; handles missing fields; tests pass | Risk: schema drift → mitigate by schema validation and robust defaults fileciteturn1file0 |
| MVP | T3 | ML Engineer | Implement evaluation harness: competition utility score + PR-AUC/ROC-AUC/F1 + confusion matrix | 1 | T2 | `evaluate.py` producing JSON/CSV metrics | Reproduces utility score on practice sets; supports threshold sweep | Risk: metric mismatch → mitigate with golden-file tests fileciteturn1file0 |
| MVP | T4 | Data Engineer | Build preprocessing pipeline: normalisation (URLs/mentions tokens), language filtering, per-account timeline ordering | 1 | T2 | `preprocess.py` + cached artefacts | Deterministic outputs; runtime bounded; logs counts; supports EN/FR separation | Risk: over-cleaning removes signal → mitigate by ablation toggles fileciteturn1file0 |
| MVP | T5 | ML Engineer | Feature module v1: temporal + metadata + simple lexical aggregates (counts, ratios) | 1.5 | T4 | `features_v1.parquet` + feature docs | Features computed for all accounts; no NaN explosions; feature stats report | Risk: FP spikes from activity features → mitigate with calibration + threshold control fileciteturn1file0 |
| MVP | T6 | ML Engineer | Train Baseline A: logistic regression on TF–IDF char n-grams (account-pooled) | 1.5 | T4,T3 | `baseline_lr.pkl` + run report | Beats naive heuristic; stable across folds; produces calibrated probabilities | Risk: leakage via split errors → mitigate with account-level split enforcement |
| MVP | T7 | ML Engineer | Train Baseline B: gradient boosting on engineered per-account features | 1.5 | T5,T3 | `baseline_gbdt.pkl` + run report | Competitive utility score; interpretable feature importance; threshold tuned | Risk: overfit to dataset artefacts → mitigate with dataset-holdout evaluation fileciteturn1file0 |
| MVP | T8 | Researcher | Implement generalisation protocol: dataset-holdout (train on N-1 practice sets test on held-out) | 1 | T3,T6,T7 | `cv_protocols.py` + report | Each held-out set evaluated; performance variance quantified | Risk: hidden bot families → mitigate by clustering bot behaviours and stress testing fileciteturn1file0 |
| MVP | T9 | ML Engineer | Calibration + threshold selection to maximise utility (grid over thresholds; isotonic/Platt) | 1 | T6,T7,T3 | `calibration.pkl` + chosen operating point | Demonstrably improves utility vs default 0.5 threshold; FP rate controlled | Risk: calibration overfits → mitigate with nested CV |
| MVP | T10 | DevOps | Package CLI: `detect_bots --input dataset.posts&users.json --lang en --out team.detections.en.txt` | 1 | T2,T9 | runnable CLI + README | Produces correct filename format and one-ID-per-line output | Risk: last-minute IO bugs → mitigate with end-to-end “smoke test” scripts fileciteturn1file0 |
| MVP | T11 | Researcher | Robustness tests v1: cyborg mixes (mix bot-like timing with human text) and basic paraphrase noise | 1 | T3,T9 | robustness notebook + metrics | Utility and FP rate do not collapse under perturbations | Risk: brittle text features → mitigate by shifting weight to temporal/metadata in ensemble |
| MVP | T12 | DevOps | Reproducibility pack: pinned env, run scripts, deterministic seeds, CI smoke tests | 1 | T10 | `requirements.lock`, CI workflow | Fresh clone runs training + inference successfully (within time bound) | Risk: dependency breakage → mitigate with lockfiles and CI gating |
| Extended | T13 | Data Engineer | Acquire and ingest TwiBot-22 (graph + text + metadata) into canonical storage | 2 | T2 | TwiBot-22 normalised artefacts | Loader supports large scale; basic integrity checks pass | Risk: scale/memory → mitigate with streaming + columnar formats citeturn0search7turn0search0 |
| Extended | T14 | ML Engineer | Implement GNN baselines (GCN/GAT) and one relational/hetero model; training harness | 4 | T13,T3 | GNN training code + reports | Matches published trend that graph models are strong; runs at chosen scale | Risk: compute cost → mitigate with sampling, mini-batch training, smaller graphs citeturn0search7turn2search7 |
| Extended | T15 | Data Engineer | Acquire and ingest M4, SemEval Task 8, MULTITuDE into canonical text schema | 2 | T2 | normalised MGT corpora | Correct splits, labels, language tags; dataset cards | Risk: licence/split confusion → mitigate by following official repos citeturn0search2turn0search3turn1search0 |
| Extended | T16 | ML Engineer | Implement MGT detector module (XLM-R/transformer) + aggregate to account-level features | 3 | T15,T5 | `mgt_score.py` + integrated features | Adds signal without increasing FP materially on bot task | Risk: brittleness under shift (M4) → mitigate by treating as weak feature + OOD checks citeturn0search9 |
| Extended | T17 | Researcher | Implement LOBO evaluation where bot-family/botnet labels exist | 2 | T13,T14 | LOBO report | Clear generalisation metrics; identifies failures on unseen bot classes | Risk: missing bot-family labels → mitigate with proxy partitions where possible citeturn2search2turn2search6 |
| Extended | T18 | ML Engineer | Build hybrid ensemble and utility-aware training (cost-sensitive loss / decision-theoretic thresholding) | 3 | T14,T16,T9 | ensemble model + tuned policy | Improves robustness and utility across datasets | Risk: ensemble complexity → mitigate with strict ablations and simple stacker |
| Extended | T19 | DevOps | Optional Botometer integration module (RapidAPI + python client) + caching layer | 2 | T10 | `botometer_adapter.py` | Works on real accounts; handles rate limits, caching, and archival caveats | Risk: coverage gaps / archival limitations → mitigate with explicit warnings and fallbacks citeturn2search4turn2search16turn2search0 |
| Extended | T20 | DevOps | Deployment packaging: batch runner + optional API service + monitoring dashboards | 4 | T18 | deployable artefacts | Meets latency/throughput targets (once decided); logs drift and calibration | Risk: latency unknown → mitigate by measuring and documenting performance envelopes |

### Milestones and deliverables (date-aware)

Because the attached competition timeline is explicit (build window March 27–April 4, final datasets released April 4 at 12:00 PM EST, submission at 1:00 PM EST), the MVP schedule must compress into a one-week sprint. fileciteturn1file0

**MVP sprint (competition-grade).**
- March 28–29, 2026: T1–T4 (requirements, loaders, evaluation, preprocessing). fileciteturn1file0  
- March 30–April 1, 2026: T5–T9 (features, baselines, generalisation protocol, calibration/thresholding).  
- April 2–3, 2026: T10–T12 (CLI packaging, robustness checks, reproducibility/CI).  
- April 4, 2026 (before 12:00 PM EST): final “dry run” rehearsal; after release, run CLI on evaluation dataset and submit detection file(s) with correct naming and repo link. fileciteturn1file0  

**Extended roadmap (research-to-product, indicative 6–10 weeks).**
- Weeks 1–2: TwiBot-22 ingestion + first graph baselines (T13–T14). citeturn0search7  
- Weeks 3–4: MGT corpora ingestion + detector module (T15–T16). citeturn0search9turn1search0turn0search3  
- Weeks 5–6: LOBO + hybrid ensembles + robustness harness (T17–T18). citeturn2search2  
- Weeks 7–10: deployment + monitoring + optional Botometer adapter (T19–T20). citeturn2search4turn2search16turn2search15  

### Required “links bundle” (papers/datasets/tools)

Per your request, these are provided as raw URLs (in code blocks).

```text
Competition guidelines (uploaded PDF): (local file) /mnt/data/Bot or Not Competition.pdf

TwiBot-22 website: https://twibot22.github.io/
TwiBot-22 GitHub: https://github.com/luoundergradxjtu/twibot-22
TwiBot-22 NeurIPS paper PDF: https://papers.neurips.cc/paper_files/paper/2022/file/e4fd610b1d77699a02df07ae97de992a-Paper-Datasets_and_Benchmarks.pdf

Botometer X: https://botometer.osome.iu.edu/
Botometer X FAQ: https://botometer.osome.iu.edu/faq
Botometer API page: https://botometer.osome.iu.edu/apipage
Botometer Pro on RapidAPI: https://rapidapi.com/OSoMe/api/botometer-pro
Botometer python client: https://github.com/osome-iu/botometer-python
Botometer 101 (paper PDF): https://arxiv.org/pdf/2201.01608

M4 (GitHub): https://github.com/mbzuai-nlp/M4
M4 (EACL paper page): https://aclanthology.org/2024.eacl-long.83/

SemEval-2024 Task 8 (GitHub): https://github.com/mbzuai-nlp/SemEval2024-task8
SemEval-2024 Tasks list: https://semeval.github.io/SemEval2024/tasks.html
SemEval Task 8 on CodaBench: https://www.codabench.org/competitions/1752/

MULTITuDE (Zenodo): https://zenodo.org/records/10013755
MULTITuDE paper PDF: https://pike.psu.edu/publications/emnlp23-multitude.pdf

TweepFake (Kaggle): https://www.kaggle.com/datasets/mtesconi/twitter-deep-fake-text
TweepFake (PLOS paper): https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0251415

HC3 (GitHub): https://github.com/Hello-SimpleAI/chatgpt-comparison-detection
HC3 (Hugging Face): https://huggingface.co/datasets/Hello-SimpleAI/HC3

TuringBench (GitHub): https://github.com/AdaUchendu/TuringBench
TuringBench (ACL paper PDF): https://aclanthology.org/2021.findings-emnlp.172.pdf

LOBO evaluation paper (arXiv PDF): https://arxiv.org/pdf/1809.09684
BotRGCN (arXiv): https://arxiv.org/abs/2106.13092
```

