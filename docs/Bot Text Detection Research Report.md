# Bot Text Detection Research Report

## Executive summary

Bot text detection is best treated as a **multi-problem space** rather than a single binary classifier: (a) **social-bot author detection** (is an account automated?) and (b) **machine-generated text detection** (is a passage written by an LLM?), with overlapping but non-identical signals, datasets, and failure modes. Two anchor works that collectively set the modern baseline are the **Botometer practicum** (tool-centric, feature-engineering + operational guidance) and the **TwiBot-22 benchmark paper** (dataset-centric, large-scale evaluation across feature/text/graph methods). citeturn4view1turn3view3

The strongest empirical theme across contemporary bot-detection benchmarks is that **context matters**: purely text-based models can perform well on some datasets, but **graph/relational and behaviour/temporal signals** often dominate on realistic Twitter-like ecosystems. In TwiBot-22’s benchmarking, the authors report that the **top graph-based models (on average) exceed the global average of all baselines** by sizeable margins on TwiBot-20 and TwiBot-22, and they highlight persistent generalisation gaps. citeturn10view3turn11view4

For LLM-generated text detection, the literature converges on a parallel conclusion: detectors frequently overfit to **domain-, generator-, and time-specific artefacts**. The M4 benchmark explicitly studies cross-domain/cross-generator/cross-lingual settings and finds detectors struggle when faced with unseen conditions; the SemEval machine-generated text shared task operationalises these challenges into standardised subtasks. citeturn15view0turn8search16turn12view3

Three design parameters are **underspecified** and should be treated as first-class requirements because they constrain both modelling and evaluation: (i) **target language(s)** (monolingual English vs multilingual), (ii) **deployment constraints** (on-device vs server, privacy rules, access to account metadata/graphs), and (iii) **acceptable latency/throughput** (real-time scoring vs offline batch). These trade-offs are central in practice because production tools (e.g., Botometer variants and Botometer X) explicitly balance signal richness against API limits and scalability, and they can be limited when faced with newer LLM-assisted bots. citeturn4view3turn18search8turn18search11

## Problem definition and threat model

**What “bot text detection” can mean in practice.** In social platforms, detection commonly targets the **author/account** rather than a single message: a detector processes recent posts plus metadata/behavioural traces and outputs a “bot-likeness” score (e.g., Botometer family). citeturn4view0turn4view1turn18search11 In contrast, in LLM-generated text detection the unit is often **a document or passage**, with subtasks including binary human-vs-machine classification, generator attribution, and mixed-text boundary localisation (as in SemEval Task 8). citeturn12view3turn8search16

**Threat models.** A useful split is between **black-box** detection (only text is available) and **white-box** detection (access to model internals such as token probabilities or watermarks). M4 frames this distinction and focuses primarily on black-box settings as the operationally common case. citeturn15view0turn15view1 For social-bot detection, a parallel split is whether you can access **account metadata + network structure** (graph-aware) or only the text stream (text-only / content-only). TwiBot-22 strongly motivates graph-based detection precisely because many newer bots aim to appear “normal” at the text level. citeturn3view3turn10view3

**Adversary capabilities that matter for evaluation.** Modern adversaries can (a) paraphrase to evade text detectors, (b) blend human-written and machine-generated segments, (c) use human-in-the-loop “cyborg” operation, and (d) steal or recycle human-authored content to look linguistically normal. The TwiBot-22 paper explicitly notes the “dilution” tactic—interspersing malicious content with benign or stolen posts—weakening pure text methods. citeturn3view3 For LLM detectors, paraphrasing attacks can collapse detection accuracy in controlled studies (e.g., DIPPER-style paraphrasing), which is why robustness-oriented protocols are now considered necessary rather than optional. citeturn6search13turn6search25

## Feature signals for bot text detection

A rigorous system typically engineers features in **groups** and validates them with ablations. The table below provides a practical taxonomy aligned to your requested categories, and it distinguishes signals that are primarily useful for (A) **social-bot author detection** vs (B) **machine-generated text detection** (often LLM-driven), acknowledging overlap.

### Feature family comparison table

| Feature type | Examples | Extraction method (practical) | Expected discriminative power | Key caveats |
|---|---|---|---|---|
| Lexical | character n-grams, word n-grams, token frequency, hashtag/URL/mention rates, emoji frequency | TF–IDF over char/word n-grams; regex counts for URLs/@/#; tokenisation + counts | High for template/spam bots; medium for sophisticated bots; medium for LLM text (varies by sampling) | Topic leakage and domain bias are common; normalisation choices can remove signal citeturn4view1turn6search1turn15view1 |
| Syntactic | POS-tag n-grams, dependency patterns, function-word profiles, sentence length variance | POS tagging + POS n-grams; dependency parsing; function word histograms | Medium; often robust across topics; useful for stylistic profiling and some bot types | Parser accuracy drops on noisy social text and multilingual inputs; can be gamed by paraphrasing citeturn17view1turn6search13 |
| Semantic | sentence embeddings, topic mixtures, coherence/entailment signals, repetition in embedding space | Transformer embeddings (mean/CLS pooling); topic models; cosine similarity across posts | Medium for coordination/template reuse; medium for LLM text vs human in some domains | Semantic similarity can be high for humans in narrow tasks; embeddings encode topical confounds citeturn15view0turn11view2 |
| Stylometric | readability indices, lexical diversity (TTR/MTLD), punctuation style, casing patterns | Readability libraries; diversity metrics; punctuation/case ratios | Medium for author profiling and older bot types; sometimes weak for high-quality LLM outputs | Modern LLMs can mimic high-level style easily; stylometry is sensitive to preprocessing citeturn7view0turn20view1turn6search1 |
| Temporal/contextual | inter-post time stats, burstiness, diurnal patterns; reply/retweet ratios; conversation position | timestamp deltas; Fourier/entropy features; graph measures on reply/mention networks | High for automation at account level (particularly when text is human-like) | Requires metadata; platform API and privacy constraints can block access; “scheduled human” can resemble bots citeturn4view1turn2search4turn20view0 |
| Graph/relational (contextual) | follower/following structure; heterogeneous entity relations (user–tweet–hashtag–list); neighbourhood homophily | GNN-ready graph construction; node/edge typing; relational aggregation | High on Twitter-like benchmarks where graph is available | Graph access is often restricted; vulnerable to graph adversarial manipulation; heavy compute at scale citeturn9view0turn10view3turn11view4 |

### Grammar and scoring approaches

**Language-model scoring and perplexity.** Token probability statistics (and derivatives) are a long-running approach to detect generated text. GLTR operationalises this by visualising token rank/probability patterns from a language model; it was explicitly designed as an assistive tool and demonstrated improved human detection rates in controlled studies. citeturn1search5turn1search33 Perplexity and log-likelihood features are useful but brittle: their discriminative value depends on (i) domain match between scoring LM and test distribution, (ii) decoding strategy, and (iii) text length, with evidence that these factors substantially affect detector accuracy. citeturn6search1turn17view0

**Curvature-based scoring (DetectGPT family).** DetectGPT reframes detection as identifying passages that sit in characteristic curvature regions of a source model’s log-probability function, achieving large AUROC gains over earlier zero-shot baselines in the paper’s experiments, and Fast-DetectGPT proposes an efficient curvature variant. citeturn1search16turn1search36 These methods are primarily white-box or “model-relative” (they assume access to scoring by the suspected generator or a close proxy), which can be operationally restrictive for adversarial settings. citeturn15view0turn1search16

**Grammar-checker scores and error patterns.** A practical (but often underestimated) feature channel is explicit grammar/spelling diagnostics: counts of spelling or grammar errors, or aggregated “quality” scores from checkers such as LanguageTool. A recent shared-task system (ICON 2024) explicitly used spelling/grammar error counts, readability, stop-word and lexical uniqueness features alongside transformer modelling. citeturn7view0turn7view0 However, the discriminative direction is not stable: older spambots may be ungrammatical, while modern LLM-driven bots can be highly grammatical—so grammar-check features should be treated as **weak signals that need calibration per domain and language**. citeturn18search8turn6search1

## Modelling approaches and prior work

The research landscape can be organised by how much context the model consumes (single text vs timeline vs graph) and whether it relies on hand-engineered features or representation learning.

### Method families and what they require

| Method family | Typical inputs | Canonical examples in the literature | Strengths | Common failure modes |
|---|---|---|---|---|
| Classical ML on engineered features | text features; optionally metadata/temporal features | Random Forest used in Botometer; stylistic-feature RF/SVM baselines in PAN-style tasks citeturn4view0turn20view1 | Fast, interpretable, works well on template/behavioural bots | Weak under distribution shift; feature leakage; multilingual brittleness if feature design is language-specific citeturn4view0turn6search10 |
| Deep learning (sequence models) | post text + optionally metadata | Contextual LSTM combining tweet text with metadata for tweet-level and account-level bot detection citeturn6search3turn6search7 | Learns nonlinear text patterns with limited feature engineering | Overfits datasets; performance depends on training diversity; expensive inference for long contexts citeturn19search0turn6search3 |
| Transformer-based text classifiers | post-level text or document-level text | RoBERTa/T5 baselines in TwiBot-22; RoBERTa/ELECTRA/XLM-R detectors in M4 citeturn11view2turn15view0turn13view0 | Strong general representation learning; adaptable to multilingual via XLM-R | Vulnerable to paraphrase and prompt/task shift; requires careful evaluation across time/topics citeturn6search0turn6search13turn16view0 |
| Graph-based / heterogeneous GNNs | user–user edges; user–tweet edges; heterogeneous entities | GCN/GAT/HGT/RGT/BotRGCN evaluated on TwiBot-22; top models on TwiBot-20/22 tend to be graph-based citeturn11view4turn10view3turn9view0 | Strong on coordinated/relational bots; captures neighbourhood context | Needs graph access; scalability and memory constraints; susceptible to graph adversarial actions citeturn10view3turn18search26 |
| Tool-based hybrid scoring | pre-trained tool outputs + optional local model | Botometer V4 (RF + ESC ensemble); BotometerLite / Botometer X for scalable scoring citeturn4view0turn4view3turn18search11 | Operational maturity; ready-made baseline; behaviour-rich signal | False positives and language issues; transient scores; limited ability to detect new LLM-supercharged bots citeturn6search10turn4view2turn18search8 |

### What “state of the art” looks like on a major benchmark

TwiBot-22’s Table 2 reports accuracies for many baselines; representative values on **TwiBot-22** show graph-aware models outperforming text-only baselines, while some tool-based scores can underperform when directly treated as classifiers in that evaluation setup. citeturn11view2turn11view4

```mermaid
xychart-beta
title "Representative model accuracy on TwiBot-22 (reported)"
x-axis ["Botometer","RoBERTa","T5","SGBot","GCN","GAT","BotRGCN"]
y-axis "Accuracy (%)" 0 --> 85
bar [49.9,72.1,72.1,75.1,78.4,79.5,79.7]
```

The values above are taken from the TwiBot-22 benchmark results (accuracy on the TwiBot-22 column). citeturn11view2turn11view4

### Generalisation and robustness lessons from prior work

A recurring finding is that **high in-dataset accuracy does not imply robustness**. LOBO-style evaluation (“Leave One Botnet Out”) was proposed to test generalisation to unseen bot classes, demonstrating that classifiers trained on known botnets may fail on novel ones—even when trained on large datasets. citeturn19search4turn19search0 This aligns with TwiBot-22’s emphasis on generalisation studies and the observation that performance on TwiBot-22 is, on average, lower than on TwiBot-20, consistent with a harder, more realistic benchmark. citeturn10view3turn11view4

For LLM-generated text detection, distribution shift is equally central: dedicated analyses show models can overfit to irrelevant cues, and paraphrasing can sharply reduce detector performance without changing semantics. citeturn6search12turn6search13turn16view0

## Datasets and annotation schemas

This section catalogues datasets that are widely used, have reputable hosting (academic repositories, GitHub, Zenodo, Kaggle), and cover (i) account-level bot detection, (ii) machine-generated text detection, (iii) multilingual and conversation/timeline contexts.

### Dataset comparison table

| Dataset | Task focus | Unit | Size (headline) | Labels | Languages | Context level | Access / hosting |
|---|---|---:|---:|---|---|---|---|
| TwiBot-22 | social-bot detection with heterogeneous graph | users/tweets | 1,000,000 users; 88,217,457 tweets; 170,185,937 edges | bot vs human | Twitter (mixed; not purely English) | timeline + graph | Project site + GitHub repo; access via request citeturn9view0turn12view1turn12view0 |
| TwiBot-20 | social-bot detection (large sample; partial labels) | users/tweets | 229,573 users; 33,488,192 tweets; 11,826 labelled users noted as subset | bot vs human | Twitter (mixed) | timeline + limited graph | GitHub repo; access via request citeturn0search17turn9view0turn12view2 |
| Cresci-2017 (as used in TwiBot-22 framework) | social spambots + fake followers | users/tweets | 14,368 users; 6,637,615 tweets | bot vs human (multiple bot groups) | Twitter (primarily EN/IT mixture in sources) | timeline | Available via bot-dataset collections cited by benchmarks citeturn9view0turn2search5 |
| Midterm-18 | election-related Twitter bot benchmarks | users | 50,538 users | bot vs human | Twitter | account-level | Included in TwiBot-22 benchmark suite citeturn9view0 |
| Botometer-feedback-2019 | Botometer feedback-labelled accounts | users | 518 users | bot vs human | Twitter | account-level | Included in TwiBot-22 benchmark suite; also listed in Botometer training datasets citeturn9view0turn4view1 |
| PAN 2019 Author Profiling (bots + gender) | bot vs human from “Twitter feeds” | feeds | 100 tweets per author; balanced bot/human; EN+ES tracks | bot vs human (+ gender for humans) | English, Spanish | conversation/timeline (feed) | PAN site / Zenodo record citeturn2search18turn2search22turn20view1 |
| M4 | black-box machine-generated text detection | texts | ~147,895 parallel human–machine examples (+ 10M+ non-parallel human pool) | binary + generator/domain metadata | Arabic, Bulgarian, Chinese, English, Indonesian, Russian, Urdu | document + domain metadata | ACL paper + GitHub citeturn16view0turn16view4turn15view0 |
| SemEval 2024 Task 8 / M4 extension | shared-task machine-generated detection | texts | multilingual test sets; subtasks A/B/C | human vs machine; generator class; boundary | English, Arabic, German, Italian (+ tracks) | document + tasks | official GitHub + ACL task paper citeturn12view3turn8search16turn8search0 |
| MULTITuDE | multilingual machine-generated detection | texts | 74,081 texts (7,992 human + 66,089 machine) | binary + generator label field | 11 languages | document | Zenodo + paper citeturn12view4turn8search1 |
| TuringBench | authorship attribution + human-vs-machine | articles | 10K human news + 19 generators → 200K articles, 20 labels | human/machine + generator attribution | English (primarily) | document | ACL paper + GitHub citeturn17view0turn0search19 |
| TweepFake | deepfake tweets posted by bots | tweets | 25,572 tweets; bots imitate humans; multiple generator types (incl. GPT‑2, RNN, LSTM, Markov) | bot-generated vs human | English (Twitter-like) | short-text | PLOS paper + Kaggle citeturn14search9turn14search1turn14search5 |
| HC3 | human vs ChatGPT Q&A corpus | Q&A | “nearly 40K” Q&A pairs (EN+ZH) | human vs ChatGPT | English, Chinese | Q&A context | GitHub + HF datasets referenced in survey papers citeturn15view0turn1search3turn1search11 |

### Dataset size visualisations

**Social-bot detection (users).** Values are drawn from TwiBot-22’s dataset statistics table (nine datasets). citeturn9view0

```mermaid
xychart-beta
title "Social-bot benchmarks: number of users"
x-axis ["B-F-19","C-R-19","G-17","C-15","C-17","C-S-18","M-18","TwiBot-20","TwiBot-22"]
y-axis "Users" 0 --> 1000000
bar [518,693,2484,5301,14368,13276,50538,229580,1000000]
```

**Machine-generated text detection (texts/articles).** Values are taken from the cited dataset pages/papers. citeturn16view0turn12view4turn17view0turn14search1turn7view0

```mermaid
xychart-beta
title "MGT benchmarks: number of texts (headline sizes)"
x-axis ["TweepFake","MULTITuDE","M4-parallel","SemEval-2024(approx total)","TuringBench"]
y-axis "Texts / Articles" 0 --> 210000
bar [25572,74081,147895,159029,200000]
```

### Annotation schemas in practice

**Binary labels** (bot vs human; machine vs human) remain the dominant schema because they are operationally simple and align with standard moderation pipelines. citeturn12view3turn4view0 **Multi-class labels** are increasingly important in machine-generated text detection (generator attribution) and in bot research (bot type families, coordinated campaign categories). SemEval Task 8 includes both binary and multi-way generator classification, and MULTITuDE exposes both a binary label and a generator identifier field. citeturn12view3turn12view4

**Conversation/timeline annotation** is crucial when the unit is a feed rather than a single post. PAN 2019 explicitly defines the instance as a “Twitter feed” with 100 tweets per author, and TwiBot-20/TwiBot-22 package recent tweets per user plus graph relations for community-aware approaches. citeturn20view1turn12view2turn9view0

**Weak supervision and expert calibration** are increasingly used to scale labels: TwiBot-22 combines expert annotation on a subset with weak-supervision labelling and reports improved annotation quality compared to earlier benchmarks. citeturn9view0turn10view2

### Practical “links” bundle (official pages)

The report’s citations are clickable, but for convenience the main dataset hubs are listed below as plain URLs (per your request):

```text
TwiBot-22 project: https://twibot22.github.io/
TwiBot-22 GitHub: https://github.com/luoundergradxjtu/twibot-22
TwiBot-20 GitHub: https://github.com/bunsenfeng/twibot-20
M4 dataset GitHub: https://github.com/mbzuai-nlp/M4
SemEval-2024 Task 8 GitHub: https://github.com/mbzuai-nlp/SemEval2024-task8
MULTITuDE (Zenodo): https://zenodo.org/records/10013755
TuringBench GitHub: https://github.com/AdaUchendu/TuringBench
TweepFake (Kaggle): https://www.kaggle.com/datasets/mtesconi/twitter-deep-fake-text
Botometer X: https://botometer.osome.iu.edu/
```

## Evaluation metrics, protocols, and pitfalls

### Metrics to report (with rationale)

Bot detection benchmarks commonly report **accuracy** (e.g., TwiBot-22’s main table) and often pair it with **F1** when class imbalance or bot rarity makes accuracy misleading. citeturn11view4turn10view0 For machine-generated text detection, shared tasks regularly report accuracy, precision, recall, F1 across tracks and languages (SemEval-style settings), and benchmark papers emphasise cross-setting evaluation. citeturn8search16turn15view0

For rigorous work, the following is a minimal metric suite:
- **Accuracy** (comparability with many papers and benchmarks). citeturn11view4turn15view0  
- **Precision/Recall/F1** (especially when false positives are costly). citeturn15view0turn6search10  
- **ROC-AUC / PR-AUC** (recommended for threshold analysis and imbalanced classes; widely used in bot literature and Botometer reporting). citeturn4view0turn6search3  
- **Calibration metrics** (Brier score / ECE) and **threshold stability** if deploying scores operationally, because tool outputs can be misinterpreted as probabilities and can drift over time. citeturn4view2turn4view0turn19search14  

### Training/validation protocols that avoid common leakage

**Account-level splits (prevent author leakage).** If multiple posts per user exist, random post-level splits leak author style. Benchmarks like TwiBot-22 standardise splits at the dataset level for fair baseline comparison. citeturn10view2turn9view0

**Time-based splits (drift realism).** Bots and LLMs evolve; evaluations that train on earlier periods and test on later periods better approximate deployment. M4 explicitly includes “time domain” evaluation considerations and discusses keeping the dataset up to date as LLMs evolve. citeturn13view0turn16view0turn15view0

**Cross-domain and cross-generator tests (robustness).** Machine-generated text detectors vary strongly depending on domain and generator; M4’s design and SemEval subtasks were created specifically to pressure-test generalisation. citeturn15view0turn12view3turn16view0

**Leave-One-Botnet-Out (LOBO) and related stress tests.** For social bots, “LOBO” explicitly evaluates generalisation to unseen bot classes and is widely cited as a remedy to overly optimistic evaluations. citeturn19search4turn19search12

### Pitfalls you should expect (and design around)

**False positives, language mismatch, and score misuse.** Automatic bot detection tools can produce false positives, especially cross-lingually; this is well documented in social science critiques. citeturn6search10turn6search2 Botometer itself warns that some language and sentiment features are English-based and provides language-independent scoring; this matters if you operate outside English. citeturn4view0turn4view1

**Adversarial evolution (“arms race”).** The social-spambot literature demonstrates that sophisticated spambots can evade both human and automated detectors and motivates group/collective behaviour analysis. citeturn2search5turn7view1 Similarly, Botometer is explicitly versioned and upgraded over time because behaviours evolve. citeturn4view1turn4view0

**Paraphrasing and hybrid content.** Paraphrasing can evade LLM detectors dramatically, and mixed human+machine documents are now an explicit shared-task subproblem. citeturn6search13turn12view3turn6search0

**Human–bot hybrids (“cyborgs”).** Even tool builders emphasise grey-area accounts that combine bot-like automation with human-like content, producing intermediate scores and confusing classifiers. citeturn4view0turn4view2

## Recommended system designs and experiments

### Suggested preprocessing pipelines

A single “best” preprocessing pipeline does not exist; you should maintain **two profiles** and validate them by ablation:

**Profile for social-bot author detection (platform text + metadata available).**  
Normalise in ways that preserve behavioural cues: keep URL/mention/hashtag tokens as explicit markers; preserve casing and punctuation counts; de-duplicate identical reposts at the user level; compute per-user aggregates (mean/variance) across recent posts; and attach temporal buckets (hour-of-day, weekday). This aligns with feature categories used by Botometer and with the feature+tweet/account measures described in PAN-style bot profiling. citeturn4view1turn20view0

**Profile for machine-generated text detection (text-only, black-box).**  
Use minimal cleaning to avoid introducing spurious cues; M4 reports “minimal cleaning” choices and explicitly controls length constraints in response to known detector limitations (e.g., short texts being harder). citeturn15view1turn16view0

### A reference pipeline (Mermaid flowchart)

```mermaid
flowchart TD
A[Input: text or user feed] --> B[Preprocess\n(normalise, segment, language-ID)]
B --> C1[Text features\n(lexical/syntactic/semantic/stylometric)]
B --> C2[Grammar & LM scoring\n(perplexity, token-rank stats, grammar errors)]
B --> C3[Temporal/context features\n(burstiness, diurnal, reply/URL ratios)]
C1 --> D[Models\n(baselines + transformers)]
C2 --> D
C3 --> D
D --> E[Optional graph module\n(GNN over user relations)]
E --> F[Ensemble / fusion\n+ calibration + thresholding]
F --> G[Outputs\nlabel + score + explanations]
G --> H[Monitoring\nOOD, drift, adversarial tests]
```

This architecture explicitly supports (1) feature-driven baselines (fast, interpretable), (2) transformer-based text understanding, and (3) graph-aware detection where platform relations are available—mirroring benchmark findings where graph-based methods are often strongest. citeturn10view3turn11view4turn4view1

### Feature engineering recipes (practical and testable)

**Recipe for a strong, reproducible baseline (text-only).**  
Use **character n-gram TF–IDF + linear model** as a baseline because it is robust on noisy short text and provides a sanity check against overfitted deep models; then add POS n-grams if language tooling is stable. This mirrors longstanding authorship-attribution feature families and remains a strong baseline in generated-text detection studies. citeturn17view1turn6search1turn15view0

**Recipe for account-level bot detection from feeds (timeline aggregation).**  
Treat a user as a “bag of posts”: encode each post (either with TF–IDF or a transformer), then aggregate with mean pooling + variance pooling, and append temporal statistics (median inter-post time, burstiness, entropy of posting hours). This matches feature categories used in mature systems and shared tasks. citeturn4view1turn20view0turn2search4

**Recipe for coordination-aware signals (collective behaviour).**  
Compute similarity graphs where edges connect accounts with unusually similar text templates, URL targets, or synchronised timing patterns; then detect dense clusters or anomalous subgraphs. This direction is explicitly motivated by social-spambot studies as a promising way to catch sophisticated bots. citeturn7view1turn18search26turn9view0

### Recommended model architectures

**Text-only (black-box) deployment options.**
- **DistilRoBERTa / RoBERTa-base** fine-tuned for binary classification is a strong starting point, and it is directly comparable to common baselines in both bot and MGT benchmarks. citeturn11view2turn15view0turn7view0  
- For multilingual needs, **XLM-R** is a standard backbone in multilingual MGT evaluation, including M4-style setups. citeturn13view0turn16view4  

**Feed/account-level (multi-instance) architecture.**  
Use a hierarchical encoder: (post encoder) → (attention pooling over posts) → (classifier), augmented with temporal embeddings and optional metadata. This aligns with approaches that combine content and metadata, such as contextual LSTM designs and modern graph/timeline benchmarks. citeturn6search3turn9view0turn4view1

**Graph-aware architecture (when relations are available).**  
Use a **heterogeneous GNN** (e.g., GAT/HGT-style) with node attributes that include text embeddings, and relational edges that represent follows/posts/likes/mentions. TwiBot-22 provides the largest such benchmark (1M users) and reports graph-based models among top performers, though scalability and memory limits become key engineering issues. citeturn9view0turn10view3turn11view4turn10view3

### Training and validation protocol recommendations (with hyperparameters)

**Baseline experiments (must-have).**
1. **Linear baseline**: char 3–5 grams TF–IDF + logistic regression (C ∈ {0.5, 1, 2, 4}); report calibration and PR-AUC if bots are rare. (Baseline rationale: stable, interpretable.) citeturn17view1turn6search10  
2. **Transformer baseline**: RoBERTa-base fine-tune (lr 2e-5; batch 16–32; epochs 2–4; weight decay 0.01; warmup 6% steps). (Rationale: common and competitive across benchmarks.) citeturn11view2turn15view0  
3. **Robustness battery**: cross-topic/cross-domain and (if applicable) cross-generator splits; include paraphrase attack evaluation. citeturn16view0turn6search13turn6search12  

**Graph-aware experiments (if applicable).**
- Start with **GCN/GAT** as implementation baselines, then move to heterogeneous models if your platform has typed relations. citeturn11view4turn9view0  
- Track GPU memory and time-to-train explicitly: TwiBot-22 notes that some strong baselines fail to scale due to memory constraints. citeturn10view3turn9view0  

### Sample pseudocode for feature extraction

**(1) Lexical + stylometric features (post-level)**

```python
def extract_lexical_stylo(text: str) -> dict:
    tokens = tokenize_social(text)  # keep URLs/@/# as tokens
    feats = {}
    feats["len_chars"] = len(text)
    feats["len_tokens"] = len(tokens)
    feats["url_count"] = count_urls(text)
    feats["mention_count"] = count_mentions(text)
    feats["hashtag_count"] = count_hashtags(text)
    feats["emoji_count"] = count_emojis(text)
    feats["upper_ratio"] = ratio_uppercase(text)
    feats["punct_density"] = punctuation_density(text)
    feats["type_token_ratio"] = len(set(tokens)) / max(1, len(tokens))
    feats["readability_fk"] = flesch_kincaid_score(text)  # optional
    return feats
```

**(2) Grammar-checker signals (LanguageTool-style)**

```python
def extract_grammar_signals(text: str, grammar_checker) -> dict:
    # grammar_checker can be LanguageTool or similar
    matches = grammar_checker.check(text)
    return {
        "grammar_error_count": len(matches),
        "error_density": len(matches) / max(1, len(text)),
        "error_types_topk": top_k_error_categories(matches, k=10),
    }
```

This aligns with shared-task feature designs that explicitly treat grammar/spelling errors and readability as structured signals rather than relying purely on end-to-end transformers. citeturn7view0

**(3) Timeline aggregation (user/account-level)**

```python
def aggregate_user(posts: list[dict], timestamps: list[int]) -> dict:
    # posts: list of per-post feature dicts or embeddings
    # timestamps: unix seconds aligned to posts
    agg = {}
    agg.update(mean_pool(posts))        # per-feature means
    agg.update(var_pool(posts))         # per-feature variances
    deltas = np.diff(sorted(timestamps))
    agg["median_interpost_s"] = np.median(deltas) if len(deltas) else None
    agg["burstiness"] = burstiness(deltas)  # e.g., (std - mean)/(std + mean)
    agg["hour_entropy"] = entropy(hour_of_day_hist(timestamps))
    return agg
```

### Minimal recommended ablation/analysis grid

A rigorous paper-grade experimental suite should include:
- **Feature-group ablations** (lexical vs syntactic vs stylometric vs temporal vs graph) to quantify marginal value rather than relying on intuition. citeturn4view1turn10view3  
- **Shift tests**: train on one domain/topic/time slice and test on another (M4-style for MGT; LOBO-style for bots). citeturn16view0turn19search4  
- **Adversarial tests**: paraphrase, human-in-the-loop edits, and mixed-text boundary cases (SemEval subtask C). citeturn6search13turn12view3  
- **Threshold and calibration analysis**: because operational tools and scores can drift and are often misinterpreted as probabilities. citeturn4view2turn19search14