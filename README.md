# LDA vs BERTopic — Comparative Topic Modeling

A comparative NLP study of probabilistic and embedding-based topic modeling on 2,310 French documents from the 2019 Grand Débat National.

## Key findings

From the multi-seed equal-K comparison (an extension run of this code on the original data and cached embeddings; five seeds, K = 5, 10, 15). All findings are descriptive; none is a statistically established model superiority.

- **Coherence:** BERTopic's mean C_v is higher than LDA's at all three topic counts (0.544, 0.541 and 0.542 vs 0.515, 0.513 and 0.501), although the individual seed ranges of the two models overlap at K = 5 and K = 10.
- **Topic diversity:** LDA's mean topic diversity is higher at all three topic counts (0.924, 0.844 and 0.768 vs 0.896, 0.796 and 0.707).
- **Variability:** BERTopic's coherence varies substantially across seeds at K = 5 (SD 0.050 vs 0.017 for LDA). A single-seed comparison at K = 5 pointed the other way (see below).
- **Coverage:** BERTopic leaves about 31% of documents unassigned (30.6–31.9% on average across seeds; 22.6–35.6% for individual seeds); LDA assigns every document.
- **Feasibility:** only 3 of 5 BERTopic seeds produce enough natural topics for a reduction to K = 15, so that aggregate covers a subset of seeds.

## Objective

How do LDA and BERTopic differ in topic coherence, diversity, stability and document coverage when applied to the same corpus?

The project evaluates both approaches under a shared lexical evaluation framework, combining controlled topic-count comparisons with clustering sensitivity and seed stability analysis.

## Dataset

- **2,310 documents** and approximately 804,000 words.
- **4,861 lemmas** in the shared evaluation vocabulary.
- **Source:** [Données ouvertes du Grand Débat National](https://www.data.gouv.fr/datasets/donnees-ouvertes-du-grand-debat-national), published by the Service d'Information du Gouvernement under the Etalab Open Licence 2.0.

The corpus used here is a filtered subset (duplicate texts removed, documents of at least 30 words) prepared before this pipeline. The filtered dataset is not distributed in this repository, and neither the exact source resource nor the filtering workflow has been independently reconstructed.

## Methodology

| Component | LDA | BERTopic |
|---|---|---|
| Representation | Lemmatized bag of words | Qwen3-Embedding-0.6B |
| Topic discovery | Gensim LDA | UMAP + HDBSCAN |
| Topic count | K = 5, 10, 15 | Natural clustering, followed by post-hoc reductions |
| Stability analysis | Five seeds per K | Five UMAP seeds at the baseline clustering configuration |
| Evaluation | Shared C_v coherence and topic diversity | Shared C_v coherence and topic diversity |

French preprocessing uses spaCy lemmatization, part-of-speech filtering, stop-word removal and document-frequency thresholds. BERTopic embeds complete original documents without truncation; its topic keywords are recomputed using the shared vocabulary for lexical evaluation.

The pipeline includes resumable embedding caching, seven HDBSCAN parameter configurations, keyword Jaccard similarity, optimal topic matching and within-model Adjusted Rand Index diagnostics.

## Multi-seed equal-K comparison (extension run)

> **Which results are these?** This section reports an **extension run** of the current `analysis.py`, executed once on macOS (Apple silicon, CPU, Python 3.11.17) with the package versions recorded for the original experiment, the original dataset and the cached embeddings. It is separate from the original academic experiment and from the earlier validation runs described below, and its numbers are not comparable to the original-run numbers.

**Design.** LDA is fitted for each K with seeds 42–46. For BERTopic, the natural model fitted for each of the same five UMAP seeds (42–46, baseline clustering configuration) is reduced to K = 5, 10 and 15.

- **Independent reductions:** each target K is obtained from a separate deep copy of the natural model, never from another reduction, because BERTopic's `reduce_topics` modifies a model in place. The natural model's assignments were verified to be unchanged afterwards.
- **Feasibility:** a reduction is feasible only if the seed's natural model has at least K topics (equality counts as feasible, with no merge). Infeasible reductions are excluded and reported; seeds and clustering parameters are never substituted.
- **Outliers:** reductions keep the unassigned documents, so each seed's outlier share is the same at every K.
- **Statistics:** means and **sample** standard deviations (n − 1) over the feasible seeds. Where fewer than three seeds are feasible the result would be labelled descriptive only (this did not occur). Seeds are not paired between the two models and no significance tests are performed.

| K | Model | Seeds (feasible / total) | C_v, mean ± SD | Topic diversity, mean ± SD | Unassigned documents (%) |
|---:|---|---:|---:|---:|---:|
| 5 | LDA | 5 / 5 | 0.515 ± 0.017 | 0.924 ± 0.009 | — |
| 5 | BERTopic | 5 / 5 | 0.544 ± 0.050 | 0.896 ± 0.026 | 30.6 ± 5.2 |
| 10 | LDA | 5 / 5 | 0.513 ± 0.031 | 0.844 ± 0.025 | — |
| 10 | BERTopic | 5 / 5 | 0.541 ± 0.006 | 0.796 ± 0.024 | 30.6 ± 5.2 |
| 15 | LDA | 5 / 5 | 0.501 ± 0.005 | 0.768 ± 0.022 | — |
| 15 | BERTopic | **3 / 5** | 0.542 ± 0.016 | 0.707 ± 0.020 | 31.9 ± 3.3 |

Per-seed values (actual K, coherence, diversity, outlier coverage, largest-topic share) and the aggregates are in [`results/equal_k_bertopic_per_seed.csv`](results/equal_k_bertopic_per_seed.csv) and [`results/equal_k_multiseed_aggregate.csv`](results/equal_k_multiseed_aggregate.csv). These two tables were copied, under these shorter names, from the files generated by the extension run: `BERTopic/tables/05_EQUAL_K_BERTOPIC_PER_SEED.csv` (per seed) and `COMPARISON/tables/09_EQUAL_K_MULTISEED_AGGREGATE.csv` (aggregate), both inside the run's `final-analysis-eng/` output directory.

![Multi-seed equal-K comparison](figures/04_EQUAL_K_MULTISEED.png)

*Extension run. Points are individual seeds (BERTopic: feasible seeds only); diamonds are mean ± SD where at least three seeds are feasible. Seeds are not paired between the models.*

**Seed-level detail.** Despite BERTopic's higher mean C_v, the individual seed ranges of the two models overlap at K = 5 (LDA 0.490–0.534, BERTopic 0.468–0.600) and K = 10 (LDA 0.478–0.545, BERTopic 0.533–0.547); at K = 15 they do not (LDA 0.494–0.505, BERTopic 0.528–0.559, three seeds). The LDA per-seed values come from the run's LDA stability table, which is not republished. The share of unassigned documents ranges from 22.6% to 35.6% across the five BERTopic seeds. At K = 5, merging concentrates documents in one large topic: the largest topic holds 27.9–63.1% of all 2,310 documents per seed (mean 39.3%; unassigned documents are included in the denominator). For seed 45 the largest topic holds 63.1% of all documents, about 81% of the documents that seed assigned to topics.

**Selection limitation at K = 15.** Seeds 45 and 46 produced only 12 and 14 natural topics and are excluded at K = 15. The BERTopic K = 15 aggregate therefore covers three seeds, selected by an outcome of the clustering itself, and its standard deviation rests on three values. The K = 5 and K = 10 aggregates include all five seeds.

**The K = 5 conclusion changed with more seeds.** A single seed (42) suggested BERTopic coherence was *below* LDA's at K = 5 (0.468 in the extension run; 0.505 in the original run, against an LDA mean of 0.515). Over five seeds, BERTopic's mean is *above* LDA's (0.544), but its per-seed values range from 0.468 to 0.600, so the single-seed result depended strongly on the seed used. Single-seed comparisons of BERTopic coherence should be treated with caution.

## Qualitative analysis (original academic project)

The original academic report also included a qualitative reading of **13 documents**: six on democracy, three on taxation and four on rural public services. The reading compared how the two models treated each document, covering agreement, disagreement, and relevant documents that BERTopic left unassigned.

- **Four of the 13** documents were left unassigned by BERTopic even though their topic was clear.
- Topic keywords captured the **broad theme** of a document but not necessarily its **arguments and details**.
- Assigned topic labels were often accurate but incomplete, and some documents combined several concerns.

This was an illustrative reading, **not** a blind or independently rated interpretability study. The documents were selected mainly using LDA probabilities, so the sample is not representative, and the observations cannot be generalized. They belong to the original academic analysis, not to the extension run. No document text or identifiers are published here.

## Original experimental run (supplementary)

> All numerical results and figures in this section are outputs of the **original experimental run**. Later re-executions reproduced the LDA results but not the exact BERTopic results; see [Reproducibility and validation](#reproducibility-and-validation).

### Topic coherence at comparable topic counts

| Number of topics | LDA: mean ± SD (5 seeds) | BERTopic: seed 42 | Difference vs LDA mean |
|---:|---:|---:|---:|
| 5 | 0.515 ± 0.017 | 0.505 | −0.010 |
| 10 | 0.513 ± 0.031 | 0.557 | +0.044 |
| 15 | 0.501 ± 0.005 | 0.533 | +0.032 |

In the original run, BERTopic's seed-42 coherence was above the LDA five-seed mean at K = 10 and 15 and below it at K = 5. These are descriptive comparisons, not statistically established performance differences. At K = 10 the original BERTopic value also exceeded every individual LDA seed, but this did not hold in one validation run and should not be read as a general advantage.

![Equal-K coherence comparison](figures/01_EQUAL_K_coherence_C_v.png)

*Original run. The figure compares seed 42 for both methods, unlike the table above. BERTopic values represent post-hoc reductions of the natural baseline, not independently trained models at each K.*

![LDA coherence across five seeds](figures/MODEL_SELECTION_coherence_C_v.png)

*Original run. LDA baseline and five-seed mean ± standard deviation. The variability at K = 10 illustrates why a single seed is insufficient for characterizing performance.*

### Clustering sensitivity and document coverage

In the original run, the natural BERTopic baseline discovered **19 topics**, assigning 1,496 documents (64.8%) and leaving 814 (35.2%) as outliers. Across five UMAP seeds, the number of topics varied from 13 to 20.

![HDBSCAN sensitivity analysis](figures/02_HDBSCAN_SENSITIVITY.png)

*Original run: seven configurations of (min_cluster_size, min_samples), holding the UMAP configuration and seed fixed. The number of discovered topics ranges from 2 to 26. The degenerate solutions — (10, 5) with 2 topics and nearly all documents in one cluster, and (25, 5) and (40, 5) with 5 topics and about 5% outliers — were **not reproduced** in the validation runs and are specific to the original run. The broader finding that topic count and outlier share depend strongly on the HDBSCAN settings was reproduced.*

### Cross-model topic agreement

![Cross-model topic matching](figures/03_NATURAL_TOPIC_MATCH_HEATMAP.png)

*Original run. Jaccard similarity of the top ten shared-vocabulary keywords: LDA K = 10 (seed 42) versus the 19 natural BERTopic topics.*

In the original run, both approaches identified broad themes including democracy, taxation and ecology/transport, with lexical Jaccard similarities of 0.818, 0.538 and 0.538 for the corresponding topic pairs, and BERTopic separated some broad LDA themes into finer subtopics. This topic-level matching was not re-examined in the validation reruns.

LDA keyword stability decreases from 0.529 at K = 5 to 0.296 at K = 15 ([stability figure](figures/STABILITY_MATCHED_KEYWORDS.png)).

**Overall:** the methods provide complementary perspectives. Higher lexical coherence alone does not establish superior interpretability or topic validity.

## Reproducibility and validation

Three kinds of runs are distinguished in this README: the **original experimental run** (original environment), two **validation runs**, and the **extension run** (multi-seed comparison above).

The publication version of `analysis.py` was executed end to end **twice** on macOS (Apple silicon, CPU only, Python 3.11.17) using the original dataset and the original cached embeddings, which were reused rather than recomputed:

1. **Validation 1:** current releases of the dependencies, resolved from `requirements.txt` at the time of the run.
2. **Validation 2:** the package versions recorded in the original run's metadata (see [Dependency versions](#dependency-versions)).

Both runs completed without errors. They were performed before the final metadata and documentation adjustments to `analysis.py` and before the multi-seed extension was added; the extended metadata (Python version, platform, additional package versions) is therefore absent from their manifests.

- **LDA** reproduced to the reported numerical precision across all K values and all five seeds (the only difference was negligible: K = 15 mean ARI 0.2575 vs 0.2571).
- **BERTopic** did not reproduce exactly, even with the recorded historical versions.

| | Original run | Validation 1 (current packages) | Validation 2 (recorded versions) |
|---|---:|---:|---:|
| Natural BERTopic topics (seed 42) | 19 | 20 | 20 |
| Outliers | 814 (35.2%) | 832 (36.0%) | 711 (30.8%) |
| Natural topics across 5 UMAP seeds (min–max) | 13–20 | 4–21 | 12–21 |
| Topics for HDBSCAN (25, 5) | 5 | 18 | 17 |
| BERTopic C_v, K = 5 (post-hoc) | 0.505 | 0.494 | 0.468 |
| BERTopic C_v, K = 10 (post-hoc) | 0.557 | 0.565 | 0.533 |
| BERTopic C_v, K = 15 (post-hoc) | 0.533 | 0.539 | 0.528 |
| LDA C_v, five-seed mean (K = 5 / 10 / 15) | 0.515 / 0.513 / 0.501 | identical | identical |

**Extension run.** The extended script (current `analysis.py`) was then run once in the recorded-versions environment. As a regression check, all pre-existing result tables (88 CSV files) were compared with the Validation 2 outputs from a separate process in the same environment: 87 were byte-identical and the 88th differed only by one intentionally renamed column header, with identical values. This shows that the pipeline's existing results repeated across separate processes in that environment, and that the extension did not alter them. The new multi-seed tables themselves have **not** been reproduced in a second extension run.

**Findings that survived validation (qualitative)**

- BERTopic's seed-42 coherence is above the LDA five-seed mean at K = 10 and 15 and below it at K = 5 in all three single-seed runs, although the size of the gaps varies. The multi-seed extension shows that the K = 5 direction depends on the seed.
- BERTopic's topic count and outlier share depend strongly on the HDBSCAN settings and the seed, and a substantial share of documents (roughly 31–36% in the baseline) is left unassigned.
- LDA keyword stability decreases as K grows, and LDA results reproduced to numerical precision when using the same seeds.

**Findings that did not survive validation (specific numbers)**

- The exact natural topic count (19) and outlier count (814), and the 13–20 topic range across seeds.
- The degenerate HDBSCAN solutions described above.
- BERTopic's K = 10 coherence exceeding every LDA seed (the highest LDA seed is 0.545; Validation 2 gave 0.533).
- The very small seed-to-seed spread of BERTopic's natural-model coherence in the original run (0.522 ± 0.004), which was wider in both reruns.

**Not re-examined:** cross-model topic matching, document-level comparisons and the qualitative document readings from the original study.

**Possible influences (not established):** the recorded paths in the original run's metadata suggest it ran on a different operating system (Windows) than the validations; UMAP and HDBSCAN results can depend on hardware, operating system, threading and numerical libraries; and some indirect dependencies were not recorded. The contributing factor was not isolated. The BERTopic figures from the original run therefore illustrate that run rather than exact outputs of this code.

### Dependency versions

`requirements.txt` gives version ranges (exact pins only for BERTopic and gensim). Pinning the historical versions below did not restore the original BERTopic results, so no reproducibility guarantee is made.

<details>
<summary>Recorded and unrecorded package versions</summary>

**Recorded in the original run's metadata:**

| Package | Version |
|---|---|
| numpy | 2.3.5 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| scipy | 1.16.3 |
| umap-learn | 0.5.12 |
| torch | 2.14.1 |
| spacy | 3.8.16 |
| gensim | 4.4.0 |
| bertopic | 0.17.4 |
| hdbscan | 0.8.44 |
| transformers | 4.57.6 |
| sentence-transformers | 5.7.0 |

**Recovered from the figures' embedded metadata (not from the run's manifest):** matplotlib 3.10.6.

**Not recorded for the original run:** the Python version, operating system and hardware, plotly, packaging, the spaCy model (`fr_core_news_sm`) and indirect dependencies such as numba, llvmlite and pynndescent.

**Validation 2 and the extension run** applied the versions above and let `pip` resolve the rest (for example plotly 7.2.0, numba 0.68.1, llvmlite 0.50.0, pynndescent 0.7.0, `fr_core_news_sm` 3.8.0). **Validation 1** used newer releases (for example pandas 3.1.1, scikit-learn 1.9.1 and umap-learn 0.6.0).

</details>

## Code navigation

`analysis.py` is a single-file experimental pipeline. Its main sections, in file order:

- **Configuration and CLI:** constants such as `SEED`, `STABILITY_SEEDS`, `BASE_UMAP`, `BASE_HDBSCAN`, `HDBSCAN_GRID`, `CONTROLLED_K` and the shared-dictionary thresholds; `arguments()` and `project_paths()`.
- **Environment and output safety:** `ensure_dependencies()`, `load_scientific_libraries()` and `reset_output()` (refuses to overwrite a non-empty output directory without `--overwrite`).
- **Corpus and embeddings:** `load_corpus()`, `corpus_audit()`, `audit_transformer_tokens()` and `compute_embeddings()` (the resumable embedding cache).
- **Shared reference vocabulary and metrics:** `prepare_reference()` (spaCy lemmas and the gensim dictionary) and `common_metrics()` (C_v and topic diversity on the shared top-ten words), with helpers such as `matched_keyword_jaccard()`.
- **BERTopic:** `make_model()` and `run_all()` (natural baseline, HDBSCAN sensitivity, five-seed stability and post-hoc reductions to K = 5, 10, 15), with `export_run()` for tables and figures. `equal_k_seed_reductions()` evaluates each seed's natural model at every target K on deep copies.
- **LDA:** the `LDA_*` constants, `lda_fit()`, `lda_write_baseline()` and `lda_run_all()` (K = 5, 10, 15 with five-seed stability).
- **Cross-model comparison:** `export_cross_model_comparison()` (equal-K metrics, topic matching and the Jaccard heatmap) and `export_equal_k_multiseed()` (the multi-seed aggregate table and figure).
- **Entry point:** `main()` runs corpus preparation, LDA, embeddings and BERTopic, then the comparison, and records the run in `RUN_MANIFEST.json` and `RUN_STATUS.json`.

## Limitations

- In the original run, equal-K BERTopic results were reductions of one baseline seed. The multi-seed extension addresses this, but it was run once, in one environment, and its K = 15 aggregate covers only three of five seeds.
- Coherence is an in-sample lexical metric. No significance tests or independent interpretability ratings support a universal model ranking.
- Lexical coherence is not strictly like-for-like: both models are scored on the same reference corpus, but BERTopic topics are formed from documents assigned to clusters, whereas LDA models the entire corpus. The methods also rank topic words differently (c-TF-IDF versus probability).
- The corpus is a filtered subset, and representativeness is not established.
- The exact input corpus and original filtering workflow are not distributed, so the reported results cannot be reproduced from this repository alone (see also [Reproducibility and validation](#reproducibility-and-validation)).

## Installation and usage

Python 3.11 or 3.12 is recommended by the script; validation used Python 3.11.17.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download fr_core_news_sm
```

Supply a local UTF-8 CSV containing a `text` column and, optionally, a unique `doc_id` column:

```bash
python analysis.py --input /path/to/documents.csv --audit-only
python analysis.py --input /path/to/documents.csv
```

Options: `--input` (CSV path; by default the script looks for `grand_debat_lda_documents.csv` in the project directory), `--project-dir` (where `final-analysis-eng/` and `BERTopic-cache/` are written; by default the script's own folder), `--audit-only`, `--overwrite` and `--auto-install`. Dependencies are never installed automatically unless `--auto-install` is passed.

Run the audit and full analysis separately if retaining the audit outputs; use separate `--project-dir` locations or move the audit output directory before starting the full run. The script refuses to replace non-empty output directories unless `--overwrite` is explicitly passed. The full analysis downloads the embedding model if not cached locally and can be computationally expensive; with an existing embedding cache, a full run took roughly five minutes in the validation runs.

## Repository structure

```text
├── README.md           # This file
├── analysis.py         # Integrated experimental pipeline
├── requirements.txt    # Python dependencies
├── .gitignore          # Local data, caches and generated outputs
├── figures/            # Selected figures (original run, plus the multi-seed extension figure)
└── results/            # Aggregate result tables of the multi-seed extension run
```

The raw corpus, cached embeddings, trained models and document-level exports are intentionally excluded. Generated outputs may contain original citizen contributions and should not be published without privacy and licensing review. The two tables in `results/` contain only aggregate metrics, seed numbers, topic counts and feasibility information.

Developed as part of an academic Master's project.
