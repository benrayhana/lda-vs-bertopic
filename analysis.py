"""Integrated Grand Débat National 2019 pipeline — LDA and Qwen3 BERTopic.

Execution order:
1. Shared corpus preparation and French-language reference vocabulary.
2. LDA at K = 5, 10, and 15, including five-seed stability analysis.
3. Natural BERTopic, HDBSCAN sensitivity and five-seed stability analysis.
4. Post-hoc BERTopic topic reduction to K = 5, 10, and 15 (secondary analysis).
5. Quantitative comparison on shared metrics and topic matching.

Outputs go to final-analysis-eng/ inside the project directory. If that folder
already contains files, the script stops unless --overwrite is given, in which
case the folder's contents are deleted before the run starts.
The separate BERTopic-cache/ persists across runs to avoid recomputing embeddings.
Only comparable metrics use the same reference corpus and top ten words per topic.
LDA topic probabilities are never equated with HDBSCAN membership strengths.
The original French documents and extracted French terms are not translated.

Dependencies are never installed unless --auto-install is passed. Otherwise
install them beforehand (see the package lists below) and, for the spaCy
French model, run: python -m spacy download fr_core_news_sm

PRIVACY WARNING: the input corpus consists of citizen contributions, and the
generated outputs (for example corpus/tables/00_shared_reference_documents.csv,
document-level tables, representative-document exports and interactive HTML
maps) may contain the original contributions verbatim. Do not share or publish
the input data, the BERTopic-cache/ embeddings or final-analysis-eng/ without a
prior privacy and licensing review.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from importlib import metadata
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import time
import subprocess
import sys
import warnings

# Do not import third-party modules here. Dependencies are checked/installed
# before the scientific modules are imported.
# The checks below enforce compatible version ranges (minimum versions, plus
# upper bounds for some packages). requirements.txt additionally pins the
# BERTopic and gensim versions used in the study (bertopic==0.17.4, gensim==4.4.0).
BASIC_PACKAGES = (
    "numpy>=1.26",
    "pandas>=2.0",
    "matplotlib>=3.8",
)
FULL_PACKAGES = (
    "plotly>=5.20",
    "scikit-learn>=1.4",
    "spacy>=3.7",
    "umap-learn>=0.5.6",
    "hdbscan>=0.8.38",
    "bertopic>=0.16",
    "sentence-transformers>=5.0,<6",
    "transformers>=4.51,<5",
    "torch>=2.3",
    "gensim>=4.3.3,<5",
    "scipy>=1.11,<2",
)


def _pip_install(specifications):
    """Invoke pip with the same Python interpreter running this script."""
    if subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode != 0:
        print("[Installation] pip not found; attempting to enable it via ensurepip...", flush=True)
        subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])

    command = [
        sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
        "--prefer-binary", *specifications,
    ]
    print("[Installation] Running:", " ".join(command), flush=True)
    try:
        subprocess.check_call(command)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "Automatic installation failed. Check your Internet connection, "
            "permissions, and Python compatibility (3.11 or 3.12 recommended). "
            "Previously saved outputs have not been deleted. "
            f"Failed command: {' '.join(command)}"
        ) from exc


def ensure_dependencies(audit_only=False, auto_install=False):
    """Check dependency versions; install missing ones only if auto_install is True.

    Installation is opt-in (--auto-install). Without it, missing or incompatible
    packages cause an error that lists them. pip is not invoked unnecessarily
    on later runs. In --audit-only mode, only the packages needed to read CSV
    files and create plots are needed.
    """
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or newer is required (Python 3.11/3.12 recommended).")

    # 'packaging' correctly parses PEP 440 specifiers such as '>=5,<6'.
    try:
        from packaging.requirements import Requirement
    except ImportError:
        if not auto_install:
            raise SystemExit(
                "The 'packaging' library is missing. Install it (pip install packaging) "
                "or rerun with --auto-install."
            )
        _pip_install(["packaging>=23"])
        importlib.invalidate_caches()
        from packaging.requirements import Requirement

    wanted = BASIC_PACKAGES + (() if audit_only else FULL_PACKAGES)
    missing = []
    for specification in wanted:
        requirement = Requirement(specification)
        try:
            installed_version = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            installed_version = None
        if installed_version is None or not requirement.specifier.contains(installed_version):
            print(
                f"[Dependencies] {requirement.name}: "
                f"{'not installed' if installed_version is None else installed_version} "
                f"-> requires {specification}", flush=True,
            )
            missing.append(specification)

    if missing:
        if not auto_install:
            raise SystemExit(
                "Missing or incompatible packages: " + ", ".join(missing)
                + ". Install them manually, or rerun with --auto-install."
            )
        print("[Dependencies] Installing only missing or incompatible packages...", flush=True)
        _pip_install(missing)
        importlib.invalidate_caches()
        # Recheck requirements: abort if pip did not satisfy a version constraint.
        for specification in wanted:
            requirement = Requirement(specification)
            try:
                ver = metadata.version(requirement.name)
            except metadata.PackageNotFoundError as exc:
                raise SystemExit(f"Package still missing: {requirement.name}") from exc
            if not requirement.specifier.contains(ver):
                raise SystemExit(
                    f"Incompatible version for {requirement.name}: "
                    f"installed {ver}, required {requirement.specifier}."
                )
        print("[Dependencies] Installation complete.", flush=True)
    else:
        print("[Dependencies] All required packages are already installed.", flush=True)


def load_scientific_libraries():
    """Import numpy/pandas/matplotlib after any required installation."""
    global np, pd, plt
    try:
        np = importlib.import_module("numpy")
        pd = importlib.import_module("pandas")
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt = importlib.import_module("matplotlib.pyplot")
    except Exception as exc:
        raise SystemExit(
            f"Failed to import a verified dependency: {exc}. "
            "If it was upgraded during this run, restart the command."
        ) from exc

# Heavy libraries (Qwen, BERTopic, HDBSCAN) are imported only after auditing,
# allowing --audit-only to work without a downloaded model.

INPUT_FILENAME = "grand_debat_lda_documents.csv"
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MAX_INPUT_TOKENS = 32768  # Maximum context according to the Qwen3-Embedding-0.6B model card
SEED = 42
STABILITY_SEEDS = [42, 43, 44, 45, 46]
TOP_WORDS = 12              # Raw French: human interpretation and visualisations
TOP_EVAL_WORDS = 10         # Shared with LDA: c_v and topic diversity
N_REPRESENTATIVES = 10

# Fixed UMAP throughout the HDBSCAN sensitivity experiment.
BASE_UMAP = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")
BASE_HDBSCAN = (20, 5)  # baseline setting; not tuned on coherence

# Change only HDBSCAN settings. (20,5) is fitted once as baseline.
HDBSCAN_GRID = [
    (10, 5), (15, 5), (20, 5), (25, 5), (40, 5),
    (20, 3), (20, 10),
]

# Controlled reductions: evaluated LAST, not used for natural-model selection.
CONTROLLED_K = [5, 10, 15]

# Shared LDA / BERTopic dictionary settings, as defined by the project team:
# spaCy lemmas, document frequency between 5 and 50%, at most 20,000 terms.
# The same dictionary is used to train LDA and to evaluate both models.
MIN_DOCUMENT_FREQUENCY = 5
MAX_DOCUMENT_PROPORTION = 0.50
MAX_VOCABULARY_SIZE = 20000
CUSTOM_STOPWORDS = set()


def arguments():
    p = argparse.ArgumentParser(description="LDA + BERTopic Qwen3 | final-analysis-eng")
    p.add_argument("--input", type=Path, help="CSV with a required text column and optional doc_id")
    p.add_argument("--project-dir", type=Path, help="Common project directory")
    p.add_argument("--audit-only", action="store_true", help="Only audit the CSV; do not run LDA or BERTopic")
    p.add_argument("--auto-install", action="store_true",
                   help="Allow the script to pip-install missing dependencies and download "
                        "the spaCy model fr_core_news_sm (off by default)")
    p.add_argument("--overwrite", action="store_true",
                   help="Delete the existing contents of final-analysis-eng/ before running; "
                        "without it the script stops if that folder is not empty")
    return p.parse_args()


def project_paths(args):
    if args.project_dir:
        project = args.project_dir.expanduser().resolve()
    else:
        # Default: the directory containing this script.
        project = Path(__file__).resolve().parent
    source = args.input.expanduser().resolve() if args.input else project / INPUT_FILENAME
    out = project / "final-analysis-eng"
    cache = project / "BERTopic-cache"  # Keep cached embeddings between runs
    return project, source, out, cache


def _delete_readonly(func, filename, exception_info):
    """Remove read-only files when safe (e.g., extracted ZIP files on Windows).

    Files held open by other processes cannot be forcibly removed;
    PermissionError is propagated for retry/diagnostics.
    """
    failure = exception_info[1]
    if not isinstance(failure, PermissionError):
        raise failure
    try:
        os.chmod(filename, stat.S_IWRITE | stat.S_IREAD)
        func(filename)
    except OSError:
        raise failure


def _remove_output_item(path):
    """Remove one output item without deleting its root directory.

    Keeping the output directory itself avoids some Windows/OneDrive
    directory-locking failures.
    """
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, onerror=_delete_readonly)
    else:
        try:
            path.unlink()
        except PermissionError as exc:
            try:
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
                path.unlink()
            except OSError:
                raise exc


def reset_output(project, out, overwrite=False):
    """Clear only project/final-analysis-eng; never delete files outside it.

    If the folder already contains files, stop (SystemExit) unless
    overwrite=True, so earlier results are never deleted by accident.
    """
    project = project.resolve()
    expected = project / "final-analysis-eng"
    if out != expected or out.name != "final-analysis-eng":
        raise ValueError(f"Refusing to clean an unauthorized path: {out}")
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError("final-analysis-eng cannot be a symbolic link or a file")
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise SystemExit(
            f"The output directory already contains files: {out}\n"
            "Nothing was deleted. Move or rename it to keep the previous results, "
            "or rerun with --overwrite to delete its contents and start a new run."
        )
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        blocked = []
        for item in list(out.iterdir()):
            try:
                _remove_output_item(item)
            except OSError as exc:
                blocked.append((item, exc))
        if not blocked:
            break
        if attempt == 4:
            raise PermissionError(
                "Unable to clear final-analysis-eng; close open files or temporarily "
                "pause OneDrive synchronization. Blocked file: " + str(blocked[0][0])
            ) from blocked[0][1]
        time.sleep(1.0)
    paths = ["corpus/tables", "corpus/figures", "LDA/tables", "LDA/figures",
             "LDA/models", "BERTopic/tables", "BERTopic/figures", "BERTopic/models",
             "BERTopic/interactive", "BERTopic/comparison_interface",
             "COMPARISON/tables", "COMPARISON/figures", "metadata"]
    for rel in paths:
        (out / rel).mkdir(parents=True, exist_ok=True)
    print(f"[Output] final-analysis-eng cleared and recreated: {out}", flush=True)


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def load_corpus(source):
    if not source.is_file():
        raise FileNotFoundError(
            f"Corpus not found: {source}\nPlace {INPUT_FILENAME} in the project directory."
        )
    df = pd.read_csv(source, encoding="utf-8-sig")
    if "text" not in df.columns:
        raise ValueError("The CSV must contain a column named 'text'.")
    if "doc_id" not in df.columns:
        df.insert(0, "doc_id", np.arange(1, len(df) + 1))
    if df["doc_id"].duplicated().any():
        raise ValueError("doc_id values must be unique to avoid incorrect document matching.")

    original_n = len(df)
    # No documents are removed here based on length or word frequency; only
    # missing or empty texts are discarded at this stage. Documents left empty
    # by the shared-vocabulary filtering are removed later, in prepare_reference().
    valid = df["text"].notna()
    df = df.loc[valid].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df.loc[df["text"] != ""].reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("Not enough non-empty documents for the analysis.")
    print(f"[Data] Original rows: {original_n}; non-empty texts: {len(df)}", flush=True)
    return df, original_n


def corpus_audit(df, original_n, out, source):
    word_counts = df["text"].str.split().str.len().astype(int)
    char_counts = df["text"].str.len().astype(int)
    audit = pd.DataFrame({
        "doc_id": df["doc_id"],
        "words": word_counts,
        "characters": char_counts,
        "length_over_95_words": word_counts > 95,
    })
    save_csv(audit, out / "corpus" / "tables" / "00_document_length_audit.csv")
    stats = {
        "input_file": str(source),
        "original_rows": int(original_n),
        # df is the corpus passed to this audit: after loading only empty texts are
        # removed; in the full run it is also after shared-vocabulary filtering.
        "documents_analyzed": int(len(df)),
        "documents_removed_total": int(original_n - len(df)),
        "exact_duplicate_texts_kept": int(df["text"].duplicated().sum()),
        "total_words": int(word_counts.sum()),
        "min_words": int(word_counts.min()),
        "median_words": float(word_counts.median()),
        "mean_words": float(word_counts.mean()),
        "p90_words": float(word_counts.quantile(.90)),
        "p95_words": float(word_counts.quantile(.95)),
        "p99_words": float(word_counts.quantile(.99)),
        "max_words": int(word_counts.max()),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "long_text_policy": "One entire document -> one embedding; error if above model context",
    }
    (out / "metadata" / "CORPUS_AUDIT.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))
    # Use a logarithmic x-axis for the strongly right-skewed document lengths.
    bins = np.geomspace(max(1, int(word_counts.min())), int(word_counts.max()) + 1, 42)
    ax.hist(word_counts, bins=bins, edgecolor="white", linewidth=0.4)
    ax.set_xscale("log")
    ax.axvline(float(word_counts.median()), linestyle="--", linewidth=1.5,
               label=f"Median: {word_counts.median():.0f} words")
    ax.set_title(f"Grand Débat — Length of {len(df):,} documents")
    ax.set_xlabel("Words per document (log scale)")
    ax.set_ylabel("Number of documents")
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "corpus" / "figures" / "00_document_length_distribution.png", dpi=180)
    plt.close(fig)

    sorted_wc = np.sort(word_counts.to_numpy())[::-1]
    cum_share = np.cumsum(sorted_wc) / sorted_wc.sum() * 100
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(np.arange(1, len(sorted_wc) + 1) / len(sorted_wc) * 100, cum_share)
    ax.plot([0, 100], [0, 100], linestyle="--", linewidth=1,
            label="Reference: equal document lengths")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_title("How much text is concentrated in the longest documents?")
    ax.set_xlabel("Cumulative share of documents, longest first (%)")
    ax.set_ylabel("Cumulative share of words (%)")
    ax.legend(loc="lower right")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "corpus" / "figures" / "01_word_count_concentration.png", dpi=180)
    plt.close(fig)
    return audit, stats


def audit_transformer_tokens(df, audit, out, model):
    # The SentenceTransformer max_seq_length is separate from the tokenizer setting.
    model.max_seq_length = MAX_INPUT_TOKENS
    real_limit = int(model.max_seq_length)
    tokenizer = model.tokenizer
    print("[Tokenizer] Counting actual tokens WITHOUT truncation...", flush=True)
    token_counts = []
    for i, text in enumerate(df["text"].tolist(), start=1):
        token_counts.append(len(tokenizer.encode(
            text, add_special_tokens=True, truncation=False
        )))
        if i % 500 == 0:
            print(f"[Tokenizer] {i}/{len(df)}", flush=True)
    audit = audit.copy()
    audit["transformer_tokens"] = token_counts
    audit["embedding_context_tokens"] = real_limit
    audit["fits_in_embedding_context"] = audit["transformer_tokens"] <= real_limit
    save_csv(audit, out / "corpus" / "tables" / "00_document_length_audit.csv")
    over = audit.loc[~audit["fits_in_embedding_context"], ["doc_id", "transformer_tokens"]]
    print(f"[Tokenizer] Maximum: {max(token_counts)} tokens; limit: {real_limit}; "
          f"documents exceeding the limit: {len(over)}", flush=True)
    if len(over):
        save_csv(over, out / "corpus" / "tables" / "00_over_context_documents.csv")
        raise RuntimeError(
            f"{len(over)} documents exceed the {real_limit}-token limit. "
            "STOP: document texts are neither truncated nor split into chunks. "
            "See corpus/tables/00_over_context_documents.csv for the affected doc_id values. "
            "Use an embedding model with a longer context or explicitly redefine "
            "the document unit."
        )
    return np.asarray(token_counts, dtype=np.int32)


def compute_embeddings(df, token_counts, model, cache):
    """Resumable embedding cache: one vector per document, not per chunk."""
    import torch

    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    digest.update(f"{EMBEDDING_MODEL_NAME}|{MAX_INPUT_TOKENS}|whole-doc-v2".encode())
    for text in df["text"]:
        digest.update(len(text.encode('utf-8')).to_bytes(8, 'big'))
        digest.update(text.encode('utf-8'))
    fp = digest.hexdigest()[:18]
    file = cache / f"qwen3_whole_docs_{fp}.npy"
    n = len(df)
    dimension = int(model.get_sentence_embedding_dimension())

    if file.exists():
        matrix = np.lib.format.open_memmap(file, mode="r+")
        if matrix.shape != (n, dimension):
            raise RuntimeError("The embedding cache has an unexpected matrix shape.")
    else:
        matrix = np.lib.format.open_memmap(file, mode="w+", dtype="float32",
                                           shape=(n, dimension))
        matrix[:] = np.nan
        matrix.flush()

    todo = np.flatnonzero(~np.isfinite(matrix[:, 0]))
    print(f"[Embeddings] Remaining: {len(todo)} / {n}; cache: {file}", flush=True)
    # Batch documents by token length WITHOUT chunking; each text stays intact.
    buckets = [
        (token_counts <= 512, 12),
        ((token_counts > 512) & (token_counts <= 2048), 4),
        ((token_counts > 2048) & (token_counts <= 4096), 2),
        (token_counts > 4096, 1),
    ]
    todo_set = set(todo.tolist())
    finished = n - len(todo)
    for mask, batch_size in buckets:
        indices = [int(i) for i in np.flatnonzero(mask) if int(i) in todo_set]
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            try:
                vectors = model.encode(
                    [df.at[i, "text"] for i in selected],
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    "Insufficient GPU memory to encode a full document. "
                    "Previously computed embeddings are cached; free VRAM or "
                    "use a GPU with more memory. No truncation was performed."
                ) from exc
            vectors = np.asarray(vectors, dtype=np.float32)
            if vectors.shape != (len(selected), dimension):
                raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")
            matrix[selected] = vectors
            matrix.flush()
            finished += len(selected)
            if finished % 60 < len(selected) or finished == n:
                print(f"[Embeddings] {finished}/{n} documents encoded in full", flush=True)
    embeddings = np.asarray(matrix).copy()
    if not np.isfinite(embeddings).all():
        raise RuntimeError("Incomplete embeddings: cache is not ready")
    print(f"[Embeddings] Complete: shape={embeddings.shape}", flush=True)
    return embeddings




def make_model(hdbscan_cfg=BASE_HDBSCAN, seed=SEED):
    """Natural BERTopic, Qwen3 full-text embeddings, fixed UMAP in parameter grid."""
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from spacy.lang.fr.stop_words import STOP_WORDS

    mcs, ms = hdbscan_cfg
    umap = UMAP(
        n_neighbors=BASE_UMAP["n_neighbors"],
        n_components=BASE_UMAP["n_components"],
        min_dist=BASE_UMAP["min_dist"],
        metric=BASE_UMAP["metric"], random_state=seed,
    )
    hdbscan = HDBSCAN(
        min_cluster_size=mcs, min_samples=ms, metric="euclidean",
        cluster_selection_method="eom", prediction_data=True,
    )
    # Raw/French n-grams for qualitative interpretation.
    # Shared LDA representation is computed separately, without changing clustering.
    vectorizer = CountVectorizer(
        lowercase=True, strip_accents=None, stop_words=list(STOP_WORDS),
        token_pattern=r"(?u)\b\w\w+\b", ngram_range=(1, 2),
        min_df=1, max_df=1.0, max_features=20000,
    )
    return BERTopic(
        language="multilingual", umap_model=umap,
        hdbscan_model=hdbscan, vectorizer_model=vectorizer,
        top_n_words=TOP_WORDS, nr_topics=None,
        calculate_probabilities=False, verbose=False,
    )

def plot_result_static(name, counts, words_by_topic, out):
    topic_counts = counts[counts.index != -1].sort_values(ascending=False).head(22)
    if len(topic_counts):
        labels = [f"T{t} — {words_by_topic.get(int(t), '')}" for t in topic_counts.index]
        fig, ax = plt.subplots(figsize=(11, max(5, len(topic_counts) * 0.36)))
        ax.barh(labels[::-1], topic_counts.values[::-1])
        ax.set_title(f"{name} — {len(topic_counts)} largest topics (excluding outliers)")
        ax.set_xlabel("Documents assigned to topic")
        ax.grid(axis="x", alpha=.15)
        fig.tight_layout()
        fig.savefig(out / "figures" / f"{name}_topic_sizes.png", dpi=180)
        plt.close(fig)


def plot_2d_map(name, coords, topics, df, labels, out):
    import plotly.express as px
    # Two-dimensional projection for plotting ONLY; HDBSCAN uses a different space.
    map_df = pd.DataFrame({
        "x": coords[:, 0], "y": coords[:, 1],
        "topic": ["Outlier (-1)" if t == -1 else f"T{t}" for t in topics],
        "doc_id": df["doc_id"].astype(str),
        "preview": df["text"].str.slice(0, 220),
    })
    fig = px.scatter(
        map_df, x="x", y="y", color="topic",
        hover_data=["doc_id", "preview"],
        title=f"{name} — 2D document map (UMAP projection)",
        opacity=0.8,
        width=1100, height=780,
    )
    fig.update_traces(marker={"size": 6})
    fig.update_layout(xaxis_title="UMAP-2D 1", yaxis_title="UMAP-2D 2")
    fig.write_html(out / "interactive" / f"{name}_document_map.html",
                   include_plotlyjs=True)
    # Static plot: topic IDs are not directly aligned across configurations.
    fig2, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(coords[:, 0], coords[:, 1], c=topics, s=10, alpha=.65)
    ax.set_title(f"{name} — Spatial distribution of topics")
    ax.set_xlabel("UMAP-2D 1")
    ax.set_ylabel("UMAP-2D 2")
    fig2.tight_layout()
    fig2.savefig(out / "figures" / f"{name}_document_map.png", dpi=180)
    plt.close(fig2)


def export_run(name, config, model, topics, probabilities, df, out, coords):
    tbl = out / "tables"
    ti = model.get_topic_info().copy()
    save_csv(ti, tbl / f"{name}_topic_info.csv")

    topics = np.asarray(topics, dtype=int)
    counts = pd.Series(topics).value_counts().sort_values(ascending=False)
    topic_ids = [int(t) for t in ti["Topic"].tolist() if int(t) != -1]
    # Full list of topic words/weights and qualitative topic summaries.
    rows, label_map = [], {}
    for topic_id in topic_ids:
        items = model.get_topic(topic_id) or []
        label_map[topic_id] = " / ".join(w for w, _ in items[:3])
        for rank, (word, weight) in enumerate(items[:TOP_WORDS], 1):
            rows.append({"topic": topic_id, "rank": rank, "word": word,
                         "c_tf_idf": float(weight)})
    save_csv(pd.DataFrame(rows, columns=["topic", "rank", "word", "c_tf_idf"]),
             tbl / f"{name}_topic_words.csv")

    # BERTopic without calculate_probabilities returns a 1D HDBSCAN cluster
    # membership strength, NOT the LDA probability P(topic | document).
    probabilities = np.asarray(probabilities)
    strengths = probabilities if probabilities.ndim == 1 else np.full(len(df), np.nan)
    assign = pd.DataFrame({
        "doc_id": df["doc_id"], "topic": topics,
        "topic_description": ["OUTLIER" if t == -1 else label_map.get(int(t), "")
                              for t in topics],
        "hdbscan_membership_strength": strengths,
        "text": df["text"],
    })
    save_csv(assign, tbl / f"{name}_document_topics.csv")

    official = model.get_representative_docs() or {}
    representative_rows = []
    # Prioritize BERTopic official representative documents, followed by those
    # with strong cluster membership; preserve the full original texts.
    for topic_id in topic_ids:
        block = assign.loc[assign["topic"] == topic_id].copy()
        official_set = set(official.get(topic_id, []))
        block["bertopic_official_representative"] = block["text"].isin(official_set)
        block = block.sort_values(
            ["bertopic_official_representative", "hdbscan_membership_strength"],
            ascending=[False, False], kind="mergesort"
        ).head(N_REPRESENTATIVES)
        block.insert(0, "representative_rank", np.arange(1, len(block) + 1))
        representative_rows.append(block)
    reps = (pd.concat(representative_rows, ignore_index=True)
            if representative_rows else pd.DataFrame(columns=[
                "representative_rank", *assign.columns, "bertopic_official_representative"
            ]))
    save_csv(reps, tbl / f"{name}_representative_documents.csv")

    plot_result_static(name, counts, label_map, out)
    plot_2d_map(name, coords, topics, df, label_map, out)

    # Native BERTopic plots (independent of LDA).
    if len(topic_ids) >= 2:
        try:
            model.visualize_barchart(top_n_topics=min(12, len(topic_ids)),
                                     n_words=10).write_html(
                out / "interactive" / f"{name}_interactive_topic_words.html",
                include_plotlyjs=True)
        except Exception as exc:
            warnings.warn(f"BERTopic bar chart unavailable for {name}: {exc}")
        try:
            model.visualize_topics().write_html(
                out / "interactive" / f"{name}_topic_relationships.html",
                include_plotlyjs=True)
        except Exception as exc:
            warnings.warn(f"BERTopic topic map unavailable for {name}: {exc}")
        try:
            model.visualize_heatmap(top_n_topics=min(20, len(topic_ids))).write_html(
                out / "interactive" / f"{name}_topic_similarity.html",
                include_plotlyjs=True)
        except Exception as exc:
            warnings.warn(f"BERTopic heatmap unavailable for {name}: {exc}")

    try:
        model.save(str(out / "models" / f"{name}.pkl"),
                   serialization="pickle", save_embedding_model=False)
    except Exception as exc:
        warnings.warn(f"Could not save the pickled model for {name}: {exc}")

    n_topics = len(topic_ids)
    n_outliers = int((topics == -1).sum())
    summary = {
        "run": name, "documents": len(df),
        "topics_discovered_excluding_outliers": n_topics,
        "outlier_documents": n_outliers,
        "outlier_percentage": round(100 * n_outliers / len(df), 2),
        "nonoutlier_documents": int((topics != -1).sum()),
        "umap_n_neighbors": config["umap_n_neighbors"],
        "umap_n_components": config["umap_n_components"],
        "umap_min_dist": config["umap_min_dist"],
        "hdbscan_min_cluster_size": config["hdbscan_min_cluster_size"],
        "hdbscan_min_samples": config["hdbscan_min_samples"],
        "cluster_selection_method": config["cluster_selection_method"],
    }
    print(f"[Result] {name}: {n_topics} topics; {n_outliers} outliers "
          f"({summary['outlier_percentage']}%)", flush=True)
    return summary




# ===============================================================
# REFERENCE CORPUS AND METRICS: explicitly separate from embeddings
# ===============================================================
def prepare_reference(df, out, auto_install=False):
    """Build the shared lemmatised reference corpus and dictionary.

    The same corpus, spaCy lemmatisation and dictionary filters are used by LDA
    and for evaluating both models (see the MIN_DOCUMENT_FREQUENCY,
    MAX_DOCUMENT_PROPORTION and MAX_VOCABULARY_SIZE constants), which were
    defined by the project team. Qwen3 always embeds RAW full texts. Only
    documents left empty by the common dictionary filters are excluded from
    BOTH data and reference evaluation. The spaCy model is downloaded only if
    auto_install is True.
    """
    import spacy
    from gensim.corpora import Dictionary

    try:
        nlp = spacy.load("fr_core_news_sm", disable=["parser", "ner"])
    except OSError:
        if not auto_install:
            raise RuntimeError(
                "spaCy model fr_core_news_sm is missing. Install it with "
                "'python -m spacy download fr_core_news_sm' or rerun with --auto-install.")
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "fr_core_news_sm"])
        nlp = spacy.load("fr_core_news_sm", disable=["parser", "ner"])
    nlp.max_length = max(nlp.max_length, int(df["text"].str.len().max()) + 1000)

    def preprocess(doc):
        result = []
        for t in doc:
            if t.is_stop or t.is_punct or t.is_space or t.like_num or t.like_url or t.like_email:
                continue
            if t.pos_ not in {"NOUN", "VERB", "ADJ", "PROPN"}:
                continue
            lemma = t.lemma_.lower().strip()
            if lemma and len(lemma) > 2 and lemma not in CUSTOM_STOPWORDS:
                result.append(lemma)
        return result

    print("[LDA reference] Building the shared lemmatized vocabulary...", flush=True)
    docs = [preprocess(d) for d in nlp.pipe(df["text"].tolist(), batch_size=50)]
    valid = [i for i, words in enumerate(docs) if words]
    df = df.iloc[valid].reset_index(drop=True)
    docs = [docs[i] for i in valid]
    dic = Dictionary(docs)
    dic.filter_extremes(no_below=MIN_DOCUMENT_FREQUENCY,
                        no_above=MAX_DOCUMENT_PROPORTION,
                        keep_n=MAX_VOCABULARY_SIZE)
    dic.compactify()
    valid = [i for i, words in enumerate(docs) if dic.doc2bow(words)]
    df = df.iloc[valid].reset_index(drop=True)
    docs = [docs[i] for i in valid]
    vocab = set(dic.token2id)
    docs = [[w for w in words if w in vocab] for words in docs]
    lemmas = [" ".join(words) for words in docs]
    if not lemmas:
        raise RuntimeError("No documents remain after shared vocabulary filtering; check the CSV")

    save_csv(pd.DataFrame({"doc_id": df["doc_id"], "text": df["text"],
                           "processed_text": lemmas}),
             out / "corpus" / "tables" / "00_shared_reference_documents.csv")
    save_csv(pd.DataFrame({"word": list(dic.token2id.keys())}),
             out / "corpus" / "tables" / "00_shared_reference_vocabulary.csv")
    print(f"[LDA reference] Documents: {len(df)}; vocabulary size: {len(dic)}", flush=True)
    return df, docs, lemmas, dic


def raw_topic_words(model, top_n=TOP_WORDS):
    return {
        int(t): [w for w, _ in (model.get_topic(int(t)) or [])[:top_n] if w]
        for t in model.get_topic_info()["Topic"].tolist() if int(t) != -1
    }


def shared_topic_words(model, lemmas):
    """Change c-TF-IDF topic WORDS only, never embeddings/UMAP/HDBSCAN/labels."""
    import copy
    from sklearn.feature_extraction.text import CountVectorizer
    shadow = copy.deepcopy(model)
    shared_vectorizer = CountVectorizer(lowercase=False, token_pattern=r"(?u)\b\S+\b")
    shadow.update_topics(lemmas, vectorizer_model=shared_vectorizer,
                         top_n_words=TOP_EVAL_WORDS)
    return raw_topic_words(shadow, TOP_EVAL_WORDS)


def common_metrics(words, processed_docs, dic):
    from gensim.models import CoherenceModel
    all_words = [w for topic in words.values() for w in topic]
    div = (len(set(all_words)) / len(all_words)) if all_words else float("nan")
    valid = [[w for w in topic if w in dic.token2id]
             for topic in words.values()]
    valid = [w for w in valid if len(w) >= 2]
    cv = (float(CoherenceModel(topics=valid, texts=processed_docs,
                               dictionary=dic, coherence="c_v", processes=1).get_coherence())
          if valid else float("nan"))
    return cv, div


def jaccard(a, b):
    aa, bb = set(a), set(b)
    return len(aa & bb) / len(aa | bb) if aa | bb else 0.0


def matched_keyword_jaccard(a, b):
    """Optimally match topic words, independent of topic IDs."""
    from scipy.optimize import linear_sum_assignment
    keys_a, keys_b = list(a), list(b)
    if not keys_a or not keys_b:
        return float("nan")
    sim = np.array([[jaccard(a[i], b[j]) for j in keys_b] for i in keys_a])
    row, col = linear_sum_assignment(-sim)
    return float(sim[row, col].sum() / max(len(keys_a), len(keys_b)))


def compare_labels(a, b):
    from sklearn.metrics import adjusted_rand_score
    a, b = np.asarray(a), np.asarray(b)
    mask = (a != -1) & (b != -1)
    ari_all = float(adjusted_rand_score(a, b))
    ari_non = (float(adjusted_rand_score(a[mask], b[mask]))
               if int(mask.sum()) > 1 else float("nan"))
    return ari_all, ari_non


def experiment_info(name, cfg, seed, labels, raw_words, metric_words, docs, dic):
    labels = np.asarray(labels)
    ks = sorted(set(map(int, labels)) - {-1})
    sizes = [int(np.sum(labels == t)) for t in ks]
    cv, diversity = common_metrics(metric_words, docs, dic)
    return {
        "run": name, "seed": seed, "min_cluster_size": int(cfg[0]),
        "min_samples": int(cfg[1]), "natural_K": len(ks),
        "outlier_documents": int(np.sum(labels == -1)),
        "outlier_percent": 100 * float(np.mean(labels == -1)),
        "largest_topic_percent": (100 * max(sizes) / len(labels)) if sizes else float("nan"),
        "median_topic_size": float(np.median(sizes)) if sizes else float("nan"),
        "coherence_C_v_shared": cv,
        "topic_diversity_shared": diversity,
        "topic_diversity_raw": (len(set(w for ws in raw_words.values() for w in ws)) /
                                sum(len(ws) for ws in raw_words.values()))
                               if raw_words else float("nan"),
    }


def export_words(words, file):
    rows = [{"topic": int(t), "rank": r, "word": w}
            for t, ws in words.items() for r, w in enumerate(ws, 1)]
    save_csv(pd.DataFrame(rows, columns=["topic", "rank", "word"]), file)


def export_compact(name, model, labels, probs, df, out, shared_words):
    """Extra lightweight diagnostics for each parameter/seed configuration."""
    tab = out / "tables"
    export_words(raw_topic_words(model), tab / f"{name}_raw_keywords.csv")
    export_words(shared_words, tab / f"{name}_shared_keywords.csv")
    p = np.asarray(probs) if probs is not None else np.full(len(df), np.nan)
    if p.ndim != 1 or len(p) != len(df):
        p = np.full(len(df), np.nan)
    save_csv(pd.DataFrame({"doc_id": df["doc_id"], "topic": labels,
                           "membership_strength": p}),
             tab / f"{name}_document_assignments.csv")


def plot_line_metric(df, x_col, y_cols, title, out_file):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for col in y_cols:
        ax.plot(df[x_col], df[col], marker="o", label=col)
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def equal_k_seed_reductions(seed, model, labels, raw, lemmas, docs, dic):
    """Equal-K evaluation of ONE natural stability model for every target K.

    Each target K is obtained independently from the natural model: reductions
    work on a deep copy (BERTopic's reduce_topics modifies a model in place), so
    they cannot affect each other, the natural model or any other seed.
    Targets above the natural topic count are recorded as infeasible; seeds and
    clustering parameters are never substituted. A natural K equal to the target
    is feasible and needs no merge. Outliers are kept, as in the seed-42 reductions.
    """
    import copy
    labels = np.asarray(labels, dtype=int)
    natural_k = len(set(labels.tolist()) - {-1})
    has_outliers = bool(np.any(labels == -1))
    rows = []
    for k in CONTROLLED_K:
        row = {"seed": seed, "requested_K": k, "natural_K": natural_k}
        if natural_k < k:
            row.update({"feasible": False, "merge_applied": False,
                        "reason": "natural K is below the requested K"})
            rows.append(row)
            continue
        if natural_k == k:
            labels_k = labels
            raw_w = raw_topic_words(model)
            shared_w = shared_topic_words(model, lemmas)
            merged = False
        else:
            reduced = copy.deepcopy(model)
            # nr_topics counts the outlier topic (-1) when it is present.
            reduced.reduce_topics(raw, nr_topics=k + 1 if has_outliers else k)
            labels_k = np.asarray(reduced.topics_, dtype=int)
            raw_w = raw_topic_words(reduced)
            shared_w = shared_topic_words(reduced, lemmas)
            merged = True
            del reduced
        rec = experiment_info(f"05_equal_k_seed{seed}_K{k}", BASE_HDBSCAN, seed,
                              labels_k, raw_w, shared_w, docs, dic)
        row.update({
            "feasible": True, "merge_applied": merged, "reason": "",
            "actual_K": rec["natural_K"],
            "actual_K_equals_requested": bool(rec["natural_K"] == k),
            "outlier_documents": rec["outlier_documents"],
            "outlier_percent": rec["outlier_percent"],
            "coverage_percent": 100.0 - rec["outlier_percent"],
            "largest_topic_percent": rec["largest_topic_percent"],
            "median_topic_size": rec["median_topic_size"],
            "coherence_C_v_shared": rec["coherence_C_v_shared"],
            "topic_diversity_shared": rec["topic_diversity_shared"],
            "topic_diversity_raw": rec["topic_diversity_raw"],
        })
        rows.append(row)
    # Independence check: the natural model must be untouched by the reductions.
    unchanged = bool(np.array_equal(np.asarray(model.topics_, dtype=int), labels))
    for row in rows:
        row["natural_model_unchanged"] = unchanged
    return rows


def run_all(df, out, embeddings, coords, docs, lemmas, dic):
    import copy
    from itertools import combinations
    raw = df["text"].tolist()
    tables, figures = out / "tables", out / "figures"

    # 1. NATURAL BASELINE: NO fixed K, raw-text topic labels.
    print("\n[1/4] Natural BERTopic baseline, seed 42", flush=True)
    base = make_model(BASE_HDBSCAN, SEED)
    labels, probs = base.fit_transform(raw, embeddings=embeddings)
    labels = np.asarray(labels, dtype=int)
    base_words = raw_topic_words(base)
    base_shared = shared_topic_words(base, lemmas)
    base_summary = experiment_info("01_natural_baseline", BASE_HDBSCAN, SEED,
                                   labels, base_words, base_shared, docs, dic)
    export_run("01_natural_baseline", {"umap_n_neighbors": BASE_UMAP["n_neighbors"],
                                    "umap_n_components": BASE_UMAP["n_components"],
                                    "umap_min_dist": BASE_UMAP["min_dist"],
                                    "hdbscan_min_cluster_size": BASE_HDBSCAN[0],
                                    "hdbscan_min_samples": BASE_HDBSCAN[1],
                                    "cluster_selection_method": "eom"},
               base, labels, probs, df, out, coords)
    export_words(base_shared, tables / "01_natural_baseline_shared_keywords.csv")
    save_csv(pd.DataFrame([base_summary]), tables / "01_NATURAL_BASELINE_METRICS.csv")

    # 2. SENSITIVITY: only HDBSCAN parameters vary; UMAP and seed stay fixed.
    print("\n[2/4] HDBSCAN hyperparameter sensitivity (UMAP held fixed)", flush=True)
    sensitivity = []
    for mcs, ms in HDBSCAN_GRID:
        cfg = (mcs, ms)
        name = f"02_hdbscan_mcs{mcs}_ms{ms}"
        if cfg == BASE_HDBSCAN:
            m, lab, pr, words, sw = base, labels, probs, base_words, base_shared
        else:
            m = make_model(cfg, SEED)
            ll, pr = m.fit_transform(raw, embeddings=embeddings)
            lab = np.asarray(ll, dtype=int)
            words = raw_topic_words(m)
            sw = shared_topic_words(m, lemmas)
        rec = experiment_info(name, cfg, SEED, lab, words, sw, docs, dic)
        rec["ari_all_vs_baseline"], rec["ari_nonoutliers_vs_baseline"] = compare_labels(labels, lab)
        rec["keyword_jaccard_vs_baseline"] = matched_keyword_jaccard(base_shared, sw)
        sensitivity.append(rec)
        export_compact(name, m, lab, pr, df, out, sw)
        print(f"    {cfg}: K={rec['natural_K']}, outlier={rec['outlier_percent']:.1f}%, "
              f"Cv={rec['coherence_C_v_shared']:.3f}", flush=True)
        if cfg != BASE_HDBSCAN:
            del m
    sensitivity_df = pd.DataFrame(sensitivity)
    save_csv(sensitivity_df, tables / "02_HDBSCAN_SENSITIVITY.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = [f"({r['min_cluster_size']},{r['min_samples']})" for r in sensitivity]
    axes[0].bar(names, sensitivity_df["natural_K"])
    axes[0].set_ylabel("Natural topics")
    axes[1].bar(names, sensitivity_df["outlier_percent"])
    axes[1].set_ylabel("Outlier (%)")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=45)
    fig.suptitle("HDBSCAN sensitivity; fixed seed and UMAP")
    fig.tight_layout()
    fig.savefig(figures / "02_HDBSCAN_SENSITIVITY.png", dpi=180)
    plt.close(fig)

    # 3. STABILITY: only UMAP seed varies; embeddings + both clustering settings fixed.
    print("\n[3/4] Stability across random seeds (natural K)", flush=True)
    stability = []
    runs = {}
    equal_k_rows = []  # per-seed equal-K reductions (evaluated while the model is alive)
    for seed in STABILITY_SEEDS:
        name = f"03_stability_seed{seed}"
        if seed == SEED:
            m, lab, pr, words, sw = base, labels, probs, base_words, base_shared
        else:
            m = make_model(BASE_HDBSCAN, seed)
            ll, pr = m.fit_transform(raw, embeddings=embeddings)
            lab = np.asarray(ll, dtype=int)
            words = raw_topic_words(m)
            sw = shared_topic_words(m, lemmas)
        rec = experiment_info(name, BASE_HDBSCAN, seed, lab, words, sw, docs, dic)
        stability.append(rec)
        runs[seed] = {"labels": np.asarray(lab, dtype=int), "words": sw}
        export_compact(name, m, lab, pr, df, out, sw)
        print(f"    seed={seed}: K={rec['natural_K']}, "
              f"outlier={rec['outlier_percent']:.1f}%, Cv={rec['coherence_C_v_shared']:.3f}", flush=True)
        # Equal-K evaluation of this seed's natural model, on deep copies only; the
        # model is released right afterwards, so only one extra model is held at a time.
        equal_k_rows.extend(equal_k_seed_reductions(seed, m, lab, raw, lemmas, docs, dic))
        if seed != SEED:
            del m
    equal_k_seed_df = pd.DataFrame(equal_k_rows)
    save_csv(equal_k_seed_df, tables / "05_EQUAL_K_BERTOPIC_PER_SEED.csv")
    seed_df = pd.DataFrame(stability)
    save_csv(seed_df, tables / "03_STABILITY_SEEDS.csv")
    pairwise = []
    for a, b in combinations(STABILITY_SEEDS, 2):
        ari_all, ari_non = compare_labels(runs[a]["labels"], runs[b]["labels"])
        pairwise.append({"seed_a": a, "seed_b": b, "ari_all": ari_all,
                         "ari_non_outliers": ari_non,
                         "keyword_jaccard": matched_keyword_jaccard(
                             runs[a]["words"], runs[b]["words"])})
    pairs_df = pd.DataFrame(pairwise)
    save_csv(pairs_df, tables / "03_STABILITY_PAIRWISE.csv")
    numeric = ["natural_K", "outlier_percent", "coherence_C_v_shared",
               "topic_diversity_shared", "largest_topic_percent", "median_topic_size"]
    metrics_summary = []
    for col in numeric:
        metrics_summary.append({"metric": col, "mean": seed_df[col].mean(),
                                "std": seed_df[col].std(ddof=1),
                                "min": seed_df[col].min(), "max": seed_df[col].max(),
                                "basis": "5 seeds"})
    for col in ["ari_all", "ari_non_outliers", "keyword_jaccard"]:
        metrics_summary.append({"metric": col, "mean": pairs_df[col].mean(),
                                "std": pairs_df[col].std(ddof=1),
                                "min": pairs_df[col].min(), "max": pairs_df[col].max(),
                                "basis": "10 seed pairs"})
    save_csv(pd.DataFrame(metrics_summary), tables / "03_STABILITY_SUMMARY.csv")
    plot_line_metric(seed_df, "seed", ["natural_K"],
                     "Stability: number of natural topics", figures / "03_STABILITY_TOPICS.png")
    plot_line_metric(seed_df, "seed", ["outlier_percent"],
                     "Stability: outlier percentage", figures / "03_STABILITY_OUTLIERS.png")

    # 4. Controlled reductions ONLY AFTER all natural-BERTopic experiments.
    print("\n[4/4] SECONDARY reductions to K=5/10/15 for controlled LDA comparison", flush=True)
    reductions = []
    base_count = len(base_words)
    has_outliers = bool(np.any(labels == -1))
    for k in CONTROLLED_K:
        if k > base_count:
            print(f"    Skipping K={k}: the natural model contains only {base_count} topics.")
            continue
        reduced = copy.deepcopy(base)
        # BERTopic nr_topics normally counts outlier topic (-1) if present.
        target = k + 1 if has_outliers else k
        reduced.reduce_topics(raw, nr_topics=target)
        labels_k = np.asarray(reduced.topics_, dtype=int)
        raw_w = raw_topic_words(reduced)
        shared_w = shared_topic_words(reduced, lemmas)
        actual_k = len(raw_w)
        rec = experiment_info(f"04_reduced_K{k}", BASE_HDBSCAN, SEED,
                              labels_k, raw_w, shared_w, docs, dic)
        rec.update({"requested_K": k, "actual_K": actual_k,
                    "reduction_of": "01_natural_baseline", "train_new_model": False})
        reductions.append(rec)
        export_words(raw_w, tables / f"04_K{k}_raw_keywords.csv")
        export_words(shared_w, tables / f"04_K{k}_shared_keywords.csv")
        save_csv(pd.DataFrame({"doc_id": df["doc_id"], "topic": labels_k}),
                 tables / f"04_K{k}_document_assignments.csv")
        try:
            reduced.save(str(out / "models" / f"04_reduced_K{k}.pkl"),
                         serialization="pickle", save_embedding_model=False)
        except Exception as exc:
            warnings.warn(f"Could not save reduced model K{k}: {exc}")
        print(f"    K={k}, actual K={actual_k}, Cv={rec['coherence_C_v_shared']:.3f}, "
              f"Diversity={rec['topic_diversity_shared']:.3f}", flush=True)
        del reduced
    reduced_df = pd.DataFrame(reductions)
    save_csv(reduced_df, tables / "04_CONTROLLED_REDUCTIONS.csv")
    if not reduced_df.empty:
        plot_line_metric(reduced_df.sort_values("requested_K"), "requested_K",
                         ["coherence_C_v_shared", "topic_diversity_shared"],
                         "BERTopic topic reductions: LDA-comparable metrics",
                         figures / "04_CONTROLLED_REDUCTIONS_METRICS.png")
    # Export a BERTopic-specific interface for the integrated LDA comparison.
    ready = pd.concat([pd.DataFrame([{**base_summary, "requested_K": "natural"}]),
                       reduced_df], ignore_index=True)
    save_csv(ready, out / "comparison_interface" / "BERTopic_METRICS_FOR_LDA.csv")
    export_words(base_shared, out / "comparison_interface" / "BERTopic_NATURAL_TOPICS_FOR_LDA.csv")
    save_csv(pd.DataFrame({"doc_id": df["doc_id"], "topic": labels}),
             out / "comparison_interface" / "BERTopic_NATURAL_DOCUMENTS_FOR_LDA.csv")
    ordered_hash = hashlib.sha256()
    for value in raw:
        encoded = value.encode("utf-8")
        ordered_hash.update(len(encoded).to_bytes(8, "big"))
        ordered_hash.update(encoded)
    versions = {}
    for pkg in ["numpy", "pandas", "scikit-learn", "spacy", "gensim",
                "sentence-transformers", "transformers", "torch", "umap-learn",
                "hdbscan", "bertopic", "scipy"]:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    report = {
        "ordered_corpus_sha256": ordered_hash.hexdigest(),
        "software_versions": versions,
        "model": EMBEDDING_MODEL_NAME, "embeddings": "whole documents; no chunk averaging",
        "seed": SEED, "stability_seeds": STABILITY_SEEDS,
        "reference_dictionary": {
            "min_df": MIN_DOCUMENT_FREQUENCY, "max_document_proportion": MAX_DOCUMENT_PROPORTION,
            "keep_n": MAX_VOCABULARY_SIZE, "reference_docs": len(df),
            "vocabulary_size": len(dic), "top_n_words": TOP_EVAL_WORDS,
        },
        "baseline_hdbscan": BASE_HDBSCAN, "fixed_umap": BASE_UMAP,
        "hyperparameter_grid": HDBSCAN_GRID, "controlled_reductions": CONTROLLED_K,
        "natural_baseline": base_summary,
        "notes": [
            "LDA and BERTopic share the same filtered spaCy reference corpus and dictionary.",
            "K reductions are post-hoc mergers of natural topics, not independent fitted BERTopic models.",
            "Natural K is HDBSCAN-configuration-dependent, not an objective ground truth.",
            "Cross-model comparisons are written to the separate COMPARISON directory.",
            "C_v measures lexical association only, not topic validity: inspect representative documents.",
        ]
    }
    (out / "RUN_CONFIG.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               default=lambda o: float(o) if hasattr(o, "item") else str(o)),
                                          encoding="utf-8")
    (out / "RESULTS_README.txt").write_text(
        """BERTopic Qwen3 — Analysis guide

01_natural_baseline_*: Natural BERTopic on full original French documents,
                       with representative documents and visualizations.
02_HDBSCAN_SENSITIVITY.csv: Vary only HDBSCAN min_cluster_size and
                            min_samples; UMAP settings and seed stay fixed.
03_STABILITY_SEEDS.csv / 03_STABILITY_PAIRWISE.csv: Vary only the UMAP seed.
04_CONTROLLED_REDUCTIONS.csv: Post-hoc topic merging to K = 5, 10, and 15;
                              this is strictly a secondary analysis.
comparison_interface/BERTopic_METRICS_FOR_LDA.csv: BERTopic metrics formatted
                                                   for comparison with LDA.
Metrics ending in _shared use the same French lemmas and Gensim vocabulary
as LDA. Raw French keywords and bigrams are reserved for interpretability
and visualizations.
Topic reduction does not reassign outliers. Topic keywords alone do not
describe what the documents argue. Both models use the same documents for
shared metrics.
Numerical results are available in the generated CSV tables of this run.
""",
        encoding="utf-8",
    )
    print("\n[COMPLETE] Natural BERTopic, sensitivity, stability, and reductions; files in", out)
    return {"baseline": base_summary, "reduced": reduced_df, "base_keywords": base_shared,
            "natural_assignments": labels, "stability_seeds": seed_df,
            "stability_pairs": pairs_df, "sensitivity": sensitivity_df,
            "equal_k_per_seed": equal_k_seed_df}




# ===============================================================
# LDA – gensim LdaModel with the training settings below (project team's configuration)
# ===============================================================
LDA_K_VALUES = [5, 10, 15]
LDA_PASSES = 20
LDA_ITERATIONS = 200
LDA_CHUNKSIZE = 500
LDA_ALPHA = "auto"
LDA_ETA = "auto"


def lda_fit(corpus, dic, k, seed):
    from gensim.models import LdaModel
    return LdaModel(
        corpus=corpus, id2word=dic, num_topics=k, random_state=int(seed),
        passes=LDA_PASSES, iterations=LDA_ITERATIONS,
        chunksize=LDA_CHUNKSIZE, alpha=LDA_ALPHA, eta=LDA_ETA,
        eval_every=None,
    )


def lda_topic_words(model, k):
    return {t: [w for w, _ in model.show_topic(t, topn=TOP_EVAL_WORDS)]
            for t in range(k)}


def lda_distribution_matrix(model, corpus, k):
    """LDA is probabilistic. Hard dominant assignments used ONLY for internal ARI."""
    dist = np.empty((len(corpus), k), dtype=np.float32)
    for index, bow in enumerate(corpus):
        probs = model.get_document_topics(bow, minimum_probability=0.0)
        row = np.zeros(k, dtype=np.float32)
        for t, p in probs:
            row[int(t)] = p
        dist[index] = row / row.sum() if row.sum() > 0 else np.ones(k) / k
    return dist


def lda_write_baseline(model, k, seed, df, corpus, docs, dic, out):
    """Exports comparable metrics and full LDA probabilistic document-topic mix."""
    tab, fig = out / "tables", out / "figures"
    words = lda_topic_words(model, k)
    cv, diversity = common_metrics(words, docs, dic)
    distribution = lda_distribution_matrix(model, corpus, k)
    dominant = distribution.argmax(axis=1)
    dominant_prob = distribution.max(axis=1)

    word_rows = []
    for t in range(k):
        for rank, (word, p) in enumerate(model.show_topic(t, topn=TOP_EVAL_WORDS), 1):
            word_rows.append({"K": k, "topic": t, "rank": rank,
                              "word": word, "topic_word_probability": float(p)})
    save_csv(pd.DataFrame(word_rows), tab / f"K{k}_topics.csv")

    document_table = pd.DataFrame({"doc_id": df["doc_id"], "text": df["text"],
                                   "dominant_topic": dominant,
                                   "dominant_probability": dominant_prob})
    for t in range(k):
        document_table[f"topic_{t}"] = distribution[:, t]
    save_csv(document_table, tab / f"K{k}_document_topics.csv")

    representative_rows = []
    topic_summaries = []
    prevalence = distribution.mean(axis=0)
    for t in range(k):
        order = np.argsort(-distribution[:, t], kind="stable")[:N_REPRESENTATIVES]
        count = int(np.sum(dominant == t))
        topic_summaries.append({
            "K": k, "topic": t,
            "top_words": ", ".join(words[t]),
            "mean_prevalence": float(prevalence[t]),
            "mean_prevalence_percent": float(prevalence[t] * 100),
            "dominant_documents": count,
            "dominant_share_percent": 100 * count / len(df),
        })
        for rank, idx in enumerate(order, 1):
            representative_rows.append({
                "K": k, "topic": t, "rank": rank,
                "doc_id": df.iloc[int(idx)]["doc_id"],
                "topic_probability": float(distribution[int(idx), t]),
                "text": df.iloc[int(idx)]["text"],
            })
    save_csv(pd.DataFrame(representative_rows), tab / f"K{k}_representative_documents.csv")
    summary = pd.DataFrame(topic_summaries)
    save_csv(summary, tab / f"K{k}_topic_summary.csv")

    summary_by_rank = summary.sort_values("dominant_documents", ascending=True)
    labels = [f"T{int(r.topic)} — " + " / ".join(words[int(r.topic)][:3])
              for r in summary_by_rank.itertuples()]
    fig1, ax = plt.subplots(figsize=(10, max(5, k * 0.53)))
    ax.barh(labels, summary_by_rank["dominant_documents"])
    ax.set_xlabel("Documents with dominant topic")
    ax.set_title(f"LDA K={k}: dominant topic per document")
    fig1.tight_layout()
    fig1.savefig(fig / f"K{k}_dominant_topic_documents.png", dpi=180)
    plt.close(fig1)
    fig2, ax = plt.subplots(figsize=(10, max(5, k * 0.53)))
    ax.barh(labels, summary_by_rank["mean_prevalence_percent"])
    ax.set_xlabel("Average topic weight across corpus (%)")
    ax.set_title(f"LDA K={k}: mean topic prevalence")
    fig2.tight_layout()
    fig2.savefig(fig / f"K{k}_topic_prevalence.png", dpi=180)
    plt.close(fig2)
    return {
        "model": "LDA", "K": int(k), "documents": len(df),
        "vocabulary_size": len(dic), "seed": int(seed),
        "coherence_C_v": float(cv), "topic_diversity": float(diversity),
        "mean_dominant_probability": float(dominant_prob.mean()),
        "median_dominant_probability": float(np.median(dominant_prob)),
    }, words, dominant


def lda_run_all(df, docs, dic, out):
    """Run LDA first: 3 K values, 5 seeds each, seed 42 is full export."""
    from itertools import combinations
    tab, fig = out / "tables", out / "figures"
    bow = [dic.doc2bow(d) for d in docs]
    if len(bow) != len(df) or not all(bow):
        raise RuntimeError("Error: LDA and BERTopic do not have the same filtered documents")

    comparison_rows, seed_rows, pair_rows = [], [], []
    base_words = {}
    for k in LDA_K_VALUES:
        print(f"\n[LDA] K={k}: baseline + stability across {len(STABILITY_SEEDS)} seeds", flush=True)
        runs = {}
        for seed in STABILITY_SEEDS:
            print(f"    Training K={k} seed={seed} ...", flush=True)
            model = lda_fit(bow, dic, k, seed)
            words = lda_topic_words(model, k)
            cv, diversity = common_metrics(words, docs, dic)
            dominant = lda_distribution_matrix(model, bow, k).argmax(axis=1)
            runs[seed] = {"words": words, "dominant": dominant}
            seed_rows.append({"K": k, "seed": int(seed),
                              "coherence_C_v": cv, "topic_diversity": diversity})
            if seed == SEED:
                rec, words, base_dominant = lda_write_baseline(
                    model, k, seed, df, bow, docs, dic, out)
                comparison_rows.append(rec)
                base_words[k] = words
                model.save(str(out / "models" / f"LDA_K{k}_seed{seed}.model"))
            del model

        for first, second in combinations(STABILITY_SEEDS, 2):
            a, b = runs[first], runs[second]
            from sklearn.metrics import adjusted_rand_score
            pair_rows.append({
                "K": k, "seed_a": first, "seed_b": second,
                "keyword_jaccard": matched_keyword_jaccard(a["words"], b["words"]),
                "ARI_dominant_only_INTERNAL": float(adjusted_rand_score(
                    a["dominant"], b["dominant"])),
            })

    overall = pd.DataFrame(comparison_rows).sort_values("K")
    per_seed = pd.DataFrame(seed_rows)
    pairwise = pd.DataFrame(pair_rows)
    metrics_summary = []
    for k in LDA_K_VALUES:
        seeds_k = per_seed[per_seed.K == k]
        pairs_k = pairwise[pairwise.K == k]
        rec = {"K": int(k), "seeds": len(seeds_k), "seed_pairs": len(pairs_k)}
        for col in ["coherence_C_v", "topic_diversity"]:
            rec[f"{col}_mean"] = seeds_k[col].mean()
            rec[f"{col}_std"] = seeds_k[col].std(ddof=1)
        for col in ["keyword_jaccard", "ARI_dominant_only_INTERNAL"]:
            rec[f"{col}_mean"] = pairs_k[col].mean()
            rec[f"{col}_std"] = pairs_k[col].std(ddof=1)
        metrics_summary.append(rec)
    stability_summary = pd.DataFrame(metrics_summary)
    save_csv(overall, tab / "MODEL_COMPARISON.csv")
    save_csv(per_seed, tab / "STABILITY_METRICS_BY_SEED.csv")
    save_csv(pairwise, tab / "STABILITY_PAIRWISE.csv")
    save_csv(stability_summary, tab / "STABILITY_SUMMARY.csv")

    for metric, ylabel in [("coherence_C_v", "C_v (top 10 words)"),
                            ("topic_diversity", "Topic Diversity (top 10 words)")]:
        fig1, ax = plt.subplots(figsize=(8, 5))
        ax.errorbar(stability_summary.K,
                    stability_summary[f"{metric}_mean"],
                    yerr=stability_summary[f"{metric}_std"],
                    fmt="o-", capsize=4, label="Mean ± standard deviation (5 seeds)")
        ax.plot(overall.K, overall[metric], "s--", label="Baseline seed 42")
        ax.set_xticks(LDA_K_VALUES)
        ax.set_xlabel("LDA number of topics K")
        ax.set_ylabel(ylabel)
        ax.set_title(f"LDA: {metric} and variation across seeds")
        ax.legend()
        ax.grid(alpha=.2)
        fig1.tight_layout()
        fig1.savefig(fig / f"MODEL_SELECTION_{metric}.png", dpi=180)
        plt.close(fig1)
    fig2, ax = plt.subplots(figsize=(8, 5))
    ax.plot(stability_summary.K, stability_summary.keyword_jaccard_mean, "o-")
    ax.set_xticks(LDA_K_VALUES)
    ax.set_ylabel("Top-10 keyword Jaccard (optimal topic matching)")
    ax.set_xlabel("LDA number of topics K")
    ax.set_title("LDA: lexical stability (10 seed pairs per K)")
    ax.grid(alpha=.2)
    fig2.tight_layout()
    fig2.savefig(fig / "STABILITY_MATCHED_KEYWORDS.png", dpi=180)
    plt.close(fig2)
    return {"baseline": overall, "stability_per_seed": per_seed,
            "stability_pairs": pairwise, "stability_summary": stability_summary,
            "base_keywords": base_words}


# ===============================================================
# Only defensible LDA-versus-BERTopic comparisons
# ===============================================================
def export_equal_k_multiseed(lda, bert, tables, figures):
    """Multi-seed equal-K comparison: mean and sample SD over the feasible seeds.

    LDA uses its five seeds; BERTopic uses the seeds whose natural model has at
    least K topics. Seeds are NOT paired between the models (corresponding seed
    numbers are unrelated draws), and no significance test is performed. When
    fewer than three seeds are feasible the result is descriptive only.
    """
    per_seed_lda = lda["stability_per_seed"]
    per_seed_bt = bert["equal_k_per_seed"]

    def mean_sd(values):
        s = pd.Series(list(values), dtype=float).dropna()
        return (float(s.mean()) if len(s) else float("nan"),
                float(s.std(ddof=1)) if len(s) > 1 else float("nan"))

    rows = []
    for k in CONTROLLED_K:
        sub = per_seed_lda[per_seed_lda.K == k]
        cv_m, cv_s = mean_sd(sub.coherence_C_v)
        dv_m, dv_s = mean_sd(sub.topic_diversity)
        rows.append({
            "model": "LDA", "K": k, "seeds_total": len(STABILITY_SEEDS),
            "seeds_feasible": len(sub),
            "feasible_seeds": ", ".join(str(int(s)) for s in sorted(sub.seed)),
            "excluded_seeds_with_natural_K": "",
            "C_v_mean": cv_m, "C_v_sd": cv_s, "diversity_mean": dv_m, "diversity_sd": dv_s,
            "outlier_percent_mean": float("nan"), "outlier_percent_sd": float("nan"),
            "largest_topic_percent_mean": float("nan"), "largest_topic_percent_sd": float("nan"),
            "descriptive_only": len(sub) < 3,
            "note": "LDA assigns every document; seeds are not paired with BERTopic seeds",
        })
        block = per_seed_bt[per_seed_bt.requested_K == k]
        feasible = block[block["feasible"].astype(bool)]
        excluded = block[~block["feasible"].astype(bool)]
        cv_m, cv_s = mean_sd(feasible.coherence_C_v_shared)
        dv_m, dv_s = mean_sd(feasible.topic_diversity_shared)
        ou_m, ou_s = mean_sd(feasible.outlier_percent)
        lt_m, lt_s = mean_sd(feasible.largest_topic_percent)
        notes = ["seeds are not paired with LDA seeds"]
        if len(feasible) < 3:
            notes.insert(0, "descriptive only: fewer than 3 feasible seeds")
        if len(excluded):
            notes.append("seeds with fewer natural topics than K are excluded, so the "
                         "aggregate covers a subset of seeds (selection effect)")
        rows.append({
            "model": "BERTopic", "K": k, "seeds_total": len(STABILITY_SEEDS),
            "seeds_feasible": len(feasible),
            "feasible_seeds": ", ".join(str(int(s)) for s in sorted(feasible.seed)),
            "excluded_seeds_with_natural_K": "; ".join(
                f"{int(r.seed)} (natural K={int(r.natural_K)})"
                for r in excluded.sort_values("seed").itertuples()),
            "C_v_mean": cv_m, "C_v_sd": cv_s, "diversity_mean": dv_m, "diversity_sd": dv_s,
            "outlier_percent_mean": ou_m, "outlier_percent_sd": ou_s,
            "largest_topic_percent_mean": lt_m, "largest_topic_percent_sd": lt_s,
            "descriptive_only": len(feasible) < 3, "note": "; ".join(notes),
        })
    save_csv(pd.DataFrame(rows), tables / "09_EQUAL_K_MULTISEED_AGGREGATE.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    colors = {"LDA": "tab:blue", "BERTopic": "tab:orange"}
    offsets = {"LDA": -0.7, "BERTopic": 0.7}
    panels = [(axes[0], "Coherence C_v", "coherence_C_v", "coherence_C_v_shared"),
              (axes[1], "Topic diversity", "topic_diversity", "topic_diversity_shared")]
    for ax, title, lda_col, bt_col in panels:
        for model in ("LDA", "BERTopic"):
            for k in CONTROLLED_K:
                if model == "LDA":
                    values = per_seed_lda.loc[per_seed_lda.K == k, lda_col].astype(float).tolist()
                else:
                    sel = per_seed_bt[(per_seed_bt.requested_K == k)
                                      & per_seed_bt["feasible"].astype(bool)]
                    values = sel[bt_col].astype(float).tolist()
                x = k + offsets[model]
                if values:
                    spread = np.linspace(-0.25, 0.25, len(values)) if len(values) > 1 else [0.0]
                    ax.scatter(x + np.asarray(spread), values, s=28, alpha=.75,
                               color=colors[model], zorder=3)
                if len(values) >= 3:
                    ax.errorbar([x], [np.mean(values)], yerr=[np.std(values, ddof=1)],
                                fmt="D", color="black", markerfacecolor=colors[model],
                                capsize=5, markersize=8, zorder=4)
                label = f"n={len(values)}" + ("" if len(values) >= 3 else " (descriptive)")
                ax.text(x, 0.015, label, transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(CONTROLLED_K)
        ax.set_xticklabels([f"K = {k}" for k in CONTROLLED_K])
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(alpha=.2)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=colors[m], label=m)
               for m in ("LDA", "BERTopic")]
    handles.append(plt.Line2D([], [], marker="D", linestyle="", color="black",
                              markerfacecolor="white", label="mean ± SD (n ≥ 3 seeds)"))
    axes[0].legend(handles=handles, loc="upper right", fontsize=8)
    fig.suptitle("Equal-K comparison across seeds. Points: individual seeds (BERTopic: feasible "
                 "seeds only); seeds are not paired between models", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / "04_EQUAL_K_MULTISEED.png", dpi=200)
    plt.close(fig)


def export_cross_model_comparison(lda, bert, df, out):
    """Equal-K: C_v/diversity; natural: qualitative topic matching, descriptive K.

    No comparison of outliers with LDA (not natively defined); no comparison
    of LDA topic probabilities with HDBSCAN membership strengths.
    """
    tables = out / "tables"
    figures = out / "figures"
    equal_k_rows = []
    for k in LDA_K_VALUES:
        lda_rec = lda["baseline"].loc[lda["baseline"].K == k]
        bt_rec = bert["reduced"].loc[
            (bert["reduced"].requested_K == k) & (bert["reduced"].actual_K == k)
        ] if not bert["reduced"].empty else pd.DataFrame()
        if lda_rec.empty or bt_rec.empty:
            print(f"[Comparison] K={k} is not available for both models: skipping")
            continue
        l = lda_rec.iloc[0]
        b = bt_rec.iloc[0]
        for model, rec, coherence_col, diversity_col, approach in [
            ("LDA", l, "coherence_C_v", "topic_diversity", "trained_with_K"),
            ("BERTopic", b, "coherence_C_v_shared", "topic_diversity_shared",
             "post_hoc_reduction_from_natural"),
        ]:
            equal_k_rows.append({
                "K": int(k), "model": model, "method": approach,
                "documents": len(df), "seed": SEED,
                "coherence_C_v": float(rec[coherence_col]),
                "topic_diversity": float(rec[diversity_col]),
                "reference_top_n_words": TOP_EVAL_WORDS,
            })
    if not equal_k_rows:
        raise RuntimeError("No common controlled-K results are available for comparison")
    controlled = pd.DataFrame(equal_k_rows).sort_values(["K", "model"])
    save_csv(controlled, tables / "01_EQUAL_K_COMPARABLE_METRICS.csv")
    delta = []
    for k in sorted(controlled.K.unique()):
        block = controlled[controlled.K == k].set_index("model")
        if set(block.index) != {"LDA", "BERTopic"}:
            continue
        delta.append({"K": k,
                      "delta_C_v_BERTopic_minus_LDA": float(block.loc["BERTopic", "coherence_C_v"]
                                                           - block.loc["LDA", "coherence_C_v"]),
                      "delta_diversity_BERTopic_minus_LDA": float(block.loc["BERTopic", "topic_diversity"]
                                                                - block.loc["LDA", "topic_diversity"])})
    save_csv(pd.DataFrame(delta), tables / "02_EQUAL_K_DIFFERENCES.csv")
    export_equal_k_multiseed(lda, bert, tables, figures)

    for key, title in [("coherence_C_v", "Coherence C_v"),
                        ("topic_diversity", "Topic Diversity")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for model in ("LDA", "BERTopic"):
            sub = controlled[controlled.model == model].sort_values("K")
            ax.plot(sub.K, sub[key], "o-", label=model)
        ax.set_xticks(sorted(controlled.K.unique()))
        ax.set_xlabel("Number of topics K (equal granularity)")
        ax.set_ylabel(title)
        ax.set_title(f"LDA vs BERTopic: {title} (seed 42)")
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / f"01_EQUAL_K_{key}.png", dpi=200)
        plt.close(fig)

    # Natural BERTopic vs LDA (baseline K=10): MATCHING WITHOUT topic-number forcing.
    # All words use the SAME lemmatized vocabulary; pairwise Jaccard is descriptive.
    base_k = 10 if 10 in lda["base_keywords"] else sorted(lda["base_keywords"])[0]
    lda_words = lda["base_keywords"][base_k]
    bt_words = bert["base_keywords"]
    lkeys, bkeys = sorted(lda_words), sorted(bt_words)
    sim = np.array([[jaccard(lda_words[i], bt_words[j]) for j in bkeys]
                    for i in lkeys], dtype=float)
    similarity = pd.DataFrame(sim,
                              index=[f"LDA_{i}" for i in lkeys],
                              columns=[f"BERTopic_{j}" for j in bkeys])
    similarity.index.name = "LDA_topic"
    similarity.to_csv(tables / "03_NATURAL_TOPIC_JACCARD_MATRIX.csv", encoding="utf-8-sig")
    pairs = []
    for a_i, lt in enumerate(lkeys):
        for b_i, bt in enumerate(bkeys):
            pairs.append({"LDA_K": base_k, "LDA_topic": lt,
                          "BERTopic_natural_topic": bt,
                          "keyword_jaccard_top10": float(sim[a_i, b_i]),
                          "LDA_keywords": ", ".join(lda_words[lt]),
                          "BERTopic_keywords": ", ".join(bt_words[bt])})
    save_csv(pd.DataFrame(pairs).sort_values("keyword_jaccard_top10", ascending=False),
             tables / "04_ALL_CROSS_MODEL_TOPIC_PAIRS.csv")
    # Keep many-to-one/one-to-many possible: no Hungarian one-to-one matching imposed.
    top_matches = pd.DataFrame([max((p for p in pairs if p["LDA_topic"] == lt),
                                    key=lambda row: row["keyword_jaccard_top10"])
                                for lt in lkeys])
    save_csv(top_matches, tables / "05_TOP_BERTopic_MATCH_FOR_EACH_LDA_TOPIC.csv")
    fig, ax = plt.subplots(figsize=(max(9, len(bkeys) * .38), max(5, len(lkeys) * .45)))
    im = ax.imshow(sim, vmin=0, vmax=1, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(bkeys)), labels=[f"B{t}" for t in bkeys], rotation=70)
    ax.set_yticks(range(len(lkeys)), labels=[f"L{t}" for t in lkeys])
    ax.set_xlabel("Natural BERTopic topic B")
    ax.set_ylabel(f"LDA K={base_k}, topic L")
    ax.set_title("Topic lexical similarity (Jaccard, top 10 words)")
    fig.colorbar(im, ax=ax, label="Jaccard")
    fig.tight_layout()
    fig.savefig(figures / "03_NATURAL_TOPIC_MATCH_HEATMAP.png", dpi=200)
    plt.close(fig)

    # Structural properties are documented, not treated as comparable performance metrics.
    architecture = pd.DataFrame([
        {"model": "LDA", "main_topic_count": base_k,
         "topic_count_selection": "K fixed BEFORE training, grid 5/10/15",
         "document_representation": "Probability distribution over all K topics",
         "outliers": "NOT_APPLICABLE (not a native LDA concept)"},
        {"model": "BERTopic", "main_topic_count": int(bert["baseline"]["natural_K"]),
         "topic_count_selection": "Automatically induced by HDBSCAN for baseline settings",
         "document_representation": "HDBSCAN hard cluster; possible Topic -1",
         "outliers": "BERTopic-only diagnostic: see BERTopic/tables"},
    ])
    save_csv(architecture, tables / "06_MODEL_ARCHITECTURE_DESCRIPTIVE.csv")

    # Stability NOT made into an unfair head-to-head: LDA at fixed K, BERTopic natural K.
    stability = []
    lda_stability = lda["stability_summary"]
    for r in lda_stability.itertuples():
        stability.append({"model": "LDA", "setting": f"K={int(r.K)}",
                          "n_seed_pairs": int(r.seed_pairs),
                          "within_model_matched_keyword_jaccard_mean": float(r.keyword_jaccard_mean),
                          "interpretation": "fixed-K topic lexical stability"})
    stability.append({"model": "BERTopic", "setting": "natural K (can vary by seed)",
                      "n_seed_pairs": len(bert["stability_pairs"]),
                      "within_model_matched_keyword_jaccard_mean": float(
                          bert["stability_pairs"].keyword_jaccard.mean()),
                      "interpretation": "variable-K topic lexical stability; NOT directly equal-K"})
    save_csv(pd.DataFrame(stability), tables / "07_STABILITY_DESCRIPTIVE_NOT_EQUAL_K.csv")

    # Blank interpretability form for manual rating by human raters.
    # Both groups have the same K, so the blinded exercise is meaningful.
    bt_k10_file = out.parent / "BERTopic" / "tables" / "04_K10_shared_keywords.csv"
    if bt_k10_file.exists() and 10 in lda["base_keywords"]:
        bwords_df = pd.read_csv(bt_k10_file, encoding="utf-8-sig")
        if not bwords_df.empty:
            forms = []
            for tid, terms in lda["base_keywords"][10].items():
                forms.append({"source": "LDA", "topic": int(tid),
                              "words": ", ".join(terms)})
            for tid, block in bwords_df.groupby("topic", sort=True):
                terms = block.sort_values("rank")["word"].head(TOP_EVAL_WORDS).tolist()
                forms.append({"source": "BERTopic", "topic": int(tid),
                              "words": ", ".join(terms)})
            rng = np.random.default_rng(2026)
            order = rng.permutation(len(forms))
            key_rows, blind_rows = [], []
            for order_pos, idx in enumerate(order, 1):
                item = forms[int(idx)]
                case = f"ITEM_{order_pos:02d}"
                key_rows.append({"blind_id": case, "model": item["source"],
                                 "topic": item["topic"]})
                blind_rows.append({"blind_id": case, "top10_words": item["words"],
                                   "rater_1_topic_label": "", "rater_1_clarity_1to5": "",
                                   "rater_1_distinctness_1to5": "",
                                   "rater_2_topic_label": "", "rater_2_clarity_1to5": "",
                                   "rater_2_distinctness_1to5": ""})
            save_csv(pd.DataFrame(blind_rows), tables / "08_BLIND_INTERPRETABILITY_FORM_FILL_MANUALLY.csv")
            save_csv(pd.DataFrame(key_rows), tables / "08_BLIND_INTERPRETABILITY_KEY_DO_NOT_SHARE.csv")

    (out / "INTERPRETATION_NOTES.txt").write_text(
        """COMPARISON: METHODOLOGY AND LIMITATIONS

01–02: C_v coherence and Topic Diversity are the ONLY quality metrics
compared directly at equal K. Both models use the same documents,
reference vocabulary, ten words per topic, and baseline seed 42.
LDA is trained at each preset K; BERTopic equal-K results are POST-HOC
hierarchical merges of natural clusters, not independent cluster fits.

03–05: Keyword-based Jaccard correspondence and heatmap are descriptive.
No one-to-one matching is imposed and keywords alone do not show what the
documents argue. Low lexical overlap does not prove semantic dissimilarity.

06: Architectural differences are descriptive, not performance scores.
LDA outliers = N/A (not 0%); only BERTopic/HDBSCAN has Topic -1 outliers.

07: Within-model seed stability is reported separately for LDA and BERTopic.
Because natural BERTopic K may change with the seed, the stability means
should NOT be treated as a directly equal-K model ranking.
Hard-label ARI for LDA dominant topics and BERTopic clusters is saved only
as an internal diagnostic, not compared head-to-head across algorithms.

08: The blind interpretability form is intentionally empty. Human raters
must fill it out. Keep the model/topic identification key separate from
any blinded raters.

Interpreting topics requires reading representative source documents and
qualitative analysis; this step is not automated.
""",
        encoding="utf-8",
    )
    print("[Comparison] Tables and figures saved in:", out, flush=True)
    return controlled


def _ordered_corpus_digest(raw):
    h = hashlib.sha256()
    for text_value in raw:
        buf = text_value.encode("utf-8")
        h.update(len(buf).to_bytes(8, "big"))
        h.update(buf)
    return h.hexdigest()


def environment_info():
    """Record interpreter, platform and extra package versions for the run manifest.

    Uses only the standard library. Anything unavailable is recorded as "unknown";
    this function never raises, so metadata collection cannot stop the pipeline.
    """
    def safe(function):
        try:
            return function()
        except Exception:
            return "unknown"

    extra_packages = ["matplotlib", "plotly", "packaging", "numba", "llvmlite",
                      "pynndescent"]
    return {
        "python": safe(platform.python_version),
        "operating_system": safe(platform.platform),
        "hardware_architecture": safe(platform.machine),
        "additional_package_versions": {
            pkg: safe(lambda pkg=pkg: metadata.version(pkg)) for pkg in extra_packages},
        "spacy_model_fr_core_news_sm": safe(lambda: metadata.version("fr-core-news-sm")),
    }


def save_status(out, phase):
    (out / "metadata" / "RUN_STATUS.json").write_text(
        json.dumps({"phase": phase, "completed": phase == "COMPLETE",
                    "last_updated_local": datetime.now().isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    args = arguments()
    ensure_dependencies(audit_only=args.audit_only, auto_install=args.auto_install)
    load_scientific_libraries()
    project, source, out, cache = project_paths(args)
    # Validate the input BEFORE anything in the output directory can be deleted.
    initial_df, original_n = load_corpus(source)
    if source == out or out in source.parents:
        raise ValueError(
            f"The input file must not be inside the output directory ({out}), "
            "because that directory may be cleared.")
    reset_output(project, out, overwrite=args.overwrite)
    save_status(out, "STARTED")
    if args.audit_only:
        corpus_audit(initial_df, original_n, out, source)
        save_status(out, "AUDIT_ONLY")
        print("[Complete] Audit only; LDA and BERTopic were not trained.")
        return

    # One common corpus, reference vocabulary and dictionary for BOTH algorithms.
    df, docs, lemmas, dic = prepare_reference(
        initial_df, out, auto_install=args.auto_install)
    if any(not row for row in docs):
        raise RuntimeError("Empty documents remain after shared preprocessing")
    corpus_audit(df, original_n, out, source)
    save_csv(pd.DataFrame({"doc_id": df.doc_id,
                           "filtered_lemma_count": [len(t) for t in docs]}),
             out / "corpus" / "tables" / "00_final_documents_check.csv")

    print("\n" + "=" * 70 + "\nSTAGE 1/3 — LDA K=5,10,15 + stability\n" + "=" * 70)
    lda = lda_run_all(df, docs, dic, out / "LDA")
    save_status(out, "LDA_COMPLETE")

    print("\n" + "=" * 70 + "\nSTAGE 2/3 — Qwen3 + natural BERTopic / sensitivity / stability / reductions\n" + "=" * 70)
    import torch
    from sentence_transformers import SentenceTransformer
    from umap import UMAP
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Qwen3] {EMBEDDING_MODEL_NAME} (device={device})", flush=True)
    if device == "cpu":
        print("[Qwen3] Warning: full-document encoding on CPU can be slow and memory-intensive")
    encoder = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
    audit_csv = out / "corpus" / "tables" / "00_document_length_audit.csv"
    audit = pd.read_csv(audit_csv, encoding="utf-8-sig")
    lengths = audit_transformer_tokens(df, audit, out, encoder)
    vectors = compute_embeddings(df, lengths, encoder, cache)
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()
    coords = UMAP(n_neighbors=15, n_components=2, min_dist=.15,
                  metric="cosine", random_state=SEED).fit_transform(vectors)
    bert = run_all(df, out / "BERTopic", vectors, coords, docs, lemmas, dic)
    save_status(out, "BERTOPIC_COMPLETE")

    print("\n" + "=" * 70 + "\nSTAGE 3/3 — COMPARISON (shared evaluation metrics)\n" + "=" * 70)
    compared = export_cross_model_comparison(lda, bert, df, out / "COMPARISON")

    versions = {}
    for pkg in ["numpy", "pandas", "gensim", "scikit-learn", "spacy",
                "sentence-transformers", "transformers", "torch", "umap-learn",
                "hdbscan", "bertopic", "scipy"]:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    manifest = {
        "input_csv": str(source), "output_directory": str(out),
        "documents": len(df), "vocabulary_size": len(dic),
        "ordered_document_text_sha256": _ordered_corpus_digest(df.text.tolist()),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_processing": "whole document; fail if exceeding context window; no chunk averaging",
        "embedding_cache_outside_output": str(cache),
        "model_versions": versions,
        "environment": environment_info(),
        "lda": {"K": LDA_K_VALUES, "passes": LDA_PASSES,
                "iterations": LDA_ITERATIONS, "chunksize": LDA_CHUNKSIZE,
                "alpha": LDA_ALPHA, "eta": LDA_ETA},
        "bertopic": {"umap": BASE_UMAP, "hdbscan_baseline": BASE_HDBSCAN,
                     "hdbscan_grid": HDBSCAN_GRID,
                     "natural_K": bert["baseline"]["natural_K"],
                     "controlled_reductions": CONTROLLED_K},
        "seed_baseline": SEED, "stability_seeds": STABILITY_SEEDS,
        "evaluation": {"top_n_words": TOP_EVAL_WORDS,
                       "same_reference_dictionary": True,
                       "shared_dictionary_no_below": MIN_DOCUMENT_FREQUENCY,
                       "shared_dictionary_no_above": MAX_DOCUMENT_PROPORTION,
                       "direct_comparison": ["C_v", "topic_diversity"],
                       "outliers_in_LDA": "NOT_APPLICABLE"},
    }
    (out / "metadata" / "RUN_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    save_status(out, "COMPLETE")
    print("\n[FINISHED] All results are in:", out, flush=True)
    print("[Privacy] The outputs may contain original citizen contributions; "
          "do not share them publicly without a privacy review.", flush=True)
    print("[Equal-K comparisons]", compared.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
