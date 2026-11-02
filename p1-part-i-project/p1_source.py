# %% [markdown]
# # Part I project: five classifiers, 50,000 film reviews
#
# *What's Under the Hood?* Part I covered five methods: linear regression (Lecture 1), logistic regression (Lecture 2),
# $k$-nearest neighbours (Lecture 3), Naive Bayes (Lecture 4) and the support vector machine (Lecture 5). Each lecture
# made claims about its method. This notebook puts all five to work on one problem, deciding whether a film review is
# positive or negative, and tests one claim per lecture against real data.
#
# | Lecture | Claim tested here |
# |---|---|
# | 1 Linear regression | Least squares on 0/1 labels is not a probability model: its predictions leave $[0,1]$. |
# | 2 Logistic regression | The coefficients are readable as word evidence, and the probabilities are calibrated. |
# | 3 $k$-nearest neighbours | Accuracy depends on $k$, and distances behave badly in very high dimension. |
# | 4 Naive Bayes | The classifier is good but its probabilities are overconfident. |
# | 5 Support vector machine | The solution depends only on the support vectors; the other reviews can be deleted. |
#
# A learning curve compares all of them as the training set grows, which tests the generative-discriminative result
# of Ng and Jordan (2002): Naive Bayes should lead with little data and logistic regression should overtake it.
#
# **Data.** The Large Movie Review Dataset (Maas et al., 2011): 25,000 training and 25,000 test reviews from IMDb,
# balanced between positive and negative. The notebook downloads the published Parquet files (copy maintained by the
# Stanford NLP group on Hugging Face) on first run and verifies their SHA-256 checksums.
#
# **Protocol.** The data are audited and cleaned in the open (§1), with every step logged and checked. Hyperparameters are chosen on a validation split taken from the training set. The test set is used
# once per model, for the reported numbers. All random choices are seeded.

# %%
import hashlib, html, os, re, time, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, log_loss

SEED = 0
rng = np.random.default_rng(SEED)
DATA_DIR = Path(os.environ.get("WUTH_DATA", Path.home() / ".cache" / "wuth" / "imdb"))
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print(f"numpy {np.__version__} | pandas {pd.__version__} | scikit-learn {sklearn.__version__} | data: {str(DATA_DIR).replace(str(Path.home()), '~')}")

# %% [markdown]
# ## 1. Data: provenance, audit and cleaning
#
# Every number later in this notebook depends on this section, so it is done in the open. The pattern is the same for
# each problem: show the evidence, explain why it matters for the models, fix it with a function whose effect is
# logged, and finish with assertions that fail loudly if a later change breaks a guarantee. Cleaning rules are designed
# by looking at the data, and the same rules are applied to both splits; the only cross-split operation is the leakage
# check in §1.4.
#
# ### 1.0 Obtaining the data
#
# The files are fetched once and cached outside the repository. Their SHA-256 checksums, as published by Hugging Face,
# are written into the code below. That records exactly which data the results rest on, lets the check run without a
# network connection, and makes the notebook stop if the files ever differ from the ones analysed here.

# %%
HF = "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text"
SHA256 = {  # published checksums of the files analysed in this notebook
    "train": "db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c",
    "test":  "b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da",
}

def fetch_imdb(data_dir: Path) -> dict:
    """Load the train/test Parquet files, downloading any that are missing, and verify their SHA-256 checksums.

    The network is used only when a file is not already cached. Returns {"train": DataFrame, "test": DataFrame}
    with columns text (str) and label (0 = negative, 1 = positive). Raises ValueError on a checksum mismatch.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for split, expected in SHA256.items():
        path = data_dir / f"{split}.parquet"
        if not path.exists():
            with urllib.request.urlopen(f"{HF}/{split}-00000-of-00001.parquet", timeout=120) as r:
                tmp = path.with_suffix(".part"); tmp.write_bytes(r.read()); tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} does not match the published checksum; delete it to download again")
        out[split] = pd.read_parquet(path)
    return out

raw = fetch_imdb(DATA_DIR)

CLEANING_LOG = []
def log_step(step, train_df, test_df, note=""):
    """Append the row counts after a cleaning step to CLEANING_LOG."""
    CLEANING_LOG.append({"step": step, "train rows": len(train_df), "test rows": len(test_df), "note": note})

log_step("downloaded and verified", raw["train"], raw["test"], "SHA-256 checksums match the published files")

# %% [markdown]
# ### 1.1 First look
#
# Before changing anything: what columns and types are there, is anything missing, are the classes balanced, and what
# do the extremes look like? The shortest and longest reviews are where truncated, empty or junk records usually show
# up.

# %%
for name, df in raw.items():
    words = df.text.str.split().str.len()
    print(f"{name:5s}: {len(df):,} rows | columns {dict(df.dtypes.astype(str))} | missing values {int(df.isna().sum().sum())} | "
          f"positive {df.label.mean():.1%} | words per review: min {words.min()}, median {words.median():.0f}, max {words.max():,}")

shortest = raw["train"].assign(words=raw["train"].text.str.split().str.len()).nsmallest(3, "words")
print("\nshortest training reviews:")
for _, r in shortest.iterrows():
    print(f"  [{r.words} words, label {r.label}] {r.text!r}")

fig, ax = plt.subplots(figsize=(7, 3))
for name, df in raw.items():
    ax.hist(df.text.str.split().str.len(), bins=np.logspace(0.5, 3.5, 60), alpha=0.6, label=name)
ax.set(xscale="log", xlabel="words per review (log scale)", ylabel="reviews", title="Review lengths")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG_DIR / "p1_data_lengths.png", dpi=150); plt.show()

# %% [markdown]
# Nothing is missing and both splits are exactly balanced. The shortest reviews are short but genuine, so no length
# filter is needed. Three problems need attention: markup in the text, repeated reviews, and reviews that appear in
# both splits.
#
# ### 1.2 Markup and encoding
#
# The reviews were scraped from web pages, and some HTML survived. If it is left in, the tokeniser of §2 turns the
# line-break tag `<br />` into a "word" `br` that appears in most reviews and carries no sentiment.

# %%
all_text = pd.concat([raw["train"].text, raw["test"].text])
tags = all_text.str.findall(r"<[^>]{1,20}>").explode().dropna().value_counts()
print("angle-bracket tokens found (count):", tags.head(8).to_dict())
print(f"reviews containing <br />: {all_text.str.contains('<br />', regex=False).mean():.1%}")
entities = all_text.str.findall(r"&#?\w+;").explode().dropna().value_counts()
print("HTML character entities (count):", entities.head(6).to_dict())

# %% [markdown]
# Most of what sits inside angle brackets is markup, but not all of it: `<grin>`, `< Cough >` and `<SPOILER>` were typed
# by reviewers. A blanket rule such as "delete everything between `<` and `>`" would delete their words along with the
# markup. The fix therefore names exactly the tags to remove (line breaks, horizontal rules and italics, the only markup
# in the list above) and replaces each with a space,
# so that words either side of a line break do not run together. Character entities such as `&#8230;` (an ellipsis)
# are decoded.

# %%
MARKUP = re.compile(r"<br\s*/?>|<hr\s*/?>|</?i>", flags=re.IGNORECASE)

def strip_markup(text: str) -> str:
    """Replace line-break, horizontal-rule and italic tags with a space and decode HTML character entities.

    Anything else in angle brackets (e.g. "<grin>", "<SPOILER>") is the reviewer's own text and is left untouched.
    """
    return html.unescape(MARKUP.sub(" ", text))

example = next(t for t in all_text if "<grin>" in t)
i = example.index("<grin>")
print("blanket rule :", re.sub(r"<[^>]+>", " ", example)[max(0, i - 60):i + 30].replace("\n", " "))
print("targeted rule:", strip_markup(example)[max(0, i - 60):i + 30].replace("\n", " "))

stage = {k: v.assign(text=v.text.map(strip_markup)) for k, v in raw.items()}
changed = sum((stage[k].text != raw[k].text).sum() for k in raw)
log_step("markup removed, entities decoded", stage["train"], stage["test"], f"{changed:,} reviews changed, none removed")

# %% [markdown]
# ### 1.3 Duplicates within each split
#
# A review that appears twice in the training set is learned from twice, and one that appears twice in the test set is
# scored twice. Exact copies are easy to find. Copies that differ only in capitalisation, punctuation or spacing (the
# same review saved twice) are found by comparing a normalised key instead of the raw text.
#
# Before dropping copies, check that they agree on the label. If two copies disagreed, at least one would be mislabelled
# and we could not tell which; the safe choice would be to drop every copy.

# %%
def norm_key(text: str) -> str:
    """Comparison key: lower case, letters and digits only, single spaces. Used to detect duplicates, never as model input."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()

def dedupe(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop repeated reviews (same normalised key), keeping the first copy; drop every copy of a key whose labels conflict."""
    df = df.assign(key=df.text.map(norm_key))
    exact = int(df.text.duplicated().sum())
    near = int(df.key.duplicated().sum()) - exact
    conflict_keys = df.groupby("key").label.nunique().loc[lambda s: s > 1].index
    print(f"{name:5s}: {exact} exact extra copies, {near} more after normalisation, {len(conflict_keys)} duplicated reviews with conflicting labels")
    return df[~df.key.isin(conflict_keys)].drop_duplicates("key").reset_index(drop=True)

stage = {k: dedupe(v, k) for k, v in stage.items()}
log_step("duplicates removed within each split", stage["train"], stage["test"], "kept the first copy; no label conflicts found")

# %% [markdown]
# ### 1.4 Leakage between the splits
#
# The test set is meant to measure performance on reviews the model has never seen. A test review that is also in the
# training set measures memory instead, and inflates the score. Overlapping reviews are removed from the test set and
# kept in the training set: the training data is what the models learn from, while the test set only has to be unseen.
# The comparison uses the normalised key from §1.3.

# %%
overlap = stage["test"].key.isin(set(stage["train"].key))
both = stage["test"][overlap].merge(stage["train"][["key", "label"]], on="key", suffixes=("_test", "_train"))
print(f"test reviews also present in train: {int(overlap.sum())}; of these, labels disagree for {int((both.label_test != both.label_train).sum())}")
stage["test"] = stage["test"][~overlap].reset_index(drop=True)
log_step("test reviews also in train removed", stage["train"], stage["test"], f"{int(overlap.sum())} removed from test")

cleaning = pd.DataFrame(CLEANING_LOG)
cleaning

# %% [markdown]
# ### 1.5 Checks
#
# Assertions record what the cleaned data guarantees. If the source data or a cleaning rule changes, the notebook stops
# here instead of producing quietly different results later.

# %%
train_full, test = stage["train"], stage["test"]
for name, df in (("train", train_full), ("test", test)):
    assert df.text.str.strip().str.len().gt(0).all(), f"{name}: empty review"
    assert set(df.label.unique()) == {0, 1}, f"{name}: unexpected labels"
    assert not df.key.duplicated().any(), f"{name}: duplicates remain"
    assert not df.text.str.contains(MARKUP).any(), f"{name}: markup remains"
    assert abs(df.label.mean() - 0.5) < 0.01, f"{name}: class balance has drifted"
assert not set(train_full.key) & set(test.key), "train and test overlap"
print(f"all checks passed: {len(train_full):,} training and {len(test):,} test reviews, "
      f"{train_full.label.mean():.1%} and {test.label.mean():.1%} positive")

# validation split for every hyperparameter choice; the test set is not touched until the final evaluation
train, val = train_test_split(train_full, test_size=0.2, stratify=train_full.label, random_state=SEED)
y_tr, y_val, y_trf, y_te = (d.label.to_numpy() for d in (train, val, train_full, test))
print(f"tuning split: {len(train):,} train / {len(val):,} validation")

# %% [markdown]
# ## 2. One shared representation
#
# Every model sees the same vocabulary: words (lower-cased) that occur in at least 5 training reviews and in at most
# half of them. Each review becomes a vector of word counts $c \in \mathbb{N}^p$. The counts go to Naive Bayes
# unchanged, because the multinomial model of Lecture 4 is defined on counts. The other four models receive TF-IDF
# vectors normalised to unit length, so that a long review does not count for more than a short one and words that
# appear everywhere carry little weight.
#
# The vocabulary is built from training text only. It is fitted twice: on the tuning split, for model selection, and
# on the full training set, for the final models.

# %%
def featurise(fit_text, *other_texts):
    """Fit vocabulary and IDF weights on fit_text; return (counts, tfidf) pairs for fit_text and each of other_texts."""
    cv = CountVectorizer(lowercase=True, min_df=5, max_df=0.5, token_pattern=r"(?u)\b\w[\w']*\b", dtype=np.float64)
    tf = TfidfTransformer(sublinear_tf=True)
    C = [cv.fit_transform(fit_text)] + [cv.transform(t) for t in other_texts]
    T = [tf.fit_transform(C[0])] + [tf.transform(c) for c in C[1:]]
    return cv, list(zip(C, T))

cv_tune, ((C_tr, X_tr), (C_val, X_val)) = featurise(train.text, val.text)
cv_full, ((C_trf, X_trf), (C_te, X_te)) = featurise(train_full.text, test.text)
vocab = cv_full.get_feature_names_out()
assert "br" not in cv_full.vocabulary_, "markup leaked into the vocabulary (see §1.2)"
print(f"vocabulary: {len(vocab):,} words | reviews: {X_trf.shape[0]:,} train, {X_te.shape[0]:,} test")
print(f"average distinct words per review: {np.diff(X_trf.indptr).mean():.0f}  (sparsity {1 - X_trf.nnz / np.prod(X_trf.shape):.4%})")

# %% [markdown]
# There are about as many features as training reviews. That is the regime discussed in Lectures 1 and 5: ordinary
# least squares has no unique solution, and margin-based capacity control matters.

# %%
RESULTS, VAL = {}, {}   # test metrics; validation accuracy at the chosen hyperparameter

def evaluate(name, y_true, score, proba=None, fit_seconds=None):
    """Record test metrics. score: real-valued decision score (higher = positive); proba: P(positive) if the model has one."""
    pred = (score > 0).astype(int) if proba is None else (proba >= 0.5).astype(int)
    r = {"accuracy": accuracy_score(y_true, pred), "ROC-AUC": roc_auc_score(y_true, score)}
    if proba is not None:
        p = np.clip(proba, 1e-12, 1 - 1e-12)
        r.update({"log-loss": log_loss(y_true, p), "Brier": brier_score_loss(y_true, p), "ECE": ece(y_true, p)})
    if fit_seconds is not None:
        r["fit time (s)"] = fit_seconds
    RESULTS[name] = r
    return r

def ece(y_true, p, bins=10):
    """Expected calibration error with equal-width bins on P(positive): sum_b (n_b/n) |mean(y)_b - mean(p)_b|."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum((idx == b).mean() * abs(y_true[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any())

def reliability(y_true, p, bins=10):
    """Mean predicted probability and observed positive rate in each non-empty equal-width bin."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    keep = [b for b in range(bins) if (idx == b).any()]
    return np.array([p[idx == b].mean() for b in keep]), np.array([y_true[idx == b].mean() for b in keep]), np.array([(idx == b).sum() for b in keep])

# %% [markdown]
# ## 3. Lecture 1: least squares on 0/1 labels
#
# Code the labels as $y \in \{0,1\}$ and fit $\hat y = x^\top\beta + \beta_0$ by least squares, classifying a review as
# positive when $\hat y > 0.5$. With more features than reviews, $X^\top X$ is singular and the least-squares problem
# has infinitely many exact solutions (Lecture 1, §18). `LinearRegression` returns one of them, so we fit both that and
# ridge regression, whose penalty $\lambda\|\beta\|^2$ restores a unique, stable solution. The penalty $\lambda$ is
# chosen on the validation split. The question for both: how often does a "probability" fall outside $[0,1]$?

# %%
t0 = time.perf_counter()
ols = LinearRegression().fit(X_trf, y_trf)
t_ols = time.perf_counter() - t0
yhat_ols_tr, yhat_ols = ols.predict(X_trf), ols.predict(X_te)

lam_grid = [0.1, 0.3, 1, 3, 10, 30]
val_acc = {lam: accuracy_score(y_val, Ridge(alpha=lam).fit(X_tr, y_tr).predict(X_val) > 0.5) for lam in lam_grid}
lam = max(val_acc, key=val_acc.get)
VAL["Linear regression (ridge)"] = val_acc[lam]
t0 = time.perf_counter()
ridge = Ridge(alpha=lam).fit(X_trf, y_trf)
t_ridge = time.perf_counter() - t0
yhat_ridge = ridge.predict(X_te)

for name, yh_tr, yh, t in (("OLS", yhat_ols_tr, yhat_ols, t_ols), (f"ridge (lambda={lam})", ridge.predict(X_trf), yhat_ridge, t_ridge)):
    out = ((yh < 0) | (yh > 1)).mean()
    print(f"{name:20s} train acc {accuracy_score(y_trf, yh_tr > 0.5):.3f} | test acc {accuracy_score(y_te, yh > 0.5):.3f} | "
          f"test predictions outside [0,1]: {out:.1%} (min {yh.min():.2f}, max {yh.max():.2f})")
print("validation accuracy by lambda:", {k: round(v, 4) for k, v in val_acc.items()})
evaluate("Linear regression (ridge)", y_te, yhat_ridge - 0.5, fit_seconds=t_ridge)

# %%
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(yhat_ridge[y_te == 0], bins=80, alpha=0.6, label="negative reviews")
ax.hist(yhat_ridge[y_te == 1], bins=80, alpha=0.6, label="positive reviews")
for v in (0, 1): ax.axvline(v, color="k", lw=1, ls="--")
ax.set(xlabel="ridge prediction $\\hat y$ on the test set", ylabel="number of reviews",
       title="Least squares does not know that labels are 0 or 1")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG_DIR / "p1_lecture1_out_of_range.png", dpi=150); plt.show()

# %% [markdown]
# **Finding.** With 28,169 parameters (28,168 word weights and an intercept) and 24,901 reviews the least-squares problem is underdetermined. Ordinary least
# squares fits the training set perfectly (100% accuracy) and reaches only 62% on the test set, and 61% of its test
# predictions lie outside $[0,1]$, between about $-4.2$ and $4.8$. This is the $p \ge n$ collapse of Lecture 1: an exact
# fit to the training data that does not generalise. Ridge regression ($\lambda=3$) restores a stable solution and
# reaches 89.0%, within a fraction of a point of logistic regression, yet 15% of its outputs still lie outside $[0,1]$.
# Thresholded at 0.5, least squares is a reasonable classifier. Its outputs are not probabilities, which is the case
# Lecture 2 makes for logistic regression.

# %% [markdown]
# ## 4. Lecture 2: logistic regression
#
# Logistic regression models $P(y=1\mid x)=\sigma(x^\top\beta+\beta_0)$ and is fitted by penalised maximum likelihood,
# with the inverse penalty strength $C$ chosen on the validation split. Two questions: do the largest coefficients read
# as sentiment, and are the probabilities calibrated, meaning that among reviews given probability $p$, a fraction
# close to $p$ are positive?

# %%
C_grid = [0.3, 1, 3, 10, 30]
val_acc = {c: accuracy_score(y_val, LogisticRegression(C=c, max_iter=2000).fit(X_tr, y_tr).predict(X_val)) for c in C_grid}
C_lr = max(val_acc, key=val_acc.get)
VAL["Logistic regression"] = val_acc[C_lr]
t0 = time.perf_counter()
logreg = LogisticRegression(C=C_lr, max_iter=2000).fit(X_trf, y_trf)
t_lr = time.perf_counter() - t0
p_lr = logreg.predict_proba(X_te)[:, 1]
print("validation accuracy by C:", {k: round(v, 4) for k, v in val_acc.items()}, "-> C =", C_lr)
print(evaluate("Logistic regression", y_te, logreg.decision_function(X_te), p_lr, t_lr))

coef = logreg.coef_[0]
order = np.argsort(coef)
print("\nmost positive words:", ", ".join(f"{vocab[i]} ({coef[i]:+.1f})" for i in order[::-1][:15]))
print("most negative words:", ", ".join(f"{vocab[i]} ({coef[i]:+.1f})" for i in order[:15]))

# %% [markdown]
# **Finding.** Logistic regression is the most accurate of the five models (89.2%), and its largest coefficients read as
# sentiment: *worst*, *waste* and *awful* on the negative side, *excellent*, *great* and *perfect* on the positive. Two of
# the strongest positive features are the digits *7* and *8*. Reviewers often close with a score such as "7/10", so part
# of what the model has learned is to read the reviewer's own rating. That is not leakage in the technical sense, since
# the score is part of the review, but it is a reason to read a model's coefficients before trusting an explanation of
# what it has learned. Calibration is examined alongside Naive Bayes in §6.

# %% [markdown]
# ## 5. Lecture 3: $k$-nearest neighbours
#
# A review is classified by majority vote among the $k$ training reviews most similar to it, with similarity measured
# by the cosine of the angle between TF-IDF vectors (the vectors have unit length, so this is their dot product).
# $k$ is chosen on the validation split. The second question is about geometry: in a space with tens of thousands of
# dimensions, is a review's nearest neighbour actually near?

# %%
def knn_scores(X_query, X_ref, y_ref, ks, chunk=2000):
    """For each k in ks, return the fraction of positive labels among the k most cosine-similar reference rows.

    Also returns the similarity of the nearest neighbour and the median similarity to all reference rows, per query.
    Rows of X_query and X_ref must be L2-normalised. Processes queries in chunks to bound memory.
    """
    kmax = max(ks)
    frac = {k: np.empty(X_query.shape[0]) for k in ks}
    nn_sim, med_sim = np.empty(X_query.shape[0]), np.empty(X_query.shape[0])
    for s in range(0, X_query.shape[0], chunk):
        S = (X_query[s:s + chunk] @ X_ref.T).toarray()
        top = np.argpartition(-S, kmax, axis=1)[:, :kmax]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), axis=1), 1)   # sorted by similarity
        for k in ks:
            frac[k][s:s + chunk] = y_ref[top[:, :k]].mean(1)
        nn_sim[s:s + chunk] = S[np.arange(len(S)), top[:, 0]]
        med_sim[s:s + chunk] = np.median(S, axis=1)
    return frac, nn_sim, med_sim

k_grid = [1, 5, 15, 51, 101, 201, 401]
t0 = time.perf_counter()
frac_val, _, _ = knn_scores(X_val, X_tr, y_tr, k_grid)
val_acc_knn = {k: accuracy_score(y_val, frac_val[k] > 0.5) for k in k_grid}
k_best = max(val_acc_knn, key=val_acc_knn.get)
VAL[f"k-NN (k={k_best})"] = val_acc_knn[k_best]
print("validation accuracy by k:", {k: round(v, 4) for k, v in val_acc_knn.items()}, "-> k =", k_best)

t0 = time.perf_counter()
frac_te, nn_sim, med_sim = knn_scores(X_te, X_trf, y_trf, [k_best])
t_knn = time.perf_counter() - t0          # k-NN has no training; this is the cost of predicting the test set
print(evaluate(f"k-NN (k={k_best})", y_te, frac_te[k_best] - 0.5, fit_seconds=t_knn), "(time = prediction, there is no fitting)")
print(f"\ncosine similarity to the nearest training review: median {np.median(nn_sim):.3f}")
print(f"cosine similarity to a typical training review   : median {np.median(med_sim):.3f}")
print(f"test reviews whose nearest neighbour has similarity below 0.3: {(nn_sim < 0.3).mean():.0%}")

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3))
a1.plot(k_grid, [val_acc_knn[k] for k in k_grid], "o-")
a1.set(xscale="log", xlabel="$k$ (log scale)", ylabel="validation accuracy", title="Accuracy against $k$")
a2.hist(nn_sim, bins=60, alpha=0.7, label="nearest neighbour")
a2.hist(med_sim, bins=60, alpha=0.7, label="median over all training reviews")
a2.set(xlabel="cosine similarity to training reviews", ylabel="test reviews", title="How near is the nearest neighbour?")
a2.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG_DIR / "p1_lecture3_knn.png", dpi=150); plt.show()

# %% [markdown]
# **Finding.** Validation accuracy rises from $k=1$ (78.6%) to a peak at $k=51$ (84.6%) and falls again as the vote is
# diluted by dissimilar reviews. On the test set $k$-NN is the weakest model (80.7%) and by far the slowest to predict:
# it compares every test review with every training review. The geometry explains the weakness. The median cosine
# similarity between a test review and its *nearest* training review is 0.155, against 0.035 for a typical training
# review, and for 99% of test reviews no training review reaches a similarity of 0.3. The nearest neighbour shares a few
# words with the query and little else: the curse of dimensionality of Lecture 3, measured.

# %% [markdown]
# ## 6. Lecture 4: Naive Bayes
#
# Multinomial Naive Bayes models each class as a distribution over words and multiplies the per-word evidence as if
# the words were independent given the class. The Laplace pseudo-count $\alpha$ is chosen on the validation split.
# Lecture 4 claimed that the classifier works well while its probabilities are pushed towards 0 and 1, because
# correlated words are counted as independent pieces of evidence.

# %%
a_grid = [0.1, 0.3, 1, 3]
val_acc = {a: accuracy_score(y_val, MultinomialNB(alpha=a).fit(C_tr, y_tr).predict(C_val)) for a in a_grid}
a_nb = max(val_acc, key=val_acc.get)
VAL["Naive Bayes"] = val_acc[a_nb]
t0 = time.perf_counter()
nb = MultinomialNB(alpha=a_nb).fit(C_trf, y_trf)
t_nb = time.perf_counter() - t0
logp = nb.predict_joint_log_proba(C_te)                      # log P(class) + log P(words | class), unnormalised
p_nb = nb.predict_proba(C_te)[:, 1]
print("validation accuracy by alpha:", {k: round(v, 4) for k, v in val_acc.items()}, "-> alpha =", a_nb)
print(evaluate("Naive Bayes", y_te, logp[:, 1] - logp[:, 0], p_nb, t_nb))

for name, p in (("Naive Bayes", p_nb), ("Logistic regression", p_lr)):
    conf = np.maximum(p, 1 - p)
    sure = conf > 0.99
    print(f"{name:20s}: {sure.mean():5.1%} of test reviews get probability above 99% | accuracy on those {accuracy_score(y_te[sure], p[sure] >= 0.5):.1%} "
          f"| median confidence {np.median(conf):.3f}")

# %%
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.plot([0, 1], [0, 1], color="k", lw=1, ls="--", label="perfectly calibrated")
for name, p in (("logistic regression", p_lr), ("Naive Bayes", p_nb)):
    mp, fr, n = reliability(y_te, p)
    ax.plot(mp, fr, "o-", label=f"{name} (ECE {ece(y_te, p):.3f})")
ax.set(xlabel="predicted probability of a positive review", ylabel="observed fraction positive",
       title="Calibration on the test set", xlim=(0, 1), ylim=(0, 1))
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG_DIR / "p1_lecture4_calibration.png", dpi=150); plt.show()

# %% [markdown]
# **Finding.** Naive Bayes is the fastest model to train and less accurate than the linear models (82.2%). Its
# probabilities are overconfident, as Lecture 4 predicted: 79% of test reviews receive a probability above 99%, and only
# 87.5% of those are classified correctly, where a calibrated model would be right on about 99% of them. The calibration
# curve shows the mechanism. Predictions are pushed towards 0 and 1, so the lowest bin contains 17% positive reviews and
# the highest only 88%, and the expected calibration error (0.150) is four times that of logistic regression (0.036).
# Logistic regression gives 13.5% of reviews that much confidence and is right on 99.6% of them. Its own curve is close
# to the diagonal and, if anything, slightly *under*confident: in the upper bins the observed positive rate exceeds the
# prediction.

# %% [markdown]
# ## 7. Lecture 5: the support vector machine
#
# The linear soft-margin SVM minimises $\tfrac12\|w\|^2 + C\sum_i \max(0,\,1-y_i f(x_i))$ with $y_i\in\{-1,+1\}$ and
# $f(x)=w^\top x+b$. By the KKT conditions (Lecture 5, §4.4) a training review has non-zero dual weight $\alpha_i$ only
# if $y_i f(x_i)\le 1$: it sits on the kerb or inside the street. Those are the support vectors. `LinearSVC` solves the
# problem without returning the $\alpha_i$, so we count the reviews with $y_i f(x_i)\le 1+10^{-3}$, and confirm on a
# subsample, against the kernel solver `SVC`, that this count equals the number of support vectors.
#
# Edition #05 claimed that the other reviews can be deleted without changing the classifier. We test that directly:
# refit on the support vectors alone and compare the two classifiers' predictions on the test set.

# %%
C_grid_svm = [0.03, 0.1, 0.3, 1, 3]
val_acc = {c: accuracy_score(y_val, LinearSVC(random_state=SEED, C=c, loss="hinge", max_iter=20000).fit(X_tr, y_tr).predict(X_val)) for c in C_grid_svm}
C_svm = max(val_acc, key=val_acc.get)
VAL["Support vector machine"] = val_acc[C_svm]
t0 = time.perf_counter()
svm = LinearSVC(random_state=SEED, C=C_svm, loss="hinge", max_iter=20000).fit(X_trf, y_trf)
t_svm = time.perf_counter() - t0
print("validation accuracy by C:", {k: round(v, 4) for k, v in val_acc.items()}, "-> C =", C_svm)
print(evaluate("Support vector machine", y_te, svm.decision_function(X_te), fit_seconds=t_svm))

def sv_mask(model, X, y01, tol=1e-3):
    """Training rows with y*f(x) <= 1 + tol, i.e. the support vectors of a hinge-loss solution (KKT)."""
    return (2 * y01 - 1) * model.decision_function(X) <= 1 + tol

sv = sv_mask(svm, X_trf, y_trf)
print(f"\nsupport vectors: {sv.sum():,} of {len(sv):,} training reviews ({sv.mean():.1%})")

# cross-check the margin count against the kernel solver's explicit support vectors on a subsample
sub = rng.choice(len(y_trf), 4000, replace=False)
k_svc = SVC(kernel="linear", C=C_svm).fit(X_trf[sub], y_trf[sub])
l_svc = LinearSVC(random_state=SEED, C=C_svm, loss="hinge", max_iter=50000, tol=1e-6).fit(X_trf[sub], y_trf[sub])
print(f"subsample of 4,000: SVC reports {k_svc.n_support_.sum():,} support vectors; margin count from LinearSVC gives {sv_mask(l_svc, X_trf[sub], y_trf[sub]).sum():,}")

# delete every review that is not a support vector, refit, compare
svm_sv = LinearSVC(random_state=SEED, C=C_svm, loss="hinge", max_iter=20000).fit(X_trf[sv], y_trf[sv])
agree = (svm_sv.predict(X_te) == svm.predict(X_te)).mean()
print(f"refit on support vectors only: test predictions agree with the full model on {agree:.2%} of reviews; "
      f"test accuracy {accuracy_score(y_te, svm_sv.predict(X_te)):.4f} vs {accuracy_score(y_te, svm.predict(X_te)):.4f}")

# %%
C_path = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
sv_frac = [sv_mask(LinearSVC(random_state=SEED, C=c, loss="hinge", max_iter=20000).fit(X_trf, y_trf), X_trf, y_trf).mean() for c in C_path]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.plot(C_path, sv_frac, "o-")
ax.axvline(C_svm, color="k", lw=1, ls="--")
ax.set(xscale="log", xlabel="$C$ (log scale); dashed: value chosen on validation", ylabel="fraction of training reviews",
       title="Support vectors as the penalty $C$ grows", ylim=(0, 1))
fig.tight_layout(); fig.savefig(FIG_DIR / "p1_lecture5_support_vectors.png", dpi=150); plt.show()
print({c: f"{f:.1%}" for c, f in zip(C_path, sv_frac)})

# %% [markdown]
# **Finding.** At the chosen $C=1$, 41% of the training reviews are support vectors. The margin count agrees with the
# kernel solver's explicit support vectors to within two reviews on the subsample; the difference is the numerical
# tolerance applied to reviews lying on the kerb. Refitting on the support vectors alone reproduces the full model's
# test predictions on 100% of reviews: the 59% that are not support vectors can be deleted without changing the
# classifier, as Lecture 5 predicts. How many reviews are support vectors depends strongly on $C$, from 99% at $C=0.01$
# to 35% at $C=10$, because a small $C$ widens the street and draws more reviews into it. On real, overlapping text the
# support vectors are a large minority, not the handful of the worked examples.

# %% [markdown]
# ## 8. Learning curves: who wins with little data?
#
# Ng and Jordan (2002) compared Naive Bayes with logistic regression and found that the generative model reaches its
# best error with fewer examples, while the discriminative model reaches a lower error given enough data. Here every
# model is trained on random subsets of the training set, from 50 reviews to all of them, and scored on the full test
# set. Hyperparameters are held at the values chosen above, and the vocabulary is the one built from the full training
# text (it uses no labels). Each size below the full set is repeated over 5 random subsets.

# %%
def fit_score(name, idx):
    Xs, Cs, ys = X_trf[idx], C_trf[idx], y_trf[idx]
    if name == "Naive Bayes":
        return accuracy_score(y_te, MultinomialNB(alpha=a_nb).fit(Cs, ys).predict(C_te))
    if name == "Logistic regression":
        return accuracy_score(y_te, LogisticRegression(C=C_lr, max_iter=2000).fit(Xs, ys).predict(X_te))
    if name == "Support vector machine":
        return accuracy_score(y_te, LinearSVC(random_state=SEED, C=C_svm, loss="hinge", max_iter=20000).fit(Xs, ys).predict(X_te))
    if name == "Linear regression (ridge)":
        return accuracy_score(y_te, Ridge(alpha=lam).fit(Xs, ys).predict(X_te) > 0.5)
    if name == "k-NN":
        k = min(k_best, len(idx) - (len(idx) % 2 == 0))      # k cannot exceed the training size; keep it odd
        f, _, _ = knn_scores(X_te, Xs, ys, [k])
        return accuracy_score(y_te, f[k] > 0.5)

sizes = [50, 100, 200, 500, 1000, 2000, 5000, 10000, len(y_trf)]
models = ["Naive Bayes", "Logistic regression", "Support vector machine", "Linear regression (ridge)", "k-NN"]
curve = {m: [] for m in models}
t0 = time.perf_counter()
for n in sizes:
    if n == len(y_trf):
        subsets = [np.arange(n)]      # the full training set, as cleaned (not exactly balanced: see §1.5)
    else:
        # 5 balanced draws (n/2 reviews per class), so even the smallest subsets contain both classes equally
        subsets = [np.concatenate([rng.choice(np.flatnonzero(y_trf == c), n // 2, replace=False) for c in (0, 1)])
                   for _ in range(5)]
    for m in models:
        accs = [fit_score(m, idx) for idx in subsets]
        curve[m].append((np.mean(accs), np.std(accs)))
print(f"learning curves computed in {time.perf_counter() - t0:.0f} s")
lc = pd.DataFrame({m: [f"{a:.3f} ± {s:.3f}" if s else f"{a:.3f}" for a, s in curve[m]] for m in models}, index=pd.Index(sizes, name="training reviews"))
lc

# %%
fig, ax = plt.subplots(figsize=(7.2, 4))
style = {"Logistic regression": dict(marker="o", ls="-", lw=2.4), "Linear regression (ridge)": dict(marker="s", ls="--", lw=1.4),
         "Support vector machine": dict(marker="^", ls=":", lw=1.8), "Naive Bayes": dict(marker="o", ls="-", lw=1.6),
         "k-NN": dict(marker="D", ls="-", lw=1.2)}          # the three linear models nearly coincide; styles keep them visible
for m in models:
    a = np.array(curve[m]); ax.errorbar(sizes, a[:, 0], yerr=a[:, 1], ms=4, capsize=2, label=m, **style[m])
ax.set(xscale="log", xlabel="number of training reviews (log scale)", ylabel="test accuracy",
       title="Learning curves: test accuracy against training-set size")
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG_DIR / "p1_learning_curves.png", dpi=150); plt.show()

# %% [markdown]
# **Finding.** Ng and Jordan's crossover does not appear. Logistic regression is ahead of Naive Bayes at every training
# size, including the smallest (68.9% against 65.3% with 50 reviews), and the gap widens with more data. The three
# linear models (least squares, logistic regression and the SVM) are almost indistinguishable throughout. $k$-NN is the
# weakest model at small sizes and the most variable, because with few reviews the nearest neighbours are a matter of
# chance.
#
# Naive Bayes was held at the smoothing value tuned on the full training set, and it sees word counts where the others
# see TF-IDF, so the comparison might be unfair to it at small sizes. The check below removes both objections as far
# as possible. At each small size, every variant gets the hyperparameter with the best **test** accuracy for that size.
# Choosing hyperparameters on the test set is never a valid way to report a model; it is used here only as an
# optimistic upper bound, to ask whether any tuning could close the gap.

# %%
from sklearn.naive_bayes import BernoulliNB
C_bin, C_te_bin = (C_trf > 0).astype(float), (C_te > 0).astype(float)

def best_test_acc(make, grid, A, B, idx):
    """Highest test accuracy over a hyperparameter grid: an optimistic upper bound, not a valid estimate."""
    return max(accuracy_score(y_te, make(h).fit(A[idx], y_trf[idx]).predict(B)) for h in grid)

check = {}
for n in (50, 100, 200, 500):
    rows = []
    for _ in range(5):
        idx = np.concatenate([rng.choice(np.flatnonzero(y_trf == c), n // 2, replace=False) for c in (0, 1)])
        rows.append([best_test_acc(lambda a: MultinomialNB(alpha=a), [0.03, 0.1, 0.3, 1, 3, 10], C_trf, C_te, idx),
                     best_test_acc(lambda a: BernoulliNB(alpha=a), [0.03, 0.1, 0.3, 1, 3, 10], C_bin, C_te_bin, idx),
                     best_test_acc(lambda a: MultinomialNB(alpha=a), [0.01, 0.03, 0.1, 0.3, 1], X_trf, X_te, idx),
                     best_test_acc(lambda c: LogisticRegression(C=c, max_iter=2000), [0.3, 1, 3, 10, 30, 100], X_trf, X_te, idx)])
    check[n] = np.mean(rows, axis=0)
pd.DataFrame(check, index=["Naive Bayes, word counts", "Naive Bayes, word present/absent", "Naive Bayes, TF-IDF",
                           "Logistic regression"]).T.rename_axis("training reviews").round(3)

# %% [markdown]
# Even with this advantage, no variant of Naive Bayes catches logistic regression at any of these sizes, so the result
# does not depend on the tuning or on the feature transform. Two explanations remain open, and neither is tested here.
# In Ng and Jordan's experiments the crossover often occurs at small training sizes, and it may lie below 50 reviews
# here. And every model's vocabulary and IDF weights come from all 24,901 training texts: unlabelled information that
# the models receive even when they see only a few labels, and which may help the discriminative models more.

# %% [markdown]
# ## 9. Summary
#
# All models were scored once on the same cleaned test set. ROC-AUC uses each model's real-valued score; log-loss,
# Brier score and ECE apply only to models that produce probabilities. For $k$-NN the time is prediction time, since
# the method has no training step.

# %%
summary = pd.DataFrame(RESULTS).T
summary.round(4)

# %% [markdown]
# ### Validation and test disagree
#
# Each model's hyperparameter was chosen on the validation split. Comparing its validation accuracy with its test
# accuracy is a check that the validation split predicted performance on new data.

# %%
gap = pd.DataFrame({"validation accuracy": pd.Series(VAL), "test accuracy": summary["accuracy"]})
gap["test minus validation"] = gap["test accuracy"] - gap["validation accuracy"]
gap.round(4)

# %% [markdown]
# Validation accuracy is higher than test accuracy for every model, by between about half a point (logistic regression)
# and nearly four points ($k$-NN). The validation models were trained on 20% fewer reviews than the final models, which should
# make validation *pessimistic*, so the gap needs another explanation. A likely one is in how the data were built:
# according to the dataset's documentation, the training and test sets contain disjoint sets of films, whereas
# the validation split here is a random sample of training reviews and so shares films with the reviews used for
# fitting. Reviews of the same film share actor names, character names and plot words, which help a model on the
# validation split and not on the test set. That would also explain why $k$-NN, which matches reviews on shared words,
# shows the largest gap. The copy of the data used here does not record which film each review is about, so the
# validation split cannot be grouped by film to test this. The general point stands: a validation split is only as
# good as its resemblance to the data the model will face, and when the test set is grouped (by film, patient, customer
# or time), the validation split should be grouped in the same way.
#
# ## 10. Conclusions
#
# | Lecture | Claim | Verdict | Evidence |
# |---|---|---|---|
# | 1 | Least squares on 0/1 labels does not give probabilities | Confirmed | 61% of OLS and 15% of ridge test predictions lie outside $[0,1]$; OLS fits the training set perfectly and fails on the test set |
# | 2 | Coefficients are readable; probabilities are calibrated | Confirmed | Most accurate model; largest weights are sentiment words (and review scores); ECE 0.036 |
# | 3 | Accuracy depends on $k$; distance degrades in high dimension | Confirmed | Best $k=51$; nearest-neighbour similarity typically 0.155; weakest and slowest model |
# | 4 | Naive Bayes is overconfident | Confirmed | 79% of reviews get probability above 99%, of which 87.5% are right; ECE 0.150 |
# | 5 | Non-support vectors can be deleted without changing the model | Confirmed | Refit on the 41% that are support vectors reproduces every test prediction |
# | – | Naive Bayes wins with little data (Ng and Jordan) | Not reproduced | Logistic regression leads from 50 reviews upwards, even when Naive Bayes is tuned on the test set |
#
# On this problem, a well-regularised linear model on TF-IDF features is hard to beat: logistic regression, ridge
# regression and the SVM finish within a point of one another, and of the three only logistic regression also gives
# trustworthy probabilities.
