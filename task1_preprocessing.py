"""
DS483 - Natural Language Processing Project
SMS Spam Detection - Task 1: Text Preprocessing

Setup, data loading, train/validation/test split, exploratory analysis
and the preprocessing pipeline.

Requirements: pip install nltk scikit-learn pandas numpy matplotlib seaborn
"""

import os, re, io, zipfile, random, time, json, urllib.request, warnings
from collections import Counter
from functools import lru_cache
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)

warnings.filterwarnings("ignore")
SEED = 42
RESULTS = {}                      # everything we need for the report is stored here
os.makedirs("figures", exist_ok=True)
pd.set_option("display.max_colwidth", 110); pd.set_option("display.width", 220)
sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "serif"

# ----------------------------------------------------------------------
# 0. Data loading and train / validation / test split
#
# The SMS Spam Collection (UCI) contains 5,574 labelled messages. The raw file contains exact duplicate messages.
# If a duplicate lands in both train and test, the test score is inflated (data leakage), so duplicates are removed before splitting (DROP_DUPLICATES = True).
# The split is stratified 70 / 15 / 15 because the classes are imbalanced.
# ----------------------------------------------------------------------

DROP_DUPLICATES = True

def load_sms():
    fname = "SMSSpamCollection"
    if not os.path.exists(fname):
        url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
            zipfile.ZipFile(io.BytesIO(data)).extract(fname)
        except Exception as e:
            raise RuntimeError("Download failed. Download the zip manually from the UCI page, extract the file "
                               "'SMSSpamCollection' and upload it next to this notebook.") from e
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(fname, sep="\t", header=None, names=["label", "text"], quoting=3, encoding=enc)
        except UnicodeDecodeError:
            continue

raw = load_sms()
n_raw, n_dups = len(raw), int(raw.duplicated().sum())
df = raw.drop_duplicates().reset_index(drop=True) if DROP_DUPLICATES else raw.copy()
df["y"] = (df["label"] == "spam").astype(int)

train_df, tmp_df = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=SEED)
val_df, test_df  = train_test_split(tmp_df, test_size=0.50, stratify=tmp_df["y"], random_state=SEED)
train_df, val_df, test_df = [d.copy().reset_index(drop=True) for d in (train_df, val_df, test_df)]

RESULTS["data"] = dict(raw_messages=n_raw, exact_duplicates=n_dups, kept=len(df),
                       ham=int((df.y == 0).sum()), spam=int((df.y == 1).sum()),
                       train=len(train_df), val=len(val_df), test=len(test_df),
                       spam_ratio_train=round(float(train_df.y.mean()), 4),
                       spam_ratio_test=round(float(test_df.y.mean()), 4))
print(json.dumps(RESULTS["data"], indent=1))

# ----------------------------------------------------------------------
# Task 1 – Text Preprocessing
#
# 1.1 Class distribution and textual characteristics
# ----------------------------------------------------------------------

print("Raw class counts (before duplicate removal):\n", raw["label"].value_counts().to_string(), "\n")
print("Class counts used in the project:\n", df["label"].value_counts().to_string())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
sns.countplot(data=df, x="label", order=["ham", "spam"], ax=ax[0], palette=["#4C72B0", "#C44E52"])
ax[0].set_title("Class distribution"); ax[0].set_xlabel("")
for p in ax[0].patches:
    ax[0].annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
df["n_chars"] = df.text.str.len()
sns.kdeplot(data=df, x="n_chars", hue="label", common_norm=False, fill=True, ax=ax[1], clip=(0, 400))
ax[1].set_title("Message length (characters)")
plt.tight_layout(); plt.savefig("figures/t1_distribution_length.png", dpi=200); plt.show()

f = pd.DataFrame({"label": df.label})
f["chars"]        = df.text.str.len()
f["words"]        = df.text.str.split().str.len()
f["digits"]       = df.text.str.count(r"\d")
f["upper_ratio"]  = df.text.apply(lambda t: sum(c.isupper() for c in t) / max(len(t), 1))
f["has_url"]      = df.text.str.contains(r"(?:https?://|www\.|\.com|\.co\.uk)", case=False).astype(int)
f["has_money"]    = df.text.str.contains(r"[£$€]").astype(int)
f["has_long_num"] = df.text.str.contains(r"\b\d{5,}\b").astype(int)
f["exclaim"]      = df.text.str.count("!")
feat_table = f.groupby("label").mean(numeric_only=True).round(3).T
print(feat_table)
RESULTS["eda_feature_means"] = {c: feat_table[c].to_dict() for c in feat_table.columns}

def top_words(label, k=12):
    c = Counter(w for t in df[df.label == label].text for w in re.findall(r"[a-z]+", t.lower()) if w not in set(stopwords.words("english")))
    return c.most_common(k)
tw = {l: top_words(l) for l in ("ham", "spam")}
RESULTS["eda_top_words_no_stopwords"] = tw
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, l, col in zip(ax, ("ham", "spam"), ("#4C72B0", "#C44E52")):
    w, c = zip(*tw[l]); a.barh(w[::-1], c[::-1], color=col); a.set_title(f"Most frequent words – {l}")
plt.tight_layout(); plt.savefig("figures/t1_top_words.png", dpi=200); plt.show()

# ----------------------------------------------------------------------
# 1.2 Preprocessing pipeline
#
# Steps (in order):
# 1. Regular-expression normalisation – e-mails → emailtok, URLs → urltok, currency amounts → moneytok, long digit strings (phone numbers / short codes) → phonetok, other numbers → numtok. Specific values are rarely repeated, but the *presence* of a URL, a prize amount or a phone number is a strong spam signal.
# 2. Case normalisation (lower-casing).
# 3. Punctuation removal / tokenisation with a regular expression that keeps alphabetic tokens only.
# 4. Stop-word removal (NLTK English list) – *optional*.
# 5. Stemming (Porter) – *optional*.
#
# Steps 4 and 5 are not assumed to help: SMS text is short and some stop-words (e.g. *you, your, now*) are typical of spam. They are decided by a small ablation with 5-fold cross-validation on the training split only.
# ----------------------------------------------------------------------

STOP = set(stopwords.words("english"))
_stemmer = PorterStemmer()
@lru_cache(maxsize=None)
def stem(w): return _stemmer.stem(w)

URL_RE   = re.compile(r"(?:https?://\S+|www\.\S+|\b[\w-]+\.(?:com|co\.uk|net|org|info|biz)\b\S*)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
MONEY_RE = re.compile(r"[£$€]\s?\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?\s?(?:p|pence|pounds?|gbp|usd)\b", re.I)
PHONE_RE = re.compile(r"\b\d{5,}\b")
NUM_RE   = re.compile(r"\b\d+\b")

def normalise(text):
    t = EMAIL_RE.sub(" emailtok ", text)
    t = URL_RE.sub(" urltok ", t)
    t = MONEY_RE.sub(" moneytok ", t)
    t = PHONE_RE.sub(" phonetok ", t)
    t = NUM_RE.sub(" numtok ", t)
    return t.lower()

def preprocess(text, stop=True, stem_words=True):
    toks = re.findall(r"[a-z]+", normalise(text))
    if stop:       toks = [w for w in toks if w not in STOP]
    if stem_words: toks = [stem(w) for w in toks]
    return " ".join(toks)

variants = {"lower + punctuation only":      dict(stop=False, stem_words=False),
            "+ stop-word removal":           dict(stop=True,  stem_words=False),
            "+ stemming":                    dict(stop=False, stem_words=True),
            "+ stop-words + stemming":       dict(stop=True,  stem_words=True)}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []
for name, cfg in variants.items():
    Xc = train_df.text.map(lambda t: preprocess(t, **cfg))
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    s = cross_val_score(pipe, Xc, train_df.y, cv=cv, scoring="f1")
    vocab = len(set(w for t in Xc for w in t.split()))
    rows.append(dict(variant=name, vocab_size=vocab, cv_f1_mean=round(s.mean(), 4), cv_f1_std=round(s.std(), 4)))
abl = pd.DataFrame(rows); print(abl)
best_name = abl.sort_values(["cv_f1_mean", "vocab_size"], ascending=[False, True]).iloc[0]["variant"]
PREP = variants[best_name]
print("Selected preprocessing for the classical models:", best_name, PREP)
RESULTS["preprocessing_ablation"] = abl.to_dict("records"); RESULTS["preprocessing_selected"] = best_name

for d in (train_df, val_df, test_df):
    d["clean"] = d.text.map(lambda t: preprocess(t, **PREP))

ex = pd.concat([train_df[train_df.y == 1].sample(3, random_state=1), train_df[train_df.y == 0].sample(3, random_state=1)])
ex_table = ex[["label", "text", "clean"]].rename(columns={"text": "original", "clean": "after preprocessing"})
print(ex_table)
RESULTS["preprocessing_examples"] = ex_table.to_dict("records")
