"""Generate private feature cache. The test target is never included."""

from submission.features import tabular, semantic, ROOT
from kairos_outreach.data import load_pairs, load_profile
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys

blind = "--blind" in sys.argv
dest = Path("results/v2/blind" if blind else "results/v2")
dest.mkdir(exist_ok=True, parents=True)
b, sets = semantic(*tabular())
target = "test" if blind else "val"
b = b[b.split.isin(["train", target])].copy()
if blind:
    b.loc[b.split.eq("test"), "label"] = np.nan
leads = load_pairs().loc[b.index]
z = np.load(ROOT / "vectors.npz", allow_pickle=False)
idx = pd.Index(z["person"]).get_indexer(b.person)
biographies = z["bios"][idx]
post = z["posts"][idx]
msg = z["messages"][b.index]
profile = {a: load_profile(a) for a in b.person.unique() if a.startswith("AUTHOR_")}


def field(a):
    p = profile.get(a, {})
    jobs = p.get("fullPositions") or p.get("position") or []
    title = " ".join((q.get("title") or "") for q in jobs[:2])
    return (
        (p.get("geo") or {}).get("countryCode") or "",
        (p.get("primaryLocale") or {}).get("language") or "",
        title,
        p.get("headline") or "",
        p.get("summary") or "",
    )


fields = pd.DataFrame(
    [field(a) for a in b.person],
    index=b.index,
    columns=["country", "language", "jobs", "headline", "summary"],
)
for col in ["lead_title", "lead_country", "lead_industry"]:
    fields[col] = leads[col].fillna("").str.lower()
fields["post"] = post
fields["bio"] = biographies
fields["msg"] = msg
fields = fields.fillna("").astype(str).apply(lambda s: s.str.replace(r"⟨[^⟩]*⟩", " ", regex=True))
more = {}
for col in ["headline", "summary", "post", "lead_title", "msg"]:
    v = fields[col]
    more[col + "_words"] = v.str.count(r"\w+")
    more[col + "_caps"] = v.str.count("[A-Z]") / (1 + v.str.len())
    more[col + "_symbols"] = v.str.count(r"[^\w\s]")
    more[col + "_nonlatin"] = v.str.count(r"[^\x00-\x7f]") / (1 + v.str.len())
for k, regex in {
    "leader": r"\b(?:founder|owner|ceo|president|chief|partner)\b",
    "sales": r"\b(?:sales|growth|marketing|business development|b2b)\b",
    "people": "hiring|recruit|talent|human resources",
    "outreach": "contact|reach out|connect|let.s talk|message me|dm me|feel free",
    "expert": "consult|speaker|mentor|coach|advisor|investor|author",
    "tech": "software|engineer|developer|data|technology|technical",
}.items():
    more[k + "_profile"] = (
        (fields.jobs + " " + fields.bio).str.contains(regex, case=False).astype(int)
    )
more["bio_post_cos"] = np.einsum("ij,ij->i", z["bio"][idx], z["post"][idx])
more["summary_full"] = fields.summary.str.len().ge(2500).astype(int)
more["relative_followers"] = b.followers_known - np.log1p(b.n_positions)
more["profile_density"] = b.n_skills + b.n_positions + b.n_languages + b.n_schools
more["reactions_ratio"] = (b.comments_mean + 1) / (np.expm1(b.reactions_log_mean) + 1)
more["languages_listed"] = b.n_languages.gt(0).astype(int)
for col in ["country", "language", "lead_industry", "lead_country"]:
    more[col + "_cat"] = fields[col]
sets["extra"] = list(more)
sets["categorical"] = [k for k in more if k.endswith("_cat")]
b = b.join(pd.DataFrame(more, index=b.index))
b.to_csv(dest / "table.csv", index=False)
fields.to_csv(dest / "texts.csv", index=False)
(dest / "sets.json").write_text(json.dumps(sets))
np.savez(dest / "emb.npz", bio=z["bio"][idx], post=z["post"][idx], msg=z["msg"][b.index])
print("ready", b.shape)
