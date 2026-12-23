"""Quick structural schema audit of people.csv, authors/*.json, posts/*.json, and campaign templates.

Strictly keys, types, and numeric coverage counts only. Zero release text printed.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    data = Path("/content/lab2_v3_data")
    out = {}

    # 1. people.csv columns & dtypes
    people = pd.read_csv(data / "people.csv")
    out["people_cols"] = {c: str(people[c].dtype) for c in people.columns}
    out["people_nonnull"] = {c: int(people[c].notna().sum()) for c in people.columns}
    if "in_kairos" in people.columns:
        out["in_kairos_counts"] = people["in_kairos"].value_counts(dropna=False).to_dict()

    # 2. pairs.csv columns & unique counts
    pairs = pd.read_csv(data / "pairs.csv", keep_default_na=False)
    out["pairs_cols"] = {c: int(pairs[c].nunique()) for c in pairs.columns}
    out["first_step_vc"] = pairs["first_step"].value_counts().head(10).to_dict()
    out["lead_email_vc"] = pairs["lead_email"].value_counts().to_dict()

    # 3. Sample 200 authors/*.json keys & types (no text!)
    akeys, atypes, pkeys = Counter(), {}, Counter()
    author_files = sorted((data / "authors").glob("AUTHOR_*.json"))
    out["n_author_files"] = len(author_files)
    for fp in author_files[:300]:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        for k, v in obj.items():
            akeys[k] += 1
            atypes.setdefault(k, Counter())[type(v).__name__] += 1
        for pos in (obj.get("fullPositions") or obj.get("position") or [])[:2]:
            if isinstance(pos, dict):
                for pk in pos.keys():
                    pkeys[pk] += 1
    out["author_keys_top300"] = {k: [c, dict(atypes[k])] for k, c in akeys.most_common(40)}
    out["position_keys"] = dict(pkeys.most_common(25))

    # 4. Sample 200 posts/*.json keys
    post_files = sorted((data / "posts").glob("AUTHOR_*.json"))
    out["n_post_files"] = len(post_files)
    post_keys = Counter()
    for fp in post_files[:200]:
        feed = json.loads(fp.read_text(encoding="utf-8"))
        for p in feed.get("posts", [])[:5]:
            for k in p.keys():
                post_keys[k] += 1
    out["post_keys"] = dict(post_keys.most_common(35))

    # 5. Template diff vs actual sequences using subject_template & body_template
    plans = {}
    for fp in sorted((data / "campaigns").glob("CAMPAIGN_*.json")):
        pl = json.loads(fp.read_text(encoding="utf-8"))
        plans[pl["campaign"]] = {
            (str(s["step"]), str(s["channel"]), str(s["branch"])): (
                str(s.get("subject_template") or ""),
                str(s.get("body_template") or ""),
            )
            for s in pl["steps"]
        }

    camp_by_pair = pairs.set_index("pair")["campaign"].to_dict()
    tag_re = re.compile(r"⟨[A-Z0-9_]+⟩")
    var_re = re.compile(r"\{\{[^}]+\}\}|\{[a-zA-Z0-9_]+\}")
    word_re = re.compile(r"\w+", re.UNICODE)

    jaccards = []
    extra_tok_counts = []
    pair_extra_toks = Counter()
    pair_tag_counts = Counter()
    pair_steps_diff = Counter()
    pair_has_custom_ice = Counter()
    tmpl_nonempty_steps = 0
    total_steps = 0

    with (data / "sequences.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            pair = rec["pair"]
            cname = camp_by_pair[pair]
            pmap = plans[cname]
            for st in rec["steps"]:
                total_steps += 1
                key = (str(st["step"]), str(st["channel"]), str(st["branch"]))
                subj_t, body_t = pmap.get(key, ("", ""))
                tmpl_full = (subj_t + " " + body_t).strip()
                actual_full = ((st.get("subject") or "") + " " + (st.get("text") or "")).strip()
                pair_tag_counts[pair] += len(tag_re.findall(actual_full))
                if tmpl_full:
                    tmpl_nonempty_steps += 1
                    t_clean = var_re.sub(" ", tag_re.sub(" ", tmpl_full)).lower()
                    a_clean = var_re.sub(" ", tag_re.sub(" ", actual_full)).lower()
                    t_toks = set(word_re.findall(t_clean))
                    a_toks = set(word_re.findall(a_clean))
                    union = max(1, len(t_toks | a_toks))
                    jaccards.append(len(t_toks & a_toks) / union)
                    extra = a_toks - t_toks
                    extra_tok_counts.append(len(extra))
                    pair_extra_toks[pair] += len(extra)
                    if len(extra) >= 3:
                        pair_steps_diff[pair] += 1
                    if len(extra) >= 5:
                        pair_has_custom_ice[pair] = 1

    extra_arr = np.array([pair_extra_toks.get(p, 0) for p in pairs["pair"]], dtype=float)
    out["template_match_v2"] = dict(
        total_steps=total_steps,
        tmpl_nonempty_steps=tmpl_nonempty_steps,
        jaccard_quantiles={str(q): float(np.quantile(jaccards, q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)},
        step_extra_toks_quantiles={str(q): float(np.quantile(extra_tok_counts, q)) for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99)},
        pairs_with_extra_ge1=int((extra_arr >= 1).sum()),
        pairs_with_extra_ge3=int((extra_arr >= 3).sum()),
        pairs_with_extra_ge10=int((extra_arr >= 10).sum()),
        pairs_with_extra_ge25=int((extra_arr >= 25).sum()),
        pair_extra_toks_quantiles={str(q): float(np.quantile(extra_arr, q)) for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)},
    )

    Path("/content/drive/MyDrive/lab2_work/v3/schema_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
