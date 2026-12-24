import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kairos_outreach.data import load_pairs, load_people
from kairos_outreach.features import build

from .audience import person_context
from .profiles import read_profiles
from .semantic import encode, load_encoder, relevance


@dataclass
class Features:
    leads: pd.DataFrame
    profiles: pd.DataFrame
    plans: pd.DataFrame
    history: pd.DataFrame
    embeddings: np.ndarray
    personal: pd.DataFrame
    engagement: np.ndarray


def read_tables(root):
    table = load_pairs(root)
    if table.groupby("person").split.nunique().max() != 1:
        raise ValueError("A person occurs in several splits")
    if table.pair.duplicated().any() or table.duplicated(["person", "campaign"]).any():
        raise ValueError("Duplicate pair")
    table.loc[table.split == "test", "label"] = -1
    people = load_people(root).set_index("person")
    return table.join(people, on="person", validate="many_to_one")


def lead_features(pairs):
    leads = pairs[["has_profile", "in_kairos", "first_step"]].copy()
    for name in ["industry", "country", "title"]:
        leads[name] = pairs["lead_" + name].str.strip().ne("").astype(int)
    leads["title_length"] = pairs.lead_title.str.len()
    leads["executive"] = pairs.lead_title.str.contains(
        r"\b(?:owner|founder|director|chief|head|president|c.o|partner|vp)\b", case=False).astype(int)
    leads["manager"] = pairs.lead_title.str.contains("manager|lead|supervisor", case=False).astype(int)
    leads["invite"] = pairs.first_channel.eq("linkedin_invite").astype(int)
    leads["dm"] = pairs.first_channel.eq("linkedin_message").astype(int)
    leads["corp"] = pairs.lead_email.eq("corporate").astype(int)
    leads["free"] = pairs.lead_email.eq("free").astype(int)
    leads["fields"] = leads.title * 4 + leads.industry * 2 + leads.country
    return leads


def plan_stats(steps, first_step):
    first = next((step for step in steps if step["step"] == first_step), steps[0])
    channels = [step["channel"] for step in steps]
    opening = first.get("text") or ""
    text = " ".join(step.get("text") or "" for step in steps)

    return {
        "planned_invite": int(first["channel"] == "linkedin_invite"),
        "planned_dm": int(first["channel"] == "linkedin_message"),
        "conditional": int(bool(first["branch"])),
        "steps": len(steps),
        "n_mail": channels.count("email"),
        "n_dm": channels.count("linkedin_message"),
        "n_invite": channels.count("linkedin_invite"),
        "branches": sum(bool(step["branch"]) for step in steps),
        "first_length": len(opening),
        "length": len(text),
        "greeting": int("RECIPIENT⟩" in opening),
        "mentions": text.count("RECIPIENT⟩"),
        "quotes": text.count("QUOTE⟩"),
        "org_mentions": text.count("RECIPIENT_ORG"),
        "questions": text.count("?"),
        "links": text.count("URL⟩"),
    }


def read_plans(root, pairs):
    starts = pairs.set_index("pair").first_step
    rows = {}
    messages = {}
    with (root / "sequences.jsonl").open(encoding="utf8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            pair = record["pair"]
            steps = record["steps"]
            rows[pair] = plan_stats(steps, starts[pair])
            messages[pair] = " ".join(
                (step.get("subject") or "") + " " + (step.get("text") or "")
                for step in steps
            )

    plans = pd.DataFrame([rows[pair] for pair in pairs.pair], index=pairs.index)
    return plans, pairs.pair.map(messages).fillna("")


def contact_features(leads, plan):
    result = plan.copy()
    changed_invite = leads.invite != plan.planned_invite
    changed_message = leads.dm != plan.planned_dm
    result["switch"] = (changed_invite | changed_message).astype(int)
    result["invite_switched"] = leads.invite * result.switch
    result["dm_switched"] = leads.dm * result.switch
    result["dm_corp"] = leads.dm * leads.corp
    result["invite_corp"] = leads.invite * leads.corp
    result["direct_mail_unknown"] = (1 - leads.invite - leads.dm) * (1 - leads.corp - leads.free)
    result["multichannel"] = ((plan.n_mail > 0) & ((plan.n_dm + plan.n_invite) > 0)).astype(int)
    return result


def one_hot(codes, size):
    return np.eye(size)[codes.to_numpy(dtype=int)]


def response_context(leads, profiles, contact, history):
    channel = 2 * leads.dm + leads.invite
    planned = 2 * contact.planned_dm + contact.planned_invite
    email = 2 * leads.free + leads.corp
    route = 3 * channel + planned
    other_dm = history.other_dm > 0
    other_invite = history.other_invite > 0

    groups = [
        one_hot(route, 9),
        one_hot(9 * email + route, 27),
        one_hot(4 * channel + 2 * contact.multichannel + contact.greeting, 12),
        one_hot(4 * channel + 2 * leads.has_profile + other_dm, 12),
        one_hot(4 * leads.fields + 2 * other_invite + other_dm, 32),
    ]
    activity = np.column_stack([
        np.tanh(profiles.conversation.fillna(0)),
        np.tanh(profiles.engaged.fillna(0) * 100),
        np.log1p(profiles.original.fillna(0)) / 4,
        profiles.original > 0,
        np.log1p(profiles.comments.fillna(0)),
        profiles.gap <= 14,
        profiles.active >= 3,
        leads.in_kairos * (profiles.followers == 0),
        profiles.creator.fillna(0),
    ])
    dm_activity = activity * leads.dm.to_numpy()[:, None]
    invite_activity = activity * leads.invite.to_numpy()[:, None]
    return np.column_stack([*groups, activity, dm_activity, invite_activity])


def course_features(root, pairs):
    table = build(root)
    if not table.pair.equals(pairs.pair):
        raise ValueError("Pair order differs from the course baseline")
    return table.drop(columns=["pair", "person", "campaign", "split", "label"])


def prepare_features(root, pairs, baseline=None, folder=None):
    if baseline is None:
        baseline = course_features(root, pairs)
    if folder is None:
        folder = root.parent.parent / "work" / "minilm"

    leads = lead_features(pairs)
    history = person_context(pairs, leads)
    plans, messages = read_plans(root, pairs)
    plans = contact_features(leads, plans)
    profiles, bios, roles = read_profiles(root, pairs)

    encoder = load_encoder(folder)
    vectors = encode(bios, *encoder)
    message_vectors = encode(messages, *encoder)
    similarity = relevance(pairs, vectors, message_vectors)

    personal = pd.concat([baseline, similarity, roles], axis=1)
    engagement = response_context(leads, profiles, plans, history)
    return Features(leads, profiles, plans, history, vectors, personal, engagement)
