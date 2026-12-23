"""Campaign effects and optional offline features from a recipient's other list entries"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def interactions(values, codes):
    """Give each campaign or audience group its own regularized slopes"""
    block = sparse.coo_matrix(values)
    columns = block.col + block.shape[1] * codes[block.row]
    return sparse.csr_matrix((block.data, (block.row, columns)),
                             shape=(block.shape[0], block.shape[1] * (codes.max() + 1)))


@dataclass
class Audience:
    membership: pd.DataFrame
    overlap: np.ndarray
    campaign: np.ndarray
    group: np.ndarray

    @classmethod
    def from_rows(cls, rows, train):
        membership = pd.crosstab(rows.person, rows.campaign)
        people = membership.index.isin(rows.person[train])
        incidence = membership.to_numpy(dtype=float)[people]
        overlap = incidence.T @ incidence
        sizes = overlap.diagonal()
        cosine = overlap / np.sqrt(np.maximum(1, sizes[:, None] * sizes))
        _, clusters = connected_components(cosine > .70, directed=False)
        campaign = membership.columns.get_indexer(rows.campaign)
        return cls(membership, overlap, campaign, clusters[campaign])

    def offline(self, rows, train):
        """Use other memberships only for the same person without using response labels"""
        person = self.membership.index.get_indexer(rows.person)
        present = self.membership.to_numpy(dtype=float)[person]
        other = present.copy()
        other[np.arange(len(rows)), self.campaign] = 0

        # Leave each training person out of their own reference distribution
        sizes = self.overlap.diagonal()
        n = sizes[self.campaign] - train
        reference = sizes - train[:, None] * present
        shared = self.overlap[self.campaign] - train[:, None] * present
        probability = shared / np.maximum(n[:, None], 1)
        cosine = shared / np.sqrt(np.maximum(n[:, None] * reference, 1))
        missing = (1 - present) * probability
        unexpected = other * (1 - probability)

        x = pd.DataFrame(index=rows.index)
        x["contacts"] = present.sum(axis=1)
        x["absent"] = missing.max(axis=1)
        x["gap"] = missing.sum(axis=1)
        x["absent_cosine"] = ((1 - present) * cosine).max(axis=1)
        x["closest"] = (other * cosine).max(axis=1)
        x["rare"] = unexpected.max(axis=1)
        x["unexpected"] = unexpected.sum(axis=1)
        x["max_step"] = rows.groupby("person").first_step.transform("max")
        x["channels"] = rows.groupby("person").first_channel.transform("nunique")
        x["titles"] = rows.groupby("person").lead_title.transform("nunique")
        x["industries"] = rows.groupby("person").lead_industry.transform("nunique")

        denominator = (x.contacts - 1).clip(lower=1)
        for field in ("has_title", "has_industry", "has_country", "invite", "message", "email"):
            flag = rows[field]
            count = flag.groupby(rows.person).transform("sum") - flag
            x[f"other_{field}"] = count
            if field == "email":
                continue
            x[f"{field}_share"] = count / denominator
            x[f"{field}_diff"] = count / denominator - flag
            x[f"{field}_missing"] = (flag == 0) & (count > 0)
            x[f"{field}_unique"] = (flag == 1) & (count == 0)
            entries = np.zeros(self.membership.shape)
            entries[person, self.campaign] = flag
            matches = entries[person]
            x[f"{field}_similar"] = (other * cosine * matches).max(axis=1)
            x[f"{field}_different"] = (other * cosine * (1 - matches)).max(axis=1)
            rates = flag[train].groupby(rows.campaign[train]).mean().reindex(self.membership.columns, fill_value=0)
            expected = other @ rates.to_numpy()
            x[f"{field}_excess"] = count - expected
            x[f"{field}_expected"] = expected / denominator

        x["other_linkedin"] = x.other_message + x.other_invite
        for field in ("lead_country", "lead_industry", "lead_title", "first_channel", "first_step"):
            same = rows.groupby(["person", field]).person.transform("size")
            x[f"{field}_agreement"] = same / x.contacts

        reverse = shared / np.maximum(reference, 1)
        for name, similarity in (("cosine", cosine), ("coverage", probability), ("reverse", reverse)):
            x[f"{name}_min"] = np.where(other, similarity, 1).min(axis=1)
            x[f"{name}_max"] = (other * similarity).max(axis=1)
            x[f"{name}_mean"] = (other * similarity).sum(axis=1) / denominator
            x[f"{name}_missing"] = ((1 - present) * similarity**3).sum(axis=1)
            x[f"{name}_present"] = (other * similarity**3).sum(axis=1)
            likelihood = 1 - np.abs(present - similarity)
            x[f"{name}_surprise"] = -np.log(likelihood.clip(.001, 1)).sum(axis=1)
        return x, other

    def offline_blocks(self, x, other):
        graph = np.column_stack([
            x.contacts / 8, x.contacts.eq(1), x.contacts.eq(2), x.absent, x.absent.gt(.7),
            x.absent.gt(.9), x.absent_cosine, x.absent_cosine.gt(.8), x.gap / 3, x.closest,
            x.rare, x.unexpected / 3, x.other_invite.gt(0), x.other_message.gt(0),
            x.other_message.eq(1), x.other_linkedin.gt(0), x.other_has_title.gt(0),
            x.other_has_industry.gt(0), x.other_has_country.gt(0), x.max_step.gt(0),
            x.titles.gt(1), x.industries.gt(1),
        ])
        # Larger scales give these few interactions less shrinkage under the same L2 penalty
        context = np.column_stack([
            x.has_title_missing, x.has_title_missing * x.has_title_share,
            x.has_title_missing * x.has_title_similar, x.has_title_missing * x.lead_industry_agreement,
            x.absent.gt(.8), x.absent.gt(.9), x.absent_cosine.gt(.9),
            x.other_message.eq(1), x.other_message.gt(0), x.other_invite.gt(0),
        ])
        return [
            sparse.csr_matrix(2 * graph), interactions(graph, self.campaign), interactions(graph, self.group),
            sparse.csr_matrix(other), interactions(other, self.campaign), interactions(other, self.group),
            sparse.csr_matrix(2 * context), interactions(2 * context, self.group),
            interactions(2 * context, self.campaign),
        ]
