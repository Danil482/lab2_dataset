"""Synthetic checks of split isolation and within-campaign ranking."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from solution.model import predict, raw_scores
from solution.profiling import boost_choice, intersections, list_graph


@pytest.fixture
def sample():
    table = pd.DataFrame(0.0, index=range(16), columns=boost_choice.FIELDS).assign(
        base_first_email=[1, 1, 0, 0] * 4,
        base_first_linkedin_invite=[0, 0, 1, 1] * 4,
        base_has_profile=1,
        base_has_title=[1, 0, 1, 0] * 4,
        base_followers_log=[5.0, 10.0, 6.0, np.nan] * 4,
        latest_day=range(16),
        lead_role="sales",
        lead_industry="services",
        employer_industry="services",
        employment_type="contract",
    )
    fit = pd.DataFrame(
        {
            "campaign": ["a"] * 8 + ["b"] * 4,
            "person": [*range(8), 0, 1, 8, 9],
            "label": [1, 0, 1, 0] * 3,
        }
    )
    query = pd.DataFrame(
        {"campaign": ["a", "a", "b", "new"], "person": [12, 13, 12, 15]},
        index=range(12, 16),
    )
    titles = pd.Series(["service lead", "", "service manager", ""] * 4)
    skills = pd.Series([("design",), ("code",), ("design", "code"), ()] * 4)
    texts = {"a": "engineering marketing", "b": "marketing sales"}
    vectors = pd.DataFrame([[1.0, -1.0], [2.0, 1.0]] * 8)
    with threadpool_limits(1):
        yield table, fit, query, titles, skills, texts, vectors


@pytest.mark.parametrize("graph", [False, True])
def test_rejects_shared_people_and_query_labels(sample, graph):
    table, fit, query, *extra = sample
    for bad in (query.assign(label=0), query.replace({"person": {13: 0}})):
        with pytest.raises(ValueError):
            raw_scores(table, fit, bad, *extra, graph=graph)
    with pytest.raises(ValueError):
        raw_scores(table.assign(label=0), fit, query, *extra, graph=graph)


@pytest.mark.parametrize("graph", [False, True])
def test_raw_scores_ignore_unrelated_rows(sample, graph):
    table, fit, query, *extra = sample
    full = raw_scores(*sample, graph=graph)
    # Keep both assignments of person 12 only for the retrospective model.
    subset = query.loc[[14, 12] if graph else [12]]
    small = raw_scores(table, fit, subset, *extra, graph=graph)
    assert full.index.equals(query.index) and small.index.equals(subset.index)
    assert np.isfinite(full).all() and full.loc[12] != full.loc[13]
    np.testing.assert_allclose(small, full.loc[subset.index], atol=1e-9, rtol=1e-9)


def test_blend_uses_within_campaign_midranks(sample):
    scores = predict(*sample, graph=True)
    assert scores.index.equals(sample[2].index)
    # The tiny training set forces a baseline tie. Only the 80% model separates a.
    np.testing.assert_allclose(sorted(scores.loc[[12, 13]]), [0.3, 0.7])
    np.testing.assert_allclose(scores.loc[[14, 15]], 0.5)


def test_graph_excludes_focal_campaign_and_fits_affinities_on_train(sample):
    table, fit, query, *_ = sample
    data = list_graph.design(table, fit, query)
    # Only two of eight training recipients in a also belonged to b.
    np.testing.assert_allclose(
        data["members"][-4:],
        [
            [0, 1, 0, 0],
            [0, 0, 0, 2 / 8],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
    )
    assert intersections.blocks(table, fit, query)["joint"].shape == (16, 0)


def test_choice_derivatives_match_conditional_log_likelihood():
    fit = pd.DataFrame(
        {
            "campaign": ["a", "b", "a", "b", "b", "empty", "all"],
            "person": range(7),
            "label": [1, 0, 0, 1, 0, 0, 1],
        }
    )
    scores = np.array([0.3, -0.5, 0.7, 0.4, -0.1, 1.0, 2.0])

    def objective(s):
        a = log_softmax(s[[0, 2]])[0]
        b = log_softmax(s[[1, 3, 4]])[1]
        return -2 * (a + np.sqrt(2) * b) / (1 + np.sqrt(2))

    grad, hess = boost_choice.ChoiceLoss(fit)(scores, None)
    eps = 1e-4
    for i, step in enumerate(eps * np.eye(len(fit))):
        a, b = objective(scores + step), objective(scores - step)
        assert grad[i] == pytest.approx((a - b) / (2 * eps), abs=1e-8)
        assert hess[i] == pytest.approx((a + b - 2 * objective(scores)) / eps**2, abs=1e-6)
