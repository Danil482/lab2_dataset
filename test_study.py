import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import sparse
from features_lab import validate, retrieval_features, text_view, clean
from models import match_rows, text_neighbours, rrf, validation, NAMES
from experiment import paired_interval
from sampling_check import global_control
from kairos_outreach.metric import within_campaign_auc


class StudyTests(unittest.TestCase):
    def test_metric_keeps_ties_and_weights(self):
        y = [1,0,0,1,0,0]
        self.assertEqual(within_campaign_auc(y,[3,1,3,0,1,9],list("AAABBC")),.5)
        self.assertEqual(within_campaign_auc(y,[3,3,3,5,5,0],list("AAABBC")),.5)

    def test_sampling_no_duplicates_or_cross_campaign(self):
        labels = np.array([1,0,0,0,0,1,1,0,0,0,1])
        campaign = np.array(list("AAAAABBBCCD"))
        pick = match_rows(labels,campaign,np.random.default_rng(42))
        self.assertEqual(len(set(pick)),len(pick))
        self.assertTrue({0,5,6,7}.issubset(pick))
        self.assertEqual(sum(campaign[pick]=="A"),3)
        self.assertEqual(sum(campaign[pick]=="B"),3)
        self.assertEqual(len(pick),6)
        np.testing.assert_array_equal(pick,match_rows(labels,campaign,np.random.default_rng(42)))

    def test_control_holds_class_counts_and_repliers_fixed(self):
        y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0])
        ids = np.array([0, 1, 2, 3, 5, 6])
        other = global_control(ids, y, np.random.default_rng(142))
        np.testing.assert_array_equal(y[ids], y[other])
        np.testing.assert_array_equal(ids[y[ids] == 1], other[y[ids] == 1])
        self.assertEqual(len(set(other)), len(ids))
        self.assertFalse(np.array_equal(ids, other))

    def test_bm25_and_graph_scores(self):
        d=sparse.csr_matrix([[2.,1.,0.],[0.,1.,2.],[0.,0.,0.]])
        q=sparse.csr_matrix([[1.,0.,1.],[1.,0.,0.],[1.,1.,0.]])
        res=retrieval_features(d,q,d[:2],q[:2])
        self.assertAlmostEqual(res.bm25[0],np.log(2)*2*2.2/(2+1.2))
        self.assertAlmostEqual(res.jaccard[0],1/3)
        self.assertAlmostEqual(res.adamic_adar[0],1/np.log(3))
        self.assertEqual(res.shared[0],1)
        self.assertEqual(res.bm25[1],0)
        self.assertTrue(res.iloc[2].isna().all().item())
        self.assertEqual(res.bm25[0],retrieval_features(d,q*4,d[:2],q[:2]).bm25[0])

    def test_vocabulary_fitted_without_held_out_text(self):
        source=SimpleNamespace(documents=pd.Series(["garden rivers","garden ocean","rivers ocean","unseen"]),
                               queries=pd.Series(["garden","rivers","garden","ocean"]))
        a=text_view(source,np.arange(3))
        source.documents.iloc[3]="novel words garden"
        source.queries.iloc[3]="garden"
        b=text_view(source,np.arange(3))
        self.assertEqual(a.terms,b.terms)
        self.assertEqual(a.tokens[-1].nnz,0)
        np.testing.assert_allclose(a.tokens[:3].toarray(),b.tokens[:3].toarray())
        pd.testing.assert_frame_equal(a.links.iloc[:3],b.links.iloc[:3])
        self.assertEqual(clean("Analyst ⟨AUTHOR_2⟩ COMPANY_123 ⟨SENDER⟩"),"analyst")

    def test_person_cannot_cross_parts(self):
        df=pd.DataFrame(dict(person=["a","b","a"],campaign=["x","y","z"],pair=[1,2,3],
                             split=["train","val","test"],label=[1,0,0]))
        with self.assertRaises(ValueError):
            validate(df)

    def test_rank_fusion_is_local(self):
        raw=pd.DataFrame({"first":[2.,1.,30.],"second":[1.,1.,35.]})
        result=rrf(raw,np.array(["a","a","b"]),["first","second"])
        self.assertGreater(result[0],result[1])
        self.assertAlmostEqual(result[2],2/61)
        self.assertAlmostEqual(result[0],1/61+1/61.5)

    def test_neighbours_same_campaign_only(self):
        x=sparse.csr_matrix(np.ones((4,1)))
        s=text_neighbours(x,np.array([0,1]),np.array([2,3]),np.array(["a","b","a","b"]),np.array([1,0]))
        np.testing.assert_allclose(s,[1,0])

    def test_equality_gives_zero_paired_interval(self):
        x=pd.DataFrame(dict(label=[1,0,0,1,0],campaign=list("AAABB"),score=[1.,2.,3.,1.,0.]))
        delta=paired_interval(x.assign(baseline=x.score))
        self.assertEqual(delta["lo"],0)
        self.assertEqual(delta["hi"],0)
        self.assertEqual(delta["tied"],2)

    def test_cannot_select_on_test(self):
        k=pd.DataFrame(dict(split=["test","test"],campaign=["a","a"],label=[1,0]))
        with self.assertRaises(ValueError):
            validation(k,pd.DataFrame({name:[1.,0.] for name in NAMES}))


if __name__=="__main__":
    unittest.main()
