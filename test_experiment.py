"""Small tests; no data download, clinical claims, or API calls."""
import unittest
import json
from pathlib import Path
import numpy as np
from experiment import scores, risks, build, DOMAINS


class PipelineChecks(unittest.TestCase):
    def test_decisions(self):
        y = np.array([0, 0, 1, 1, 0])
        p = np.array([.15, .55, .82, .48, .7])
        r = risks(y, p, np.abs(p-.5) >= .1)
        self.assertEqual((r["kept"],r["defer"],r["err_kept"],r["err_defer"]),(3,2,1,2))
        self.assertAlmostEqual(r["risk_kept"],1/3)

    def test_zero_referrals(self):
        y = np.array([1,0,1,0])
        p = np.array([.5,.9,.4,.1])
        self.assertIsNone(risks(y,p,np.ones(4,dtype=bool))['risk_defer'])
        self.assertAlmostEqual(scores(y,p)['acc'],.5)

    def test_domain_partition(self):
        names = [name for v in DOMAINS.values() for name in v]
        self.assertEqual((len(names),len(set(names)),len(DOMAINS)),(10,10,5))

    def test_synthetic_features(self):
        model=build().fit(["red apple"]*6+["blue pear"]*6,[0]*6+[1]*6)
        self.assertEqual(len(model[0].vocabulary_),6)
        self.assertLess(model.predict_proba(["red apple"])[0,1],.5)
        self.assertGreater(model.predict_proba(["blue pear"])[0,1],.5)

    def test_reference_invariants(self):
        z=json.loads(Path("reference.json").read_text(encoding="utf-8"))
        x=z["full"]
        self.assertEqual(x['n'],x['defer']+x['kept'])
        self.assertEqual(x['err'],x['err_kept']+x['err_defer'])
        self.assertEqual(sum(r["n"] for r in z['domains'].values()),x["n"])
        self.assertEqual(sum(r["n"] for r in z['agreement'].values()),x["n"])
        self.assertEqual(x["err_kept"],z["kept"]["fp"]+z["kept"]["fn"])
        self.assertGreater(z["boot"][2][0],0.)

    @unittest.skipUnless(Path("results.json").exists(), "Run experiment.py for the full check")
    def test_reproduction(self):
        reference, obtained = [json.loads(Path(s).read_text(encoding="utf8")) for s in ["reference.json","results.json"]]
        for k in ["n","kept","defer","err","err_kept","err_defer"]:
            self.assertEqual(reference["full"][k],obtained["full"][k])
        for method in reference["test"]:
            for key in ["f1","macro","auc","acc"]:
                self.assertAlmostEqual(reference["test"][method][key],obtained["test"][method][key],places=5)
        self.assertAlmostEqual(obtained["tau"],reference["tau"],places=5)


if __name__=="__main__":
    unittest.main()
