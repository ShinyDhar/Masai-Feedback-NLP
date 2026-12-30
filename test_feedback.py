"""Run with python -m unittest -v."""
import unittest
import pandas as pd
import numpy as np
from generate import ROOT, generate, COLUMNS, TOPICS, TEXT
from triage import inputs, review_plan, capacity


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.gold = generate()

    def test_reproducible_data(self):
        for name, frame in [('semester', self.frame), ('labels', self.gold)]:
            pd.testing.assert_frame_equal(pd.read_csv(ROOT / f'data/{name}.csv'), frame)

    def test_schema(self):
        self.assertEqual(list(self.frame), COLUMNS)
        self.assertEqual(self.frame.shape, (2400, 17))
        self.assertFalse(self.frame.isna().any().any())
        self.assertTrue(self.frame.UserID.is_unique)
        self.assertTrue(self.frame.UserID.equals(self.gold.UserID))
        self.assertTrue(self.frame.filter(regex='^Rating').isin(range(1, 6)).all().all())
        self.assertTrue(self.frame.filter(regex='marks$').isin(range(101)).all().all())
        self.assertTrue(self.gold[list(TOPICS)].sum(axis=1).between(1, 3).all())

    def test_split(self):
        groups = [set(inputs(self.frame.loc[g.index])) for _, g in self.gold.groupby('split')]
        self.assertEqual(len(groups), 3)
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_isolated_features(self):
        pd.testing.assert_series_equal(inputs(self.frame[[TEXT]]), inputs(self.frame))

    def test_routing(self):
        x = np.array([[.01,.99], [.6,.4], [.1,.9]])
        self.assertEqual(review_plan(x, ['mixed','positive'], audit_rate=0).tolist(),
                         ['defer','review','defer'])
        self.assertEqual(review_plan(x, ['mixed','positive'], audit_rate=1).tolist(),
                         ['audit','review','audit'])

    def test_labour_budget(self):
        self.assertEqual(capacity(2400, 1, review_seconds=15)['net hours saved'], 18)
        self.assertEqual(capacity(2400, 1, review_seconds=13.5)['net hours saved'], 19)
        with self.assertRaises(ValueError):
            capacity(0, 1)


if __name__ == '__main__':
    unittest.main()
