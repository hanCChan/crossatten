import unittest
import numpy as np
from sklearn.metrics import f1_score,confusion_matrix
from recover import macro_f1


class MetricTests(unittest.TestCase):
    def test_absent_from_both_class_is_excluded_like_original_sklearn(self):
        y=[0,0,1,1];p=[0,1,1,1];cm=confusion_matrix(y,p,labels=[0,1,2])
        self.assertAlmostEqual(macro_f1(cm),f1_score(y,p,average='macro',zero_division=0))
        self.assertAlmostEqual(macro_f1(cm,all_classes=True),f1_score(y,p,average='macro',labels=[0,1,2],zero_division=0))
        self.assertNotEqual(macro_f1(cm),macro_f1(cm,all_classes=True))

    def test_predicted_only_class_still_counts(self):
        y=[0,0,1,1];p=[0,2,1,2];cm=confusion_matrix(y,p,labels=[0,1,2])
        self.assertAlmostEqual(macro_f1(cm),f1_score(y,p,average='macro',zero_division=0))
        self.assertEqual(macro_f1(cm),macro_f1(cm,all_classes=True))

    def test_all_classes_present_matches_both_conventions(self):
        cm=np.asarray([[8,2],[1,9]])
        self.assertEqual(macro_f1(cm),macro_f1(cm,all_classes=True))


if __name__=='__main__':unittest.main()
