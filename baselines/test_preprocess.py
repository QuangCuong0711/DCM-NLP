import tempfile
import unittest
from pathlib import Path

import pandas as pd

from baselines.preprocess import load_and_prepare_splits


class IHCStage1PreprocessTest(unittest.TestCase):
    def test_merges_hate_labels_and_marks_hate_as_positive(self):
        splits = {
            "train": [("implicit", "im_hate"), ("explicit", "ex_hate"), ("safe", "not_hate")],
            "dev": [("implicit dev", "implicit_hate"), ("safe dev", "not_hate")],
            "test": [("explicit test", "explicit_hate"), ("safe test", "not_hate")],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = {}
            for split_name, rows in splits.items():
                path = Path(tmpdir) / f"{split_name}.csv"
                pd.DataFrame(rows, columns=["post", "class"]).to_csv(path, index=False)
                paths[split_name] = path

            bundle = load_and_prepare_splits(
                train_csv=str(paths["train"]),
                dev_csv=str(paths["dev"]),
                test_csv=str(paths["test"]),
                dataset="ihc",
                task="stg1_binary",
            )

        self.assertEqual(bundle.label_names, ["not_hate", "hate"])
        self.assertEqual(bundle.positive_label_idx, 1)
        self.assertEqual(bundle.stats["label_distribution_train"], {"not_hate": 1, "hate": 2})
        self.assertEqual(bundle.y_train.tolist(), [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
