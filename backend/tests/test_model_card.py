import json
import tempfile
import unittest
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from churnscope import model_card, train  # noqa: E402
from tests.test_api import make_ml_config  # noqa: E402


class ModelCardTests(unittest.TestCase):
    def test_card_uses_report_numbers_and_flags_demo_data(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = make_ml_config(Path(d))
            rep = train.run(cfg, demo=True)
            text = model_card.render(json.loads((Path(d) / "models" / rep["run_id"] / "report.json").read_text()))
        self.assertIn(rep["run_id"], text)
        self.assertIn(f"{rep['test']['roc_auc']:.3f}", text)
        self.assertIn("synthetic demo data", text)
        self.assertIn("Limitations", text)


if __name__ == "__main__":
    unittest.main()
