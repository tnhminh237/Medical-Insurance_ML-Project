"""Kiểm thử nạp mô hình models/, ngưỡng Train, SHAP và giao diện Streamlit."""
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from streamlit.testing.v1 import AppTest

WEB_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = WEB_DIR.parent
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

import prediction


class WebIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.model, cls.thresholds, cls.metadata, _ = prediction.load_bundle()
        cls.test = pd.read_csv(PROJECT_ROOT / "data/medical_insurance_test.csv")

    def test_artifact_paths_point_to_root_models(self):
        model_path, threshold_path, metadata_path = prediction.artifact_paths()
        self.assertEqual(model_path, PROJECT_ROOT / "models/regression_pipeline.joblib")
        self.assertEqual(threshold_path, PROJECT_ROOT / "models/cost_thresholds.json")
        self.assertEqual(metadata_path, PROJECT_ROOT / "models/model_metadata.json")

    def test_model_metrics_and_levels_on_test_set(self):
        y = self.model.predict(self.test[prediction.FEATURES])
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(r2_score(self.test.charges, y), 0.85)
        self.assertGreater(mean_absolute_error(self.test.charges, y), 0.0)
        self.assertGreater(np.sqrt(mean_squared_error(self.test.charges, y)), 0.0)
        predicted_levels = prediction.levels(y, self.thresholds)
        self.assertTrue(set(predicted_levels).issubset({"Thấp", "Trung bình", "Cao"}))

    def test_threshold_boundary_rules(self):
        lo, hi = self.thresholds["lower"], self.thresholds["upper"]
        np.testing.assert_array_equal(
            prediction.levels([lo, np.nextafter(lo, np.inf), hi, np.nextafter(hi, np.inf)], self.thresholds),
            ["Thấp", "Trung bình", "Trung bình", "Cao"],
        )

    def test_predict_and_shap_additivity(self):
        for row in [prediction.EXAMPLE_PROFILE, *self.test.iloc[:5][prediction.FEATURES].to_dict("records")]:
            result = prediction.predict(row)
            self.assertAlmostEqual(result.cost_usd, self.model.predict(pd.DataFrame([row]))[0])
            self.assertAlmostEqual(result.base_value_usd + sum(result.contributions_usd.values()), result.cost_usd)
            self.assertEqual(result.cost_tier, prediction.levels([result.cost_usd], self.thresholds)[0])

    def test_invalid_inputs_rejected(self):
        for changed in [
            {"age": 17}, {"age": 65}, {"age": None}, {"children": True},
            {"bmi": float("nan")}, {"children": 1.5}, {"region": "unknown"},
        ]:
            with self.assertRaises(ValueError):
                prediction.predict({**prediction.EXAMPLE_PROFILE, **changed})

    def test_web_inputs_update_prediction(self):
        app = AppTest.from_file(str(WEB_DIR / "app.py")).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        profiles = [
            prediction.EXAMPLE_PROFILE,
            dict(age=25, sex="female", bmi=21.0, children=0, smoker="no", region="northwest"),
            dict(age=48, sex="male", bmi=28.0, children=2, smoker="no", region="northeast"),
        ]
        for row in profiles:
            for key in ["age", "bmi", "children"]:
                app.number_input(key=key).set_value(row[key])
            for key in ["sex", "smoker", "region"]:
                app.selectbox(key=key).select(row[key])
            app.run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            expected = prediction.predict(row)
            value = next(m.value for m in app.metric if m.label == "Chi phí ước tính (USD/năm)")
            displayed = float(value.replace(".", "").replace(",", "."))
            self.assertAlmostEqual(displayed, round(expected.cost_usd, 2))
            self.assertEqual(next(m.value for m in app.metric if m.label == "Mức chi phí"), expected.cost_tier)


if __name__ == "__main__":
    unittest.main(verbosity=2)
