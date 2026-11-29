"""Suy luận bằng Pipeline đã huấn luyện tại models/ và SHAP thật."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypedDict
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
FEATURE_LABELS = {
    "age": "Tuổi",
    "bmi": "BMI",
    "children": "Số con",
    "sex": "Giới tính",
    "smoker": "Hút thuốc",
    "region": "Khu vực",
}


class Profile(TypedDict):
    age: int
    sex: str
    bmi: float
    children: int
    smoker: str
    region: str


@dataclass(frozen=True)
class Prediction:
    cost_usd: float
    contributions_usd: dict[str, float]
    cost_tier: str
    model_source: str
    model_name: str
    base_value_usd: float


EXAMPLE_PROFILE: Profile = dict(
    age=45, sex="male", bmi=30.5, children=1, smoker="yes", region="southeast"
)


def levels(values, thresholds):
    return np.asarray(thresholds["labels"])[
        np.searchsorted([thresholds["lower"], thresholds["upper"]], values, side="left")
    ]


def grouped_shap(pipeline, shap_values):
    """Cộng các cột one-hot về sáu đặc trưng gốc, giữ tính cộng của SHAP."""
    prep = pipeline.steps[0][1]
    values = np.asarray(shap_values)
    grouped = pd.DataFrame(0.0, index=range(len(values)), columns=FEATURES)
    for j, name in enumerate(prep.get_feature_names_out()):
        original = name.split("__", 1)[-1]
        feature = next(f for f in FEATURES if original == f or original.startswith(f + "_"))
        grouped[feature] += values[:, j]
    return grouped


def artifact_paths():
    folder = PROJECT_ROOT / "models"
    paths = tuple(
        folder / name
        for name in ["regression_pipeline.joblib", "cost_thresholds.json", "model_metadata.json"]
    )
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Thiếu tệp mô hình: " + ", ".join(missing) + ". Kiểm tra lại thư mục models/."
        )
    return paths


@lru_cache(maxsize=2)
def _load_bundle(signature):
    model_path, threshold_path, metadata_path = [Path(item[0]) for item in signature]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    trained_sklearn = metadata.get("versions", {}).get("scikit-learn")
    if trained_sklearn and trained_sklearn != sklearn.__version__:
        warnings.warn(
            f"Phiên bản scikit-learn hiện tại ({sklearn.__version__}) khác lúc huấn luyện ({trained_sklearn}).",
            RuntimeWarning,
            stacklevel=2,
        )
    expected_sha = metadata.get("pipeline_sha256")
    if expected_sha and hashlib.sha256(model_path.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError("Model không khớp metadata. Hãy kiểm tra lại bộ tệp mô hình.")
    model = joblib.load(model_path)
    if list(model.feature_names_in_) != FEATURES or metadata["target_transform"] is not None:
        raise ValueError("Pipeline không đúng schema hoặc thang đo USD của dự án.")
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    if not thresholds["lower"] < thresholds["upper"] or thresholds["labels"] != ["Thấp", "Trung bình", "Cao"]:
        raise ValueError("Ngưỡng phân mức không hợp lệ.")
    return model, thresholds, metadata, shap.TreeExplainer(model.steps[-1][1])


def load_bundle():
    signature = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in artifact_paths())
    return _load_bundle(signature)


def find_and_load_model():
    model, _, _, _ = load_bundle()
    return model, str(artifact_paths()[0])


def profile_frame(profile: Profile):
    missing = [k for k in FEATURES if k not in profile]
    if missing:
        raise ValueError("Thiếu trường đầu vào: " + ", ".join(missing))
    row = {k: profile[k] for k in FEATURES}
    for key, lower, upper in [("age", 18, 64), ("children", 0, 5), ("bmi", 15.96, 53.13)]:
        raw_val = row[key]
        if raw_val is None or isinstance(raw_val, bool):
            raise ValueError(f"{key} phải là số hợp lệ trong [{lower}, {upper}].")
        try:
            number = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} phải là số hợp lệ trong [{lower}, {upper}].") from exc
        if not np.isfinite(number) or not lower <= number <= upper:
            raise ValueError(f"{key} phải nằm trong [{lower}, {upper}].")
        if key != "bmi" and number != int(number):
            raise ValueError(f"{key} phải là số nguyên.")
        row[key] = number if key == "bmi" else int(number)
    for key, allowed in {
        "sex": ["male", "female"],
        "smoker": ["yes", "no"],
        "region": ["northeast", "northwest", "southeast", "southwest"],
    }.items():
        if row[key] not in allowed:
            raise ValueError(f"{key} không hợp lệ: {row[key]}")
    return pd.DataFrame([row], columns=FEATURES)


def predict_with_ml_model(model, profile: Profile):
    value = float(model.predict(profile_frame(profile))[0])
    if not np.isfinite(value):
        raise ValueError("Mô hình trả về giá trị không hữu hạn.")
    return value


def predict(profile: Profile) -> Prediction:
    model, thresholds, metadata, explainer = load_bundle()
    frame = profile_frame(profile)
    cost = float(model.predict(frame)[0])
    if not np.isfinite(cost):
        raise ValueError("Mô hình trả về giá trị không hữu hạn.")
    contributions = grouped_shap(
        model, explainer.shap_values(model.steps[0][1].transform(frame))
    ).iloc[0]
    base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    np.testing.assert_allclose(base + contributions.sum(), cost, rtol=1e-6, atol=1e-5)
    return Prediction(
        cost_usd=cost,
        contributions_usd={FEATURE_LABELS[k]: float(v) for k, v in contributions.items()},
        cost_tier=str(levels([cost], thresholds)[0]),
        model_source="trained_ml",
        model_name=metadata["model_name"],
        base_value_usd=base,
    )
