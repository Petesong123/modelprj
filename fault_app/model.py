from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "제품유형",
    "대기온도_K",
    "공정온도_K",
    "회전속도_rpm",
    "토크_Nm",
    "공구사용시간_min",
]
CATEGORICAL_FEATURES = ["제품유형"]
NUMERIC_FEATURES = FEATURES[1:]
TARGET = "고장여부"
ID_COLUMN = "사례ID"
THRESHOLD = 0.5


class DataValidationError(ValueError):
    """Raised when an input CSV or feature row is invalid."""


@dataclass
class TrainingResult:
    model: Pipeline
    metrics: dict[str, float]
    confusion: list[list[int]]
    baseline: dict[str, float]
    baseline_confusion: list[list[int]]
    feature_importance: pd.DataFrame
    ranges: dict[str, tuple[float, float]]


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    try:
        frame = pd.read_csv(
            BytesIO(content),
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )
    except UnicodeDecodeError as exc:
        raise DataValidationError("CSV를 UTF-8 형식으로 저장한 뒤 다시 업로드해 주세요.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"CSV 형식을 읽을 수 없습니다: {exc}") from exc
    if frame.empty:
        raise DataValidationError("CSV에 데이터 행이 없습니다.")
    if frame.columns.duplicated().any():
        raise DataValidationError("CSV에 중복된 열 이름이 있습니다.")
    return frame


def _validated_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise DataValidationError(f"필수 열이 없습니다: {', '.join(missing)}")

    errors: list[str] = []
    cleaned = frame[FEATURES].copy()
    cleaned["제품유형"] = cleaned["제품유형"].astype(str).str.strip()
    for row_index, value in cleaned["제품유형"].items():
        if value not in {"L", "M", "H"}:
            errors.append(f"{row_index + 2}행 제품유형: L, M, H 중 하나여야 합니다 (입력: {value or '빈값'}).")

    for column in NUMERIC_FEATURES:
        raw_values = cleaned[column].astype(str).str.strip()
        converted = pd.to_numeric(raw_values, errors="coerce")
        for row_index, raw_value in raw_values.items():
            numeric_value = converted.loc[row_index]
            if not raw_value:
                errors.append(f"{row_index + 2}행 {column}: 값이 비어 있습니다.")
            elif pd.isna(numeric_value) or not math.isfinite(float(numeric_value)):
                errors.append(f"{row_index + 2}행 {column}: 유효한 숫자가 아닙니다 (입력: {raw_value}).")
        cleaned[column] = converted

    if errors:
        shown = errors[:20]
        suffix = f"\n그 외 {len(errors) - len(shown)}개 오류는 생략했습니다." if len(errors) > len(shown) else ""
        raise DataValidationError("\n".join(shown) + suffix)
    return cleaned


def load_training_data(content: bytes) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    frame = read_csv_bytes(content)
    if TARGET not in frame.columns:
        raise DataValidationError(f"학습 CSV에 정답 열 '{TARGET}'이 없습니다.")
    features = _validated_features(frame)
    labels = frame[TARGET].astype(str).str.strip()
    invalid_labels = labels[~labels.isin(["0", "1"])]
    if not invalid_labels.empty:
        examples = ", ".join(
            f"{index + 2}행({value or '빈값'})" for index, value in invalid_labels.head(10).items()
        )
        raise DataValidationError(f"고장여부는 0 또는 1이어야 합니다: {examples}")
    target = labels.astype(int).rename(TARGET)
    return features, target, frame


def _make_model() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("product_type", OneHotEncoder(categories=[["L", "M", "H"]], handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    classifier = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def _scores(actual: pd.Series, predicted: Any) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "recall": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
        "precision": float(precision_score(actual, predicted, pos_label=1, zero_division=0)),
        "f1": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
    }


def _feature_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocess"]
    names = preprocessor.get_feature_names_out()
    values = model.named_steps["classifier"].feature_importances_
    totals = {feature: 0.0 for feature in FEATURES}
    for name, value in zip(names, values, strict=True):
        source_name = name.split("__", 1)[-1]
        feature = "제품유형" if source_name.startswith("제품유형_") else source_name
        totals[feature] += float(value)
    return (
        pd.DataFrame({"항목": list(totals), "중요도": list(totals.values())})
        .sort_values("중요도", ascending=False, ignore_index=True)
    )


def train_and_evaluate(content: bytes) -> TrainingResult:
    features, target, _ = load_training_data(content)
    counts = target.value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise DataValidationError("학습/평가 분할을 위해 정상과 고장 자료가 각각 2건 이상 필요합니다.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    model = _make_model()
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= THRESHOLD).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()

    baseline_predictions = [0] * len(y_test)
    baseline_matrix = confusion_matrix(y_test, baseline_predictions, labels=[0, 1]).tolist()
    ranges = {
        column: (float(x_train[column].min()), float(x_train[column].max()))
        for column in NUMERIC_FEATURES
    }
    return TrainingResult(
        model=model,
        metrics=_scores(y_test, predictions),
        confusion=matrix,
        baseline=_scores(y_test, baseline_predictions),
        baseline_confusion=baseline_matrix,
        feature_importance=_feature_importance(model),
        ranges=ranges,
    )


def _path_explanation(model: Pipeline, features: pd.DataFrame) -> list[str]:
    preprocess = model.named_steps["preprocess"]
    classifier = model.named_steps["classifier"]
    transformed = preprocess.transform(features)
    node_paths = classifier.decision_path(transformed)
    feature_names = preprocess.get_feature_names_out()
    explanations: list[str] = []
    for row_number in range(len(features)):
        node_ids = node_paths.indices[node_paths.indptr[row_number] : node_paths.indptr[row_number + 1]]
        conditions = []
        for node_id in node_ids:
            feature_index = classifier.tree_.feature[node_id]
            if feature_index < 0:
                continue
            feature_name = feature_names[feature_index].split("__", 1)[-1]
            threshold = classifier.tree_.threshold[node_id]
            value = transformed[row_number, feature_index]
            if feature_name.startswith("제품유형_"):
                category = feature_name.removeprefix("제품유형_")
                condition = (
                    f"제품유형이 {category}임"
                    if value > threshold
                    else f"제품유형이 {category}가 아님"
                )
            else:
                operator = "≤" if value <= threshold else ">"
                condition = f"{feature_name} {operator} {threshold:.3g}"
            conditions.append(condition)
        explanations.append("모델 판단 경로: " + ("; ".join(conditions) if conditions else "분기 조건 없음"))
    return explanations


def predict_features(
    model: Pipeline,
    features: pd.DataFrame,
    ranges: dict[str, tuple[float, float]],
    identifiers: list[str] | None = None,
) -> pd.DataFrame:
    validated = _validated_features(features)
    probabilities = model.predict_proba(validated)[:, list(model.classes_).index(1)]
    labels = probabilities >= THRESHOLD
    result = pd.DataFrame(
        {
            ID_COLUMN: identifiers if identifiers is not None else [f"입력-{i + 1}" for i in range(len(validated))],
            **{feature: validated[feature].values for feature in FEATURES},
            "분류 결과": ["고장으로 예측" if label else "정상으로 예측" for label in labels],
            "고장 클래스 모델 점수": probabilities,
        }
    )
    range_notes = []
    for _, row in validated.iterrows():
        outside = [
            column
            for column, (minimum, maximum) in ranges.items()
            if row[column] < minimum or row[column] > maximum
        ]
        range_notes.append("범위 밖: " + ", ".join(outside) if outside else "학습 범위 내")
    result["학습 범위 확인"] = range_notes
    result["모델 판단 근거"] = _path_explanation(model, validated)
    return result


def predict_csv(
    model: Pipeline,
    content: bytes,
    ranges: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    frame = read_csv_bytes(content)
    features = _validated_features(frame)
    identifiers = (
        frame[ID_COLUMN].astype(str).tolist()
        if ID_COLUMN in frame.columns
        else [f"행-{i + 2}" for i in range(len(frame))]
    )
    return predict_features(model, features, ranges, identifiers)
