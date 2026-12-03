import csv
from io import StringIO
import unittest

from fault_app.model import (
    FEATURES,
    DataValidationError,
    predict_csv,
    train_and_evaluate,
)


def make_csv(rows: list[dict[str, object]]) -> bytes:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def training_rows() -> list[dict[str, object]]:
    rows = []
    for index in range(100):
        rows.append(
            {
                "사례ID": f"TR-{index:04}",
                "제품유형": ("L", "M", "H")[index % 3],
                "대기온도_K": 297 + index % 8,
                "공정온도_K": 307 + index % 8,
                "회전속도_rpm": 1200 + index * 8,
                "토크_Nm": 20 + index % 60,
                "공구사용시간_min": index * 2,
                "고장여부": int(index % 2 == 0),
            }
        )
    return rows


class ModelTests(unittest.TestCase):
    def test_training_evaluates_stratified_holdout_and_uses_only_requested_features(self) -> None:
        result = train_and_evaluate(make_csv(training_rows()))

        self.assertEqual(sum(sum(row) for row in result.confusion), 20)
        self.assertEqual(list(result.feature_importance.columns), ["항목", "중요도"])
        self.assertEqual(set(result.feature_importance["항목"]), set(FEATURES))
        self.assertEqual(result.model.named_steps["classifier"].max_depth, 4)
        self.assertEqual(
            result.model.named_steps["preprocess"]
            .named_transformers_["product_type"]
            .categories_[0]
            .tolist(),
            ["L", "M", "H"],
        )

    def test_predictions_keep_identifier_and_flag_values_outside_training_range(self) -> None:
        result = train_and_evaluate(make_csv(training_rows()))
        prediction = {
            "사례ID": "PR-1",
            "제품유형": "L",
            "대기온도_K": 297,
            "공정온도_K": 307,
            "회전속도_rpm": 5000,
            "토크_Nm": 30,
            "공구사용시간_min": 20,
        }
        predicted = predict_csv(result.model, make_csv([prediction]), result.ranges)

        self.assertEqual(predicted.loc[0, "사례ID"], "PR-1")
        self.assertIn("회전속도_rpm", predicted.loc[0, "학습 범위 확인"])
        self.assertGreaterEqual(predicted.loc[0, "고장 클래스 모델 점수"], 0)
        self.assertLessEqual(predicted.loc[0, "고장 클래스 모델 점수"], 1)
        self.assertNotIn("고장여부", predicted.columns)

    def test_invalid_numeric_and_missing_columns_are_reported(self) -> None:
        result = train_and_evaluate(make_csv(training_rows()))
        bad_numeric = make_csv(
            [
                {
                    "사례ID": "PR-1",
                    "제품유형": "L",
                    "대기온도_K": 297,
                    "공정온도_K": 307,
                    "회전속도_rpm": 1200,
                    "토크_Nm": "숫자오류",
                    "공구사용시간_min": 20,
                }
            ]
        )
        with self.assertRaisesRegex(DataValidationError, "토크_Nm"):
            predict_csv(result.model, bad_numeric, result.ranges)

        missing_column = make_csv([{"제품유형": "L"}])
        with self.assertRaisesRegex(DataValidationError, "필수 열"):
            predict_csv(result.model, missing_column, result.ranges)


if __name__ == "__main__":
    unittest.main()
