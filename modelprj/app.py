from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from fault_app.model import (
    FEATURES,
    NUMERIC_FEATURES,
    DataValidationError,
    load_training_data,
    predict_csv,
    predict_features,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
TRAINING_FILE = "설비_학습용.csv"
PREDICTION_FILE = "설비_새데이터_예측용.csv"

st.set_page_config(page_title="설비 고장 분류", page_icon="⚙️", layout="wide")


def find_data_file(filename: str) -> Path | None:
    for candidate in (BASE_DIR / "data" / filename, BASE_DIR / filename):
        if candidate.is_file():
            return candidate
    return None


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def clear_prediction_state() -> None:
    for key in ("direct_result", "batch_result"):
        st.session_state.pop(key, None)


st.title("설비 고장 분류 앱")
st.caption("모델 점수는 검증된 실제 고장 확률이 아니며, 이 앱은 설비를 자동 제어하지 않습니다.")

with st.sidebar:
    st.header("학습 자료")
    training_upload = st.file_uploader(
        "선택: 다른 학습 CSV 사용",
        type=["csv"],
        help="고장여부 정답 열과 지정된 6개 입력 열이 필요합니다.",
        key="training_upload",
    )

if training_upload is not None:
    training_bytes = training_upload.getvalue()
    training_source = f"업로드 파일: {training_upload.name}"
else:
    training_path = find_data_file(TRAINING_FILE)
    if training_path is None:
        st.error(f"{TRAINING_FILE}을 프로젝트 루트 또는 data 폴더에서 찾을 수 없습니다.")
        st.stop()
    training_source = str(training_path.relative_to(BASE_DIR))
    try:
        training_bytes = training_path.read_bytes()
    except OSError as exc:
        st.error(f"학습 파일을 읽을 수 없습니다: {exc}")
        st.stop()

training_fingerprint = digest(training_bytes)
if st.session_state.get("training_fingerprint") != training_fingerprint:
    st.session_state.pop("training_result", None)
    clear_prediction_state()
    st.session_state["training_fingerprint"] = training_fingerprint
    st.session_state["batch_fingerprint"] = None

st.subheader("1. 학습 자료 확인")
st.caption(f"사용 중인 학습 자료: {training_source}")
try:
    training_features, training_target, training_frame = load_training_data(training_bytes)
except DataValidationError as exc:
    st.error(f"학습 자료를 확인해 주세요.\n\n{exc}")
    st.stop()

count_columns = st.columns(2)
label_counts = training_target.value_counts()
count_columns[0].metric("정상 (0)", f"{int(label_counts.get(0, 0)):,}건")
count_columns[1].metric("고장 (1)", f"{int(label_counts.get(1, 0)):,}건")
st.dataframe(training_frame, width="stretch", hide_index=True)

st.subheader("2. 모델 학습 및 별도 평가")
st.write(
    "데이터를 정상·고장 비율을 유지해 80% 학습 / 20% 평가로 분할합니다. "
    "평가 자료는 전처리 학습에 사용하지 않습니다."
)
if st.button("모델 학습하기", type="primary"):
    try:
        with st.spinner("모델을 학습하고 평가 자료를 확인하고 있습니다..."):
            st.session_state["training_result"] = train_and_evaluate(training_bytes)
        clear_prediction_state()
        st.success("모델 학습과 별도 평가가 완료되었습니다.")
    except DataValidationError as exc:
        st.error(f"학습을 진행할 수 없습니다: {exc}")

training_result = st.session_state.get("training_result")
if training_result is None:
    st.info("예측 기능은 모델 학습을 완료한 뒤 사용할 수 있습니다.")
    st.stop()

metric_labels = [
    ("accuracy", "정확도"),
    ("recall", "고장 재현율"),
    ("precision", "고장 정밀도"),
    ("f1", "고장 F1"),
]
evaluation_table = pd.DataFrame(
    {
        "지표": [label for _, label in metric_labels],
        "학습 모델": [training_result.metrics[key] for key, _ in metric_labels],
        "전부 정상 기준": [training_result.baseline[key] for key, _ in metric_labels],
    }
)
st.dataframe(
    evaluation_table.style.format({"학습 모델": "{:.3f}", "전부 정상 기준": "{:.3f}"}),
    width="stretch",
    hide_index=True,
)

_, fp = training_result.confusion[0]
fn, _ = training_result.confusion[1]
baseline_tn, baseline_fp = training_result.baseline_confusion[0]
baseline_fn, baseline_tp = training_result.baseline_confusion[1]
st.write(f"학습 모델: 놓친 고장 **{fn}건**, 오경보 **{fp}건**.")
st.write(
    f"전부 정상 기준: 놓친 고장 **{baseline_fn}건**, 오경보 **{baseline_fp}건** "
    f"(정상 {baseline_tn}건을 정상으로 맞춤)."
)
st.caption("혼동표의 행은 실제값, 열은 예측값입니다. 새 CSV에는 정답이 없어 이 지표를 계산하지 않습니다.")
confusion_columns = st.columns(2)
confusion_columns[0].caption("학습 모델 혼동표")
confusion_columns[0].dataframe(
    pd.DataFrame(training_result.confusion, index=["실제 정상", "실제 고장"], columns=["예측 정상", "예측 고장"]),
    width="stretch",
)
confusion_columns[1].caption("전부 정상 기준 혼동표")
confusion_columns[1].dataframe(
    pd.DataFrame(training_result.baseline_confusion, index=["실제 정상", "실제 고장"], columns=["예측 정상", "예측 고장"]),
    width="stretch",
)

st.subheader("모델이 참고한 주요 항목")
st.bar_chart(training_result.feature_importance.set_index("항목"), y="중요도")
st.caption("항목 중요도와 각 예측의 판단 경로는 모델의 연관 신호이며, 고장의 확정적 원인이나 인과관계가 아닙니다.")

st.subheader("3. 학습한 모델로 예측")
manual_tab, batch_tab = st.tabs(["조건 직접 입력", "새 CSV 예측"])

with manual_tab:
    st.write("조건 6개를 입력한 뒤 예측을 누르세요. 학습 범위를 벗어난 숫자도 입력할 수 있으며 결과에 표시됩니다.")
    with st.form("manual_prediction"):
        product_type = st.selectbox("제품유형", ["L", "M", "H"])
        values = {}
        for column in NUMERIC_FEATURES:
            median = float(training_features[column].median())
            step = 1.0 if column in {"회전속도_rpm", "공구사용시간_min"} else 0.1
            values[column] = st.number_input(column, value=median, step=step, format="%.2f")
        manual_submit = st.form_submit_button("입력 조건 예측")
    if manual_submit:
        manual_features = pd.DataFrame([{"제품유형": product_type, **values}], columns=FEATURES)
        try:
            st.session_state["direct_result"] = predict_features(
                training_result.model,
                manual_features,
                training_result.ranges,
            )
        except DataValidationError as exc:
            st.error(f"입력값을 확인해 주세요: {exc}")
    direct_result = st.session_state.get("direct_result")
    if direct_result is not None:
        st.dataframe(direct_result, width="stretch", hide_index=True)
        st.caption("점수는 모델 내부의 고장 클래스 점수입니다. 보정·검증된 실제 고장 확률이 아닙니다.")
        direct_chart = pd.DataFrame(
            {"고장 클래스 모델 점수": [direct_result.iloc[0]["고장 클래스 모델 점수"]], "분류 기준(0.5)": [0.5]},
            index=["입력 조건"],
        )
        st.bar_chart(direct_chart)

with batch_tab:
    source_choice = st.radio(
        "예측 자료",
        ["제공된 새 데이터 사용", "CSV 파일 업로드"],
        horizontal=True,
        key="batch_source_choice",
    )
    prediction_bytes = None
    prediction_source = None
    if source_choice == "제공된 새 데이터 사용":
        prediction_path = find_data_file(PREDICTION_FILE)
        if prediction_path is None:
            st.warning(f"{PREDICTION_FILE}을 프로젝트 루트 또는 data 폴더에서 찾을 수 없습니다.")
        else:
            try:
                prediction_bytes = prediction_path.read_bytes()
                prediction_source = str(prediction_path.relative_to(BASE_DIR))
            except OSError as exc:
                st.error(f"예측 파일을 읽을 수 없습니다: {exc}")
    else:
        prediction_upload = st.file_uploader(
            "정답 열이 없는 예측 CSV",
            type=["csv"],
            key="prediction_upload",
        )
        if prediction_upload is not None:
            prediction_bytes = prediction_upload.getvalue()
            prediction_source = f"업로드 파일: {prediction_upload.name}"

    current_batch_fingerprint = digest(prediction_bytes) if prediction_bytes is not None else None
    if st.session_state.get("batch_fingerprint") != current_batch_fingerprint:
        st.session_state.pop("batch_result", None)
        st.session_state["batch_fingerprint"] = current_batch_fingerprint

    if prediction_bytes is not None:
        st.caption(f"예측 파일: {prediction_source}")
        st.info("예측 CSV에 정답 열이 포함되어 있더라도 분류 입력으로 사용하지 않으며 정확도를 계산하지 않습니다.")
        if st.button("CSV 예측 실행", type="primary"):
            try:
                with st.spinner("CSV 자료를 검증하고 예측하고 있습니다..."):
                    st.session_state["batch_result"] = predict_csv(
                        training_result.model,
                        prediction_bytes,
                        training_result.ranges,
                    )
            except DataValidationError as exc:
                st.error(f"예측 파일을 확인해 주세요.\n\n{exc}")
        batch_result = st.session_state.get("batch_result")
        if batch_result is not None:
            st.dataframe(batch_result, width="stretch", hide_index=True)
            st.caption("점수는 검증된 실제 고장 확률이 아닙니다. 범위 밖 입력은 학습 자료의 관측 최솟값·최댓값과 비교했습니다.")
            score_bins = pd.cut(batch_result["고장 클래스 모델 점수"], bins=10, include_lowest=True)
            score_histogram = score_bins.value_counts(sort=False)
            score_histogram.index = score_histogram.index.astype(str)
            st.bar_chart(score_histogram)
            st.bar_chart(batch_result["분류 결과"].value_counts())
            csv_content = batch_result.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "예측 결과 CSV 다운로드",
                data=csv_content,
                file_name="설비_고장_예측결과.csv",
                mime="text/csv",
            )
