# 설비 고장 분류 앱

Windows 11과 VS Code에서 실행하는 초보자용 로컬 앱입니다. 원본 CSV를 읽기만 하며 변경하지 않습니다.

## 1. 준비
1. [Python 3.13](https://www.python.org/downloads/)을 설치하고 설치 화면에서 **Add Python to PATH**를 선택합니다.
2. VS Code에서 이 프로젝트 폴더를 엽니다.
3. 메뉴 **터미널 → 새 터미널**을 선택합니다.

## 2. 가상 환경과 패키지 설치
PowerShell 터미널에서 아래 명령을 한 줄씩 실행합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PowerShell이 스크립트 실행을 차단하면 현재 터미널에서만 다음 명령을 실행한 뒤 가상 환경 활성화를 다시 시도합니다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 3. 앱 실행
프로젝트 폴더에서:

```powershell
python -m streamlit run app.py
```

브라우저가 열리면 학습 데이터 표를 확인하고 **모델 학습하기**를 누릅니다. 학습이 완료된 후 단건 입력 또는 CSV 업로드 예측을 사용할 수 있습니다. 중지는 터미널에서 `Ctrl+C`를 누릅니다.

## 데이터 파일
기본 파일은 프로젝트 루트에 둡니다. `data` 폴더를 사용하는 경우 같은 이름의 파일을 그 안에 둘 수 있습니다. 예측 CSV에는 지정된 6개 입력 열이 필요하며 사례ID는 선택 항목입니다. 오류가 있으면 앱이 행과 열을 안내합니다. 입력 열 이름은 원본과 동일해야 합니다.

## 결과 해석
평가 지표는 학습 자료에서 분리한 평가 자료에 대해서만 계산됩니다. 새 CSV에는 정답이 없으므로 정확도를 계산하지 않습니다. 고장 클래스 점수는 결정 트리의 모델 점수이지 검증된 실제 고장 확률이 아닙니다. 범위 표시는 학습 데이터의 관측 범위와 비교합니다. 항목 중요도와 분기 경로는 모델의 연관 신호이며 고장의 확정적 원인이 아닙니다.
