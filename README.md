# CupGraph V2 — four-view cup picking

비공개 모델 저장소입니다. 기존 V1 파일을 재사용하면서 두 버전을 Git 브랜치로 구분합니다.

| 버전 | 브랜치 | 고정 VAL 로봇 성공률 | 변경 범위 |
| --- | --- | --- | --- |
| [V1](https://github.com/apaulox/cup-model/tree/codex/cupgraph-v1) | `codex/cupgraph-v1` | 513/546 · 93.96% | 월드 좌표 컵 대응 + ConvNeXt 인식 + HandleNet |
| [V2](https://github.com/apaulox/cup-model/tree/codex/cupgraph-v2) | `codex/cupgraph-v2` | 517/546 · 94.69% | 다양한 손잡이 후보 + TRAIN 결과로 학습한 GraspCritic |

현재 브랜치의 노트북/제출 설정은 **V2**입니다. `main`은 기존 V1 노트북을 유지합니다. 기존 V1 가중치와 사전학습 가중치는 같은 Git LFS 객체를 재사용합니다.

## 구조

네 시점 SW/SE/NE/NW RGB-D → 공통 월드 좌표 → 원형 컵 인스턴스와 시점 대응 → 컵별 ConvNeXt 특징 통합 → 요청 색/무늬로 컵 선택 → HandleNet 손잡이 분할 → 집기점 선택 → 공용 제어기.

V2는 V1의 인식·분할 가중치를 고정합니다. 각 시점에서 최대 8개, 전체 최대 32개 표면 후보를 생성하고 51개 공개 입력 특징으로 ExtraTrees 128개 트리의 성공 점수를 계산합니다. 기존 후보 점수 ≥0.9, 최고 후보 점수 <0.9, 또는 개선 폭 <0.1이면 기존 후보를 유지합니다. TRAIN 후보 동작 10,043개로 학습했으며 VAL 사후 진단은 학습에 사용하지 않았습니다. 추론 중에는 시뮬레이터나 GT를 조회하지 않습니다.

## 파일

- `improved.ipynb`: 해당 버전의 설명·학습·추론·시각화·평가. `cafe.inference` 태그 셀은 독립 추론 정의입니다.
- `experiments/cupgraph_graspcritic_v2/`: 사람이 읽고 수정할 수 있는 원본 Python 소스와 설정.
- `weights/cupgraph_graspcritic_v2.pth`: 현재 버전의 체크포인트. 추론에 필요한 backbone도 포함합니다.
- `results/`: 완료된 평가/검증 기록. 새 학습이나 전체 평가는 이번 업로드에서 실행하지 않았습니다.
- `MODEL_MANIFEST.json`: 버전·체크포인트 SHA-256·원본 소스 SHA-256·노트북 스위치.
- `submission.json`, `baseline.ipynb`, `requirements.txt`: 제출 형식 및 실행 준비 파일.

## 받기와 실행

Git LFS가 설치된 환경에서 받으세요.

```bash
git lfs install
git clone --branch codex/cupgraph-v2 https://github.com/apaulox/cup-model.git
cd cup-model
git lfs pull
python -m pip install -r requirements.txt
```

강의 제공 프로젝트의 `dataset/` 또는 `dataset.zip`, `common/`, `robot/`, `robot_world/`가 별도로 필요합니다. 이 저장소에는 원본 데이터, 공용 제어기, 캐시, 개인 키, 노트북 이미지 출력, 대규모 학습 중간 산출물을 넣지 않았습니다.

Jupyter에서 `improved.ipynb`를 위에서부터 실행합니다. 현재 실제 코드 스위치는 `MAX_LEVEL=1; RUN_BASE_TRAINING=False; RUN_CRITIC_TRAINING=False; RUN_PREDICTION_EVALUATION=True; RUN_ROBOT_EVALUATION=True`입니다.
현재 작업용 V2 노트북의 Run All은 L1 전체 예측과 로봇 평가까지 실행합니다. 검토만 할 때는 두 평가 스위치를 False로 바꾸세요.
MAX_LEVEL 1/2/3은 각각 L1 / L1+L2 / L1+L2+L3 범위입니다. 재학습 결과를 사용할 때는 CHECKPOINT_PATH를 새 파일로 지정해야 합니다.

노트북의 일부 설명문·기록에는 이전 기본값과 원래 WSL 경로가 남아 있습니다. 실제 실행은 코드 스위치와 체크포인트를 기준으로 하고, 원래 경로는 완료된 실험의 provenance로 읽으세요. `pipeline.py`/`finalize.py`는 원래 실험의 경로와 활성화 작업을 담은 기록용 조율 코드입니다. 다른 환경에서는 노트북 또는 새 run을 지정하는 단계별 명령을 사용하세요.

## 검증 결과와 한계

현재 버전: **517/546**. V2는 V1 대비 4건 개선, 새 실패 0건입니다. 개선된 4개 요청은 동일한 depth/캘리브레이션 배치를 공유합니다. V2 잔여 실패는 잘못된 컵 6, 가짜 컵 후보로 NO_PICK 1, 집기 실패 22입니다. 사후 후보 실행으로 집기 실패 22건 중 16건에서 성공 후보가 확인됐지만, 이는 별도 개선 모델의 성공률이 아닙니다.

원형 직립 컵 가정, 깊이/교정 오차, 무늬 오분류 및 집기 실행 가능성의 한계가 있습니다. NO_PICK과 오류도 성공률 분모에 포함합니다. 공용 제어기와 고정 TRAIN/VAL split은 변경하지 않았습니다.
