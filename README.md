# Cup Model — CupGraph + ConvNeXt v1

네 시점(SW, SE, NE, NW)의 RGB-D 관측으로 요청한 컵을 구분하고 손잡이 집기점을 예측하는 모델입니다. 최신 모델의 코드와 학습 과정은 `improved.ipynb`에 들어 있습니다.

## 포함 파일

| 파일 | 용도 |
| --- | --- |
| `improved.ipynb` | 최신 CupGraph 모델, 학습, 독립 추론, 시각화 및 평가 코드 |
| `weights/cupgraph_convnext_v1.pth` | 노트북이 기본으로 불러오는 최신 학습 가중치 |
| `weights/baseline.pth` | 제공된 SW baseline 가중치 |
| `weights/improved_bev_v1.pth` | 이전 four-view BEV 실험 가중치 |
| `weights/pretrained/convnext_tiny_imagenet1k_v1.pth` | 학습 초기화용 ImageNet ConvNeXt-Tiny 가중치 |

데이터셋과 강의 공용 코드(`common/`, `robot/`, `robot_world/`), 실행 로그는 포함하지 않습니다. 데이터셋 이미지가 포함된 노트북 실행 출력도 비웠으며 셀의 소스 코드는 원본과 동일합니다. 이 저장소는 요청한 노트북·README·가중치 보관용이며 강의 최종 제출 ZIP 전체 구성과는 다릅니다.

## 받기

가중치는 Git LFS로 관리합니다. Git과 Git LFS를 설치한 뒤 실행하세요.

```bash
git lfs install
git clone https://github.com/apaulox/cup-model.git
cd cup-model
git lfs pull
```

## 실행

Python 3.11에서 확인한 패키지 범위는 다음과 같습니다. 별도 환경에 설치할 경우:

```bash
python -m pip install "numpy>=1.26,<2" "Pillow>=9.1" "torch>=2.9,<2.10" "torchvision>=0.24,<0.25" "pandas>=2.0" "pybullet>=3.2" "tqdm>=4.66,<5" "matplotlib>=3.6" "imageio>=2.25" "wandb>=0.19,<1" jupyterlab
```

강의에서 제공한 기존 프로젝트 폴더에 `improved.ipynb`와 `weights/`를 배치하고 Jupyter에서 노트북을 엽니다. `dataset/` 또는 `dataset.zip` 및 공용 코드가 별도로 필요합니다. 첫 설정 셀의 `PROJECT_DIR`, `DATA_DIR`, `SAVE_PATH`를 환경에 맞게 확인하세요.

기본 설정은 저장된 체크포인트로 VAL 한 요청을 추론합니다. 학습(`RUN_TRAINING`), 전체 VAL 추론(`RUN_PREDICTION_EVALUATION`), 로봇 평가(`RUN_ROBOT_EVALUATION`)는 모두 꺼져 있습니다. 최신 체크포인트에는 추론에 필요한 backbone이 포함되어 있어 별도 가중치 다운로드나 로그인이 필요하지 않습니다.

데이터 로더 없이 모델을 사용하는 경우, 저장소 루트에서 노트북의 `cafe.inference` 태그 셀만 순서대로 실행할 수 있습니다:

```python
import json
from pathlib import Path

notebook = json.loads(Path("improved.ipynb").read_text(encoding="utf-8"))
namespace = {}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code" and "cafe.inference" in cell.get("metadata", {}).get("tags", []):
        exec("".join(cell["source"]), namespace)

predictor = namespace["Predictor"]("weights/cupgraph_convnext_v1.pth", device="cpu")
# prediction = predictor.predict(observations, request)
```

`observations`는 네 시점별 `rgb`와 `geometry`(`depth_m`, `depth_valid`, `K`, `camera_to_world`)를 포함합니다. `request`는 요청의 `text`, `color`, `pattern`만 포함합니다. 출력은 `PICK`과 선택 시점·월드 좌표(선택적으로 픽셀 좌표), 또는 이유가 있는 `NO_PICK`입니다. GT mask/parts/reference/visibility나 데이터셋 ID는 추론 입력으로 사용하지 않습니다.

## 저장된 검증 결과

2026-11-24까지 완료된 동일 고정 VAL 546개와 공용 로봇 제어기 평가 기록입니다. 이번 업로드를 위해 학습이나 전체 평가를 다시 실행하지 않았습니다.

| 모델 | 성공 / 요청 | 성공률 |
| --- | ---: | ---: |
| SW baseline | 281 / 546 | 51.47% |
| 이전 four-view BEV v1 | 347 / 546 | 63.55% |
| CupGraph + ConvNeXt v1 | 513 / 546 | 93.96% |

CupGraph는 월드 좌표의 원형 컵 후보를 여러 시점에 대응하고, 고정 ConvNeXt 특징과 학습된 인식 head로 컵을 선택한 뒤 별도 손잡이 분할 모델을 적용합니다. 단계별 학습 파이프라인이며 원형 직립 컵 가정, 가림, 깊이·교정 오차와 집기 물리의 한계가 있습니다. 위 결과는 고정 VAL 측정치입니다.

## 가중치 SHA-256

```text
e52ecc0f2ff0497d37759336b148cf2040058d137abb2d2c4e7055a9e072ce03  weights/baseline.pth
fc1151d0d411c4ee51edd7af95a456cf30db7d8ae8d117048e2a65c319812a2a  weights/cupgraph_convnext_v1.pth
c123599297c3c191c3d607d62c119d3f54714274bd0bc017fcf097f11d9b9510  weights/improved_bev_v1.pth
983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d  weights/pretrained/convnext_tiny_imagenet1k_v1.pth
```
