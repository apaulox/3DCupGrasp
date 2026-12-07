# CupGraph Final · 네 시점 컵 식별과 손잡이 집기

CupGraph는 네 대의 RGB-D 카메라로 테이블을 보고, 요청한 **색과 무늬의 컵**을 찾아 로봇에 **3D 집기점 하나**를 전달하는 컴퓨터 비전 프로젝트입니다. 컵의 무늬가 잘 보이는 카메라와 손잡이가 드러나는 카메라가 다를 수 있어, 먼저 네 시점에서 같은 컵을 연결합니다. 집기점을 고를 때는 손잡이 위치와 그리퍼가 도달할 자세를 함께 고려합니다.

## 파이프라인

![CupGraph 파이프라인. 네 시점의 RGB-D를 사용한 컵 식별과 도달 자세 기반 집기점 선택으로 구성됩니다.](results/final/visuals/cupgraph-pipeline.png)

1. **네 시점의 컵 연결** — 보정된 깊이 관측을 공통 월드 좌표로 옮깁니다. RANSAC으로 컵 몸체의 중심과 반경을 추정해, 다른 카메라에 찍힌 같은 컵의 이미지를 묶습니다.
2. **요청한 컵 식별** — ConvNeXt-Tiny가 여러 시점의 색과 무늬 단서를 합칩니다. 같은 색의 컵들이 경합하면 CLIP이 요청한 무늬와 각 컵 이미지의 유사도를 다시 평가합니다.
3. **손잡이 후보 생성** — HandleNet이 선택한 컵의 몸체와 손잡이를 분할합니다. 실측 깊이가 유효한 손잡이 주변에서 후보를 만들고, 필요하면 기준점 근처의 픽셀과 MobileSAM에서 얻은 점을 추가합니다.
4. **도달 자세를 고려한 집기점 선택** — 빈 작업대에서 Panda 팔의 접근과 닫기를 계산합니다. 도달한 자세에서 손가락 사이의 손잡이 표면과 주변 물체의 간섭을 깊이로 평가합니다. TRAIN의 시뮬레이션 집기 결과로 학습한 Extra Trees가 후보를 비교하고, 선택한 원본 픽셀의 실측 깊이로 구한 3D 점을 공용 제어기에 전달합니다.

좌표 변환, 색·무늬 점수 결합, 집기점 교체 규칙의 수식과 세부 실험은 [Full paper (PDF)](reports/HyunwooChung-3DCupGrasp.pdf)를 참고하세요.

## 선택이 바뀐 두 사례

### 컵 선택 · ConvNeXt 이후 CLIP 재평가

`scene129/request03`의 요청은 **흰색 잎무늬 컵**입니다. ConvNeXt의 초기 순위에서는 흰색 줄무늬 컵 `00`이 앞섰습니다. CLIP이 컵 이미지의 잎무늬 단서를 다시 평가한 뒤, 결합 점수에서 정답인 컵 `03`이 1위로 바뀌었습니다.

![ConvNeXt의 초기 순위는 컵 00을, CLIP을 반영한 최종 순위는 흰색 잎무늬 컵 03을 선택합니다.](results/final/visuals/cupgraph-clip-reranking.png)

### 로봇 팔 집기 · 손잡이 점 교체

`scene376/request03`에서 기존 집기점 **NW `(340, 287)`**과 새 집기점 **NE `(279, 245)`**는 둘 다 같은 컵의 손잡이 위에 있었습니다. 같은 공용 제어기로 실행한 결과, 왼쪽의 기존 점에서는 집기에 실패했고 오른쪽의 MobileSAM 후보에서는 컵을 들어 **1.40초** 동안 유지했습니다. 도달 자세를 반영한 점수는 **0.478에서 0.745**로 높아졌습니다.

![같은 로봇 제어기로 비교한 집기 동작. 왼쪽은 기존 점에서 실패하고 오른쪽은 새 점에서 컵을 들어 올립니다.](results/final/visuals/robot_lift_before_after.gif)

## 평가 결과

모든 모델을 같은 공용 제어기와 고정 VAL 546건으로 비교했습니다.

| 모델 | 집기 성공 | 성공률 |
| --- | ---: | ---: |
| 제공 SW 단일 시점 baseline | 281 / 546 | 51.47% |
| 4시점 BEV baseline | 347 / 546 | 63.55% |
| CupGraph + 초기 GraspCritic | 525 / 546 | 96.15% |
| **CupGraph Final** | **530 / 546** | **97.07%** |

최종 단계는 컵 선택을 고정한 채 후보 확장과 도달 자세 기반 순위를 함께 적용했습니다. 이전에 성공한 요청은 모두 성공했고, 추가로 성공한 5건은 같은 물리 배치에 속합니다. 이 방법은 원형에 가까운 직립 컵과 보정된 깊이 관측을 가정합니다. 모델은 빈 작업대에서 도달 자세를 추정하고, 실제 컵과의 접촉과 마찰은 공용 시뮬레이터의 집기 평가에 반영됩니다. [요청별 비교 결과](results/final/comparison.json) · [학습 요약](results/final/training_summary.json)

## 실행

Git LFS로 Final에 필요한 가중치를 받은 뒤 [improved.ipynb](improved.ipynb)를 엽니다.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --branch final --single-branch https://github.com/apaulox/3DCupGrasp.git
cd 3DCupGrasp
git lfs pull --include="weights/baseline.pth,weights/cupgraph_clip_top_graspcritic.pth,weights/cupgraph_clip_vit_b32.pt,weights/mobile_sam.pt,weights/reach_ranker.pth"
python -m pip install -r requirements.txt
```

강의 제공 `dataset`, `common`, `robot`, `robot_world`를 준비하면 노트북의 예시 요청을 실행할 수 있습니다. 전체 VAL을 평가하려면 `RUN_PREDICTION_EVALUATION`과 `RUN_ROBOT_EVALUATION`을 켭니다. [제출 설정](submission.json) · [모델 및 가중치 명세](MODEL_MANIFEST.json)
