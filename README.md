# CupGraph Final · 도달 자세 기반 컵 집기

**고정 VAL 530/546건 성공 (97.07%)**. 이전 제출 모델의 성공 525건을 모두 유지했고, 물리 집기 실패 5건을 성공으로 바꿨습니다. 새로 실패한 요청은 0건입니다.

| 난이도 | 기존 CLIP + GraspCritic | Final | 새 성공 |
|---|---:|---:|---:|
| L1 | 271/280 | 273/280 | 2 |
| L2 | 206/216 | 209/216 | 3 |
| L3 | 48/50 | 48/50 | 0 |
| **전체** | **525/546** | **530/546** | **5** |

개선된 5건은 같은 물리적 배치의 요청이고, 모두 SAM이 추가한 손잡이 픽셀을 써서 컵을 1.4초 유지했습니다. 전체에서 집기점이 바뀐 요청은 46건이며, 그중 24건은 SAM 후보가 최종 선택됐습니다. [요청별 비교 결과](results/final/comparison.json) · [학습 요약](results/final/training_summary.json)

[최종 프로젝트 보고서 (PDF)](reports/HyunwooChung-3DCupGrasp.pdf)

## 시각화

### 로봇 팔로 들어 올리기

같은 공용 제어기로 scene376/request03을 두 번 재실행했습니다. 왼쪽은 이전 집기점으로 접근한 결과이고, 오른쪽은 Final이 고른 SAM 후보로 컵을 들어 올리는 장면입니다. 청록색 윤곽은 목표 컵입니다. [마지막 프레임](results/final/visuals/robot_lift_final_frame.png)

![이전 실패와 Final 성공의 로봇 동작 비교](results/final/visuals/robot_lift_before_after.gif)

### RANSAC 중심·반지름과 네 시점의 컵 연결

같은 색과 C-ID는 동일한 세계 좌표상의 컵을 가리킵니다. 오른쪽 XY 그림은 카메라들의 깊이 점, 원 피팅에 사용된 점, 추정 중심과 반지름을 표시합니다. C-ID는 이 장면에서 계산된 검출 번호입니다.

![카메라 네 시점의 컵 대응과 세계 좌표 원 피팅](results/final/visuals/ransac_four_view_correspondence.png)

### 유효 Depth가 있는 손잡이 픽셀

왼쪽은 각 카메라의 손잡이 검색 영역, 가운데는 HandleNet과 유효 Depth·기하 조건을 통과한 픽셀입니다. 오른쪽은 해당 픽셀의 카메라 광축 방향 깊이를 mm로 보여줍니다. 빨간 십자는 이전 점, 초록 십자는 Final의 점입니다.

![네 시점에서 깊이가 유효한 손잡이 표면](results/final/visuals/valid_handle_depth.png)

### SAM 후보가 선택된 장면의 전후 사진

청록색 영역은 MobileSAM이 만든 손잡이 마스크에서 유효 Depth와 작업공간 조건을 적용한 부분입니다. 24건 각각에 이전·최종 픽셀, 선택한 카메라, 로봇 성공 여부와 유지 시간을 기록했습니다. 갤러리는 새로 성공한 5건과 기존 성공을 유지한 19건을 구분합니다. [24건 전체 비교 갤러리](results/final/sam_gallery.md)

![scene376/request03의 SAM 손잡이 마스크와 집기점 변경](results/final/visuals/sam_cases/scene376_request03.png)

## 구동 원리

~~~mermaid
flowchart LR
    A["4시점 RGB-D"] --> B["세계 XY RANSAC · 컵 연결"]
    B --> C["ConvNeXt · 색과 무늬"]
    C --> D["같은 색 후보가 경합하면 CLIP"]
    D --> E["목표 컵 · HandleNet"]
    E --> F["기존 GraspCritic 1위"]
    F --> G["필요할 때 기존 후보, 이웃 픽셀, MobileSAM 추가"]
    G --> H["팔의 도달 자세와 Depth로 집기 순위 계산"]
    H --> I["실측 픽셀을 변환한 3D 집기점 한 개"]
    I --> J["공용 로봇 제어기 · 접근, 닫기, 들어 올리기"]
~~~

1. **컵 검출과 대응**. 보정된 카메라의 깊이 픽셀을 세계 좌표로 변환합니다. XY 평면에서 RANSAC으로 컵 몸통의 중심과 반경을 추정하고, 같은 중심 주변의 점을 각 시점에서 같은 컵으로 연결합니다.
2. **요청 컵 판별**. ConvNeXt가 시점별 RGB 영역에서 색과 무늬를 분류합니다. 같은 색 후보가 경합하면 CLIP이 요청 무늬와 컵 이미지의 유사도를 재평가합니다.
3. **손잡이 후보**. HandleNet의 손잡이 확률과 유효 Depth로 시점당 최대 8개의 초기 후보를 얻습니다. 기존 GraspCritic의 1위를 기준으로 삼습니다. 실행 점수가 0.98 이하이면 기존 상위 6점, 기준점 주변 1~3픽셀의 실측 후보 최대 12점, MobileSAM 손잡이 마스크를 통과한 후보 최대 6점을 함께 검사합니다.
4. **실행 점수**. 공용 어댑터가 만들 목표 높이와 회전을 계산합니다. 빈 작업대의 Panda 팔로 접근과 닫기를 재현해 예상 손끝 자세와 관절 범위 초과량을 얻습니다. 그 자세에서 네 시점의 공개 Depth를 이용해 양쪽 손가락에 들어오는 손잡이 표면과 접근 간섭을 계산합니다. TRAIN의 실제 들어 올리기 결과로 학습한 Extra Trees가 점수를 매깁니다.
5. **선택과 출력**. 대체점의 점수가 0.58 이상이고 기준점보다 0.02 이상 높을 때 그 점을 선택합니다. 카메라, 원본 2D 픽셀, 그 픽셀의 실제 Depth로 계산한 세계 좌표 한 개를 공용 제어기에 전달합니다. 컵의 안정적인 들어 올리기와 유지 결과는 공용 시뮬레이터가 채점합니다.

교체 규칙은 TRAIN 후보 8,154개를 105개 물리 배치 단위로 나눠 정했습니다. VAL은 고정한 규칙의 최종 평가에 사용했습니다. 팔 동작 예측에 쓰는 베이스 위치는 TRAIN 장면의 중앙값입니다. [후보 선택](experiments/cupgraph_grasp_reach/inference.py) · [팔 동작 예측](experiments/cupgraph_grasp_reach/arm_probe.py) · [Depth 특징](experiments/cupgraph_grasp_reach/geometry.py) · [학습](experiments/cupgraph_grasp_reach/train.py)

## 인수인계와 실행

| 파일 | 역할 |
|---|---|
| [improved.ipynb](improved.ipynb) | 현재 Final. cafe.inference 태그 셀에 독립 추론 정의가 있습니다. |
| [submission.json](submission.json) | L1–L3 평가 범위와 기본 체크포인트 경로를 지정합니다. |
| [weights/cupgraph_clip_top_graspcritic.pth](weights/cupgraph_clip_top_graspcritic.pth) | ConvNeXt, HandleNet, 기존 GraspCritic의 가중치입니다. |
| [weights/reach_ranker.pth](weights/reach_ranker.pth) | 도달 자세 기반 집기 점수와 교체 규칙입니다. |
| [weights/mobile_sam.pt](weights/mobile_sam.pt) | 손잡이 후보를 확장하는 MobileSAM 가중치입니다. |
| [weights/cupgraph_clip_vit_b32.pt](weights/cupgraph_clip_vit_b32.pt)와 [정책](weights/cupgraph_clip_top_policy.json) | CLIP의 무늬 재평가에 사용합니다. |
| [MODEL_MANIFEST.json](MODEL_MANIFEST.json) | 현재 모델의 파일 해시와 평가 기록을 확인합니다. |
| [시각화 생성 코드](experiments/cupgraph_grasp_reach/render_visuals.py) | 원본 WSL 프로젝트의 고정 VAL 기록과 공개 RGB-D에서 그림과 GIF를 재생성합니다. |

Git LFS를 설치한 뒤 Final 브랜치와 현재 모델에 필요한 가중치를 받습니다.

~~~bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --branch codex/cupgraph-final https://github.com/apaulox/cup-model.git
cd cup-model
git lfs pull --include="weights/baseline.pth,weights/cupgraph_clip_top_graspcritic.pth,weights/cupgraph_clip_vit_b32.pt,weights/mobile_sam.pt,weights/reach_ranker.pth"
python -m pip install -r requirements.txt
~~~

강의에서 제공한 dataset, common, robot, robot_world를 실행 환경에 준비합니다. Jupyter에서 improved.ipynb의 설정과 독립 추론, 예시 요청 순으로 실행하면 scene376/request03의 집기점과 점수를 확인할 수 있습니다. 전체 VAL을 실행하려면 RUN_PREDICTION_EVALUATION과 RUN_ROBOT_EVALUATION을 둘 다 켭니다. 별도 실험 소스의 학습과 시각화 재생성은 원래 WSL 프로젝트의 저장된 TRAIN·VAL 실행 기록을 사용합니다.

이전 버전은 각 브랜치에서 확인할 수 있습니다. [V1](https://github.com/apaulox/cup-model/tree/codex/cupgraph-v1) · [V2](https://github.com/apaulox/cup-model/tree/codex/cupgraph-v2)
