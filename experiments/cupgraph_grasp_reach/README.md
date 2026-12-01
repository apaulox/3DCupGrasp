# CupGraph 도달 자세 기반 집기 순위

ConvNeXt와 CLIP으로 컵을 고르고 HandleNet이 집기 후보를 만듭니다. 기존 1위의 실행 위험도가 높으면 같은 손잡이의 1~3픽셀 이웃, 기존 GraspCritic 상위 후보, MobileSAM+Depth에서 추가한 후보를 평가합니다.

공용 팔 설정과 TRAIN 로봇 베이스의 중앙값으로 빈 작업대에서 Panda의 접근과 닫기 동작을 재현합니다. 예측된 실제 손끝 위치와 회전을 기준으로 다른 물체의 간섭, 양쪽 손가락 주변의 관측 손잡이 표면, 관절 범위 초과량을 계산합니다. 점수의 학습 목표는 TRAIN 시뮬레이션에서 컵을 안정적으로 들어 올렸는지입니다. 최종 좌표는 관측 픽셀과 그 Depth를 3D로 변환한 점 하나입니다.

WSL 프로젝트 루트에서 다음 순서로 실행합니다.

    .venv/bin/python experiments/cupgraph_grasp_reach/collect.py
    .venv/bin/python experiments/cupgraph_grasp_reach/train.py --run RUN
    .venv/bin/python experiments/cupgraph_grasp_reach/evaluate.py --run RUN

RUN은 첫 단계가 출력한 경로입니다. 비교 기준은 기존 CLIP + GraspCritic의 525/546건이며, 기존 성공을 전부 지키면서 신규 성공이 생겼는지를 확인합니다.
