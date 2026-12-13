# 제9회 국민대학교 자율주행 경진대회

> 1/10 스케일 자율주행 차량의 인지·판단·제어 파이프라인을 구축하고, 실제 경기 환경에서 발생한 지연과 오인식, 제어 불안정 문제를 해결한 프로젝트입니다.

![ROS2](https://img.shields.io/badge/ROS2-Humble-22314E?logo=ros)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Object_Detection-111F68)
![Platform](https://img.shields.io/badge/Platform-NVIDIA_Jetson-76B900?logo=nvidia&logoColor=white)

## 실행할 수 있는 제어 코드

| 파일 | 확인할 내용 |
|---|---|
| [라바콘 주행](control/cone_core.py) | LiDAR 점 군집화, 통로 선택, 한쪽 경계 복구, 목표점 조향 |
| [차선 제어](control/stanley.py) | Stanley 조향 계산, 속도별 게인, 헤딩 가중치, 변화량 제한 |
| [오프라인 예제](demo.py)와 [테스트](test_control.py) | 합성 센서 입력으로 좌우 조향과 근거리 정지 검증 |

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

[원본과 공개본의 차이 및 실행 방법](docs/run.md)

## 프로젝트 요약

| 항목 | 내용 |
| --- | --- |
| 대회 | 제9회 국민대학교 자율주행 경진대회 |
| 기간 | 2026.04.27 - 2026.08.25 |
| 주제 | 1/10 스케일 차량의 자율주행 미션 수행 |
| 담당 | 라바콘 구간 주행, 카메라 인식, 지연 개선, 속도·조향 제어 및 오실레이션 억제 |
| 결과 | 전체 주행 7위, 무수상 |
| 운영 | 국민대학교 SW중심대학사업단·소프트웨어융합대학 / 자이트론 |

이 저장소는 결과 순위보다 **실제 차량에서 문제를 발견하고 원인을 좁혀 해결한 과정**을 중심으로 기록했습니다.

## 대회 과제

예선은 ROS2 Humble 기반 시뮬레이터에서 다음 미션을 수행하는 자율주행 소프트웨어 구현과 SLAM 기반 자율주차 개발계획서 작성으로 구성되었습니다.

- 신호등 인식 후 출발
- 라바콘 사이 주행
- 차선 인식 및 아스팔트 구간 주행
- 보행자 회피
- 저속 차량 인식 및 추월
- 조건부 좌회전과 지름길 통과
- 어린이보호구역 속도 제어

본선에서는 시뮬레이터에서 검증한 로직을 실제 1/10 스케일 차량 환경에 맞게 통합하고 튜닝했습니다.

## 나의 역할

### 예선

출발 지점부터 라바콘 구간까지 안정적으로 진입하고 통과하는 주행 로직을 담당했습니다. 2D LiDAR 포인트를 군집화해 좌우 라바콘을 구분하고, 통로 안의 목표점 방향각에 따라 조향 명령을 계산했습니다. 예선 제출본의 계산 과정과 본선에서 맡은 일은 [개인 기여와 검증 기록](docs/contribution.md)에 정리했습니다.

### 본선

본선에서는 특정 기능 하나보다 전체 주행 안정화에 집중했습니다.

- 카메라 기반 차선·신호등·장애물 인식 파이프라인 수정
- YOLO와 OpenCV 처리로 발생하는 지연 분석 및 입력 주기 조정
- 직선·곡선 구간별 주행 속도 제어
- Stanley 제어기의 횡방향 오차·헤딩 오차 게인 튜닝
- 차선 인식 결과 충돌로 발생한 조향 오실레이션 억제
- LiDAR 성능 한계를 보완하기 위한 YOLO bounding box 기반 장애물 회피
- 센서 데이터와 제어 명령의 freshness 검사 및 미션 전환 안정화

## 시스템 구성

```mermaid
flowchart LR
    CAM[Camera] --> ROUTER[Frame Router]
    ROUTER --> YOLO[YOLO Detection]
    ROUTER --> CV[OpenCV Lane Detection]
    YOLO --> LANE[Lane / Scene State]
    CV --> LANE
    LANE --> STANLEY[Stanley Controller]

    LIDAR[2D LiDAR] --> CLUSTER[Cone Clustering]
    CLUSTER --> PATH[Cone Center Path]
    PATH --> PP[목표점 방향각 제어]

    YOLO --> OBS[Obstacle Decision]
    YOLO --> SIGNAL[Traffic-light Decision]
    STANLEY --> MANAGER[Mission Manager]
    PP --> MANAGER
    OBS --> MANAGER
    SIGNAL --> MANAGER
    MANAGER --> MOTOR[Motor Command]
    MOTOR --> UART[UART / Motor Controller]
```

자세한 구조와 제어 전략은 [시스템 설계](docs/system-design.md)에 정리했습니다.

## 핵심 문제 해결

### 1. Nano PC에서 NVIDIA Jetson으로 플랫폼 변경

대회 준비 도중 연산 장치가 바뀌면서 카메라 처리 지연, 드라이버 및 모터 제어 호환성 문제가 한꺼번에 발생했습니다. 처음에는 Jetson 버전과 모터의 호환 문제로 모터가 손상되었을 가능성도 검토했으나, 하드웨어·통신·소프트웨어 계층을 분리해 점검한 결과 노후 모터와 배선 합선이 핵심 원인이었습니다.

모터와 배선을 교체하고 UART 기반 연결을 적용해 제어 통신의 안정성을 보완했습니다. 이 과정에서 하드웨어 문제를 소프트웨어 문제로 단정하지 않고 전원, 배선, 통신, 명령 순서로 범위를 좁혀 확인하는 방법을 배웠습니다.

### 2. LiDAR 기반 장애물 회피의 한계

초기에는 2D LiDAR로 장애물을 인식하고 회피 경로를 생성했지만, 경기 환경에서 원하는 수준의 일관된 성능을 얻지 못했습니다. 이후 YOLO가 검출한 차량 bounding box의 크기와 위치를 이용해 상대적인 접근 정도와 회피 방향을 판단하도록 전환했습니다.

정밀 거리 측정을 완전히 대체한 방식은 아니지만, 제한된 센서와 시간 안에서 실제 경기 완주 가능성을 높이기 위한 현실적인 선택이었습니다.

### 3. 차선 제어 오실레이션

OpenCV와 YOLO의 차선 인식 결과가 동시에 제어 입력에 반영되면서 목표점이 프레임마다 달라졌고, 큰 좌우 오실레이션이 발생했습니다. 경기 직전에는 상대적으로 정확도가 낮았던 OpenCV 입력의 개입 조건을 제한하고 YOLO 기반 결과를 우선해 제어 입력의 일관성을 확보했습니다.

이후에는 인식 결과의 정확도뿐 아니라 타임스탬프, 입력 주기, 최신성, 소스 우선순위가 폐루프 제어 안정성에 직접 영향을 준다는 점을 확인했습니다.

### 4. 방송 카메라 표시등을 신호등으로 오인식

실제 경기의 S자 구간에서 차량이 갑자기 정지했습니다. 동일한 위치에서 반복해 멈췄고, 주행 명령을 다시 전달했을 때 출발한 상황을 바탕으로 영상을 사후 분석했습니다. 가장 유력한 원인은 경기장 방송 카메라의 빨간 표시등을 YOLO가 정지 신호로 오인한 것이었습니다.

신호등 클래스의 confidence threshold와 판단 조건을 조정했습니다. 또한 센서·인식 노드를 하나씩 독립 검증한 뒤 통합해야 하며, confidence가 높다는 사실만으로 올바른 인식이라고 판단할 수 없다는 교훈을 얻었습니다.

더 자세한 진단 과정은 [트러블슈팅 기록](docs/troubleshooting.md)에서 확인할 수 있습니다.

## 기술 스택

- **Middleware:** ROS2 Humble
- **Language:** Python
- **Perception:** OpenCV, YOLO, Camera, 2D LiDAR
- **Control:** Stanley Controller, 목표점 방향각 제어, 속도 스케줄링
- **Platform:** Ubuntu 22.04, NVIDIA Jetson, UART
- **Validation:** ROS topic 기반 모듈 테스트, 센서별 독립 검증, 반복 주행 튜닝

## 결과와 회고

최종 경기 결과는 전체 주행 7위로 수상에는 도달하지 못했습니다. 그러나 플랫폼 교체, 모터 고장, 인식 지연, 센서 한계와 오인식이 겹친 상황에서도 차량을 실제 경기에서 주행시켰다는 점이 가장 큰 성과였습니다.

친한 동기들로 구성된 팀이었기 때문에 역할 분배나 참여 태도에 관한 문제를 직접적으로 피드백하기 어려웠고, 감정적인 충돌로 이어질 위험도 있었습니다. 이후 사람을 비판하기보다 관찰한 문제와 개선안을 함께 제시하는 방식으로 대화를 바꾸었습니다. 팀원들의 고충을 듣고 의견을 연결하는 역할을 맡으며, 기술 통합만큼 협업 방식의 조율도 중요하다는 것을 배웠습니다.

자세한 내용은 [프로젝트 회고](docs/retrospective.md)에 정리했습니다.

## 대회 일정

| 단계 | 일정 |
| --- | --- |
| 참가 접수 | 2026.04.27 - 2026.05.22 |
| 예선 설명회 | 2026.05.23 |
| 예선 제출 마감 | 2026.06.26 (연장 마감) |
| 본선 진출팀 발표 | 2026.07.03 |
| 본선 설명회 | 2026.07.04 |
| 연습 주행 | 2026.07.06 - 2026.08.21 |
| 본선 대회 | 2026.08.25 |

## 저장소 구성

```text
.
├── README.md
├── NOTICE.md
├── control/
├── demo.py
├── requirements.txt
├── test_control.py
└── docs
    ├── contribution.md
    ├── competition.md
    ├── run.md
    ├── retrospective.md
    ├── system-design.md
    └── troubleshooting.md
```

## 공개 범위

팀 프로젝트에서 제가 맡은 기능을 중심으로 정리한 코드입니다. 구현 과정에서 GPT를 활용했습니다. 제출본과 본선 작업본에서 제어 계산을 분리하고, 포트폴리오 정리 과정에서 오프라인 예제와 테스트를 추가했습니다. 팀 전체 소스와 원본 영상, 모델 가중치는 포함하지 않습니다.
