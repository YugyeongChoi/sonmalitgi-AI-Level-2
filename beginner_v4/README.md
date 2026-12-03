# 초급 숫자 모델과 수형 피드백 연결

원본: [초급 저장소 8d7b9f3](https://github.com/sonmal-itgi/sonmalitgi-AI-Level-1/commit/8d7b9f3f5dcba40febabec219db448e3bda32da4).
숫자 1~12 모델 v9와 자세 피드백 v4를 고정해 사용한다. 원본 체크포인트와 파일 해시는 SOURCE.json에 기록했다.

## 운영 기준

- 경로: `/ws/v1/beginner/evaluate`, 기존 8fps WebSocket 흐름에 연결.
- 초급 숫자에서만 실제 카메라 프레임을 Worker의 OffscreenCanvas에서 수평 반전한 뒤 MediaPipe를 실행한다. CSS 반전만으로 입력을 대체하지 않는다. Tasks는 입력 반전 시 handedness도 뒤집히므로 초급 프런트에서 Left/Right 슬롯을 맞바꿔 실제 손의 좌우와 학습용 Solutions 기준에 맞춘다. 반전 영상의 xyz 좌표와 21점 순서는 유지한다.
- 좌표 스키마 `mediapipe-hands-mirror-v1`: 양손 21점 xyz, 좌128차원(좌63+우63+존재마스크2). 오른손을 사용한다.
- 최근 최대 48프레임, 유효 8프레임부터 2수신프레임마다 판정. 오른손 검출 비율 80% 이상이고 현재 오른손이 보여야 인식한다. 원본의 48/8 창 생성→64시점 보간→정규화를 그대로 사용한다.
- 숫자 모델 출력 1~10은 기존 FS0801~FS0810에 대응한다. 11/12는 내부 AI ID NUM0011/NUM0012를 사용하며, 미확인 원본 콘텐츠 ID를 생성하지 않는다.
- 목표 숫자 점수 .9 이상 3회 연속 판정으로 학습 통과. 통계적으로 보정된 정확도나 독립된 동작 3회를 의미하지 않는다. 인원 수 표현(유닛2)은 지원하지 않는다.
- 교정은 예측 단어 대신 목표 숫자의 기준을 사용해 최근 8프레임을 분석한다. 원본 v4의 손가락 각도·숫자10 엄지/검지 거리 기준을 그대로 사용한다. `within_reference`는 확인한 특징에서 교정 사항을 찾지 못했다는 뜻이다. 전체 자세의 완전한 정답 판정은 아니다. 교정 결과는 인식 통과와 별도로 표시한다.
- 손 미검출·500ms 초과 촬영 공백·평가 종료·표현 변경 시 이전 구간을 초기화한다.

## 실행 형식 변환과 검증

기존 중급·고급 PyTorch 서버에서 함께 실행하도록 Keras 가중치를 재학습 없이 변환했다. 두 LSTM(128,64), BN의 running mean/variance와 epsilon .001, Dense12 softmax를 유지한다. 평가 모드에서는 원본과 동일하게 dropout을 끈다.

`python scripts/export_beginner_weights.py /path/to/models/v9_medium_mirror` (TensorFlow2.21/Keras3.15.1 필요)로 변환 및 합성 비교 입력을 생성할 수 있다. 생성한 parity.npz의 expected와 NumberNetwork(x)를 비교한다. 운영은 numpy와 기존 torch만 필요하다.

2026-12-03: 고정 난수 입력 6개에서 원본 TensorFlow와 변환 실행의 argmax가 전부 같고 최대 확률 오차는 2.384185791015625e-7이었다. 실제 사용자 인식 정확도 측정은 아니다. 실제 체크포인트 추론·v4교정·손 미검출·지원 범위·WebSocket mirror 강제를 테스트했다. 중급 누적2회/20초 및 고급 경로의 기존 테스트도 유지했다.

2026-12-03 좌우 보정: 초급에서 오른손을 들었을 때 Tasks의 Left 레이블이 왼손 슬롯으로 전달되던 문제를 수정했다. mirror 좌표는 유지하고 손 슬롯만 보정한다. 중급 pose 매핑 및 고급 원본 입력은 변경하지 않는다.
