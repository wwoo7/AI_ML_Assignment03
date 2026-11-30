# Assignment 03 — 3D Motion Data Post-Processing

야구 투구 영상(측면, 30fps, 8.5초)에서 추출한 BlazePose 3D 관절 데이터를 후처리함.

## 실행 순서

```bash
conda env create -f environment.yml && conda activate ai_ml_final

# 1) 추출: data/raw_videos/baseball_pitch_01.mp4 → data/raw_keypoints/baseball_pitch_01.npz
python scripts/p1_extract_local_video.py

# 2) 후처리: 제공 높이 보정 + 개선(A~E), 지표 계산 → data/processed/
python scripts/p1_2_post_processing.py

# 3) 비교 그림·영상 → data/figures/
python scripts/p1_3_compare_visualization.py baseball_pitch_01

# (선택) Viser로 제공 코드(왼쪽) vs 개선(오른쪽) 동시 재생 → http://localhost:4242
python scripts/p1_2_post_processing.py --vis baseball_pitch_01
```

## 수정·추가한 파일

| 파일 | 내용 |
|---|---|
| `scripts/p1_extract_local_video.py` | [추가] 유튜브 URL 대신 `data/raw_videos/`의 로컬 영상(화면 녹화)을 입력받음. 추출 함수는 제공 p1 코드 그대로 사용 |
| `scripts/p1_2_post_processing.py` | [수정] 제공 함수 유지 + 후처리 A~E 추가, 지표(`_metrics.json`) 저장, `--vis` 옵션 |
| `scripts/p1_3_compare_visualization.py` | [추가] 보고서용 그래프, 스켈레톤 비교, 비교 영상 생성 |

## 후처리 A~E (`enhance()`에서 순서대로 실행)

- **A. 누락 프레임 보간**: 전체 프레임 축을 유지하고 빈 프레임은 선형 보간함 (제공 코드는 건너뜀)
- **B. 좌우 다리 복원**: 직전 프레임과 비교해 좌우가 바뀐 프레임의 다리 라벨을 되돌림
- **C. 튐 제거 + 스무딩**: 이동 중앙값 기반 이상치 제거 후 Savitzky–Golay 필터 적용 (팔은 약하게)
- **D. 뼈 길이 고정**: 팔다리 뼈 길이를 시퀀스 중앙값(좌우 평균)으로 고정함
- **E. 안정적 바닥 정렬**: 발끝+뒤꿈치 기준, 바닥 높이를 시간축으로 스무딩함 (clamp 대신 관통 시에만 보정)

## 결과 (원본 → 제공 코드 → 개선)

| 지표 | 원본 | 제공 코드 | 개선 |
|---|---|---|---|
| 다리 튐 프레임 (>10 m/s) | 10 | 11 | 0 |
| 좌우 뒤바뀜 프레임 | 18 | 18 | 0 |
| 정지 구간 떨림 (m/s²) | 4.53 | 4.83 | 2.08 |
| 뼈 길이 변동계수 | 15.8% | 15.8% | 0% |
| 골반 수직 최대 속도 (m/s) | — | 5.74 | 0.86 |

## 참고

- MediaPipe 0.10.21 기준. `model_complexity=2`는 실행 시 heavy 모델을 내려받으므로 인터넷 연결이 필요함
- 원본 영상은 저작권 문제로 저장소에 포함하지 않음 (`.gitignore`). 영상 출처: YouTube `jOrC3tmuknE`, 화면 녹화 후 6.0~14.5초 구간 사용
  `ffmpeg -ss 6.0 -to 14.5 -i 녹화.mp4 -an data/raw_videos/baseball_pitch_01.mp4`
