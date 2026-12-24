# MolmoMotion (arXiv:2606.18558, NeurIPS 2026 스포트라이트) 분석 노트

Zhang, Zheng, Yang 외(Ai2)의 "언어 조건 3D 점 궤적 예측"을 논문 표, 공식 코드(`allenai/molmo-motion`, 커밋 `ab7c5f4`), 공개 주석으로 다시 확인했습니다. 모델 추론, 가중치·영상 다운로드, 코드 실행, 설치, API 호출은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2606.18558`, 코드는 `https://github.com/allenai/molmo-motion`에서 받을 수 있습니다.

## 요약

- 표 1은 9칸 중 8칸에서 맞고(진 칸은 객체 메시를 입력으로 받는 방법 대비 HOT3D FDE), WorldTrack의 Static 대비 ADE 우위는 14%뿐입니다. 구간·시드가 없습니다.
- 공개 DAVIS 트랙 90개로 Static 행을 4% 안에서 재현했고, 상위 5개 시퀀스가 오차의 35%이며 시퀀스 단위 95% 구간이 [1.49, 3.25] m입니다.
- 언어를 지우면 ADE가 45-54% 나빠지지만 언어 없는 모델은 WorldTrack에서 Static보다 나쁘고(0.215 대 0.167), 벤치마크 캡션은 실제 움직임을 본 뒤 쓰였습니다(HOT3D 캡션의 81%가 방향·도착 구문).
- 논문과 공개 자료의 불일치: HOT3D 497 대 2,475클립, 최선 5개 대 AR 탐욕 1회, 15 fps 대 코퍼스별 10/15/30 fps, 필터·평활 식 (2) 대 코드, 지연 150배 대 135배.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 주장 검증 C1-C12, 논문과 코드·자료의 차이 D1-D17 |
| `analysis/recompute.py`, `davis_baselines.py`, `caption_audit.py`, `clip_stats.py`, `plot_figures.py` | 재계산, 그래프 |
| `analysis/*_results.json` | 결과(집계값만, 캡션·트랙 원문 없음) |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# numpy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git clone --depth 1 https://github.com/allenai/molmo-motion.git repo       # 커밋 ab7c5f4
# data/davis/ 에 allenai/PointMotionBench의 davis/tracks/*_3d.npz, *_filter_meta.npz (90개씩, 합계 54 MB)
# data/m1m/   에 allenai/molmo-motion-1m의 <코퍼스>/annotations/<코퍼스>_clips.json (6개, 82 MB)
python3 -I analysis/davis_baselines.py   # 먼저 실행
python3 -I analysis/recompute.py
python3 -I analysis/caption_audit.py repo
python3 -I analysis/clip_stats.py
python3 -I analysis/plot_figures.py
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(arXiv 라이선스가 비독점 배포이고 그림 대부분이 영상 프레임 위의 시각화입니다). 공식 코드(Apache-2.0)와 데이터셋(하위 코퍼스별 약관)은 옮기지 않았고 결과 JSON은 우리가 계산한 집계입니다.
