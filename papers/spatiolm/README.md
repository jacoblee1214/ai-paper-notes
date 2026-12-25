# SpatioLM (arXiv:2608.01899, ICML 2026 구두) 분석 노트

Jing Wu, Jianhua Wu 외의 주장 "프리즈한 VLM에 영 초기화 투영으로 끼운 측면 모듈(Spatio-Vision Module)과 Depth Anything V3 교사 증류로, 추론 때 3D 입력 없이 공간 지각·이해를 올리면서 일반 능력은 유지한다"를 논문 v1에 인쇄된 표로 다시 확인하고 공식 코드(`xiaomi-research/spatio-lm`, Apache-2.0, 커밋 9cdbee0)를 정적으로 대조했습니다. 모델 추론, 학습, 시뮬레이션, API 호출, 설치는 하지 않았고 모델 가중치와 이미지 데이터는 받지 않았습니다. 논문은 `https://arxiv.org/abs/2608.01899`에서 받을 수 있습니다.

## 요약

- 일반 능력 유지는 동등성으로 입증되지 않았습니다. 표 14의 6열 평균 −3~−4%는 VideoMMMU 한 열의 +20점이 가린 값이고(InternVL 변형의 5열 평균은 −12%), 동등성 검정(TOST)이 논문 스스로의 한계(약 2점)를 통과하지 못합니다. InternVL 변형의 MVBench −12.7, VideoMME −7.5는 표본 오차 밖입니다. 비교 기준선은 다른 기반의 Spatial-MLLM이고 모듈을 끈 점수가 없습니다.
- VSI-Bench +2.8(SenseNovaSI 기반)은 z 2.7이나 과제 단위로는 Holm 보정 뒤 유의하지 않고 경로 계획은 −0.6입니다. 깊이 벤치마크 평균 증가(+31)의 약 78%는 주행 한 데이터셋(Waymo, KITTI)에서 오며 InternVL 변형은 이 도메인을 따라가지 못합니다. DA-2K +12.0(z 9.2)이 가장 깨끗합니다.
- SV 모듈만 더한 절제 행은 +0.4이고 이득은 증류 감독에서 옵니다. LoRA 비교의 "비슷한 파라미터 예산"은 SV 약 341M 대 LoRA 약 40M(8.5배)입니다. LIBERO 연속 행동은 +1.0(z 1.6)으로 구분되지 않습니다.
- 공식 코드의 Frame Attention 마스크 블록 크기에 프레임당 토큰 수가 아니라 프레임 수가 들어가고, ViT 층은 논문 16·설정 18이며, 블록은 LLM 디코더 층 두 개로 논문의 "50M"과 다릅니다(정적 확인, 실행하지 않음).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험과 근거 위치, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 재계산, 일반 능력 동등성, 표본 오차, 파라미터·연산 산술, 도메인 분해 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1–D12, 주장 검증 C1–C10 |
| `analysis/recompute.py`, `recompute_results.json` | 인쇄된 표 재계산, TOST와 표준오차, 파라미터 산술 |
| `analysis/mask_check.py`, `mask_check_results.json` | Frame Attention 마스크 호출의 정적 대조(numpy) |
| `analysis/plot_figures.py` | 그림 3장 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# matplotlib, numpy, scipy 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 1초 미만, 인쇄값만 사용
python3 -I analysis/mask_check.py     # 프레임 어텐션 마스크 대조
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 세 장을 씀
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. 벤치마크 문항 수는 공개 벤치마크 크기를 가정했고, 두 모델의 문항별 정오 상관(ρ)은 0, 0.5, 0.8을 모두 보입니다.

## 출처와 라이선스

논문의 arXiv 라이선스는 CC BY-NC-SA 4.0(CC BY가 아님)이라 논문 그림은 넣지 않았습니다. 그림 3장과 결과 JSON은 인쇄값에서 우리가 계산한 것입니다. 공식 코드와 원문 PDF는 넣지 않았습니다.
