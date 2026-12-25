# Matryoshka Multimodal Models (arXiv:2405.17430, ICLR 2025) 분석 노트

Cai, Yang, Gao, Lee의 주장 "시각 토큰을 평균 풀링으로 겹쳐 모든 스케일의 손실을 평균해 한 번 학습하면 한 가중치로 추론 때 토큰 수를 고를 수 있고 같은 토큰 수의 단독 학습 모델보다 낫거나 같다"를 논문 v2에 인쇄된 표와 공식 코드(`https://github.com/mu-cai/matryoshka-mm`)로 다시 확인했습니다. 모델 추론, 학습, 시뮬레이션, API 호출, 설치는 하지 않았고 모델 가중치와 이미지 데이터는 받지 않았습니다(체크포인트의 `config.json`, `trainer_state.json`만 읽음). 논문은 `https://arxiv.org/abs/2405.17430`에서 받을 수 있습니다.

## 요약

- 토큰 수별 곡선의 비단조(M3 5/32, 독립 학습 SS 7/32, 영상 6/24)는 모두 독립 이항 상한 z < 1.96이고 SS에도 같은 정도로 있어 평탄 구간의 잡음입니다. 자연 이미지·객관식은 144–576에서 평탄하고 문서·OCR·차트는 144 아래에서 급락합니다.
- 같은 토큰 수의 SS와는 40칸 중 37칸이 구별되지 않습니다. 유의한 것은 ChartQA 36·9토큰(+4.8, +4.2)과 반례 DocVQA 576토큰(−2.8)이고 DocVQA는 5칸 모두 M3가 낮습니다. 시드가 없고 SS의 설정이 기재되지 않았습니다.
- 초록의 "약 9토큰이면 충분"은 LLaVA-1.5의 총 9토큰에서 GQA −3.9, POPE −4.0, SEED −5.2점이고 NeXT의 9는 격자당(이미지당 27–45)입니다.
- 오라클은 라벨 기반 합집합이고 서론의 "평균 8.9토큰, 8%p"는 표 2의 어떤 6개 조합으로도 재현되지 않습니다.
- 표 9는 이론값입니다. LLM FLOPs는 20배 줄지만 이론 사전 채우기는 3.3배이고 약 140토큰(V100) 아래에서는 이득이 없으며 비전 인코더 비용은 줄지 않습니다(전체 10.5배). 학습은 스케일마다 전체 순전파 5번이라 SS 5개의 합과 같은 계산량입니다.
- 코드: 풀링은 MLP 연결기 출력에 적용되고, 공개 `CLIPVisionTower.forward`가 `@torch.no_grad()`라 CLIP이 학습되었는지 확인되지 않으며, NeXT 학습과 샘플링 변형 코드는 공개되지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장 C1–C9, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1–D12 |
| `analysis/recompute.py`, `plot_figures.py`, `trainer_state.py`, `*_results.json` | 재계산, 그래프, 체크포인트 설정 대조, 결과 |
| `report/figures/` | 우리가 그린 그래프 3장과 논문 그림 2(차트), 5(도식) |

## 재실행

```bash
# matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 0.1초, 인쇄값만 사용
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 세 장을 씀
# trainer_state.py 는 data/ 에 체크포인트의 config.json, trainer_state.json 이 있어야 하며 받는 명령은 파일 머리말에 있습니다
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. 문항 수의 근거는 `analysis/03_analysis.md` 서두의 표에 있습니다.

## 출처와 라이선스

논문 그림 2(차트)와 그림 5(도식)는 저자(Cai et al., arXiv:2405.17430)의 것이고 arXiv 라이선스 CC BY 4.0으로 옮겼습니다. 사진이나 모델 출력 문장이 든 그림은 넣지 않았습니다. 그림 3장과 결과 JSON은 인쇄값에서 우리가 계산한 것입니다. 공식 코드(Apache-2.0)와 원문 PDF는 넣지 않았습니다.
