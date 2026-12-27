# Round and Round We Go! What makes Rotary Positional Encodings useful? (arXiv:2410.06205) 분석 노트

Barbero, Vitvitskyi, Perivolaropoulos, Pascanu, Veličković(ICLR 2025 포스터)를 검증 모드로 분석한 노트입니다. 공식 코드가 없어(부록 D의 jax 코드 조각뿐) 논문의 식과 표 2-5를 다시 계산했습니다. 작은 무작위 텐서(차원 <= 256, 길이 <= 8192, float64, CPU, 시드 고정)의 결정적 검산만 했고 **모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드, 설치는 하지 않았습니다.** 논문 그림 1-3은 CC BY 4.0(arXiv abs 기준)이라 출처를 밝혀 넣었고 나머지 그림은 직접 그린 것입니다. 원문 PDF는 넣지 않았습니다. 원문은 arxiv.org/abs/2410.06205 에서 받을 수 있습니다.

## 검증 결과 (요약)

- 식 (2), (3), 명제 3.1, 3.2, 5.2, 정리 5.3은 맞습니다(오차 <= 3e-14). 명제 3.2는 평균 0뿐 아니라 점수의 제곱 평균이 모든 거리에서 d로 정확히 일정합니다. 그림 2a의 감쇠는 d = 256에서 r = 1000-8192의 RMS 0.080으로 무작위 위상의 기대값 0.088 수준에 닿는 위상 흩어짐입니다.
- 정리 5.3의 "견고함"은 단일 주파수(논문의 d = 2 증명)에서는 N = 8192, alpha >= 0.99에 필요한 에너지가 1e7-1e11입니다. 가장 빠른 8-32개 주파수에 배분하면 34-42입니다.
- 정리 6.1이 깨지는 길이 N >= 2 pi / g는 Gemma 약 5.8만, theta = 500k Llama 3 약 256만 토큰입니다. 부록 E.1 채널은 약 11,270토큰에서 BOS 기여가 음수가 됩니다.
- 표 2의 0.75-RoPE 개선은 Wiki -0.48%, FlanV2 -0.011%이고 모든 칸이 단일 실행입니다. 변형 사이 흩어짐(약 1.7-1.9 밀리nat)을 대용 잡음으로 쓰면 z = 1.78, 0.04입니다. `partial` baseline은 정의가 없습니다.
- 부록 C의 500,000^(-40/64) = 0.0001은 실제 2.74e-4로 2.7배 틀립니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 표, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(일부 본문, 일부 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 식 검산과 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 논문 내부 불일치 D1-D8 |
| `analysis/rope_checks.py`, `rope_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/plot_figs.py`, `report/crop_figures.py` | 그래프, 논문 그림 자르기 |
| `report/figures/` | 그림 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/rope_checks.py && python3 -I analysis/plot_figs.py
```

검산은 CPU에서 1초이고 메모리는 약 13 MB입니다(numpy, matplotlib 필요). `report/crop_figures.py`는 원문 PDF(paper/paper.pdf)가 있어야 돕니다(pymupdf, Pillow).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 이 폴더의 분석과 스크립트는 논문의 식과 표 수치를 다시 계산한 것입니다.
