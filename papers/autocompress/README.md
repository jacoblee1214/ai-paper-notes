# AutoCompress: Automated Hardware-Guided Model Compression (arXiv:2611.08290, 학회 표기 없음) 분석 노트

*AutoCompress*(Liang 외, NVIDIA)의 표 3과 본문 수치를 옮겨 적어 산술과 통계(표값에서 문항 수 역산, 이항 표준오차, 상관 가정, Holm)를 점검하고, 비교 기준선(Minitron++)이 공개 Minitron 도구와 어떻게 다른지와 탐색 토큰의 계산량 회계를 다시 하고, 탐색 공간 크기·하드웨어 수치·사례 연구 산술을 재계산하고, 사례 연구의 구조(그림 13)를 PDF 벡터 좌표로 읽어 공개 체크포인트의 config와 층별로 대조한 자료입니다. 분석 판은 arXiv v1(2026-11-05)입니다. 모델 실행, 학습, 가중치 다운로드는 하지 않았습니다. 논문 원문 PDF는 넣지 않았고, 논문 그림은 PDF에 회사 저작권 고지가 있어 넣지 않았습니다(arXiv:2611.08290에서 받을 수 있습니다).

## 요약

- **초록의 "Minitron"은 논문이 새로 정의한 Minitron++입니다.** 비용 모델로 균질 후보를 열거하고 모든 층을 유지하는 기준선이며 원 논문 수치도 공개 도구 결과도 아닙니다. 같은 부모·증류·예산이지만 이득의 원인(탐색 공간, 방법, 선별)은 분리되지 않습니다.
- **Avg8 우위는 RTX 5070(+6.57)만 평가 표본 오차 밖입니다.** RTX 5080(+2.35)은 가정에 따라 0을 포함하고 H100(+0.57)은 구분되지 않습니다. 단일 실행입니다.
- **탐색 토큰 2.0-3.3배 절감은 계산량이 아닙니다.** 슈퍼넷은 토큰당 부모 규모이고 학생이 작으면 RTX 5070에서는 역전됩니다.
- **그림 12의 흔한 메모리 식은 실측보다 31-34% 적게 예측합니다**(두 예시, 재계산). 공개 코드가 같은 구성요소 집합입니다.
- **사례 연구(120B -> 74B)는 공개 Bolt-74B-A9B 체크포인트와 층별 80/80 일치**하고 모델 카드는 Star Elastic과 다른 목표로 서술합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 판·자료, 문제, 방법(식 1-4), 설정, 결과, 주장 목록, 한계 |
| `analysis/02_prior_work.md` | 계보, Minitron·Flextron·Star Elastic·AutoCompress 표, 하드웨어 인지 NAS 계열, 자료 표 |
| `analysis/03_analysis.md` | 표 3 재계산, 문항 수 역산, 표본 오차, 기준선 공정성, 탐색 비용 회계, 하드웨어 산술, 사례 연구 대조 |
| `analysis/04_code_verification.md` | 논문 대 공개 구현·체크포인트 D1-D6, 주장 검증 C1-C10 |
| `analysis/recompute.py`, `recompute_results.json` | 표 옮겨 적기와 재계산(표준 라이브러리) |
| `analysis/arch_calc.py`, `arch_calc_results.json`, `fig13_vs_bolt.json` | 하이브리드 구성의 파라미터·메모리·지연 대리 지표 계산기와 그림 13 대 공개 config 대조 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
python3 -I analysis/recompute.py        # 표준 라이브러리, 수 초
python3 -I analysis/arch_calc.py        # 표준 라이브러리
cd analysis && python3 -I plot_figures.py   # matplotlib
```

## 출처와 라이선스

- 논문은 arXiv abs 페이지 기준 CC BY 4.0이지만 PDF 첫 쪽에 "(c) 2026 NVIDIA. All rights reserved." 고지가 있어 논문 그림은 넣지 않았고 그래프는 모두 직접 그렸습니다.
- 논문 표 값과 공개 모델 config의 숫자(Hugging Face `nvidia/NVIDIA-Nemotron-3.5-*`)는 스크립트에 옮겨 적었습니다. 문항 수는 논문에 없어 표값에서 역산하거나 표준 분할 크기를 가정했습니다.
- NVIDIA/Model-Optimizer(Apache-2.0)와 NVIDIA/Megatron-LM의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
