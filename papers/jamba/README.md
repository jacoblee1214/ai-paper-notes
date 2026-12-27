# Jamba: A Hybrid Transformer-Mamba Language Model (arXiv:2403.19887) 분석 노트

Lieber 외 AI21 Labs(ICLR 2025 포스터)를 검증 모드로 분석한 노트입니다. 공식 학습 코드가 없어, 공개 모델의 `config.json`(1.3 KB), HF `transformers`의 구현(정적 읽기, 공식 아님), 논문의 표와 그림에서 읽은 값으로 **설정값 산술과 표 재계산**을 했습니다. **모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY-SA 4.0이라 도식과 차트인 논문 그림 1–3을 출처와 라이선스를 적어 넣었고(`paper_fig*`), 나머지 그림은 직접 그린 것입니다. 원문 PDF는 넣지 않았습니다. 원문은 arxiv.org/abs/2403.19887 에서 받을 수 있습니다.

## 검증 결과 (요약)

- 설정값으로 센 총 파라미터가 HF 메타데이터의 51,570,323,328과 정확히 같고(차이 0) 활성은 12.11B입니다. 표 1의 KV 캐시(256K, 16비트: 128, 32, 32, 4 GiB)는 모두 맞으나 "8배"는 KV head 8개 모델 대비(MHA 대비 32배)이고 Mistral의 32GB는 슬라이딩 윈도를 무시한 값입니다.
- 그림 2에서 읽은 Llama-2 70B는 16.2K라 Jamba(140.3K)는 8.7배(본문 7배)입니다. 처리량은 그림 3b 128K에서 2.49배, 그림 3a에서 2.67배(Jamba 배치 16 대 Mixtral 배치 8)이고 같은 효율의 산술 상한은 약 2.05배입니다(본문 3배).
- 표 2는 Mixtral 대비 12칸 중 9칸이 표본 오차 안이고 ARC-E, MMLU, BBH는 유의하게 낮습니다. 기준선 값은 원 논문 표와 같은 칸과 다른 칸이 섞여 있습니다.
- 절제(표 4-8)는 단일 실행이고 폭·깊이·파라미터 수가 없습니다. 같은 폭이면 순수 Mamba가 29% 큽니다. 표 4의 1:3과 1:7은 7개 열 중 5개가 소수점까지 같습니다.
- 그림 4(바늘)를 색에서 되돌리면 128K까지 최솟값 0.86 이상, 256K 평균 0.87(깊이 0-10%에서 0.66-0.68)입니다.
- 공개 구현 대조: 라우터는 top-2를 재정규화하지 않고, Mamba 내부 RMSNorm은 dt, B, C 세 곳이며, attention에 RoPE가 없다는 서술은 맞습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 표, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(일부 본문, 일부 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 설정값 산술과 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15, 불일치·코드 대조 D1-D10 |
| `analysis/jamba_checks.py`, `jamba_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/inputs.json`, `fig_reads.json`, `read_figures.py` | 입력(설정값, 평가셋 크기), 그림 2-4에서 읽은 값과 읽는 스크립트 |
| `analysis/plot_figs.py` | 그래프 |
| `report/figures/` | 논문 그림 1–3(CC BY-SA 4.0)과 직접 그린 그림 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/jamba_checks.py && python3 -I analysis/plot_figs.py
```

검산은 CPU에서 1초 미만이고 메모리는 약 13 MB입니다(numpy, matplotlib 필요). `analysis/read_figures.py`는 원문 PDF(`paper/paper.pdf`, arXiv v2)가 있어야 돕니다(pymupdf). `inputs.json`의 출처(HF `config.json` 주소, HF 메타데이터, 평가셋 크기)는 파일 안 `_sources`에 있습니다.

## 출처와 라이선스

논문은 CC BY-SA 4.0입니다. 이 폴더의 분석과 스크립트는 논문의 표 수치와 공개 설정값을 다시 계산한 것이며 논문의 본문을 옮기지 않았습니다. `report/figures/paper_fig1–3.png`는 논문 그림 1–3(도식과 차트)을 원문 PDF(arXiv v2)에서 잘라 온 것으로 CC BY-SA 4.0이며 같은 조건으로 공유됩니다. 인용한 외부 값(Mixtral, Gemma, Llama 2의 표)은 각 논문의 수치입니다.
