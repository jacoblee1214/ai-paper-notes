# Benchmarking Optimizers for LLM Pretraining (arXiv:2509.01440) 분석 노트

Semenov, Pagliardini, Jaggi(NeurIPS 2026 E&D 트랙 포스터)를 검증 모드로 분석한 노트입니다. 논문에 최종 손실 수치 표가 없고 공식 코드(`epfml/llm-optimizer-benchmark`, Apache-2.0)에도 결과 파일이 없어, **벡터 그림 6개에서 읽은 값**으로 다시 계산했습니다. **모델 학습, 추론, 데이터·가중치 다운로드, 설치는 하지 않았고** 공식 코드는 정적으로 읽었습니다(스케줄러 곡선만 라이브러리 호출로 확인). 논문은 CC BY-SA 4.0이라 차트인 논문 그림 1, 5, 6, 19를 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2509.01440).

## 검증 결과 (요약)

- AdEMAMix만 일곱 설정 모두에서 AdamW와 구별됩니다(+0.012-+0.026, 토큰 환산 1.14-1.5배). SOAP, D-Muon, ADOPT는 대부분 0.0055(시드 잡음 0.002 가정) 안이고 MARS의 부호는 설정마다 뒤집힙니다. 시드 반복이 없습니다.
- 학습한 모델 수는 AdamW 750, 나머지 20-354(중앙값의 4.5배)입니다.
- 순위는 하이퍼파라미터를 복사한 설정(210M, 33.6B, MoE)에서 이어지고(Kendall tau 0.86-1.00) 배치를 두 배로 하면 0.35, 720M에서 0.53입니다.
- 최종 학습률 0.1x는 0.01x보다 +0.016-+0.035 나쁘지만 일정마다 최적이 다르다는 차이는 0.0015 이하입니다. 코드베이스 기본값이 바꾸는 손실(0.017-0.026)은 옵티마이저 격차의 3-9배입니다.
- 그림 판독(2026-12-28): 그림 9에 나온 10개 옵티마이저 모두 16.8B의 최소 학습률이 조정에서 고른 값과 같고(격자 해상도에서 학습률 전이 지지), AdamW의 weight decay 0.5 대 0.1은 약 7B 토큰(Chinchilla의 2.8배)에서 교차합니다. Takeaway 14의 β2 상향은 SOAP에서 이득이 없고(+0.0009) AdEMAMix의 β3에서만 이득입니다(−0.0035, −0.0075). 720M의 SOAP − AdamW 곡선은 약 31B에서 교차하지만 14B 이후 차이가 ±0.0024라 해상되지 않습니다. 곡선 끝점은 마커 값과 최대 0.008 어긋납니다(`analysis/03_analysis.md` §7.1, §7.2).
- 코드 대조: AdEMAMix beta3(본문 0.9999 대 스크립트 0.999), 코사인 일정의 워밍업이 코사인 모양, Muon 대 D-Muon의 구현 차이 세 가지, Sophia의 고정 bs.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설정, 결과, 주장 C1-C14 |
| `analysis/02_prior_work.md` | 계보, 이웃 분석, 자료 표 |
| `analysis/03_analysis.md` | 산술, 조정 예산, 잡음 아래의 순위, 순위 상관, 이웃 논문 비교 |
| `analysis/04_code_verification.md` | 코드 차이 D1-D10, 주장 검증 C1-C14 |
| `analysis/digitize_figs.py`, `fig_points.json` | 원문 벡터 그림에서 읽은 값 |
| `analysis/checks.py`, `checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/onecycle_check.py`, `onecycle_check_results.json` | 스케줄러 곡선 확인 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 1, 5, 6, 19와 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/checks.py && python3 analysis/plot_figs.py
```

`checks.py`는 CPU 한 스레드에서 수 초, 메모리 약 10 MB입니다(numpy, matplotlib 필요). `digitize_figs.py`는 원문 PDF(`paper/paper.pdf`, arXiv v1)가 있어야 돌고(pymupdf), `onecycle_check.py`는 torch가 필요합니다.

## 출처와 라이선스

논문은 CC BY-SA 4.0이므로 게시본의 논문 그림과 이를 바탕으로 한 파생 그림도 같은 조건으로 공유합니다. 하이퍼파라미터 격자 크기와 학습한 모델 수는 논문 부록 표에서 손으로 옮긴 값입니다.
