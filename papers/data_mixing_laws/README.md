# Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance (arXiv:2403.16952) 분석 노트

Ye 외(ICLR 2025 포스터)를 검증 모드로 분석한 노트입니다. 저자가 공개한 검증 손실 로그와 예측 파일(약 16 MB)을 CPU에서 다시 계산했고 공식 코드(커밋 `8ad3e12`)는 정적으로만 읽었습니다. **모델 학습, 추론, 표본 추출, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 arXiv CC BY-NC-SA 4.0이라 논문 그림은 넣지 않았고 모든 그림을 직접 그렸습니다. 저자 저장소에는 라이선스가 없어 코드와 원 손실 로그는 넣지 않았고 이 노트가 계산한 파생 지표만 담았습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2403.16952).

## 검증 결과 (요약)

- 표 1의 'random' 행 6칸과 M1 Github는 노트북 분할(410M, 60k 스텝, seed 1024)에서 소수 넷째 자리까지 재현됩니다. 그러나 식 7(M4)의 전역 최적 학습 MAE는 표의 2.9–3.0배이고, 표 1 M4 행은 노트북이 실제로 적합하는 10계수 곱 꼴의 출력과 1–13% 안입니다. 식 7은 단체 위에서 계수 하나가 식별되지 않아 유효 계수가 M+1입니다.
- 그림 8의 0.73과 1.48은 재현됩니다(1B 관측 곡선 적합으로 0.728, 1.485). 148k는 관측하지 않은 외삽이고 적합 시작에 ±0.04 흔들리며 두 값의 곱은 1.08입니다.
- 1B 100k의 중첩 예측은 관측 개선(0.0346)의 2.37배를 예측했고 오차(−0.063, −0.111)가 개선보다 큽니다. 개선은 academic(+0.021)과 symbolic(+0.019)에서만 나오고 internet(−0.0065)과 prose(−0.0011)는 나빠졌습니다.
- RedPajama 7도메인 20개 혼합을 한 개씩 빼는 교차 검증에서 명시적 식 7(계수 9개)은 평균 예측과 같은 수준(MAE 0.028–0.030)이고 순위 상관이 −0.17–0.29입니다. M1(계수 15개)이 MAE 0.014–0.017, 스피어만 0.75–0.88로 가장 낫습니다(암시적 식 8은 시험하지 않았고 점 19개 대비 계수 수가 비슷함).
- 파이프라인 비용은 1B 100k의 4.8–7.4배입니다(논문 부록 F.3은 추가 1/5–1/50).
- 그림 9의 1B 손실이 그림 8·22와 상수 0.08 다릅니다. 그림 7의 평가 혼합은 노트북에서 적합 집합에 들어 있습니다. 지속 사전학습의 임계 비율은 재현됩니다(보간).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(초록 수준), 공식 코드 자료 |
| `analysis/03_analysis.md` | 식 6·7·8 적합, 표 1 재계산, 외삽 정확도, 비용, 순위 상관 |
| `analysis/04_code_verification.md` | 코드 대조 D1–D12와 주장 검증 C1–C13 |
| `analysis/mixing_law_checks.py`, `mixing_law_checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/rp_cv.py`, `rp_cv_results.json` | 보유 혼합 교차 검증 스크립트와 결과 |
| `analysis/export_mlp.py` | 공개 MLP 가중치를 JSON으로 옮김(torch) |
| `analysis/read_fig9.py`, `fig9_reads.json` | 그림 9 막대를 벡터 도형에서 읽는 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
git clone --depth 1 https://github.com/yegcjs/mixinglaws repo     # 커밋 8ad3e12, 라이선스 없음
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python analysis/export_mlp.py                                      # torch 필요, data/mix5mlp.json 생성
python3 analysis/read_fig9.py                                      # 원문 PDF가 paper/paper.pdf에 있어야 함(pymupdf)
python3 analysis/mixing_law_checks.py && python3 analysis/plot_figs.py
```

검산은 CPU에서 약 75초이고 메모리는 약 60 MB입니다(numpy, scipy, matplotlib 필요).

## 출처와 라이선스

논문은 arXiv CC BY-NC-SA 4.0입니다. 저자 저장소는 라이선스 파일이 없으므로 이 노트는 코드와 원 데이터를 포함하지 않고 계산한 지표와 인용만 합니다.
