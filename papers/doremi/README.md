# DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining (arXiv:2305.10429) 분석 노트

Xie 외(NeurIPS 2023 스포트라이트)를 검증 모드로 분석한 노트입니다. 논문의 표 1–9, 알고리즘 1, 부록 D를 다시 계산하고 공식 코드(MIT, 커밋 `7cde52d`)를 정적으로 대조했습니다. 기댓값은 표본 평균이 아니라 **닫힌 식과 정확한 합(이항·다항 분포)**으로 계산했습니다. **모델 학습, 추론, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 모든 그림을 직접 그렸습니다(그림 3(a)는 래스터에서 읽은 값으로 다시 그림). 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2305.10429).

## 검증 결과 (요약)

- 표 1·8의 가중치 합 1.0001, 표 3(a)와 표 4의 일치(22/22), 표 5 평균(+6.53%p)은 다시 계산하면 맞습니다. 표 1은 공식 저장소의 가중치 파일과 22개 모두 같습니다.
- 이득은 한 번의 학습에서 나왔습니다. 280M과 1B 프록시의 가중치는 TV 0.57만큼 다르고(Pile-CC 0.6057 대 OpenWebText2 0.3289) 하류 이득은 70M +1.08, 150M +2.48, 280M +6.53, 1B +2.32%p로 비단조입니다. 시드 반복은 없습니다.
- 퍼플렉시티 개선은 가중치 변화와 무관하게 균일합니다(평균 −0.239, 표준편차 0.052, 스피어만 −0.08). 가중치를 29분의 1로 줄인 ArXiv도 0.26 개선됩니다.
- "2.6배"는 본 모델 스텝 비입니다. 그림 3(a)에서 읽은 교차는 77.6k이고 프록시·참조 비용(5.8–6.9%, 논문은 8%)을 넣으면 약 2.2배입니다. 반복 DoReMi는 280M을 6번 학습해 8B의 약 24%입니다.
- 표 5 캡션과 달리 SQuADv2는 70M·1B 프록시에서 기준선보다 낮고, 그림 5 캡션의 "3%p"는 읽은 값(2.4–2.6)과 다르며, 표 2(GLaM)는 6개 도메인인데 본문은 8개입니다.
- Pile 논문 표 1의 크기로 다시 계산하면 280M 가중치의 Pile-CC는 약 0.7–1.3 에폭으로 사실상 한 번 통과이고, 반복이 큰 쪽은 YoutubeSubtitles(약 3–7 에폭)와 PhilPapers(약 3–6 에폭)입니다. 소도메인의 에폭 수는 2배 이상 불확실합니다.
- 공식 저장소의 평가 코드는 도메인별 토큰 평균 자연로그 교차 엔트로피의 균등 평균입니다. 표 4에서 22개 도메인이 1.58–1.71에 모이는 이유는 이 코드로 설명되지 않습니다(논문 8B 평가 코드는 공개되지 않음).
- 부록 D의 "재배분하면 모든 도메인이 좋아진다"는 도메인 3의 가중치가 0일 때만 성립합니다(기대 로그 퍼플렉시티 기준 문턱 5.3e-5, 평활 하한 3.3e-4이면 기준선의 약 6배).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(초록 수준), 공식 코드 자료 |
| `analysis/03_analysis.md` | 알고리즘 산술, 표 재계산, 비용, 부록 D |
| `analysis/04_code_verification.md` | 코드 대조 D1–D10과 주장 검증 C1–C13 |
| `analysis/doremi_checks.py`, `doremi_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/doremi_epochs.py`, `doremi_epochs_results.json` | Pile 표 1 크기로 도메인별 에폭 수 계산 |
| `analysis/read_figs.py`, `fig_reads.json` | 그림 3(a), 5 래스터에서 마커를 읽는 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/read_figs.py          # 원문 PDF가 paper/paper.pdf에 있어야 함(pymupdf, pillow, scipy)
python3 -I analysis/doremi_checks.py && python3 -I analysis/plot_figs.py
```

검산은 CPU에서 수 초이고 메모리는 약 200 MB입니다(numpy, scipy, sympy, matplotlib 필요). 저장소 가중치 파일과의 대조는 공식 저장소를 `repo/`에 clone했을 때만 실행됩니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 표준 평가셋 크기(NaturalQuestions 3,610 등)는 논문에 적혀 있지 않아 가정한 값입니다. 공식 코드는 MIT 라이선스이며 이 노트는 코드를 포함하지 않고 인용만 합니다.
