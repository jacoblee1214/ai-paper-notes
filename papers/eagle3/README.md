# EAGLE-3 (arXiv:2503.01840, NeurIPS 2025 포스터) 분석 노트

Li, Wei, Zhang, Zhang의 투기적 디코딩 EAGLE-3(특징 손실 제거, training-time test, 다층 특징 융합)의 속도 향상·수락 길이 표와 스케일링 곡선을 논문 v3의 인쇄된 표·그림(래스터 그림은 점 값을 읽음)으로 다시 계산하고, 공식 코드(`https://github.com/SafeAILab/EAGLE`, 커밋 `cb7e084`)를 정적으로 대조했습니다. 모델 추론, 학습, 시뮬레이션, API 호출, 설치, 가중치·데이터 다운로드, 공식 코드 실행은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2503.01840`에서 받을 수 있습니다.

## 요약

- 헤드라인 "EAGLE-2 대비 약 1.4배"(L31 8B, MT-bench, 1.39배)는 EAGLE-3(8배 데이터) 대 EAGLE-2(1배 데이터)의 비교이고, 같은 데이터면 1배에서 1.17배, 8배에서 1.33배입니다(로그 몫: 구조 47.5%, 데이터 51.5%).
- "스케일링 법칙"은 점 4개입니다. 2배당 속도 증분이 +0.28, +0.25, +0.16으로 줄고(1 → 8배 +18.6%), 모형에 따라 16배 외삽이 4.54–4.70, 64배가 4.74–5.27로 갈립니다.
- 표 1: 평균 열 2행 불일치, DSL 8B EAGLE-2 CNN/DM(T=0)의 속도 3.53이 τ 3.33보다 커서 불가능, "모든 칸에서 최고"는 39/40칸, "20–40%"는 칸 40개 중 24개입니다.
- 4–6배는 HuggingFace 기준선 값입니다. 같은 모델에서 SGLang(H100, 배치 1)은 2.36배(표 4)이고 표 5의 본문 서술은 표와 다릅니다.
- 공식 코드에는 논문에 없는 구성(초안 어휘 32K 축소, 시뮬레이션 7단계, 특징 층 2/L÷2/L−3, T>0 수락 `p/1`)이 있고, 응답 재생성 코드는 공개 커밋에 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 구성요소 출처, 후속 문헌, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1-D8, 주장 검증 C1-C12 |
| `analysis/recompute.py`, `table1_printed.json`, `plot_figures.py`, `recompute_results.json` | 재계산, 표 1 인쇄값, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 5장 |

## 재실행

```bash
# matplotlib 필요(재계산은 표준 라이브러리만)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 1초 이내, table1_printed.json의 인쇄값 사용
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 다섯 장을 씀
```

`recompute.py`의 표 2–5와 그림 1·4·7 값은 논문 PDF에서 옮긴(그림은 400 dpi 렌더에서 읽은) 값이니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았습니다. 모든 그림과 결과 JSON은 인쇄값에서 우리가 계산·작성한 것입니다. 공식 코드와 원문 PDF는 넣지 않았습니다.
