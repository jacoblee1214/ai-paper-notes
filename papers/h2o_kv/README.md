# H2O (arXiv:2306.14048) 분석 노트

Zhang 외, *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* (UT Austin, Stanford, UCSD, UC Berkeley, Adobe, Meta, CMU, NeurIPS 2023 포스터)를 구현 모드로 분석한 노트입니다. 무작위 초기화한 작은 디코더(PyTorch, float64, CPU, 학습·사전학습 가중치·데이터셋 없음)에 헤드별 실제 축출 캐시와 마스크판(논문 정의 2.2), 점수 세 가지(누적, 이번 스텝, 평균), prefill 한 번 선택과 스텝별 선택을 구현해 pytest 73개로 결정적 성질을 확인했습니다. 논문 표 1-11과 공식 처리량 로그를 재계산했고, 공식 코드는 정적으로만 읽었습니다(실행 안 함). 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(원문은 arXiv:2306.14048).

## 검증 결과 (요약)

- 알고리즘 1을 글자 그대로 쓰면(최근 창 없음) 새 토큰이 곧바로 버려져 캐시가 멈춥니다(균등 어텐션에서 처음 k개로 고정, 무작위 모델에서 새 토큰 즉시 축출 92%). 어텐션이 균등하면 H2O는 정확히 "처음 h개 + 최근 r개"가 됩니다.
- 정리 4.4의 점수 함수는 모듈러라 점수 상위 k개가 정확한 최적이고 (1-1/e)가 보태는 것이 없습니다. 보장 대상은 점수 합이고, 출력 오차는 o - o~ = m_E (mean_E - mean_S)로 버려진 질량에 비례합니다. 부록 증명의 첨자 방향이 정의 D.28과 어긋납니다.
- 처리량 표의 "20%"는 최종 길이(prompt + 생성) 대비이고 정확도 실험의 "20%"는 prompt 길이 대비입니다. FlexGen 대비 3.08배는 배치 4 대 1이며 같은 배치 이득은 1.1-1.9배(공식 A100 로그와 일치, 피크 메모리 차 38.37 GiB 대 KV 산술 38.41 GiB).
- 정확도 표의 H2O 대 전체 캐시 21개 비교는 모두 유의하지 않지만(Holm 1.0) 동등 한계가 2.1-12.7%p 필요해 "구분되지 않음"이지 동등이 아닙니다. 표 9의 요약 문장 범위가 표와 다릅니다.
- 공식 정확도 평가 코드는 LLaMA에서 전역 통계(미래 질의 포함), OPT와 GPT-NeoX에서 지역 통계를 쓰고, T4 30B 처리량 행은 로그에 projected로 기록되어 있습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 정의, 관찰, 알고리즘, 정리, 실험 표, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 후속 연구, 자료 표 |
| `analysis/03_analysis.md` | 정의 검산, 구현이 확인한 성질, 이론 검산, KV·처리량 산술, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C16, 공식 코드 대조 D1-D8 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 73개 (약 1.3초) |
| `analysis/toy_demo.py`, `toy_results.json` | 토이 수치 (무작위 초기화, 학습 없음) |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (scipy 필요) |
| `analysis/plot_confound.py`, `figures/confound_and_sparsity.png` | 처리량 비 대 배치 비, 희소성 정의의 최악 꼬리 질량 차트 (우리가 그림) |

## 재실행

```bash
pip install torch scipy pytest matplotlib numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 73 passed
python3 toy_demo.py                            # toy_results.json
python3 recompute.py                           # recompute_results.json
python3 plot_confound.py                       # ../figures/confound_and_sparsity.png
```

## 출처와 라이선스

- 논문: arXiv 2306.14048, arXiv 비독점 배포 라이선스(abs 페이지 확인, CC BY 아님). 이 노트에는 논문 그림을 넣지 않았고 차트는 직접 그렸습니다.
- 학회: NeurIPS 2023 포스터(neurips.cc 공식 목록과 proceedings.neurips.cc에서 제목·저자 확인, DOI 10.52202/075280-1506).
- 공식 코드 FMInference/H2O는 LICENSE 파일이 없어 이 노트에 포함하지 않았습니다.
