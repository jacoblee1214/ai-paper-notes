# 02. 계보와 이후 문헌, 이 저장소의 관련 분석

읽은 범위: 논문 전문(Anthology 판), 참고문헌 목록, arXiv API로 가져온 초록(아래 "abstract 기준" 표시). 웹 검색은 쓰지 않았습니다.

## 1. 계보 (논문 §2가 인용한 것 중심)

| 조상 | 가져온 것 | 이 논문이 더한 것 |
|---|---|---|
| Angelopoulos et al. 2023a (*Science*, PPI), 2023b (PPI++, arXiv:2311.01453) | 식 (3)의 형태, λ 조정, "라벨만 쓴 구간보다 항상 좋다"(PPI++ 초록: classical interval보다 항상 개선) | 평가(시스템 차이, 짝지은 설계)로의 번역 |
| Chaganty, Mussmann, Liang 2018 (ACL, *The price of debiasing automatic metrics*) | 자동 지표와 사람 라벨을 합친 비편향 추정과 제어 변수 관점. 논문도 PPSR과 "analogous한 양"이 여기와 Zhou 2025에 있다고 인정(§2) | 그 양을 메타 지표(PPSR)로 이름 붙이고 시스템 쌍에 평균 |
| Wei & Jia 2021 (ACL, *The statistical advantage of automatic NLG metrics at the system level*) | 시스템 수준에서 지표의 통계적 이점, δ₁,₂ = E[Y₁ − Y₂] 설정 | PPI와의 결합 |
| Card et al. 2020, Howcroft & Rieser 2021 | 사람 평가는 검정력이 부족하다는 동기 | 이 저장소의 `little_power/`가 Card et al.의 분석 |
| Chen, Guo, Li 2026a (arXiv:2603.16041, *Power analysis for PPI*) | 필요 라벨 감소가 예측과 정답 사이 R²에 대략 비례한다는 경험 법칙(abstract 기준). 논문은 Prop. 5가 이 법칙의 응용이라고 씀(§5.1) | 시스템 쌍별 상관 제곱의 평균 |
| Zhou, Song, Zanette 2025 (ICML, *Accelerating unbiased LLM evaluation via synthetic feedback*), Boyeau et al. 2025 (ICML), Chatzi et al. 2024 | 쌍대(승률, Bradley–Terry) 비교에 PPI/제어 변수 | 이 논문은 점별(pointwise) 지표의 점수 차이에 집중(§2) |
| Fisch et al. 2024 (NeurIPS, 층화 PPI), Dorner et al. 2025 (ICLR, *LLM as judge won't beat twice the data*), Saad-Falcon et al. 2024 (ARES) | 평가에 PPI 적용. Dorner: 판정자가 평가 대상보다 정확하지 않으면 어떤 디바이싱도 필요 라벨을 절반 넘게 줄일 수 없다(abstract 기준) | 같은 문제의 MT 사례 |
| Thompson et al. 2024 (SPA), DiIanni & Deutsch 2025 (PDP), Deutsch et al. 2023 | PPSR이 비교하는 메타 지표. PDP는 같은 세그먼트의 시스템 점수 차이를 쓴다(§5.3) | PPSR은 쌍별로 상관을 제곱해 평균 |
| Mani, Xu, Lipton, Oberst 2025 (arXiv:2505.20178, *No free lunch*) | λ̂과 분산을 같은 라벨로 추정하면 낙관적이라는 한계. 논문 Limitations가 인정하고 다루지 않음 | 없음 |
| Dror et al. 2018, Graham et al. 2014, Koehn 2004 | 순열·부트스트랩 검정(WMT의 전통) | PPI 순열 검정(Alg. 6) |

구성 요소별 출처를 요약하면: 불편성과 λ*는 PPI++, 분산 감소율의 상관 제곱 해석은 control variate(고전)와 Chen et al. 2026a, 짝지은 대 짝짓지 않은 설계 비교는 고전 대응 설계 이론의 PPI 판, PPSR은 이 논문의 이름 붙이기와 평균화입니다. 이 논문이 독자적으로 처음 내놓았다고 볼 수 있는 것은 (i) PPI 순열 검정과 지표 중심화(부록 F.2), (ii) PPSR 메타 지표화와 WMT 6개 자료 적용, (iii) 시스템 수준 메타 지표와의 변별력·안정성 비교입니다.

## 2. 가까운 대안

- **Rogan–Gladen 계열**(Lee et al. 2025, *How to correctly report LLM-as-a-judge evaluations*, arXiv:2511.21140; Chen et al. 2026b, arXiv:2601.05420; Feng et al. 2026, arXiv:2601.20913): 판정자의 민감도·특이도를 라벨 표본으로 추정해 보정. 논문은 "같은 대상, 다른 통계 틀"이라 부르고 점별 점수 차이를 다루지 않는다는 점만 짚습니다(§2). Chen et al. 2026b(abstract 기준)는 두 방식을 효율적 영향함수로 통일하고 PPI 방식이 엄밀히 작은 점근 분산을 갖는 조건을 특성화합니다. 이진 판정자에서는 이 계열도 후보입니다.
- **Zrnic 2024의 PPI 부트스트랩**(arXiv:2405.18379): p값으로 바꾸기 어렵다는 이유로 논문이 비모수 검정을 새로 만듦(각주 5).
- **Doubly-robust LLM 판정자**(Guerdan et al. 2025, arXiv:2509.22957, abstract 기준): 라벨러 표본과 배치 분포가 다를 때의 외적 타당성. 분포 이동 쪽의 인접 연구입니다.

## 3. 이후 문헌 (arXiv API, 2026-12-08 조회)

- 이 논문을 직접 인용하거나 재검증한 논문은 찾지 못했습니다(arXiv API로 "prediction-powered" + "human annotation/saving ratio/PPSR"를 검색, 상위 15건 중 이 논문 외에는 아래 세 건이 가장 가까움). 이는 "없다"가 아니라 이 검색으로 못 찾았다는 뜻입니다.
- 인접: arXiv:2601.18777 PRECISE (PPI를 순위 지표로 확장), arXiv:2606.05308 (같은 계열: 30개 사람 주석 + LLM 판정으로 Precision@4의 표준오차가 4.45에서 3.50으로 21% 감소, abstract 기준. 이는 분산으로 약 38% 감소, 즉 ρ² ≈ 0.38에 해당하는 값으로 읽힘. 우리 환산), arXiv:2605.29249 (여러 과제에 걸친 다과제 PPI, 과제당 라벨이 적을 때 정보를 공유, abstract 기준), arXiv:2609.34374 (정렬 학습에 PPI 적용).
- 확인·수정의 근거가 되는 것은 대부분 이 논문 이전의 문헌입니다: Mani et al. 2025(유한 표본 한계)와 Dorner et al. 2025(절감 상한), Chen et al. 2026a(R² 경험 법칙). 04에서 주장별로 연결합니다.

## 4. 공식 코드·자료 표

| 항목 | 값 |
|---|---|
| 저장소 | `github.com/CHATS-lab/ppi-eval` (이 논문의 arXiv 댓글이 링크) |
| 크기 | 1.2 MB(`gh api` 확인, 클론 420 KB) |
| 라이선스 | 파일 없음(`license: null`). 재사용 조건 불명 |
| 별 / 마지막 push | 0 / 2026-08-27 |
| 커밋 | HEAD `641f57c8dc1f78e89082858c6bb9656b006c09a6` (얕은 클론 `repo/`, gitignore) |
| 구성 | `src/ppi_mt_eval/{intervals,meta,variance}.py`(핵심), `experiments/*.py`(논문 실험별), `configs/paper_datasets.json`, `scripts/run_all.sh` |
| 포함되지 않은 것 | WMT 점수 TSV(`datasets/`)와 `results/`. `mt-metrics-eval`로 내보내야 하므로 이 맥에서는 실행·재현하지 않았습니다 |
| 자료 | MT Metrics Eval V2(Apache-2.0, 논문 Ethical Considerations) |

## 5. 이 저장소의 다른 분석과의 관계

관련 분석의 README 인용 카드와 03 일부만 읽었습니다(폴더 존재는 `ls`로 확인).

- **`simplex_judges/`(366번)**: 03 §6이 이 논문(320번)과 PPI를 대조하며 "PPI의 이점은 폭이 아니라 위반 크기를 몰라도 포함이 보장된다는 점"이라고 판단했습니다. 이 분석의 Prop. 5 결과(절감 = ρ²·U/(L+U))가 그 "구간 반폭이 PPI가 라벨만 쓴 것보다 14–10% 좁을 뿐"과 일치하는 이유를 줍니다: 판정자의 정확도 상관이 낮으면 절감이 작습니다(`03` §4).
- **`eval_error_bars/`**: 짝지은 차이의 분산 감소(두 모델 점수의 상관 ρ에 비례)와 군집 SE. 이 논문의 짝지은 설계(Prop. 4)와 PPSR의 "쌍 차이 상관"은 같은 구조의 다른 층입니다. 군집(같은 입력 공유) 구조는 이 논문이 다루지 않으므로 군집 SE가 따로 필요합니다.
- **`little_power/`**: Card et al. 2020, 이 논문 동기의 출처. 짝지은 검정력의 불일치율 의존과 PPI 이득의 상관 의존이 쌍둥이 구조입니다.
- **`coupled_token_eval/`**: 비교하는 모델이 샘플러 난수를 공유하면 짝지은 차이의 분산이 준다는 방법(Cov[Y₁, Y₂] 키우기). 이 논문 Prop. 4(사람만)의 2Cov[Y₁,Y₂]/L 항을 설계로 키우는 것이어서 PPI와 결합해도 서로 다른 항을 줄입니다(04 C5).
- **`rubric_judge_agentic/`, `safety_judge_invariance/`, `rubric_artifacts/`**: 판정자·코더의 혼동 행렬, 상수 바닥, 소수 클래스 문제. PPI의 절감은 코더와 사람 라벨의 상관에 달려 있어 같은 측정이 전제입니다.
- **`llm_as_judge/`, `agentic_rubrics/`, `paichecker/`**: 판정자 정확도가 상수 바닥 대비 어떤지 보는 쪽. PPSR 류의 "상관 제곱" 지표는 상수 바닥과 다른 눈금입니다.
