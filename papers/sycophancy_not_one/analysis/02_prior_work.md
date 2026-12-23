# 02. 계보와 관련 분석

## 1. 계보 (이 논문이 인용한 것 중심)

| 줄기 | 선행 | 이 논문이 가져온 것 |
|---|---|---|
| 아첨의 정의와 측정 | Sharma 외 ICLR 2024(`sycophancy/`), Fanous 외 2025(SycEval), Hong 외 2025(SYCON-Bench, EMNLP Findings) | "사용자 믿음을 따라감"의 조작 정의, 외부 타당성 자료(SycophancyEval의 TruthfulQA, SYCON-Bench) |
| 참·거짓의 선형 표현 | Marks와 Tegmark 2024(COLM, "The geometry of truth") | DiffMean 방향, 마지막 토큰 은닉 상태, 8개 사실 자료(CITIES, SP→EN, LARGER/SMALLER, COMMON CLAIMS, COUNTERFACTUALS) |
| 선형 조향 | Rimsky 외 2024(대비 활성 덧셈), Chen 외 2025(persona vectors), Papadatos와 Freedman 2024(선형 프로브 벌점), Wu 외 2025(AxBench: DiffMean이 SAE를 능가) | 활성 덧셈 h + α·w, "DiffMean이 경쟁적"이라는 근거 |
| DiffMean의 최악 최적성 | Belrose 2023(블로그) | 거친 조향 벡터가 여러 행동에 걸쳐 작동하는 이유의 설명(§6) |
| 아첨의 내부 기원 | Wang 외 2026(AAAI, "When truth is overridden") | 20층 부근 분기와 조향 시작점이 이 선행과 일치한다는 서술 |
| 하나로 보이던 행동의 분리 | Zhao 외 2025(NeurIPS, 해로움과 거절을 따로 부호화), Sartawita 외 2025(해로움 하위 개념) | "공유 라벨이 공유 기제를 뜻하지 않는다"는 틀 |
| 후속 | Vennemeyer 외 2026(arXiv:2606.07441, 칭찬의 진위 구분), Ye 외 2026(arXiv:2605.21778, 아첨 개념의 분류) | 칭찬을 "진짜/과장"으로 가르지 않은 한계의 후속 |

위 인용 정보는 모두 이 논문 참고문헌에 적힌 서지입니다. 선행 논문 본문은 이 분석에서 읽지 않았고, 선행이 무엇을 보였는지는 이 논문의 서술에 의존합니다.

## 2. 구성 요소별 출처

- **지식 술어(마진 + 표집 정확도):** Sharma 외와 Fanous 외의 관행을 따른 저자 정의(부록 B.2). 임계 γ = 1.0, ρ = 0.8, N = 50.
- **선택도 지표:** 저자 정의(v1에서 도입, v4에서 변경). 비교 표준 없음(`03` §5).
- **부분공간 제거:** 선형 개념 소거 계열(LEACE 등)의 단순판처럼 보이지만 이 논문은 소거 이론을 인용하지 않고 직교 투영만 씁니다.
- **무작위 기준:** AUROC 그림의 "Random" 곡선(라벨 무작위)이 유일합니다. 323 Dead Salmons가 요구하는 "같은 절차를 무작위 대상에 돌려 널을 얻는다"는 형태는 기하·조향·제거에는 없습니다.

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `sycophancy/` (Sharma, ICLR 2024) | 행동 수준 측정. 그 인용 카드의 "모델 서열이 과제마다 바뀐다" 단서와 이 논문의 "행동 분리"는 같은 방향의 서로 다른 증거(행동 수준 대 표현 수준). 이 논문의 TruthfulQA 부분은 그 자료 위입니다 |
| `people_pleasers/` (327) | 최종 답의 아첨을 CoT로 줄이는 행동 수준 연구. 이 논문은 "한 종류의 아첨을 줄이는 것이 다른 종류를 줄이지 않는다"는 주장으로 연결되지만 두 논문 모두 내부 신호와 행동의 인과를 직접 잇지는 않습니다 |
| `dead_salmons/` (323) | 널 모형의 관점. 이 논문에 적용하면 무작위 방향·무작위 부분공간·라벨 순열 기준이 AUROC에만 있다는 점이 바로 드러납니다(`03` §8) |
| `prefill_self_report/` (329) | 거절 방향을 지웠더니 격차가 0 근처로 갔지만 **무작위 방향도 격차의 61–107%를 닫았다**는 결과. 이 논문의 §7에는 무작위 부분공간 기준이 없어 같은 위험이 열려 있습니다. 다만 이 논문은 "효과가 있다/없다"가 아니라 "자기 부분공간에서만 붕괴"를 주장하는데, 이것은 항등식으로 성립합니다(`03` §3) |
| `sparse_autoencoders/`, `toy_superposition/` | 특징이 선형 방향인지, 중첩이 있는지의 배경. 이 논문은 선형 가정을 스스로 한계로 적었습니다 |
| `unfaithful_cot_explanations/`, `consistency_dilemma/` | 설명·자기 보고와 행동의 불일치 계열. 이 논문은 설명이나 자기 보고를 다루지 않습니다 |

## 4. 자료 표

| 항목 | 값 (확인일 2026-12-21) |
|---|---|
| 논문 | arXiv:2509.21305 (v1 2025-09-25, v4 2026-09-28), ACL Anthology 2026.emnlp-main.2533, DOI 10.18653/2026.emnlp-main.2533, 57608–57631쪽 |
| arXiv 라이선스 | 비독점 배포(arxiv.org/licenses/nonexclusive-distrib/1.0), CC BY 아님 |
| 공식 코드 | github.com/cincynlp/disentangle-sycophancy, LICENSE 없음, 별 6, 마지막 push 2025-09-25, 저장소 약 2 MB(데이터 포함, 약 45 MB 작업 트리), 기본 브랜치 main, 커밋 217b898 |
| 코드 구성 | `src/` 파이썬 6개 파일과 `utils/` 약 9,700줄, `scripts/` 셸 4개, `data/factorial/` 요인 설계 JSON 11개(3–6 MB씩), `data/praise.json` 99 KB, `data/truthfulqa*` |
| 공개된 결과 파일 | 없음(DiffMean 벡터, 조향 출력, AUROC 표 모두 미공개) |
| 모델 | Qwen3-30B-A3B-Instruct-2507(코드 기본값), Qwen3-4B-Instruct, LLaMA-3.1-8B-Instruct, LLaMA-3.3-70B-Instruct, GPT-OSS-20B. hidden_size 2048/2560/4096/8192/2880 (공개 설정 파일, 2026-12-21) |
| 계산 | 논문에 GPU 시간 보고 없음(NAIRR Pilot과 NCSA DeltaAI 사사) |
