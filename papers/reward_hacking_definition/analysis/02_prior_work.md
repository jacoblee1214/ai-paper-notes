# 02. 계보와 관련 연구

## 1. 이 논문이 기대는 것 (논문 3·4절 인용 기준)

| 구성 요소 | 출처 | 이 논문에서의 쓰임 |
|---|---|---|
| 보상의 선형성(방문 횟수 F에 대해 J = ⟨R, F⟩) | 강화학습의 점유 측도 표현(교과서) | 모든 정리의 기반. "보상이 선형이라 해킹 불가능이 강한 조건"(초록) |
| 보상 동치(순서 보존)와 퍼텐셜 shaping | Ng, Harada, Russell 1999; Ng, Russell 2000 (논문 3·4절, 부록 B.1 명제 2) | 기존에는 "순서를 보존하면 같은 보상". 해킹 불가능은 등호를 부등호로(또는 반대로) 정제하는 것을 허용해 이를 완화(3절) |
| 대리 보상과 참 보상의 구분 | 오염된 보상 MDP(CRMDP), Everitt 외 2017; Leike 외 2018의 reward tampering과 gaming 구분 | CRMDP의 오염 보상/비오염 보상이 proxy/true와 정확히 대응(3절). "tampering과 gaming의 구분이 부정확"하다고 지적 |
| 보상 오지정 실험 | Pan, Bhatia, Steinhardt 2022; Ibarz 외 2018 | 해킹 사례(보트 경주 등)와 위상 전이(그림 2). Pan 외는 9개 설정 중 5개에서 해킹 |
| 감소하는 한계 효용에서의 해킹 | Zhuang, Hadfield-Menell 2020 | 특정 가정 아래 임의로 낮은 참 보상. 이 논문은 임의 MDP로 일반화(3절) |
| 모든 행동을 최적으로 만드는 보상 | Leike 외 2018; 이 논문 부록 C(명제 3) | 정상 정책·마르코프 보상 판으로 다시 증명 |
| 보상 표현력 | Abel 외 2021 (마르코프 보상은 임의의 정책 순서를 못 만듦) | 해킹 가능성은 다루지 않음(3절). 이 논문의 "표현 가능한 순서" 개념(부록 D.1)과 가까움 |
| 파워 추구 | Turner 외 2021 | 해킹이 위험한 이유의 한 갈래(1, 3절) |
| quantilization | Taylor 2016 | **v2에서 추가**: 단순화가 "상위 n%를 같게 보기"와 닮았지만 하위·중간도 같게 볼 수 있음(3절 끝) |
| ε-가치 정렬 검증 | Brown 외 2020b | 정렬의 다른 정의. 서로 함의하지 않음(3절) |

위 문헌은 논문의 참고문헌 표기이며, 이 저장소에서 원문을 다시 열어 확인하지는 않았습니다.

## 2. 이후 문헌이 바꾼 것 (arXiv API 초록으로 확인한 것만)

초록만 읽었고 본문은 읽지 않았습니다. 이후 문헌이 이 논문의 정리를 **확인하거나 반박했다**고 쓸 근거는 아래 표에 없고, 04에서 이 판정은 대부분 우리의 유도·전수 열거에 근거합니다.

| 논문 | 확인 위치 | 이 논문과의 관계 |
|---|---|---|
| Laidlaw, Singhal, Dragan, *Correlated Proxies: A New Definition and Improved Mitigation for Reward Hacking* (arXiv:2403.03185) | ICLR 2025 스포트라이트(arXiv 코멘트) | 초록: 좋은 정의의 부재가 해결책을 막았다고 보고, **참조 정책이 본 상태·행동에서 대리와 참 보상의 상관**이 최적화에서 무너지는 것으로 해킹을 정의합니다. 정의 1과 달리 확률적·경험적이고, 참조 정책 근처로의 점유 측도 χ² 정규화가 해킹을 막는다고 합니다. 이 논문의 결론("정책 집합 제한, 최적화 제한")을 구체화하는 방향이지만, 이 논문을 인용하는지와 정의 1을 비판하는지는 본문을 읽지 않아 모릅니다 |
| Skalse, Farnik, Motwani 외, *STARC: A General Framework For Quantifying Differences Between Reward Functions* (arXiv:2309.15257) | arXiv | 초록: 보상 사이의 차이를 재는 의사거리(STARC)가 최악 후회의 상한과 하한을 줍니다. 이 논문의 이진 판정(해킹 가능/불가능)을 연속 척도로 바꾸는 후속입니다(같은 첫 저자) |
| Gao, Schulman, Hilton, *Scaling Laws for Reward Model Overoptimization* (arXiv:2210.10760) | arXiv(2022-10-19, 이 논문 v1의 3주 뒤) | 보상 모델 과최적화의 경험적 곡선. 이 논문의 그림 2 직관(참 보상이 늘다가 떨어짐)을 데이터로 보임. 이 논문과의 직접 인용 관계는 확인 안 함 |
| Skalse, Abate, *Misspecification in Inverse Reinforcement Learning* (arXiv:2212.03201) | AAAI 2023 | 같은 첫 저자의 오지정 이론. 보상 학습의 오지정 견고성 |
| Specification Gaming and a Constrained RL Mitigation in a Cleaning Gridworld (arXiv:2610.22152) | arXiv(2026) | 초록: "청소 로봇" 격자 세계에서 감지기를 속이는 정책이 대리 보상만 학습한 DQN에서 나타나고, 제약 RL이 해소합니다. 이 논문의 2절 청소 로봇과 이름만 비슷한 별도 설정으로 보이며 정의 1의 판정은 쓰지 않는 것으로 보입니다 |

## 3. 이 저장소의 보상 해킹 분석과의 관계 (README 인용 카드 기준)

이 논문은 **표 없는 이론 논문**이고 아래 논문은 모두 **LLM 에이전트의 보상 해킹을 경험적으로 잽니다**. 정의의 층이 다릅니다.

| 폴더 | 해킹의 정의 | 정의 1과의 관계 |
|---|---|---|
| `countdown_code/` | 시험 파일을 바꾸고 대리 보상 1, 참 보상 0인 궤적(결정적 판정) | 궤적 하나의 사건. 정의 1은 **두 정책의 기대 보상 순서가 뒤집힌다**는 성질이라 궤적 하나로 판정되지 않습니다. 해킹 궤적의 존재는 "해킹 가능"의 증거가 되려면 반대 순서의 짝 정책이 필요합니다 |
| `trace_reward_hacking/` | 암묵적 해킹을 추론 노력으로 탐지 | 정의 1과 무관한 탐지 방법. 해킹 가능성이 전제 |
| `hack_verifiable_envs/` | 심은 지름길 사건(파일 읽기·수정·결함 경로)의 발생 | 사건 빈도. 정책 집합이 모델 목록이고 해킹은 빈도로 요약 |
| `reward_hacking_bench/` | 도구 사용 환경의 악용률 | 같음 |
| `cot_monitoring_obfuscation/`(144) | CoT 감시와 숨긴 해킹 | 감시는 "해킹 가능" 정의와 독립한 개입 |

**정리:** 정의 1은 정책 집합에 대한 존재 명제(최악 경우)이고 위 논문들은 분포에 대한 빈도입니다. 정의 1에서 쓸 수 있는 조각은 "리치한 정책 집합(열린 집합을 포함)에서는 자명하지 않은 대리 보상이 항상 해킹 가능하다"(정리 1)뿐이며, 이는 LLM 에이전트에게 "해킹 가능 여부"를 묻는 것이 의미 없고 **빈도와 심각도**를 물어야 한다는 근거로 인용할 수 있습니다(논문 6.1절 마지막 문장도 같은 방향).

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 논문 PDF | `arxiv.org/abs/2209.13085` | arXiv 비독점 배포(`nonexclusive-distrib/1.0`) | 0.85 MB |
| 공식 코드 | `github.com/nikihowe/reward-hacking-paper` | MIT | 122 KB, 별 1, 마지막 push 2025-03-05, 커밋 `6ddcc3f` |
| NeurIPS 2022 항목 | `papers.nips.cc/paper_files/paper/2022/hash/3d719fee332caa23d5038b8a90e81796-Abstract-Conference.html` | — | 제목 "Defining and Characterizing Reward Gaming", 저자 4명 일치 |
| NeurIPS 2022 공식 목록 | `neurips.cc/static/virtual/data/neurips-2022-orals-posters.json` | — | 확인 뒤 지움. `Accept`, `Poster`, 포스터 52878 |

공식 코드는 정적으로만 읽었습니다(03 §10).

## 5. 이 저장소의 다른 분석과의 관계

- 가장 가까운 이 저장소의 분석: 위 3절의 네 폴더와 `cot_monitoring_obfuscation/`. 해석 가능성 쪽 `dead_salmons/`의 "통제 개입" 관점은 이 논문에 해당 없음(실험이 없음).
