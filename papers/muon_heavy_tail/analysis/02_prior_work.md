# 02. 계보와 이후 문헌

## 1. 계보 (논문 5절 기준, 인용만 정리)

1. **정규화 최급강하(식 (2))**: Boyd·Vandenberghe 2004 §9.4. ℓ∞ 최급강하(Kelner 외 2014), S∞ 최급강하(Carlson 외 2015).
2. **Orthogonal-SGDM**(Tuddenham 외 2022: 각 확률적 기울기를 직교화한 뒤 모멘텀) → **Muon**(Jordan 외 2024: 모멘텀 뒤 직교화, Newton–Schulz로 근사). Bernstein·Newhouse 2024가 NS를 도입하고 다중 행렬을 `max_l ‖W_l‖_{S∞}` 노름으로 묶음(비고 3.6). Pethick 외 2025b(Scion)와 J. Liu 외 2025(Moonlight, 가중치 감쇠 포함)가 감쇠 있는 Muon을 이론·실험으로 제안.
3. **Muon 이론**: J. Li·Hong 2025, Shen 외 2025(L-매끄러움 + 유클리드 유계 분산, 노름 동치 상수 ρ가 차원 의존을 숨김), Kovalev 2025·Pethick 외 2025b(lmo 기반, 유한차원 임의 노름), Nesterov 확장(L. Chen 외 2025, Sfyraki·Wang 2025).
4. **두꺼운 꼬리 잡음**: Nemirovskij·Yudin 1983, J. Zhang 외 2020a(클리핑), Cutkosky·Mehta 2021(2-균등 볼록 Banach, 클리핑 필요), Hübler 외 2025·Z. Liu·Zhou 2025(클리핑 없는 유클리드 NSGD-M의 최적 복잡도). 이 논문은 이 마지막 줄을 **비유클리드 노름 + 쌍대 노름 가정 + 노름 변경 없는 증명**으로 확장합니다.
5. **구성 요소별 출처**: 보조정리 2.2, 3.1(Ball·Carlen·Lieb 1994), 예 2.3(Hirzallah·Kittaneh 2002), 정리 2.4(Wenzel 2005, 마팅게일 type p), 보조정리 A.2(Bhatia 2013), 하한 틀(Arjevani 외 2023), 보조정리 3.3의 유클리드 판(Cutkosky·Mehta 2020), (L0,L1)-매끄러움(J. Zhang 외 2020b).
6. 논문이 밝힌 **동시기 연구**: Y. Zhang·Lin 2026. 가정을 프로베니우스 노름으로 두어 `ρ^{(3p-2)/(p-1)}` 보장을 얻으므로 유클리드 환산(식 (5))보다 나아지지 않는다고 서술(5절). 이 서술은 그 논문의 어느 판에 대한 것인지 확인하지 못했습니다(아래 §2).

## 2. 이후·동시기 문헌이 바꾼 것 (2026-12-24, 웹 검색 2회와 arXiv abs 3쪽)

초록 수준에서만 읽었고 본문과 증명은 읽지 않았습니다. 상세 판정은 `04`입니다.

| 논문 | 무엇 | 이 논문과의 관계 |
|---|---|---|
| arXiv:2605.18528 "Tight Complexity of Muon under Heavy-Tailed Noise" (J. Zhang, T. Lin, 2026-05) | 일반 노름 R^{m×n}, p-모멘트 잡음, 쌍대 노름 정류점. 스펙트럼 노름 문제 클래스에서 `Ω(min{m,n}·ε^{-(3p-2)/(p-1)})` 하한과 배치 Muon의 일치하는 상한을 주장하고, 고차 매끄러움이 가속하는지도 묻습니다 | 이 논문의 정리 3.5, 3.8과 같은 차원·ε 지수. 이 논문이 "동시기"라 부른 Zhang·Lin으로 보이나, 이 논문이 서술한 내용(프로베니우스 가정)과 초록의 서술(쌍대 노름 하한)이 달라 판 차이일 수 있음 |
| arXiv:2605.06884 "Muon with Nesterov Momentum: Heavy-Tailed Noise and (Randomized) Inexact Polar Decomposition" (2026-05) | **Nesterov 모멘텀과 부정확한 극분해(Newton–Schulz 포함)**를 포함해 `O(ε^{-(3α-2)/(α-1)})`을 증명(α = 꼬리 지수), α 불가지 보장, 랜덤 저랭크 극분해 | 이 논문의 한계("이상화된 정확 lmo")와 코드의 Nesterov 혼합(`04` D1, D2)을 직접 메우는 이론 |
| arXiv:2603.15059 "Muon Converges under Heavy-Tailed Noise: Nonconvex Hölder-Smooth ERM" (Iiduka, 2026-03) | Hölder 매끄러움 경험 위험에서 경계 조건 아래 Muon 수렴, 미니배치 SGD보다 빠름 | 가정이 다름(경계 조건), 차원 의존 비교 없음 |
| arXiv:2506.04192 (Lion·Muon의 확률적 Frank–Wolfe, 두꺼운 꼬리), arXiv:2602.07425 "Sign-Based Optimizers Are Effective Under Heavy-Tailed Noise", arXiv:2603.10067 HTMuon(ACL 2026 Findings) | 같은 문제의 변형·방법 제안 | 이 폴더에서는 제목만 확인, 읽지 않음 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 이 논문과 | 겹침·차이 |
|---|---|---|
| `muon_scalable/` | Muon의 실용 판(감쇠, 갱신 RMS 0.2 맞춤, 5.7T 토큰 Moonlight) | 이 논문의 코드가 그 보정(`match_rms_adamw`, 가중치 감쇠 0.1)을 쓰므로 실험이 이론 갱신이 아니라 그 판임(`04` D3). 그쪽 분석의 Newton–Schulz 성질 확인과 이 폴더의 §NS 결과는 같은 5차 계수 |
| `fantastic_optimizers/` | Muon 계열 속도 향상이 규모가 커지면 줄어든다는 재평가(1.4배 → 1.1배) | 이 논문의 70M 한 규모 실험으로는 "이점이 규모에서 유지되는가"에 답하지 못합니다. 이론 보장은 규모와 무관해 보이나 실제 이점은 규모 의존 |
| `adam/`, `adamw/` | 비교 기준과 감쇠 분리 | Adam은 이 논문의 SIGNUM 쪽(비고 C.9의 벡터 가중치) 이상화, AdamW의 decoupled decay는 비고 3.4의 조건부 경사 해석과 짝 |

`reading_list.md`에는 같은 계열로 Polar Express(arXiv:2505.16932, 행렬 부호 다항식 반복, ICLR 2026 구두)가 79번 옆에 대기 중입니다. NS 계수의 최적화 문제이고 이 논문이 다루지 않는 부분(부정확 lmo)과 맞닿습니다. 읽지 않았습니다.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 확인 |
|---|---|---|---|---|---|
| 논문 | arxiv.org/abs/2606.14560 | arXiv 비독점 배포 | | v1 2026-06-12 | 2026-12-24 |
| 공식 코드 | github.com/fhueb/ht-schatten-experiments (22 KB) | MIT | 0 | 2026-06-15 | `gh api` 2026-12-24, 커밋 `9daaded`, 정적으로만 읽음 |
| 데이터 | HuggingFaceFW/fineweb-edu (sample-10BT) | ODC-By v1.0(논문 부록 F) | | | 받지 않음 |
| 모델 구조 | EleutherAI/pythia-70m | | | | 받지 않음 |
