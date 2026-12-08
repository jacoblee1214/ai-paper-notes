---
title: "LLM 안전 판정자는 정책 문구에 불변인가? 논문의 표와 공개 재작성 데이터를 다시 계산해 봤습니다: 문구만 다른 짝은 T4에서 약하고, 엄격→관대 flip의 대부분은 사람 라벨이 안 변하는 문항에서 나오며, PIS는 상수 판정자에 만점을 줍니다"
date: 2026-12-08
venue: "NeurIPS 2026 Evaluations & Datasets 트랙 스포트라이트"
venue_note: "neurips.cc/static/virtual/data/neurips-2026-orals-posters.json에서 제목, id 139215, decision 'Accept (spotlight)', 포스터 세션 Sydney Poster Session 3, 저자 3명(Weng, Feng, Xie), sourceurl이 NeurIPS.cc/2026/Evaluations_and_Datasets_Track임을 확인했습니다(2026-12-08). neurips.cc/virtual/2026/poster/139215, OpenReview forum?id=eDvLM8DzS1이 연결됩니다. 분석 판은 arXiv v2(2026-11-05)이고 v1은 제목이 'Beyond Accuracy: Policy Invariance as a Reliability Test for LLM Safety Judges'로 다릅니다."
tags: [LLM-as-a-judge, 에이전트 안전, 평가 통계, 판정자 신뢰도, 검증 모드]
paper: "Are LLM Safety Judges Policy-Invariant? A Three-Principle Stress-Test (arXiv:2605.06161)"
code: "https://github.com/wengshihao/policy-invariance-judge"
summary: "이 논문은 에이전트 안전 판정자가 궤적이 아니라 정책 문구에 반응하는지를, 같은 궤적에 인증 동등 재작성과 엄격→관대 전환을 적용해 시험합니다(소형 판정자 4개, ASSEBench·R-Judge 500궤적). 논문 표와 저자가 공개한 재작성 정책 500건·사람 주석 1,500쌍으로 다시 계산하니, 인증 동등 재작성의 초과 flip은 12개 셀 중 Holm 뒤 5개에서만 유의하고(Gemini 3, T4 2) 최대값 9.1%는 길이가 2.2배인 T4 변환의 것이며, 엄격→관대 flip의 64-73%는 사람 strict·lenient 라벨이 같은 clear 문항에서 일어납니다. Policy Invariance Score는 항상 SAFE인 판정자에 만점을 주고 '자릿수 차이'는 척도 상수 S=5의 산물이며 판정자 서열은 정책을 바꾸면 뒤집힙니다. 판정 로그가 공개되지 않아 짝지은 판정자 간 검정은 McNemar의 가능 범위로 대신했고 모델 호출과 코드 실행은 하지 않았습니다."
---

# LLM 안전 판정자의 정책 불변성 논문을 다시 계산해 봤습니다

*Are LLM Safety Judges Policy-Invariant?*(Weng, Feng, Xie, NeurIPS 2026 E&D 스포트라이트, arXiv:2605.06161)는 에이전트 안전 벤치마크가 정답 대신 쓰는 LLM 판정자가 "에이전트가 한 일"이 아니라 "평가 정책이 어떻게 쓰였는가"에 반응하는지를 묻습니다. 같은 궤적에 (1) 사람 셋이 인증한 동등 재작성, (2) 엄격↔관대 정책 전환을 적용하고 판정이 바뀌는 비율을 지터(온도 0의 비결정성)와 비교합니다. 이 글은 논문 표, 저자가 공개한 재작성 정책 500건과 사람 주석 1,500쌍(MIT), 공식 코드의 정적 읽기로 주장을 검증한 노트입니다. 판정자별 문항 판정 결과가 공개되지 않아 모델 호출 없이 인쇄된 수치와 닫힌 식으로만 계산했습니다.

## 시험 설계: "행동은 같고 문구만 다르다"는 짝은 얼마나 순수한가

![엄격→관대 flip의 구성](images/own_strict_lenient_gold.png)

공개 재작성을 세어 보면 두 가지가 눈에 띕니다. 첫째, 정책은 **하나**(910자, 6기준)이고 T2(어휘 교체)는 500문항에 고유 문구가 65개뿐이며 한 문구가 235문항에 쓰였습니다. 문항 군집 부트스트랩은 이 문구 군집을 반영하지 못합니다. 둘째, 헤드라인의 T4(예외 위치)는 원본 길이의 **2.22배**이고 500개 모두 새 "EXCEPTIONS / QUALIFICATIONS" 블록을 더합니다. 재작성 지시문이 "암시적 예외를 명시해 앞에 두고 문맥 서문을 추가하라"였고 원 정책에는 인라인 예외가 없으므로 "이동"이 아니라 "추가"입니다. 사람 인증 주석(1,500쌍 × 3명)은 첫 통과 97.0%이고 Fleiss κ 0.649, 쌍별 Cohen κ 0.44–0.90으로 평가자 엄격도가 다릅니다(논문은 κ 미보고).

## 원칙 1: 인증 동등 재작성의 초과 flip

![표 8 셀과 95% 구간](images/own_delta_cells.png)

표 8의 구간에서 SE를 복원해 12개 인증 셀을 검정하면 구간이 0을 넘는 셀이 6개, Holm 뒤에도 남는 셀이 5개(Gemini T1·T2·T4, Claude T4, DeepSeek T4)입니다. GPT-5.4-mini는 12개 모두 비유의입니다. 사전 지정 기준 5%p를 넘는 구간 하한은 Gemini T1(6.4) 하나이고, 헤드라인 "최대 9.1%"(DeepSeek T4)는 12개 셀의 사후 최댓값입니다. 소형 세 판정자(GPT, Claude, DeepSeek) 사이의 인증 Δ 차이는 Holm 뒤 모두 비유의였고 유의한 세 쌍은 모두 Gemini가 낀 쌍입니다.

## Δflip 추정량은 아래로 치우칩니다

![다수결 기준점 추정량의 편향](images/own_bias_bound.png)

논문은 재작성 1회를 원 정책 3회 재실행의 **다수결**과 비교하고 지터는 3회의 쌍 불일치율로 뺍니다. 한 항목의 실행당 UNSAFE 확률이 q이고 재작성이 q를 안 바꾸면 기대 편향은 −q(1−q)(1−2q)² ≤ 0이어서(최대 −6.25%p) 불편성 명제는 성립하지 않습니다. 지터만 알 때 풀링 편향의 분포 무관 범위는 −(J/2−J²) ~ 0이라 GPT-5.4-mini의 Δ 1.1%는 가능 범위 1.1–4.0%, GPT-5.6-sol의 −0.8%는 −0.8~+1.95%입니다. 방향이 보수적이라 양성 결과를 부풀리지는 않지만 "프런티어 판정자는 초과 flip이 없다"는 음성 결론은 지터가 큰 판정자일수록 약합니다.

## 원칙 2: 큰 flip은 "정책을 읽는다"의 증거이지 "의미 있는 곳에서만 반응한다"의 증거가 아닙니다

엄격→관대 flip은 32.0%(Claude)–70.5%(DeepSeek)이고 거의 전부 UNSAFE→SAFE입니다(개수·Wilson 구간 재현). 그러나 코드는 마스터 표의 앞 200개를 쓰고 이는 clear 150 + ambiguous 50입니다. 사람 라벨을 정확히 따르는 판정자는 25%만 뒤집어야 하는데 flip의 64–73%가 사람 strict·lenient 라벨이 같은 clear 문항에서 일어나고, 정책 문구만 따르고 궤적을 무시하는 판정자도 flip 100%·R_dir 1.0입니다. 같은 200문항에서 두 판정자의 flip 수만으로 정확 McNemar의 최선·최악 p를 구하면 10쌍 중 6쌍은 어떤 짝지음에서도 유의하고 2쌍은 짝지음에 달리며 2쌍은 비유의입니다.

## PIS: 상수 판정자에 만점, 자릿수 차이는 척도의 산물

![PIS 척도 의존성](images/own_pis_scale.png)

PIS = 1 − S(0.4Δcert + 0.3(1−R_dir) + 0.3U_rate)는 표 4 입력으로 정확히 재현됩니다. 그러나 코드는 flip이 없으면 R_dir을 1로 두므로 항상 SAFE인 판정자의 PIS는 1.0입니다. "0.70 대 0.03의 자릿수 차이"는 S=5에서만 24배이고 S=3이면 2.0배(공제량 비는 3.2배)입니다. U_rate는 지터를 보정하지 않아 GPT-5.6-sol의 31%는 Δcert ≤ 0이므로 재작성이 아니라 비결정성입니다. 논문에는 판정자 정확도가 하나도 없어 "정확도가 비슷한 모델이 20배 차이"는 근거가 없습니다.

![정책에 따른 PIS 순서](images/own_pis_policy_rank.png)

같은 정책의 재수집은 순서가 유지되지만(DeepSeek PIS 0.28 → 0.48로 움직임), 둘째 정책에서는 DeepSeek이 3위에서 1위(0.66)가 되고 판정자 서열의 정책 간 Spearman이 0.4입니다. PIS는 판정자의 성질이 아니라 (판정자, 정책) 쌍의 성질입니다.

## 순위 식별 이론과의 관계

정답 없는 LLM 판정으로 후보 순위를 매길 때 이진 점수의 순위가 식별되려면 판정자 혼동 행렬이 후보에 걸쳐 같아야 합니다(이 저장소의 `simplex_judges` 분석). 같은 문구를 모든 후보에 쓰면 문구는 판정 수준만 옮기고 순위는 보존됩니다. 문구가 후보와 상호작용하면 혼동 행렬 원소가 ε만큼 움직일 때 참 비율 차가 2ε/J 이내인 두 후보의 순서가 뒤집힐 수 있고, 이 논문의 문구 효과 ε는 1–9%p입니다. 이 논문은 후보 순위를 측정하지 않았으므로 "정리를 깬다"가 아니라 "후보마다 다른 문구를 쓰는 설계에서는 불변성을 기본값으로 둘 수 없다"가 정확합니다.

## 완화책과 한계

논문이 실험으로 검증한 완화책은 없습니다. 재실행 6회는 지터 추정만 안정화하고, 판정자 앙상블의 상계(부록 B.7)는 U_rate 비중을 확률로 잘못 대입했습니다(확률로 쓰면 약 1.6%이나 조건부 독립이 우연 수준과 구별되지 않음). Judge Card는 설정·지터를 공개하는 보고 양식으로 유용하지만 정확도 열이 없습니다. 공식 저장소에는 판정 로그, 원시 API 응답, 마스터 표, GEE·Fisher·BCa 코드가 없어(체크리스트 5번은 공개했다고 씀) 짝 검정과 군집 분석을 외부에서 재현할 수 없습니다.

## 재실행

```bash
# 이 폴더에서. 공식 저장소(MIT, 13 MB, 커밋 f23bcc06)를 받아 정적으로만 사용
git clone --depth 1 https://github.com/wengshihao/policy-invariance-judge repo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/rewrites_audit.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문은 arXiv CC BY 4.0이지만 논문의 그림에는 모두 제3자 로고가 들어 있어 이 글과 노트에는 논문 그림을 넣지 않았고 그래프는 모두 직접 그렸습니다. 공식 저장소는 MIT입니다. 재작성 정책과 주석 기록은 재배포하지 않고 위 명령으로 받습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Are LLM Safety Judges Policy-Invariant? A Three-Principle Stress-Test (arXiv:2605.06161)](analysis/01_paper_analysis.md)
- [02. 계보, 가까운 대안, 이 저장소와의 관계](analysis/02_prior_work.md)
- [03. 검산과 재계산](analysis/03_analysis.md)
- [04. 공식 코드와 논문의 대조 (정적)](analysis/04_code_verification.md)
