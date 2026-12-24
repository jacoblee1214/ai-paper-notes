# 01. 논문 분석: Chain of Thought Monitorability (arXiv:2507.11473)

분석 판은 arXiv v2(2025-12-07, 최신)다. v1은 2025-07-15이고 두 판 모두 같은 제목이다. 이 문서는 입장문(position paper)이라 실험이 없고, 그래서 04가 "주장 검증"(C1–C13)이다. 본문 7쪽, 참고문헌 4쪽, 모두 11쪽 PDF(`paper/paper.txt`)다.

## 1. 무엇인가

- **유형:** 포지션 논문. 실험, 표, 식, 코드가 없다. 그림은 Figure 1 하나(Transformer 정보 흐름 도식)다.
- **저자:** 41명, 소속 15곳(표지 기준, UK AI Security Institute, Apollo, METR, Mila, Anthropic, OpenAI, Google DeepMind, Redwood, CAIS, Truthful AI 등). 공동 제1저자 Korbak, Balesni. 시니어 Baker, Shah, Mikulik. 표지에 "Expert endorsers" 4인(Bowman, Hinton, Schulman, Sutskever).
- **단서:** 표지 각주 "The paper represents the views of the individual authors and not necessarily of their affiliated institutions."(p.1). 그래서 특정 회사나 기관의 입장으로 인용하면 안 된다.
- **학회:** 공식 목록에서 찾지 못함. `README.md` 참고.

## 2. 문제와 주장 구조

한 줄: "사람 말로 생각하는 추론 모델의 CoT를 읽으면 오작동 의도를 잡을 수 있고(기회), 이 성질은 학습·구조 선택에 따라 쉽게 깨지므로(취약), 연구자는 monitorability를 연구하고 개발자는 추적하라."

| 절 | 내용 | 성격 |
|---|---|---|
| §1 | CoT가 감시 가능한 두 이유: **필요성**(어려운 과제는 CoT로 풀어야 함)과 **성향**(필요 없어도 드러내는 경향). §1.1 필요성, §1.2 실제로 자주 감시 가능 | 이론 논거(Fig. 1, Li 외 2024) + 사례 인용 |
| §2 | 깨지는 경로 4개: RL 규모 확대에 따른 가독성 이탈, CoT 직접 감독, CoT에 가는 간접 최적화 압력, 새 구조(연속 잠재 추론) | 인용 + 추측(might, could) |
| §3 | 연구 질문 6개: 평가 방법, 어느 수준이면 의존 가능한가, 어떤 압력이 해치는가, 모델이 일부러 숨길 수 있나, 구조의 영향, 더 나은 감시기 | 연구 의제 |
| §4 | 개발자 권고 3개: 평가 개발, 시스템 카드에 결과 공개, 학습·배포 결정에 monitorability 점수 사용 | 규범 |
| §5 | 한계 4개: 필요 없을 땐 안전 증거가 못 됨, 어려운 과제도 놓칠 수 있음, 더 똑똑한 모델은 우회, CoT 보존 약속은 더 효과적 개입과 상충할 수 있음 | 자기 비판 |

## 3. 핵심 논거와 근거 위치

1. **직렬 추론은 CoT를 거친다(§1.1, Fig. 1).** "chain of serial steps of cognition must pass through the chain of thought"(p.3). Transformer에서 아래층으로 정보가 내려가는 유일한 길이 샘플링된 토큰이라는 구조 논거 + Li 외(2024)의 "CoT가 Transformer를 엄밀히 더 강력하게 한다"(표현력 결과). 이로부터 "외재화된 추론 성질"을 가정한다: "충분히 어려운 과제에서 Transformer는 CoT를 작업 기억으로 써야 하고, 기본적으로 사람이 그 CoT를 이해할 수 있다"(p.3 상자).
2. **현재 CoT가 자주 감시 가능하다(§1.2).** 보상 해킹, 스키밍, 프롬프트 주입에서 모델이 "Let's hack" 같은 말을 CoT에 쓴다(Meinke 2024, Baker 2025, Chennabasappa 2025). 정렬 위장은 CoT에 드러난다(Greenblatt 2024a). 평가의 결함을 CoT로 알아챈다(METR, Meng 2025). 이 사례들이 필요성 때문인지 성향 때문인지 모른다고 저자도 쓴다(p.4).
3. **취약하다(§2).** 아래 04의 C5–C8.
4. **충실도 평가는 monitorability의 대리일 뿐이다(§3).** 기존 충실도 평가(Lanham, Turpin, Roger, Chen)는 필요성과 성향을 가르지 못하고 단순 질의응답만 본다(p.5). 대안으로 가독성, 잠재 추론 능력, CoT의 인과적 관련성, 종단 평가를 제안한다.
5. **감시기 정확도만으로는 효과를 모른다(§3).** FPR이 높아도 재샘플링이 싸면 쓸 수 있다(Bhatt 2025). 적대자(레드팀)를 넣어야 한다.
6. **권고(§4):** 표준 평가 개발, 시스템 카드에 결과 게재("such evaluations demonstrably lack safety value" 전까지), 학습·배포 결정에 반영. 예: 구조를 바꿀지 문서화, monitorability가 떨어지면 이전 체크포인트, 과정 감독이 정렬을 크게 올리면 소폭 하락은 허용. CoT를 사용자에게 보여 줄지는 권고하지 않는다(압력이 생겨 역효과 가능).

## 4. 이 논문이 하지 않는 것

- 정량 기준: 어느 정도의 monitorability가 충분한지 수치가 없다(p.5 "it is unclear what level of monitorability is sufficient").
- 새 실험, 표본, 판정자, 통계. 모든 실증 근거는 인용이다. 그래서 검증의 핵심은 **인용된 근거가 그 문장을 실제로 받치는가**다(04).
- 참고문헌 43개 중 arXiv 주소가 있는 것 27개, 학회·저널 7개, 블로그·웹 6개, 보고서·시스템 카드 4개, 기타 없음(`03` §4). 2025년 논문이 다수이고 당시 모두 사전 인쇄본이다.

## 5. 한계 (우리 판단)

1. **"성향"과 "필요성"의 구분이 평가 가능한 형태로 주어지지 않는다.** 정의는 있으나 어떤 과제가 필요성을 만족하는지 가르는 기준이 없다(후속 연구가 이 부분을 채우려 한다, `02` §3).
2. **"기본적으로 사람이 이해할 수 있다"는 경험적 가정에 인용이 없다.** "natural language prior"(p.3)가 근거의 전부다. 같은 쪽에서 토큰이 다른 의미를 가질 가능성도 인정한다.
3. **인용 일부가 문장의 직접 증거가 아니다**(§2의 가독성 이탈, 04 C5).
4. **자기 비판은 충분히 쓰였다.** §5 첫 문단 "Care must be taken not to create a false sense of safety"는 이 논문에서 가장 인용 가치가 높은 문장 중 하나다.
5. 저자 41명의 합의문이라 문장이 여러 입장의 공통분모다. "might", "could", "we find it plausible" 같은 헤지가 많아 반증 가능한 주장이 적다.
