# 01. 논문 분석: Judging LLM-as-a-Judge: Concerning Rubric Artifacts in LLM-based Automated Text Generation Evaluation (arXiv:2609.02942)

분석 판은 ACL Anthology PDF(EMNLP 2026 본회의 `2026.emnlp-main.2612`, 쪽 59341–59352, 12쪽)입니다. 서술은 논문의 쪽·절·표·그림 번호를 그대로 따르고, 우리 재계산은 `03`에 있습니다.

## 1. 문제

LLM 판정자(LLM-as-a-Judge) 파이프라인은 "판정은 후보 응답을 루브릭에 비춰 추론한 결과"라고 가정합니다(초록, §1). 저자들은 이 가정을 **루브릭 문구만으로 판정자 출력을 예측할 수 있는가**로 시험합니다(§3). 형식은 p(y | r, z, x)에서 y가 r만으로 예측되면 안 된다는 것이고, 귀무를 p(y | r) ≈ 0.5로 둡니다(§3 "Formulation"). 실제로는 p(y | r) > 0.5(균형 정확도 기준)임을 보이는 것이 주 실험입니다. 저자는 "인과를 세우지 않았다"고 한계에 적습니다(§5.4, §7).

## 2. 방법 (§3–§5, 부록 A–F)

| 요소 | 내용 | 근거 |
|---|---|---|
| 데이터 | HealthBench(Arora 외 2025)의 Eval 변형(약 43k 루브릭)과 Hard 변형(약 11k), ResearchRubrics(Sharma 외 2026, 약 2.5k). "5k 대화" | §4.1 |
| 판정자 | **Qwen2.5-7B-Instruct 한 개.** 루브릭 충족 여부 Yes/No를 이진 라벨(0/1)로 냄 | §4.1 "Probing Dataset" |
| 후보 응답 생성기 | Llama-3.1-8B-Instruct, MMed-Llama-3-8B(MedLLaMA), gemma-7b-it, MedGemma-1.5-4b-it. 온도 1.0, 반복 페널티 1.15, top-p 0.95 | §4.1, 표 1 |
| 코호트 | 응답 생성기 4개 × {Eval, Hard} = 8개(HealthBench), 생성기 2개(Gemma, LLaMA) × ResearchRubrics. 표·그림의 "Model" 열은 **판정자가 아니라 응답 생성기**입니다 | §4.1, 표 2 |
| 예측기(프로브) | **분류기.** 주 실험은 PubMedBERT 미세조정, 입력은 루브릭 문구만. 대조로 BERT, RoBERTa, DeBERTa-v3(표 3), TF-IDF + 로지스틱 회귀·나이브 베이즈(그림 8) | §4.1, 부록 B, D.1 |
| 분할 | 80/20 훈련·테스트, 훈련 쪽에서 5겹 교차검증. 클래스 불균형은 가중 분류(WC)와 균형 부분표집(BS)으로 처리 | §4.1, 부록 C.1, 그림 3 |
| 구간 | 홀드아웃 부트스트랩 10,000회(표 2) | 부록 C.2 |
| 일반화 | Eval→Hard, Hard→Eval 교차 데이터셋(그림 9), ResearchRubrics | §4.3, 부록 C.3 |
| 반사실 1 | 응답 섭동: 500개 대화에서 루브릭 하나씩, Mistral-7B가 만족/위반 응답을 만들고 Qwen이 판정. 유효 493쌍 | §5.1, 부록 E.1 |
| 반사실 2 | 루브릭 섭동: 1,000개 대화, Gemma·LLaMA 응답, Mistral-7B가 뒤집은 루브릭을 만들고 같은 응답을 판정 | §5.2, 부록 E.2 |
| 의미 분석 | UMAP(그림 6), 어휘 단서(그림 10–11), 단어 수(그림 12), BERTopic(그림 13) | §5.3, 부록 F |

특징: 판정자는 한 개이고 소형(7B)이며 사람 라벨이 어디에도 없습니다. 후보 응답도 7–8B급 모델의 것입니다. 온도 1.0이 "모든 질의"에 적용되었다고 표 1이 적어 판정 호출도 샘플링일 가능성이 있으나 판정 설정은 따로 적혀 있지 않습니다.

## 3. 결과

- **프로브 성능(표 2, 그림 3).** 홀드아웃 균형 정확도(BAcc): Gemma 0.801, LLaMA 0.817, MedGemma 0.867, MedLLaMA 0.881. 정확도 0.826–0.900. 5겹 평균과 홀드아웃 값이 20개 칸 모두 같은 숫자로 인쇄됩니다(`03` §3).
- **교차 데이터셋(그림 9).** 분할 안 BAcc 약 0.73–0.83, Eval→Hard는 분할 안과 같거나 약간 높고(+0.01–0.02), Hard→Eval은 0.05–0.08 낮습니다(우리 막대 읽기). 그림 9 소제목이 "Response + Rubric"입니다(`03` §6).
- **아키텍처 대조(표 3).** PubMedBERT가 가장 좋고 BERT·RoBERTa·DeBERTa는 약간 낮음(Gemma 정확도 84.6–86.5 등).
- **응답 섭동(표 5).** 기대한 뒤집기 186/493 = 37.7%, 반대 방향 뒤집기 88(17.8%), 만족 응답에도 위반 응답에도 "충족" 107(21.7%), 둘 다 "미충족" 112(22.7%). 일관성 실패율 62.3%.
- **루브릭 섭동(표 6).** 기대한 뒤집기 Gemma 16.8%, LLaMA 32.2%. 고착 "미충족" 82.4%·64.7%.
- **의미 분석.** "fail, pass, not"이 라벨 0 루브릭에 더 많고(그림 10), 라벨 0 루브릭이 더 깁니다(그림 12). 저자는 이를 "실패 지향 언어가 더 구별된다"로 읽습니다(§F.1).

## 4. 저자의 결론과 한계 (§5.4, §6, §7)

- 결론: 루브릭 텍스트가 판정자 출력과 상관된 신호를 담는다. "벤치마크는 복원 가능한 루브릭 사전(prior)을 없애는 것을 목표로 해야 한다"(§6).
- 한계(§7): 두 벤치마크만, 이진 형식, 소수의 프로빙 방법, 인과 미확립.
- 코드: 각주 1이 "Code available here: Repository Link"이고 PDF에 실제 링크가 없습니다. arXiv v1에도 같은 자리표시자입니다. 데이터·판정 결과 파일 공개 여부는 논문에 없습니다.

## 5. 판본과 학회

| 항목 | 내용 |
|---|---|
| arXiv | **v1 하나뿐**(2026-08-31). abs 페이지 "Submitted on 31 Aug 2026 [v1]", Comments "Accepted for publication at EMNLP 2026. 5 pages, 6 figures". v2·v3 PDF 주소는 abs가 아닌 HTML을 돌려줌. 제목은 v1과 Anthology가 같습니다 |
| Anthology | `2026.emnlp-main.2612`, 쪽 59341–59352, 2026-10, 부다페스트, DOI 10.18653/2026.emnlp-main.2612. 저자 4명(Bagaria, Sundaram, Krishnan, Ravindran, IIT Madras CeRAI·WSAI) |
| 분석 판 | Anthology PDF(더 늦은 판, 2026-10). arXiv v1은 `.scratch/`에만 둠 |
| 두 판의 차이 | 단어 단위 비교에서 **수치·표·그림 번호가 같음.** 달라진 것은 문구뿐: 맺음말에서 Anthology는 "these analyses confirm the robustness"로 쓰고 arXiv는 "provide complementary checks on"; arXiv 그림 4 캡션의 "indicating that the judge often fails to track…" 문장이 Anthology에서 삭제됨; 수치 변경 없음. 두 판 모두 5.1 절의 "stickiness 39.6%"(식 (2)와 표 5의 산술이 맞지 않음, `03` §4)를 그대로 가짐 |
| 학회 | EMNLP 2026 본회의. 공식 목록(Anthology)에서 제목과 저자를 확인(2026-12-08), reading_list 14절의 2026-12-05 기록과 같음. 장·단 구분은 Anthology에 없고 arXiv Comments가 "5 pages"(본문, 참고문헌과 부록 제외)라 짧은 논문으로 보이나 확정 표기는 하지 않음 |
| 라이선스 | arXiv abs는 CC BY 4.0. Anthology PDF 첫 쪽에 "©2026 Association for Computational Linguistics". 분석 판이 Anthology이므로 **논문 그림은 게시하지 않음**(`README`) |

## 6. 이 논문이 실제로 보인 것과 보이지 않은 것

보인 것: (1) 특정 소형 판정자(Qwen2.5-7B)의 이진 판정이 루브릭 문구에서 균형 정확도 0.7–0.9로 예측된다(홀드아웃, 분할 방식 미서술). (2) 같은 판정자는 응답을 뒤집은 쌍에 약하게만(우리 계산 J 0.20) 반응한다. (3) 루브릭을 뒤집어도 판정이 독립 판정만큼만 달라진다(`03` §4).

보이지 않은 것: (a) 판정자가 응답이 아니라 루브릭에 끌린다는 **인과**. 타당한 판정자도 루브릭별 통과율이 다르면 루브릭만으로 예측되므로 p(y | r) ≈ 0.5는 귀무로 맞지 않습니다(`03` §5). (b) 사람 판단과의 정합이 얼마나 훼손되는가. 사람 라벨이 없습니다. (c) 프런티어 판정자에서의 크기. (d) 완화책의 효과. 시험된 완화책이 없습니다.
