# 02. 계보와 관련 분석

## 1. 계보

- **SWE-bench**(Jimenez et al., ICLR 2024, arXiv:2310.06770): 실제 GitHub 이슈와 병합 PR 2,294문항, 채점은 FAIL_TO_PASS·PASS_TO_PASS 전부 통과. 이 논문의 대상이고 `swe_bench/`에서 분석했습니다.
- **SWE-bench Lite(300)와 Verified(500)**: 비용 절감, 주석자가 서술 부족·약한 테스트를 걸러 낸 부분집합. 이 논문은 둘 다 누출을 걸러 내지 못했다고 주장합니다(§2.3, 표 2).
- **SWE-agent**(arXiv:2405.15793): 분석 대상 에이전트. **SWE-RAG**는 SWE-bench의 BM25 검색 기준선, **AutoCodeRover**(arXiv:2404.05427)는 구조 인식 수리 에이전트.
- **EvalPlus**(Liu et al., NeurIPS 2023): HumanEval의 테스트를 자동 생성해 약한 테스트를 드러낸 선행. 이 논문의 관련 연구가 유일하게 방법을 인용합니다.
- **이후**: UTBoost(arXiv:2506.09289, ACL 2025)는 LLM이 만든 추가 테스트로 약한 테스트를 실행으로 잡음(이 저장소 폴더는 후속 분석 대상). Wang 외(`swebench_solved_issues/`)는 Verified에서 해결로 판정된 패치를 저장소 전체 테스트와 차별 테스트로 재검사. Ahmed 외(`swebench_test_overfitting/`)는 생성 테스트 통과의 거짓 통과. Liang 외(`swebench_illusion/`)는 입력 노출(암기) 층.

## 2. 이 논문이 한 것과 안 한 것

| 층 | 이 논문 | 후속·이웃 |
|---|---|---|
| 입력 노출(해법이 이슈에 있다) | 사람이 이슈·댓글을 읽어 누출 판정(251 + Lite·Verified) | `swebench_illusion`: 이슈만으로 정답 파일 맞히기 |
| 숨은 테스트의 약점 | 사람이 정답 패치와 대조해 "틀린데 통과" 판정, **실행 없음** | `swebench_solved_issues`: 저장소 전체 테스트·차별 테스트 실행; UTBoost: 추가 테스트 실행; `swebench_test_overfitting`: 생성 테스트 |
| 새 집합 | 컷오프 이후 이슈 + 누출 수작업 제거 | 시간 분할 벤치마크는 이후 다수(이 저장소 목록 밖) |

## 3. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 수집 스크립트·속성/실행 필터 | SWE-bench 공식 스크립트(§3) |
| 평가 하네스 | SWE-bench 공식 평가 스크립트(§4 step 1) |
| 모델 | SWE-RAG(SWE-bench), SWE-agent, AutoCodeRover(각 공개 코드) |
| 판정 | 저자 세 명 수작업(정답 패치 대조) |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `swe_bench/` | 대상 벤치마크. 그쪽 README는 이 논문의 12.47 → 3.97%를 "공개 수치를 정리한 것, 재현하지 않음"으로 인용. 이 분석이 그 수치를 처음 재계산·점검 |
| `swebench_solved_issues/` | 같은 질문(해결 판정이 정말 해결인가)을 **실행**으로. 7.8%(개발자 테스트 실패), 29.6%(차별 테스트 의심)와 이 논문의 31.08%(사람 판정, 약한 테스트)는 정의와 측정이 달라 같은 선에 놓지 않음 |
| `swebench_test_overfitting/` | 양방향 오류(생성 테스트가 틀린 정답도 통과시키고 맞는 정답도 떨어뜨림). 이 논문은 한 방향(통과했으나 틀림)만 셈 |
| `swebench_illusion/` | 층 0(입력 노출). 이 논문의 "해법 누출"은 이슈·댓글에 해법이 있는 문항, 그쪽은 이슈만으로 파일을 맞히는 능력. 같은 문제의 다른 측정 |

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 크기 | 비고 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2410.06992 | CC BY 4.0 (arXiv abs 확인) | 664 KB (v2) | |
| 데이터 | zenodo.org/records/13879453 | CC BY 4.0 | 9.5 MB (`swe_bench+_data.json`) | 2024-10-02 게시, 548문항 |
| 공식 코드 | 찾지 못함 | | | 논문은 SWE-bench 저장소에 병합 중이라 적음 |
| 출판본 | doi.org/10.1145/3805760.3814924 | ACM, CC BY 4.0(vor, Crossref) | | 제목·저자 일부 변경, 미열람 |
| SWE-bench 문항 구성 | HF datasets-server 통계 | | 메타데이터만 | 저장소별 수, created_at 히스토그램(2026-12-18) |
| SWE-agent v0.7.0 | github.com/SWE-agent/SWE-agent | 미확인 | 2개 파일 정적 열람 | `swe_env.py`, `run.py` |
