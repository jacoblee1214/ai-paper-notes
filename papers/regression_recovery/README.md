# Repair-the-Repair (arXiv:2612.41320) 결과 파일 재계산 노트

Lang Hong Nguyet Anh, Ho Viet Duc Luong의 *Patch-Conditioned Regression Recovery from Partial Success in Coding Agents*(AAMAS 2027 Findings, 공식 목록 미확인)를 검증 모드로 분석한 노트입니다. 저자가 Hugging Face(`DataRepo/pcrr-artifact`)에 공개한 상태별 결과 CSV로 표와 검정을 다시 계산했습니다. **LLM 호출, SWE-bench 하니스 실행, 설치는 하지 않았고** 프롬프트와 코드는 정적으로만 읽었습니다. 논문은 CC BY 4.0이지만 PDF에 출판사 저작권 고지가 있어 논문 그림은 넣지 않고 결과 파일에서 다시 그린 그래프 세 장만 넣었습니다. 아티팩트는 라이선스 선언이 없어 데이터도 넣지 않았습니다. 원문 PDF도 넣지 않았습니다(arxiv.org/abs/2612.41320).

## 검증 결과 (요약)

- 본문 수치(6개 설정의 개수와 퍼센트, McNemar p, Gemini ΔRec +9.0%p [1.5, 17.8], 이슈 단위 상태 의존, 변경 줄 수 상관 0.20/0.11)는 모두 재현됩니다.
- Effect-Aware는 논문 설명과 달리 공개 프롬프트에서 Generic도 회귀 가능성을 말하며, 실제 처치는 정적 분석 맥락과 추론 지시입니다. 테스트 이름·정답은 어느 조건에도 없습니다.
- 조건 효과는 다중 보정 뒤 유의하지 않습니다(Gemini p 0.031, 3모델 Holm 0.094, 12검정 Holm 0.375). RRR 순증가는 5, 5, 2상태입니다.
- PASS_TO_PASS 목록이 빈 8상태가 회귀로 편입되었고 모델별 채점이 다르게 적용된 흔적이 있습니다. 같은 규칙이면 Recovery@1 범위는 11.9-20.9%입니다.
- 표적만 > 회귀만 비대칭은 무변화 편집의 기본값과 구분되지 않고, 같은 이슈의 유효 편집 쌍은 다른 이슈 쌍보다 덜 갈라집니다. 후보 58/67은 타 시스템의 공개 제출 패치입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 재계산, 짝 검정, 기준선, 오라클 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C10, 불일치 D1-D8 |
| `analysis/pcrr_checks.py`, `pcrr_checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 세 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Hugging Face DataRepo/pcrr-artifact 를 data/pcrr-artifact/ 에 받아 둘 것(파일 목록은 https://huggingface.co/api/datasets/DataRepo/pcrr-artifact)
python3 analysis/pcrr_checks.py && python3 analysis/plot_figs.py
```

CPU에서 수 초, 메모리 약 120 MB입니다(numpy, pandas, scipy, matplotlib).
