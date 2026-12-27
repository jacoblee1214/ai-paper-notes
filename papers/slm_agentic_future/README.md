# Small Language Models are the Future of Agentic AI (arXiv:2506.02153) 분석 노트

NVIDIA의 입장 논문(arXiv v3, 2026-09-22)이 인용한 SLM 근거 8건을 원 출처 PDF·블로그와 대조하고, 비용 배수와 사례 연구 비율을 다시 계산한 자료입니다. 실험이 없는 입장 논문이라 코드 대신 주장 검증(C1–C12)으로 했습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2506.02153에서 받을 수 있습니다). 모델 추론, API 호출, 설치는 하지 않았습니다.

## 요약

- 능력 인용 8건 중 문장과 수치가 그대로 맞는 것은 2건입니다(Toolformer, RETRO). 조건부 3건, 확인 안 됨 3건, xLAM-2는 다른 논문 수치입니다.
- R1-Distill-Qwen-7B는 GPT-4o 대비 5개 중 4개, Claude 3.5 Sonnet 대비 3개에서 앞서지만 승한 곳은 수학입니다. 에이전트 벤치마크 τ-bench에서 xLAM-2-8B는 GPT-4o −6.2, Claude 3.5 Sonnet −2.6에 졌습니다.
- "10–30배 싸다"는 파라미터 비로 10–25배입니다. 사례 연구 60/40/70%는 표본·판정 방법이 없는 추정이고, 맞아도 시스템 전체 절감은 1.67–3.33배 이하입니다.
- v2 → v3에서 최소-최대 프롬프팅 오인용이 정정되었습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 입장, 논증 구조, 수치 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 원 출처 대조 |
| `analysis/04_claim_verification.md` | 주장 C1–C12 |
| `analysis/claim_check.py`, `claim_check_results.json` | 재계산(표준 라이브러리, 수 초) |
| `analysis/plot_figures.py` | 그래프 두 장(matplotlib) |
| `report/figures/` | 논문 그림 1(CC BY 4.0)과 직접 그린 그래프 두 장 |

## 재실행

```bash
pip install matplotlib
python3 analysis/claim_check.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 올라와 있고 원문 PDF에 회사 저작권 고지가 없어 도식인 그림 1만 넣었습니다. 나머지 그래프는 직접 그렸습니다.
- 인용한 원 출처의 수치(DeepSeek-R1 v1 표 5, Phi-2 블로그 표 1, APIGen-MT 표)는 `claim_check.py`에 옮겨 적었습니다.
