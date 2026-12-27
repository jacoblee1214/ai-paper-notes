# Nemotron-CC (arXiv:2412.02595) 분석 노트

Su 외(NVIDIA, ACL 2025 본회의)를 검증 모드로 분석한 노트입니다. 데이터셋과 학습 로그를 다시 돌릴 수 없어서 논문의 표 1–10과 그림 4의 벡터 선을 다시 계산하고, 평가 표의 문항 표본 오차를 검정하고, 합성 단계의 공식 코드(NVIDIA/NeMo-Curator, Apache-2.0)를 정적으로 대조했습니다. 학습, 추론, 표본 추출, LLM API 호출, 데이터·가중치 다운로드는 없습니다.

## 검증 결과 (요약)

- HQ 부분집합의 MMLU +5.6, 평균 +3.1은 표 5와 일치하지만 이득의 94%가 객관식 지식 과제 5개(MMLU, CSQA, ARC-E, ARC-C, OBQA)에서 옵니다(문항 SE만, 시드 제외).
- Diverse QA의 "합성 499.5B"는 §2.3과 공식 코드에서 원문 + 질문-답 이어 붙임이고 표 3의 확장 배율 1.107과 맞아, 질문-답은 최소 48B(HQ 1.05T의 4.6%)입니다.
- 1T 실험은 어느 데이터셋도 반복하지 않고(0.12-0.73에폭), 15T 실험에는 같은 지평의 대조 학습이 없습니다. 표 6에서 분명한 것은 MMLU +5.0(z 9.0)뿐이고 평균 +0.54는 z 0.97입니다.
- "Avg" 열의 과제 집합이 표마다 다릅니다(표 5·6은 10개, 표 9는 MMLU 제외 9개, 표 10은 Winogrande 제외 9개). 표 9의 앙상블 1위는 SIQA 두 칸(33.9, 34.3)에 의존합니다.
- 합성 비용(하한 약 1.1e23 FLOPs)은 8B 1T 학습의 2.3배, 15T 학습의 15%이고 비교에 들어 있지 않습니다. 앙상블·버킷팅 코드는 확인한 범위에 없고 그림 4는 5등급의 아래쪽 경계를 보여 주지 않습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 문항 SE 검정, 평균 정의 탐색, 반복·비용 산술, 그림 4 읽기 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1-D12, 주장 검증 C1-C9 |
| `analysis/nemotron_checks.py`, `nemotron_checks_results.json` | 모든 표 재계산과 결과(표준 라이브러리) |
| `analysis/read_fig4.py`, `fig4_reads.json` | 그림 4의 벡터 선에서 읽은 값 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 1, 3, 4와 직접 그린 그래프 |

## 재실행

```bash
python3 analysis/nemotron_checks.py      # nemotron_checks_results.json, 표준 라이브러리, 1초 미만
python3 analysis/plot_figs.py            # report/figures/own_*.png (matplotlib)
# 그림 4 읽기는 Anthology PDF가 필요하다
mkdir -p paper && curl -L -o paper/anthology.pdf https://aclanthology.org/2025.acl-long.123.pdf
python3 analysis/read_fig4.py            # pymupdf
```

## 출처와 라이선스

논문은 ACL Anthology가 CC BY 4.0으로 배포합니다(aclanthology.org/2025.acl-long.123). 그림 1, 3, 4는 차트와 도식이고 출처를 캡션에 적었습니다. 공식 코드(NVIDIA/NeMo-Curator)는 Apache-2.0이고 이 노트에 포함하지 않았습니다.
