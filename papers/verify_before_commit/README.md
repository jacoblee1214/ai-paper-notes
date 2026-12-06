# Verify Before You Commit (SAVeR, arXiv:2604.08401, ACL 2026) 분석 노트

*Verify Before You Commit: Towards Faithful Reasoning in LLM Agents via Self-Auditing*(ACL Anthology 25쪽 판)의 표 1-8을 옮겨 적어 산술, 표 사이 일관성, 표본 오차(짝 없는 구간, 불일치율 가정 McNemar, Holm), 프레셰 하한을 점검한 자료입니다. 논문은 arXiv 비독점 배포 라이선스이고 Anthology PDF에 ACL 저작권 머리글이 있어 논문 그림과 원문 PDF는 넣지 않았고, 그래프는 모두 우리가 그렸습니다(논문은 https://aclanthology.org/2026.acl-long.1440/ 에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 논문 표이고 `scipy`로 수 초(최대 RSS 75 MB) 안에 돕니다.
- **공식 코드와 결과 파일이 없어** 문항 단위 짝지은 검정은 하지 못했습니다. 불일치율을 가정한 범위와 짝 없는 구간으로 대신했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 차이, 문제, 방법(식 번호), 설정·지표, 결과, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 구성 요소별 출처, 관련 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 식·정의 점검, 표 1 재검정, 호출·토큰 비교, 충실성 지표의 라벨과 순환, 프레셰 하한, 표 사이 일관성 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C10 |
| `analysis/recompute.py`, `recompute_results.json` | 표 옮겨 적기와 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
# 이 폴더의 루트에서 (scipy 필요)
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py      # analysis/recompute_results.json
cd analysis && python3 -I plot_figures.py                # matplotlib
```

`recompute.py`는 같은 폴더(`analysis/`)에 `recompute_results.json`을 씁니다.

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(arXiv abs)이고 ACL Anthology 페이지에는 CC BY 4.0 표지가 있으나 PDF에 "©2026 Association for Computational Linguistics" 머리글이 있어, 이 폴더에는 우리가 그린 그래프만 넣었습니다.
- 공식 코드는 공개되어 있지 않습니다.
