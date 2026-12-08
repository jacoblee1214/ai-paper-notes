# Lost in Simulation (arXiv:2601.17087, ACL 2026) 분석 노트

*Lost in Simulation: LLM-Simulated Users are Unreliable Proxies for Human Users in Agentic Evaluations*(Anthology 판, 2026.acl-long.2192)의 사용자 연구를 다시 계산한 자료입니다. 저자가 자료를 공개하지 않아(공식 저장소는 README 한 장) 논문 그림 2-4(벡터)에서 막대 높이와 오차 막대를 읽어 54칸 중 53칸의 (성공 수, 완료 수)를 유일하게 복원했고, 표 2·3·7을 소수 첫째 자리까지 재현한 뒤 Wilson·부트스트랩·Holm·로지스틱 회귀·정확 분포 영점으로 주장을 검증했습니다. 모델 호출, 에이전트 실행, 설치는 하지 않았고 사람 발화는 옮기지 않았습니다. 분석한 Anthology PDF에 ACL 저작권 고지가 있어 논문 그림과 원문 PDF는 넣지 않았고 그래프는 모두 우리가 그렸습니다(논문은 arXiv:2601.17087 또는 aclanthology.org/2026.acl-long.2192에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **공식 자료가 없습니다.** 저장소(`preethiseshadri518/lost-in-simulation`)는 README 한 장이라 대화·프롬프트·구간 정의 기록을 받을 수 없습니다. 참가자·과제 군집은 직접 추정하지 못했고 설계효과 민감도(ρ)로만 처리했습니다.
- **재계산은 numpy·scipy로 2초 안에, 메모리 13 MB 이하로 돕니다.** 모델 호출과 참가자 모집이 필요한 재현은 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 사용자 연구 설계, 지표, 통계, 결과, 판본 비교, 한계 |
| `analysis/02_prior_work.md` | 계보, 이 저장소의 다른 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 칸 수 복원과 표 재현, 부호 있는 편향, 선택 영점, 집단 비교, 순위, 사용자 모델, 대화 행동, 오류 귀속, 개입 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14와 자료 대조 D1-D3 |
| `analysis/extract_fig_points.py`, `counts.py`, `fig_points.json` | 그림 2-4 벡터에서 막대와 오차 막대를 읽고 (k, n)을 복원 |
| `analysis/recompute.py`, `recompute_results.json` | 모든 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
# 이 폴더에서. numpy, scipy, matplotlib 필요. extract_fig_points.py는 pdftocairo가 필요하고
# 분석한 PDF(aclanthology.org/2026.acl-long.2192.pdf)를 직접 받아 첫째 인자로 준다.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/extract_fig_points.py 2026.acl-long.2192.pdf analysis/fig_points.json
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

`fig_points.json`이 이미 들어 있어 PDF 없이도 `recompute.py`부터 돌 수 있습니다. 표 4-6, 표 8의 인쇄값은 `recompute.py` 안에 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

- 논문은 arXiv CC BY 4.0이나 분석한 Anthology PDF 표지에 ACL 저작권 고지가 있어 이 폴더에는 논문 그림과 PDF를 넣지 않았습니다.
- 영점 계산의 사전은 공개 τ-bench retail 궤적(gpt-4o, 115과제 x 4시행)의 과제별 성공 수 분포 [22, 18, 9, 22, 44]를 스크립트에 상수로 옮겼습니다.
