# Flextron: Many-in-One Flexible Large Language Model (arXiv:2406.10260, ICML 2024 구두) 분석 노트

*Flextron*(Cai 외, NVIDIA)의 표 1-5와 본문 수치를 옮겨 적어 산술과 통계(문항 수 가정, 이항 표준오차, Wilson, Holm)를 점검하고, 비임베딩 파라미터와 부록 그림 14의 탐색 구조를 식으로 세고, 학습 토큰의 계산량 회계를 다시 하고, 비교 기준선 표의 출처(Sheared-LLaMA 논문)를 대조하고, 이름이 같은 후속 구현(NVIDIA/Megatron-LM `megatron/elastification`)을 정적으로 읽어 논문 서술과 대조한 자료입니다. 분석 판은 arXiv v2(2024-08-28)이고 ICML(PMLR) 판과 표 수치가 다릅니다. 모델 실행, 학습, 가중치 다운로드는 하지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2406.10260에서 받을 수 있습니다).

## 요약

- **토큰 7.63%는 계산량이 아닙니다.** 스텝마다 모델 4개를 학습해(균일 샘플링 가정) Llama2에서 계산량은 사전학습의 약 12.9%(토큰은 4.5%)이고, 89.9B 토큰은 80,000스텝 x 256 x 4096 = 83.9B와 맞지 않으며 표 4의 7.54%는 1.192T를 분모로 한 값입니다.
- **표 1의 6개 평균 우위는 MMLU에서만 나옵니다.** MMLU를 빼면 Flextron-Llama2 Dynamic-0.5x(3.4B)가 Sheared-LLaMA-2.7B(2.5B)보다 2.4점 낮고, Sheared 행은 그 논문의 수치를 옮긴 것이며 같은 모델의 LAMBADA가 파이프라인에 따라 6-15점 달라집니다.
- **동적(토큰별) 라우터는 정적보다 36칸 중 30칸에서 높지만** 평균 차는 +0.35에서 +1.37점이고 Holm 유의는 2칸이며 지연 이득은 측정되지 않았습니다.
- **탄력 학습이 전체 모델을 깎을 수 있습니다.** GPT3-8B Full은 MMLU -4.8, HellaSwag -1.8점(Holm 유의). v2는 Flextron-Llama2의 MMLU만 +2.1에서 +9.4점 바꿨고 이유는 논문에 없습니다.
- 논문 구현(대리 모델, 토큰별 라우팅, 지연 LUT)의 공개 코드는 없고, Megatron-LM의 `megatron/elastification`은 하이브리드 후속 틀입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 판 비교, 문제, 방법(식 번호, 라우터 정체), 설정, 주장 목록, 한계 |
| `analysis/02_prior_work.md` | 계보, Flextron 대 Minitron 대 Star Elastic 표, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산과 표본 오차, 기준선 비교, 파라미터·토큰·지연 산술, 식 12, 표 5, 판 차이 |
| `analysis/04_code_verification.md` | 논문 대 후속 구현 D1-D7, 주장 검증 C1-C12 |
| `analysis/recompute.py`, `recompute_results.json` | 표 옮겨 적기와 재계산(표준 라이브러리) |
| `analysis/nested_check.py`, `nested_check_results.json`, `fig14_arch.json` | 파라미터 공식, 그림 14 구조, 슬라이싱·재배열 항등식(numpy) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장과 논문 그림 3, 4 |

## 재실행

```bash
python3 -I analysis/recompute.py        # 표준 라이브러리, 수 초
python3 -I analysis/nested_check.py     # numpy
cd analysis && python3 -I plot_figures.py   # matplotlib
```

## 출처와 라이선스

- 논문은 arXiv에 CC0 1.0으로 올라와 있고 PDF에 회사 저작권 고지가 없어 도식과 차트 두 장(그림 3, 4)만 넣었습니다. 나머지 그래프는 직접 그렸습니다.
- 논문 표 값과 Sheared-LLaMA 논문(arXiv:2310.06694) 표 2의 일부 수치는 스크립트에 옮겨 적었습니다. 문항 수는 논문에 없어 표준 분할 크기를 가정했습니다.
- NVIDIA/Megatron-LM의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
