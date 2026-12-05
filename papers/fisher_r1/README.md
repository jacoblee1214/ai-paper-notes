# Fisher-R1 (arXiv:2608.07437, NeurIPS 2026 구두) 분석 노트

*Fisher-R1*(arXiv v2)은 개방형 가설검정 벤치마크 P-Bench(425과제)를 만들고 p값의 z 근접과 결정 일치를 보상으로 7B·14B 모델을 SFT 후 RL로 학습합니다. 논문의 표와 공개 manifest(HF `May2222/P-Bench`의 `data/manifest.parquet` 149 KB, CC BY 4.0, 이 폴더에는 복사하지 않음)로 산술 정합, 상수 정책 바닥, 표본 오차(짝 상관 가정, Holm), 이득의 출처를 다시 계산했고 공식 코드(커밋 968dd38)를 정적으로 읽어 논문과 대조했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2608.07437에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 manifest이고 스크립트는 numpy, scipy, pandas로 수 초 안에 돕니다.
- **모델별 문항별 출력이 공개되어 있지 않아** 짝지은 검정은 하지 못하고 짝 상관을 가정한 민감도로 대신했습니다.
- **재현하려면** GPU 추론, R 4.4와 R 패키지 설치, P-Bench 전체 다운로드(약 293 MB)가 필요합니다. 학습 재현(H200급 GPU, 14B 약 36시간)은 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 주장 C1-C10 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, P-Bench 구성, 상수 정책 바닥, 표본 오차, 이득의 출처, 보상과 해킹 표면 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D12, 주장 검증, 내부 불일치 I1-I7, 질문 Q1-Q10 |
| `analysis/table_data.py`, `pbench_manifest.py`, `recount_tables.py`, `significance_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://arxiv.org/pdf/2608.07437v2 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
mkdir -p data   # 저장소 루트 기준 data/
B=https://huggingface.co/datasets/May2222/P-Bench/resolve/main
curl -sL $B/data/manifest.parquet -o data/manifest.parquet && curl -sL $B/splits.json -o data/splits.json
cd analysis
python3 -I pbench_manifest.py && python3 -I recount_tables.py && python3 -I significance_check.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)이고 P-Bench는 CC BY 4.0(Hugging Face 카드)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었고 P-Bench 자료는 복사하지 않았습니다(위 재실행 명령으로 받으세요).
