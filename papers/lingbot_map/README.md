# LingBot-Map (arXiv:2604.14141) 분석 노트

*LingBot-Map: Geometric Context Transformer for Streaming 3D Reconstruction*(Chen, Gao, Zhang 외, Robbyant, ECCV 2026 구두)의 **인쇄된 표를 다시 계산**하고, v1·v2 대 v3의 수치 변화를 비교하고, 공식 저장소(github.com/robbyant/lingbot-map, 커밋 238d9d7)를 **정적으로만** 읽어 논문과 대조한 자료입니다. **모델 추론, 설치, 체크포인트 다운로드, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v3(2026-09-08, 기술 보고서 판)입니다. 논문은 arXiv CC BY 4.0이고 PDF에 회사·출판사 저작권 고지가 없어 도식인 그림 3만 실었습니다(실제 이미지와 점군이 든 그림은 제외). 원문은 arxiv.org/abs/2604.14141(v3)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장별 근거 위치, 판본(v1-v3, ECCV) |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표(라이선스, 별, 마지막 push) |
| `analysis/03_analysis.md` | 판 사이 수치 변화, 표 재계산, 기준선 공정성, 시퀀스 수와 부호 검정 필요조건, 긴 시퀀스 주장의 범위, KV 캐시 산술 |
| `analysis/04_code_verification.md` | 논문 대 코드 일치 K1-K8, 차이 D1-D11, 주장 검증 C1-C9 |
| `analysis/recompute.py`, `*_results.json` | 표 2-9 재계산, 판 비교, 복잡도·KV 캐시 산술, 부호 검정 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장과 논문 그림 3 |

## 재실행

입력 파일이 필요 없습니다. 표에 인쇄된 숫자와 공개 설정 값만 씁니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 20 MB 이하입니다(numpy, matplotlib 필요). 난수는 쓰지 않고 시뮬레이션은 없습니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0입니다. 공식 코드는 Apache-2.0이며 이 폴더에는 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표와 공개 코드·README에서 읽은 내용을 바탕으로 다시 계산한 것이며 원문 PDF는 포함하지 않습니다. 논문 그림 3은 CC BY 4.0에 따라 출처(arXiv:2604.14141v3)를 밝히고 실었습니다.
