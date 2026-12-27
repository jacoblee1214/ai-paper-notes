# Trusting the Tool (arXiv:2610.32876) 결과 재계산 노트

ZhiHong Liu, Shuyao Gao의 *Trusting the Tool: Asymmetric Deference of LLM Vulnerability Auditors to Static-Analysis Evidence*(IEEE Access 투고 중, 학회 표기 없음)를 검증 모드로 분석한 노트입니다. 저자 저장소(`lzh0082-cloud/CODE-DETECTION`, MIT)의 집계 결과(`results/*.md`)와 주석 라벨로 표와 검정을 다시 계산했습니다. **모델 호출, 코드 실행, 설치는 하지 않았고** 코드는 정적으로만 읽었습니다. 논문의 arXiv 라이선스는 CC가 아니어서 논문 그림은 넣지 않고 표의 값에서 다시 그린 그래프 세 장만 넣었습니다. 원문 PDF와 저자 저장소의 주석 원자료(모델 답 원문 포함)는 넣지 않았습니다. 저자 저장소의 MIT 라이선스 전문은 `LICENSE-CODE-DETECTION.txt`에 있고, `analysis/trust_checks.py`에 옮겨 적은 수치는 그 저장소의 결과 요약표에서 온 것입니다.

## 검증 결과 (요약)

- 표 3과 등록 복제의 22개 대비(불일치쌍, McNemar p, 짝 차이)는 모두 재현됩니다. 표 3의 한 칸(v4-pro 거짓 경보 불일치쌍 "4 / 3")은 정확도 변화와 방향이 맞지 않는 표기 오류입니다.
- "거짓 안심이 검출을 최대 19점 낮춤"은 11구성 중 최댓값입니다. 평균 −0.09, 음수 10/11, 명목 유의 5/11, 11검정 Holm 뒤 2개(kimi-k3, glm-5.2), 이질성 Q p = 0.001.
- 방향 비대칭 A는 등록 7모델 평균 +0.164(모델 단위 t p = 0.007)이고 부호는 견고합니다. 비대칭의 64%는 안심 이동, 34%는 경보 backfire(7개 중 1개만 개별 유의)이며 크기는 C2 특이도와 Spearman 0.79(11구성, 탐색적)로 상관합니다.
- 어휘 규칙의 재현율은 거짓 안심 0.56, 거짓 경보 0.88(Fisher p = 0.017)이라 조건 간 반박 격차를 과장합니다. 주석 기반 격차는 약 0.24–0.29입니다. κ(0.82, 0.75, 0.52)는 재현됩니다.
- verify-show 시험셋 p = 0.0023은 재현되나 한 모델이고 "사전 지정"이지 등록이 아닙니다. 두 번째 모델은 +0.06(p = 0.13), 검출 가능 차이는 약 0.09입니다.
- 함수별 실행 기록은 Zenodo 보관본이라 받지 못해 프로젝트 군집 구간, C4 대 C0 비교, C5 구성별 분해는 하지 못했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계, 결과, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 재계산, 선택 효과, 비대칭·여지 점검, 완화·주석 검증 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C11, 논문 대 코드 확인 D1-D8 |
| `analysis/trust_checks.py`, `trust_checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 세 장 |
| `LICENSE-CODE-DETECTION.txt` | 저자 저장소의 MIT 라이선스 전문 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 주석 검증(6절)은 저자 저장소를 repo/ 에 받아 두어야 합니다(없으면 해당 부분이 실패합니다):
#   git clone --depth 1 https://github.com/lzh0082-cloud/CODE-DETECTION repo
python3 analysis/trust_checks.py && python3 analysis/plot_figs.py
```

CPU에서 수 초, 메모리 약 12 MB입니다(numpy, scipy, matplotlib).
