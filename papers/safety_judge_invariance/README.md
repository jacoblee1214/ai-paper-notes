# Are LLM Safety Judges Policy-Invariant? (arXiv:2605.06161, NeurIPS 2026 E&D 스포트라이트) 분석 노트

*Are LLM Safety Judges Policy-Invariant? A Three-Principle Stress-Test*(arXiv v2)의 표와 시험 설계를 논문 인쇄값과 저자가 공개한 재작성 정책 500건·사람 equivalence 주석 1,500쌍(`wengshihao/policy-invariance-judge`, 커밋 `f23bcc06`, MIT)으로 다시 계산했습니다. 재작성 텍스트 다양성과 길이, 사람 주석의 κ, 표 3의 엄격→관대 flip과 사람 라벨의 관계, 판정자 간 차이의 짝지은 검정 가능 범위(McNemar 최선·최악)와 Holm, 표 8 셀의 유의성, Δflip 추정량의 편향, PIS의 상수 판정자·척도·정책 의존성을 점검했습니다. 모델 호출, 공식 코드 실행, 설치는 하지 않았습니다. 논문 그림은 제3자 로고가 있어 넣지 않았고 그래프는 모두 우리가 그렸습니다. 원문은 `https://arxiv.org/abs/2605.06161`에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표(스크립트에 전사)와 공개 재작성·주석 JSON이고 수 초(최대 RSS 12 MB) 안에 돕니다.
- **판정 로그, 원시 API 응답, 마스터 표(항목 ID)가 공개 저장소에 없어** 표 2–4, 8–13을 다시 만들거나 짝지은 판정자 간 검정과 문항 군집 분석을 하지 못했습니다. 둘째 정책, ATBench, GPT-5.6-sol의 재작성·판정도 공개되지 않았습니다.
- **재현하려면** 같은 프로토콜을 판정자 API로 다시 돌리거나 저자에게 판정 로그를 받아야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 세 원칙과 지표, 시험 설계, 결과, 판본, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 관련 분석, 공식 저장소 표, 학회 |
| `analysis/03_analysis.md` | 재작성·주석 감사, 원칙 1·2·3 재계산, McNemar 범위와 Holm, 추정량 편향, PIS, 순위 식별 조건 연결, 완화책 |
| `analysis/04_code_verification.md` | 공식 코드 정적 대조 D1–D16 |
| `analysis/rewrites_audit.py`, `recompute.py`, `plot_figures.py`와 `*_results.json` | 재작성·주석 감사, 표 재계산, 그래프 |
| `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
# 이 폴더에서. numpy, scipy, matplotlib 필요 (rewrites_audit.py는 표준 라이브러리만)
git clone --depth 1 https://github.com/wengshihao/policy-invariance-judge repo   # 커밋 f23bcc06, 실행하지 않음
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/rewrites_audit.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

표 2–4, 8–12, 15–21의 입력은 `recompute.py` 안에 전사되어 있고 논문 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이지만 논문의 그림에는 OpenAI·Anthropic·DeepSeek·Google 로고가 있어 넣지 않았습니다. 공식 저장소는 MIT이고 재작성 정책과 주석 기록은 재배포하지 않고 위 명령으로 받습니다.
