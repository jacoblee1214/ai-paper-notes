"""우리 그래프: report/figures/own_form_coverage.png (matplotlib, 결과 JSON만 읽음)."""
import json
import pathlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(ROOT / "analysis" / "recompute_forms_results.json"))

for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

forms = list(R["forms"])
rows = list(R["coverage"])
val = {"N": 0, "P": 1, "Y": 2}
data = [[val[R["coverage"][r]["cells"][f]] for f in forms] for r in rows]
fig, ax = plt.subplots(figsize=(8.6, 3.6))
ax.imshow(data, cmap=ListedColormap(["#ececea", "#f2c14e", "#1f5fae"]), vmin=0, vmax=2, aspect="auto")
for i, r in enumerate(rows):
    for j, f in enumerate(forms):
        c = R["coverage"][r]["cells"][f]
        ax.text(j, i, c, ha="center", va="center", fontsize=9, color="white" if c == "Y" else "#222")
ax.set_xticks(range(len(forms)))
ax.set_xticklabels(["표 1\nAsPredicted", "표 2\n본문", "A.2\n언어 분석", "A.3\nNLP 공학", "A.5\n재현", "A.6\n자원", "A.7\n서베이", "A.8.1\n인간 평가", "A.8.2\n오류 분석"], fontsize=7)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rows, fontsize=8)
ax.set_title("사전 등록 양식이 직접 묻는 결정 항목 (Y 직접, P 가장 가까운 질문, N 없음)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_form_coverage.png", dpi=150)
print("wrote own_form_coverage.png")
