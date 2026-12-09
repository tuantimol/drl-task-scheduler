"""Build ``Full_Benchmark_V5_vs_Baselines.ipynb``: one self-contained Kaggle/Colab notebook
that runs V5 and every baseline on the notebook (paper-reproduction) benchmark.

    python hybrid_optimization/notebooks/build_full_benchmark_notebook.py

The notebook embeds the ``hybrid_optimization`` package source, the V3 checkpoints that
V3/V4 need, and (optionally used) the trained checkpoints behind the local results.
"""

import base64
import io
import json
import zipfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent
OUT = Path(__file__).with_name("Full_Benchmark_V5_vs_Baselines.ipynb")

TRAINED_DIRS = ["checkpoints/paper_benchmark/proposed_notebook",
                "checkpoints/paper_benchmark/drl_nsla",
                "checkpoints/paper_benchmark/v5_noreserve_500ep",
                "checkpoints/v5_500ep"]


def _zip(paths):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(paths):
            z.write(p, p.relative_to(REPO).as_posix())
    return base64.encodebytes(buf.getvalue()).decode()


def code_bundle():
    files = list(PKG.glob("*.py"))
    files += [PKG / "checkpoints" / "v3_model.pt"]
    files += list((PKG / "checkpoints" / "multi_seed").glob("seed_*/v3_model.pt"))
    return _zip(files)


def trained_bundle():
    files = [f for d in TRAINED_DIRS for f in (PKG / d).rglob("*")
             if f.suffix in (".pt", ".json")]
    return _zip(files)


def local_reference():
    import pandas as pd
    s = pd.read_csv(PKG / "docs" / "results" / "paper_benchmark" / "summary_all_blocks.csv")
    cols = ["SLA_Violation_pct", "Latency_ms", "Energy_J", "Completion_pct", "Cumulative_Reward"]
    return {r.Method: [round(float(r[c]), 4) for c in cols] for _, r in s.iterrows()}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def build():
    cells = [
        md("""
# V5 vs baseline trên benchmark tái lập bài báo (Kaggle / Colab)

Notebook tự chứa, chạy lại **toàn bộ** thí nghiệm của báo cáo `RESEARCH_RESULTS_PAPER_BENCHMARK.md`:
FIFO, Round Robin, EAG, Least Queue, SLA Heuristic, Best Cost-only, Proposed SLA-DRL (mã notebook, 10 seed),
DRL-NSLA (5 seed), V3/V4, V5 Reserved Afterstate DRL (10 seed) và hai ablation của V5, trên giao thức
`evaluate()` của notebook gốc (4 khối seed 1000/1100/1200/1300 × 30 episode × 4.080 task), cộng kịch bản tải và burst,
rồi chạy kiểm định thống kê (Welch + Holm) và vẽ 4 hình.

Gói `hybrid_optimization` (mã nguồn + checkpoint V3 dùng cho V3/V4) được nhúng sẵn trong notebook: **không cần upload hay internet**.

**Cách chạy**
1. Kaggle: *File → Import Notebook*, Settings → Accelerator **None** (chỉ dùng CPU). Colab: *File → Upload notebook*, runtime CPU.
2. Chạy `MODE = 'QUICK'` trước (~3–5 phút) để kiểm tra, sau đó `MODE = 'FULL'`.
3. Trên Kaggle, FULL nên chạy bằng **Save Version → Save & Run All** để phiên chạy tiếp khi đóng trình duyệt.

**Hai cách lấy model (`CHECKPOINTS`)**
* `'shipped'` – dùng đúng các checkpoint đã huấn luyện ở máy local → đánh giá ra **cùng số liệu** với báo cáo (sai khác chỉ ở chữ số làm tròn). FULL ≈ 50–70 phút trên 4 CPU Kaggle, ≈ 2 giờ trên 2 CPU Colab.
* `'retrain'` – huấn luyện lại từ đầu Proposed, DRL-NSLA, V5 và V5 ablation rồi đánh giá. PyTorch không tất định giữa các máy nên từng seed sẽ khác, nhưng trung bình 10 seed phải nằm trong khoảng tin cậy của báo cáo. Thêm ≈ 30–45 phút.

Kết quả: bảng ở cuối notebook (so cột-đối-cột với số local) và file `paper_benchmark_results.zip` trong Output.
"""),
        code("""
MODE = 'QUICK'          # 'QUICK' (kiểm tra kỹ thuật) | 'FULL' (đúng thí nghiệm của báo cáo)
CHECKPOINTS = 'shipped' # 'shipped' (tái lập đúng số local) | 'retrain' (huấn luyện lại từ đầu)

import os, sys, pathlib
WORKDIR = pathlib.Path('/kaggle/working') if pathlib.Path('/kaggle/working').exists() else \\
          pathlib.Path('/content') if pathlib.Path('/content').exists() else pathlib.Path.cwd()
WORKERS = max(1, os.cpu_count() or 2)
os.chdir(WORKDIR)
print('workdir', WORKDIR, '| CPUs', WORKERS, '| MODE', MODE, '| CHECKPOINTS', CHECKPOINTS)
"""),
        md("## 1. Giải nén gói `hybrid_optimization` (mã nguồn + checkpoint V3)"),
        code("CODE_BUNDLE = '''\n" + code_bundle() + "'''\n" + """
import base64, io, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_BUNDLE))).extractall(WORKDIR)
del CODE_BUNDLE
print(sorted(p.name for p in (WORKDIR / 'hybrid_optimization').glob('*.py')))
"""),
        md("## 2. Checkpoint đã huấn luyện ở local (chỉ dùng khi `CHECKPOINTS = 'shipped'`)"),
        code("TRAINED_BUNDLE = '''\n" + trained_bundle() + "'''\n" + """
if CHECKPOINTS == 'shipped' and MODE == 'FULL':
    zipfile.ZipFile(io.BytesIO(base64.b64decode(TRAINED_BUNDLE))).extractall(WORKDIR)
    print('shipped checkpoints extracted')
else:
    print('not extracted: models will be trained in the next step')
del TRAINED_BUNDLE
"""),
        md("""
## 3. Chạy toàn bộ pipeline: train → evaluate → analyze
Có resume: chạy lại ô này sẽ bỏ qua checkpoint và kết quả đã có.
"""),
        code("""
import subprocess, time
cmd = [sys.executable, '-u', '-m', 'hybrid_optimization.run_paper_benchmark',
       '--stage', 'all', '--workers', str(WORKERS)] + (['--quick'] if MODE == 'QUICK' else [])
env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
t0 = time.time()
proc = subprocess.Popen(cmd, cwd=WORKDIR, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end='')
assert proc.wait() == 0, 'pipeline failed: xem log phía trên'
print(f'\\nxong sau {(time.time() - t0) / 60:.1f} phút')
"""),
        md("## 4. Kết quả và đối chiếu với số liệu local"),
        code("LOCAL = " + json.dumps(local_reference(), indent=1, ensure_ascii=False) + """
# Method -> [SLA %, latency ms, energy J, completion %, cumulative reward], 4 khối test, trung bình theo seed

import pandas as pd
pd.set_option('display.width', 200)
RES = WORKDIR / 'hybrid_optimization' / ('runs/paper_benchmark_quick/results' if MODE == 'QUICK'
                                         else 'docs/results/paper_benchmark')
label = 'block1000' if MODE == 'QUICK' else 'all_blocks'
s = pd.read_csv(RES / f'summary_{label}.csv')
cols = ['SLA_Violation_pct', 'Latency_ms', 'Energy_J', 'Completion_pct', 'Cumulative_Reward']
view = s[['Method', 'N_seeds'] + cols].copy()
if MODE == 'FULL':
    view['SLA_local'] = view.Method.map(lambda m: LOCAL.get(m, [None])[0])
    view['SLA_diff_vs_local'] = view.SLA_Violation_pct - view.SLA_local
display(view.round(4))
display(pd.read_csv(RES / f'verdicts_{label}.csv').round(4))
if MODE == 'QUICK':
    print('QUICK chỉ kiểm tra kỹ thuật (model nhỏ, 3 episode × 1000 task): số liệu KHÔNG so được với báo cáo.')
"""),
        code("""
# Kiểm tra tái lập notebook gốc (khối 1000): baseline tất định phải ra đúng số notebook in.
if MODE == 'FULL':
    from hybrid_optimization.paper_benchmark import NOTEBOOK_REFERENCE
    b = pd.read_csv(RES / 'summary_block1000.csv').set_index('Method')
    for m, ref in NOTEBOOK_REFERENCE.items():
        if m in b.index:
            print(f'{m:30s} notebook {ref[0]:6.2f} %   chạy lại {b.loc[m, "SLA_Violation_pct"]:6.3f} %')
    display(pd.read_csv(RES / 'summary_load.csv').pivot(index='Method', columns='Scenario',
            values='SLA_Violation_pct_mean').round(3))
    display(pd.read_csv(RES / 'summary_burst.csv').pivot(index='Method', columns='Scenario',
            values='SLA_Violation_pct_mean').round(3))
"""),
        md("## 5. Hình (chỉ ở FULL) và đóng gói kết quả"),
        code("""
import shutil
if MODE == 'FULL':
    (WORKDIR / 'hybrid_optimization' / 'docs' / 'figures').mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'hybrid_optimization.plot_paper_benchmark'], cwd=WORKDIR, check=True)
    from IPython.display import Image, display as show
    for f in sorted((WORKDIR / 'hybrid_optimization' / 'docs' / 'figures').glob('PB_*.png')):
        print(f.name); show(Image(filename=str(f)))
print(shutil.make_archive(str(WORKDIR / 'paper_benchmark_results'), 'zip', RES))
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    build()
