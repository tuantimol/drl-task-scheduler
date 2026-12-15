# V5 TRÊN BENCHMARK TÁI LẬP BÀI BÁO: KẾT QUẢ NHIỀU LẦN CHẠY

Bài báo gốc: Yamsani & Chenna Reddy, "SLA aware deep reinforcement learning for adaptive EdgeCloud task scheduling", Scientific Reports (2026). Benchmark chung: notebook tái lập `DRL_SLA_Task_Scheduler_Notebook_fixed (2).ipynb`. Mã chạy: `hybrid_optimization/run_paper_benchmark.py`, thống kê: `paper_stats.py`, hình: `plot_paper_benchmark.py`. Dữ liệu thô và bảng: `docs/results/paper_benchmark/`.

## 1. Tóm tắt

- Trên đúng giao thức đánh giá của notebook (30 episode × 4.080 task, seed 1000+ep) và 3 khối seed giữ riêng bổ sung, V5 (10 seed huấn luyện) đạt **SLA violation 4,358 % (SD giữa seed 0,001)**, so với **6,69 % (SD 1,87)** của Proposed SLA-DRL huấn luyện lại bằng mã notebook (10 seed): giảm **2,33 điểm %** (CI95 [−3,66; −0,99], Welch, Holm p = 0,013, Cohen's d = −1,77), độ trễ thấp hơn 35,6 %, năng lượng cao hơn 4,3 % (nằm trong biên non-inferiority +5 %).
- V5 có SLA thấp hơn có ý nghĩa thống kê so với 11/12 đối chứng (Holm p < 0,05); ngoại lệ là V3 (chỉ 3 seed, phương sai lớn, Holm p = 0,17).
- Môi trường có **ngưỡng vi phạm không thể tránh** 4,34 % (task không node nào đáp ứng được kể cả khi mọi hàng đợi trống). V5 chỉ vượt ngưỡng này **0,02 điểm %**; Proposed vượt 2,35 điểm %, SLA Heuristic vượt 0,28 điểm %.
- Ưu thế của V5 lớn nhất khi tải nặng: ở mức Severe, V5 đạt 4,80 % so với 12,09 % (Proposed), 5,54 % (SLA Heuristic); khi có burst, V5 đạt 5,45 % so với 12,83 % (Proposed), 7,25 % (SLA Heuristic).
- Đánh đổi: năng lượng/task của V5 (0,207 J) cao hơn các baseline của notebook 2,7–10,6 %; không đạt non-inferiority năng lượng so với FIFO, EAG, DRL-NSLA, Best Cost-only, V4.
- Số trong Bảng 6 của bài báo (SLA-DRL 6,3 %) chỉ dùng tham khảo: môi trường của bài báo không được công bố và notebook không tái lập được các baseline của Bảng 6 (ví dụ Round Robin 14,66 % thay vì 27,8 %).

## 2. Thiết kế thực nghiệm (khoá trước khi xem kết quả test)

### 2.1. Môi trường và giao thức

`CloudEnvironment` của notebook: 5 node (4 edge + 1 cloud), task có 3 mức ưu tiên Gold/Silver/Bronze, thành công khi latency ≤ deadline và năng lượng ≤ 0,35 J. Hàm `evaluate_notebook` sao đúng ngữ nghĩa `evaluate()` của notebook: mỗi episode đặt `random.seed`/`np.random.seed(block + ep)` và sinh task trong vòng lặp, nên mọi phương pháp gặp **cùng một chuỗi task**.

| Kịch bản | Cấu hình | Episode/seed huấn luyện |
|---|---|---|
| Main | 4 khối seed 1000 (đúng notebook), 1100, 1200, 1300; 30 episode × 4.080 task | 120 |
| Load | drain ×1,25 / 1,0 / 0,85 / 0,75 (Light/Normal/Heavy/Severe); 10 × 1.000 task | 40 |
| Burst | drain ×0,55 ở bước 201–400, so với Steady; 10 × 1.000 task | 20 |

V5 chọn tham số trên seed 9000–9005, tách rời mọi khối test.

### 2.2. Phương pháp và số lần chạy

| Phương pháp | Nguồn | Seed huấn luyện | Ngân sách huấn luyện |
|---|---|---|---|
| FIFO, Round Robin, EAG, Least Queue | cell 10 notebook | – (tất định) | – |
| Proposed SLA-DRL (notebook) | cell 7 notebook, SVRS pruning 0,7 | 0–9 | 200 ep × 200 task |
| DRL-NSLA | DQN không pruning, ẩn đặc trưng SLA, reward ±1 | 0–4 | 200 ep × 200 task |
| SLA Heuristic, Best Cost-only | `evaluate.py` | – | – |
| V3 Hybrid + Heuristic, V4 Balanced | checkpoint có sẵn | 0–2 | như đã công bố |
| Reservation only (ablation) | V5 không mạng giá trị, chỉ giữ chỗ node 3 | – | – |
| V5 w/o Reservation (ablation) | V5 bỏ giữ chỗ | 0–4 | 500 ep × 500 task × 25 env |
| **V5 Reserved Afterstate DRL** | `afterstate.py` | 0–9 | 500 ep × 500 task × 25 env |

### 2.3. Thống kê

- Đơn vị lặp: **seed huấn luyện** (trung bình theo seed trên 120 episode).
- Đối chứng học được (≥ 2 seed): Welch t-test trên trung bình theo seed. Đối chứng tất định: one-sample t-test của các seed V5 so với giá trị đối chứng.
- Kiểm định phụ ghép cặp theo workload: hiệu theo episode (n = 120), paired t-test, Wilcoxon, bootstrap CI95.
- Hiệu chỉnh Holm trong từng metric trên toàn bộ 12 đối chứng.
- **Tiêu chí outperform (khai báo trước):** SLA violation thấp hơn với Holm p < 0,05. Latency và năng lượng báo cáo kèm biên non-inferiority +5 %.

## 3. Kiểm tra tái lập notebook

| Phương pháp | Notebook in ra | Chạy lại (khối 1000) |
|---|---|---|
| FIFO | 99,61 % | 99,605 % |
| Round Robin | 14,59 % | 14,595 % |
| EAG | 55,23 % | 55,225 % |
| Least Queue | 14,59 % | 14,595 % |
| Proposed SLA-DRL | 6,65 % (1 lần chạy) | 6,72 % ± 1,85 (10 seed); khoảng 4,65–10,36 % |

Các baseline tất định khớp tới làm tròn. Proposed không thể khớp từng bit vì phép toán dấu phẩy động của PyTorch không tất định: huấn luyện lại seed 0 trùng notebook tới episode 10 rồi lệch dần, cho 4,81 %. Vì vậy Proposed được coi là một phân phối và chạy 10 seed; giá trị trung bình 6,72 % rất gần con số 6,65 % mà notebook in ra.

## 4. Kết quả chính (4 khối, 120 episode/seed)

| Phương pháp | Seed | SLA vi phạm (%) | Latency (ms) | Năng lượng (J) | Hoàn thành (%) | Reward/episode |
|---|---|---|---|---|---|---|
| SLA-DRL — Bảng 6 bài báo (tham khảo) | – | 6,30 | 63,9 | 0,270 | 94,1 | 4780 |
| FIFO | – | 99,61 | 5352,7 | 0,152 | 0,39 | −31193 |
| Round Robin | – | 14,66 | 37,94 | 0,202 | 85,34 | 3328 |
| Least Queue | – | 14,66 | 37,94 | 0,202 | 85,34 | 3328 |
| EAG | – | 55,20 | 87,93 | 0,188 | 44,80 | −4935 |
| DRL-NSLA | 5 | 33,18 ± 13,90 | 77,31 | 0,187 | 66,83 | −651 |
| Proposed SLA-DRL (notebook) | 10 | 6,69 ± 1,87 | 58,67 | 0,198 | 93,31 | 4673 |
| SLA Heuristic | – | 4,62 | 38,42 | 0,201 | 95,38 | 5132 |
| Best Cost-only | – | 4,64 | 40,48 | 0,195 | 95,36 | 5182 |
| V3 Hybrid + Heuristic | 3 | 5,33 ± 0,81 | 54,10 | 0,202 | 94,67 | 4976 |
| V4 Balanced | 3 | 4,77 ± 0,09 | 42,48 | 0,195 | 95,23 | 5166 |
| Reservation only (ablation) | – | 4,38 | 39,72 | 0,207 | 95,62 | 5114 |
| V5 w/o Reservation (ablation) | 5 | 4,60 ± 0,03 | 38,54 | 0,198 | 95,40 | 5243 |
| **V5 Reserved Afterstate DRL** | 10 | **4,358 ± 0,001** | **37,81** | 0,207 | **95,64** | 5224 |

(± = độ lệch chuẩn giữa các seed huấn luyện.)

![Năm metric chính](figures/PB_01_Main_5_Metrics.png)

### 4.1. Kiểm định V5 so với từng đối chứng (SLA violation)

| Đối chứng | Hiệu (điểm %) | CI95 | Holm p | Episode V5 tốt hơn | Outperform | Latency | Năng lượng |
|---|---|---|---|---|---|---|---|
| Proposed SLA-DRL (notebook) | −2,33 | [−3,66; −0,99] | 0,013 | 100 % | Có | −35,6 % | +4,3 % (đạt NI) |
| DRL-NSLA | −28,82 | [−46,08; −11,55] | 0,029 | 100 % | Có | −51,1 % | +10,6 % |
| Round Robin / Least Queue | −10,30 | [−10,30; −10,30] | < 10⁻³⁰ | 100 % | Có | −0,4 % | +2,7 % (đạt NI) |
| EAG | −50,84 | – | < 10⁻³⁰ | 100 % | Có | −57,0 % | +10,3 % |
| FIFO | −95,26 | – | < 10⁻³⁰ | 100 % | Có | −99,3 % | +36,1 % |
| V4 Balanced | −0,41 | [−0,63; −0,19] | 0,031 | 100 % | Có | −11,0 % | +6,3 % |
| SLA Heuristic | −0,26 | [−0,26; −0,26] | < 10⁻²⁰ | 100 % | Có | −1,6 % | +2,9 % (đạt NI) |
| Best Cost-only | −0,28 | [−0,28; −0,28] | < 10⁻²⁰ | 100 % | Có | −6,6 % | +6,2 % |
| V5 w/o Reservation | −0,24 | [−0,29; −0,20] | 0,0004 | 100 % | Có | −1,9 % | +4,4 % (đạt NI) |
| Reservation only | −0,018 | [−0,019; −0,018] | < 10⁻¹⁰ | 65 % | Có (thống kê), không đáng kể thực tế | −4,8 % | −0,2 % (đạt NI) |
| V3 Hybrid + Heuristic | −0,98 | [−2,98; +1,02] | 0,17 | 100 % | Chưa kết luận | −30,1 % | +2,7 % (đạt NI) |

Latency và năng lượng là sai khác tương đối của V5 so với đối chứng; NI = non-inferiority biên +5 %. Với đối chứng tất định, CI rất hẹp và p rất nhỏ vì 10 seed V5 gần như trùng nhau (SD 0,001); độ lớn hiệu mới là con số cần đọc.

![Phân bố theo seed](figures/PB_02_Seed_Distribution.png)

![Forest plot](figures/PB_04_Forest_SLA.png)

### 4.2. Ổn định theo khối seed và khoảng cách tới ngưỡng không thể tránh

| Khối | Ngưỡng không thể tránh | V5 | Reservation only | SLA Heuristic | Proposed (10 seed) |
|---|---|---|---|---|---|
| 1000 | 4,406 | 4,426 | 4,445 | 4,678 | 6,722 |
| 1100 | 4,386 | 4,415 | 4,431 | 4,691 | 6,734 |
| 1200 | 4,320 | 4,337 | 4,356 | 4,593 | 6,685 |
| 1300 | 4,230 | 4,254 | 4,275 | 4,506 | 6,607 |
| Vi phạm có thể tránh (TB) | 0 | **0,022** | 0,041 | 0,281 | 2,35 |

V5 đứng thấp nhất ở cả 4 khối. Phần vi phạm còn lại của V5 gần như toàn bộ là phần không lập lịch nào tránh được.

## 5. Độ nhạy theo tải và burst

| Phương pháp | Light | Normal | Heavy | Severe | Steady | Burst |
|---|---|---|---|---|---|---|
| Proposed SLA-DRL (notebook) | 5,46 | 6,56 | 8,56 | 12,09 | 6,56 | 12,83 |
| SLA Heuristic | 4,44 | 4,58 | 4,88 | 5,54 | 4,58 | 7,25 |
| V4 Balanced | 4,48 | 4,73 | 5,33 | 6,36 | 4,73 | 7,69 |
| Reservation only | 4,37 | 4,41 | 4,71 | 6,75 | 4,41 | 5,91 |
| V5 w/o Reservation | 4,51 | 4,56 | 4,64 | 5,23 | 4,56 | 6,43 |
| **V5** | **4,37** | **4,38** | **4,48** | **4,80** | **4,38** | **5,45** |

Khi tải tăng, Reservation only xuống cấp nhanh (6,75 % ở Severe) còn V5 giữ 4,80 %: mạng giá trị afterstate là thứ giúp V5 chịu tải, còn cơ chế giữ chỗ là thứ hạ vi phạm ở tải thường. Hai ablation xác nhận cả hai thành phần đều cần.

![Load và burst](figures/PB_03_Load_Burst.png)

## 6. Đặt cạnh Bảng 6 của bài báo (tham khảo, tầng B)

| Metric | SLA-DRL (Bảng 6) | Proposed tái lập (notebook, 10 seed) | V5 (10 seed) |
|---|---|---|---|
| SLA violation (%) | 6,3 | 6,69 | 4,36 |
| Latency (ms) | 63,9 | 58,67 | 37,81 |
| Năng lượng (J) | 0,27 | 0,198 | 0,207 |
| Hoàn thành (%) | 94,1 | 93,31 | 95,64 |
| Reward | 4780 | 4673 | 5224 |

V5 tốt hơn con số bài báo ở cả 5 metric, nhưng đây **không phải** phép so sánh cùng benchmark: thang năng lượng và các baseline của notebook khác Bảng 6 (FIFO 99,6 % so với 31,5 %; Round Robin 14,7 % so với 27,8 %). Kết luận chính thức dựa trên tầng A (mục 4–5).

## 7. Giới hạn và nguy cơ sai lệch

1. **Benchmark là notebook tái lập, không phải mã gốc của tác giả.** Notebook tái lập đúng Proposed (6,69 % so với 6,3 %) nhưng không tái lập các baseline của Bảng 6.
2. **Ngân sách huấn luyện của Proposed:** notebook dùng 200 × 200 task, nhỏ hơn nhiều so với 5000 × 500 mô tả trong bài báo. Notebook Kaggle `notebooks/Kaggle_PaperBudget_Proposed.ipynb` đã sẵn sàng; khi có checkpoint, runner tự thêm dòng "Proposed SLA-DRL (paper budget 5000x500)". Kết luận so với Proposed hiện chỉ áp dụng cho ngân sách của notebook.
3. **V3/V4 chỉ có 3 seed**; so sánh với V3 chưa đủ lực thống kê.
4. **p-value với đối chứng tất định** rất nhỏ do V5 gần như tất định giữa các seed. Chúng phản ánh độ chắc chắn về dấu, không phải độ lớn; cần đọc kèm hiệu tuyệt đối (ví dụ chỉ 0,018 điểm % so với Reservation only).
5. **Kiến thức miền:** V5 dùng tập node giữ chỗ {3} chọn trên seed kiểm định 9000–9005. Không có thông tin test nào rò rỉ, nhưng đây là thiết kế có định hướng, không phải học hoàn toàn từ đầu.
6. **Năng lượng:** V5 dùng nhiều năng lượng hơn các baseline của notebook, vì giữ node 3 (hiệu suất năng lượng kém) cho task Gold nặng.
7. **Trần cải thiện:** vì V5 đã cách ngưỡng không thể tránh chỉ 0,02 điểm %, mọi cải tiến SLA tiếp theo trên môi trường này đều bị chặn ở dưới; hướng tiếp theo nên là năng lượng hoặc latency.

## 8. Kết luận đề xuất cho báo cáo

> Trên benchmark tái lập của notebook (4 khối × 30 episode × 4.080 task, 10 seed huấn luyện), V5 Reserved Afterstate DRL giảm SLA violation từ 6,69 % xuống 4,36 % so với Proposed SLA-DRL huấn luyện bằng chính mã notebook (−2,33 điểm %, Holm p = 0,013), giảm độ trễ 35,6 %, với năng lượng tăng 4,3 % (trong biên +5 %). V5 vượt mọi baseline của notebook và các phiên bản hybrid trước (V4: −0,41 điểm %, p = 0,031), bền vững ở tải nặng và burst, và chỉ còn cách ngưỡng vi phạm không thể tránh của môi trường 0,02 điểm %.

## 9. Tái lập

```powershell
python -m hybrid_optimization.run_paper_benchmark --stage all      # ~35 phút CPU, 6 worker
python -m hybrid_optimization.plot_paper_benchmark
```

Ngân sách bài báo (GPU): chạy `notebooks/Kaggle_PaperBudget_Proposed.ipynb` (QUICK rồi FULL), giải nén vào `hybrid_optimization/checkpoints/paper_benchmark/`, sau đó chạy `--stage evaluate` và `--stage analyze`.

## Phụ lục: độ trễ đuôi, vi phạm theo tầng và phân bổ nút

Tải chuẩn, 4 khối test, cùng checkpoint (`tail_metrics.py`). Phân vị tính theo từng episode rồi lấy trung bình.

| Phương pháp | P50 | P90 | P95 | P99 | Max (ms) | Gold % | Silver % | Edge 3 % | Cloud % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Best Cost-only | 38,04 | 66,15 | 73,66 | 85,01 | 91,18 | 13,80 | 0,10 | 22,33 | 11,92 |
| DRL-NSLA | 65,42 | 151,96 | 177,78 | 201,29 | 213,62 | 63,51 | 29,59 | 28,21 | 3,68 |
| EAG | 89,13 | 116,18 | 123,21 | 133,41 | 136,98 | 90,19 | 65,89 | 27,72 | 4,51 |
| FIFO | 5352,80 | 9594,92 | 10125,64 | 10548,23 | 10675,95 | 99,85 | 99,70 | 0,00 | 0,00 |
| Least Queue | 35,06 | 64,65 | 71,68 | 82,04 | 85,64 | 29,18 | 9,15 | 20,00 | 20,00 |
| Proposed SLA-DRL (notebook) | 59,58 | 92,80 | 102,13 | 114,85 | 126,34 | 17,76 | 2,27 | 22,72 | 15,82 |
| Reservation only (ablation) | 35,75 | 67,67 | 73,38 | 83,99 | 92,55 | 13,11 | 0,01 | 2,99 | 30,11 |
| Round Robin | 35,06 | 64,65 | 71,68 | 82,04 | 85,64 | 29,18 | 9,15 | 20,00 | 20,00 |
| SLA Heuristic | 35,75 | 62,82 | 69,26 | 80,84 | 88,53 | 13,76 | 0,08 | 21,66 | 17,29 |
| V3 Hybrid + Heuristic | 54,75 | 85,69 | 95,56 | 113,65 | 134,37 | 15,16 | 0,83 | 20,37 | 16,68 |
| V4 Balanced | 40,74 | 67,62 | 73,88 | 84,17 | 93,89 | 14,11 | 0,18 | 22,28 | 11,31 |
| V5 Reserved Afterstate DRL | 32,99 | 66,59 | 71,95 | 81,67 | 87,23 | 13,05 | 0,01 | 2,24 | 32,90 |
| V5 w/o Reservation (ablation) | 37,06 | 63,50 | 69,23 | 79,39 | 85,71 | 13,71 | 0,08 | 24,21 | 16,10 |

V5 giảm P95 29,6 % và P99 28,9 % so với SLA-DRL tái lập, nhưng không có độ trễ đuôi thấp nhất: SLA Heuristic và V5 bỏ giữ chỗ thấp hơn một chút. Nguyên nhân vi phạm: `results/paper_benchmark/violation_causes.csv`.
