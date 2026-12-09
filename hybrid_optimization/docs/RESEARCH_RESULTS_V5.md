# V5 – Scarcity-Reserved Afterstate DRL (lần tối ưu 3)

Tài liệu này ghi lại lần tối ưu thứ ba trên **cùng simulator** của nhánh
`hybrid_optimization` (5 node, task Gold/Silver/Bronze, giới hạn năng lượng
0,35 J). Mọi baseline V1/V3/V4/heuristic được **chạy lại trong cùng harness**,
trên đúng seed của `RESEARCH_RESULTS.md`, và tái lập khớp số đã công bố
(vd. Burst: SLA Heuristic 6,90 %, V4 Balanced 7,56 %, V3 9,59 %).

## 1. Chẩn đoán: vì sao các bản trước không vượt được heuristic

* Với mọi phương pháp có feasibility mask, **100 % vi phạm xảy ra khi không còn
  node nào khả thi** tại thời điểm quyết định (`Avoidable_Violation_pct = 0`).
* Một phần là **không thể tránh** (kể cả khi mọi hàng đợi rỗng): task Gold nặng
  (exec > 45,8 ms → cloud vượt 0,35 J) có deadline < exec. Sàn này là
  **4,29 %** trên Final Test (`docs/results/v5/intrinsic_floor.json`).
* SLA Heuristic đạt 4,556 % → chỉ còn **0,26 điểm %** "thừa". Phân tích từng
  vi phạm thừa: **tất cả** đều là task *chỉ node 3 phục vụ được* nhưng node 3
  còn hàng đợi do trước đó bị giao task mà node khác cũng làm được.
* Như vậy lợi ích còn lại nằm ở **giá trị tương lai của trạng thái hàng đợi**,
  thứ mà score một bước (heuristic, V4 fusion) và DQN với reward nhiễu (V1–V3)
  không nắm được.

## 2. Phương pháp V5

| Thành phần | Mô tả |
|---|---|
| Feasibility mask | Giống V3/V4: chỉ chọn trong các node đạt deadline + năng lượng. |
| Scarcity reservation | Ước lượng Monte Carlo xác suất mỗi node là **node khả thi duy nhất** (node 3: 1,4 %, cloud: 1,7 %, còn lại 0). Tập giữ chỗ được chọn trên **validation** (seed 9000–9005) trong các tập con ứng viên → {node 3}. Giữ chỗ "mềm": cộng giá ρ = 0,1 vào node giữ chỗ khi còn node khác khả thi. |
| Afterstate value DRL | Mạng V(q + e_a) (5→64→64→1, 8,6 k tham số) học giá trị của hàng đợi **ngay sau khi giao task**. Vì task kế tiếp là ngoại sinh, V chứa toàn bộ hệ quả dài hạn của quyết định. Hành động = argmin cost(a) + γ·V(q + e_a). |
| Huấn luyện | TD(0) với target network, **target kỳ vọng trên 16 task mẫu** (giảm phương sai), 256 môi trường vector hoá, tốc độ xử lý ngẫu nhiên ×[0,65; 1,3], 15 000 vòng (~3,8 M chuyển trạng thái), cosine LR. Vi phạm không thể tránh không tính vào cost (hằng số theo hành động → không đổi chính sách tối ưu). ~2–4 phút CPU / seed. |
| Thông tin dùng khi suy luận | Chỉ hàng đợi quan sát được + task hiện tại, **giống SLA Heuristic**; không đọc `env.drain`. |

Tham số cố định (chọn trên validation, không chỉnh theo test): w_latency = 0,35 /100 ms,
w_energy = 1,0 /J, w_violation = 3, γ = 0,95, ρ = 0,1.

Mã: `afterstate.py`, `train_v5.py`, `benchmark_v5.py`, `plot_v5.py`.
Checkpoint: `checkpoints/v5/seed_{0,1,2}/`, ablation `checkpoints/v5_ablation_noreserve/`.

## 3. Final Test (30 × 4 080 task, seed 5000–5029)

V5 là trung bình 3 seed huấn luyện (SD giữa seed: SLA 0,0005; latency 0,07 ms).

| Phương pháp | SLA vi phạm % | Latency ms | Energy J | Gold vi phạm % | Hoàn thành % |
|---|---:|---:|---:|---:|---:|
| *Sàn không thể tránh* | *4,292* | – | – | – | *95,71* |
| **V5 Reserved Afterstate DRL** | **4,313** | **37,75** | 0,207 | **13,01** | **95,69** |
| Reservation only (ablation, không học) | 4,337 | 39,75 | 0,207 | 13,07 | 95,66 |
| V5 w/o Reservation (ablation, chỉ học) | 4,538 | 38,56 | 0,198 | 13,62 | 95,46 |
| SLA Heuristic | 4,556 | 38,46 | 0,201 | 13,66 | 95,44 |
| Best Cost-only | 4,594 | 40,49 | 0,195 | 13,77 | 95,41 |
| V1 Corrected DQN | 4,602 | 53,83 | 0,208 | 13,62 | 95,40 |
| V4 Balanced | 4,766 | 42,38 | 0,195 | 14,18 | 95,23 |
| V3 Hybrid + Heuristic | 5,087 | 51,35 | 0,202 | 14,81 | 94,91 |

So sánh ghép cặp theo episode (V5 − baseline, n = 30, `final_paired_v5_vs_baselines.csv`):

| Baseline | ΔSLA (điểm %) [CI95] | ΔLatency ms [CI95] | ΔEnergy J | V5 tốt hơn SLA ở |
|---|---|---|---|---|
| SLA Heuristic | −0,242 [−0,268; −0,216] | −0,71 [−0,75; −0,67] | +0,006 | 30/30 episode |
| Best Cost-only | −0,281 | −2,74 | +0,012 | 30/30 |
| V4 Balanced | −0,452 | −4,63 | +0,012 | 30/30 |
| V3 Hybrid + Heuristic | −0,773 | −13,60 | +0,005 | 30/30 |

Diễn giải: V5 loại **~92 % phần vi phạm "thừa"** so với sàn (heuristic thừa
0,264 điểm %, V5 thừa 0,021), đồng thời có latency thấp nhất. Đánh đổi: năng
lượng +3 % so với SLA Heuristic (0,207 vs 0,201 J), vì task được đẩy khỏi node 3.

## 4. Load sensitivity (10 × 1 000, seed 6000–6009) – SLA vi phạm %

| Phương pháp | Light ×1,25 | Normal ×1,0 | Heavy ×0,85 | Severe ×0,75 |
|---|---:|---:|---:|---:|
| **V5** | **4,35** | **4,36** | **4,45** | 4,78 |
| V5 w/o Reservation | 4,58 | 4,56 | 4,63 | **4,75** |
| Reservation only | 4,36 | 4,38 | 4,79 | 6,49 |
| SLA Heuristic | 4,49 | 4,62 | 4,85 | 5,70 |
| Best Cost-only | 4,50 | 4,64 | 5,22 | 6,03 |
| V4 Balanced | 4,56 | 4,80 | 5,76 | 6,71 |

Latency (ms): V5 39,2 / 37,6 / 41,4 / 45,7; SLA Heuristic 38,4 / 38,4 / 38,6 / 39,9.
→ Ở tải nặng V5 đổi **thêm ~6 ms latency lấy −0,9 điểm % SLA**. Giữ chỗ cứng
(Reservation only) sụp ở Severe (6,49 %) – value network là thứ giúp V5 nhả
node 3 khi hệ thống quá tải.

## 5. Burst (10 × 1 000, seed 7000–7009, drain ×0,55 ở bước 201–400)

| Phương pháp | SLA % | Latency ms | Energy J |
|---|---:|---:|---:|
| **V5** | **4,81** | 42,41 | 0,209 |
| Reservation only | 5,45 | 45,96 | 0,210 |
| V5 w/o Reservation | 5,90 | **41,73** | 0,202 |
| SLA Heuristic | 6,90 | 42,28 | 0,205 |
| Best Cost-only | 7,01 | 44,16 | 0,200 |
| V4 Balanced | 7,56 | 45,98 | 0,201 |
| V3 Hybrid + Heuristic | 9,59 | 53,88 | 0,207 |

V5 giảm vi phạm **30 %** so với SLA Heuristic với latency tương đương (sàn burst: 3,99 %).

## 6. Multi-seed (seed huấn luyện 0/1/2, đánh giá 8000–8009)

| Phương pháp | SLA % (SD) | Latency ms (SD) | Energy J |
|---|---|---|---:|
| **V5** | **4,163 (0,015)** | **37,53 (0,08)** | 0,206 |
| Best Cost-only | 4,470 | 40,31 | 0,194 |
| SLA Heuristic | 4,520 | 38,27 | 0,200 |
| V1 Corrected DQN | 4,597 (0,202) | 51,42 (5,45) | 0,207 |
| V4 Balanced | 4,613 (0,180) | 42,27 (0,40) | 0,193 |
| V3 Hybrid + Heuristic | 5,070 (0,694) | 53,63 (5,35) | 0,200 |

SD giữa seed của V5 nhỏ hơn V4 Balanced ~12 lần (SLA) và ~5 lần (latency):
bài toán afterstate 5 chiều + target kỳ vọng ổn định hơn DQN trên state 24 chiều.

## 7. Ablation – đóng góp từng thành phần (Final Test)

| Cấu hình | SLA % | Latency ms | Nhận xét |
|---|---:|---:|---|
| SLA Heuristic (không cả hai) | 4,556 | 38,46 | mốc |
| + Reservation (không học) | 4,337 | 39,75 | SLA tốt, nhưng latency tăng và sụp khi quá tải |
| + Afterstate DRL (không giữ chỗ) | 4,538 | 38,56 | bền vững theo tải, SLA cải thiện ít |
| **V5 = cả hai** | **4,313** | **37,75** | tốt nhất cả SLA lẫn latency; bền vững theo tải |

## 8. Đặt cạnh bài báo gốc (Bảng 6)

| Nguồn | SLA ↓ | Latency ↓ | Energy ↓ | Hoàn thành ↑ |
|---|---:|---:|---:|---:|
| SLA-DRL công bố (Yamsani & Chenna Reddy, 2026) | 6,30 % | 63,9 ms | 0,27 J | 94,1 % |
| V5 – Final Test (simulator này) | 4,31 % | 37,7 ms | 0,207 J | 95,7 % |

Lưu ý bắt buộc khi trích dẫn: đây **không phải** benchmark chung. Simulator,
workload, cách tính latency/energy khác bài báo, và sàn vi phạm không thể
tránh của simulator này đã là 4,29 %. Kết luận vững chắc là **so sánh trong
cùng simulator**: V5 vượt mọi baseline đã công bố của nhánh này (kể cả các
heuristic mạnh mà `RESEARCH_RESULTS.md` thừa nhận là chưa vượt được) về SLA ở
mọi kịch bản, với ý nghĩa thống kê trên 30/30 episode ghép cặp.

### 8.1 Bản huấn luyện 500 episode

Huấn luyện theo episode giống bài báo (mỗi episode 500 task): 500 episode ×
500 task = 250 000 quyết định, 25 môi trường song song, ~30 giây CPU/seed
(`checkpoints/v5_500ep/seed_{0,1,2}`, đường cong huấn luyện trong
`training_episodes.csv`). Đánh giá trên Final Test (30 × 4 080, seed 5000–5029):

| Nguồn | SLA ↓ | Latency ↓ | Energy ↓ | Hoàn thành ↑ |
|---|---:|---:|---:|---:|
| SLA-DRL công bố (Bảng 6) | 6,30 % | 63,9 ms | 0,270 J | 94,1 % |
| **V5 – 500 episode (TB 3 seed)** | **4,314 %** | **37,86 ms** | **0,207 J** | **95,69 %** |
| V5 – 15 000 vòng (mục 3) | 4,313 % | 37,75 ms | 0,207 J | 95,69 % |

SD giữa seed: SLA 0,006 điểm %, latency 0,37 ms → 500 episode là đủ, kết quả
gần như trùng bản huấn luyện dài. Số liệu: `docs/results/v5_500ep/`.

```bash
python -m hybrid_optimization.train_v5 --seed 0 --episodes 500 --steps-per-episode 500 --reserved 3 --output hybrid_optimization/runs/v5_500ep_seed0
python -m hybrid_optimization.compare_paper_v5
```

![V5 vs bài báo – 4 metric](figures/V5_03_vs_Paper_4_Metrics.png)

## 9. Hạn chế

* Năng lượng cao hơn SLA Heuristic ~3 % (Final Test) và latency cao hơn ở tải Severe.
* Afterstate V dựa trên việc biết mô hình tức thời (latency/energy ước lượng
  từ exec_time và hàng đợi) – giống mọi phương pháp có feasibility mask ở nhánh này.
* Chỉ 3 seed huấn luyện; CI ở trên là theo episode, chưa hiệu chỉnh đa so sánh.
* Reserved set và ρ cố định; chưa thử chọn ρ thích nghi theo tải.

## 10. Tái lập

```bash
python -m hybrid_optimization.train_v5 --seed 0 --output hybrid_optimization/runs/v5_seed0
python -m hybrid_optimization.train_v5 --seed 0 --no-reserve --output hybrid_optimization/runs/v5_noreserve
python -m hybrid_optimization.benchmark_v5 --output hybrid_optimization/runs/v5_benchmark
python -m hybrid_optimization.plot_v5
```

Benchmark đầy đủ (~25 phút CPU) dùng checkpoint trong `checkpoints/v5*`.

![Final Test](figures/V5_01_Final_Test.png)
![Load sensitivity](figures/V5_02_Load_Sensitivity.png)
