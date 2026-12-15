# V5 dựa trên nền tảng nào? — Quan hệ với V0–V4 và nguồn gốc các phương pháp

Tài liệu trả lời hai câu hỏi:
1. Kết quả V5 có dựa vào các lần cải tiến trước (V0–V4) không, và dựa ở mức nào?
2. Mỗi kỹ thuật trong V5 lấy từ đâu (tài liệu gốc) và phần nào là của nhóm?

Mọi khẳng định dưới đây đều trỏ tới mã nguồn hoặc file kết quả trong repo.

---

## 1. Trả lời ngắn

**V5 không kế thừa model hay trọng số nào của V0–V4.** Mạng V5 được khởi tạo mới và huấn luyện từ đầu bằng vòng lặp riêng (`afterstate.py: train_v5`). V5 không dùng `DQNAgent`, `CorrectedDQNAgent`, `TemporalHybridAgent` (`agents.py`), không dùng checkpoint V3 và không dùng cơ chế fusion của V4 (`policies.py: fusion_select`). Vì vậy **con số 4,358 % của V5 không phụ thuộc vào việc V0–V4 được huấn luyện tốt hay xấu**: xoá toàn bộ checkpoint V0–V4 thì V5 vẫn huấn luyện và đánh giá ra đúng kết quả đó. V3/V4 chỉ xuất hiện trong benchmark với vai trò **đối chứng**.

**Nhưng V5 được xây trên ba thứ mà các lần cải tiến trước để lại:**

| Loại kế thừa | Cụ thể | Mức độ |
|---|---|---|
| **Hạ tầng** | Môi trường `environment.py` và harness đánh giá `evaluate.py` | Dùng trực tiếp |
| **Thành phần thiết kế** | Mặt nạ khả thi (deadline + năng lượng) của V1-H/V3/V4; target Bellman chỉ lấy trên hành động hợp lệ của V1; công thức điểm của SLA Heuristic | Viết lại dạng vector hoá, cùng ý tưởng |
| **Chẩn đoán và bài học** | Phân tích vi phạm của V1-H/V3/V4/SLA Heuristic dẫn tới phát hiện nút cổ chai Edge 3; V2 cho thấy Conv1D–GRU không giúp; V4 cho thấy chi phí một bước không đủ | Quyết định hướng thiết kế |

Nói gọn: **V5 là một phương pháp mới, nhưng nó tồn tại được là nhờ những gì V0–V4 chứng minh là đúng và là sai.**

---

## 2. Chuỗi phát triển V0 → V5

Số liệu: SLA vi phạm trên Final Test của nhánh hybrid (seed 5000–5029, 30 × 4.080 tác vụ), nguồn `docs/RESEARCH_RESULTS.md` và `docs/RESEARCH_RESULTS_V5.md`.

| Bản | Thay đổi so với bản trước | SLA % | V5 giữ lại gì |
|---|---|---:|---|
| V0 | DQN MLP gốc như notebook (Eq. 3 bài báo: pruning SVRS ≥ 0,7) | 9,99 | Môi trường, cách đo |
| V1 | **Sửa target Bellman**: `max` chỉ trên hành động hợp lệ ở trạng thái kế tiếp (`agents.py: CorrectedDQNAgent.masked_max`) | 4,60 | Target chỉ lấy trên tập ứng viên (`np.where(cand, …, inf).min`) |
| V2 | Thêm Conv1D–GRU theo bài báo | 11,03 | **Bỏ**: không dùng đặc trưng thời gian |
| V1-H | MLP + **mặt nạ khả thi** deadline + năng lượng, heuristic dự phòng (`policies.py: feasible_actions, hybrid_valid_actions`) | 5,20 | Mặt nạ khả thi (viết lại trong `afterstate.py: node_metrics`) |
| V3 | Temporal DQN + mặt nạ khả thi | 5,09 | Mặt nạ khả thi |
| V4 Balanced | Trộn Q-value với chi phí năng lượng một bước (`energy_aware_cost`, `fusion_select`) | 4,77 | Ý tưởng chi phí tức thời có độ trễ + năng lượng, **nhưng V5 cộng thêm giá trị tương lai** |
| SLA Heuristic | Chọn nút khả thi có `latency/deadline + energy/0,35` nhỏ nhất (`evaluate.py: sla_heuristic_policy`) | 4,56 | Công thức điểm, dùng trong bản ablation "chỉ giữ chỗ" (`make_reservation_heuristic`) |
| **V5** | Giữ chỗ mềm Edge 3 + giá trị afterstate + target kỳ vọng | **4,31** | — |

### 2.1 Chẩn đoán từ V1–V4 dẫn tới V5

Phân tích các lần chạy V1-H, V3, V4 và SLA Heuristic (`RESEARCH_RESULTS_V5.md` §1) cho ba kết quả:

1. Với mọi phương pháp có mặt nạ khả thi, **100 % vi phạm xảy ra khi không còn nút nào khả thi** tại thời điểm quyết định.
2. Một phần là không thể tránh: tác vụ không nút nào phục vụ được kể cả khi hàng đợi trống (**sàn 4,29 %** trên Final Test, `docs/results/v5/intrinsic_floor.json`).
3. Phần còn lại (SLA Heuristic thừa 0,26 điểm % trên sàn) **đều là tác vụ chỉ Edge 3 phục vụ được** nhưng Edge 3 đang bận vì trước đó nhận tác vụ mà nút khác cũng làm được.

Từ đó: lợi ích còn lại nằm ở **giá trị tương lai của trạng thái hàng đợi**. Chi phí một bước (SLA Heuristic, fusion của V4) và DQN với reward nhiễu (V1–V3) đều không nắm được giá trị này. V5 được thiết kế để nắm đúng nó.

### 2.2 Cách tập giữ chỗ {Edge 3} được chọn

Không chọn bằng tay. Quy trình trong `train_v5.py: select_reserved_set`:

1. **Ước lượng Monte Carlo** (200.000 tác vụ mẫu, hàng đợi trống) xác suất mỗi nút là *nút khả thi duy nhất* (`afterstate.py: scarcity_profile`). Kết quả lưu trong `checkpoints/v5/seed_0/v5_reserved_selection.json`:

   | Nút | Edge 0 | Edge 1 | Edge 2 | Edge 3 | Cloud 4 |
   |---|---:|---:|---:|---:|---:|
   | P(là nút khả thi duy nhất) | 0 | 0 | 0 | **1,44 %** | 1,70 % |

   Nút ứng viên là nút có xác suất > 0,5 %: {3, 4}.
2. **Chọn tập con trên dữ liệu kiểm định** (seed 9000–9005, 6 × 2.000 tác vụ, tách hoàn toàn khỏi dữ liệu test) bằng heuristic giữ chỗ không học:

   | Tập giữ chỗ | SLA kiểm định | Độ trễ |
   |---|---:|---:|
   | {} | 4,742 % | 38,2 ms |
   | **{3}** | **4,525 %** | 39,7 ms |
   | {4} | 7,458 % | 48,0 ms |
   | {3, 4} | 4,825 % | 60,0 ms |

   → chọn **{3}**. Các bản V5 500 episode dùng lại kết quả này qua tham số `--reserved 3`.

Vì vậy cụm "kiến thức miền" trong phần giới hạn nên hiểu là: tập giữ chỗ được **suy ra tự động từ mô hình môi trường** (biết công thức latency/năng lượng), rồi được **chọn trên dữ liệu kiểm định**, chứ không phải đặt tay.

---

## 3. Từng thành phần của V5 và nguồn gốc

| # | Thành phần trong V5 | Vị trí mã | Nguồn gốc / cơ sở lý thuyết | Phần nhóm tự thiết kế |
|---|---|---|---|---|
| 1 | Bài toán, môi trường, SLA 3 tầng, ngưỡng 0,35 J | `environment.py` | Bài báo gốc [1] và notebook tái lập | — |
| 2 | **Mặt nạ hành động khả thi** (deadline + năng lượng) | `node_metrics`, `candidates_and_penalty` | Ý tưởng cắt tỉa hành động của bài báo (Eq. 3) [1]; action masking trong DRL [12]; triển khai từ V1-H/V3/V4 | Dùng điều kiện khả thi thực thay cho SVRS |
| 3 | **Target chỉ lấy trên tập ứng viên** | `train_v5`: `np.where(cand, …, inf).min(-1)` | Bellman optimality [2]; bản sửa của V1 | — |
| 4 | **Giá trị afterstate / trạng thái sau quyết định** V(q + eₐ) | `AfterstateValueNet`, `make_v5_policy` | Afterstate trong Sutton & Barto §6.8 [2]; post-decision state trong ADP của Powell [3]; TD-Gammon học giá trị trạng thái sau nước đi [4] | Nhận ra tác vụ kế tiếp là ngoại sinh nên hàng đợi sau gán (5 chiều) là trạng thái đủ |
| 5 | **Target kỳ vọng trên 16 tác vụ mẫu** | `y = total.min(-1).mean(-1)` | Lấy kỳ vọng thay vì một mẫu để giảm phương sai, cùng tinh thần Expected Sarsa [5]; với post-decision state, kỳ vọng được lấy trên thông tin ngoại sinh [3] | Mẫu Monte Carlo trên phân phối tác vụ |
| 6 | **Giữ chỗ tài nguyên khan hiếm** | `scarcity_profile`, `reserved_nodes`, `select_reserved_set` | Trunk reservation trong mạng tổn thất (loss networks) [6][7]: giữ lại dung lượng cho lớp yêu cầu chỉ phục vụ được ở đó | Tiêu chí "xác suất là nút khả thi duy nhất", ước lượng Monte Carlo |
| 7 | **Giữ chỗ mềm bằng giá ρ = 0,1** thay vì cấm cứng | `candidates_and_penalty` (`reservation_price`) | Giá cơ hội / bid-price trong revenue management [8]: dùng tài nguyên khan hiếm thì trả thêm chi phí cơ hội | Giá cố định ρ, chọn trên kiểm định; ablation cho thấy cấm cứng sụp khi quá tải |
| 8 | **Chỉ phạt vi phạm có thể tránh** | `_cost`: `avoidable = ~feasible & feasible_any` | Lập luận bất biến chính sách: vi phạm không thể tránh chỉ phụ thuộc tác vụ (ngoại sinh), không phụ thuộc hành động, nên bỏ đi không đổi chính sách tối ưu (xem thêm reward shaping [9]) | Thiết kế hàm chi phí |
| 9 | Chi phí tức thời 0,35·trễ/100 ms + năng lượng + 3·vi phạm | `V5Config` | Mục tiêu đa tiêu chí độ trễ – năng lượng – SLA của bài báo (Eq. 4) [1]; chi phí trễ + năng lượng của V4 | Trọng số chọn trên kiểm định |
| 10 | Target network, đồng bộ mỗi 100 bước; Huber loss | `tgt`, `smooth_l1_loss` | DQN [10] | — |
| 11 | ε-greedy trong tập ứng viên (0,3 → 0) | `train_v5` | Sutton & Barto [2] | — |
| 12 | 25–256 môi trường song song, **ngẫu nhiên hoá tốc độ xử lý ×0,65–1,3** | `dfac = rng.uniform(*cfg.drain_range, N)` | Domain randomization [11] | Chọn tham số ngẫu nhiên hoá là tốc độ giải phóng hàng đợi (tải) |
| 13 | Adam + lr giảm dạng cosine | `Adam`, `CosineAnnealingLR` | Adam [13]; cosine annealing [14] | — |
| 14 | Đặc trưng `log1p(hàng đợi)` | `afterstate_features` | Kỹ thuật chuẩn hoá đặc trưng thông dụng | Lựa chọn của nhóm, không có nguồn riêng |

**Các thành phần của bài báo mà V5 không dùng:** SVRS (Eq. 1), λ₂ thích nghi (Eq. 10), bộ mã hoá Conv1D–GRU, và Q-learning trên state 24 chiều. V5 chỉ đọc hàng đợi quan sát được và tác vụ hiện tại.

---

## 4. Phương pháp đánh giá và nguồn

| Thành phần | Nguồn |
|---|---|
| Nhiều seed huấn luyện, báo cáo phân phối thay vì một lần chạy | Henderson và cộng sự [15]; Agarwal và cộng sự [16] |
| Welch t-test trên trung bình theo seed | Welch [17] |
| Hiệu chỉnh Holm cho so sánh bội | Holm [18] |
| Khối test 1000–1029 và giao thức `evaluate()` | Notebook tái lập của bài báo [1] |
| Sàn vi phạm không thể tránh | Nhóm tự định nghĩa: `afterstate.py: intrinsic_infeasible` |

---

## 5. Tài liệu tham khảo

[1] N. Yamsani, P. Chenna Reddy. "SLA aware deep reinforcement learning for adaptive EdgeCloud task scheduling." *Scientific Reports* 16:10037, 2026.

[2] R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018. §6.8 "Games, Afterstates, and Other Special Cases"; Ch. 3–4 (phương trình Bellman); §2.2 (ε-greedy).

[3] W. B. Powell. *Approximate Dynamic Programming: Solving the Curses of Dimensionality*, 2nd ed. Wiley, 2011. Ch. 4 (post-decision state variable).

[4] G. Tesauro. "Temporal difference learning and TD-Gammon." *Communications of the ACM* 38(3):58–68, 1995.

[5] H. van Seijen, H. van Hasselt, S. Whiteson, M. Wiering. "A theoretical and empirical analysis of Expected Sarsa." *IEEE Symposium on Adaptive Dynamic Programming and Reinforcement Learning (ADPRL)*, 2009.

[6] P. B. Key. "Optimal control and trunk reservation in loss networks." *Probability in the Engineering and Informational Sciences* 4(2):203–242, 1990.

[7] F. P. Kelly. "Loss networks." *The Annals of Applied Probability* 1(3):319–378, 1991.

[8] K. T. Talluri, G. J. van Ryzin. *The Theory and Practice of Revenue Management*. Springer, 2004 (bid-price control, chi phí cơ hội).

[9] A. Y. Ng, D. Harada, S. Russell. "Policy invariance under reward transformations: Theory and application to reward shaping." *ICML*, 1999.

[10] V. Mnih et al. "Human-level control through deep reinforcement learning." *Nature* 518:529–533, 2015.

[11] J. Tobin et al. "Domain randomization for transferring deep neural networks from simulation to the real world." *IEEE/RSJ IROS*, 2017.

[12] S. Huang, S. Ontañón. "A closer look at invalid action masking in policy gradient algorithms." *FLAIRS*, 2022.

[13] D. P. Kingma, J. Ba. "Adam: A method for stochastic optimization." *ICLR*, 2015.

[14] I. Loshchilov, F. Hutter. "SGDR: Stochastic gradient descent with warm restarts." *ICLR*, 2017.

[15] P. Henderson et al. "Deep reinforcement learning that matters." *AAAI*, 2018.

[16] R. Agarwal et al. "Deep reinforcement learning at the edge of the statistical precipice." *NeurIPS*, 2021.

[17] B. L. Welch. "The generalization of 'Student's' problem when several different population variances are involved." *Biometrika* 34(1–2):28–35, 1947.

[18] S. Holm. "A simple sequentially rejective multiple test procedure." *Scandinavian Journal of Statistics* 6(2):65–70, 1979.

> Ghi chú: các tài liệu [2]–[18] là nguồn kinh điển được trích theo hiểu biết của nhóm về lĩnh vực. Nên đối chiếu lại số trang/số tập trên Google Scholar hoặc DOI trước khi đưa vào báo cáo chính thức.
