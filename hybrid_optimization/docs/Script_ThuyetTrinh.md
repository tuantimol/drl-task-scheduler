# Kịch bản thuyết trình — Nhóm 6
## SLA-aware DRL cho lập lịch EdgeCloud: tái lập và tối ưu V5

Theo file `Slide.pptx` (21 slide, đã chỉnh sửa).
Tổng thời lượng: **khoảng 20 phút trình bày + 3 phút demo**, sau đó hỏi đáp.
Ký hiệu: **[Bấm]** = chuyển slide · *(chỉ vào …)* = thao tác · **in đậm** = câu cần nhấn giọng.

### Phân vai (đề xuất — theo bảng phân công, hai người thuyết trình là Minh và Tuấn)

| Người nói | Slide | Nội dung | Thời gian |
|---|---|---|---|
| **Minh** | 1–3 | Mở đầu, thành viên, mục lục | 1:45 |
| **Tuấn** | 4–5 | Bối cảnh và bài toán | 2:30 |
| **Tuấn** | 6–8 | Phương pháp và kết quả công bố của bài báo | 4:00 |
| **Tuấn** | 9–10 | Tái lập SLA-DRL | 2:15 |
| **Minh** | 11–12 | Phân tích nguyên nhân, đề xuất V5 | 3:00 |
| **Minh** | 13–16 | Đánh giá | 4:00 |
| **Minh** | 17–19 | Giới hạn, kết luận, cảm ơn | 2:00 |
| **Minh** | 20 | Demo | 3:00 |
| — | 21 | Bảng đóng góp (slide dự phòng, chiếu khi được hỏi) | — |

---

## [MINH] Slide 1 — Bìa (≈ 40 giây)

Em chào cô và các bạn. Em là Trương Quang Minh, đại diện **Nhóm 6**.

Đề tài của nhóm là bài báo *"SLA aware deep reinforcement learning for adaptive EdgeCloud task scheduling"* của Yamsani và Chenna Reddy, đăng trên Scientific Reports năm 2026. Nhóm làm hai việc: **tái lập** phương pháp của bài báo, và **đề xuất một phiên bản tối ưu gọi là V5**.

*(chỉ vào con số 4,36 %)* Em xin nói trước kết quả chính: trên cùng một benchmark, V5 có tỉ lệ vi phạm SLA **4,36 %**, so với **6,69 %** của phương pháp bài báo khi nhóm huấn luyện lại 10 lần. Phần còn lại sẽ giải thích con số này đến từ đâu và tin được đến mức nào.

**[Bấm]**

## [MINH] Slide 2 — Thành viên và phân chia công việc (≈ 30 giây)

Nhóm có năm thành viên. *(lướt qua bảng)*
- Em phụ trách điều phối, phát triển hướng tối ưu và thuyết trình.
- Bạn **Tuấn** và bạn **Thắng** phân tích bài báo và chạy môi trường tái lập; Thắng nghiên cứu thêm phần tối ưu.
- Bạn **Vũ** nghiên cứu baseline của bài báo, cài đặt môi trường và làm slide.
- Bạn **Tài** nghiên cứu tối ưu, cài đặt môi trường và làm slide.

Hôm nay em và bạn Tuấn sẽ trình bày.

**[Bấm]**

## [MINH] Slide 3 — Mục lục (≈ 35 giây)

Bài trình bày có tám phần. Ba phần đầu nói về **bài báo gốc**: bối cảnh và bài toán, phương pháp, và kết quả tác giả công bố. Năm phần sau là **phần việc của nhóm**: tái lập SLA-DRL, cải tiến V5, kết quả đánh giá, các giới hạn, và kết luận. Cuối buổi nhóm có một phần demo ngắn.

Sau đây em xin mời bạn Tuấn trình bày phần bài báo.

**[Bấm — chuyển người nói]**

---

## [TUẤN] Slide 4 — Bối cảnh (≈ 1 phút 15 giây)

Cảm ơn Minh. Em xin bắt đầu từ bối cảnh.

Số thiết bị IoT tăng rất nhanh, nên tác vụ ngày càng được đẩy ra **biên mạng** — gần nơi sinh dữ liệu — thay vì gửi hết lên cloud.

*(chỉ lần lượt ba thẻ)*
- Trong kiến trúc **edge–cloud**, nút biên cho độ trễ thấp nhưng năng lực nhỏ; cloud mạnh nhưng xa và tốn năng lượng hơn.
- Mỗi tác vụ đi kèm một **SLA** — cam kết dịch vụ — gồm deadline và ngân sách năng lượng, chia ba tầng Gold, Silver, Bronze.
- Các bộ lập lịch **tĩnh** như FIFO, Round Robin, EDF không thích nghi khi tải thay đổi hay có burst, nên trễ deadline và lãng phí năng lượng.

*(chỉ khung câu hỏi)* Bài báo đặt câu hỏi: **có thể đưa SLA thành mục tiêu hạng nhất của tác tử DRL** — có mặt trong state, reward và cả không gian hành động — để giảm vi phạm mà vẫn giữ độ trễ và năng lượng thấp không?

**[Bấm]**

## [TUẤN] Slide 5 — Bài toán (≈ 1 phút 15 giây)

Đây là mô hình bài toán trong notebook tái lập mà nhóm dùng làm benchmark.

Có **5 nút**: 4 edge và 1 cloud. *(chỉ bảng)* Các nút khác nhau về tốc độ xử lý, hệ số năng lượng và tốc độ giải phóng hàng đợi. Cloud nhanh nhất, tốc độ 1,6, nhưng hệ số năng lượng cũng cao nhất, 1,5. Mỗi tác vụ đang xếp hàng làm tác vụ mới chờ thêm 3,25 ms.

Mỗi tác vụ đến phải được gán **ngay** cho một nút, và **thành công khi thoả cả hai điều kiện**: độ trễ không vượt deadline **và** năng lượng không vượt 0,35 J.

Cái khó là đánh đổi: nút nhanh thì tốn năng lượng, nút tiết kiệm thì chậm. Và đây là bài toán **quyết định tuần tự** — gán tác vụ bây giờ sẽ làm đầy hàng đợi cho tác vụ đến sau. Vì vậy học tăng cường là lựa chọn tự nhiên.

**[Bấm]**

## [TUẤN] Slide 6 — Phương pháp SLA-DRL (≈ 1 phút 30 giây)

Đây là luồng xử lý của SLA-DRL, đi từ trái sang phải.

1. Tác vụ đến được **phân tầng** Gold, Silver hoặc Bronze và gán deadline.
2. Hệ thống tính **SVRS** — điểm rủi ro vi phạm SLA — từ độ chặt của deadline, tải hàng đợi và lịch sử vi phạm.
3. **Pruning**: các nút có SVRS vượt ngưỡng hoặc tải quá cao bị loại khỏi tập hành động **trước khi** tác tử chọn.
4. **Tác tử DRL** — DQN với bộ mã hoá Conv1D–GRU — chọn nút trong tập còn lại, học bằng replay buffer và target network.
5. Module **giám sát** đo vi phạm theo tầng, cập nhật SVRS và trọng số phạt λ₂.

Bài báo nêu ba đóng góp chính: **SVRS ở mức tác vụ, reward phân tầng với λ₂ thích nghi, và action pruning theo SLA**, ghép thành một vòng phản hồi khép kín. So với các nghiên cứu trước — vốn coi SLA là ngưỡng tĩnh hoặc tối ưu offline — đây là điểm mới mà tác giả nhấn mạnh.

**[Bấm]**

## [TUẤN] Slide 7 — Bốn công thức cốt lõi (≈ 1 phút 15 giây)

Bốn công thức này tóm tắt toàn bộ phương pháp.

- *(Eq. 1)* **SVRS** là tổ hợp tuyến tính của ba thành phần: thời gian thực thi so với deadline, độ đầy hàng đợi, và tỉ lệ vi phạm trong quá khứ.
- *(Eq. 3)* **Không gian hành động bị cắt** chỉ giữ nút có SVRS dưới ngưỡng δ và tải dưới ngưỡng. Notebook tái lập dùng δ = 0,7.
- *(Eq. 4)* **Reward** gồm phần cơ bản, cộng thưởng khi đạt SLA, trừ phạt vi phạm và năng lượng. Hệ số phạt λ₂ khác nhau theo tầng — Gold bị phạt nặng nhất.
- *(Eq. 10)* **λ₂ được cập nhật online**: tầng nào có tỉ lệ vi phạm vượt mục tiêu thì bị phạt nặng hơn.

Điểm cần nhớ: SLA xuất hiện ở **cả ba chỗ** — state qua SVRS, hành động qua pruning, và reward qua λ₂.

**[Bấm]**

## [TUẤN] Slide 8 — Kết quả công bố (≈ 1 phút 15 giây)

*(cột trái)* Bài báo mô phỏng 4 edge và 1 cloud bằng Python/TensorFlow, 50.000 tác vụ tổng hợp đến theo Poisson, deadline 20 đến 150 ms. Tác tử được huấn luyện **5.000 episode, mỗi episode 500 tác vụ**. Lưu ý: tác giả **không công bố mã môi trường**.

*(bảng phải)* Bảng 6 là kết quả chính. SLA-DRL đạt **6,3 % vi phạm**, độ trễ 63,9 ms, năng lượng 0,27 J, hoàn thành 94,1 %. Baseline mạnh nhất là DRL-NSLA — DRL không có thành phần SLA — với 14,6 %. Tác giả tự công bố giảm 41,6 % vi phạm và 32,1 % độ trễ so với baseline tốt nhất.

Ablation của bài báo cho thấy bỏ bất kỳ thành phần nào — giám sát, reward phân tầng hay state đầy đủ — đều làm vi phạm tăng lên khoảng 11 đến 14 %.

Câu hỏi tiếp theo của nhóm là: **chạy lại thì có ra như vậy không?**

**[Bấm]**

## [TUẤN] Slide 9 — Tái lập: so với Bảng 6 (≈ 1 phút 15 giây)

Nhóm dùng notebook tái lập SLA-DRL và chạy lại toàn bộ.

*(chỉ bảng)* Có hai kết quả trái ngược:
- **SLA-DRL tái lập khớp**: notebook in ra 6,65 %, nhóm chạy lại 10 seed ra trung bình **6,69 %** — sát con số 6,3 % của bài báo.
- **Baseline thì không khớp Bảng 6**: FIFO trong notebook vi phạm 99,6 % trong khi bài báo ghi 31,5 %; Round Robin ngược lại chỉ 14,6 % thay vì 27,8 %. Môi trường notebook có thang đo khác bài báo, nên từ đây **Bảng 6 chỉ dùng để tham khảo**; mọi so sánh chính đều trên cùng benchmark notebook.

*(thẻ "Không tất định")* Phát hiện thứ ba: SLA-DRL **phụ thuộc seed rất mạnh** — cùng cấu hình, mỗi seed cho từ 4,65 % đến 10,36 %. **Không thể tin vào một lần chạy**, nên nhóm chạy 10 seed cho mỗi phương pháp học.

**[Bấm]**

## [TUẤN] Slide 10 — Tái lập: năm chỉ số (≈ 1 phút)

*(chỉ hình)* Hình này đặt lần chạy tái lập của nhóm cạnh các con số trong bài báo, theo đúng năm chỉ số tác giả dùng.

Lần chạy này — seed 0, đúng như notebook — cho **vi phạm SLA 6,7 %, độ trễ 53,9 ms, năng lượng 0,195 J, reward 4.780**. Con số 6,7 % là của một lần chạy; trung bình 10 seed ở slide trước là 6,69 %.

*(khung lưu ý)* Cột xám là số của bài báo, cột đỏ là lần chạy tái lập. Vì hai môi trường khác nhau, phần này **chỉ để tham khảo**, không phải so sánh cùng benchmark.

Như vậy phương pháp bài báo đã được tái lập ở mức vi phạm khoảng 6–7 %. Em xin trả lời lại cho Minh trình bày phần cải tiến của nhóm.

**[Bấm — chuyển người nói]**

---

## [MINH] Slide 11 — Phân tích nguyên nhân (≈ 1 phút 30 giây)

Cảm ơn Tuấn. Trước khi đến V5, nhóm đã thử nhiều lần tối ưu: sửa lỗi Bellman target trong DQN gốc, thêm Conv1D–GRU như bài báo, ghép heuristic với DQN. Sửa lỗi thì giúp nhiều; **thêm Conv1D–GRU lại làm kết quả tệ hơn**. Và không bản nào vượt được một heuristic SLA đơn giản. Nên nhóm dừng lại và hỏi: **vi phạm còn lại thực chất đến từ đâu?**

Đây là **phát hiện then chốt** của đề tài.

*(số 4,34 %)* Thứ nhất: khoảng **4,34 % tác vụ không nút nào phục vụ được**, kể cả khi mọi hàng đợi đều trống — hoặc quá chậm, hoặc quá tốn năng lượng. Đây là **sàn vi phạm**: không bộ lập lịch nào xuống dưới được.

*(Edge 3)* Thứ hai: với tác vụ Gold nặng, **Edge 3 là nút duy nhất phục vụ kịp**. Các edge khác quá chậm; cloud thì nhanh nhưng vượt 0,35 J.

*(100 %)* Thứ ba: với SLA Heuristic, **98,8 %** phần vi phạm vượt sàn là tác vụ chỉ Edge 3 phục vụ được nhưng Edge 3 đang bận — thường vì bị lấp bởi tác vụ mà nút khác vẫn làm được. Bộ lập lịch tham lam thấy Edge 3 nhanh nên đổ tác vụ nhẹ vào; đến khi tác vụ Gold nặng đến thì hết chỗ.

**Hệ quả**: không cần mô hình lớn hơn, mà cần hai thứ — **giữ chỗ cho nút khan hiếm**, và **nhìn trước hàng đợi** sau mỗi quyết định.

**[Bấm]**

## [MINH] Slide 12 — Kiến trúc V5 (≈ 1 phút 30 giây)

V5 — Reserved Afterstate DRL — được thiết kế đúng cho hai nhu cầu đó, cộng một cách huấn luyện ổn định.

*(thẻ 1)* **Giữ chỗ mềm.** Gán vào Edge 3 một tác vụ mà nơi khác vẫn phục vụ được thì chịu thêm chi phí nhỏ ρ = 0,1. Đây là **giá, không phải lệnh cấm** — khi tải cao, Edge 3 vẫn dùng được nếu đáng. Việc chọn Edge 3 được quyết định trên seed kiểm định 9000–9005, tách biệt với dữ liệu test.

*(thẻ 2)* **Giá trị afterstate.** Thay vì học Q(s, a) như DQN, V5 học giá trị của **hàng đợi ngay sau khi gán tác vụ**, bằng một mạng rất nhỏ 5 → 64 → 64 → 1. Hành động được chọn bằng *(chỉ công thức)* chi phí tức thời cộng γ nhân giá trị hàng đợi kế tiếp. Phần "hiện tại" tính chính xác được, mạng chỉ cần học phần "tương lai".

*(thẻ 3)* **Học ổn định.** Target TD lấy **kỳ vọng trên 16 tác vụ mẫu** thay vì một mẫu, chạy song song 25 môi trường với tốc độ xử lý ngẫu nhiên 0,65–1,3 lần, learning rate cosine.

*(dòng dưới)* Chi phí chỉ phạt **vi phạm có thể tránh** — tác vụ vô vọng không bị tính, nên tác tử không bị nhiễu. Và V5 chỉ đọc hàng đợi và tác vụ, **không cần SVRS hay lịch sử vi phạm**.

**[Bấm]**

---

## [MINH] Slide 13 — Thiết kế đánh giá (≈ 1 phút)

Để kết luận chắc chắn, nhóm chạy lại nhiều lần trên đúng benchmark của notebook.

*(bốn con số)*
- **13 phương pháp**, 43 cấu hình phương pháp × seed.
- **10 seed huấn luyện** cho SLA-DRL và V5; 5 seed cho DRL-NSLA và các bản ablation.
- **4 khối test**: khối seed 1000 đúng giao thức notebook, cộng ba khối giữ riêng 1100, 1200, 1300.
- Mỗi seed được đánh giá trên khoảng **490 nghìn tác vụ**.

Ngoài tải chuẩn còn có **4 mức tải** và **kịch bản burst**.

*(khung thống kê)* Tiêu chí thắng được **khai báo trước khi xem kết quả**: Welch t-test trên trung bình theo seed, hiệu chỉnh Holm; V5 outperform khi SLA thấp hơn với Holm p < 0,05, còn độ trễ và năng lượng được phép kém tối đa 5 %.

**[Bấm]**

## [MINH] Slide 14 — Kết quả chính (≈ 1 phút 15 giây)

Đây là bảng kết quả chính, trung bình trên 4 khối test.

*(đi từ trên xuống)*
- Round Robin / Least Queue: 14,66 %.
- DRL-NSLA — DRL không dùng SLA: 33 %, dao động rất lớn giữa các seed.
- **SLA-DRL của bài báo, tái lập: 6,69 ± 1,87 %.**
- SLA Heuristic 4,62 %; V4 — lần tối ưu trước của nhóm — 4,77 %.
- *(dòng cuối)* **V5: 4,358 %** — thấp nhất trong cả 13 phương pháp, độ trễ cũng thấp nhất, 37,8 ms.

*(chú thích)* So với SLA-DRL tái lập: V5 giảm **2,33 điểm phần trăm** vi phạm, khoảng tin cậy 95 % từ −3,66 đến −0,99, **Holm p = 0,013**. Độ trễ giảm **35,6 %**. Đổi lại năng lượng tăng **4,3 %**, vẫn trong biên 5 %.

Điểm đáng chú ý là **độ ổn định**: độ lệch chuẩn giữa 10 seed của V5 chỉ **0,001 điểm phần trăm**, so với 1,87 của SLA-DRL. Huấn luyện lần nào cũng ra gần như cùng một chính sách.

**[Bấm]**

## [MINH] Slide 15 — Năm chỉ số (≈ 45 giây)

Hình này trình bày năm chỉ số theo đúng cách bài báo làm: vi phạm, độ trễ, năng lượng, tỉ lệ hoàn thành và reward tích luỹ.

V5 tốt nhất về **vi phạm, độ trễ và tỉ lệ hoàn thành**.

*(chỉ cột đầu tiên)* Cột đầu màu xám nhạt là số Bảng 6 của bài báo, đo trên môi trường khác — **chỉ tham khảo**.

Điểm đánh đổi là **năng lượng**: V5 dùng 0,207 J mỗi tác vụ, cao hơn các baseline notebook 2,7 đến 10,6 %, vì nó giữ Edge 3 cho tác vụ Gold và đẩy bớt tác vụ khác sang nút tốn năng lượng hơn.

**[Bấm]**

## [MINH] Slide 16 — Tải nặng và tải đột biến (≈ 1 phút)

Đây là phần nhóm thấy thuyết phục nhất.

*(chỉ hình)* Ở tải nhẹ, các phương pháp tốt đều gần nhau. Nhưng **khi tải tăng, khoảng cách nới rộng**: ở mức tải nặng nhất, SLA-DRL tái lập vọt lên **12,09 %**, SLA Heuristic 5,54 %, còn V5 chỉ **4,80 %**.

Khi có burst — tốc độ xử lý giảm còn 55 % trong 200 bước — SLA-DRL lên 12,83 %, V5 chỉ **5,45 %**.

Đây là chỗ giá trị afterstate phát huy: nó **nhìn trước được hàng đợi sắp đầy**. Nhóm cũng đã kiểm tra bằng ablation: nếu chỉ giữ chỗ mà bỏ phần học, ở tải nặng nhất vi phạm tăng lên 6,75 % — nghĩa là phần học là thứ giữ V5 bền khi tải tăng.

**[Bấm]**

---

## [MINH] Slide 17 — Giới hạn (≈ 1 phút)

Nhóm muốn nói thẳng bốn giới hạn.

1. **Benchmark**: đây là notebook tái lập, không hoàn toàn giống môi trường gốc của tác giả, nên các baseline như FIFO, Round Robin không ra đúng số của bài báo. So với Bảng 6 chỉ mang tính tham khảo.
2. **Ngân sách huấn luyện**: SLA-DRL tái lập học 200 episode × 200 tác vụ, ít hơn nhiều so với 5.000 × 500 của bài báo. V5 học 500 episode × 500 tác vụ — cũng chỉ khoảng một phần mười ngân sách bài báo — nhưng đã gần chạm sàn. **Đây là giới hạn quan trọng nhất**: SLA-DRL huấn luyện đủ ngân sách có thể thu hẹp khoảng cách.
3. **Năng lượng**: V5 tốn hơn baseline notebook 2,7–10,6 %, và không đạt biên +5 % so với một số phương pháp như FIFO, EAG, V4.
4. **Kiến thức miền và trần**: việc chọn Edge 3 đến từ phân tích môi trường. Và vì V5 chỉ còn cách sàn 0,02 điểm, **SLA gần như không còn chỗ để cải thiện** trên benchmark này.

**[Bấm]**

## [MINH] Slide 18 — Kết luận (≈ 1 phút)

*(đọc tiêu đề)* Thông điệp chính: **hiểu nút cổ chai hiệu quả hơn tăng độ phức tạp mô hình**.

Thêm Conv1D–GRU không giúp. Thứ giúp là phân tích để thấy cả bài toán xoay quanh **một nút khan hiếm duy nhất**, rồi thiết kế đúng cho nó.

*(ba con số)*
- Vi phạm SLA giảm **2,33 điểm phần trăm** so với SLA-DRL tái lập, từ 6,69 xuống 4,36 %, có ý nghĩa thống kê.
- Độ trễ giảm **35,6 %**, đổi lại năng lượng tăng 4,3 %.
- V5 chỉ còn cách **sàn lý thuyết 0,02 điểm phần trăm**.

*(bước tiếp theo)* Hướng tiếp theo: huấn luyện SLA-DRL đúng ngân sách bài báo để so sánh công bằng hơn; chuyển trọng tâm sang **năng lượng**, vì SLA đã chạm sàn; và kiểm chứng trên trace thực với số nút thay đổi.

**[Bấm]**

## [MINH] Slide 19 — Cảm ơn (≈ 10 giây)

Nhóm em xin cảm ơn cô và các bạn đã lắng nghe. Trước phần hỏi đáp, nhóm xin demo nhanh cách chạy lại kết quả.

**[Bấm]**

---

## [MINH] Slide 20 — Demo (≈ 3 phút)

**Chuẩn bị trước buổi thuyết trình:**
- Mở sẵn notebook `hybrid_optimization/notebooks/Full_Benchmark_V5_vs_Baselines.ipynb` trên Kaggle hoặc Colab (hoặc Jupyter trên máy).
- **Đã chạy sẵn bản `MODE='FULL'`, `CHECKPOINTS='shipped'`** để có bảng kết quả cuối. Không chạy FULL trực tiếp vì mất 50–70 phút.
- Mở sẵn một tab thứ hai để chạy `MODE='QUICK'` trực tiếp (khoảng 1,5 phút trên máy nhóm), hoặc bỏ qua nếu thiếu thời gian.

**Lời dẫn:**

1. *(mở notebook, cell cấu hình)* Toàn bộ thí nghiệm nằm trong một notebook, chạy được trên Kaggle hoặc Colab mà không cần tải thêm gì: mã nguồn và các model đã huấn luyện được đóng gói sẵn bên trong. Chỉ có hai tham số: `MODE` là QUICK để chạy thử hoặc FULL để chạy đầy đủ, và `CHECKPOINTS` là dùng model có sẵn hoặc huấn luyện lại.
2. *(bấm Run All trên tab QUICK, để chạy nền)* Bản QUICK chạy mọi phương pháp với số episode rất nhỏ, chỉ để kiểm tra pipeline.
3. *(chuyển sang tab FULL đã chạy, cuộn đến bảng tổng hợp)* Đây là kết quả bản đầy đủ. Dòng V5 là **4,358 %**, SLA-DRL tái lập **6,69 %**. *(chỉ cột `SLA_diff_vs_local`)* Cột này so với kết quả nhóm chạy trên máy: bằng 0, tức là **ai chạy lại cũng ra đúng các con số trong bài trình bày**.
4. *(cuộn tới phần kiểm tra notebook gốc)* Ở đây các baseline của khối seed 1000 được so với số mà notebook gốc in ra — khớp tuyệt đối.
5. *(cuộn tới hình và file zip)* Cuối cùng notebook vẽ lại các hình trong slide và đóng gói toàn bộ kết quả để tải về.

*(nếu tab QUICK đã chạy xong, chỉ dòng cuối)* Bản QUICK cũng đã chạy xong toàn bộ pipeline.

Phần demo của nhóm đến đây là hết. Nhóm em rất mong nhận được câu hỏi và góp ý của cô và các bạn.

## Slide 21 — Đóng góp công việc (dự phòng)

Không trình bày chủ động. Chiếu khi được hỏi về phân công: **năm thành viên đóng góp đều nhau, mỗi người 20 %**; phần việc cụ thể từng người như ở slide 2.

---

## Chuẩn bị hỏi đáp

Mục nào thuộc phần bài báo và tái lập thì **Tuấn** trả lời; phần V5 và đánh giá thì **Minh** trả lời.

**H1. So sánh có công bằng không, khi SLA-DRL chỉ được huấn luyện 200 × 200?** *(Minh)*
Đây là ngân sách của chính notebook tái lập, và notebook ra 6,65 % — sát 6,3 % của bài báo. Nhóm vẫn thừa nhận đây là giới hạn lớn nhất và đã chuẩn bị notebook Kaggle chạy đúng 5.000 × 500. Lưu ý thêm: ngay cả seed tốt nhất của SLA-DRL (4,65 %) vẫn cao hơn V5 (4,36 %), và V5 cũng chỉ học khoảng một phần mười ngân sách bài báo.

**H2. Vì sao baseline trong notebook khác Bảng 6 nhiều như vậy?** *(Tuấn)*
Tác giả không công bố mã môi trường; notebook tái lập tự xây dựng môi trường với tham số riêng (tốc độ nút, ngưỡng 0,35 J, tốc độ giải phóng hàng đợi). Trong môi trường này FIFO dồn mọi tác vụ vào một hàng đợi nên vi phạm gần 100 %. Vì thế nhóm chỉ so sánh chính trên cùng benchmark notebook, còn Bảng 6 để tham khảo.

**H3. Sàn 4,34 % được tính thế nào?** *(Minh)*
Với từng tác vụ trong tập test, nhóm kiểm tra từng nút khi **hàng đợi trống**: nếu không nút nào vừa kịp deadline vừa ≤ 0,35 J thì tác vụ đó vi phạm với mọi bộ lập lịch. Tỉ lệ này là 4,23–4,41 % tuỳ khối test, trung bình 4,34 %.

**H4. Chọn Edge 3 bằng tay có phải dùng kiến thức miền không?** *(Minh)*
Có, và nhóm ghi rõ ở phần giới hạn. Nhưng việc chọn làm trên seed kiểm định 9000–9005, không chạm dữ liệu test. Về nguyên tắc có thể tìm tự động: với mỗi nút, đếm tỉ lệ tác vụ mà **chỉ** nút đó phục vụ được.

**H5. Mỗi thành phần của V5 đóng góp bao nhiêu? (ablation)** *(Minh)*
- Bỏ giữ chỗ: vi phạm tăng 0,24 điểm ở tải chuẩn (Holm p = 0,0004) → giữ chỗ là nguồn lợi ích chính ở tải thường.
- Chỉ giữ chỗ, không học: tải chuẩn 4,41 %, nhưng tải nặng nhất lên 6,75 % (V5 đầy đủ 4,80 %) → phần học giữ V5 bền khi tải tăng.
- Cần nói thẳng: ở tải chuẩn, V5 chỉ hơn "chỉ giữ chỗ" 0,018 điểm — có ý nghĩa thống kê nhưng nhỏ về thực tế.

**H6. Tại sao thêm Conv1D–GRU lại tệ hơn?** *(Minh)*
Trong lần tối ưu V2, thêm Conv1D–GRU làm vi phạm tăng từ 4,6 % lên khoảng 11 % trên tập test của nhóm. Nhận định của nhóm (chưa có thí nghiệm riêng để kiểm chứng): state của bài toán là trạng thái hàng đợi hiện tại, gần như Markov, nên chuỗi thời gian không thêm nhiều thông tin, trong khi mô hình lớn hơn khó học hơn với cùng ngân sách.

**H7. Vì sao V5 ổn định giữa các seed như vậy?** *(Minh)*
Chi phí tức thời được tính chính xác chứ không phải học; target TD lấy kỳ vọng trên 16 tác vụ mẫu nên ít nhiễu; mạng nhỏ với 5 đặc trưng và lr cosine. Nhờ đó các seed hội tụ về gần như cùng một chính sách.

**H8. p-value rất nhỏ có nghĩa là gì?** *(Minh)*
V5 gần như tất định, baseline thì tất định hoàn toàn, nên t-test cho p cực nhỏ kể cả khi hiệu nhỏ. Vì vậy nhóm luôn báo kèm độ lớn hiệu (điểm % và CI95), không chỉ p-value.

**H9. Tại sao năng lượng của V5 cao hơn?** *(Minh)*
Để giữ Edge 3 cho tác vụ Gold, một số tác vụ khác được chuyển sang cloud hoặc nút có hệ số năng lượng cao hơn. Đây là đánh đổi có chủ đích: +4,3 % năng lượng so với SLA-DRL để giảm 2,33 điểm vi phạm và 35,6 % độ trễ.

**H10. Kết quả có tổng quát hoá sang môi trường khác không?** *(Minh)*
Chưa chứng minh; kết quả chỉ đo trên môi trường notebook với 5 nút cố định. Ý tưởng — tìm tài nguyên khan hiếm, giữ chỗ mềm, và học giá trị afterstate — có thể áp dụng chung, nhưng cần kiểm chứng trên trace thực và cụm có số nút thay đổi.

**H11. Vì sao SLA-DRL không tất định khi chạy lại?** *(Tuấn)*
PyTorch dùng các phép toán không hoàn toàn tất định giữa các lần chạy và các máy; với DQN, sai khác nhỏ ở đầu tích luỹ dần qua replay và target network. Huấn luyện lại seed 0 trùng tới episode 10 rồi lệch. Vì vậy nhóm báo cáo theo trung bình 10 seed, và đánh giá các checkpoint cố định — phần đánh giá thì tất định và chạy lại ra đúng số.
