# 01. DQN và Double DQN

Code: [`dqn.py`](dqn.py) · Vẽ đồ thị: [`plot.py`](plot.py)

```bash
python lessons/01_dqn/dqn.py --algo dqn ddqn --seeds 0 1 2   # ~4 phút / run trên CPU
python lessons/01_dqn/plot.py
```

## 1. Bài toán

Agent ở trạng thái `s`, chọn action `a`, nhận reward `r` và sang trạng thái `s'`.
Mục tiêu: tối đa **return có chiết khấu** `G = r₀ + γ·r₁ + γ²·r₂ + …` (γ = 0.99).

**Hàm giá trị hành động** `Q*(s, a)` = return kỳ vọng nếu làm `a` ở `s` rồi sau đó hành động tối ưu.
Biết `Q*` thì chính sách tối ưu chỉ là `π(s) = argmax_a Q*(s, a)`.

`Q*` thoả **phương trình Bellman tối ưu**:

```
Q*(s, a) = E[ r + γ · max_a' Q*(s', a') ]
```

## 2. Từ Q-learning tới DQN

Q-learning dạng bảng lưu một ô cho mỗi cặp `(s, a)` và cập nhật:

```
Q(s, a) ← Q(s, a) + α · [ r + γ·max_a' Q(s', a') − Q(s, a) ]
                         └────────── TD target ──────┘
```

PointNav có trạng thái liên tục (vị trí, vận tốc là số thực) nên không thể lập bảng.
DQN thay bảng bằng một **neural network** `Q_θ(s, ·)`: nhận `s`, trả về 5 giá trị Q cho 5 action.
Cập nhật trở thành bài toán hồi quy: kéo `Q_θ(s, a)` về phía target `y`.

```
loss(θ) = E[ Huber( Q_θ(s, a) − y ) ],      y = r + γ·(1 − done)·max_a' Q_θ⁻(s', a')
```

Làm thẳng như vậy rất bất ổn. DQN (Mnih et al., 2015) thêm **2 kỹ thuật**:

| Kỹ thuật | Vấn đề nó giải quyết |
|---|---|
| **Replay buffer** | Các bước liên tiếp tương quan mạnh. Lấy mẫu ngẫu nhiên từ bộ nhớ lớn cho batch gần độc lập, và dùng lại dữ liệu nhiều lần. |
| **Target network** `θ⁻` | Nếu target dùng chính `θ` đang học thì mỗi lần cập nhật, target cũng dịch đi: "đuổi theo cái bóng của mình". Dùng bản sao `θ⁻` đóng băng, cứ N bước mới chép `θ → θ⁻`. |

## 3. Double DQN

`max` của các ước lượng có nhiễu **luôn lệch lên**: nếu 5 action có giá trị thật bằng nhau nhưng
ước lượng có nhiễu ±1, thì `max` của 5 ước lượng gần như chắc chắn > giá trị thật.
Sai lệch này được bootstrap lan sang các trạng thái khác: **overestimation**.

Double DQN (van Hasselt et al., 2016) tách việc **chọn** và **đánh giá** action:

```
DQN :  y = r + γ · Q_θ⁻(s', argmax_a' Q_θ⁻(s', a'))     ← cùng 1 mạng chọn và đánh giá
DDQN:  y = r + γ · Q_θ⁻(s', argmax_a' Q_θ (s', a'))     ← mạng online chọn, target đánh giá
```

Nhiễu của 2 mạng khác nhau nên action "may mắn được chọn" thường không còn được đánh giá quá cao.
Thay đổi trong code chỉ có **3 dòng**.

## 4. Công thức ↔ code

| Công thức / ý tưởng | Vị trí trong `dqn.py` |
|---|---|
| Bộ nhớ `(s, a, r, s', terminated)`, lấy mẫu đều | `ReplayBuffer.add`, `ReplayBuffer.sample` |
| ε-greedy, ε giảm tuyến tính 1.0 → 0.05 | `linear_schedule`, `select_action` |
| `y = r + γ(1−done)·max Q_θ⁻(s', ·)` | `compute_td_target`, nhánh `double=False` |
| `a* = argmax Q_θ(s', ·)`, `y = r + γ(1−done)·Q_θ⁻(s', a*)` | `compute_td_target`, nhánh `double=True` |
| `Q_θ(s, a)` của đúng action đã làm | `q_net(b_obs).gather(1, b_act…)` trong `train` |
| `loss = Huber(Q_θ(s,a) − y)` | `huber_loss` ([common/nn.py](../../common/nn.py)) |
| `θ ← Adam(θ, ∇loss)` | `Adam.step` ([common/optim.py](../../common/optim.py)) |
| `θ⁻ ← θ` mỗi 1000 bước | `target_net.copy_from(q_net)` |
| Chỉ `terminated` (không phải `truncated`) chặn bootstrap | `buffer.add(..., terminated)` |

Những chi tiết hay bị làm sai:
- **`@torch.no_grad()` khi tính target.** `y` phải là hằng số. Nếu gradient chảy qua `y`,
  mạng sẽ "kéo target về phía mình" thay vì học theo target.
- **Lưu `next_obs` thật trước khi `reset`.** Nếu lưu observation sau reset, transition cuối episode sẽ sai.
- **`truncated` không được tính là kết thúc.** Hết 200 bước không có nghĩa là trạng thái đó vô giá trị.

## 5. Siêu tham số

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Mạng | 6 → 128 → 128 → 5, ReLU | |
| γ | 0.99 | tầm nhìn ~100 bước |
| Learning rate (Adam) | 5e-4 | |
| Batch | 128 | |
| Replay buffer | 100 000 | bằng tổng số bước: không transition nào bị ghi đè |
| Bắt đầu học sau | 1 000 bước | |
| Cập nhật target | mỗi 1 000 bước (hard update) | |
| ε | 1.0 → 0.05 trong 30 000 bước | |
| Gradient clipping | chuẩn L2 ≤ 10 | |
| Tổng số bước | 100 000 | |

## 6. Kết quả (3 seed, đánh giá greedy trên 20 đích cố định)

![learning curve](learning_curve.png)

| | Tới đích | Return | Số bước | Q(s₀) dự đoán | Return thật (chiết khấu) |
|---|---|---|---|---|---|
| Bộ điều khiển viết tay | 100% | 19.24 | 22.5 | | 16.24 |
| DQN | 100% | 19.50 | 20.3 | 16.71 | 16.64 |
| Double DQN | 100% | 19.44 | 20.8 | 16.63 | 16.55 |

Cả hai đều giải được bài toán, và đi **nhanh hơn** bộ điều khiển viết tay (~20 bước so với 22.5).

### Nhận xét 1: chính sách tốt có trước giá trị Q đúng

Ở 5k bước, agent đã tới đích 83–92% số lần, nhưng `Q(s₀)` dự đoán chỉ ~0.8, trong khi giá trị thật ~15.
Chính sách chỉ cần **thứ tự** giữa các action (`argmax`) đúng, không cần độ lớn đúng.
Reward shaping `10·(d_cũ − d_mới)` khiến ngay cả Q "cận thị" (chỉ nhìn reward 1 bước) cũng đã chỉ đúng hướng.

Giá trị Q lớn lên chậm, khoảng +0.35 mỗi 1000 bước: mỗi lần chép target network, thông tin
về phần thưởng ở xa chỉ lan ngược thêm một nhịp Bellman, và với γ = 0.99 cần rất nhiều nhịp mới hội tụ.

### Nhận xét 2: sụp đổ giữa chừng (35k–50k bước)

| Bước | Tới đích (DQN / DDQN) | Q dự đoán − Q thật (DQN / DDQN) |
|---|---|---|
| 25k | 100% / 100% | −7.6 / −7.7 |
| 35k | 70% / 62% | −0.4 / +0.6 |
| 45k | 33% / 28% | **+8.3 / +8.6** |
| 60k | 100% / 97% | +0.7 / +1.5 |

Khi Q dự đoán đuổi kịp rồi **vượt** giá trị thật, chính sách tạm thời hỏng, sau đó tự phục hồi.
Đây là bất ổn điển hình của tổ hợp *function approximation + bootstrapping + off-policy*
(Sutton & Barto gọi là "deadly triad"):
- Toàn bộ bề mặt Q đang dâng lên với tốc độ khác nhau ở từng vùng.
- Chênh lệch giữa các action (cỡ reward một bước, ~0.1–1) bị lấn át bởi sai số của chính quá trình dâng lên đó (tới +8).

Lưu ý: ε chạm 0.05 ở bước 30k, trùng lúc bắt đầu sụp. Đây là một yếu tố có thể góp phần,
chưa tách riêng được trong thí nghiệm này.

### Nhận xét 3: DDQN không hơn DQN trên bài này, và đó là kết quả đúng

Overestimation của DQN đến từ `max` trên các ước lượng **có nhiễu**. PointNav thì:
- tất định (cùng `s, a` luôn cho cùng `r, s'`),
- chỉ có 5 action,
- reward dày đặc.

Nên nhiễu trong ước lượng nhỏ và độ lệch do `max` cũng nhỏ. Cả hai thuật toán đều "vọt lố" +8 ở giữa quá trình,
nghĩa là cú vọt lố đó **không** chủ yếu do `max`, mà do quá trình bootstrapping nói chung.
Ưu thế của DDQN thể hiện rõ hơn khi môi trường có nhiễu (reward/chuyển trạng thái ngẫu nhiên) hoặc có nhiều action.

## 7. Bài tập tự thử

1. Đặt `--target-update 1` (gần như không có target network). Đường cong có ổn định không?
2. Đặt `--buffer-size 1000`. Buffer nhỏ ảnh hưởng thế nào tới giai đoạn sụp đổ?
3. Đặt `--eps-decay-steps 60000`. Giai đoạn sụp đổ có dời theo ε không? (kiểm tra giả thuyết ở Nhận xét 2)
4. Bỏ `@torch.no_grad()` trong `compute_td_target` và quan sát loss.
5. Sửa `buffer.add(..., terminated or truncated)` và so sánh `Q(s₀)` với return thật.
