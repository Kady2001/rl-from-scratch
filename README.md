# RL from scratch

Cài đặt các thuật toán Reinforcement Learning từ con số 0, từng bước một, để hiểu
lý thuyết được biến thành code như thế nào.

- **Environment tự viết** (`rl_envs/`), API giống Gymnasium nhưng không phụ thuộc thư viện nào ngoài NumPy.
- **Neural network tự viết** (`common/`): lớp Linear, ReLU, Huber loss, Adam, gradient clipping.
  PyTorch chỉ được dùng cho tensor và autograd, không dùng `torch.nn` / `torch.optim`.
  Phần tự viết được kiểm chứng bằng cách so với PyTorch trong `tests/`.
- **Mỗi thuật toán một thư mục** (`lessons/`), một file tự chứa toàn bộ thuật toán,
  kèm README giải thích công thức và đối chiếu công thức với từng dòng code.

## Lộ trình

| # | Thuật toán | Trạng thái |
|---|---|---|
| 01 | [DQN / Double DQN](lessons/01_dqn/) | ✅ |
| 02 | REINFORCE | ⏳ |

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest tests            # kiểm tra env và các lớp tự viết
```

## Cấu trúc

```
rl_envs/      environment: core.py (Space, Env), point_nav.py
common/       nn.py (Linear, MLP, Huber), optim.py (Adam, clip_grad_norm)
lessons/      mỗi thuật toán một thư mục: code + README + đồ thị
tests/        kiểm tra env và so sánh phần tự viết với PyTorch
```

## Environment: PointNav 2D

Một chất điểm có quán tính trong hộp [-1, 1]², phải đi tới một đích đặt ngẫu nhiên.

- **Observation** (6): vị trí, vận tốc, vector tới đích.
- **Action** (rời rạc, 5): đứng yên, đẩy ±x, đẩy ±y.
- **Reward**: `10·(d_cũ − d_mới) − 0.01` mỗi bước, `+10` khi tới đích (khoảng cách < 0.1).
- **Kết thúc**: `terminated` khi tới đích, `truncated` sau 200 bước.

Mốc tham chiếu trên 20 đích đánh giá:

| Agent | Tới đích | Return | Số bước |
|---|---|---|---|
| Random | ~8% | ~ −0.6 | ~193 |
| Bộ điều khiển viết tay (PD) | 100% | 19.24 | 22.5 |

## Ghi chú về CPU và GPU

Với mạng nhỏ (2 lớp × 256), một bước cập nhật trên CPU tốn khoảng 0.6–0.9 ms khi batch ≤ 256,
còn trên GPU khoảng 1.0–1.3 ms, do chi phí khởi chạy kernel và chuyển dữ liệu.
GPU chỉ nhanh hơn khi batch lớn (khoảng 4096). Vì vậy các bài mặc định chạy trên CPU (`--device cpu`).
