import glob
import math
import sqlite3
import numpy as np
import matplotlib.pyplot as plt

# 1. Tự động tìm file .db của nuPlan trong thư mục hiện tại hoặc thư mục con
db_files = glob.glob("**/*.db", recursive=True)
if not db_files:
    raise FileNotFoundError("Không tìm thấy file .db nào trong thư mục KPDL!")
DB_PATH = db_files[0]
print(f"[INFO] Đang sử dụng dữ liệu: {DB_PATH}")

NUM_FRAMES = 50
NOISE_STD = 0.8  # Giả lập sai số cảm biến Camera/LiDAR 3D (0.8m)
np.random.seed(42)


def quat_to_yaw(qw, qx, qy, qz):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def check_in_front_of(ego_x, ego_y, ego_yaw, obj_x, obj_y):
    dx = obj_x - ego_x
    dy = obj_y - ego_y
    l_so = dx * math.cos(ego_yaw) + dy * math.sin(ego_yaw)
    r_so = -dx * math.sin(ego_yaw) + dy * math.cos(ego_yaw)
    w_l = 2.5 + 0.30 * abs(l_so)
    return (l_so >= 1.0) and (abs(r_so) <= w_l)


class KalmanFilter2D:
    """Bộ lọc Kalman 2D (Constant Velocity) làm mượt quỹ đạo phương tiện."""

    def __init__(self, init_x, init_y, noise_std=0.8):
        self.x = np.array([init_x, init_y, 0.0, 0.0], dtype=float)
        self.P = np.diag([noise_std**2, noise_std**2, 10.0, 10.0])
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        self.R = np.eye(2) * (noise_std**2)

    def step(self, meas_x, meas_y, dt):
        dt = max(0.01, min(dt, 0.5))
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)
        # Nhiễu quá trình (cho phép xe tăng tốc / chuyển làn mượt)
        q = 1.5
        Q = q * np.array([
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2],
        ], dtype=float)

        # Predict
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        # Update
        z = np.array([meas_x, meas_y], dtype=float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[0], self.x[1]


# 2. Truy xuất 50 khung hình liên tiếp từ SQLite
conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

cur.execute("""
    SELECT lp.token, lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz
    FROM lidar_pc lp
    JOIN ego_pose ep ON lp.ego_pose_token = ep.token
    ORDER BY lp.timestamp ASC
    LIMIT ?
""", (NUM_FRAMES,))
frames = cur.fetchall()

trackers = {}       # track_token -> (KalmanFilter2D, last_timestamp)
prev_state = {}     # track_token -> (gt, noisy, kf) ở khung trước để đếm nhấp nháy

y_gt, y_noisy, y_kf = [], [], []
err_noisy, err_kf = [], []
flips_gt = flips_noisy = flips_kf = 0

for lp_token, ts, ex, ey, qw, qx, qy, qz in frames:
    ego_yaw = quat_to_yaw(qw, qx, qy, qz)
    cur.execute("""
        SELECT track_token, x, y
        FROM lidar_box
        WHERE lidar_pc_token = ?
    """, (lp_token,))
    boxes = cur.fetchall()

    for track_id, ox, oy in boxes:
        # Nhiễu cảm biến giả lập
        nx = ox + np.random.normal(0.0, NOISE_STD)
        ny = oy + np.random.normal(0.0, NOISE_STD)

        # Bộ lọc Kalman theo từng ID xe
        if track_id not in trackers:
            kf = KalmanFilter2D(nx, ny, noise_std=NOISE_STD)
            fx, fy = nx, ny
            trackers[track_id] = (kf, ts)
        else:
            kf, last_ts = trackers[track_id]
            dt = (ts - last_ts) / 1e6
            fx, fy = kf.step(nx, ny, dt)
            trackers[track_id] = (kf, ts)

        # Đánh giá vị từ inFrontOf(S, O)
        gt_val = check_in_front_of(ex, ey, ego_yaw, ox, oy)
        noisy_val = check_in_front_of(ex, ey, ego_yaw, nx, ny)
        kf_val = check_in_front_of(ex, ey, ego_yaw, fx, fy)

        y_gt.append(gt_val)
        y_noisy.append(noisy_val)
        y_kf.append(kf_val)

        err_noisy.append(math.hypot(nx - ox, ny - oy))
        err_kf.append(math.hypot(fx - ox, fy - oy))

        # Đếm số lần nhảy trạng thái (flickering) giữa 2 khung liên tiếp
        if track_id in prev_state:
            pgt, pnoisy, pkf = prev_state[track_id]
            if gt_val != pgt:
                flips_gt += 1
            if noisy_val != pnoisy:
                flips_noisy += 1
            if kf_val != pkf:
                flips_kf += 1
        prev_state[track_id] = (gt_val, noisy_val, kf_val)

conn.close()


def calc_metrics(gt, pred):
    gt = np.array(gt, dtype=bool)
    pred = np.array(pred, dtype=bool)
    acc = np.mean(gt == pred) * 100.0
    tp = np.sum(gt & pred)
    fp = np.sum((~gt) & pred)
    fn = np.sum(gt & (~pred))
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn) * 100.0
    wrong = int(fp + fn)
    return acc, f1, wrong


acc_n, f1_n, wrong_n = calc_metrics(y_gt, y_noisy)
acc_k, f1_k, wrong_k = calc_metrics(y_gt, y_kf)
rmse_n = float(np.sqrt(np.mean(np.square(err_noisy))))
rmse_k = float(np.sqrt(np.mean(np.square(err_kf))))
false_flips_n = max(0, flips_noisy - flips_gt)
false_flips_k = max(0, flips_kf - flips_gt)

print("\n" + "=" * 74)
print(f"THỰC NGHIỆM CẢI TIẾN: GIẢ LẬP NHIỄU CẢM BIẾN (sigma={NOISE_STD}m) & KALMAN FILTER")
print(f"Tổng mẫu khảo sát: {len(y_gt)} lượt phát hiện trên {len(frames)} khung hình nuPlan")
print("=" * 74)
print(f"{'Cấu hình dữ liệu':<28} | {'RMSE (m)':>8} | {'F1 (%)':>7} | {'Lỗi (lượt)':>10} | {'Nhấp nháy sai':>13}")
print("-" * 74)
print(f"{'1. Dữ liệu chuẩn (Oracle)':<28} | {'0.00':>8} | {'100.00':>7} | {'0':>10} | {'0':>13}")
print(f"{'2. Nhiễu cảm biến thô':<28} | {rmse_n:>8.2f} | {f1_n:>7.2f} | {wrong_n:>10d} | {false_flips_n:>13d}")
print(f"{'3. Cải tiến (+ Kalman)':<28} | {rmse_k:>8.2f} | {f1_k:>7.2f} | {wrong_k:>10d} | {false_flips_k:>13d}")
print("=" * 74)
print(f"=> Giảm sai số vị trí RMSE : {(1 - rmse_k / rmse_n) * 100:.1f}%")
print(f"=> Giảm lỗi phân loại vị từ: {(1 - wrong_k / max(1, wrong_n)) * 100:.1f}%")
print(f"=> Giảm nhấp nháy vùng biên: {(1 - false_flips_k / max(1, false_flips_n)) * 100:.1f}%")

# 3. Xuất biểu đồ trực quan để chèn vào Slide 27
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)

# Biểu đồ 1: Sai số vị trí RMSE (m)
labels = ["Nhiễu cảm biến thô", "Sau Kalman Filter"]
axes[0].bar(labels, [rmse_n, rmse_k], color=["#d9534f", "#2e7d32"], width=0.5)
axes[0].set_title("Sai số vị trí RMSE (m) ↓", fontweight="bold")
axes[0].set_ylabel("Mét (m)")
for i, v in enumerate([rmse_n, rmse_k]):
    axes[0].text(i, v + 0.03, f"{v:.2f}m", ha="center", fontweight="bold")

# Biểu đồ 2: Số lỗi phân loại & Nhấp nháy trạng thái
x = np.arange(2)
w = 0.35
b1 = axes[1].bar(x - w/2, [wrong_n, false_flips_n], w, label="Nhiễu cảm biến thô", color="#d9534f")
b2 = axes[1].bar(x + w/2, [wrong_k, false_flips_k], w, label="Sau Kalman Filter", color="#2e7d32")
axes[1].set_xticks(x)
axes[1].set_xticklabels(["Lỗi phân loại inFrontOf", "Nhấp nháy trạng thái"])
axes[1].set_title("Giảm lỗi vị từ & nhấp nháy vùng biên ↓", fontweight="bold")
axes[1].legend()
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 1, f"{int(h)}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig("so_sanh_kalman_filter.png", dpi=150)
print("\n[OK] Đã xuất biểu đồ: so_sanh_kalman_filter.png")