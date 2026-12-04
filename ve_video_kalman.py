import glob
import math
import sqlite3
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

db_files = glob.glob("**/*.db", recursive=True)
if not db_files:
    raise FileNotFoundError("Không tìm thấy file .db nào trong thư mục KPDL!")
DB_PATH = db_files[0]

NUM_FRAMES = 50
NOISE_STD = 0.8
np.random.seed(42)


def quat_to_yaw(qw, qx, qy, qz):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def to_local_and_check(ego_x, ego_y, ego_yaw, obj_x, obj_y):
    dx = obj_x - ego_x
    dy = obj_y - ego_y
    l_so = dx * math.cos(ego_yaw) + dy * math.sin(ego_yaw)
    r_so = -dx * math.sin(ego_yaw) + dy * math.cos(ego_yaw)
    w_l = 2.5 + 0.30 * abs(l_so)
    in_front = (l_so >= 1.0) and (abs(r_so) <= w_l)
    return l_so, r_so, in_front


class KalmanFilter2D:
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
        q = 1.5
        Q = q * np.array([
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2],
        ], dtype=float)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        z = np.array([meas_x, meas_y], dtype=float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[0], self.x[1]


# 1. Thu thập dữ liệu 50 khung hình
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

trackers = {}
frame_records = []
track_history = {}  # track_id -> list of dicts

for f_idx, (lp_token, ts, ex, ey, qw, qx, qy, qz) in enumerate(frames):
    ego_yaw = quat_to_yaw(qw, qx, qy, qz)
    cur.execute("SELECT track_token, x, y FROM lidar_box WHERE lidar_pc_token = ?", (lp_token,))
    boxes = cur.fetchall()

    cur_frame = []
    for tid, ox, oy in boxes:
        nx = ox + np.random.normal(0.0, NOISE_STD)
        ny = oy + np.random.normal(0.0, NOISE_STD)
        if tid not in trackers:
            kf = KalmanFilter2D(nx, ny, NOISE_STD)
            fx, fy = nx, ny
            trackers[tid] = (kf, ts)
        else:
            kf, last_ts = trackers[tid]
            fx, fy = kf.step(nx, ny, (ts - last_ts) / 1e6)
            trackers[tid] = (kf, ts)

        gl, gr, g_in = to_local_and_check(ex, ey, ego_yaw, ox, oy)
        nl, nr, n_in = to_local_and_check(ex, ey, ego_yaw, nx, ny)
        kl, kr, k_in = to_local_and_check(ex, ey, ego_yaw, fx, fy)

        rec = {
            "frame": f_idx, "tid": tid,
            "gl": gl, "gr": gr, "g_in": g_in,
            "nl": nl, "nr": nr, "n_in": n_in,
            "kl": kl, "kr": kr, "k_in": k_in,
        }
        cur_frame.append(rec)
        track_history.setdefault(tid, []).append(rec)
    frame_records.append(cur_frame)

conn.close()

# 2. Tìm phương tiện ở vùng biên bị nhấp nháy nhiều nhất để vẽ ảnh quá trình cải tiến
best_tid = None
best_flips = -1
for tid, hist in track_history.items():
    if len(hist) < 15:
        continue
    flips = sum(hist[i]["n_in"] != hist[i - 1]["n_in"] for i in range(1, len(hist)))
    if flips > best_flips:
        best_flips = flips
        best_tid = tid

hist = track_history[best_tid]
f_nums = [h["frame"] for h in hist]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

# Subplot trái: Quỹ đạo phóng to ngay vùng biên hành lang w(l)
l_vals = np.linspace(min(h["gl"] for h in hist) - 3, max(h["gl"] for h in hist) + 3, 100)
w_vals = 2.5 + 0.30 * np.abs(l_vals)
axes[0].fill_betweenx(l_vals, -w_vals, w_vals, color="#c8e6c9", alpha=0.45, label="Hành lang inFrontOf = True")
axes[0].plot(w_vals, l_vals, "g--", lw=1.2)
axes[0].plot(-w_vals, l_vals, "g--", lw=1.2)

axes[0].plot([h["gr"] for h in hist], [h["gl"] for h in hist], "k--", lw=2.0, label="Quỹ đạo chuẩn (Oracle)")
axes[0].plot([h["nr"] for h in hist], [h["nl"] for h in hist], "r-o", lw=1.0, ms=3.5, alpha=0.75, label="Nhiễu cảm biến thô")
axes[0].plot([h["kr"] for h in hist], [h["kl"] for h in hist], "b-", lw=2.2, label="Sau lọc Kalman 2D")

axes[0].set_xlim(min(h["nr"] for h in hist) - 2, max(h["nr"] for h in hist) + 2)
axes[0].set_ylim(min(h["nl"] for h in hist) - 2, max(h["nl"] for h in hist) + 2)
axes[0].set_xlabel("Trục ngang r_SO (m)")
axes[0].set_ylabel("Trục dọc l_SO (m)")
axes[0].set_title(f"Phóng to quỹ đạo xe vùng biên (ID: {best_tid[:6]})", fontweight="bold")
axes[0].legend(loc="best", fontsize=8)
axes[0].grid(True, linestyle=":", alpha=0.6)

# Subplot phải: Trạng thái inFrontOf (True/False) theo thời gian
axes[1].step(f_nums, [int(h["g_in"]) + 2.4 for h in hist], where="mid", color="black", lw=2, label="Chuẩn (Oracle)")
axes[1].step(f_nums, [int(h["n_in"]) + 1.2 for h in hist], where="mid", color="#d9534f", lw=1.8, label="Nhiễu thô (nhấp nháy)")
axes[1].step(f_nums, [int(h["k_in"]) + 0.0 for h in hist], where="mid", color="#1976d2", lw=2, label="Sau Kalman 2D (ổn định)")
axes[1].set_yticks([0, 1, 1.2, 2.2, 2.4, 3.4])
axes[1].set_yticklabels(["F", "T", "F", "T", "F", "T"])
axes[1].set_xlabel("Chỉ số khung hình (Frame)")
axes[1].set_title("Độ ổn định vị từ inFrontOf qua chuỗi thời gian", fontweight="bold")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(True, axis="x", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("minh_hoa_quy_dao_kalman.png", dpi=150)
plt.close(fig)
print("[OK] Đã xuất ảnh quá trình cải tiến: minh_hoa_quy_dao_kalman.png")

# 3. Xuất video so sánh song song BEV (Trái: Nhiễu thô | Phải: Sau Kalman)
print("[INFO] Đang kết xuất video so_sanh_kalman_bev.mp4 (50 khung hình)...")
video_writer = None
l_corr = np.linspace(1.0, 45.0, 50)
w_corr = 2.5 + 0.30 * l_corr

for f_idx, cur_frame in enumerate(frame_records):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), dpi=110)
    titles = [f"Nhiễu cảm biến thô (Frame {f_idx+1}/50)", f"Cải tiến: Sau Kalman 2D (Frame {f_idx+1}/50)"]
    keys = [("nr", "nl", "n_in"), ("kr", "kl", "k_in")]

    for ax, title, (rk, lk, ik) in zip(axes, titles, keys):
        ax.fill_betweenx(l_corr, -w_corr, w_corr, color="#c8e6c9", alpha=0.4)
        ax.plot(w_corr, l_corr, "g--", lw=1)
        ax.plot(-w_corr, l_corr, "g--", lw=1)
        ax.scatter([0], [0], color="blue", marker="s", s=90, zorder=5)
        ax.arrow(0, 0, 0, 4, head_width=1.0, head_length=1.2, fc="blue", ec="blue", zorder=5)

        for r in cur_frame:
            rx, ry, pred, gt = r[rk], r[lk], r[ik], r["g_in"]
            if abs(rx) > 25 or ry < -15 or ry > 45:
                continue
            if pred != gt:
                ax.scatter([rx], [ry], color="orange", edgecolors="black", s=55, zorder=4)  # Lỗi phân loại
            elif pred:
                ax.scatter([rx], [ry], color="#2e7d32", s=32, zorder=3)  # Đúng: trong hành lang
            else:
                ax.scatter([rx], [ry], color="#d9534f", s=26, alpha=0.75, zorder=2)  # Đúng: ngoài hành lang

        ax.set_xlim(-25, 25)
        ax.set_ylim(-15, 45)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_xlabel("Trục ngang r_SO (m)")
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Trục dọc l_SO (m)")
    fig.suptitle("So sánh trực quan BEV: Chấm cam viền đen = Phân loại sai inFrontOf", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.canvas.draw()

    img = np.asarray(fig.canvas.buffer_rgba())
    frame_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    plt.close(fig)

    if video_writer is None:
        h, w, _ = frame_bgr.shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter("so_sanh_kalman_bev.mp4", fourcc, 5.0, (w, h))
    video_writer.write(frame_bgr)

video_writer.release()
print("[OK] Đã xuất video so sánh: so_sanh_kalman_bev.mp4")