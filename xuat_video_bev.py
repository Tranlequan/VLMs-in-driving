import sqlite3
import pandas as pd
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import Affine2D
import numpy as np
import imageio.v2 as imageio
import io

DB_PATH = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
conn = sqlite3.connect(DB_PATH)

# Lấy 40 khung hình liên tiếp để dựng video
query_frames = """
    SELECT DISTINCT p.timestamp, p.token
    FROM lidar_pc p
    JOIN lidar_box b ON b.lidar_pc_token = p.token
    ORDER BY p.timestamp ASC
    LIMIT 40;
"""
frames = pd.read_sql_query(query_frames, conn)

COLORS = {
    'inFrontOf': '#1b7837',
    'behind': '#762a83',
    'leftOf': '#0088cc',
    'rightOf': '#d95f02',
    'frontLeftOf': '#8cc63f',
    'frontRightOf': '#e6ab02',
}

def render_frame_on_ax(ax, df_boxes, ego_row, theta_s, step_idx, ts):
    ax.set_facecolor('#f4f3ef')
    for r_line in [-10.5, -7.0, -3.5, 0.0, 3.5, 7.0, 10.5]:
        ax.axvline(r_line, color='#dcd6ce', linestyle='-', linewidth=1.1, zorder=1)

    l_vals = np.linspace(1.0, 45.0, 100)
    w_vals = 2.5 + 0.30 * l_vals
    ax.fill_betweenx(l_vals, -w_vals, w_vals, color='#a8e6cf', alpha=0.22, zorder=1)

    # Vẽ xe Ego
    ego_w, ego_l = 2.0, 4.8
    ego_rect = patches.Rectangle((-ego_w/2, -ego_l/2), ego_w, ego_l,
                                 linewidth=1.5, edgecolor='#08306b', facecolor='#2171b5', zorder=5)
    ax.add_patch(ego_rect)
    ax.annotate('', xy=(0, 6.5), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color='black', lw=2.0), zorder=6)

    x_s, y_s = ego_row['x'], ego_row['y']
    plotted_labels = set()

    for _, b in df_boxes.iterrows():
        dx, dy = b['x'] - x_s, b['y'] - y_s
        l_so = dx * math.cos(theta_s) + dy * math.sin(theta_s)
        r_so = -dx * math.sin(theta_s) + dy * math.cos(theta_s)

        if -18 <= l_so <= 45 and -20 <= r_so <= 20:
            w_box = b['width'] if b['width'] > 0 else 1.9
            l_box = b['length'] if b['length'] > 0 else 4.5
            rel_yaw_deg = math.degrees(b['yaw'] - theta_s)
            px, py = -r_so, l_so

            rect = patches.Rectangle((-w_box/2, -l_box/2), w_box, l_box,
                                     linewidth=0.9, edgecolor='#2ca25f', facecolor='#74c476', alpha=0.85, zorder=3)
            t = Affine2D().rotate_deg(rel_yaw_deg).translate(px, py) + ax.transData
            rect.set_transform(t)
            ax.add_patch(rect)

            w_l = 2.5 + 0.30 * abs(l_so)
            pred = None
            if l_so >= 1.0 and ((abs(l_so) <= 2.0 and abs(r_so) < 0.75) or (abs(l_so) > 2.0 and abs(r_so) <= w_l)):
                pred = 'inFrontOf'
            elif l_so <= -1.0 and ((abs(l_so) <= 2.0 and abs(r_so) < 0.75) or (abs(l_so) > 2.0 and abs(r_so) <= w_l)):
                pred = 'behind'
            elif abs(l_so) <= 2.0 and r_so >= 0.75:
                pred = 'leftOf'
            elif abs(l_so) <= 2.0 and r_so <= -0.75:
                pred = 'rightOf'
            elif l_so > 2.0 and r_so > w_l and abs(r_so) <= 12.0 and l_so <= 30.0:
                pred = 'frontLeftOf'
            elif l_so > 2.0 and r_so < -w_l and abs(r_so) <= 12.0 and l_so <= 30.0:
                pred = 'frontRightOf'

            dist = math.sqrt(l_so**2 + r_so**2)
            if pred in COLORS and dist <= 32.0:
                if pred not in plotted_labels:
                    plotted_labels.add(pred)
                    ax.plot([], [], color=COLORS[pred], lw=2.5, label=pred)
                ax.annotate('', xy=(px, py), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", color=COLORS[pred], lw=1.8,
                                            connectionstyle="arc3,rad=0.08"), zorder=4)

    ax.set_xlim(-20, 20)
    ax.set_ylim(-15, 45)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.5, color='gray')
    ax.set_title(f"Frame t_{step_idx+1} | Timestamp: {ts}", fontsize=11, fontweight='bold')

# A. Tạo Video MP4 từ 40 khung hình
video_frames = []
saved_snapshots = {}

print("Đang kết xuất 40 khung hình cho video...")
for idx, row in frames.iterrows():
    ts = row['timestamp']
    ego = pd.read_sql_query(f"SELECT * FROM ego_pose ORDER BY ABS(timestamp - {ts}) ASC LIMIT 1;", conn).iloc[0]
    qw, qx, qy, qz = ego['qw'], ego['qx'], ego['qy'], ego['qz']
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    df_boxes = pd.read_sql_query("SELECT * FROM lidar_box WHERE lidar_pc_token = ?;", conn, params=(row['token'],))

    if idx in [5, 20, 35]:
        saved_snapshots[idx] = (df_boxes, ego, yaw, ts)

    fig, ax = plt.subplots(figsize=(7, 9), facecolor='#f8f9fa')
    render_frame_on_ax(ax, df_boxes, ego, yaw, idx, ts)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    video_frames.append(imageio.imread(buf))

conn.close()

imageio.mimsave("predicate_kg_inspection_video.mp4", video_frames, fps=5)
print("1. ĐÃ XUẤT VIDEO THÀNH CÔNG: predicate_kg_inspection_video.mp4")

# B. Xuất bức ảnh ghép 3 cột (t1 < t2 < t3) chuẩn bố cục Figure 2 của bài báo
fig, axes = plt.subplots(1, 3, figsize=(18, 8), facecolor='white')
for col_i, (frame_idx, label_t) in enumerate(zip([5, 20, 35], ["t_1 (Khung 6)", "t_2 (Khung 21)", "t_3 (Khung 36)"])):
    df_b, ego_r, yaw_r, ts_r = saved_snapshots[frame_idx]
    render_frame_on_ax(axes[col_i], df_b, ego_r, yaw_r, frame_idx, ts_r)
    axes[col_i].set_title(f"{label_t}", fontsize=14, fontweight='bold')

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=6, fontsize=11, frameon=True)
plt.suptitle("Sự tiến triển theo thời gian của Đồ thị Vị từ Không gian (Spatial Predicate KG: t_1 < t_2 < t_3)", fontsize=15, fontweight='bold')
plt.savefig("figure2_temporal_t1_t2_t3.png", dpi=300, bbox_inches='tight')
plt.close(fig)
print("2. ĐÃ XUẤT ẢNH 3 THỜI ĐIỂM (t1, t2, t3): figure2_temporal_t1_t2_t3.png")