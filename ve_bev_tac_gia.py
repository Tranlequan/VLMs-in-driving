import sqlite3
import pandas as pd
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import Affine2D
import numpy as np

DB_PATH = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
conn = sqlite3.connect(DB_PATH)

# 1. Tìm khung hình có nhiều xe xung quanh
query_frames = """
    SELECT DISTINCT p.timestamp, p.token
    FROM lidar_pc p
    JOIN lidar_box b ON b.lidar_pc_token = p.token
    ORDER BY p.timestamp ASC
    LIMIT 30;
"""
frames = pd.read_sql_query(query_frames, conn)

target_token, target_ts, ego_row, theta_s = None, None, None, 0

for _, row in frames.iterrows():
    ts = row['timestamp']
    ego = pd.read_sql_query(f"SELECT * FROM ego_pose ORDER BY ABS(timestamp - {ts}) ASC LIMIT 1;", conn).iloc[0]
    qw, qx, qy, qz = ego['qw'], ego['qx'], ego['qy'], ego['qz']
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    boxes = pd.read_sql_query("SELECT * FROM lidar_box WHERE lidar_pc_token = ?;", conn, params=(row['token'],))
    
    front_count = 0
    for _, b in boxes.iterrows():
        dx, dy = b['x'] - ego['x'], b['y'] - ego['y']
        l = dx * math.cos(yaw) + dy * math.sin(yaw)
        r = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if 2.0 <= l <= 35.0 and abs(r) <= (2.5 + 0.30 * abs(l)):
            front_count += 1
    if front_count >= 4:
        target_token, target_ts, ego_row, theta_s = row['token'], ts, ego, yaw
        break

df_boxes = pd.read_sql_query("SELECT * FROM lidar_box WHERE lidar_pc_token = ?;", conn, params=(target_token,))
conn.close()

# 2. Khởi tạo đồ thị phong cách Figure 2 của bài báo
fig, ax = plt.subplots(figsize=(10, 12), facecolor='#f8f9fa')
ax.set_facecolor('#f4f3ef')

# Vẽ lưới nền và làn đường giả lập theo hướng xe Ego
for r_line in [-10.5, -7.0, -3.5, 0.0, 3.5, 7.0, 10.5]:
    ax.axvline(r_line, color='#dcd6ce', linestyle='-', linewidth=1.2, zorder=1)

# Vẽ hành lang w(l) = 2.5 + 0.30*|l| mờ phía dưới
l_vals = np.linspace(1.0, 45.0, 100)
w_vals = 2.5 + 0.30 * l_vals
ax.fill_betweenx(l_vals, -w_vals, w_vals, color='#a8e6cf', alpha=0.22, zorder=1)

# Bảng màu chuẩn theo Figure 2 của tác giả (trang 7)
COLORS = {
    'inFrontOf': '#1b7837',     # Xanh lá đậm
    'behind': '#762a83',        # Tím
    'leftOf': '#0088cc',        # Xanh dương
    'rightOf': '#d95f02',       # Cam
    'frontLeftOf': '#8cc63f',   # Xanh nõn chuối
    'frontRightOf': '#e6ab02',  # Vàng đậm
}

# 3. Vẽ xe chủ thể (Ego Vehicle) - Hộp chữ nhật xanh dương đậm tại (0, 0)
ego_w, ego_l = 2.0, 4.8
ego_rect = patches.Rectangle((-ego_w/2, -ego_l/2), ego_w, ego_l,
                             linewidth=1.5, edgecolor='#08306b', facecolor='#2171b5', zorder=5)
ax.add_patch(ego_rect)
ax.annotate('', xy=(0, 6.5), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color='black', lw=2.2), zorder=6)

# 4. Duyệt các xe xung quanh, vẽ Bounding Box xoay góc và cung đồ thị (Predicate Edges)
x_s, y_s = ego_row['x'], ego_row['y']
plotted_labels = set()

for _, b in df_boxes.iterrows():
    dx, dy = b['x'] - x_s, b['y'] - y_s
    l_so = dx * math.cos(theta_s) + dy * math.sin(theta_s)
    r_so = -dx * math.sin(theta_s) + dy * math.cos(theta_s)
    
    # Chỉ xét trong vùng nhìn BEV quanh xe Ego
    if -20 <= l_so <= 45 and -22 <= r_so <= 22:
        w_box = b['width'] if b['width'] > 0 else 1.9
        l_box = b['length'] if b['length'] > 0 else 4.5
        rel_yaw_deg = math.degrees(b['yaw'] - theta_s)
        
        # Tọa độ hiển thị trên hình: trục ngang X = -r_so (Trái ở bên trái, Phải ở bên phải), trục dọc Y = l_so
        px, py = -r_so, l_so
        
        # Vẽ hộp chữ nhật 2D (Footprint) của xe đối tượng
        rect = patches.Rectangle((-w_box/2, -l_box/2), w_box, l_box,
                                 linewidth=1, edgecolor='#2ca25f', facecolor='#74c476', alpha=0.85, zorder=3)
        t = Affine2D().rotate_deg(rel_yaw_deg).translate(px, py) + ax.transData
        rect.set_transform(t)
        ax.add_patch(rect)
        
        # Xác định vị từ không gian theo đúng Công thức (22)-(27) của bài báo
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
            
        # Vẽ đường cung đồ thị (Semantic Edge) từ xe Ego tới các xe trong bán kính gần (< 32m)
        dist = math.sqrt(l_so**2 + r_so**2)
        if pred in COLORS and dist <= 32.0:
            lbl = pred if pred not in plotted_labels else "_nolegend_"
            plotted_labels.add(pred)
            ax.annotate('', xy=(px, py), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=COLORS[pred], lw=2.0,
                                        connectionstyle="arc3,rad=0.08"), zorder=4)
            ax.plot([], [], color=COLORS[pred], lw=2.5, label=lbl)

ax.set_xlim(-22, 22)
ax.set_ylim(-18, 45)
ax.set_aspect('equal')
ax.grid(True, linestyle=':', alpha=0.5, color='gray')
ax.set_xlabel("Trục ngang tương đối (m) [Trái (-) | Phải (+)]", fontsize=11)
ax.set_ylabel("Trục dọc l_SO (m) [Sau (-) | Trước (+)]", fontsize=11)
ax.set_title("Trực quan hóa Đồ thị Vị từ Không gian (Spatial Predicate KG - Theo Figure 2)\nHộp giới hạn thực thể (Agent Footprints) & Cung quan hệ ngữ nghĩa", fontsize=12, fontweight='bold')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=True, fontsize=10)

plt.savefig("bev_figure2_paper_style.png", dpi=300, bbox_inches='tight')
print("ĐÃ XUẤT ẢNH THÀNH CÔNG: bev_figure2_paper_style.png")