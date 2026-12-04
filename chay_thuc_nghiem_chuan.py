import sqlite3
import pandas as pd
import math
import matplotlib.pyplot as plt
import numpy as np

duong_dan_db = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
ket_noi = sqlite3.connect(duong_dan_db)

# 1. Tìm khung hình Lidar đầu tiên có xe phía trước
truy_van_frames = """
    SELECT DISTINCT p.timestamp, p.token
    FROM lidar_pc p
    JOIN lidar_box b ON b.lidar_pc_token = p.token
    ORDER BY p.timestamp ASC
    LIMIT 30;
"""
cac_khung = pd.read_sql_query(truy_van_frames, ket_noi)

target_token = None
target_ts = None
ego_row = None
theta_s = 0

for _, row in cac_khung.iterrows():
    ts = row['timestamp']
    ego = pd.read_sql_query(f"SELECT * FROM ego_pose ORDER BY ABS(timestamp - {ts}) ASC LIMIT 1;", ket_noi).iloc[0]
    qw, qx, qy, qz = ego['qw'], ego['qx'], ego['qy'], ego['qz']
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    
    boxes = pd.read_sql_query("SELECT track_token, x, y FROM lidar_box WHERE lidar_pc_token = ?;", ket_noi, params=(row['token'],))
    
    has_front = False
    for _, b in boxes.iterrows():
        dx = b['x'] - ego['x']
        dy = b['y'] - ego['y']
        l = dx * math.cos(yaw) + dy * math.sin(yaw)
        r = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if l >= 2.0 and abs(r) <= (2.5 + 0.30 * l):
            has_front = True
            break
            
    if has_front:
        target_token = row['token']
        target_ts = ts
        ego_row = ego
        theta_s = yaw
        break

# 2. Lấy danh sách xe chỉ trong khung hình này
df_boxes = pd.read_sql_query("SELECT track_token, x, y FROM lidar_box WHERE lidar_pc_token = ?;", ket_noi, params=(target_token,))
ket_noi.close()

# 3. Phép chiếu tọa độ và đánh giá vị từ
x_s, y_s = ego_row['x'], ego_row['y']
danh_sach = []

for _, b in df_boxes.iterrows():
    dx = b['x'] - x_s
    dy = b['y'] - y_s
    l_so = dx * math.cos(theta_s) + dy * math.sin(theta_s)
    r_so = -dx * math.sin(theta_s) + dy * math.cos(theta_s)
    
    w_l = 2.5 + 0.30 * max(0.0, l_so)
    in_front = (l_so >= 1.0) and (abs(r_so) <= w_l)
    
    t_id = b['track_token'].hex()[:4] if isinstance(b['track_token'], bytes) else str(b['track_token'])[:4]
    danh_sach.append({'id': t_id, 'l': l_so, 'r': r_so, 'inFront': in_front})

# 4. Vẽ đồ thị Bird's-Eye-View sạch sẽ
plt.figure(figsize=(9, 9))

# Vùng hành lang w(l) = 2.5 + 0.30*l
l_range = np.linspace(1, 45, 100)
w_range = 2.5 + 0.30 * l_range
plt.fill_betweenx(l_range, -w_range, w_range, color='#90EE90', alpha=0.35, label='Hành lang an toàn: inFrontOf = True')
plt.plot(w_range, l_range, color='green', linestyle='--', linewidth=1)
plt.plot(-w_range, l_range, color='green', linestyle='--', linewidth=1)

# Xe Ego
plt.plot(0, 0, marker='s', markersize=14, color='blue', label='Xe chủ thể (Ego S)')
plt.arrow(0, 0, 0, 4, head_width=1.2, head_length=1.2, fc='blue', ec='blue')

# Vẽ các xe xung quanh trong bán kính hiển thị
for xe in danh_sach:
    if -20 <= xe['l'] <= 50 and -30 <= xe['r'] <= 30:
        mau = 'forestgreen' if xe['inFront'] else 'crimson'
        plt.plot(xe['r'], xe['l'], marker='o', markersize=9, color=mau)
        plt.annotate(
            f"ID:{xe['id']}\n({xe['l']:.1f}m, {xe['r']:.1f}m)",
            (xe['r'], xe['l']),
            textcoords="offset points",
            xytext=(0, 7),
            ha='center',
            fontsize=8,
            fontweight='bold',
            color=mau
        )

plt.axhline(0, color='gray', linestyle=':', linewidth=0.8)
plt.axvline(0, color='gray', linestyle=':', linewidth=0.8)
plt.xlim(-25, 25)
plt.ylim(-15, 45)
plt.xlabel("Trục ngang r_SO (m) [Trái (+) / Phải (-)]", fontsize=11)
plt.ylabel("Trục dọc l_SO (m) [Trước (+) / Sau (-)]", fontsize=11)
plt.title(f"Trực quan hóa Thực nghiệm nuPlan (1 Khung hình)\nVị từ không gian: inFrontOf(S, O)", fontsize=12, fontweight='bold')
plt.grid(True, linestyle=':', alpha=0.5)
plt.legend(loc='lower left')

plt.savefig("bev_clean_slide.png", dpi=300, bbox_inches='tight')
print("Đã tạo ảnh sạch hoàn chỉnh: bev_clean_slide.png")