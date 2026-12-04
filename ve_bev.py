import sqlite3
import pandas as pd
import math
import matplotlib.pyplot as plt
import numpy as np

# 1. Trích xuất dữ liệu từ SQLite
duong_dan_db = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
ket_noi = sqlite3.connect(duong_dan_db)

truy_van_thoi_gian = """
    SELECT p.timestamp 
    FROM lidar_pc p
    JOIN lidar_box b ON b.lidar_pc_token = p.token
    LIMIT 1;
"""
moc_thoi_gian_lidar = pd.read_sql_query(truy_van_thoi_gian, ket_noi)['timestamp'].iloc[0]

truy_van_ego = f"""
    SELECT * FROM ego_pose 
    ORDER BY ABS(timestamp - {moc_thoi_gian_lidar}) ASC LIMIT 1;
"""
du_lieu_ego = pd.read_sql_query(truy_van_ego, ket_noi)
x_s = du_lieu_ego['x'].iloc[0]
y_s = du_lieu_ego['y'].iloc[0]
qw, qx, qy, qz = du_lieu_ego['qw'].iloc[0], du_lieu_ego['qx'].iloc[0], du_lieu_ego['qy'].iloc[0], du_lieu_ego['qz'].iloc[0]
theta_s = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

truy_van_xe_khac = f"""
    SELECT b.track_token, b.x, b.y, b.width, b.length 
    FROM lidar_box b
    JOIN lidar_pc p ON b.lidar_pc_token = p.token
    WHERE p.timestamp = {moc_thoi_gian_lidar};
"""
du_lieu_xe_khac = pd.read_sql_query(truy_van_xe_khac, ket_noi)
ket_noi.close()

# 2. Chuyển đổi tọa độ sang hệ quy chiếu của xe Ego (l_SO: dọc, r_SO: ngang)
danh_sach_xe = []
for _, hang in du_lieu_xe_khac.iterrows():
    dx = hang['x'] - x_s
    dy = hang['y'] - y_s
    l_so = dx * math.cos(theta_s) + dy * math.sin(theta_s)
    r_so = -dx * math.sin(theta_s) + dy * math.cos(theta_s)
    token_hex = hang['track_token'].hex()[:6] if isinstance(hang['track_token'], bytes) else str(hang['track_token'])[:6]
    danh_sach_xe.append({'id': token_hex, 'l': l_so, 'r': r_so})

df_xe = pd.DataFrame(danh_sach_xe)

# 3. Vẽ biểu đồ Bird's-Eye-View (BEV)
plt.figure(figsize=(10, 10))

# Vẽ hành lang inFrontOf theo công thức: l >= 1 và |r| <= 2.5 + 0.3*l
l_vals = np.linspace(1, 40, 100)
w_vals = 2.5 + 0.30 * l_vals
plt.fill_betweenx(l_vals, -w_vals, w_vals, color='lightgreen', alpha=0.3, label='Hanh lang inFrontOf (Vung chap nhan)')

# Vẽ xe chủ thể Ego (ở tọa độ 0,0)
plt.plot(0, 0, marker='s', markersize=14, color='blue', label='Ego Vehicle (Xe S)')
plt.arrow(0, 0, 0, 4, head_width=1.5, head_length=1.5, fc='blue', ec='blue')

# Vẽ các xe xung quanh
for _, xe in df_xe.iterrows():
    plt.plot(xe['r'], xe['l'], marker='o', markersize=9, color='red')
    plt.text(xe['r'] + 0.8, xe['l'], f"Xe {xe['id']}\n(l={xe['l']:.1f}m, r={xe['r']:.1f}m)", fontsize=9, color='darkred')

# Cấu hình đồ thị
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
plt.xlim(-45, 45)
plt.ylim(-45, 45)
plt.xlabel("Trục ngang r_SO (m) [Dương: Bên Trái | Âm: Bên Phải]", fontsize=11)
plt.ylabel("Trục dọc l_SO (m) [Dương: Phía Trước | Âm: Phía Sau]", fontsize=11)
plt.title("Trực quan hóa Thực nghiệm: Không gian xung quanh xe Ego (BEV)", fontsize=13, fontweight='bold')
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='lower right')

# Lưu ảnh ra file để đưa vào slide
plt.savefig("hinh_anh_thuc_nghiem_BEV.png", dpi=300, bbox_inches='tight')
print("Đã xuất ảnh thành công: hinh_anh_thuc_nghiem_BEV.png")