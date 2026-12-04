import sqlite3
import pandas as pd
import math

duong_dan_db = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
ket_noi = sqlite3.connect(duong_dan_db)

# Quét 50 khung hình Lidar liên tiếp
truy_van_frames = """
    SELECT DISTINCT p.timestamp, p.token
    FROM lidar_pc p
    JOIN lidar_box b ON b.lidar_pc_token = p.token
    ORDER BY p.timestamp ASC
    LIMIT 50;
"""
cac_khung = pd.read_sql_query(truy_van_frames, ket_noi)

tong_so_xe = 0
so_xe_in_front = 0
so_xe_ben_trai = 0
so_xe_ben_phai = 0
so_xe_phia_sau = 0

for _, row in cac_khung.iterrows():
    ts = row['timestamp']
    ego = pd.read_sql_query(f"SELECT * FROM ego_pose ORDER BY ABS(timestamp - {ts}) ASC LIMIT 1;", ket_noi).iloc[0]
    qw, qx, qy, qz = ego['qw'], ego['qx'], ego['qy'], ego['qz']
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    
    boxes = pd.read_sql_query("SELECT track_token, x, y FROM lidar_box WHERE lidar_pc_token = ?;", ket_noi, params=(row['token'],))
    
    for _, b in boxes.iterrows():
        tong_so_xe += 1
        dx = b['x'] - ego['x']
        dy = b['y'] - ego['y']
        l = dx * math.cos(yaw) + dy * math.sin(yaw)
        r = -dx * math.sin(yaw) + dy * math.cos(yaw)
        
        w_l = 2.5 + 0.30 * max(0.0, l)
        if l >= 1.0 and abs(r) <= w_l:
            so_xe_in_front += 1
        elif l < 0:
            so_xe_phia_sau += 1
        elif r > 0:
            so_xe_ben_trai += 1
        else:
            so_xe_ben_phai += 1

ket_noi.close()

print("="*45)
print("BÁO CÁO THỐNG KÊ ĐỊNH LƯỢNG (50 KHUNG HÌNH NUPLAN)")
print("="*45)
print(f"Tổng số lượt phát hiện phương tiện : {tong_so_xe}")
print(f"- inFrontOf = True (Phía trước)    : {so_xe_in_front} ({so_xe_in_front/tong_so_xe*100:.1f}%)")
print(f"- Phía sau xe chủ thể (l < 0)      : {so_xe_phia_sau} ({so_xe_phia_sau/tong_so_xe*100:.1f}%)")
print(f"- Làn bên trái (ngoài hành lang)  : {so_xe_ben_trai} ({so_xe_ben_trai/tong_so_xe*100:.1f}%)")
print(f"- Làn bên phải (ngoài hành lang)  : {so_xe_ben_phai} ({so_xe_ben_phai/tong_so_xe*100:.1f}%)")
print("="*45)