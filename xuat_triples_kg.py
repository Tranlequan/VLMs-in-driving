import sqlite3
import pandas as pd
import math

duong_dan_db = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
ket_noi = sqlite3.connect(duong_dan_db)

# 1. Lấy khung hình chuẩn
truy_van_frames = """
    SELECT DISTINCT p.timestamp, p.token
    FROM lidar_pc p
    JOIN lidar_box b ON b.lidar_pc_token = p.token
    ORDER BY p.timestamp ASC
    LIMIT 30;
"""
cac_khung = pd.read_sql_query(truy_van_frames, ket_noi)

target_token, target_ts, ego_row, theta_s = None, None, None, 0

for _, row in cac_khung.iterrows():
    ts = row['timestamp']
    ego = pd.read_sql_query(f"SELECT * FROM ego_pose ORDER BY ABS(timestamp - {ts}) ASC LIMIT 1;", ket_noi).iloc[0]
    qw, qx, qy, qz = ego['qw'], ego['qx'], ego['qy'], ego['qz']
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    boxes = pd.read_sql_query("SELECT track_token, x, y, vx, vy, width, length FROM lidar_box WHERE lidar_pc_token = ?;", ket_noi, params=(row['token'],))
    
    for _, b in boxes.iterrows():
        dx, dy = b['x'] - ego['x'], b['y'] - ego['y']
        l = dx * math.cos(yaw) + dy * math.sin(yaw)
        r = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if l >= 2.0 and abs(r) <= (2.5 + 0.30 * abs(l)):
            target_token, target_ts, ego_row, theta_s = row['token'], ts, ego, yaw
            break
    if target_token is not None:
        break

df_boxes = pd.read_sql_query("SELECT track_token, x, y, vx, vy, width, length FROM lidar_box WHERE lidar_pc_token = ?;", ket_noi, params=(target_token,))
ket_noi.close()

# 2. Áp dụng chính xác Công thức (12) -> (35) trong Appendix A, B, C của Paper
x_s, y_s = ego_row['x'], ego_row['y']
triples = []

for _, b in df_boxes.iterrows():
    dx, dy = b['x'] - x_s, b['y'] - y_s
    l_so = dx * math.cos(theta_s) + dy * math.sin(theta_s)
    r_so = -dx * math.sin(theta_s) + dy * math.cos(theta_s)
    
    if -20 <= l_so <= 50 and -30 <= r_so <= 30:
        t_id = b['track_token'].hex()[:4] if isinstance(b['track_token'], bytes) else str(b['track_token'])[:4]
        w_l = 2.5 + 0.30 * abs(l_so)
        
        # Phân loại 8 hướng không gian theo đúng Công thức (22)-(29)
        if l_so >= 1.0 and ((abs(l_so) <= 2.0 and abs(r_so) < 0.75) or (abs(l_so) > 2.0 and abs(r_so) <= w_l)):
            dir_pred = "inFrontOf"
        elif l_so <= -1.0 and ((abs(l_so) <= 2.0 and abs(r_so) < 0.75) or (abs(l_so) > 2.0 and abs(r_so) <= w_l)):
            dir_pred = "behind"
        elif abs(l_so) <= 2.0 and r_so >= 0.75:
            dir_pred = "leftOf"
        elif abs(l_so) <= 2.0 and r_so <= -0.75:
            dir_pred = "rightOf"
        elif l_so > 2.0 and r_so > w_l:
            dir_pred = "frontLeftOf"
        elif l_so > 2.0 and r_so < -w_l:
            dir_pred = "frontRightOf"
        elif l_so < -2.0 and r_so > w_l:
            dir_pred = "rearLeftOf"
        elif l_so < -2.0 and r_so < -w_l:
            dir_pred = "rearRightOf"
        else:
            dir_pred = "unclassified"
            
        triples.append(("ego", dir_pred, f"vehicle_{t_id}"))
        
        # Khoảng cách tĩnh d_fs xấp xỉ & Công thức (32)-(33): veryNear (<=2m), near (2..5m)
        d_c = math.sqrt(dx**2 + dy**2)
        d_fs = max(0.0, d_c - 0.5 * (b['length'] + 4.5))
        if 0 < d_fs <= 2.0:
            triples.append(("ego", "veryNear", f"vehicle_{t_id}"))
        elif 2.0 < d_fs <= 5.0:
            triples.append(("ego", "near", f"vehicle_{t_id}"))
            
        # Vị từ vận tốc Công thức (35): hasSpeed
        speed = math.sqrt(b['vx']**2 + b['vy']**2)
        triples.append((f"vehicle_{t_id}", "hasSpeed", f"{speed:.2f}_m/s"))

print("="*65)
print(f"KNOWLEDGE GRAPH TRIPLES CHUẨN APPENDIX B & C (Timestamp: {target_ts})")
print("="*65)
for s, p, o in triples[:15]:
    print(f"({s:12}, {p:16}, {o})")
print("="*65)
print(f"Tổng số assertions trích xuất trong khung hình: {len(triples)}")
