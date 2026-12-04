import sqlite3
import pandas as pd
import math

duong_dan_db = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
ket_noi = sqlite3.connect(duong_dan_db)

# 1. TÌM TIMESTAMP VÀ TỌA ĐỘ XE CHỦ THỂ (S)
truy_van_thoi_gian = """
    SELECT p.timestamp 
    FROM lidar_pc p
    JOIN lidar_box b ON b.lidar_pc_token = p.token
    LIMIT 1;
"""
moc_thoi_gian_lidar = pd.read_sql_query(truy_van_thoi_gian, ket_noi)['timestamp'].iloc[0]

truy_van_ego = f"""
    SELECT *
    FROM ego_pose 
    ORDER BY ABS(timestamp - {moc_thoi_gian_lidar}) ASC 
    LIMIT 1;
"""
du_lieu_ego = pd.read_sql_query(truy_van_ego, ket_noi)
x_s = du_lieu_ego['x'].iloc[0]
y_s = du_lieu_ego['y'].iloc[0]

# Lấy Quaternion để tính góc hướng (Yaw) trên mặt phẳng 2D
qw = du_lieu_ego['qw'].iloc[0]
qx = du_lieu_ego['qx'].iloc[0]
qy = du_lieu_ego['qy'].iloc[0]
qz = du_lieu_ego['qz'].iloc[0]

# Công thức lượng giác chuyển Quaternion sang Radian (theta_s)
theta_s = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

print("--- 1. THÔNG TIN XE CHỦ THỂ (S) ---")
print(f"Tọa độ (x_S, y_S): ({x_s:.2f}, {y_s:.2f})")
print(f"Góc mũi xe (Yaw) : {theta_s:.4f} rad ({math.degrees(theta_s):.2f} độ)\n")

# 2. LẤY TỌA ĐỘ XE ĐỐI TƯỢNG (O) VÀ XÉT LUẬT inFrontOf
truy_van_xe_khac = f"""
    SELECT b.track_token, b.x, b.y
    FROM lidar_box b
    JOIN lidar_pc p ON b.lidar_pc_token = p.token
    WHERE p.timestamp = {moc_thoi_gian_lidar}
    LIMIT 5;
"""
du_lieu_xe_khac = pd.read_sql_query(truy_van_xe_khac, ket_noi)

print("--- 2. ĐÁNH GIÁ VỊ TỪ inFrontOf THEO CÔNG THỨC BÀI BÁO ---")
for chi_muc, hang in du_lieu_xe_khac.iterrows():
    x_o = hang['x']
    y_o = hang['y']
    
    # Bước 1: Tính khoảng cách nguyên thủy
    dx = x_o - x_s
    dy = y_o - y_s
    
    # Bước 2: Chiếu lên hệ tọa độ của chính xe S (l_SO và r_SO)
    l_SO = dx * math.cos(theta_s) + dy * math.sin(theta_s)
    r_SO = -dx * math.sin(theta_s) + dy * math.cos(theta_s)
    
    # Bước 3: Áp dụng ranh giới hành lang w(l) = 2.5 + 0.30 * |l|
    w_l = 2.5 + 0.30 * abs(l_SO)
    
    inFrontOf = False
    if l_SO >= 1.0:
        if abs(l_SO) <= 2.0 and abs(r_SO) < 0.75:
            inFrontOf = True
        elif abs(l_SO) > 2.0 and abs(r_SO) <= w_l:
            inFrontOf = True
            
    token_hex = hang['track_token'].hex()[:8] if isinstance(hang['track_token'], bytes) else str(hang['track_token'])[:8]
    ket_qua = "CÓ (True)" if inFrontOf else "KHÔNG (False)"
    
    print(f"Xe O [{token_hex}]:")
    print(f"  + Lệch dọc mũi xe (l_SO) : {l_SO:6.2f} m")
    print(f"  + Lệch ngang hông (r_SO) : {r_SO:6.2f} m | Cho phép tối đa: {w_l:5.2f} m")
    print(f"  => Kết luận inFrontOf(S, O) = {ket_qua}\n")

ket_noi.close()