import sqlite3
import pandas as pd

duong_dan_db = "Dataset/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
ket_noi = sqlite3.connect(duong_dan_db)

print("--- CẤU TRÚC CỘT BẢNG lidar_box ---")
cot_box = pd.read_sql_query("PRAGMA table_info(lidar_box);", ket_noi)
print(cot_box[['cid', 'name', 'type']])

print("\n--- CẤU TRÚC CỘT BẢNG lidar_pc ---")
cot_pc = pd.read_sql_query("PRAGMA table_info(lidar_pc);", ket_noi)
print(cot_pc[['cid', 'name', 'type']])

ket_noi.close()