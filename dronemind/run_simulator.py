# run_simulator.py
import csv
import random
import time
from datetime import datetime
from pathlib import Path

# Dosya yolu
DATA_FILE = Path("data/telemetry.csv")
DATA_FILE.parent.mkdir(exist_ok=True, parents=True)

# Drone sayısı
DRONE_COUNT = 5

# Başlangıç drone durumu
drones = [
    {
        "id": f"DRONE_{i+1}",
        "battery": random.randint(60, 100),
        "temp": random.uniform(25, 35),
        "vibration": random.uniform(0.1, 0.5),
        "lat": 39.92 + random.uniform(-0.01, 0.01),
        "lon": 32.85 + random.uniform(-0.01, 0.01),
        "status": "IDLE"
    }
    for i in range(DRONE_COUNT)
]

def init_csv():
    """CSV başlıklarını oluştur"""
    with open(DATA_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp","drone_id","battery","temp","vibration","lat","lon","status"])

def update_drones():
    """Drone verilerini rastgele güncelle"""
    for d in drones:
        d["battery"] = max(0, d["battery"] - random.uniform(0.1, 0.5))
        d["temp"] += random.uniform(-0.2, 0.2)
        d["vibration"] += random.uniform(-0.01, 0.01)
        d["lat"] += random.uniform(-0.0005, 0.0005)
        d["lon"] += random.uniform(-0.0005, 0.0005)
        d["status"] = random.choice(["IDLE","FLYING","RETURNING","CHARGING"])

def write_to_csv():
    """CSV'ye veri yaz"""
    with open(DATA_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for d in drones:
            writer.writerow([
                ts,
                d["id"],
                round(d["battery"],2),
                round(d["temp"],2),
                round(d["vibration"],2),
                round(d["lat"],6),
                round(d["lon"],6),
                d["status"]
            ])

if __name__ == "__main__":
    print("DroneMind Simulator başlatıldı. Çıkmak için CTRL+C")
    init_csv()
    try:
        while True:
            update_drones()
            write_to_csv()
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nSimülasyon durduruldu.")
