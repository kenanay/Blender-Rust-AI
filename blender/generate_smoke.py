"""
Blender Smoke Test - Analitik Simülasyon Üretici

Bu script 10 farklı başlangıç koşulu ile analitik serbest düşüş
simülasyonları oluşturur ve JSONL formatında dışa aktarır.

ÖNEMLİ: Bu script GERÇEK Blender rigid-body fizik simülasyonu KULLANMAZ.
Yörüngeler matematiksel olarak (analitik çözüm) hesaplanır.
Bu nedenle tüm kayıtlar source="analytic" etiketine sahiptir.

Kullanım:
    blender --background --python generate_smoke.py
    
    İsteğe bağlı ortam değişkenleri:
    - DATA_ROOT: Veri kök dizini (varsayılan: /Volumes/KENANAY/physics-ai-data)
    - RUN_ID: Çalıştırma kimliği (varsayılan: otomatik timestamp)

Geliştirici: Kenan AY
"""

import bpy
import json
import os
import sys
from pathlib import Path
from datetime import datetime


def setup_scene():
    """Sahneyi temizle ve temel ayarları yap"""
    # Tüm nesneleri sil
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    
    # Sahne ayarları
    scene = bpy.context.scene
    scene.render.fps = 60
    scene.frame_start = 0
    scene.frame_end = 119
    
    return scene


def calculate_trajectory(p0, v0, g, t):
    """
    Analitik serbest düşüş hesaplama
    
    x(t) = x0 + v0*t + 0.5*g*t²
    v(t) = v0 + g*t
    
    Args:
        p0: Başlangıç pozisyonu [x, y, z]
        v0: Başlangıç hızı [vx, vy, vz]
        g: Yerçekimi [gx, gy, gz]
        t: Zaman (saniye)
    
    Returns:
        (position, velocity) tuple
    """
    position = [
        p0[i] + v0[i] * t + 0.5 * g[i] * t * t
        for i in range(3)
    ]
    
    velocity = [
        v0[i] + g[i] * t
        for i in range(3)
    ]
    
    return position, velocity


def generate_simulations(output_dir, num_simulations=100, num_frames=120, run_id=None):
    """
    Analitik simülasyonlar oluştur ve JSONL olarak kaydet
    
    Args:
        output_dir: Çıktı klasörü
        num_simulations: Simülasyon sayısı (varsayılan: 100)
        num_frames: Her simülasyondaki frame sayısı
        run_id: Çalıştırma kimliği (None ise timestamp kullanılır)
    """
    # Çıktı klasörünü oluştur
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # run_id yoksa timestamp kullan
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Dosya adına run_id ekle (üzerine yazma sorununun çözümü)
    output_file = output_dir / f"smoke_{run_id}.jsonl"
    
    # Aynı run_id ile dosya varsa hata ver
    if output_file.exists():
        raise FileExistsError(
            f"Dosya zaten mevcut: {output_file}\n"
            f"Lütfen farklı bir RUN_ID kullanın veya eski dosyayı taşıyın."
        )
    
    # Sabit parametreler
    g = (0.0, 0.0, -9.81)  # Yerçekimi (m/s²)
    dt = 1.0 / 60.0  # Zaman adımı (saniye)
    mass = 1.0  # Kütle (kg)
    friction = 0.0
    restitution = 0.0
    
    print(f"\n{'='*60}")
    print(f"Blender Smoke Test Simülasyon Üretimi")
    print(f"{'='*60}")
    print(f"Run ID: {run_id}")
    print(f"Simülasyon sayısı: {num_simulations}")
    print(f"Frame sayısı: {num_frames}")
    print(f"Toplam kayıt: {num_simulations * num_frames}")
    print(f"Çıktı: {output_file}")
    print(f"Kaynak: analytic (matematiksel hesaplama, Blender solver değil)")
    print(f"{'='*60}\n")
    
    record_count = 0
    
    # Deterministik random seed (reproducibility için)
    import random
    random.seed(42)
    
    with output_file.open("w", encoding="utf-8") as out:
        for sim_idx in range(num_simulations):
            # Her simülasyon için farklı başlangıç koşulları (daha fazla varyasyon)
            # Position: x,y,z varyasyonları
            px = random.uniform(-1.0, 1.0)
            py = random.uniform(-1.0, 1.0)
            pz = random.uniform(2.0, 5.0)  # Yükseklik 2-5m arası
            p0 = (px, py, pz)
            
            # Velocity: 3D hız vektörü
            vx = random.uniform(-2.0, 2.0)
            vy = random.uniform(-2.0, 2.0)
            vz = random.uniform(-1.0, 1.0)
            v0 = (vx, vy, vz)
            
            sim_id = f"sim-{sim_idx:04d}"
            
            print(f"Simülasyon {sim_id}: p0=({px:.2f}, {py:.2f}, {pz:.2f}), v0=({vx:.2f}, {vy:.2f}, {vz:.2f})")
            
            for frame in range(num_frames):
                t = frame * dt
                
                # Analitik hesaplama
                position, velocity = calculate_trajectory(p0, v0, g, t)
                
                # JSONL kaydı oluştur
                record = {
                    "schema_version": "1.3.0",
                    "simulation_id": sim_id,
                    "object_id": "ball-1",
                    "frame": frame,
                    "time_s": t,
                    "dt_s": dt,
                    "position_m": position,
                    "velocity_m_s": velocity,
                    "gravity_m_s2": list(g),
                    "mass_kg": mass,
                    "friction": friction,
                    "restitution": restitution,
                    "coordinate_system": "Z_UP",
                    "source": "analytic"
                }
                
                # Compact JSON formatında yaz
                out.write(json.dumps(record, separators=(",", ":")) + "\n")
                record_count += 1
    
    print(f"\n✅ {record_count} kayıt başarıyla oluşturuldu")
    print(f"📁 Dosya: {output_file}")
    print(f"💾 Dosya boyutu: {output_file.stat().st_size / 1024:.2f} KB\n")
    
    return output_file, run_id


def create_visualization(scene, output_dir):
    """
    İlk simülasyonun görselleştirmesi için Blender sahnesi oluştur
    (İsteğe bağlı - smoke test için gerekli değil)
    """
    # Basit bir küre oluştur
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, location=(0, 0, 2.0))
    ball = bpy.context.object
    ball.name = "ball-1"
    
    # İlk simülasyon için keyframe'ler ekle
    p0 = (0.0, 0.0, 2.0)
    v0 = (0.0, 0.0, 0.0)
    g = (0.0, 0.0, -9.81)
    dt = 1.0 / 60.0
    
    for frame in range(120):
        t = frame * dt
        position, _ = calculate_trajectory(p0, v0, g, t)
        
        scene.frame_set(frame)
        ball.location = position
        ball.keyframe_insert(data_path="location", frame=frame)
    
    print("✅ Görselleştirme keyframe'leri eklendi (sim-0000)")


def main():
    """Ana fonksiyon"""
    # DATA_ROOT çevre değişkenini kontrol et
    data_root = os.environ.get("DATA_ROOT")
    
    if not data_root:
        print("⚠️  UYARI: DATA_ROOT çevre değişkeni tanımlı değil")
        print("Varsayılan yol kullanılıyor: /Volumes/KENANAY/physics-ai-data")
        data_root = "/Volumes/KENANAY/physics-ai-data"
    
    # RUN_ID kontrol et (isteğe bağlı)
    run_id = os.environ.get("RUN_ID")
    
    output_dir = Path(data_root) / "raw" / "smoke-v1"
    
    # Sahneyi hazırla
    scene = setup_scene()
    
    # Simülasyonları üret
    output_file, used_run_id = generate_simulations(output_dir, run_id=run_id)
    
    # Manifest dosyası oluştur
    create_manifest(output_dir, used_run_id, output_file)
    
    # İsteğe bağlı: Görselleştirme
    create_visualization(scene, output_dir)
    
    print(f"\n{'='*60}")
    print("✅ Smoke test tamamlandı!")
    print(f"{'='*60}\n")
    
    # Sonuç bilgisini stdout'a yazdır (script çıktısı olarak)
    print(f"SMOKE_JSONL {output_file}")
    print(f"RUN_ID {used_run_id}")


def create_manifest(output_dir, run_id, data_file):
    """
    Çalıştırma manifest dosyası oluştur
    
    Args:
        output_dir: Çıktı klasörü
        run_id: Çalıştırma kimliği
        data_file: Üretilen veri dosyası yolu
    """
    manifest = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "blender_version": bpy.app.version_string,
        "script": "generate_smoke.py",
        "data_file": str(data_file),
        "parameters": {
            "num_simulations": 100,
            "num_frames": 120,
            "fps": 60,
            "dt_s": 1.0 / 60.0,
            "gravity_m_s2": [0.0, 0.0, -9.81],
            "coordinate_system": "Z_UP",
            "source": "analytic",
            "random_seed": 42,
            "position_range": {"x": [-1.0, 1.0], "y": [-1.0, 1.0], "z": [2.0, 5.0]},
            "velocity_range": {"vx": [-2.0, 2.0], "vy": [-2.0, 2.0], "vz": [-1.0, 1.0]}
        },
        "schema_version": "1.3.0"
    }
    
    manifest_file = output_dir / f"manifest_{run_id}.json"
    with manifest_file.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"📋 Manifest: {manifest_file}")


if __name__ == "__main__":
    main()
