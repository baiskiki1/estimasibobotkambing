import os
import pandas as pd

def buat_dataset_csv(folder_path, output_name="dataset_kambing.csv"):
    # Cek daftar file gambar
    valid_extensions = ('.jpg', '.jpeg', '.png')
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
    
    if not images:
        print("Tidak ada gambar ditemukan di folder tersebut!")
        return

    data_list = []
    
    print(f"Ditemukan {len(images)} gambar. Silakan masukkan bobot untuk masing-masing foto.")
    print("-" * 30)

    for img_name in images:
        while True:
            try:
                # Input bobot manual dari user
                bobot = input(f"Masukkan bobot untuk '{img_name}' (kg): ")
                # Validasi input harus angka
                bobot_float = float(bobot)
                
                data_list.append({
                    "file_name": img_name,
                    "bobot_riil": bobot_float
                })
                break
            except ValueError:
                print("Error: Harap masukkan angka saja (gunakan titik untuk desimal, misal: 25.5)")

    # Simpan ke CSV
    df = pd.DataFrame(data_list)
    df.to_csv(output_name, index=False)
    print("-" * 30)
    print(f"Selesai! File '{output_name}' telah berhasil dibuat.")

# Jalankan fungsi
# Ganti 'raw_images' dengan nama folder tempat Anda menyimpan foto kambing
folder_foto = "raw_images" 

# Pastikan folder ada sebelum dijalankan
if not os.path.exists(folder_foto):
    os.makedirs(folder_foto)
    print(f"Folder '{folder_foto}' baru saja dibuat. Masukkan foto Anda di sana dulu.")
else:
    buat_dataset_csv(folder_foto)