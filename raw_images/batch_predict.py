import cv2
import numpy as np
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt

# ==========================================
# 1. FUNGSI EKSTRAKSI (MANDIRI)
# ==========================================
def extract_features_standalone(image_path):
    img = cv2.imread(image_path)
    if img is None: return None, None
    
    # GrabCut Segmentasi
    mask = np.zeros(img.shape[:2], np.uint8)
    h, w = img.shape[:2]
    rect = (int(w*0.05), int(h*0.05), int(w*0.9), int(h*0.9))
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    
    try:
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
        binary = mask2 * 255
        
        # Fitur Area
        area = np.sum(binary > 0)
        
        # Fitur Fraktal (Box Counting)
        def count_boxes(img_bin, k):
            counts = 0
            for i in range(0, img_bin.shape[0], k):
                for j in range(0, img_bin.shape[1], k):
                    if np.any(img_bin[i:i+k, j:j+k] > 0):
                        counts += 1
            return counts
        scales = [2, 4, 8, 16, 32, 64]
        counts = [count_boxes(binary, s) for s in scales]
        coeffs = np.polyfit(np.log(1/np.array(scales)), np.log(counts), 1)
        f_dim = coeffs[0]
        
        return area, f_dim
    except:
        return None, None

# ==========================================
# 2. LOGIKA PREDIKSI MASAL + AUTO-GRAPH
# ==========================================
def batch_prediction_with_graph(input_folder, output_file="hasil_estimasi_batch.csv"):
    if not os.path.exists('model_kambing_knn.pkl') or not os.path.exists('scaler_kambing.pkl'):
        print("Error: Model/Scaler tidak ditemukan!")
        return
    
    knn_model = joblib.load('model_kambing_knn.pkl')
    scaler = joblib.load('scaler_kambing.pkl')
    
    valid_extensions = ('.jpg', '.jpeg', '.png')
    images = [f for f in os.listdir(input_folder) if f.lower().endswith(valid_extensions)]
    
    if not images:
        print(f"Folder '{input_folder}' kosong.")
        return

    data_hasil = []
    print(f"Memproses {len(images)} gambar...")

    for img_name in images:
        path = os.path.join(input_folder, img_name)
        area, f_dim = extract_features_standalone(path)
        
        if area and f_dim:
            X_input = scaler.transform([[area, f_dim]])
            berat = knn_model.predict(X_input)[0]
            
            data_hasil.append({
                "File": img_name,
                "Berat_kg": round(berat, 2)
            })
            print(f"> {img_name}: {berat:.2f} kg")

    # --- 3. EXPORT DATA & VISUALISASI ---
    if data_hasil:
        df = pd.DataFrame(data_hasil)
        df.to_csv(output_file, index=False)
        
        # Membuat Grafik Batang
        plt.figure(figsize=(10, 6))
        plt.bar(df['File'], df['Berat_kg'], color='skyblue', edgecolor='navy')
        plt.xlabel('Nama File Gambar')
        plt.ylabel('Estimasi Bobot (kg)')
        plt.title('Ringkasan Estimasi Bobot Kambing (Batch)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Simpan grafik sebagai gambar
        plt.savefig('grafik_hasil_batch.png')
        print(f"\nSelesai! Grafik disimpan sebagai 'grafik_hasil_batch.png'")
        plt.show()
    else:
        print("Tidak ada data yang berhasil diproses.")

if __name__ == "__main__":
    FOLDER_INPUT = "test_images" 
    batch_prediction_with_graph(FOLDER_INPUT)