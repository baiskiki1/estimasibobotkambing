import cv2
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# ==========================================
# 1. FUNGSI EKSTRAKSI FITUR (GRABCUT + FRACTAL + AREA)
# ==========================================
def extract_goat_features(image_path, show_viz=False):
    img = cv2.imread(image_path)
    if img is None: return None, None
    
    # --- Preprocessing: GrabCut ---
    mask = np.zeros(img.shape[:2], np.uint8)
    h, w = img.shape[:2]
    # Membuat kotak fokus di tengah (mengabaikan 5% tepian)
    rect = (int(w*0.05), int(h*0.05), int(w*0.9), int(h*0.9))
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    
    try:
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
        binary = mask2 * 255
    except:
        return None, None
    
    # --- Fitur 1: Luas Area (Total Pixels) ---
    area = np.sum(binary > 0)
    
    # --- Fitur 2: Dimensi Fraktal (Box Counting) ---
    def count_boxes(img_bin, k):
        counts = 0
        for i in range(0, img_bin.shape[0], k):
            for j in range(0, img_bin.shape[1], k):
                if np.any(img_bin[i:i+k, j:j+k] > 0):
                    counts += 1
        return counts

    scales = [2, 4, 8, 16, 32, 64]
    counts = [count_boxes(binary, s) for s in scales]
    # Regresi linear untuk mendapatkan slope (D)
    coeffs = np.polyfit(np.log(1/np.array(scales)), np.log(counts), 1)
    f_dim = coeffs[0]

    if show_viz:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.title(f"Siluet (Area: {area}px)")
        plt.imshow(binary, cmap='gray')
        plt.subplot(1, 2, 2)
        plt.plot(np.log(1/np.array(scales)), np.log(counts), 'ro-')
        plt.title(f"Grafik Fraktal (D: {f_dim:.3f})")
        plt.show()

    return area, f_dim

# ==========================================
# 2. PROSES TRAINING & EVALUASI AKURASI
# ==========================================
def train_and_evaluate(csv_file, folder_images):
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} tidak ditemukan!")
        return
    
    df = pd.read_csv(csv_file)
    X, y = [], []
    
    print("--- Memulai Ekstraksi Fitur Dataset ---")
    for index, row in df.iterrows():
        path = os.path.join(folder_images, row['file_name'])
        area, f_dim = extract_goat_features(path)
        if area and f_dim:
            X.append([area, f_dim])
            y.append(row['bobot_riil'])
            print(f"Berhasil memproses: {row['file_name']}")

    X = np.array(X)
    y = np.array(y)

    # Normalisasi Fitur (Penting untuk KNN)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Algoritma KNN Regressor
    # Menggunakan weight 'distance' agar tetangga yang lebih dekat lebih berpengaruh
    knn = KNeighborsRegressor(n_neighbors=2, weights='distance')
    knn.fit(X_scaled, y)
    
    # Prediksi kembali untuk melihat akurasi pada data latih
    y_pred = knn.predict(X_scaled)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    # Simpan Model
    joblib.dump(knn, 'model_kambing_knn.pkl')
    joblib.dump(scaler, 'scaler_kambing.pkl')
    
    # Visualisasi Hasil Akurasi
    plt.figure(figsize=(6, 6))
    plt.scatter(y, y_pred, color='blue', label='Data Kambing')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label='Ideal')
    plt.xlabel("Bobot Riil (kg)")
    plt.ylabel("Bobot Prediksi (kg)")
    plt.title(f"Akurasi Model KNN\nR2 Score: {r2:.4f} | Error: {mae:.2f}kg")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    return knn, scaler

# ==========================================
# 3. IMPLEMENTASI PADA GAMBAR BARU
# ==========================================
def predict_weight(image_path, model, scaler):
    print(f"\n--- Mengestimasi Gambar: {image_path} ---")
    area, f_dim = extract_goat_features(image_path, show_viz=True)
    
    if area and f_dim:
        # Skalakan fitur sesuai dengan data training
        features = scaler.transform([[area, f_dim]])
        weight = model.predict(features)[0]
        print(f"HASIL ESTIMASI: {weight:.2f} kg")
    else:
        print("Gagal mengekstrak fitur dari gambar tersebut.")

# ==========================================
# JALANKAN PROGRAM
# ==========================================
if __name__ == "__main__":
    FOLDER_FOTO = "raw_images" 
    FILE_CSV = "dataset_kambing.csv"















    

    # 1. Latih Model & Tampilkan Akurasi
    model, scaler = train_and_evaluate(FILE_CSV, FOLDER_FOTO)
    
    # 2. Uji Coba Prediksi
    # Masukkan nama file gambar yang ingin dites di sini
    gambar_tes = "test_kambing.jpg" 
    if os.path.exists(gambar_tes):
        predict_weight(gambar_tes, model, scaler)