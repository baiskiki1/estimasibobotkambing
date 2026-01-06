import cv2
import numpy as np
import pandas as pd
import os
import joblib
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_score

# ==========================================
# 1. FUNGSI EKSTRAKSI FITUR (STANDALONE)
# ==========================================
def extract_goat_features(image_path):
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
        
        # Fitur 1: Luas Area
        area = np.sum(binary > 0)
        
        # Fitur 2: Dimensi Fraktal (Box Counting)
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
    except Exception as e:
        print(f"Error pada file {image_path}: {e}")
        return None, None

# ==========================================
# 2. LOGIKA EVALUASI CROSS-VALIDATION
# ==========================================
def evaluasi_objektif(csv_file, folder_images):
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} tidak ditemukan!")
        return

    df = pd.read_csv(csv_file)
    X, y = [], []
    
    print("Mengekstrak fitur untuk evaluasi (mohon tunggu)...")
    for _, row in df.iterrows():
        path = os.path.join(folder_images, row['file_name'])
        area, f_dim = extract_goat_features(path)
        if area is not None:
            X.append([area, f_dim])
            y.append(row['bobot_riil'])
    
    X = np.array(X)
    y = np.array(y)

    if len(y) < 2:
        print("Data tidak cukup untuk melakukan evaluasi.")
        return

    # Normalisasi
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Leave-One-Out Cross-Validation (LOOCV)
    # Sangat baik untuk dataset kecil agar tidak terjadi bias evaluasi
    loo = LeaveOneOut()
    knn = KNeighborsRegressor(n_neighbors=2, weights='distance')

    # Hitung MAE melalui Cross-Validation
    # Scoring 'neg_mean_absolute_error' memberikan nilai negatif, kita ambil mutlaknya
    scores = cross_val_score(knn, X_scaled, y, cv=loo, scoring='neg_mean_absolute_error')
    mae_rata_rata = -np.mean(scores)
    
    print("\n" + "="*40)
    print("       HASIL EVALUASI REALISTIS       ")
    print("="*40)
    print(f"Rata-rata Error Prediksi : {mae_rata_rata:.2f} kg")
    print(f"Total Sampel Data        : {len(y)} ekor")
    print("-" * 40)
    print("PENJELASAN:")
    print("Nilai Error di atas adalah akurasi 'asli' sistem Anda.")
    print("Jika angka ini > 0, berarti model sudah belajar")
    print("memprediksi data baru, bukan sekadar menghafal.")
    print("="*40)

if __name__ == "__main__":
    # Ganti sesuai nama file dan folder Anda
    evaluasi_objektif("dataset_kambing.csv", "raw_images")