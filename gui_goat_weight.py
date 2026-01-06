import cv2
import numpy as np
import os
import joblib
import customtkinter as ctk
from PIL import Image
from tkinter import filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from datetime import datetime

# Konfigurasi Tema
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

class GoatWeightApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("KambingWeight AI - Professional Edition")
        self.geometry("1200x800")

        # Inisialisasi variabel data
        self.last_weight = None
        self.last_area = None
        self.last_fdim = None
        self.file_path = None

        # Load Model, Scaler, dan Dataset
        try:
            self.model = joblib.load('model_kambing_knn.pkl')
            self.scaler = joblib.load('scaler_kambing.pkl')
            self.df_train = pd.read_csv('dataset_kambing.csv')
        except Exception as e:
            messagebox.showerror("Error", "Model (.pkl) atau Dataset (.csv) tidak ditemukan!\nJalankan training terlebih dahulu.")
            self.destroy()

        self.setup_ui()

    def setup_ui(self):
        # --- SIDEBAR (KONTROL) ---
        self.sidebar = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar.pack(side="left", fill="y", padx=10, pady=10)

        ctk.CTkLabel(self.sidebar, text="KambingWeight AI", font=("Arial", 24, "bold")).pack(pady=20)

        self.btn_open = ctk.CTkButton(self.sidebar, text="📂 1. Pilih Gambar", command=self.open_image, height=40)
        self.btn_open.pack(pady=10, padx=20, fill="x")

        self.btn_predict = ctk.CTkButton(self.sidebar, text="⚙️ 2. Jalankan Analisis", command=self.run_analysis, 
                                          state="disabled", fg_color="#2ecc71", hover_color="#27ae60", height=40)
        self.btn_predict.pack(pady=10, padx=20, fill="x")

        self.btn_report = ctk.CTkButton(self.sidebar, text="📄 3. Cetak Laporan", command=self.print_report, 
                                         state="disabled", fg_color="#e67e22", hover_color="#d35400", height=40)
        self.btn_report.pack(pady=10, padx=20, fill="x")

        # Panel Hasil Bobot
        self.res_frame = ctk.CTkFrame(self.sidebar, fg_color="gray10", corner_radius=10)
        self.res_frame.pack(pady=40, padx=20, fill="x")
        
        ctk.CTkLabel(self.res_frame, text="ESTIMASI BOBOT", font=("Arial", 12, "bold")).pack(pady=(10, 0))
        self.weight_val = ctk.CTkLabel(self.res_frame, text="--- kg", font=("Arial", 48, "bold"), text_color="#3498db")
        self.weight_val.pack(pady=(0, 10))

        # --- MAIN PANEL (TABS VISUALISASI) ---
        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        
        self.tab_img = self.tabview.add("Visualisasi Segmentasi")
        self.tab_fractal = self.tabview.add("Analisis Fraktal")
        self.tab_knn = self.tabview.add("Analisis KNN")

        # Label untuk menampilkan gambar/mask
        self.img_label = ctk.CTkLabel(self.tab_img, text="Silakan pilih gambar kambing dari samping")
        self.img_label.pack(expand=True, fill="both")

    def open_image(self):
        self.file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if self.file_path:
            img_pil = Image.open(self.file_path)
            
            # Gunakan CTkImage untuk HighDPI Scaling
            self.ctk_img = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(600, 450))
            
            self.img_label.configure(image=self.ctk_img, text="")
            self.btn_predict.configure(state="normal")
            self.weight_val.configure(text="--- kg")
            self.btn_report.configure(state="disabled")

    def run_analysis(self):
        img = cv2.imread(self.file_path)
        h, w = img.shape[:2]
        
        # 1. Segmentasi GrabCut
        mask = np.zeros(img.shape[:2], np.uint8)
        rect = (int(w*0.05), int(h*0.05), int(w*0.9), int(h*0.9))
        cv2.grabCut(img, mask, rect, np.zeros((1,65),np.float64), np.zeros((1,65),np.float64), 5, cv2.GC_INIT_WITH_RECT)
        binary = np.where((mask==2)|(mask==0), 0, 255).astype('uint8')
        
        # 2. Ekstraksi Fitur (Area & Box Counting Manual)
        self.last_area = np.sum(binary > 0)
        scales = [2, 4, 8, 16, 32, 64]
        counts = []
        for s in scales:
            count = 0
            for i in range(0, h, s):
                for j in range(0, w, s):
                    if np.any(binary[i:i+s, j:j+s] > 0): count += 1
            counts.append(count)
        
        log_s, log_c = np.log(1/np.array(scales)), np.log(counts)
        coeffs = np.polyfit(log_s, log_c, 1)
        self.last_fdim = coeffs[0]

        # 3. Prediksi KNN
        feat_scaled = self.scaler.transform([[self.last_area, self.last_fdim]])
        self.last_weight = self.model.predict(feat_scaled)[0]
        self.weight_val.configure(text=f"{self.last_weight:.2f} kg")

        # 4. Update Visualisasi di Tab
        self.display_results(binary, log_s, log_c, coeffs)
        self.btn_report.configure(state="normal")

    def display_results(self, binary, log_s, log_c, coeffs):
        # Update Tab Segmentasi
        mask_pil = Image.fromarray(binary)
        self.ctk_mask = ctk.CTkImage(light_image=mask_pil, dark_image=mask_pil, size=(600, 450))
        self.img_label.configure(image=self.ctk_mask)

        # Update Tab Fraktal
        for w in self.tab_fractal.winfo_children(): w.destroy()
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        ax1.plot(log_s, log_c, 'ro-', label='Data Box')
        ax1.plot(log_s, coeffs[0]*log_s + coeffs[1], 'b--', label='Regresi Linear')
        ax1.set_title(f"Analisis Box-Counting (D = {coeffs[0]:.4f})")
        ax1.set_xlabel("log(1/scale)"); ax1.set_ylabel("log(count)")
        ax1.legend()
        canvas1 = FigureCanvasTkAgg(fig1, master=self.tab_fractal)
        canvas1.get_tk_widget().pack(fill="both", expand=True)

        # Update Tab KNN
        for w in self.tab_knn.winfo_children(): w.destroy()
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        ax2.scatter(range(len(self.df_train)), self.df_train['bobot_riil'], color='gray', alpha=0.5, label='Dataset Latih')
        ax2.axhline(y=self.last_weight, color='r', linestyle='--', label='Hasil Estimasi Anda')
        ax2.set_title("Posisi Prediksi pada Sebaran Data")
        ax2.set_ylabel("Bobot (kg)"); ax2.legend()
        canvas2 = FigureCanvasTkAgg(fig2, master=self.tab_knn)
        canvas2.get_tk_widget().pack(fill="both", expand=True)

    def print_report(self):
        report_file = f"Laporan_Estimasi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_file, "w") as f:
            f.write("==========================================\n")
            f.write("       LAPORAN ESTIMASI BOBOT KAMBING      \n")
            f.write("==========================================\n")
            f.write(f"Waktu Analisis : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"File Sumber    : {os.path.basename(self.file_path)}\n")
            f.write(f"Luas Area      : {self.last_area} pixel\n")
            f.write(f"Dimensi Fraktal: {self.last_fdim:.4f}\n")
            f.write("-" * 42 + "\n")
            f.write(f"ESTIMASI BOBOT : {self.last_weight:.2f} kg\n")
            f.write("==========================================\n")
            f.write("Sistem Analisis Digital - 2026\n")
        messagebox.showinfo("Berhasil", f"Laporan detail telah disimpan: {report_file}")

if __name__ == "__main__":
    app = GoatWeightApp()
    app.mainloop()