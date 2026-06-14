import os
import cv2
import easyocr
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from ultralytics import YOLO 

class MachinePerceptionGUI:
    def __init__(self, window):
        self.window = window
        self.window.title("Project 4: Architecting Machine Autonomy")
        self.window.geometry("1100x700")
        self.window.configure(bg="#1e2430") 

        print("[PROCESS] Loading Digital Optic Nerve (EasyOCR)...")
        self.reader = easyocr.Reader(['en'], gpu=False)

        print("[PROCESS] Loading Core Architecture (COCO Dataset)...")
        try:
            self.model = YOLO("yolov8n.pt") 
            print("[SUCCESS] Perception Engine Anchored Successfully!")
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Engine load failed: {str(e)}")
            self.model = None

        self.setup_ui()

    def setup_ui(self):
        header = tk.Label(
            self.window, 
            text="PROJECT 4: MACHINE PERCEPTION SYSTEMS", 
            font=("Helvetica", 18, "bold"), 
            fg="#4ed9a8", bg="#1e2430"
        )
        header.pack(pady=15)

        main_frame = tk.Frame(self.window, bg="#1e2430")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        self.left_panel = tk.Frame(main_frame, bg="#141821", bd=2, relief=tk.SUNKEN)
        self.left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

        self.image_label = tk.Label(
            self.left_panel, 
            text="No Image Loaded\n\nClick 'Ingest Raw Visual Data' below to start the pipeline.", 
            font=("Helvetica", 12), fg="#8c9cb3", bg="#141821"
        )
        self.image_label.pack(fill=tk.BOTH, expand=True)

        right_panel = tk.Frame(main_frame, bg="#1e2430", width=380)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=10)
        right_panel.pack_propagate(False)

        slider_label = tk.Label(
            right_panel, text="Confidence Filter Threshold:", 
            font=("Helvetica", 11, "bold"), fg="#ffffff", bg="#1e2430"
        )
        slider_label.pack(anchor=tk.W, pady=(0, 5))

        self.threshold_slider = ttk.Scale(
            right_panel, from_=0.0, to=1.0, value=0.25, orient=tk.HORIZONTAL
        )
        self.threshold_slider.pack(fill=tk.X, pady=(0, 15))

        output_label = tk.Label(
            right_panel, text="Validated Reality (Intelligence Output):", 
            font=("Helvetica", 11, "bold"), fg="#ffffff", bg="#1e2430"
        )
        output_label.pack(anchor=tk.W, pady=(10, 5))

        self.text_output = tk.Text(
            right_panel, bg="#141821", fg="#4ed9a8", 
            font=("Consolas", 11), wrap=tk.WORD, bd=0, padx=10, pady=10
        )
        self.text_output.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        self.text_output.insert(tk.END, "System Idle. Awaiting Input Visual Data...")
        self.text_output.config(state=tk.DISABLED)

        btn_frame = tk.Frame(self.window, bg="#1e2430")
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=20)

        upload_btn = tk.Button(
            btn_frame, text="📁 Ingest Raw Visual Data", command=self.load_and_process,
            font=("Helvetica", 12, "bold"), bg="#4ed9a8", fg="#141821",
            activebackground="#3cbfa3", relief=tk.FLAT, padx=20, pady=8
        )
        upload_btn.pack()

    def load_and_process(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if not file_path:
            return

        try:
            orig_img = cv2.imread(file_path)
            if orig_img is None:
                raise Exception("Image matrix ingestion failed.")

            threshold = self.threshold_slider.get()
            display_img = orig_img.copy()
            
            output_logs = []

            if self.model is not None:
                output_logs.append("📦 OBJECTS DETECTED (MobileNet-SSD Optimized):")
                output_logs.append(f"{'Class':<15}{'Confidence Score'}")
                output_logs.append("-" * 32)
                
                results = self.model(orig_img, conf=threshold, verbose=False)[0]

                object_found = False
                for box in results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    label = self.model.names[class_id]

                    cv2.rectangle(display_img, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    y_pos = y1 - 10 if y1 - 10 > 10 else y1 + 10
                    cv2.putText(display_img, f"{label.upper()}: {confidence:.0%}", (x1, y_pos),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    
                    output_logs.append(f"{label.capitalize():<15}{confidence:.1%}")
                    object_found = True
                
                if not object_found:
                    output_logs.append("No objects passed confidence threshold.")
            else:
                output_logs.append("⚠️ Object Detection Module Offline.")
                
            output_logs.append("\n" + "="*35 + "\n")

            raw_results = self.reader.readtext(orig_img)
            output_logs.append("📝 PERCEIVED TEXT (OCR Engine):")
            text_found = False

            for (bbox, text, confidence, *_) in raw_results:
                if confidence >= threshold:
                    output_logs.append(f"• '{text}' (Conf: {confidence:.1%})")
                    pts = np.array(bbox, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(display_img, [pts], isClosed=True, color=(0, 255, 78), thickness=2)
                    text_found = True

            if not text_found:
                output_logs.append("No text passed confidence threshold.")

            self.display_image_in_gui(display_img)

            self.text_output.config(state=tk.NORMAL)
            self.text_output.delete("1.0", tk.END)
            self.text_output.insert(tk.END, f"[SYSTEM PERCEPTION LOG]\nApplied Filter: {threshold:.0%}\n\n")
            self.text_output.insert(tk.END, "\n".join(output_logs))
            self.text_output.config(state=tk.DISABLED)

        except Exception as e:
            messagebox.showerror("Pipeline Error", f"Details: {str(e)}")

    def display_image_in_gui(self, cv_img):
        h, w = cv_img.shape[:2]
        panel_width = self.left_panel.winfo_width()
        panel_height = self.left_panel.winfo_height()
        
        if panel_width <= 1: panel_width = 650
        if panel_height <= 1: panel_height = 500

        ratio = min(panel_width / w, panel_height / h)
        new_w = int(w * ratio)
        new_h = int(h * ratio)

        resized_cv = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb_img = cv2.cvtColor(resized_cv, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        tk_img = ImageTk.PhotoImage(image=pil_img)
        
        self.image_label.config(image=tk_img, text="")
        self.image_label.image = tk_img 

if __name__ == "__main__":
    root = tk.Tk()
    app = MachinePerceptionGUI(root)
    root.mainloop()