# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import cv2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import model_from_json

# GUI-kaga Tkinter library imports
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

json_path = 'leaf_disease_architecture.json'
weights_path = 'leaf_disease_weights.weights.h5'

if not os.path.exists(json_path) or not os.path.exists(weights_path):
    print("Error: Model files ('leaf_disease_architecture.json' or 'leaf_disease_weights.weights.h5') kedaikala!")
    print("Mothala 'train.py' run panni mudichuttu, intha GUI code-ah run pannunga.")
    sys.exit(1)


with open(json_path, 'r', encoding='utf-8') as json_file:
    loaded_model_json = json_file.read()

loaded_model = model_from_json(loaded_model_json)
loaded_model.load_weights(weights_path)
print("Loaded model from disk successfully!")



label_mapping = {
    0: 'Apple_Black-root', 1: 'Apple_Black-scab', 2: 'Apple___Cedar_apple_rust', 3: 'Apple__healthy',
    4: 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 5: 'Corn_(maize)___Common_rust_',
    6: 'Corn_(maize)___Northern_Leaf_Blight', 7: 'Corn_(maize)___healthy', 
    8: 'Pepper__bell___Bacterial_spot', 9: 'Pepper__bell___healthy',
    10: 'Potato___Early_blight', 11: 'Potato___Late_blight', 12: 'Potato___healthy',
    13: 'Tomato_Bacterial_spot', 14: 'Tomato_Early_blight', 15: 'Tomato_Late_blight',
    16: 'Tomato_Leaf_Mold', 17: 'Tomato_Septoria_leaf_spot', 
    18: 'Tomato_Spider_mites_Two_spotted_spider_mite', 19: 'Tomato_healthy'
}


# =============================================================
# 3. TKINTER GUI INTERFACE CODE
# =============================================================
class LeafDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Plant Leaf Disease Detection System")
        self.root.geometry("600x650")
        self.root.config(bg="#f4f4f9")

        # Title Label
        self.title_label = tk.Label(
            root, text="Plant Leaf Disease Detector", 
            font=("Helvetica", 20, "bold"), fg="#2e7d32", bg="#f4f4f9"
        )
        self.title_label.pack(pady=20)

        # Image Display Label (Arambathil dummy text)
        self.image_label = tk.Label(
            root, text="No Image Selected", 
            font=("Helvetica", 12), fg="#757575", bg="#e0e0e0", 
            width=35, height=15, relief="solid"
        )
        self.image_label.pack(pady=10)

        # Button to Upload Image
        self.upload_btn = tk.Button(
            root, text="Upload Leaf Image", command=self.upload_and_predict,
            font=("Helvetica", 12, "bold"), fg="white", bg="#2e7d32",
            padx=20, pady=10, activebackground="#1b5e20", activeforeground="white", relief="raised"
        )
        self.upload_btn.pack(pady=20)

        # Result Display Label
        self.result_label = tk.Label(
            root, text="Prediction: Waiting for Input...", 
            font=("Helvetica", 14, "bold"), fg="#37474f", bg="#f4f4f9",
            wraplength=500, justify="center"
        )
        self.result_label.pack(pady=20)

    def upload_and_predict(self):
        # File explorer-ah open seithu image select panna
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.JPG *.PNG *.JPEG")]
        )
        
        if not file_path:
            return  # User select pannama close panna safe escape

        try:
            # 1. GUI thiraiyil image-ah kaata (PIL use panni resize)
            display_img = Image.open(file_path)
            display_img = display_img.resize((250, 250), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(display_img)
            self.image_label.config(image=img_tk, text="")
            self.image_label.image = img_tk  # Garbage collection thavirkka reference save panrom

            # 2. Image Preprocessing (Model predict seiya ஏதுவாக)
            test_img = image.load_img(file_path, target_size=(128, 128))
            test_img = image.img_to_array(test_img)
            test_img = np.expand_dims(test_img, axis=0)
            test_img = test_img / 255.0  # Normalization

            # 3. Predict the Disease
            result = loaded_model.predict(test_img)
            predicted_class_index = np.argmax(result[0])
            predicted_label = label_mapping.get(predicted_class_index, "Unknown Class")

            # 4. Result-ah GUI screen-la update panrom
            if "healthy" in predicted_label.lower():
                self.result_label.config(text=f"Result: {predicted_label}", fg="#2e7d32") # Healthy-na green color
            else:
                self.result_label.config(text=f"Result: {predicted_label}", fg="#c62828") # Disease-na red color

        except Exception as e:
            self.result_label.config(text=f"Error processing image: {str(e)}", fg="red")


if __name__ == '__main__':
    root = tk.Tk()
    app = LeafDiseaseApp(root)
    root.mainloop()