import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from processing import *  # الفلاتر الأساسية الـ12 فقط

class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing Project")

        self.img = None
        self.processed = None

        # زرار رفع الصورة
        tk.Button(root, text="Upload Image", command=self.load_image).pack(pady=5)

        # مكان عرض الصور
        self.canvas1 = tk.Label(root)
        self.canvas1.pack(side=tk.LEFT, padx=10, pady=10)

        self.canvas2 = tk.Label(root)
        self.canvas2.pack(side=tk.RIGHT, padx=10, pady=10)

        # Dropdown لاختيار الفلتر
        self.filter_var = tk.StringVar()
        self.filter_var.set("Choose Filter")

        # قائمة الفلاتر المختصرة للعرض
        options = [
            # Image Enhancement
            "Grayscale",
            "Gaussian Blur",
            "Histogram Equalization",
            # Noise & Restoration
            "Add Salt & Pepper",
            "Median Filter",
            # Color Processing
            "RGB Channels",
            "Color Enhancement",
            # Segmentation & Morphology
            "Global Threshold",
            "Erosion",
            "Contour Detection",
            # Frequency Domain
            "DFT Visualization",
            "Low-pass Filter"
        ]

        tk.OptionMenu(root, self.filter_var, *options).pack(pady=5)

        # Slider للقيم المختلفة (Kernel size أو Threshold)
        self.slider = tk.Scale(root, from_=1, to=15, orient=tk.HORIZONTAL, label="Value")
        self.slider.pack(pady=5)

        # زرار تطبيق الفلتر
        tk.Button(root, text="Apply Filter", command=self.apply_filter).pack(pady=5)

        # زرار لحفظ الصورة
        tk.Button(root, text="Save Processed Image", command=self.save_image).pack(pady=5)

    # رفع الصورة
    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.bmp")])
        if path:
            img = cv2.imread(path)
            self.img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.show_image(self.img, self.canvas1)

    # تطبيق الفلتر
    def apply_filter(self):
        if self.img is None:
            return

        f = self.filter_var.get()
        val = self.slider.get()
        img = self.img

        # Image Enhancement
        if f == "Grayscale":
            self.processed = to_gray(img)
        elif f == "Gaussian Blur":
            k = val if val % 2 == 1 else val + 1
            self.processed = gaussian_blur(img, k)
        elif f == "Histogram Equalization":
            self.processed = histogram_equalization(img)

        # Noise & Restoration
        elif f == "Add Salt & Pepper":
            self.processed = add_salt_pepper(img, amount=0.02)
        elif f == "Median Filter":
            k = val if val % 2 == 1 else val + 1
            self.processed = median_filter(to_gray(img), k)

        # Color Processing
        elif f == "RGB Channels":
            r, g, b = rgb_channels(img)
            self.processed = cv2.merge([r, g, b])
        elif f == "Color Enhancement":
            self.processed = color_enhancement(self.img, alpha=val/5)

        # Segmentation & Morphology
        elif f == "Global Threshold":
            self.processed = global_threshold(img, t=val)
        elif f == "Erosion":
            k = val
            self.processed = erosion(to_gray(img), k)
        elif f == "Contour Detection":
            self.processed = contour_detection(img)

        # Frequency Domain
        elif f == "DFT Visualization":
            self.processed = dft_visualization(img)
        elif f == "Low-pass Filter":
            k = val
            self.processed = low_pass_filter(img, k)

        self.show_image(self.processed, self.canvas2)

    # عرض الصورة في canvas
    def show_image(self, img, canvas):
        if len(img.shape) == 2:
            img = Image.fromarray(img)
        else:
            img = Image.fromarray(img)
        img = img.resize((300,300))
        img_tk = ImageTk.PhotoImage(img)
        canvas.imgtk = img_tk
        canvas.configure(image=img_tk)

    # حفظ الصورة
    def save_image(self):
        if self.processed is not None:
            path = filedialog.asksaveasfilename(defaultextension=".png",
                                                filetypes=[("PNG", "*.png"), ("JPG", "*.jpg"), ("BMP", "*.bmp")])
            if path:
                # لو الصورة رمادية، لازم نعيد تحويلها لـ3 قنوات قبل الحفظ
                if len(self.processed.shape) == 2:
                    img_to_save = cv2.cvtColor(self.processed, cv2.COLOR_GRAY2BGR)
                else:
                    img_to_save = cv2.cvtColor(self.processed, cv2.COLOR_RGB2BGR)
                cv2.imwrite(path, img_to_save)
                messagebox.showinfo("Saved", "Image saved successfully!")

# ---------------------------
# تشغيل التطبيق
# ---------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()


