
import cv2
import numpy as np

# ---------------------------
# A. Image Enhancement
# ---------------------------

def to_gray(img):
    """Convert image to grayscale"""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

def histogram_equalization(img):
    """Apply histogram equalization"""
    gray = to_gray(img)
    return cv2.equalizeHist(gray)

def gaussian_blur(img, k=5):
    """Apply Gaussian smoothing filter"""
    return cv2.GaussianBlur(img, (k, k), 0)

# ---------------------------
# B. Noise & Restoration
# ---------------------------

def add_salt_pepper(img, amount=0.02):
    """Add salt & pepper noise"""
    output = img.copy()
    num_salt = np.ceil(amount * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
    output[tuple(coords)] = 255

    num_pepper = np.ceil(amount * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
    output[tuple(coords)] = 0
    return output

def median_filter(img, k=5):
    """Apply median filter"""
    return cv2.medianBlur(img, k)

# ---------------------------
# C. Color Processing
# ---------------------------

def rgb_channels(img):
    """Split image into R, G, B channels"""
    b, g, r = cv2.split(img)
    return r, g, b

def color_enhancement(img, alpha=1.5):
    """
    Enhance colors by boosting saturation and brightness in HSV space.
    """
    # لو الصورة رمادية، حوليها لـRGB
    if len(img.shape) == 2 or img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * alpha, 0, 255)  # Saturation
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * alpha, 0, 255)  # Value/Brightness
    enhanced = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return enhanced



# ---------------------------
# D. Segmentation & Morphology
# ---------------------------

def global_threshold(img, t=128):
    """Global thresholding"""
    gray = to_gray(img)
    _, thresh = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
    return thresh

def erosion(img, k=3):
    """Erosion operation"""
    kernel = np.ones((k, k), np.uint8)
    return cv2.erode(img, kernel)

def contour_detection(img):
    """Detect contours"""
    gray = to_gray(img)
    _, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_copy = img.copy()
    cv2.drawContours(img_copy, contours, -1, (0, 255, 0), 2)
    return img_copy

# ---------------------------
# E. Frequency Domain
# ---------------------------

def dft_visualization(img):
    """Visualize DFT magnitude"""
    gray = to_gray(img)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    magnitude = np.log(1 + magnitude)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype(np.uint8)

def low_pass_filter(img, k=30):
    """Apply low-pass frequency filter"""
    gray = to_gray(img)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols, 2), np.float32)
    mask[crow-k:crow+k, ccol-k:ccol+k] = 1
    fshift = dft_shift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = cv2.idft(f_ishift)
    img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])
    return cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
