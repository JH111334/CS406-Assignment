import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="Lab 03 - Image Enhancement", layout="wide")
st.title("Lab 03 - Image Enhancement")
st.caption("Hoàng Nguyễn Minh Khang - 24520735")

uploaded = st.file_uploader("Chọn ảnh màu", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.stop()

data = np.frombuffer(uploaded.getvalue(), np.uint8)
img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
if img is None:
    st.error("Không đọc được ảnh. Hãy chọn file JPG hoặc PNG khác.")
    st.stop()

k = st.sidebar.selectbox("Kích thước kernel", [3, 5, 7, 9], index=1)
sigma = st.sidebar.slider("Sigma Gaussian", 0.5, 3.0, 1.0, 0.1)
choice = st.sidebar.selectbox("Bộ lọc dùng tiếp", ["Mean", "Gaussian", "Median"], index=1)
strength = st.sidebar.slider("Mức sharpening", 0.0, 2.0, 0.5, 0.1)
low, high = st.sidebar.slider("Ngưỡng Canny", 0, 400, (100, 200), 10)

views = ["1. Denoising", "2. Sharpening", "3. Edge Detection"]
view = st.radio("Phép xử lý", views, horizontal=True)

if view == views[0] or choice == "Mean":
    mean = cv2.blur(img, (k, k))
if view == views[0] or choice == "Gaussian":
    gaussian = cv2.GaussianBlur(img, (k, k), sigma)
if view == views[0] or choice == "Median":
    median = cv2.medianBlur(img, k)

if view == views[0]:
    cols = st.columns(4)
    images = [img, mean, gaussian, median]
    names = ["Gốc", "Mean", "Gaussian", "Median"]
    for i in range(len(images)):
        cols[i].image(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB), caption=names[i], width="stretch")
    st.stop()

if choice == "Mean":
    clean = mean
elif choice == "Gaussian":
    clean = gaussian
else:
    clean = median

if view == views[1]:
    soft = cv2.GaussianBlur(clean, (0, 0), 1.0)
    sharp = cv2.addWeighted(clean, 1 + strength, soft, -strength, 0)
    sharp_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)
    sharp_2 = cv2.filter2D(clean, -1, sharp_kernel)

    cols = st.columns(3)
    images = [clean, sharp, sharp_2]
    names = ["Ảnh đã lọc", "Unsharp mask", "Sharpen kernel"]
    for i in range(len(images)):
        cols[i].image(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB), caption=names[i], width="stretch")
else:
    # Lấy biên từ ảnh đã lọc, chưa sharpen
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(gx, gy)
    sobel_view = cv2.normalize(sobel, np.empty_like(sobel), 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    px = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    py = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    prewitt_x = cv2.filter2D(gray, cv2.CV_64F, px)
    prewitt_y = cv2.filter2D(gray, cv2.CV_64F, py)
    prewitt = cv2.magnitude(prewitt_x, prewitt_y)
    prewitt_view = cv2.normalize(prewitt, np.empty_like(prewitt), 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    canny = cv2.Canny(gray, low, high, apertureSize=3, L2gradient=True)

    cols = st.columns(3)
    images = [sobel_view, prewitt_view, canny]
    names = ["Sobel", "Prewitt", "Canny"]
    for i in range(len(images)):
        cols[i].image(images[i], caption=names[i], width="stretch")
