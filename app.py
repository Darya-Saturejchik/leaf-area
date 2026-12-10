import cv2
import numpy as np
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Калькулятор площади листьев", page_icon="🌿")

st.title("🌿 Калькулятор площади листьев")
st.write(
    "Загрузите фотографию листа растения, лежащего на **белом листе бумаги"
    " формата А4**."
)

with st.expander("📋 Инструкция для точного замера"):
  st.markdown("""
    1. Положите лист растения на **стандартный белый лист А4** (21 × 29,7 см).
    2. Расправьте лист, чтобы он лежал ровно и не отбрасывал сильных теней.
    3. Сфотографируйте сверху на **темном однотонном фоне** (например, на темном столе), чтобы в кадр полностью попали все 4 угла бумаги А4.
    """)


def order_points(pts):
  rect = np.zeros((4, 2), dtype="float32")
  s = pts.sum(axis=1)
  rect[0] = pts[np.argmin(s)]
  rect[2] = pts[np.argmax(s)]
  diff = np.diff(pts, axis=1)
  rect[1] = pts[np.argmin(diff)]
  rect[3] = pts[np.argmax(diff)]
  return rect


def process_image(image):
  img = np.array(image.convert("RGB"))
  img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

  # 1. Поиск белого листа А4
  gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
  blur = cv2.GaussianBlur(gray, (5, 5), 0)
  _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

  contours, _ = cv2.findContours(
      thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  contours = sorted(contours, key=cv2.contourArea, reverse=True)

  a4_contour = None
  for c in contours:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4 and cv2.contourArea(c) > (img.shape[0] * img.shape[1] * 0.1):
      a4_contour = approx
      break

  if a4_contour is None:
    return None, None, "Не удалось найти лист А4. Убедитесь, что все 4 угла белого листа видны на темном фоне."

  # 2. Выравнивание перспективы листа А4 (масштаб: 1 мм = 4 пикселя)
  width, height = 840, 1188  # 210 мм * 4, 297 мм * 4
  rect = order_points(a4_contour.reshape(4, 2))
  dst = np.array(
      [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
      dtype="float32",
  )

  M = cv2.getPerspectiveTransform(rect, dst)
  warped = cv2.warpPerspective(img_bgr, M, (width, height))

  # Обрезаем края на 10 пикселей, чтобы убрать границы стола
  margin = 10
  warped_crop = warped[margin : height - margin, margin : width - margin]

  # 3. Поиск листа растения внутри А4 (все, что темнее белого фона)
  hsv = cv2.cvtColor(warped_crop, cv2.COLOR_BGR2HSV)
  # Выделяем объект по насыщенности и яркости (отсекаем белый фон)
  lower_bound = np.array([0, 25, 0])
  upper_bound = np.array([180, 255, 240])
  mask = cv2.inRange(hsv, lower_bound, upper_bound)

  # Убираем мелкий шум
  kernel = np.ones((5, 5), np.uint8)
  mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

  leaf_contours, _ = cv2.findContours(
      mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  if not leaf_contours:
    return None, None, "Лист растения не обнаружен на бумаге."

  # Считаем общую площадь всех найденных фрагментов листа
  leaf_pixels = sum(
      cv2.contourArea(c) for c in leaf_contours if cv2.contourArea(c) > 50
  )

  # 1 см² = 40 * 40 = 1600 пикселей
  area_cm2 = leaf_pixels / 1600.0

  # Рисуем контур для проверки пользователем
  result_img = warped_crop.copy()
  cv2.drawContours(result_img, leaf_contours, -1, (0, 255, 0), 3)
  result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

  return round(area_cm2, 2), result_img_rgb, None


uploaded_file = st.file_uploader(
    "Выберите фотографию...", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
  image = Image.open(uploaded_file)
  with st.spinner("Анализирую фотографию..."):
    area, processed_img, error = process_image(image)

  if error:
    st.error(error)
    st.image(image, caption="Загруженное фото", use_container_width=True)
  else:
    st.success(f"### Площадь листа: **{area} см²**")
    col1, col2 = st.columns(2)
    with col1:
      st.image(image, caption="Исходное фото", use_container_width=True)
    with col2:
      st.image(
          processed_img,
          caption="Выровненный лист и найденный контур",
          use_container_width=True,
      )
