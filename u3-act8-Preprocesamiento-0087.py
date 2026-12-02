# Alonso Lopez Garcia NC = 0087 | Fecha 30/11/2026
print("Alonso Lopez Garcia NC = 0087 | Fecha 30/11/2026")
import cv2
import numpy as np
import os
import math

# Crear carpeta de resultados
os.makedirs("resultados", exist_ok=True)

# 1. Cargar imagen
img = cv2.imread("lizzie.jpg")

if img is None:
    print("Error: No se pudo cargar lizzie.jpg")
    exit()

cv2.imshow("Imagen original", img)
cv2.imwrite("resultados/01_original.jpg", img)

# 2. Convertir a escala de grises
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imshow("Escala de grises", gray)
cv2.imwrite("resultados/02_grises.jpg", gray)

# 3. Detectar rostro y ojos
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

if len(faces) == 0:
    print("No se detectaron rostros.")
else:
    # Tomar el primer rostro detectado
    (x, y, w, h) = faces[0]

    # Dibujar rectángulo del rostro
    face_img = img.copy()

    cv2.rectangle(
        face_img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.imshow("Rostro detectado", face_img)
    cv2.imwrite("resultados/03_rostro.jpg", face_img)

    # Detectar ojos dentro del rostro
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = face_img[y:y+h, x:x+w]

    eyes = eye_cascade.detectMultiScale(
        roi_gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            roi_color,
            (ex, ey),
            (ex + ew, ey + eh),
            (255, 0, 0),
            2
        )

    cv2.imshow("Deteccion de ojos", face_img)
    cv2.imwrite("resultados/04_ojos.jpg", face_img)

    # 4. Enderezar imagen usando los ojos
    if len(eyes) >= 2:
        eyes = sorted(eyes, key=lambda e: e[0])

        eye1 = eyes[0]
        eye2 = eyes[1]

        x1 = eye1[0] + eye1[2] / 2
        y1 = eye1[1] + eye1[3] / 2

        x2 = eye2[0] + eye2[2] / 2
        y2 = eye2[1] + eye2[3] / 2

        angle = math.degrees(
            math.atan2(y2 - y1, x2 - x1)
        )

        rows, cols = img.shape[:2]

        M = cv2.getRotationMatrix2D(
            (cols / 2, rows / 2),
            angle,
            1
        )

        rotated = cv2.warpAffine(
            img,
            M,
            (cols, rows)
        )

    else:
        print("No se encontraron suficientes ojos. Se conserva la imagen original.")
        rotated = img.copy()

    cv2.imshow("Imagen enderezada", rotated)
    cv2.imwrite("resultados/05_enderezada.jpg", rotated)

    # 5. Recortar rostro con margen
    padding = 10

    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(rotated.shape[1], x + w + padding)
    y_end = min(rotated.shape[0], y + h + padding)

    crop = rotated[y_start:y_end, x_start:x_end]

    cv2.imshow("Rostro recortado", crop)
    cv2.imwrite("resultados/06_recortada.jpg", crop)

    # 6. Redimensionar imagen
    resized = cv2.resize(
        crop,
        (300, 300),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow("Imagen redimensionada", resized)
    cv2.imwrite("resultados/07_redimensionada.jpg", resized)

    # 7. Normalizar imagen
    normalized = cv2.normalize(
        resized,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    cv2.imshow("Imagen normalizada", normalized)
    cv2.imwrite("resultados/08_normalizada.jpg", normalized)

    # 9. Aplicar filtro verde
    green = img.copy()

    green[:, :, 0] = 0  # Eliminar azul
    green[:, :, 2] = 0  # Eliminar rojo

    cv2.imshow("Imagen con filtro verde", green)
    cv2.imwrite("resultados/09_canal_verde.jpg", green)
# Mantener ventanas abiertas hasta presionar una tecla
cv2.waitKey(0)

# Cerrar todas las ventanas
cv2.destroyAllWindows()

print("Procesamiento terminado. Revisa la carpeta resultados.")
print("Alonso Lopez Garcia NC = 0087 | Fecha 30/11/2026")