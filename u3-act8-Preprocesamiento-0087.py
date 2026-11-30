
# ============================================================
# PREPROCESAMIENTO DE IMAGEN CON OPENCV
# ============================================================

# 0. IMPORTAR LIBRERIAS
import cv2
import numpy as np
import os
print("-----Alonso Lopez Garcia NC = 0087 | Fecha 30/11/2026------")
# 1. CONFIGURACION INICIAL
ruta = os.path.dirname(os.path.abspath(__file__))

ruta_imagen = os.path.join(ruta, "auto.jpg")

carpeta_resultados = os.path.join(ruta, "resultados")

os.makedirs(carpeta_resultados, exist_ok=True)

# 2. CARGAR IMAGEN
img = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

if img is None:
    print("Error: No se pudo cargar auto.png")

else:
    print("Imagen cargada correctamente")

    # 3. GUARDAR IMAGEN ORIGINAL
    cv2.imwrite(
        os.path.join(carpeta_resultados, "01_original.png"), img
    )

    # 4. CONVERTIR A ESCALA DE GRISES
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(
        os.path.join(carpeta_resultados, "02_grises.png"), gris
    )
    # PASAR A CANAL VERDE 
    img_verde = img.copy()
    img_verde[:, :, 0] = 0
    img_verde[:, :, 2] = 0
    cv2.imwrite(
        os.path.join(carpeta_resultados, "Imagen_canal_verde.jpg"), img_verde
    ) 
    # 5. REDIMENSIONAR IMAGEN
    img_resize = cv2.resize(
        img,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    cv2.imwrite(
        os.path.join(carpeta_resultados, "03_redimensionada.png"),
        img_resize
    )

    # 6. NORMALIZAR IMAGEN
    imagen_normalizada = cv2.normalize(
        img_resize,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    cv2.imwrite(
        os.path.join(carpeta_resultados, "04_normalizada.png"),
        imagen_normalizada
    )

    # 7. DETECTAR BORDES
    bordes = cv2.Canny(gris, 100, 200)

    cv2.imwrite(
        os.path.join(carpeta_resultados, "05_bordes.png"),
        bordes
    )

    # 8. APLICAR DESENFOQUE GAUSSIANO
    desenfoque = cv2.GaussianBlur(
        img,
        (5, 5),
        0
    )

    cv2.imwrite(
        os.path.join(carpeta_resultados, "06_desenfoque.png"),
        desenfoque
    )

    # 9. MOSTRAR RESULTADOS
    cv2.imshow("Imagen Original - Bicicleta 0087", img)
    cv2.imshow("Imagen en Grises 0087", gris)
    cv2.imshow("Imagen Redimensionada 0087", img_resize)
    cv2.imshow("Imagen Normalizada 0087", imagen_normalizada)
    cv2.imshow("Deteccion de Bordes 0087", bordes)
    cv2.imshow("Desenfoque Gaussiano 0087", desenfoque)
    cv2.imshow("Canal verde 0087", img_verde)

    print("Preprocesamiento terminado correctamente.")
    print("Resultados guardados en la carpeta resultados.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
print("-----Alonso Lopez Garcia NC = 0087 | Fecha 30/11/2026------")