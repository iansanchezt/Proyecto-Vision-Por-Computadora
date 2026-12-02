# Detección de Enemigos en Hollow Knight: Silksong

Proyecto del Taller de Introducción a Visión por Computadora (Universidad del Bío-Bío).

Pipeline de inferencia que detecta enemigos de la zona **Bilewater** de *Hollow Knight: Silksong* en capturas nuevas del juego. Usa el modelo **YOLO11s** entrenado en el Avance 3 (`best.pt`, 15 épocas, 640 px, mAP@50 de 92,0 % en test) y dibuja las detecciones **solo con OpenCV**.

## Clases

El modelo reconoce 10 clases: Ácaro explosivo, Escupebilis pantanoso, Estacafín, Estacafín trampero, Groal el Grande, Gusasucio, Ladrón de rosarios, Polilla briznosa Lagnia, Suciacuajo y Suciarachota.

## Librerías necesarias

| Librería | Uso |
|---|---|
| `ultralytics` | Carga del modelo YOLO11s y predicción (instala PyTorch como dependencia) |
| `opencv-python` | Lectura de imágenes y videos, dibujo de cajas y etiquetas, escritura de resultados |
| `numpy` | Lectura y escritura de imágenes en rutas con caracteres especiales |

Requiere Python 3.9 o superior.

### Instalación

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Estructura del repositorio

```
├── inference.py          # Pipeline de inferencia (Ultralytics + OpenCV)
├── best.pt               # Pesos YOLO11s entrenados en el Avance 3
├── requirements.txt      # Dependencias
├── test_media/           # 10 capturas nuevas (no pertenecen al dataset)
└── outputs/              # Capturas con las detecciones dibujadas
    └── resumen_detecciones.csv
```

## Uso

```bash
# Procesa todas las imágenes y videos de test_media/
python inference.py

# Un archivo puntual, mostrando la ventana de OpenCV
python inference.py --source "test_media/Captura de pantalla (211).png" --show

# Cambiar umbral de confianza y resolución de inferencia
python inference.py --conf 0.4 --imgsz 640
```

Cada imagen se guarda como `outputs/<nombre>_pred.jpg` y cada video como `outputs/<nombre>_pred.mp4`. `outputs/resumen_detecciones.csv` resume la cantidad de detecciones, la confianza media y las clases encontradas por archivo.

### Lógica de dibujo (solo OpenCV)

No se usa `results.plot()` de Ultralytics. Ultralytics solo entrega las coordenadas, la clase y la confianza de cada caja; el dibujo se hace así:

- `cv2.rectangle` dibuja la caja delimitadora con un color fijo por clase.
- `cv2.getTextSize` y `cv2.rectangle` (relleno) crean el fondo de la etiqueta.
- `cv2.putText` escribe `clase confianza`.
- Un contador de detecciones se dibuja en la esquina superior izquierda.
- El grosor y el tamaño del texto se escalan según la resolución de la imagen.

### Parámetros por defecto

| Parámetro | Valor | Motivo |
|---|---|---|
| `--conf` | 0.25 | El umbral óptimo del Avance 3 (0.63, máximo de la curva F1) no deja ninguna detección en las capturas nuevas |
| `--imgsz` | 960 | Las capturas son 1920×1080; a 640 px los enemigos quedan muy pequeños y la confianza baja |

## Ejemplo de inferencia

Captura 211: el Escupebilis pantanoso (arriba) y el Ácaro explosivo (derecha) se detectan con la clase correcta.

![Ejemplo de inferencia](outputs/Captura%20de%20pantalla%20(211)_pred.jpg)

## Datos de prueba

Diez capturas propias en 1920×1080, tomadas jugando en Bilewater, que **no forman parte del dataset de Roboflow**. Se eligieron por ser difíciles:

- **Bajo contraste:** fondos verdes oscuros, del mismo tono que los enemigos.
- **Enemigos parcialmente ocultos:** pegados a paredes, sumergidos en el agua o cortados por el borde de la pantalla.
- **Efectos en pantalla:** proyectiles, partículas y destellos de ataque.
- **Clases sin muestras de prueba en el Avance 3:** Gusasucio y Polilla briznosa Lagnia.

| Captura | Enemigos presentes (anotación manual) | Predicción (conf 0.25, 960 px) | Resultado |
|---|---|---|---|
| 208 | Gusasucio (en el agua) | Nada | Falso negativo |
| 209 | Ácaro explosivo | Ácaro explosivo 0.55 | Acierto |
| 210 | 2 Ácaro explosivo | 2 Estacafín (0.45 y 0.34) | Ubica ambos, clase incorrecta |
| 211 | Ácaro explosivo + Escupebilis pantanoso | Ácaro explosivo 0.30 + Escupebilis pantanoso 0.56 | 2 aciertos |
| 212 | Escupebilis pantanoso (izquierda) | Suciacuajo 0.29 sobre una jaula colgante | Falso negativo + falso positivo |
| 213 | Estacafín | Estacafín 0.58 | Acierto |
| 214 | Suciarachota | Groal el Grande 0.51 | Ubica, clase incorrecta |
| 215 | Suciarachota | Groal el Grande 0.46 | Ubica, clase incorrecta |
| 216 | Suciarachota | Nada | Falso negativo |
| 217 | Polilla briznosa Lagnia | Suciacuajo 0.30 | Ubica, clase incorrecta |

## Análisis de desempeño

### Resumen

De 12 enemigos presentes en las 10 capturas:

| Configuración | Clase correcta | Ubicado con clase incorrecta | No detectado | Falsos positivos de fondo |
|---|---|---|---|---|
| conf 0.63, 640 px (umbral del Avance 3) | 0 | 0 | 12 | 0 |
| conf 0.25, 640 px | 3 | 2 | 7 | 0 |
| **conf 0.25, 960 px (por defecto)** | **4** | **5** | **3** | **1** |

Con la configuración por defecto, la precisión estricta (caja y clase correctas) es 4/10 = 40 % y el recall estricto es 4/12 ≈ 33 %. Si solo se exige ubicar al enemigo, sin importar la clase, el modelo encuentra 9 de 12 (75 %). En el Avance 3 el mismo modelo obtuvo 92,0 % de mAP@50 en test, así que **el desempeño cae fuertemente con datos nuevos**.

### Aciertos

- **El modelo sabe dónde hay un enemigo:** ubicó 9 de 12, aunque se equivoque de especie. Lo que aprendió mejor es la forma general de un enemigo frente al fondo.
- **Clases con silueta distintiva:** el Escupebilis pantanoso de la 211 (0.56) y el Estacafín de la 213 (0.58) se reconocen bien, incluso con el proyectil del Estacafín en pantalla.
- **Ácaro explosivo** se acierta en 209 y 211 cuando está aislado sobre la pared.
- **Pocos falsos positivos de fondo:** solo uno (la jaula de la 212). La 208, con faroles y una carreta muy decorados, no produce detecciones falsas.

### Fallos y limitaciones

1. **El umbral del Avance 3 no se puede reutilizar.** El máximo de la curva F1 (0.63) se calculó sobre imágenes del mismo dataset. En capturas nuevas, la confianza máxima fue 0.61, así que con ese umbral el modelo no detecta nada. La confianza del modelo está **sobreestimada** respecto a datos fuera del dataset.
2. **Confusión entre especies parecidas.** Las Suciarachota de la 214 y la 215 salen como Groal el Grande, la misma confusión observada en los falsos positivos del Avance 3. Los Ácaro explosivo de la 210 salen como Estacafín: ambos son verdes, redondos y del mismo tamaño en pantalla.
3. **Clases sin datos de prueba suficientes.** La Polilla (217) sale como Suciacuajo y el Gusasucio (208) no se detecta. En el Avance 3 ninguna de las dos tenía muestras de prueba, así que su desempeño real nunca se había medido.
4. **Enemigos camuflados o parcialmente ocultos.** El Gusasucio sumergido (208), el Escupebilis oscuro contra la pared (212) y la Suciarachota cortada por el borde inferior (216) no se detectan. Con un umbral de 0.05 aparecen el Gusasucio (0.18) y la Suciarachota de la 216 (0.19) con la clase correcta, pero con muy poca confianza.
5. **La predicción es inestable con la resolución.** El mismo enemigo cambia de clase según `imgsz`: en la 210 es Ácaro explosivo a 640 px y Estacafín a 960 y 1280 px. En la 212, el Escupebilis se detecta a 640 px (0.40) pero no a 960 px. Ninguna resolución es mejor en todas las capturas.
6. **Diferencia de dominio.** El dataset mezcla capturas de video de baja resolución (con la interfaz del reproductor) y sprites recortados sobre fondo negro. Las capturas nuevas son nativas a 1920×1080, más nítidas y con más detalle de fondo. El modelo no generaliza bien a ese cambio.

### Conclusión

El pipeline funciona y el modelo localiza la mayoría de los enemigos, pero no sirve todavía para identificar la especie de forma confiable en partidas reales. El 92 % de mAP@50 del Avance 3 era optimista: el conjunto de test era pequeño (tres clases sin muestras) y muy parecido al de entrenamiento. Para mejorar:

- Agregar capturas nativas en alta resolución y eliminar los sprites recortados.
- Aumentar las muestras de las clases con más confusión (Ácaro/Estacafín, Suciarachota/Groal) y de las clases sin datos de prueba.
- Entrenar más de 15 épocas y a mayor resolución (`imgsz=960`), con augmentation de brillo y contraste.
- Recalibrar el umbral con un conjunto de validación de capturas nuevas, no con el test original.
