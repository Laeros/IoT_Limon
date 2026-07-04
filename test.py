import os      
os.environ["TF_USE_LEGACY_KERAS"] = "1"  
import cv2
import numpy as np
import psycopg2  
from dotenv import load_dotenv  

load_dotenv()  

FACTOR_CALIBRACION = float(os.getenv("FACTOR_CALIBRACION", 0.22))
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "proyecto_limon")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_PORT = os.getenv("DB_PORT", "5432")

DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(DIRECTORIO_ACTUAL, "keras_Model.h5")
RUTA_LABELS = os.path.join(DIRECTORIO_ACTUAL, "labels.txt")

try:
    from keras.models import load_model
    
    # Verificamos primero si físicamente existen los archivos en la ruta calculada
    if os.path.exists(RUTA_MODELO) and os.path.exists(RUTA_LABELS):
        model = load_model(RUTA_MODELO, compile=False)
        # Cargamos las etiquetas forzando la codificación utf-8
        with open(RUTA_LABELS, "r", encoding="utf-8") as f:
            class_names = f.readlines()
        print("\n[ÉXITO] -> Capa IA: Modelo Teachable Machine sincronizado con éxito.")
    else:
        print("\n[AVISO] -> Archivos de IA no encontrados en la ruta raíz. Modo OpenCV activo.")
        model = None
except Exception as e:
    print(f"\n[INFO] -> Capa IA desactivada (Error: {e}). Operando en modo geométrico OpenCV.")
    model = None

def insertar_registro_inventario(variedad, categoria, diametro):
    if not DB_PASSWORD: 
        print("[ALERTA] No se detectó DB_PASSWORD en el archivo .env")
        return
    conexion = None
    try:
        conexion = psycopg2.connect(
            host=DB_HOST, database=DB_NAME, user=DB_USER, password=DB_PASSWORD, port=DB_PORT
        )
        cursor = conexion.cursor()
        query = """
            INSERT INTO control_inventario_limon (variedad_citrico, categoria_calibre, diametro_ecuatorial_mm)
            VALUES (%s, %s, %s);
        """
        cursor.execute(query, (variedad, categoria, diametro))
        conexion.commit()
        print(f"[POSTGRESQL] Guardado -> {variedad.upper()} | {categoria} | {diametro}mm")
        cursor.close()
    except Exception as error:
        print(f"[ERROR BASE DE DATOS]: {error}")
    finally:
        if conexion is not None: 
            conexion.close()

def ejecutar_clasificacion(frame):
    fruto_detectado = "limon"  
    categoria_final = "RECHAZO"
    diametro_mm = 0.0
    
    # 1. EJECUCIÓN DE LA INTELIGENCIA ARTIFICIAL
    if model is not None:
        img_ia = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        img_ia = np.asarray(img_ia, dtype=np.float32).reshape(1, 224, 224, 3)
        img_ia = (img_ia / 127.5) - 1
        prediccion = model.predict(img_ia, verbose=0)
        indice = np.argmax(prediccion)
        
        if prediccion[0][indice] > 0.75:
            clase_sucia = class_names[indice].strip().lower()
            if "limon" in clase_sucia:
                fruto_detectado = "limon"
            elif "naranja" in clase_sucia:
                fruto_detectado = "naranja"
            elif "toronja" in clase_sucia:
                fruto_detectado = "toronja"
            else:
                fruto_detectado = "otros"

    if fruto_detectado != "limon":
        categoria_final = "RECHAZO"
        mascara_vacia = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        # Añadimos texto de advertencia en rojo
        cv2.putText(frame, f"DETECTADO: {fruto_detectado.upper()} (DESCARTE)", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame, mascara_vacia, fruto_detectado, categoria_final, diametro_mm

    # 2. ANÁLISIS GEOMÉTRICO CON OPENCV (Solo si pasó el filtro de la IA)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Rango de color expandido para capturar tonalidades verdes y amarillas del Limón Sutil
    mascara = cv2.inRange(hsv, np.array([15, 50, 40]), np.array([85, 255, 255]))
    
    # FILTRO INDUSTRIAL ANTI-RUIDO
    kernel = np.ones((5, 5), np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
    
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contornos:
        c = max(contornos, key=cv2.contourArea)
        if cv2.contourArea(c) > 600:
            x, y, w, h = cv2.boundingRect(c)
            diametro_pixeles = max(w, h)
            diametro_mm = round(diametro_pixeles * FACTOR_CALIBRACION, 1)
            
            if diametro_mm > 55.0:
                categoria_final = "GRANDE"
                color_nodo = (0, 255, 0)
            elif 45.0 <= diametro_mm <= 55.0:
                categoria_final = "MEDIANO"
                color_nodo = (255, 255, 0)
            elif 38.0 <= diametro_mm < 45.0:
                categoria_final = "PEQUENO"
                color_nodo = (0, 255, 255)
            else:
                categoria_final = "RECHAZO"
                color_nodo = (0, 0, 255)
                
            cv2.rectangle(frame, (x, y), (x + w, y + h), color_nodo, 2)
            cv2.putText(frame, f"{categoria_final} ({diametro_mm}mm)", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_nodo, 2)
            
    return frame, mascara, fruto_detectado, categoria_final, diametro_mm

cap = cv2.VideoCapture(0)

print("\n=======================================================")
print("SIMULADOR OPTIMIZADO INICIALIZADO")
print(" - Control de rutas absolutas para TensorFlow H5 activo.")
print("=======================================================\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame_display, mascara_display, fruta, categoria, medida = ejecutar_clasificacion(frame.copy())
    
    accion_teclado = cv2.waitKey(1) & 0xFF
    
    if accion_teclado == ord('s'):
        insertar_registro_inventario(fruta, categoria, medida)
        cv2.putText(frame_display, "REGISTRO GUARDADO EN POSTGRESQL!", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Ventana 1: Vista Procesada (Camara Real)", frame_display)
        cv2.waitKey(300)

    cv2.imshow("Ventana 1: Vista Procesada (Camara Real)", frame_display)
    cv2.imshow("Ventana 2: Vista de Segmentacion (Mascara OpenCV)", mascara_display)
    
    if accion_teclado == ord('q'): break

cap.release()
cv2.destroyAllWindows()