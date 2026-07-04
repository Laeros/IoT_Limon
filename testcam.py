import os       
# Desactivar mensajes innecesarios de optimización de CPU de TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  

import cv2
import numpy as np
import psycopg2  
from dotenv import load_dotenv  
import urllib.request  
import time
import tensorflow as tf  # Usamos la API Lite nativa que lee tu archivo .tflite

# Cargar variables de entorno (.env)
load_dotenv()  

FACTOR_CALIBRACION = float(os.getenv("FACTOR_CALIBRACION", 0.22))
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "proyecto_limon")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_PORT = os.getenv("DB_PORT", "5432")

DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))
# Asegúrate de que tu modelo se llame exactamente así en la carpeta del proyecto
RUTA_MODELO = os.path.join(DIRECTORIO_ACTUAL, "model_unquant.tflite")
RUTA_LABELS = os.path.join(DIRECTORIO_ACTUAL, "labels.txt")

# =======================================================
# SISTEMA DE CARGA DE IA (TENSORFLOW LITE)
# =======================================================
interpreter = None
input_details = None
output_details = None
class_names = []

try:
    if os.path.exists(RUTA_MODELO) and os.path.exists(RUTA_LABELS):
        # Inicializar el intérprete de TF Lite
        interpreter = tf.lite.Interpreter(model_path=RUTA_MODELO)
        interpreter.allocate_tensors()
        
        # Obtener detalles de entrada y salida del modelo
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Cargar etiquetas
        with open(RUTA_LABELS, "r", encoding="utf-8") as f:
            class_names = f.readlines()
            
        print("\n[ÉXITO] -> Capa IA: Modelo TensorFlow Lite (.tflite) sincronizado correctamente.")
    else:
        print("\n[AVISO] -> Archivos .tflite o labels.txt no encontrados. Modo OpenCV activo.")
except Exception as e:
    print(f"\n[INFO] -> No se pudo activar el intérprete TFLite: {e}")
    print("Operando en modo geométrico OpenCV puro.")
    interpreter = None

# =======================================================
# GESTIÓN DE BASE DE DATOS POSTGRESQL
# =======================================================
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

# =======================================================
# NÚCLEO DE CLASIFICACIÓN (IA TFLITE + GEOMETRÍA OPENCV)
# =======================================================
def ejecutar_clasificacion(frame):
    fruto_detectado = "limon"  
    categoria_final = "RECHAZO"
    diametro_mm = 0.0
    
    # 1. Inferencia con TensorFlow Lite
    if interpreter is not None:
        # Redimensionar a la entrada del modelo (224x224)
        img_ia = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        img_ia = np.asarray(img_ia, dtype=np.float32).reshape(1, 224, 224, 3)
        img_ia = (img_ia / 127.5) - 1  # Normalización típica de Teachable Machine
        
        # Pasar el frame al intérprete
        interpreter.set_tensor(input_details[0]['index'], img_ia)
        interpreter.invoke()
        
        # Obtener predicciones
        prediccion = interpreter.get_tensor(output_details[0]['index'])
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

    # Si la IA determina que no es un limón, saltar análisis morfológico
    if fruto_detectado != "limon":
        categoria_final = "RECHAZO"
        mascara_vacia = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        cv2.putText(frame, f"DETECTADO: {fruto_detectado.upper()} (DESCARTE)", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame, mascara_vacia, fruto_detectado, categoria_final, diametro_mm

    # 2. Análisis Geométrico y Calibración por Diámetro
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(hsv, np.array([15, 50, 40]), np.array([85, 255, 255]))
    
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

# =======================================================
# CONEXIÓN INICIAL CON LA ESP32-CAM
# =======================================================
URL_STREAM = "http://172.20.10.2:81/stream"

# --- PARCHE DE CORTESÍA ELÉCTRICA ---
# Esperamos 2 segundos antes de conectarnos para darle tiempo a la placa a iniciar
# el servidor de streaming cómodamente tras su arranque o reconexión.
print("\n[PAUSA] Esperando 2 segundos para estabilizar la red inalámbrica...")
time.sleep(2.0)

print(f"[CONECTANDO] -> Intentando abrir el flujo de video en: {URL_STREAM}")

try:
    stream = urllib.request.urlopen(URL_STREAM, timeout=10)
    bytes_buffer = bytes()
    print("[ÉXITO] -> Flujo de red enlazado con la ESP32-CAM.\n")
except Exception as e:
    print(f"\n[ERROR CRÍTICO] -> No hay respuesta de la cámara: {e}")
    print("Asegúrese de que el hardware esté encendido y en la misma red Wi-Fi.")
    exit()

print("=======================================================")
print("PROCESADOR DE INVENTARIO AUTOMATIZADO ACTIVO")
print("Presione 's' para guardar | 'q' para salir de la app")
print("=======================================================\n")

# =======================================================
# BUCLE PRINCIPAL DE PROCESAMIENTO TOLERANTE A FALLOS
# =======================================================
while True:
    try:
        # Leer el buffer de red (4KB incrementales)
        bytes_buffer += stream.read(4096)
        a = bytes_buffer.find(b'\xff\xd8') # Inicio de trama JPEG
        b = bytes_buffer.find(b'\xff\xd9') # Fin de trama JPEG
        
        if a != -1 and b != -1 and a < b:
            jpg = bytes_buffer[a:b+2]
            bytes_buffer = bytes_buffer[b+2:]
            
            # Control de protección: descartar imágenes incompletas
            if not jpg or len(jpg) < 100: 
                continue
                
            np_arr = np.frombuffer(jpg, dtype=np.uint8)
            if np_arr.size == 0:
                continue

            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
                
            # Procesamiento de la captura
            frame_display, mascara_display, fruta, categoria, medida = ejecutar_clasificacion(frame.copy())
            
            accion_teclado = cv2.waitKey(1) & 0xFF
            
            if accion_teclado == ord('s'):
                insertar_registro_inventario(fruta, categoria, medida)
                cv2.putText(frame_display, "REGISTRO GUARDADO EN POSTGRESQL!", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Ventana 1: Vista Procesada (ESP32-CAM)", frame_display)
                cv2.waitKey(300)

            # Renderizado de interfaces OpenCV
            cv2.imshow("Ventana 1: Vista Procesada (ESP32-CAM)", frame_display)
            cv2.imshow("Ventana 2: Vista de Segmentacion (Mascara)", mascara_display)
            
            # --- PARCHE ANTI-CALENTAMIENTO / FPS ---
            # Un leve delay para estabilizar peticiones y aliviar la carga de la placa
            time.sleep(0.045) 
            
            if accion_teclado == ord('q'): 
                break
                
        elif a != -1 and b != -1 and a > b:
            # Re-lineación del buffer en caso de desfase binario
            bytes_buffer = bytes_buffer[a:]
            
    except Exception as e:
        # Si la placa sufre una micro-caída eléctrica por voltaje, Python se recupera solo
        print(f"\n[ALERTA DE FLUJO] Enlace interrumpido ({e}). Intentando reconexión en 3 segundos...")
        cv2.destroyAllWindows()
        time.sleep(3)  
        try:
            stream = urllib.request.urlopen(URL_STREAM, timeout=5)
            bytes_buffer = bytes()
            print("[RE-CONECTADO] -> El flujo de video volvió a la normalidad.")
        except:
            print("[RE-INTENTO FALLIDO] -> Buscando señal de hardware inalámbrico...")
            pass

cv2.destroyAllWindows()