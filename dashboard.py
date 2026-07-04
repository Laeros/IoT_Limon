import os
import streamlit as st
import pandas as pd
import psycopg2
import plotly.express as px
from dotenv import load_dotenv

# Configuración visual de la página
st.set_page_config(page_title="Dashboard Agroindustrial - Limón Sutil", layout="wide")

# Cargar variables de entorno del archivo .env común
load_dotenv()
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "proyecto_limon")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_PORT = os.getenv("DB_PORT", "5432")

# Función para extraer datos en tiempo real de PostgreSQL acoplada a pgAdmin
def obtener_datos():
    if not DB_PASSWORD:
        return pd.DataFrame([
            {"id": 1, "lote_id": "LOTE-SIM-LAPTOP-01", "variedad_citrico": "limon", "categoria_calibre": "MEDIANO", "diametro_ecuatorial_mm": 48.2, "timestamp_registro": pd.Timestamp.now()},
            {"id": 2, "lote_id": "LOTE-SIM-LAPTOP-01", "variedad_citrico": "limon", "categoria_calibre": "GRANDE", "diametro_ecuatorial_mm": 56.5, "timestamp_registro": pd.Timestamp.now()},
            {"id": 3, "lote_id": "LOTE-SIM-LAPTOP-01", "variedad_citrico": "naranja", "categoria_calibre": "RECHAZO", "diametro_ecuatorial_mm": 0.0, "timestamp_registro": pd.Timestamp.now()},
            {"id": 4, "lote_id": "LOTE-SIM-LAPTOP-01", "variedad_citrico": "limon", "categoria_calibre": "PEQUENO", "diametro_ecuatorial_mm": 41.1, "timestamp_registro": pd.Timestamp.now()}
        ])
    
    try:
        conexion = psycopg2.connect(
            host=DB_HOST, database=DB_NAME, user=DB_USER, password=DB_PASSWORD, port=DB_PORT
        )
        # Consulta adaptada con tus nombres de columna reales de pgAdmin
        query = """
            SELECT id, lote_id, variedad_citrico, categoria_calibre, diametro_ecuatorial_mm, timestamp_registro 
            FROM control_inventario_limon 
            ORDER BY id DESC;
        """
        df = pd.read_sql_query(query, conexion)
        conexion.close()
        return df
    except Exception as e:
        st.error(f"Error al conectar con PostgreSQL: {e}")
        return pd.DataFrame()

# --- INTERFAZ GRÁFICA DEL DASHBOARD ---
st.title("🍋 Sistema IoT de Clasificación y Control de Inventario")
st.subheader("Monitoreo de Faja Transportadora Cenital - Planta de Postcosecha")
st.markdown("---")

# Botón para refrescar lecturas manualmente
if st.button("🔄 Actualizar Datos de la Faja"):
    st.rerun()

df_datos = obtener_datos()

if not df_datos.empty:
    # 1. Métricas de Alto Nivel
    total_procesados = len(df_datos)
    limones_validos = df_datos[df_datos['categoria_calibre'] != 'RECHAZO']
    descartes = df_datos[df_datos['categoria_calibre'] == 'RECHAZO']
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Ingresos en Faja", f"{total_procesados} uds")
    with col2:
        st.metric("Limones Aptos Comerciales", f"{len(limones_validos)} uds")
    with col3:
        st.metric("Total Descartes / Fallas", f"{len(descartes)} uds", delta="- Alerta de Línea", delta_color="inverse")
    with col4:
        promedio_diametro = round(limones_validos['diametro_ecuatorial_mm'].mean(), 1) if len(limones_validos) > 0 else 0
        st.metric("Ø Ecuatorial Promedio", f"{promedio_diametro} mm")

    st.markdown("---")

    # 2. Bloque de Gráficos Estadísticos
    col_grafico1, col_grafico2 = st.columns(2)
    
    with col_grafico1:
        st.markdown("### 📊 Distribución de Calibres Aceptados (NTP)")
        if len(limones_validos) > 0:
            fig_barras = px.histogram(
                limones_validos, 
                x="categoria_calibre", 
                color="categoria_calibre",
                labels={"categoria_calibre": "Calibre", "count": "Cantidad"},
                color_discrete_map={"GRANDE": "#2ca02c", "MEDIANO": "#9467bd", "PEQUENO": "#17becf"}
            )
            st.plotly_chart(fig_barras, use_container_width=True)
        else:
            st.info("Esperando datos de limones clasificados...")

    with col_grafico2:
        st.markdown("### ⚠️ Análisis de Eficiencia (Aptos vs Rechazos)")
        conteo_tipos = df_datos['categoria_calibre'].apply(lambda x: 'Apto Comercial' if x != 'RECHAZO' else 'Descarte / Ruido Visual').value_counts().reset_index()
        fig_torta = px.pie(
            conteo_tipos, 
            values='count', 
            names='categoria_calibre',
            color='categoria_calibre',
            color_discrete_map={'Apto Comercial': '#2ecc71', 'Descarte / Ruido Visual': '#e74c3c'}
        )
        st.plotly_chart(fig_torta, use_container_width=True)

    st.markdown("---")

    # 3. Vista de la Base de Datos en Vivo
    st.markdown("### 📋 Registro Histórico de Inspección (PostgreSQL)")
    # Renombramos visualmente las columnas para que se vean elegantes en el reporte
    df_presentacion = df_datos.rename(columns={
        "id": "ID",
        "lote_id": "ID Lote",
        "variedad_citrico": "Fruto",
        "categoria_calibre": "Calibre Asignado",
        "diametro_ecuatorial_mm": "Diámetro (mm)",
        "timestamp_registro": "Fecha/Hora Servidor"
    })
    st.dataframe(df_presentacion, use_container_width=True)
    
else:
    st.warning("La base de datos se encuentra vacía o desconectada. Registre un fruto presionando 's' en la cámara.")