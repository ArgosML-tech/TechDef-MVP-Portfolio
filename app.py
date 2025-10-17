import streamlit as st
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import nltk
from nltk.corpus import stopwords
import pandas as pd
import warnings
import plotly.express as px # Importar Plotly para gráficos
warnings.filterwarnings('ignore')

# --- CONFIGURACIÓN DE NLTK Y STOPWORDS ---
try:
    # Descargar stopwords de NLTK si aún no están disponibles
    stopwords_es = stopwords.words('spanish')
except LookupError:
    nltk.download('stopwords')
    stopwords_es = stopwords.words('spanish')

# --- FUNCIÓN DE LIMPIEZA DE TEXTO (Reutilizada y mejorada) ---
def clean_text(text):
    """Limpia el texto, elimina URLs, caracteres especiales y stopwords."""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()        
    text = re.sub(r'http\S+|https\S+|www\.\S+', '', text)        
    text = re.sub(r'[^a-záéíóúüñ0-9\s]', '', text)        
    
    words = text.split()
    words = [word for word in words if word not in stopwords_es]
    text = " ".join(words)
    
    text = re.sub(r'\s+', ' ', text).strip()        
    return text

# --- CARGA DE MODELOS MULTICLASE ---
@st.cache_resource
def load_multiclass_models():
    """Carga el vectorizador TF-IDF y el modelo clasificador multiclase."""
    try:
        # 💥 CAMBIO CRÍTICO: Cargar los nuevos archivos multiclase
        vectorizer = joblib.load('tfidf_multiclass_vectorizer.joblib')
        model = joblib.load('nb_multiclass_model.joblib')
        return vectorizer, model
    except FileNotFoundError:
        st.error("⚠️ ERROR: No se encontraron los archivos del modelo MULTICLASE. "
                 "Asegúrate de que 'tfidf_multiclass_vectorizer.joblib' y "
                 "'nb_multiclass_model.joblib' estén en el mismo directorio y hayan sido entrenados.")
        st.stop()

# Cargar modelos al inicio
vectorizer_mc, model_mc = load_multiclass_models()
CLASSES = model_mc.classes_ # Obtiene las clases entrenadas

# --- CONFIGURACIÓN DE LA INTERFAZ DE STREAMLIT ---
st.set_page_config(
    page_title="CDT - Clasificador OSINT Multiclase",
    page_icon="🛡️",
    layout="centered")

# Título principal
st.title("🛡️ Cognitive Defense Tool (CDT): Clasificador de Riesgo OSINT")

# Descripción e instrucciones
st.markdown("""
### 📋 Instrucciones
Esta herramienta utiliza Machine Learning (NLP) para analizar textos y clasificarlos en una de las **categorías de riesgo operacionales** definidas.

**Clases:** Las posibles amenazas son: `CIBERSEGURIDAD`, `RIESGO_OPERACIONAL`, `DESESTABILIZACION_POLITICA`, y `ECONOMIA_GENERAL`.

---""")

# Área de texto para input del usuario
texto_input = st.text_area(
    "Pega el texto de la noticia aquí:",
    height=200,
    placeholder="Ejemplo: ¡URGENTE! El ministro de defensa dimitirá por corrupción...",
    help="Introduce el texto que deseas analizar para clasificar la amenaza.")

# Botón para ejecutar el análisis
if st.button("🔍 Analizar Riesgo Operacional", type="primary"):
        
    if not texto_input or texto_input.strip() == "":
        st.warning("⚠️ Por favor, introduce un texto para analizar.")
    else:
        # Mostrar spinner mientras se procesa
        with st.spinner("Analizando el contenido y clasificando la amenaza..."):
                        
            # 1. Limpiar el texto de entrada (¡Crucial!)
            texto_limpio = clean_text(texto_input)
            
            # 2. Vectorizar el texto limpio (Usando el vectorizador multiclase)
            texto_vectorizado = vectorizer_mc.transform([texto_limpio])
            
            # 3. Realizar la predicción multiclase
            prediccion_clase = model_mc.predict(texto_vectorizado)[0]
            probabilidades = model_mc.predict_proba(texto_vectorizado)[0]
            
            # Encontrar la máxima probabilidad y su índice
            max_prob_index = probabilidades.argmax()
            confianza_maxima = probabilidades[max_prob_index]
            
            st.markdown("---")
            
            # 4. Mostrar el resultado
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.metric(label="Clasificación de Máxima Confianza", value=prediccion_clase)
                
            with col2:
                # Usamos un color de alerta si la confianza es superior al 80% (simulación de amenaza alta)
                if confianza_maxima > 0.8:
                    st.success(f"Nivel de Confianza: {confianza_maxima*100:.2f}%")
                    st.markdown(f"**Resultado:** El modelo clasifica esto como una amenaza directa de tipo **{prediccion_clase}**.")
                else:
                    st.info(f"Nivel de Confianza: {confianza_maxima*100:.2f}%")
                    st.markdown(f"**Resultado:** Clasificación: **{prediccion_clase}**. La confianza es moderada, requiere revisión humana.")

            
            # Mostrar el detalle de las probabilidades (VISUALIZACIÓN AVANZADA)
            st.subheader("Distribución de Probabilidades de Riesgo")
            prob_df = pd.DataFrame({
                'Categoría de Riesgo': CLASSES,
                'Probabilidad': probabilidades
            }).sort_values(by='Probabilidad', ascending=False)
            
            # Gráfico de barras usando Plotly
            fig = px.bar(
                prob_df,
                x='Probabilidad',
                y='Categoría de Riesgo',
                orientation='h',
                color='Probabilidad',
                color_continuous_scale=px.colors.sequential.Sunsetdark,
                title='Confianza de Clasificación por Categoría'
            )
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)

            # Mostrar el texto limpio procesado (colapsable)
            with st.expander("🔍 Ver texto procesado"):
                st.code(texto_limpio, language=None)

# PIE DE PÁGINA
# --------------
st.markdown("---")
st.markdown("""<div style='text-align: center; color: #666; font-size: 0.9em;'>
    <p>🛡️ <strong>Cognitive Defense Tool (CDT)</strong></p>
    <p>Prototipo Multiclase • Desarrollado con Streamlit • Machine Learning • NLP</p>
    <p><em>Este modelo fue entrenado con datos de simulación. La precisión es alta debido a patrones claros.</em></p>
</div>""", unsafe_allow_html=True)
