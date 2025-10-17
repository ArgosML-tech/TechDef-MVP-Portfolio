import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import nltk
from nltk.corpus import stopwords
import warnings
warnings.filterwarnings('ignore') # Ocultar los warnings de sklearn

# Descargar stopwords de NLTK si aún no lo has hecho
try:
    stopwords_es = stopwords.words('spanish')
except LookupError:
    nltk.download('stopwords')
    stopwords_es = stopwords.words('spanish')

# ================================================================
# FASE 1: PREPARACIÓN Y LIMPIEZA DE DATOS (Carga de CSV Multiclase)
# ================================================================
print("="*80)
print("FASE 1: PREPARACIÓN Y LIMPIEZA DE DATOS (Carga de CSV Multiclase)")
print("="*80)

# 💥 CAMBIO CRÍTICO: Cargar el archivo de datos multicategoría
FILE_PATH = 'fake_news_spanish_multiclass.csv' 

try:
    # Carga el archivo. Ahora usamos la columna 'risk_category' para la multiclase.
    df = pd.read_csv(FILE_PATH)
    # Filtra las columnas necesarias y elimina cualquier fila con valores nulos
    # Nota: Mantenemos 'label' por si queremos entrenar el binario de nuevo
    df = df[['text', 'risk_category']].dropna() 
    print(f"✓ Datos cargados exitosamente desde {FILE_PATH}. Total de muestras: {len(df)}")
    
except FileNotFoundError:
    print(f"⚠️ ERROR: Archivo '{FILE_PATH}' no encontrado.")
    print("Por favor, ejecuta 'generate_fake_data.py' primero para crear el dataset.")
    exit() 

# 2. Función de limpieza de texto (incluye eliminación de stopwords)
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

# 3. Aplicar la función de limpieza y división
df['clean_text'] = df['text'].apply(clean_text)

if df.empty:
    print("El DataFrame está vacío después de la limpieza. Terminando el script.")
    exit()

# 💥 CAMBIO CRÍTICO: Usar 'risk_category' como la variable objetivo (y)
X = df['clean_text']
y = df['risk_category']

# Usamos stratify=y para asegurar que la proporción de categorías sea similar en ambos conjuntos
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.20, 
    random_state=42,
    stratify=y 
)

print(f"✓ Datos divididos: X_train ({X_train.shape[0]}), X_test ({X_test.shape[0]})")
print(f"Clases de riesgo a entrenar: {y.unique()}")
print("="*80 + "\n")


# ================================================================
# FASE 2: ENTRENAMIENTO Y EVALUACIÓN DEL MODELO MULTICLASE
# ================================================================
print("="*80)
print("FASE 2: CONSTRUCCIÓN Y EVALUACIÓN DEL MODELO MULTICLASE")
print("="*80)

# 1. VECTORIZACIÓN CON TF-IDF
print("1. Vectorizando textos con TF-IDF...")
vectorizer_mc = TfidfVectorizer() # mc = MultiClass
vectorizer_mc.fit(X_train)
X_train_tfidf = vectorizer_mc.transform(X_train)
X_test_tfidf = vectorizer_mc.transform(X_test)

print(f"   ✓ Vocabulario creado: {len(vectorizer_mc.vocabulary_)} términos únicos")
print(f"   ✓ X_train_tfidf shape: {X_train_tfidf.shape}")
print()

# 2. ENTRENAMIENTO DEL MODELO MULTICLASE
print("2. Entrenando el modelo Naive Bayes (Multiclase)...")
modelo_mc = MultinomialNB()
modelo_mc.fit(X_train_tfidf, y_train)
print("   ✓ Modelo entrenado exitosamente")
print()

# 3. PREDICCIÓN Y EVALUACIÓN
print("3. Realizando predicciones y evaluando el modelo...")
y_pred = modelo_mc.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
print(f"ACCURACY SCORE (Precisión General): {accuracy:.4f} ({accuracy*100:.2f}%)")
print()

print("MATRIZ DE CONFUSIÓN:")
# Mostrar matriz de confusión, útil para multicategoría
print(pd.DataFrame(confusion_matrix(y_test, y_pred), 
                   index=modelo_mc.classes_, 
                   columns=modelo_mc.classes_))
print()

print("REPORTE DE CLASIFICACIÓN (Multiclase):")
print(classification_report(y_test, y_pred))
print("="*80 + "\n")


# ================================================================
# GUARDAR MODELOS MULTICLASE PARA STREAMLIT
# ================================================================
print("="*80)
print("GUARDANDO MODELOS MULTICLASE PARA DESPLIEGUE...")
print("="*80)

# Guardar el nuevo vectorizador (para el set multiclase)
joblib.dump(vectorizer_mc, 'tfidf_multiclass_vectorizer.joblib')
print("✓ Vectorizador Multiclase guardado como 'tfidf_multiclass_vectorizer.joblib'")

# Guardar el nuevo modelo (clasificador multiclase)
joblib.dump(modelo_mc, 'nb_multiclass_model.joblib')
print("✓ Modelo Multiclase guardado como 'nb_multiclass_model.joblib'")

print("\n🚀 ¡Modelos MULTICLASE guardados exitosamente!")
print("Recuerda actualizar 'app.py' para cargar y usar estos nuevos modelos.")
print("="*80)
