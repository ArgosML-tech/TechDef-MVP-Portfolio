import pandas as pd
import random
import os

# --- CONFIGURACIÓN ---
FILE_PATH = 'fake_news_spanish_multiclass.csv' # 💥 CAMBIO DE NOMBRE DE ARCHIVO
NUM_SAMPLES = 5000

# 💥 NUEVAS CATEGORÍAS DE RIESGO
CATEGORIAS_RIESGO = {
    'CIBERSEGURIDAD': ["Descubren vulnerabilidad crítica", "La élite global ha comprado el 5G", "Un nuevo virus resistente"],
    'DESESTABILIZACION_POLITICA': ["El ministro de defensa dimitirá por corrupción", "Un político es acusado de espiar a la oposición"],
    'RIESGO_OPERACIONAL': ["La OTAN anuncia nuevos ejercicios militares en el sur", "El ejército ha desplegado drones de vigilancia masiva"],
    'ECONOMIA_GENERAL': ["La economía de la región creció un 2%", "Los precios de la vivienda bajan por tercera vez"]
}

# Modificadores de estilo para simular Desinformación (Clase 1)
MODIFICADORES_FALSO = [
    "según un informe filtrado y no verificado de Telegram", 
    "¡Alerta máxima! Fuentes anónimas confirman pánico total", 
    "Expertos desmienten la versión oficial, la verdad oculta es...", 
    "Esto no lo verás en la prensa. La fuente real es oscura y secreta"
]

# Modificadores de estilo para simular Información Verificable (Clase 0)
MODIFICADORES_VERDADERO = [
    "según la Agencia EFE", 
    "ha sido confirmado por un portavoz oficial", 
    "publicado en el Boletín Oficial del Estado (BOE)", 
    "los datos provienen del Instituto Nacional de Estadística (INE)"
]

# --- FUNCIÓN DE GENERACIÓN ---

def generate_data(num_samples):
    """Genera un DataFrame simulado de noticias, etiquetas binarias y categorías de riesgo."""
    data = []
    
    # Lista plana de todos los temas para elegir un tema base
    temas_planos = [(tema, categoria) for categoria, temas in CATEGORIAS_RIESGO.items() for tema in temas]
    
    for _ in range(num_samples):
        label = random.choice([0, 1])
        
        # Seleccionar un tema base y su categoría real
        base_text, risk_category = random.choice(temas_planos)
        
        if label == 1:
            # Texto simulado FALSO (con modismos sensacionalistas)
            full_text = f"¡URGENTE! {base_text}. {random.choice(MODIFICADORES_FALSO)}. La noticia tiene errores obvios de ortografía."
        else:
            # Texto simulado VERDADERO (con fuentes formales)
            full_text = f"NOTICIA VERIFICADA: {base_text}. {random.choice(MODIFICADORES_VERDADERO)}. Los hechos son claros y comprobables."
        
        # Guardamos la categoría de riesgo (la clave para la funcionalidad avanzada)
        data.append({'text': full_text, 'label': label, 'risk_category': risk_category})
    
    return pd.DataFrame(data)

# --- EJECUCIÓN ---

if os.path.exists(FILE_PATH):
    print(f"⚠️ El archivo '{FILE_PATH}' ya existe. Terminando para evitar sobrescribirlo.")
else:
    print(f"Generando {NUM_SAMPLES} filas de datos simulados con categorías de riesgo...")
    df_simulated = generate_data(NUM_SAMPLES)
    
    # Guardar el DataFrame en formato CSV
    df_simulated.to_csv(FILE_PATH, index=False)
    
    print(f"✅ ¡Archivo de simulación creado exitosamente como '{FILE_PATH}' con {NUM_SAMPLES} filas.")
    print("\nAhora debes actualizar 'train_model.py' para cargar este nuevo archivo y entrenar el modelo multicategoría.")
