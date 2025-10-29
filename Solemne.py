# ---------------------------------------------------------------------------
# SCRIPT DE COMPARACIÓN DE MODELOS DE REGRESIÓN (VERSIÓN CORREGIDA)
# Objetivo: Predecir 'Speed_km/h' en el dataset de congestión.
# ---------------------------------------------------------------------------

# === 1. IMPORTACIÓN DE LIBRERÍAS ===
import pandas as pd
import numpy as np
import time  # Para medir el tiempo de entrenamiento
import os    # <--- IMPORTANTE: Para encontrar la ruta del archivo

# --- Preprocesamiento ---
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# --- Modelos de Regresión ---
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

# Ignorar advertencias para una salida más limpia
import warnings
warnings.filterwarnings('ignore')

print("Librerías importadas exitosamente.")

# === 2. CARGA Y PREPARACIÓN DE DATOS (ETL) ===

# --- 2.0. Carga Segura del Archivo (CORRECCIÓN 1) ---
# Esto busca el archivo CSV en la MISMA CARPETA donde está el script .py
try:
    script_dir = os.path.dirname(__file__) # Ruta de la carpeta del script
    file_name = "Congestion_Santiago_05_2025.csv"
    file_path = os.path.join(script_dir, file_name)
    
    df = pd.read_csv(file_path)
    print(f"Dataset '{file_name}' cargado. Forma inicial: {df.shape}")
except FileNotFoundError:
    print(f"Error: No se encontró el archivo '{file_name}'.")
    print(f"Asegúrate de que '{file_name}' esté en la misma carpeta que tu script de Python.")
    exit()
except Exception as e:
    print(f"Error al cargar el archivo: {e}")
    exit()

# --- 2.1. Limpieza de Datos ---
df_cleaned = df.dropna().copy()
print(f"Dataset después de eliminar nulos. Forma: {df_cleaned.shape}")

# --- 2.2. Ingeniería de Características (Feature Engineering) ---

# Convertir 'Hora Inicio' a una característica numérica (la hora del día).
df_cleaned['hora'] = pd.to_datetime(df_cleaned['Hora Inicio'], format='%H:%M').dt.hour

# --- CORRECCIÓN 2: Limpieza de la columna 'Fecha' ---
# 1. Limpiamos la columna: tomamos solo el texto ANTES del primer espacio
#    Esto convierte '23_05_2025 (1)' en '23_05_2025'
fecha_limpia = df_cleaned['Fecha'].str.split(' ').str[0]

# 2. Ahora sí convertimos la columna ya limpia
df_cleaned['dia_semana'] = pd.to_datetime(fecha_limpia, format='%d_%m_%Y').dt.dayofweek
# --- FIN DE LA CORRECCIÓN 2 ---


# --- 2.3. Definición de Features (X) y Target (y) ---
y = df_cleaned['Speed_km/h']

features = [
    'Latitud', 'Longitud', 'Duration_hrs', 'Length_km', 'Commune', 
    'Peak_Time', 'hora', 'dia_semana'
]
X = df_cleaned[features]

print(f"Definidos X (features, {X.shape}) e y (target, {y.shape}).")
print("\nFeatures seleccionadas:")
print(X.info())


# === 3. PREPROCESAMIENTO Y PIPELINES ===
numeric_features = ['Latitud', 'Longitud', 'Duration_hrs', 'Length_km', 'hora', 'dia_semana']
categorical_features = ['Commune', 'Peak_Time']

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough'
)

print("\nPreprocesador (Scaler + OneHotEncoder) creado.")


# === 4. DEFINICIÓN DE MODELOS ===
models = {
    "1. Regresión Lineal": Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', LinearRegression())
    ]),
    
    "2. K-NN (k=10)": Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', KNeighborsRegressor(n_neighbors=10))
    ]),
    
    "3. Árbol de Decisión (max_depth=10)": Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', DecisionTreeRegressor(max_depth=10, random_state=42))
    ]),
    
    "4. SVR (Kernel Lineal)": Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', SVR(kernel='linear'))
    ]),
    
    "5. Red Neuronal (MLP)": Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, 
                             activation='relu', solver='adam', 
                             random_state=42, early_stopping=True))
    ])
}

print(f"{len(models)} modelos definidos y listos en Pipelines.")


# === 5. VALIDACIÓN CRUZADA (Cross-Validation) ===
N_SPLITS = 5
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

results = []

print(f"\nIniciando Validación Cruzada (K-Fold n_splits={N_SPLITS})...")
print("-" * 50)

for model_name, pipeline in models.items():
    
    print(f"Evaluando modelo: {model_name}...")
    start_time = time.time()
    
    # R-cuadrado (R2)
    r2_scores = cross_val_score(pipeline, X, y, cv=kf, scoring='r2', n_jobs=-1)
    
    # RMSE (Error Cuadrático Medio Raíz)
    mse_scores = cross_val_score(pipeline, X, y, cv=kf, scoring='neg_mean_squared_error', n_jobs=-1)
    rmse_scores = np.sqrt(-mse_scores)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    results.append({
        "Modelo": model_name,
        "R2 (Promedio)": np.mean(r2_scores),
        "R2 (Std Dev)": np.std(r2_scores),
        "RMSE (Promedio)": np.mean(rmse_scores),
        "RMSE (Std Dev)": np.std(rmse_scores),
        "Tiempo (seg)": total_time
    })

print("Evaluación completada.")
print("-" * 50)


# === 6. PRESENTACIÓN DE RESULTADOS ===
results_df = pd.DataFrame(results)
results_df_sorted = results_df.sort_values(by="R2 (Promedio)", ascending=False)

print("\n=== RESULTADOS DE LA COMPARACIÓN DE MODELOS (Ordenados por R2) ===")
print(results_df_sorted.to_string())

best_r2_model = results_df_sorted.iloc[0]
best_rmse_model = results_df.sort_values(by="RMSE (Promedio)", ascending=True).iloc[0]

print("\n--- Conclusión del Análisis ---")
print(f"Mejor Modelo (R2): {best_r2_model['Modelo']} (R2 = {best_r2_model['R2 (Promedio)']:.4f})")
print(f"Mejor Modelo (RMSE): {best_rmse_model['Modelo']} (RMSE = {best_rmse_model['RMSE (Promedio)']:.4f} km/h)")
print(f"\nEl modelo '{best_rmse_model['Modelo']}' predice la velocidad con un error promedio de +/- {best_rmse_model['RMSE (Promedio)']:.2f} km/h.")

# Guardar los resultados en un CSV para tu informe
results_output_path = os.path.join(script_dir, "resultados_comparacion_modelos.csv")
results_df_sorted.to_csv(results_output_path, index=False)
print(f"\nResultados guardados en 'resultados_comparacion_modelos.csv'")