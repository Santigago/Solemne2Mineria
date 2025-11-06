import pandas as pd
import numpy as np
import time
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# --- 1. CONFIGURACIÓN ---
OUTPUT_DIR = 'resultados_finales'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# La ruta del archivo CSV es la que subiste
CSV_FILE = os.path.join(os.path.dirname(__file__), 'Congestion_Santiago_05_2025.csv')
df = pd.read_csv(CSV_FILE)

# Definición de X e y (Regresión: Predecir Speed_km/h)
X = df[['Duration_hrs', 'Length_km', 'Peak_Time', 'Commune', 'Street']]
y = df['Speed_km/h']

# Columnas para preprocesamiento
numerical_features = ['Duration_hrs', 'Length_km']
categorical_features = ['Peak_Time', 'Commune', 'Street']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(sparse_output=True, handle_unknown='ignore'), categorical_features)
    ],
    n_jobs=-1,
    remainder='drop'
)

# === 2. DEFINICIÓN DE MODELOS Y HIPERPARÁMETROS (Slide 10) ===
models = {
    "Regresión Lineal": Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression(n_jobs=-1))]),
    "Árbol de Decisión": Pipeline(steps=[('preprocessor', preprocessor), ('regressor', DecisionTreeRegressor(max_depth=8, min_samples_split=50, random_state=42))]),
    "K-NN": Pipeline(steps=[('preprocessor', preprocessor), ('regressor', KNeighborsRegressor(n_neighbors=5, algorithm='kd_tree', n_jobs=-1))]),
    "Red Neuronal (MLP)": Pipeline(steps=[('preprocessor', preprocessor), ('regressor', MLPRegressor(hidden_layer_sizes=(50,), max_iter=200, early_stopping=True, random_state=42))]),
    "SVR (Lineal)": Pipeline(steps=[('preprocessor', preprocessor), ('regressor', SVR(kernel='linear', C=1.0, tol=1e-3, max_iter=1000))]),
}

# === 3. VALIDACIÓN CRUZADA Y MEDICIÓN DE TIEMPOS (Slide 6 & 11) ===
results = []
cv_strategy = KFold(n_splits=3, shuffle=True, random_state=42)

for model_name, pipeline in models.items():
    print(f"Entrenando y evaluando: {model_name}...")
    start_time = time.time()
    
    # R2 Score (Métrica de performance)
    r2_scores = cross_val_score(pipeline, X, y, cv=cv_strategy, scoring='r2', n_jobs=-1)
    
    # RMSE (Métrica de error - se calcula a partir de MSE negativo)
    mse_scores = cross_val_score(pipeline, X, y, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    rmse_scores = np.sqrt(-mse_scores)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    results.append({
        "Modelo": model_name,
        "R2 (Promedio)": np.mean(r2_scores),
        "RMSE (Promedio)": np.mean(rmse_scores),
        "Tiempo (seg)": total_time
    })

# Guardar Resultados Finales (Slide 6 y 11)
results_df = pd.DataFrame(results).sort_values(by="R2 (Promedio)", ascending=False).reset_index(drop=True)
results_df.to_csv(os.path.join(OUTPUT_DIR, 'tabla_resumen_metricas_tiempos.csv'), index=False)
print(f"\nTabla de métricas y tiempos guardada en {OUTPUT_DIR}/tabla_resumen_metricas_tiempos.csv")

# === 4. EXTRACCIÓN Y GUARDADO DE COEFICIENTES (Slide 7) ===
lr_pipeline = models["Regresión Lineal"]
lr_pipeline.fit(X, y)

feature_names_out = (
    numerical_features +
    list(lr_pipeline['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features))
)

coefficients = lr_pipeline['regressor'].coef_
intercept = lr_pipeline['regressor'].intercept_

# Crear DataFrame y guardar (Slide 7)
coef_df = pd.DataFrame({
    'Variable': feature_names_out,
    'Coeficiente': coefficients
}).sort_values(by='Coeficiente', ascending=False)

intercept_df = pd.DataFrame({
    'Variable': ['INTERCEPCIÓN'],
    'Coeficiente': [intercept]
})

coef_df_top = pd.concat([
    coef_df[coef_df['Coeficiente'].abs() > 0.5].head(10),
    intercept_df
], ignore_index=True)
coef_df_top.to_csv(os.path.join(OUTPUT_DIR, 'regresion_lineal_coeficientes_slide7.csv'), index=False)
print(f"Tabla de coeficientes guardada en {OUTPUT_DIR}/regresion_lineal_coeficientes_slide7.csv")


# === 5. GENERACIÓN DE FIGURAS ===
# --- 5.1 Gráfico Comparativo de Desempeño (Slide 10) ---
plt.figure(figsize=(10, 6))
bar_width = 0.35
index = np.arange(len(results_df['Modelo']))

plt.bar(index, results_df['R2 (Promedio)'], bar_width, label='$R^2$ (Promedio)', color='skyblue')
plt.bar(index + bar_width, -results_df['RMSE (Promedio)'], bar_width, label='-RMSE (Inverso)', color='salmon')

plt.xlabel('Algoritmo')
plt.ylabel('Métrica')
plt.title('Comparativa de Desempeño de Modelos de Regresión (Validación Cruzada)')
plt.xticks(index + bar_width / 2, results_df['Modelo'], rotation=45, ha='right')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'grafico_comparativo_r2_rmse.png'))
plt.close()
print(f"Gráfico comparativo guardado en {OUTPUT_DIR}/grafico_comparativo_r2_rmse.png")

# --- 5.2 Gráfico del Mejor Modelo (Árbol de Decisión - Slide 8) ---
best_model_name = results_df.iloc[0]['Modelo']
if best_model_name == "Árbol de Decisión":
    dt_pipeline = models[best_model_name]
    dt_pipeline.fit(X, y)
    
    # Extracción de importancia de características para la visualización
    feature_importances = dt_pipeline['regressor'].feature_importances_
    
    # Preparar nombres de características después del encoding para Decision Tree
    feature_names = (
        numerical_features +
        list(dt_pipeline['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features))
    )
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importances
    }).sort_values(by='Importance', ascending=False).head(10)
    
    plt.figure(figsize=(10, 6))
    plt.barh(importance_df['Feature'], importance_df['Importance'], color='green')
    plt.xlabel('Importancia de la Característica')
    plt.title(f'Importancia de Características del Mejor Modelo ({best_model_name})')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'grafico_importancia_arbol.png'))
    plt.close()
    print(f"Gráfico de importancia del Árbol de Decisión guardado en {OUTPUT_DIR}/grafico_importancia_arbol.png")

# --- 5.3 Gráfico Adicional (Predicciones vs. Reales - Slide 12/13) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
best_pipeline = models[best_model_name]
best_pipeline.fit(X_train, y_train)
y_pred = best_pipeline.predict(X_test)

plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Velocidad Real (km/h)')
plt.ylabel('Velocidad Predicha (km/h)')
plt.title(f'Velocidad Predicha vs. Real ({best_model_name})')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'grafico_predicciones_vs_real.png'))
plt.close()
print(f"Gráfico de predicciones vs. real guardado en {OUTPUT_DIR}/grafico_predicciones_vs_real.png")