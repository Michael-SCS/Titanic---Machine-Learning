# ===========================
# PROYECTO FINAL - TITANIC
# CRISP-DM: ENTREGABLE 1 + 2 (REGRESION LOGISTICA, ARBOL DECISION, SVM)
# Ejecutar todo de forma secuencial en Google Colab
# ===========================

# 1. LIBRERIAS
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import os

# Crear carpeta de salida
OUTPUT_DIR = "/content/titanic_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. CARGA DEL DATASET
df = sns.load_dataset("titanic")
print("Shape original:", df.shape)
display(df.head())

# 3. DATA UNDERSTANDING (resumen)
print("\n--- TIPOS Y NULOS ---")
print(df.dtypes)
print("\n--- NULOS POR COLUMNA ---")
print(df.isnull().sum())
print("\n--- DESCRIPCIÓN NUMÉRICA ---")
display(df.describe(include='number').T)
print("\n--- DESCRIPCIÓN CATEGÓRICA ---")
display(df.describe(include=['object','category']).T)

# 4. VISUALIZACIONES
plt.figure(figsize=(6,4))
df['survived'].value_counts().plot(kind='bar')
plt.title("Distribución: survived (0=no,1=yes)")
plt.xlabel("survived")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "survived_counts.png"))
plt.show()

plt.figure(figsize=(6,4))
df['age'].hist(bins=30)
plt.title("Histograma de edades")
plt.xlabel("age")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "age_hist.png"))
plt.show()

plt.figure(figsize=(6,4))
pd.crosstab(df['sex'], df['survived']).plot(kind='bar')
plt.title("Supervivencia por sexo")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "surv_by_sex.png"))
plt.show()

# Boxplot fare por pclass
plt.figure(figsize=(6,4))
sns.boxplot(x='pclass', y='fare', data=df)
plt.title("Boxplot fare por pclass")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fare_boxplot_pclass.png"))
plt.show()

# 5. FEATURE ENGINEERING Y LIMPIEZA INICIAL
df2 = df.copy()

# Eliminar columna redundante 'alive'
if 'alive' in df2.columns:
    df2 = df2.drop(columns=['alive'])

# Feature: family_size
df2['family_size'] = df2['sibsp'].fillna(0) + df2['parch'].fillna(0) + 1

# Feature: is_child
df2['is_child'] = (df2['age'] < 16).astype(int)

# Indicar deck_missing
df2['deck_missing'] = df2['deck'].isnull().astype(int)

# Revisar
print("\nColumns after FE:", df2.columns.tolist())

# 6. SEPARAR FEATURES Y TARGET
target = 'survived'
# Seleccionar features candidatos (excluir columnas de texto demasiado largas si existieran)
# Interpretación razonable: usar columnas predictivas comunes
features = ['pclass','sex','age','sibsp','parch','fare','embarked','class','who','adult_male','deck_missing','embark_town','alone','family_size','is_child']
# Filtrar las que existan
features = [f for f in features if f in df2.columns]
print("\nFeatures usadas:", features)

X = df2[features].copy()
y = df2[target].copy()

# 7. PREPROCESAMIENTO: pipelines
numeric_features = ['age','fare','sibsp','parch','family_size']
numeric_features = [f for f in numeric_features if f in X.columns]
categorical_features = [c for c in X.columns if c not in numeric_features and c != 'deck_missing']

# Imputadores y codificadores
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
], remainder='passthrough')

# 8. DIVISION TRAIN/TEST (estratificado)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)

# 9. DECLARAR MODELOS Y PIPELINES
models = {
    'LogisticRegression': Pipeline(steps=[('preprocessor', preprocessor),
                                          ('clf', LogisticRegression(max_iter=1000, random_state=42))]),
    'DecisionTree': Pipeline(steps=[('preprocessor', preprocessor),
                                    ('clf', DecisionTreeClassifier(random_state=42))]),
    'SVM_RBF': Pipeline(steps=[('preprocessor', preprocessor),
                              ('clf', SVC(kernel='rbf', probability=True, random_state=42))])
}

# 10. ENTRENAR Y EVALUAR
results = []
for name, pipeline in models.items():
    print(f"\n=== MODELO: {name} ===")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    print("Accuracy:", round(acc,4))
    print("Precision (class=1):", round(prec,4))
    print("Recall (class=1):", round(rec,4))
    print("F1 (class=1):", round(f1,4))
    print("Confusion Matrix:\n", cm)
    # Cross-val (stratified 5-fold) sobre training para estimar variabilidad
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring='recall')
    print("CV Recall (5-fold) on train:", np.round(cv_scores,4), "mean:", np.round(cv_scores.mean(),4))
    results.append({'model': name, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'conf_mat': cm, 'cv_recall_mean': cv_scores.mean()})
    # Guardar modelo
    joblib.dump(pipeline, os.path.join(OUTPUT_DIR, f"{name}_pipeline.joblib"))

# 11. TABLA COMPARATIVA
results_df = pd.DataFrame([{
    'Model': r['model'],
    'Accuracy': round(r['accuracy'],4),
    'Precision': round(r['precision'],4),
    'Recall': round(r['recall'],4),
    'F1': round(r['f1'],4),
    'CV_Recall_Mean': round(r['cv_recall_mean'],4)
} for r in results])
print("\n--- Resultados comparativos ---")
display(results_df)
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)

# 12. MATRICES DE CONFUSIÓN GUARDADAS (y plots)
for r in results:
    cm = r['conf_mat']
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f"Confusion Matrix: {r['model']}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_{r['model']}.png"))
    plt.show()

# 13. SELECCIÓN DE MODELO (según criterio: Recall clase 1)
best_by_recall = max(results, key=lambda x: x['recall'])
print("\nMejor modelo según Recall (test):", best_by_recall['model'], "Recall:", round(best_by_recall['recall'],4))

# 14. GUARDAR RESULTADOS ADICIONALES
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_summary_table.csv"), index=False)

# 15. RECOMENDACIONES FINALES (print para pegar en Word)
print("\nRECOMENDACIÓN:")
print("- Seleccionar el modelo que maximice Recall para clase 1, si el objetivo es detectar sobrevivientes.")
print("- Si la interpretabilidad es importante, considerar Árbol de Decisión o Regresión Logística.")
print("- Revisar sesgos de género y clase; documentar limitaciones antes de cualquier uso.")

# Mostrar ruta de salida
print("\nArchivos guardados en:", OUTPUT_DIR)
