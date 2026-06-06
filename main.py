import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================
# 1. CARGA DEL DATASET
# =====================================

print("Cargando dataset...")

datos = pd.read_csv("dataset.csv")

print("\nPrimeros registros:")
print(datos.head())

# =====================================
# 2. VARIABLES
# =====================================

X = datos[["CPU", "RAM", "Temperatura", "Red"]]
y = datos["Fallo"]

# =====================================
# 3. DIVISIÓN DE DATOS
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

print("\nDatos de entrenamiento:", len(X_train))
print("Datos de prueba:", len(X_test))

# =====================================
# 4. ENTRENAMIENTO
# =====================================

print("\nEntrenando modelo...")

modelo = LogisticRegression(max_iter=1000)

modelo.fit(X_train, y_train)

print("Modelo entrenado correctamente.")

# =====================================
# 5. EVALUACIÓN
# =====================================

predicciones = modelo.predict(X_test)

accuracy = accuracy_score(y_test, predicciones)

print("\n==============================")
print("RESULTADOS DEL MODELO")
print("==============================")

print(f"Accuracy: {accuracy:.4f}")

print("\nMatriz de Confusión:")
print(confusion_matrix(y_test, predicciones))

print("\nReporte de Clasificación:")
print(classification_report(y_test, predicciones))

# =====================================
# 6. NUEVAS PREDICCIONES
# =====================================

print("\n==============================")
print("PREDICCIÓN DE NUEVO SERVIDOR")
print("==============================")

cpu = float(input("CPU (%): "))
ram = float(input("RAM (%): "))
temp = float(input("Temperatura (°C): "))
red = float(input("Carga de Red (%): "))

nuevo = [[cpu, ram, temp, red]]

prediccion = modelo.predict(nuevo)[0]

probabilidad = modelo.predict_proba(nuevo)[0][1]

print("\nResultado:")

if prediccion == 1:
    print("RIESGO DE FALLO")
else:
    print("SERVIDOR ESTABLE")

print(f"Probabilidad de fallo: {probabilidad*100:.2f}%")
