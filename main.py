import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

datos = pd.read_csv("dataset.csv")

X = datos[["CPU","RAM","Temperatura","Red"]]
y = datos["Fallo"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

modelo = LogisticRegression()
modelo.fit(X_train, y_train)

nuevo_servidor = [[85,80,90,70]]

prediccion = modelo.predict(nuevo_servidor)

print("Predicción:", prediccion[0])