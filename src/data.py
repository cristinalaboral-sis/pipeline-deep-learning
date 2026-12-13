# Proyecto Deep Learning - Clasificador Iris
from sklearn.datasets import load_iris

# Cargar el conjunto de datos Iris
iris = load_iris()

# Separar características y etiquetas
X = iris.data
y = iris.target

# Mostrar información del conjunto de datos
print("Dataset Iris cargado correctamente")
print("-----------------------------------")
print(f"Cantidad de registros: {X.shape[0]}")
print(f"Cantidad de características: {X.shape[1]}")
print(f"Clases disponibles: {iris.target_names}")
print(f"Primeros 5 registros:\n{X[:5]}")
print(f"Primeras 5 etiquetas: {y[:5]}")
