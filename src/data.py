
# Proyecto Deep Learning - Clasificador Iris
# Capa de datos: carga y presentación de Iris (X, y)

from sklearn.datasets import load_iris


def load_data():
    # Cargar el conjunto de datos Iris
    iris = load_iris()

    # Separar características y etiquetas
    X = iris.data
    y = iris.target

    return X, y, iris.target_names


def main():
    # Cargar los datos
    X, y, target_names = load_data()

    # Mostrar información del conjunto de datos
    print("Dataset Iris cargado correctamente")
    print("-----------------------------------")
    print(f"Cantidad de registros: {X.shape[0]}")
    print(f"Cantidad de características: {X.shape[1]}")
    print(f"Clases disponibles: {target_names}")
    print(f"Primeros 5 registros:\n{X[:5]}")
    print(f"Primeras 5 etiquetas: {y[:5]}")


if __name__ == "__main__":
    main()

