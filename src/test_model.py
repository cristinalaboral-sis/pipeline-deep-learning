import torch
from model import IrisClassifier


def main():
    # Crear el modelo
    model = IrisClassifier()

    # Crear un dato de prueba
    x = torch.randn(1, 4)

    # Ejecutar el modelo
    output = model(x)

    print("Modelo creado correctamente")
    print("Entrada:", x.shape) # Recibe un registro con 4 características
    print("Salida:", output.shape) # Genera 3 valores, uno por cada clase
    print("Valores obtenidos:", output)


if __name__ == "__main__":
    main()