import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from data import load_data
from model import IrisClassifier

# Función de evaluación del modelo
def evaluate(model, X_val, y_val, criterion):

    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = criterion(val_outputs, y_val)

        val_predictions = val_outputs.argmax(dim=1)
        val_accuracy = (val_predictions == y_val).float().mean()

    return val_loss.item(), val_accuracy.item()

def main():

    # Fijar semilla para reproducibilidad
    torch.manual_seed(42)

    # Detectar dispositivo disponible
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    # Cargar el dataset
    X, y, target_names = load_data()

    # Separar datos de entrenamiento y validación
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Convertir los datos a tensores de PyTorch
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_val = torch.tensor(X_val, dtype=torch.float32).to(device)

    y_train = torch.tensor(y_train, dtype=torch.long).to(device)
    y_val = torch.tensor(y_val, dtype=torch.long).to(device)

    print("\nPreparación de datos")
    print("--------------------")
    print(f"Registros de entrenamiento: {len(X_train)}")
    print(f"Registros de validación: {len(X_val)}")

    # Crear el modelo y enviarlo al dispositivo
    model = IrisClassifier().to(device)

    # Definir la función de pérdida
    criterion = nn.CrossEntropyLoss()

    # Definir el optimizador Adam
    learning_rate = 0.001
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Definir la cantidad de épocas
    epochs = 100

    # Listas para registrar las métricas
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    # Definir la carpeta donde se guardarán los gráficos
    project_dir = Path(__file__).resolve().parent.parent
    images_dir = project_dir / "imagen"
    images_dir.mkdir(exist_ok=True)

    # Ciclo de entrenamiento
    for epoch in range(epochs):

        # Activar el modo entrenamiento
        model.train()

        # Limpiar gradientes anteriores
        optimizer.zero_grad()

        # Obtener predicciones del modelo
        outputs = model(X_train)

        # Calcular la pérdida
        loss = criterion(outputs, y_train)

        # Calcular gradientes
        loss.backward()

        # Actualizar los parámetros del modelo
        optimizer.step()

        # Calcular Accuracy de entrenamiento
        predictions = outputs.argmax(dim=1)
        accuracy = (predictions == y_train).float().mean()

        # Registrar métricas de entrenamiento
        train_losses.append(loss.item())
        train_accuracies.append(accuracy.item())

        # Evaluar el modelo con los datos de validación
        val_loss, val_accuracy = evaluate(
            model, X_val, y_val, criterion
        )

        # Registrar métricas de validación
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        # Volver al modo entrenamiento
        model.train()

        # Mostrar resultados cada 10 épocas
        if (epoch + 1) % 10 == 0:
            print(
                f"Época [{epoch + 1}/{epochs}] "
                f"- Train Loss: {loss.item():.4f} "
                f"- Train Accuracy: {accuracy.item():.4f} "
                f"- Val Loss: {val_loss:.4f} "
                f"- Val Accuracy: {val_accuracy:.4f}"
            )

    # Comprobar métricas registradas
    print("\nRegistro de métricas")
    print("--------------------")
    print(f"Épocas registradas: {len(train_losses)}")
    print(f"Último Train Loss: {train_losses[-1]:.4f}")
    print(f"Último Val Loss: {val_losses[-1]:.4f}")
    print(f"Último Train Accuracy: {train_accuracies[-1]:.4f}")
    print(f"Último Val Accuracy: {val_accuracies[-1]:.4f}")

    print("\nModelo y optimizador configurados")
    print("---------------------------------")
    print(model)
    print(f"Learning rate: {learning_rate}")
    print("Función de pérdida: CrossEntropyLoss")
    print("Optimizador: Adam")

    # Gráfico de pérdida (Loss)
    plt.figure(figsize=(10, 5))

    plt.plot(range(1, epochs + 1), train_losses, label="Train Loss")
    plt.plot(range(1, epochs + 1), val_losses, label="Validation Loss")

    plt.title("Evolución de la pérdida durante el entrenamiento")
    plt.xlabel("Épocas")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(images_dir / "loss_curve.png", dpi=300, bbox_inches="tight")

    plt.show()
    # Gráfico de Accuracy
    plt.figure(figsize=(10, 5))

    plt.plot(range(1, epochs + 1), train_accuracies, label="Train Accuracy")
    plt.plot(range(1, epochs + 1), val_accuracies, label="Validation Accuracy")

    plt.title("Evolución de Accuracy durante el entrenamiento")
    plt.xlabel("Épocas")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(images_dir / "accuracy_curve.png", dpi=300, bbox_inches="tight")

    plt.show()

if __name__ == "__main__":
    main()

