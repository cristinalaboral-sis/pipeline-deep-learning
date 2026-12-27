# define la arquitectura de la red neuronal.
import torch
import torch.nn as nn

# Definir el clasificador
class IrisClassifier(nn.Module): #crea la clase del modelo

    def __init__(self): # define las capas
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(4, 16), # recibe las cuatro características de Iris y las transforma en 16 neuronas.
            nn.ReLU(), # aplica una activación no linea
            nn.Linear(16, 3) # genera 3 resultados
        )

    def forward(self, x): # indica cómo circulan los datos
        return self.layers(x)
