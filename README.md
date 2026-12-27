# Pipeline de entrenamiento, validación y clasificador base

**Curso:** Deep Learning – Coderhouse  
**Proyecto:** Pre-entrega – Unidad 5  
**Lenguaje:** Python

## 1. Descripción del proyecto

Este proyecto desarrolla un pipeline de entrenamiento y validación de una red neuronal utilizando PyTorch y el conjunto de datos Iris.

El objetivo es implementar un clasificador base capaz de reconocer tres especies de flores a partir de cuatro características numéricas: longitud y ancho del sépalo, y longitud y ancho del pétalo.

El trabajo contempla la carga y preparación de datos, la definición de una arquitectura neuronal, el entrenamiento del modelo, la validación con datos separados y el seguimiento de métricas mediante gráficos.

## 2. Objetivos

- Cargar y explorar el conjunto de datos Iris.
- Preparar los datos para su utilización en PyTorch.
- Separar los registros en conjuntos de entrenamiento y validación.
- Construir una red neuronal utilizando PyTorch.
- Implementar un ciclo de entrenamiento con cálculo de pérdida y actualización de parámetros.
- Evaluar el desempeño del modelo mediante métricas de pérdida y Accuracy.
- Visualizar la evolución del entrenamiento y la validación.

## 3. Dataset utilizado

Se utilizó el conjunto de datos **Iris**, disponible mediante `scikit-learn`.

Características principales:

| Característica | Descripción |
|---|---|
| Registros | 150 |
| Variables de entrada | 4 |
| Clases | 3 |
| Entrenamiento | 120 registros |
| Validación | 30 registros |

Las tres clases que se buscan clasificar son:

- Setosa
- Versicolor
- Virginica

El dataset no requiere una limpieza compleja, por lo que el trabajo se concentra en su preparación y validación para el entrenamiento.

Fuente: [UCI Machine Learning Repository – Iris](https://archive.ics.uci.edu/dataset/53/iris).

## 4. Desarrollo del pipeline

El proyecto se organiza en las siguientes etapas:

### 4.1 Carga de datos

Se utiliza `load_iris()` de Scikit-learn para obtener las características, etiquetas y nombres de las clases.

Archivo: `src/data.py`

### 4.2 Preparación y validación de datos

Se separan las características (X) de las etiquetas (y). Posteriormente, se divide el conjunto en entrenamiento y validación mediante `train_test_split`, utilizando una proporción de 80 % y 20 %, respectivamente.

También se convierten los datos a tensores de PyTorch para utilizarlos en la red neuronal.

### 4.3 Definición del modelo

Se implementa una red neuronal sencilla mediante `nn.Sequential`, compuesta por:

| Capa | Configuración |
|---|---|
| Entrada | 4 características |
| Capa oculta | 16 neuronas |
| Activación | ReLU |
| Salida | 3 neuronas |

Archivo: `src/model.py`

### 4.4 Testeo del modelo

Se realiza una prueba independiente para verificar que la arquitectura pueda recibir una entrada de cuatro características y generar tres valores de salida, correspondientes a las clases del problema.

Archivo: `src/test_model.py`

### 4.5 Entrenamiento y validación

Se implementa un ciclo de entrenamiento de 100 épocas.

Durante el entrenamiento se utilizan:

- Función de pérdida: `CrossEntropyLoss`.
- Optimizador: `Adam`.
- Learning rate: `0.001`.
- Semilla aleatoria: `42`.

En cada época se realiza la propagación hacia adelante, el cálculo de la pérdida, la retropropagación y la actualización de los parámetros.

La evaluación se realiza mediante una función independiente llamada `evaluate()`, que utiliza `model.eval()` y `torch.no_grad()` para evaluar el modelo sin calcular gradientes durante esta etapa.

En cada época se registran las métricas de entrenamiento y validación: Loss y Accuracy. Al finalizar la evaluación, el modelo vuelve al modo entrenamiento.

## 5. Tecnologías y herramientas

| Tecnología | Utilización |
|---|---|
| Python | Lenguaje de programación |
| PyTorch | Construcción y entrenamiento de la red neuronal |
| torch.nn | Definición de capas y función de pérdida |
| torch.optim | Optimización mediante Adam |
| Scikit-learn | Carga de Iris y división de datos |
| Matplotlib | Visualización de métricas |
| VS Code | Entorno de desarrollo |
| Git y GitHub | Control de versiones |

## 6. Estructura del repositorio

```text
pipeline-deep-learning/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│
├── imagen/
│   ├── accuracy_curve.png
│   └── loss_curve.png
│
└── src/
    ├── data.py
    ├── model.py
    ├── test_model.py
    └── train.py
```

## 7. Instalación y ejecución

### 7.1 Clonar el repositorio

```bash
git clone https://github.com/cristinalaboral-sis/pipeline-deep-learning.git
cd pipeline-deep-learning
```

### 7.2 Crear un entorno virtual

```bash
python -m venv venv
```

### 7.3 Activar el entorno virtual

En Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 7.4 Instalar dependencias

```bash
pip install -r requirements.txt
```

### 7.5 Ejecutar la carga de datos

Desde la carpeta principal del proyecto:

```bash
python src/data.py
```

### 7.6 Ejecutar la prueba del modelo

```bash
python src/test_model.py
```

### 7.7 Ejecutar el entrenamiento

```bash
python src/train.py
```

El programa realiza el entrenamiento, muestra las métricas registradas y genera los gráficos de pérdida y Accuracy.

## 8. Resultados del entrenamiento

La ejecución del modelo registró los siguientes resultados al finalizar las 100 épocas:

| Métrica | Resultado |
|---|---:|
| Train Loss | 0.7944 |
| Validation Loss | 0.7874 |
| Train Accuracy | 60.83 % |
| Validation Accuracy | 60.00 % |

### 8.1 Configuración utilizada

| Parámetro | Valor |
|---|---|
| Épocas | 100 |
| Learning rate | 0.001 |
| Optimizador | Adam |
| Función de pérdida | CrossEntropyLoss |
| División de datos | 80 % / 20 % |
| Dispositivo | CPU |

### 8.2 Interpretación de la curva de pérdida (Loss)

La pérdida de entrenamiento y validación presenta una tendencia descendente durante las épocas.

Ambas curvas mantienen valores cercanos, lo que indica una evolución similar entre el conjunto de entrenamiento y el de validación.

![Curva de pérdida (Loss)](imagen/loss_curve.png)

### 8.3 Interpretación de Accuracy

El Accuracy mejora progresivamente durante el entrenamiento y alcanza aproximadamente un 60 % tanto en entrenamiento como en validación.

La curva de validación presenta variaciones más marcadas debido a que se calcula sobre un conjunto reducido de 30 registros.

Los resultados muestran que el clasificador base logra aprender patrones del conjunto Iris, aunque su desempeño todavía presenta oportunidades de mejora.

![Curva de Accuracy](imagen/accuracy_curve.png)

## 9. Entorno de ejecución

- Sistema operativo: Windows.
- Entorno de desarrollo: Visual Studio Code.
- Dispositivo de procesamiento: CPU.

### Versiones de las bibliotecas

| Biblioteca | Versión |
|---|---|
| PyTorch | 2.15.0+cpu |
| NumPy | 2.4.6 |
| Scikit-learn | 1.9.1 |
| Matplotlib | 3.9.2 |

## 10. Fuentes y documentación

- [UCI Machine Learning Repository – Iris](https://archive.ics.uci.edu/dataset/53/iris)
- [Documentación oficial de PyTorch](https://pytorch.org/docs/stable/)
- [Documentación de Scikit-learn](https://scikit-learn.org/stable/)
- [Documentación de Matplotlib](https://matplotlib.org/stable/)

## 11. Conclusión

El proyecto permitió implementar un pipeline básico de Deep Learning utilizando PyTorch, integrando las etapas de carga, preparación y validación de datos, definición de una arquitectura neuronal, testeo, entrenamiento y evaluación.

Se logró ejecutar el ciclo completo de entrenamiento y registrar las métricas de pérdida y precisión, acompañadas de sus respectivas visualizaciones.

Los resultados constituyen una primera línea base para comprender el funcionamiento de una red neuronal de clasificación y establecer posibles mejoras en futuras iteraciones.