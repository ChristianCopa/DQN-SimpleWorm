# DQN-Worm

Proyecto de **Reinforcement Learning** que implementa y compara **Q-Learning tabular** y **Deep Q-Network (DQN)** en un entorno 2D tipo *GridWorld*, donde un agente (worm) aprende a **sobrevivir, evitar obstáculos y maximizar comida** bajo restricciones de energía.

---

## Objetivo del proyecto

- Implementar un entorno RL controlado y reproducible.
- Comparar Q-Learning clásico vs DQN.
- Analizar estabilidad, exploración, reward shaping y escalabilidad.
- Proveer visualización en tiempo real y métricas de entrenamiento.

## Estructura del proyecto

```

.
├── agent/          # Agentes Q-learning y DQN
├── assets/         # Sprites y sonidos
├── env/            # Entorno (WormWorld) y renderer
├── evaluation/     # Evaluación visual y presentación comparativa
├── models/         # Modelos entrenados y gráficas
├── training/       # Lógica de entrenamiento y métricas
├── utils/          # Constantes, argumentos y persistencia
├── config.py
├── main_q.py       # Entrada Q-Learning
└── main_dqn.py     # Entrada DQN

````

---

## Requisitos

- Python **3.10 recomendado** (3.11+ puede fallar con dependencias de audio o CUDA)
- Sistema operativo:
  - Windows (PowerShell / CMD)
  - Linux / WSL (bash)

Dependencias principales:
- numpy
- matplotlib
- torch
- pygame

---

## Instalación (Windows)

### 1. Crear entorno virtual

```powershell
python -m venv .venv
````

### 2. Activar entorno virtual

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar dependencias

```powershell
pip install -r requirements.txt
```

---

## Instalación (Linux / WSL)

### 1. Crear entorno virtual

```bash
python3 -m venv .venv
```

### 2. Activar entorno virtual

```bash
source .venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

## Ejecución rápida (bash)

Si usas un script `run.sh`:

```bash
chmod +x run.sh
./run.sh
```

---

## Ejecución manual (DQN)

### Entrenamiento DQN

```bash
python main_dqn.py --episodes 10000
```

* episodes > 500 activa **modo entrenamiento**
* Guarda el modelo en `models/dqn/dqn_worm.pt`
* Genera gráficas en `models/dqn/graphs/`

### Entrenamiento desde cero (borrar checkpoint)

```bash
python main_dqn.py --episodes 10000 --clean
```

---

### Evaluación visual (DQN)

```bash
python main_dqn.py --episodes 10
```

* episodes <= 500 activa **modo evaluación**
* Carga múltiples modelos entrenados
* Muestra comparación visual en tiempo real

Modelos usados por defecto (presentación):

* dqn_worm_2k.pt
* dqn_worm_10k.pt
* dqn_worm_30k.pt


Modelo usados por defecto (simple):

* dqn_worm.pt

Se activa removiendo los comentarios en bloque de:

```python
evaluate_visual(
    env=env,
    agent=agent,
    episodes=1,
    max_steps=MAX_STEPS*10000, 
    tick_time=0.005
)
```
En la linea 154 de main_dqn.py

---

## Ejecución Q-Learning (baseline)

```bash
python main_q.py
```

* Usa tabla Q discreta
* Guarda estado en `models/q/qtable.pkl`
* Recomendado solo para mundos pequeños

---

## Parámetros importantes

### main_dqn.py

* --episodes

  * Número de episodios
  * > 500 = entrenamiento
  * <=500 = evaluación

* --clean

  * Borra el modelo DQN antes de entrenar

---

### Constantes globales (utils/constants.py)

* MAX_STEPS: pasos máximos por episodio
* LEARN_EVERY: frecuencia de backpropagation
* GENERATE_OBSTACLES_AT: cada cuántos episodios cambian obstáculos
* DIST_WEIGHT: peso del reward shaping por distancia
* LOOP_PENALTY: penalización por ciclos
* BIN: discretización usada por Q-Learning

---

## Detalles del entorno (WormWorld)

* Estado continuo normalizado:

  * Distancia relativa a la comida
  * Cambio de distancia (shaping)
  * Energía normalizada
  * Obstáculos inmediatos
  * Última acción (one-hot en DQN)

* Reward shaping:

  * Incentiva acercarse a la comida
  * Penaliza ciclos, choques y estancamiento
  * Energía como restricción dura

---

## Visualización

* training/live_metrics.py

  * Métricas en vivo durante entrenamiento
* `evaluation/presentation.py`

  * Comparación visual entre agentes DQN
  * Soporte de audio (pygame)
  * Backend recomendado: `QtAgg`

---

## Persistencia

* Q-Learning:

  * models/q/qtable.pkl
* DQN:

  *models/dqn/dqn_worm.pt
* Gráficas:

  * models/dqn/graphs/*.png

---

## Notas importantes

* DQN **no usa GPU** por defecto (CPU-only).
* El backend gráfico recomendado es **QtAgg**.
* Evitar mezclar PowerShell y bash para activar entornos virtuales.
* En WSL, los sonidos dependen de PulseAudio / WSLg.

---

## Estado del proyecto

* DQN funcional y estable
* Comparación visual implementada
* Reward shaping ajustado empíricamente
* Proyecto apto para:

  * experimentación RL
  * base para PPO / A2C / multi-agent

---