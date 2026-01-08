# Worm RL — Q-learning Tabular (README_QTABLES)

## Descripción general

Este proyecto implementa un **agente de Reinforcement Learning (RL)** que controla un gusano en un entorno 2D discreto (grid), cuyo objetivo es **sobrevivir**, **evitar paredes**, y **encontrar comida** de forma eficiente.  
El enfoque utilizado es **Q-learning tabular**, llevado deliberadamente hasta su **límite práctico**, para entender sus capacidades reales y sus restricciones antes de migrar a redes neuronales (DQN).

El proyecto no es un tutorial simple: es una **exploración controlada de escalabilidad**, diseño de estado y reward shaping en RL clásico.

---

## Objetivo del experimento

1. Construir un agente RL funcional desde cero.
2. Diseñar un **estado informativo pero compacto**.
3. Evaluar hasta qué tamaño de mundo (10×10 → 50×50) el Q-learning tabular sigue siendo viable.
4. Identificar el **límite estructural** del enfoque tabular.
5. Preparar la base para una futura transición a **DQN**.

---

## Arquitectura del proyecto

.
├── agent/
│ └── q_agent.py # Agente Q-learning tabular
├── env/
│ ├── world.py # Dinámica del entorno (gusano, comida, energía)
│ └── renderer.py # Visualización con matplotlib
├── training/
│ ├── train.py # Loop de entrenamiento
│ └── metrics.py # Métricas y EMA
├── evaluation/
│ └── evaluate.py # Evaluación visual (sin exploración)
├── utils/
│ ├── constants.py # Acciones y parámetros globales
│ └── persistence.py # Guardado / carga de Q-table
├── main.py # Orquestador (training / evaluation)


Cada módulo tiene **una sola responsabilidad clara**, lo que permitió escalar el experimento sin reescribir el código.

---

## El entorno (WormWorld)

### Mundo
- Grid 2D de tamaño variable: `10×10`, `20×20`, `30×30`, `50×50`.
- Bordes del mundo actúan como paredes.
- La comida aparece en posiciones aleatorias válidas.

### Dinámica
En cada paso:
- El gusano ejecuta una acción (`up`, `down`, `left`, `right`, `stay`).
- Consume energía.
- Puede chocar contra paredes.
- Puede comer comida y recuperar energía.
- El episodio termina si la energía llega a cero.

---

## Energía (Supervivencia)

La energía fue introducida para forzar **comportamiento de supervivencia**, no solo movimiento.

- `max_energy = k * (width + height)`
- Cada paso consume energía (`energy_step_cost`)
- Comer recupera energía (`energy_food_gain`)
- Morir por energía:
  - `done = True`
  - Penalización terminal fuerte

Esto evita políticas triviales (deambular infinitamente).

---

## Diseño del estado (clave del proyecto)

El estado final utilizado por el agente es:

(
dx_norm, dy_norm, # Dirección relativa a la comida (normalizado)
energy_norm, # Energía restante [0,1]
obst_up, obst_down, # Paredes inmediatas
obst_left, obst_right,
delta_dist, # Mejora o empeora respecto al paso anterior
last_action # Acción previa (memoria mínima)
)


### Decisiones importantes:
- **No se usa posición absoluta** → permite escalar el tamaño del mundo.
- **Delta de distancia** introduce noción de progreso.
- **Última acción** aporta memoria mínima (rompe ciclos).
- **Percepción local de paredes** permite navegación reactiva.

Este diseño fue el factor decisivo para que el agente funcionara en mundos grandes.

---

## Q-learning tabular

Se utiliza Q-learning clásico:

Q(s, a) ← Q(s, a) + α [ r + γ max Q(s', ·) − Q(s, a) ]


### Características:
- Q-table implementada como:

Q[(estado_discretizado)][accion] → valor


- Estados continuos → discretizados con `BIN` (ej. 11, 21, 31).
- Política ε-greedy:
- Exploración al inicio
- Explotación progresiva

---

## Discretización (bins)

- `dx_norm`, `dy_norm` se discretizan en `BIN` valores simétricos.
- `energy_norm` se discretiza en pocos bins.
- Obstáculos y flags son binarios.

### Observación clave:
- A mayor BIN → mayor resolución **pero** explosión del espacio de estados.
- El proyecto mostró empíricamente que:
- BIN bajo aprende rápido pero es tosco.
- BIN alto necesita muchos episodios.
- El diseño del estado importa más que el BIN.

---

## Entrenamiento

- Episodios largos (`MAX_STEPS` alto).
- Decaimiento progresivo de epsilon.
- Métricas registradas:
- Reward total
- Steps
- Comidas

Se usa **EMA (Exponential Moving Average)** para analizar tendencias reales.

---

## Evaluación visual

- Modo sin exploración (`epsilon = 0`).
- Visualización en tiempo real:
- Posición del gusano
- Posición de la comida
- Barra de energía
- Permite detectar:
- Zig-zag
- Bloqueos
- Comportamientos subóptimos

---

## Persistencia de Q-table

- La Q-table se guarda automáticamente al finalizar entrenamiento.
- Si existe:
- El entrenamiento continúa desde la tabla previa.
- O se usa solo para evaluación.

Esto permitió entrenamientos largos acumulativos (20k + 20k episodios).

---

## Resultados alcanzados

### 10×10
- Convergencia rápida.
- Políticas casi óptimas.
- Rewards altos y estables.

### 20×20 / 30×30
- Aprendizaje posible.
- Mayor varianza.
- Necesita más episodios.

### 50×50
- Aprendizaje demostrado.
- Rewards positivos tras decenas de miles de episodios.
- Supervivencia prolongada.
- Búsqueda de comida sistemática.

Esto confirma que el enfoque **funciona**, pero también evidencia sus límites.

---

## Límite alcanzado (conclusión clave)

El sistema llegó a su **límite natural** por razones estructurales:

- La Q-table no generaliza.
- Estados similares no comparten conocimiento.
- Escalar requiere demasiados episodios.
- La memoria crece rápidamente.

Esto **no es un bug**, es una limitación conocida del enfoque tabular.

---

## Estado actual del proyecto

✔ Arquitectura sólida  
✔ Entorno bien definido  
✔ Estado informativo y compacto  
✔ Reward shaping estable  
✔ Q-learning tabular llevado a su límite práctico  

El proyecto queda **cerrado correctamente** en su versión tabular y está **listo para evolucionar a DQN**, reutilizando casi todo el código existente.

---

## Próximo paso natural (fuera de este README)

Migrar el agente a **Deep Q-Network (DQN)**:
- Reemplazar la Q-table por una red neuronal.
- Mantener el mismo entorno, estado y rewards.
- Obtener generalización y mejor escalabilidad.

Este README documenta **la versión Q-learning tabular**, su funcionamiento y sus conclusiones.

---
