# Roadmap GI — Worm → Ant Intelligence

Este documento define una progresión técnica para transformar un agente tipo “worm” (single-agent reactivo) en un sistema tipo “hormiga” (multi-agente, con memoria, roles y planificación jerárquica).

---

## GI-1 · Estabilidad y generalización del agente (single-agent avanzado)

**Objetivo técnico**  
Que tu worm deje de “memorizar mapas” y aprenda principios de supervivencia.

### Qué probar

**Domain Randomization**
- Tamaño variable del mapa (30–70)
- Spawn aleatorio de comida
- Spawn aleatorio de muros

**Reward shaping mínimo**
- Penalización por loops
- Reward por visitar estados nuevos (count-based)

**Curriculum learning**
- Mapas simples → mapas complejos

### Qué debes aprender aquí
- Overfitting en RL  
- Estabilidad del replay buffer  
- Por qué un epsilon bajo demasiado pronto destruye la exploración  

**Resultado esperado**  
Un agente que no colapsa cuando cambias el entorno.

---

## GI-2 · Supervivencia ≠ comer (homeostasis)

**Objetivo técnico**  
Separar “comer” de “vivir”.

### Qué añadir
- Energía basal (decae siempre)
- Refugios y áreas seguras
- Estados fisiológicos:
  - hambre  
  - fatiga  
- Acciones inútiles penalizadas

### Ejemplo de reward

* food

- starvation
- idle

* time_alive (suave)


### Lo que estás aprendiendo
- Reward conflict  
- Delayed reward  
- Credit assignment básico  

Esto es obligatorio para hormigas.

---

## GI-3 · Memoria externa (sin NN)

**Objetivo técnico**  
Introducir información persistente fuera del agente.

### Implementación

**Heatmap del mundo**
- visit_count
- decay temporal  

**O feromonas simples**
- difusión  
- evaporación  

⚠ No entrenes esto con NN.

### Qué aprendes
- Por qué la memoria explícita escala mejor que estados enormes  
- Cómo guiar exploración sin romper RL  

---

## GI-4 · Multi-objetivo en single agent (proto-HRL)

**Objetivo técnico**  
Que el agente priorice.

### Qué hacer
Define sub-objetivos:
- explorar  
- buscar comida  
- volver a zona segura  

Cambia rewards dinámicamente según el estado interno.  
No implementes aún HRL formal. Solo cambia pesos.

### Qué aprendes
- Por qué una sola reward fija es insuficiente  
- Emergencia de comportamiento condicionado  

---

## GI-5 · Self-play contra el entorno

**Objetivo técnico**  
Hacer que el entorno sea adversarial.

### Ejemplos
- Comida que se mueve  
- Recursos que se agotan  
- Penalizaciones estocásticas  

### Qué aprendes
- Robustez  
- Non-stationarity (sin otros agentes aún)

---

## GI-6 · Clones del worm (primer multi-agent real)

**Objetivo técnico**  
Introducir MARL sin cambiar arquitectura.

### Cómo
- Múltiples worms  
- Una sola policy compartida  
- Recompensa individual + pequeña global  

Ejemplo:

reward = personal + 0.1 * global_food_collected


### Qué aprendes
- Interferencia entre agentes  
- Cooperación emergente  
- Problemas de crédito  

Este paso es crítico antes de hormigas.

---

## GI-7 · Roles suaves (sin clases fijas)

**Objetivo técnico**  
Evitar hardcoding de roles.

### Cómo
Introduce un vector `role_bias`:
- exploración  
- recolección  

Evoluciona o randomiza al spawn.  
El RL aprende a explotarlo.

### Qué aprendes
- Diferenciación funcional  
- División de trabajo emergente  

---

## GI-8 · Construcción mínima (bloques)

**Objetivo técnico**  
Acciones que persisten en el mundo.

### Ejemplo
- Depositar bloque  
- El bloque afecta navegación  
- No física real  

### Qué aprendes
- Efectos a largo plazo  
- Reward ultra diferido  
- Por qué HRL será necesario  

---

## GI-9 · Transición formal a HRL

**Objetivo técnico**  
Separar decisión estratégica de ejecución.

### Arquitectura
- Policy alta: elige objetivo cada N steps  
- Policy baja: DQN actual  

Aquí tu worm ya es una hormiga.

---

## GI-10 · Evolución (no gradiente)

**Objetivo técnico**  
Optimizar lo que RL no puede.

### Qué evolucionar
- Visión  
- Velocidad  
- Sensibilidad a feromonas  
- Tamaño de red  

### Qué aprendes
- Búsqueda en espacio de comportamientos  
- Robustez poblacional  
