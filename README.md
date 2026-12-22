# Policías y ladrones multi-robot

Práctica II de Robótica Inteligente. Dos equipos de robots juegan al pilla-pilla en Gazebo: los policías
persiguen y los ladrones huyen. Está hecho con ROS 2 Jazzy, Gazebo Harmonic, TurtleBot 4 y Nav2, y tiene dos formas de decidir:

- **Rama A:** los robots saben dónde está todo el mundo y deciden con Q-learning.
- **Rama B:** los robots no saben dónde está el rival y lo buscan con cámara, LiDAR y un filtro de creencia.

## Qué hay en cada carpeta

- `ros2_ws/`: el código ROS 2 (nodos, mapas, mundos, configuración y lanzadores). La parte sin ROS está en `ros2_ws/src/escondite_ri/escondite_ri/comun/`.
- `training/`: el entrenamiento de Q-learning (sin ROS), los notebooks, los resultados (`metrics/`) y el modelo (`weights/qlearning.pkl`).
- `memoria/`: la memoria, con el `.tex`, las figuras y el PDF.
- `docker/`: la imagen para ejecutarlo todo.
- `demo.sh`: menú para lanzar una partida.

## Preparar el entorno

Todo se ejecuta en Docker. Desde la raíz del repositorio:

```bash
./docker/build.sh
```

```bash
./docker/run.sh
```

`build.sh` se ejecuta una sola vez y crea la imagen. `run.sh` abre una terminal dentro del contenedor, y `ros2_ws/` aparece allí como `~/ros2_ws`.

## Demo

Fuera del contenedor, desde la raíz:

```bash
./demo.sh
```

Muestra un menú para elegir el modo, el mapa, los equipos (de 1v1 a 5v5), el cerebro de cada equipo y algunos
ajustes más. Con `p` empieza la partida y con Ctrl+C vuelves al menú. La primera vez prepara todo
(imagen, modelo y compilación), así que tarda un poco más.

- **Modo rápido:** robots sencillos y sin Nav2. Arranca en unos 10 s y juega rondas sin parar. Admite hasta 5v5.
- **Modo completo:** TurtleBot 4 con Nav2. Solo 1v1, y tarda unos 2 minutos en empezar.

Cerebros: `random`, `greedy`, `voronoi`, `qlearning` (el modelo general) y `perception`. Este último necesita
la cámara, así que solo va en el modo completo.

El menú también se puede saltar con variables y `--play`:

```bash
WORLD=arena_16x16_cajas TEAMS=5v3 THIEF=voronoi SPEED=1.5 ./demo.sh --play
```

```bash
MODE=full POLICE=perception THIEF=perception ROUND_TIME=120 ./demo.sh --play
```

Para parar todo a mano, dentro del contenedor:

```bash
~/ros2_ws/stop.sh
```

## Lanzar sin la demo

Dentro del contenedor, con el workspace compilado:

```bash
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

Modo rápido:

```bash
ros2 launch escondite_ri fast.launch.py
```

Modo completo (todo en un comando):

```bash
ros2 launch escondite_ri match.launch.py config:=$HOME/ros2_ws/src/escondite_ri/config/match_rl.yaml
```

Si el ordenador va justo, añade `gui:=false light:=true` al modo completo (sin ventana y sin cámara ni sensores extra).

## Lotes de partidas y gráficas

Dentro del contenedor, desde `~/ros2_ws` y con el workspace cargado:

```bash
./scripts/run_batch.sh fast 20 arena_9x9_cajas match_rl_2v2.yaml
```

```bash
./scripts/run_batch.sh tb4 3 arena_9x9_cajas match_rl.yaml
```

```bash
python3 scripts/generate_plots.py
```

Cada partida se guarda en `ros2_ws/resultados/` y las tablas y figuras salen en `resultados/report/`.

## Entrenar y analizar

El entrenamiento se hace fuera de Docker, con un entorno de Python en la raíz:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
cd training && ../.venv/bin/jupyter notebook
```

- `train.ipynb` entrena y evalúa. Escribe en `metrics/rerun/` y `weights/rerun_*.pkl`, así que no pisa los resultados de la memoria ni `qlearning.pkl`.
- `analyze.ipynb` lee `metrics/` y genera las figuras de la memoria en `memoria/imgs/`.

## Tests

Dentro del contenedor:

```bash
cd ~/ros2_ws/src/escondite_ri && python3 -m pytest -q test
```

## Memoria

Se compila desde `memoria/`:

```bash
cd memoria && latexmk -pdf memoria.tex
```
