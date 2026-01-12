LOGS_PER=25
DEFAULT_EPISODES=1000 # Onlye default if --episodes is not assigned on run.sh 
MAX_STEPS=10000

ACTIONS = {
    "up":(0,-1),
    "down":(0,1),
    "left":(-1,0),
    "right":(1,0),
    "stay":(0,0)
}
OPPOSITE_ACTIONS = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left"
}
BIN = 31 # -5...5 or [-5, 5] domain, default 11

# --------------
# DQN
# --------------

LEARN_EVERY=16 # 4 by default

GENERATE_OBSTACLES_AT=50

DIST_WEIGHT=0.05

LOOP_PENALTY=0.2