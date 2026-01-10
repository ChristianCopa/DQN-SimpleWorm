LOGS_PER=50

ACTIONS = {
    "up":(0,-1),
    "down":(0,1),
    "left":(-1,0),
    "right":(1,0),
    "stay":(0,0)
}
BIN = 31 # -5...5 or [-5, 5] domain, default 11

# --------------
# DQN
# --------------

LEARN_EVERY=8 # 4 by default

