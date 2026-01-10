from utils.constants import ACTIONS, BIN
from collections import defaultdict
import random
from utils.persistence import qtable_factory

"""
JOBS:
- Prepare QTable
- Take actions (e-greedy)
- Update QValues
"""

"""
STATE:
dx_norm, dy_norm ∈ [-1, 1]
delta_dist_norm ∈ [-1, 1]
last_action ∈ {0..4}
energy_norm ∈ [0, 1]
obst_* ∈ {0,1}
"""


class QAgent:
    """
    Q-Table:
    Q[(dx_bin, dy_bin)][action] -> float
    """
    def __init__(self, q, alpha, gamma, epsilon):
        self.actions = list(ACTIONS.keys())
        self.q = q
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.bins = BIN
        
        # Q-table: state -> action -> value        
        self.q = defaultdict(qtable_factory)
        
        # hald range for bins -11 -> [-5, 5]
        self.half_bins = self.bins // 2

    
    """
    We use 5:
    Cuándo cambiar el rango
        Mundo pequeño (≤10×10) → [-3, 3]
        Mundo mediano (20×20) → [-5, 5]
        Mundo grande (>40×40) → [-7, 7] o normalización + NN
    """
    def _discretize_state(self, state):
        (
            dx_norm,
            dy_norm,
            delta_dist_norm,
            last_action,
            energy_norm,
            obst_up,
            obst_down,
            obst_left,
            obst_right
        ) = state
        
        dx_bin = int(round(dx_norm * self.half_bins))
        dy_bin = int(round(dy_norm * self.half_bins))
        
        # clamp to valid range
        dx_bin = max(-self.half_bins, min(self.half_bins, dx_bin))
        dy_bin = max(-self.half_bins, min(self.half_bins, dy_bin))
        
        # delta distance bin (-1, 0, 1)
        if delta_dist_norm > 0.01:
            delta_bin = 1
        elif delta_dist_norm < -0.01:
            delta_bin = -1
        else:
            delta_bin = 0
        
        # energy bins (0..10)
        energy_bin = int(round(energy_norm * 10))
        energy_bin = max(0, min(10, energy_bin))
        
        # last action index
        last_action_idx = self.actions.index(last_action)
        
        return (
            dx_bin,
            dy_bin,
            delta_bin,
            last_action_idx,
            energy_bin,
            obst_up,
            obst_down,
            obst_left,
            obst_right
        )

    
    def choose_action(self, state):
        state_bin = self._discretize_state(state)
        
        # exploration 
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        
        # explotation
        q_state = self.q[state_bin]
        
        # is state neves sens use a random state
        if not q_state:
            return random.choice(self.actions)
        
        max_q = max(q_state.values())
        best_actions = [a for a, v in q_state.items() if v == max_q] # [Actions, ...], saves a, from for with conditional
        return random.choice(best_actions)

        
    def update(self, state, action, reward, next_state):
        state_bin = self._discretize_state(state)
        next_state_bin = self._discretize_state(next_state)
        
        current_q = self.q[state_bin][action]
        
        # best future value
        next_q_values = self.q[next_state_bin]
        if next_q_values:
            best_future_q = max(next_q_values.values())
        else:
            best_future_q = 0.0
            
        # Q-learning target
        target = reward + self.gamma * best_future_q
        
        # update rule
        self.q[state_bin][action] = (
            current_q + self.alpha * (target - current_q)
        )