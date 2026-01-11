import random

import numpy as np
from utils.constants import ACTIONS, DIST_WEIGHT, GENERATE_OBSTACLES_AT, LOOP_PENALTY, OPPOSITE_ACTIONS

class WormWorld:
    def __init__(self, width:int, height:int, config:dict, difficulty:int = 1, is_training = True):
        """
        config = {
            "hit_wall_penalty": int,
            "tick_penalty": int,
            "eat_reward": int,
            "stay_penalty": int,
            "energy_step_cost":int,
            "max_energy":int,
            "energy_food_gain":int
            # "food_spawn":int
        }
        """
        self.actions = ACTIONS
        self.width = width
        self.height = height
        self.config = config

        self.episode_counter = 0
        
        self.difficulty = max(1, min(5, difficulty))
        self.obstacles = set()

        self.is_training = is_training

        # Loops penality
        self.last_positions = []
        self.loop_window = 6

        self.with_obstacles=False
    
    def _spawn_food(self):
        while True:
            food_x = random.randint(0, self.width - 1)
            food_y = random.randint(0, self.height - 1)

            # no sobre el worm ni sobre obstáculos
            if (food_x, food_y) == (self.worm_x, self.worm_y):
                continue
            if (food_x, food_y) in self.obstacles:
                continue

            self.food_x = food_x
            self.food_y = food_y
            return (food_x, food_y)
    
    def _is_blocked(self, x, y):
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        return (x, y) in self.obstacles


    # return agent perception (dx, dy), normalized
    def _get_state(self):
        dx = self.food_x - self.worm_x
        dy = self.food_y - self.worm_y
        
        dx_norm = dx / (self.width - 1)
        dy_norm = dy / (self.height - 1)
        
        # walls
        obst_up    = 1 if self._is_blocked(self.worm_x, self.worm_y - 1) else 0
        obst_down  = 1 if self._is_blocked(self.worm_x, self.worm_y + 1) else 0
        obst_left  = 1 if self._is_blocked(self.worm_x - 1, self.worm_y) else 0
        obst_right = 1 if self._is_blocked(self.worm_x + 1, self.worm_y) else 0
        
        energy_norm = self.energy / self.config["max_energy"]
        
        # delta distance norm
        current_dist = self._distance_to_food()
        delta_dist = self.prev_dist - current_dist
        max_dist = self.width + self.height
        delta_dist_norm = delta_dist / max_dist
        
        return (
            dx_norm,
            dy_norm,
            delta_dist_norm,
            self.last_action,
            energy_norm,
            obst_up,
            obst_down,
            obst_left,
            obst_right,
        )

    def _distance_to_food(self):
        dx = self.food_x - self.worm_x
        dy = self.food_y - self.worm_y
        return abs(dx) + abs(dy)  # Manhattan (mejor que Euclidiana aquí)
    
    def _generate_obstacles(self):
        self.obstacles.clear()

        density = self.difficulty * 0.1  # 0.1 .. 0.5
        total_cells = self.width * self.height
        obstacle_count = int(total_cells * density)

        while len(self.obstacles) < obstacle_count:
            x = random.randint(0, self.width - 1)
            y = random.randint(0, self.height - 1)

            # no bloquear gusano
            if (x, y) == (self.worm_x, self.worm_y):
                continue

            self.obstacles.add((x, y))

    def _is_with_obstacles(self):
        return self.with_obstacles

    # returns (dx, dy)      
    def reset(self):
        self.last_positions.clear()

        self.worm_x = random.randint(0, self.width - 1)
        self.worm_y = random.randint(0, self.height - 1)
        
        self.energy = self.config["max_energy"]
        
        self.episode_counter += 1
        
        if self.episode_counter % GENERATE_OBSTACLES_AT == 0 or not self.is_training:
            self._generate_obstacles()
            self.with_obstacles=True
        else:
            self.with_obstacles=False
        
        self._spawn_food()

        self.last_action = "stay"
        self.prev_dist = self._distance_to_food()
        
        return self._get_state()

    # returns state=(dx, dy), rewards, eat, done
    def step(self, action:str):
        dist_before = self._distance_to_food()

        action_name = action
        action = self.actions[action]
        self.energy -= self.config["energy_step_cost"]
        
        #rewards
        reward = 0
        # if die
        done = False
        #is eat
        eat = False
        
        new_worm_x = self.worm_x + action[0]
        new_worm_y = self.worm_y + action[1]
        
        # if move and hits the wall
        # if move hits wall or boundary
        if self._is_blocked(new_worm_x, new_worm_y):
            new_worm_x = self.worm_x
            new_worm_y = self.worm_y
            reward -= self.config["hit_wall_penalty"]

        
        # if stay
        if(new_worm_x == self.worm_x and new_worm_y == self.worm_y):
            reward -= self.config["stay_penalty"]
        
        # if eat
        if(new_worm_x == self.food_x and new_worm_y == self.food_y):
            eat = True
            reward += self.config["eat_reward"]
            self._spawn_food()
            
            self.energy = min(
                self.config["max_energy"],
                self.energy + self.config["energy_food_gain"]
            )

        # if not eat
        else:
            reward -= self.config["tick_penalty"]
            
        self.worm_x = new_worm_x
        self.worm_y = new_worm_y

        # Loop penalty
        pos = (self.worm_x, self.worm_y)
        self.last_positions.append(pos)

        if len(self.last_positions) > self.loop_window:
            self.last_positions.pop(0)

        # Penalizar ciclos
        if self.last_positions.count(pos) >= 3:
            reward -= LOOP_PENALTY

        if action_name in OPPOSITE_ACTIONS and self.last_action == OPPOSITE_ACTIONS[action_name]:
            reward -= LOOP_PENALTY/2
        
        # -------------------------
        # DISTANCE AFTER MOVE
        # -------------------------
        dist_after = self._distance_to_food()

        # NO Progress penality

        if not eat and abs(dist_before - dist_after) < 0.01:
            reward -= LOOP_PENALTY / 3


        # -------------------------
        # SHAPING (CRÍTICO)
        # -------------------------
        # reward += np.clip(dist_before - dist_after, -1, 1) * 0.05
        # En lugar de clip simple:
        # SHAPING (CRÍTICO)
        if not eat:  # Solo dar shaping si no comió
            dist_reward = (dist_before - dist_after) * DIST_WEIGHT  # Más peso
            reward += dist_reward

        if self.energy <= 0:
            reward -= self.config["max_energy"]
            done = True

        self.last_action = action_name
        self.prev_dist = dist_after

        # reward = reward / (self.width + self.height) # TEST
        
        return (self._get_state(), reward, eat, done)