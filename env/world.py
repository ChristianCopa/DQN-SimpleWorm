import random

import numpy as np
from utils.constants import ACTIONS

class WormWorld:
    def __init__(self, width:int, height:int, config:dict):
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
        # self.foods = []
        
    # returns (dx, dy)    
    def reset(self):
        self.worm_x = random.randint(0, self.width - 1)
        self.worm_y = random.randint(0, self.height - 1)
        
        self.energy = self.config["max_energy"]        
        
        # self.food_count = 0
        
        self._spawn_food()
        
        self.last_action = "stay"
        self.prev_dist = self._distance_to_food()
        
        return self._get_state()
    
    def _spawn_food(self):
        food_x = random.randint(0, self.width - 1)
        food_y = random.randint(0, self.height - 1)
        
        while self.worm_x == food_x and self.worm_y == food_y:
            food_x = random.randint(0, self.width - 1)
            food_y = random.randint(0, self.height - 1)
            
        self.food_x = food_x
        self.food_y = food_y
        
        """# add to self.foods
        # verify if not one foods over other
        
        self.food_count += 1
        
        while self.food_count < self.config["food_spawn"]:
            self._spawn_food()"""
            
        return (food_x, food_y)
    
    # return agent perception (dx, dy), normalized
    def _get_state(self):
        dx = self.food_x - self.worm_x
        dy = self.food_y - self.worm_y
        
        dx_norm = dx / (self.width - 1)
        dy_norm = dy / (self.height - 1)
        
        # walls
        obst_up = 1 if self.worm_y == 0 else 0
        obst_down = 1 if self.worm_y == self.height - 1 else 0
        obst_left = 1 if self.worm_x == 0 else 0
        obst_right = 1 if self.worm_x == self.width - 1 else 0
        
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
        if(new_worm_x >= self.width or new_worm_x < 0):
            new_worm_x = self.worm_x
            reward -= self.config["hit_wall_penalty"]
            # die if hits the wall
            # done = True
        if(new_worm_y >= self.height or new_worm_y < 0):
            new_worm_y = self.worm_y
            reward -= self.config["hit_wall_penalty"]
            # die if hits the wall
            # done = True
        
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
        
        # -------------------------
        # DISTANCE AFTER MOVE
        # -------------------------
        dist_after = self._distance_to_food()

        # -------------------------
        # SHAPING (CRÍTICO)
        # -------------------------
        # reward += np.clip(dist_before - dist_after, -1, 1) * 0.05
        # En lugar de clip simple:
        # SHAPING (CRÍTICO)
        if not eat:  # Solo dar shaping si no comió
            dist_reward = (dist_before - dist_after) * 0.2  # Más peso
            reward += dist_reward
        else:
            # Bonus adicional por comer
            reward += 5.0

        if self.energy <= 0:
            reward -= self.config["max_energy"]
            done = True

        self.last_action = action_name
        self.prev_dist = dist_after

        
        return (self._get_state(), reward, eat, done)