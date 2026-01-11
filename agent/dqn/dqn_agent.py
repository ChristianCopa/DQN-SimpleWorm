import random
import torch
import torch.nn as nn
import numpy as np

from utils.constants import ACTIONS, LEARN_EVERY
from agent.dqn.network import QNetwork
from agent.dqn.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        gamma: float,
        epsilon: float,
        lr: float = 1e-3,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        target_update_steps: int = 1000
    ):
        self.learn_every = LEARN_EVERY
        self.total_steps = 0
        self.actions = list(ACTIONS.keys())
        
        self.action_dim = len(self.actions)
        self.state_dim = state_dim

        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update_steps = target_update_steps

        self.device = torch.device("cpu")

        # Networks
        self.q_net = QNetwork(state_dim, self.action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        # self.loss_fn = nn.MSELoss()
        self.loss_fn = nn.SmoothL1Loss()

        self.replay_buffer = ReplayBuffer(buffer_size)

        self.learn_step_counter = 0

    # -------------------------
    # STATE ENCODING
    # -------------------------
    def encode_state(self, state):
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

        last_action_onehot = [0.0] * self.action_dim
        last_action_onehot[self.actions.index(last_action)] = 1.0

        return np.array([
            dx_norm,
            dy_norm,
            delta_dist_norm,
            energy_norm,
            obst_up,
            obst_down,
            obst_left,
            obst_right,
            *last_action_onehot
        ], dtype=np.float32)

    # -------------------------
    # ACTION SELECTION
    # -------------------------
    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        state_vec = self.encode_state(state)
        state_tensor = torch.tensor(state_vec).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_net(state_tensor)

        action_idx = torch.argmax(q_values, dim=1).item()
        return self.actions[action_idx]

    # -------------------------
    # EXPERIENCE
    # -------------------------
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(
            self.encode_state(state),
            self.actions.index(action),
            reward,
            self.encode_state(next_state),
            done
        )

    # -------------------------
    # LEARNING
    # -------------------------
    def learn(self):
        self.total_steps += 1

        if self.total_steps % self.learn_every != 0:
            return

        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states = torch.from_numpy(np.array(states)).float()
        next_states = torch.from_numpy(np.array(next_states)).float()

        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

        q_values = self.q_net(states).gather(1, actions)

        with torch.no_grad():
            next_actions = self.q_net(next_states).argmax(1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions)
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = self.loss_fn(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0) # TEST
        self.optimizer.step()

        self.learn_step_counter += 1

        if self.learn_step_counter % self.target_update_steps == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
