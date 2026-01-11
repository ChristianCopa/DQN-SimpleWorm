import os

from env.world import WormWorld
from agent.q.q_agent import QAgent
from training.q.train import train
from training.metrics import plot_metrics
from utils.persistence import load_qtable, save_qtable, qtable_exists
from evaluation.evaluate import evaluate_visual


QTABLE_PATH = "models/q/qtable.pkl"


def main():

    # =========================
    # GLOBAL CONFIGURATION
    # =========================
    EPISODES = 10          # >500 = training | <=500 = evaluation
    MAX_STEPS = 1000

    ALPHA = 0.1
    GAMMA = 0.75

    EPSILON_START = 1.0
    EPSILON_MIN = 0.05
    EPSILON_DECAY = 0.995

    # =========================
    # ENVIRONMENT CONFIG
    # =========================
    width = 50
    height = 50
    
    max_energy = 4 * (width + height)
    
    env_config = {
        "hit_wall_penalty": 5,
        "tick_penalty": 0.01,
        "eat_reward": int((width + height) / 2),
        "stay_penalty": 0.01,
        "max_energy": max_energy,
        "energy_step_cost": 1,
        "energy_food_gain": int(0.375 * max_energy)
    }

    env = WormWorld(
        width,
        height,
        config=env_config
    )

    # =========================
    # MODE DECISION
    # =========================
    is_training = EPISODES > 500

    # =========================
    # LOAD Q-TABLE (IF EXISTS)
    # =========================
    qtable = None
    if qtable_exists(QTABLE_PATH):
        qtable = load_qtable(QTABLE_PATH)

    # =========================
    # AGENT INITIALIZATION
    # =========================
    agent = QAgent(
        q=qtable,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON_START if is_training else 0.0
    )

    # If a Q-table was loaded, inject it
    if qtable is not None:
        agent.q = qtable

    # =========================
    # TRAINING MODE
    # =========================
    if is_training:
        print("=== TRAINING MODE ===")

        rewards, steps, foods = train(
            env=env,
            agent=agent,
            episodes=EPISODES,
            max_steps=MAX_STEPS,
            epsilon_min=EPSILON_MIN,
            epsilon_decay=EPSILON_DECAY
        )

        save_qtable(agent.q, QTABLE_PATH)

        plot_metrics(
            rewards=rewards,
            steps=steps,
            foods=foods,
            ema_window=50
        )

    # =========================
    # EVALUATION MODE
    # =========================
    else:
        print("=== EVALUATION MODE ===")

        """rewards, steps, foods = train(
            env=env,
            agent=agent,
            episodes=EPISODES,
            max_steps=MAX_STEPS,
            epsilon_min=0.0,
            epsilon_decay=1.0
        )"""
        
        env = WormWorld(
            width=50,
            height=50,
            config=env_config
        )
        env.reset()
        
        evaluate_visual(
            env=env,
            agent=agent,
            episodes=1,        # SOLO 5
            max_steps=500,
            tick_time=0.005      # 0.5 segundos por tick
        )

        """plot_metrics(
            rewards=rewards,
            steps=steps,
            foods=foods,
            ema_window=50
        )"""


if __name__ == "__main__":
    main()
