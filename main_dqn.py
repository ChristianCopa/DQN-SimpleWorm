from env.world import WormWorld
from agent.dqn.dqn_agent import DQNAgent
from training.dqn.train import train
from training.metrics import plot_metrics
from evaluation.evaluate import evaluate_visual
from utils.persistence import save_dqn, load_dqn, dqn_exists, save_train_graphs

DQN_MODEL_PATH = "models/dqn/dqn_worm.pt"

def main():

    # =========================
    # GLOBAL CONFIGURATION
    # =========================
    EPISODES = 10000            # >500 = training | <=500 = evaluation
    MAX_STEPS = 1000

    # state:
    # dx, dy, delta_dist, energy,
    # obst_up, obst_down, obst_left, obst_right (8)
    # + last_action one-hot (5)
    STATE_DIM = 13

    GAMMA = 0.75

    EPSILON_START = 1.0
    EPSILON_MIN = 0.5 # 0.2 by default
    EPSILON_DECAY = 0.999


    # =========================
    # ENVIRONMENT CONFIG
    # =========================
    width = 30
    height = 30

    max_energy = 4 * (width + height)

    env_config = {
        "hit_wall_penalty": 10, # 5 by default
        "tick_penalty": 0.01,
        "eat_reward": int((width + height) / 1.5), # 2 by default
        "stay_penalty": 0.5, #0.01 by default
        "max_energy": max_energy,
        "energy_step_cost": 1,
        "energy_food_gain": int(0.5 * max_energy), # 0.375 by default
        # "food_spawn": min(max(int(((width + height) / 2) / 35), 1), 10) # 1 by default < 50 always 1
    }

    env = WormWorld(
        width=width,
        height=height,
        config=env_config
    )

    # =========================
    # MODE DECISION
    # =========================
    is_training = EPISODES > 500

    # =========================
    # AGENT INITIALIZATION
    # =========================
    agent = DQNAgent(
        state_dim=STATE_DIM,
        gamma=GAMMA,
        epsilon=EPSILON_START if is_training else 0.0,
        target_update_steps=10000
    )

    # =========================
    # TRAINING MODE
    # =========================
    if is_training:
        print("=== TRAINING MODE (DQN) ===")
        
        if dqn_exists(DQN_MODEL_PATH):
            print("[DQN] Resuming training from saved model")
            load_dqn(agent, DQN_MODEL_PATH)

        # -------------------------
        # EPSILON SCHEDULE (FIXED)
        # -------------------------

        rewards, steps, foods = train(
            env=env,
            agent=agent,
            episodes=EPISODES,
            max_steps=MAX_STEPS,
            epsilon_min=EPSILON_MIN,
            epsilon_decay=EPSILON_DECAY
        )

        plt, fig = plot_metrics(
            rewards=rewards,
            steps=steps,
            foods=foods,
            ema_window=50
        )
        
        save_train_graphs(env, EPISODES, fig)
        
        plt.close(fig)
        
        save_dqn(agent, DQN_MODEL_PATH)

    # =========================
    # EVALUATION MODE
    # =========================
    else:
        print("=== EVALUATION MODE (DQN) ===")
        
        if not dqn_exists(DQN_MODEL_PATH):
            raise RuntimeError("No trained DQN model found. Train first.")

        load_dqn(agent, DQN_MODEL_PATH)
        agent.epsilon = 0.0

        env = WormWorld(
            width=width,
            height=height,
            config=env_config
        )
        env.reset()

        evaluate_visual(
            env=env,
            agent=agent,
            episodes=1,
            max_steps=500, 
            tick_time=0.005
        )


if __name__ == "__main__":
    main()
