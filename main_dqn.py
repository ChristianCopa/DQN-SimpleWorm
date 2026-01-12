from env.world import WormWorld
from agent.dqn.dqn_agent import DQNAgent
from evaluation.presentation import evaluate_visual_presentation
from training.dqn.train import train
from training.metrics import plot_metrics
from evaluation.evaluate import evaluate_visual
from utils.args import parse_args
from utils.constants import MAX_STEPS
from utils.persistence import save_dqn, load_dqn, dqn_exists, save_train_graphs

DQN_MODEL_PATH = "models/dqn/dqn_worm.pt"

def main():
    args = parse_args()
    # =========================
    # GLOBAL CONFIGURATION
    # =========================
    EPISODES = args.episodes           # >500 = training | <=500 = evaluation

    # state:
    # dx, dy, delta_dist, energy,
    # obst_up, obst_down, obst_left, obst_right (8)
    # + last_action one-hot (5)
    STATE_DIM = 13

    GAMMA = 0.75

    EPSILON_START = 1.0
    EPSILON_MIN = 0.1 # 0.2 by default
    EPSILON_DECAY = 0.999

    # =========================
    # MODE DECISION
    # =========================
    is_training = EPISODES > 500

    # =========================
    # ENVIRONMENT CONFIG
    # =========================
    width = 30
    height = 30

    max_energy = 4 * (width + height)

    env_config = {
        "hit_wall_penalty": 7, # 5 by default
        "tick_penalty": 0.02, # 0.01 by default
        "eat_reward": int((width + height) / 1.5), # 2 by default
        "stay_penalty": 0.05, #0.01 by default, 0.3 works on some envs
        "max_energy": max_energy,
        "energy_step_cost": 1,
        "energy_food_gain": int(0.5 * max_energy), # 0.375 by default
        # "food_spawn": min(max(int(((width + height) / 2) / 35), 1), 10) # 1 by default < 50 always 1
    }

    env = WormWorld(
        width=width,
        height=height,
        config=env_config,
        difficulty=1,
        is_training=is_training
    )

    # =========================
    # AGENT INITIALIZATION
    # =========================
    agent = DQNAgent(
        state_dim=STATE_DIM,
        gamma=GAMMA,
        epsilon=EPSILON_START if is_training else 0.0,
        target_update_steps=15000 # with learn every 8, 10000
    )

    # -------------------------
    # LOAD AGENT PREVDQN
    # -------------------------

    if args.clean and is_training:
        print("[DQN] Clean start requested")
        load_dqn(agent, DQN_MODEL_PATH, reset=True)

    elif dqn_exists(DQN_MODEL_PATH):
        print("[DQN] Resuming training from saved model")
        load_dqn(agent, DQN_MODEL_PATH, reset=False)

    else:
        print("[DQN] No checkpoint found, training from scratch")


    # =========================
    # TRAINING MODE
    # =========================
    if is_training:
        print("=== TRAINING MODE (DQN) ===")

        # -------------------------
        # EPSILON SCHEDULE (FIXED)
        # -------------------------

        rewards, steps, foods, foods_per_episode_obstacles, foods_per_episode_without_obstacles = train(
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
            foods_obst=foods_per_episode_obstacles,
            foods_no_obst=foods_per_episode_without_obstacles,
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
        
        agent.epsilon = 0.02

        env = WormWorld(
            width=width,
            height=height,
            config=env_config,
            is_training=is_training,
        )
        env.reset()

        evaluate_visual_presentation(
            models=[
                "models/dqn/dqn_worm_2k.pt",
                "models/dqn/dqn_worm_10k.pt",
                "models/dqn/dqn_worm_30k.pt",
            ],
            env_config=env_config,
            width=20,
            height=20,
            tick_time=0.1,
            max_steps=MAX_STEPS*10000,
            presentation=True
        )

        """evaluate_visual(
            env=env,
            agent=agent,
            episodes=1,
            max_steps=MAX_STEPS*10000, 
            tick_time=0.005
        )"""


if __name__ == "__main__":
    main()
