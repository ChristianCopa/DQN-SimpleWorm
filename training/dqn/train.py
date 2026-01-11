from training.live_metrics import LiveMetricsPlot
from utils.constants import LOGS_PER
import os
from datetime import datetime


def train(
    env,
    agent,
    episodes: int,
    max_steps: int,
    epsilon_min: float,
    epsilon_decay: float
):
    rewards_per_episode = []
    steps_per_episode = []
    foods_per_episode = []
    
    rewards_per_episode_preview=[]
    steps_per_episode_preview=[]
    foods_per_episode_preview=[]
    epsilons_per_episode = []

    foods_per_episode_obstacles=[]
    foods_per_episode_without_obstacles=[]
    
    plotter = LiveMetricsPlot(ema_window=50, episodes=episodes)

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0.0
        steps = 0
        foods = 0

        for step in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, eat, done = env.step(action)

            agent.store_transition(state, action, reward, next_state, done)
            agent.learn()
            
            """if not done:
                agent.epsilon = max(
                    epsilon_min,
                    agent.epsilon * epsilon_decay
                )"""

            total_reward += reward
            steps += 1
            if eat:
                foods += 1

            state = next_state
            if done:
                break

        agent.epsilon = max(epsilon_min, agent.epsilon * epsilon_decay)

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)
        foods_per_episode.append(foods)

        if env._is_with_obstacles():
            foods_per_episode_obstacles.append(foods)
        else:
            foods_per_episode_without_obstacles.append(foods)

        if (episode + 1) % LOGS_PER == 0:
            rewards_per_episode_preview.append(total_reward)
            steps_per_episode_preview.append(steps)
            foods_per_episode_preview.append(foods)
            
            epsilons_per_episode.append(agent.epsilon)
            
            plotter.update(
                rewards_per_episode_preview,
                steps_per_episode_preview,
                foods_per_episode_preview,
                epsilons_per_episode,
                episode
            )
            
            if (episode + 1) % (LOGS_PER*4) == 0:
                print(
                    f"Episode {episode+1} | "
                    f"Reward: {total_reward:.2f} | "
                    f"Steps: {steps} | "
                    f"Foods: {foods} | "
                    f"Epsilon: {agent.epsilon:.3f}"
                )

    return rewards_per_episode, steps_per_episode, foods_per_episode, foods_per_episode_obstacles, foods_per_episode_without_obstacles
