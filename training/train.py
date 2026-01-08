def train(
    env,
    agent,
    episodes: int,
    max_steps: int,
    epsilon_min: float,
    epsilon_decay: float
):
    """
    Train a Q-learning agent in the given environment.

    Returns:
        rewards_per_episode
        steps_per_episode
        foods_per_episode
    """

    rewards_per_episode = []
    steps_per_episode = []
    foods_per_episode = []

    for episode in range(episodes):

        state = env.reset()

        total_reward = 0.0
        steps = 0
        foods = 0

        for step in range(max_steps):

            action = agent.choose_action(state)

            next_state, reward, eat, done = env.step(action)

            agent.update(state, action, reward, next_state)

            total_reward += reward
            steps += 1
            if eat:
                foods += 1

            state = next_state

            if done:
                break

        # decay epsilon (once per episode)
        agent.epsilon = max(
            epsilon_min,
            agent.epsilon * epsilon_decay
        )

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)
        foods_per_episode.append(foods)

        # simple logging (optional)
        if (episode + 1) % 100 == 0:
            print(
                f"Episode {episode+1} | "
                f"Reward: {total_reward:.2f} | "
                f"Steps: {steps} | "
                f"Foods: {foods} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    return rewards_per_episode, steps_per_episode, foods_per_episode
