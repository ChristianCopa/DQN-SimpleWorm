from env.renderer import WormRenderer


def evaluate_visual(
    env,
    agent,
    episodes=5,
    max_steps=500,
    tick_time=0.5
):
    """
    Visual evaluation using learned policy only.
    """

    agent.epsilon = 0.0  # pure exploitation

    renderer = WormRenderer(env, tick_time=tick_time)

    for episode in range(episodes):
        print(f"Visual Episode {episode + 1}/{episodes}")

        state = env.reset()

        for step in range(max_steps):
            action = agent.choose_action(state)

            next_state, reward, eat, done = env.step(action)

            renderer.render_step()

            state = next_state

            if done:
                break

    renderer.close()
