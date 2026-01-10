import matplotlib.pyplot as plt


def ema(values, window=50):
    """
    Exponential Moving Average.
    """
    if not values:
        return []

    alpha = 2 / (window + 1)
    ema_values = [values[0]]

    for i in range(1, len(values)):
        ema_values.append(
            alpha * values[i] + (1 - alpha) * ema_values[i - 1]
        )

    return ema_values


def plot_metrics(
    rewards,
    steps,
    foods,
    ema_window=50,
):
    plt.ioff()

    episodes = range(1, len(rewards) + 1)

    rewards_ema = ema(rewards, ema_window)
    steps_ema = ema(steps, ema_window)
    foods_ema = ema(foods, ema_window)

    # 1 figure, 3 rows, 1 column
    fig, axes = plt.subplots(3, 1, figsize=(10, 6))

    # -------- Reward --------
    axes[0].plot(episodes, rewards, alpha=0.3, label="Reward")
    axes[0].plot(episodes, rewards_ema, label=f"EMA {ema_window}")
    axes[0].set_title("Reward per Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()
    axes[0].grid(True)

    # -------- Steps --------
    axes[1].plot(episodes, steps, alpha=0.3, label="Steps")
    axes[1].plot(episodes, steps_ema, label=f"EMA {ema_window}")
    axes[1].set_title("Steps per Episode")
    axes[1].set_ylabel("Steps")
    axes[1].legend()
    axes[1].grid(True)

    # -------- Foods --------
    axes[2].plot(episodes, foods, alpha=0.3, label="Foods")
    axes[2].plot(episodes, foods_ema, label=f"EMA {ema_window}")
    axes[2].set_title("Foods Eaten per Episode")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Foods")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    
    return plt, fig
