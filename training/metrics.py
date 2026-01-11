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
    foods_obst,
    foods_no_obst,
    ema_window=50,
):
    plt.ioff()

    episodes_rewards = range(1, len(rewards) + 1)
    episodes_steps = range(1, len(steps) + 1)
    episodes_foods = range(1, len(foods) + 1)

    rewards_ema = ema(rewards, ema_window)
    steps_ema = ema(steps, ema_window)
    foods_ema = ema(foods, ema_window)

    # 1 figure, 3 rows, 1 column
    fig, axes = plt.subplots(5, 1, figsize=(12, 12))

    # -------- Reward --------
    axes[0].plot(episodes_rewards, rewards, alpha=0.3, label="Reward")
    axes[0].plot(episodes_rewards, rewards_ema, label=f"EMA {ema_window}")
    axes[0].set_title("Reward per Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()
    axes[0].grid(True)

    # -------- Steps --------
    axes[1].plot(episodes_steps, steps, alpha=0.3, label="Steps")
    axes[1].plot(episodes_steps, steps_ema, label=f"EMA {ema_window}")
    axes[1].set_title("Steps per Episode")
    axes[1].set_ylabel("Steps")
    axes[1].legend()
    axes[1].grid(True)

    # -------- Foods --------
    axes[2].plot(episodes_foods, foods, alpha=0.3, label="Foods")
    axes[2].plot(episodes_foods, foods_ema, label=f"EMA {ema_window}")
    axes[2].set_title("Foods Eaten per Episode")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Foods")
    axes[2].legend()
    axes[2].grid(True)
    
    # -------- Foods with obstacles --------
    safe_plot(axes[3], foods_obst, "Foods with obstacles", ema_window)

    # -------- Foods without obstacles --------
    safe_plot(axes[4], foods_no_obst, "Foods without obstacles", ema_window)

    plt.tight_layout()
    
    return plt, fig

def safe_plot(ax, y, label, ema_window):
    if not y:
        return
    x = range(1, len(y) + 1)
    ax.plot(x, y, alpha=0.3, label=label)
    ax.plot(x, ema(y, ema_window), label=f"EMA {ema_window}")
    ax.set_title(label)
    ax.legend()
