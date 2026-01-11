import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib import rcParams


class LiveMetricsPlot:
    def __init__(self, ema_window=50, episodes=1000):
        self.ema_window = ema_window
        self.episodes = episodes

        # -------- Reduce font size globally (70%) --------
        rcParams.update({
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "legend.fontsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
        })

        # -------- Figure & Grid --------
        self.fig = plt.figure(figsize=(12, 7))
        self.fig.suptitle("Training Metrics (Live)")

        gs = gridspec.GridSpec(
            3, 2,
            height_ratios=[1, 1, 0.35],
            hspace=0.45,
            wspace=0.25
        )

        # Layout:
        # [1][2]
        # [3][4]
        # [   5   ]
        self.ax_epsilon = self.fig.add_subplot(gs[0, 0])
        self.ax_reward  = self.fig.add_subplot(gs[0, 1])
        self.ax_steps   = self.fig.add_subplot(gs[1, 0])
        self.ax_foods   = self.fig.add_subplot(gs[1, 1])
        self.ax_prog    = self.fig.add_subplot(gs[2, :])

        self.axes = [
            self.ax_epsilon,
            self.ax_reward,
            self.ax_steps,
            self.ax_foods,
            self.ax_prog,
        ]

        # -------- Epsilon --------
        self.epsilon_line, = self.ax_epsilon.plot([], [], color="purple", label="Epsilon")
        self.ax_epsilon.set_title("Epsilon Decay")
        self.ax_epsilon.set_ylim(0.0, 1.05)
        self.ax_epsilon.set_xlabel("Episode")
        self.ax_epsilon.legend()
        self.ax_epsilon.grid(True)

        # -------- Reward --------
        self.reward_line, = self.ax_reward.plot([], [], alpha=0.3, label="Reward")
        self.reward_ema_line, = self.ax_reward.plot([], [], label=f"EMA {ema_window}")
        self.ax_reward.set_title("Reward per Episode")
        self.ax_reward.legend()
        self.ax_reward.grid(True)

        # -------- Steps --------
        self.steps_line, = self.ax_steps.plot([], [], alpha=0.3, label="Steps")
        self.steps_ema_line, = self.ax_steps.plot([], [], label=f"EMA {ema_window}")
        self.ax_steps.set_title("Steps per Episode")
        self.ax_steps.legend()
        self.ax_steps.grid(True)

        # -------- Foods --------
        self.foods_line, = self.ax_foods.plot([], [], alpha=0.3, label="Foods")
        self.foods_ema_line, = self.ax_foods.plot([], [], label=f"EMA {ema_window}")
        self.ax_foods.set_title("Foods per Episode")
        self.ax_foods.legend()
        self.ax_foods.grid(True)

        # -------- Progress bar --------
        self.progress = self.ax_prog.barh(0, 0, height=0.5)
        self.ax_prog.set_xlim(0, 100)
        self.ax_prog.set_ylim(-1, 1)
        self.ax_prog.set_yticks([])
        self.ax_prog.set_xlabel("Progress")
        self.ax_prog.grid(False)

        plt.ion()
        plt.show()

    def ema(self, values):
        if not values:
            return []
        alpha = 2 / (self.ema_window + 1)
        ema_vals = [values[0]]
        for i in range(1, len(values)):
            ema_vals.append(alpha * values[i] + (1 - alpha) * ema_vals[i - 1])
        return ema_vals

    def update(self, rewards, steps, foods, epsilons, episode):
        episodes = list(range(1, len(rewards) + 1))

        rewards_ema = self.ema(rewards)
        steps_ema = self.ema(steps)
        foods_ema = self.ema(foods)

        self.reward_line.set_data(episodes, rewards)
        self.reward_ema_line.set_data(episodes, rewards_ema)

        self.steps_line.set_data(episodes, steps)
        self.steps_ema_line.set_data(episodes, steps_ema)

        self.foods_line.set_data(episodes, foods)
        self.foods_ema_line.set_data(episodes, foods_ema)

        self.epsilon_line.set_data(episodes, epsilons)

        for ax in self.axes[:-1]:
            ax.relim()
            ax.autoscale_view()

        # Keep epsilon axis fixed
        self.ax_epsilon.set_ylim(0.0, 1.05)

        # Progress
        progress = (episode / self.episodes) * 100
        self.progress[0].set_width(progress)
        self.ax_prog.set_title(f"{progress:.1f}%")

        self.fig.canvas.draw_idle()
        plt.pause(0.001)
