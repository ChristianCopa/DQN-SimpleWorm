import matplotlib.pyplot as plt


class LiveMetricsPlot:
    def __init__(self, ema_window=50, episodes=1000):
        self.ema_window = ema_window
        self.episodes = episodes

        self.fig, self.axes = plt.subplots(5, 1, figsize=(10, 6))
        self.fig.suptitle("Training Metrics (Live)")
        
        # -------- Epsilon --------
        self.epsilon_line, = self.axes[0].plot([], [], color="purple", label="Epsilon")
        self.axes[0].set_title("Epsilon Decay")
        self.axes[0].set_ylim(0.0, 1.05)
        self.axes[0].set_xlabel("Episode")
        self.axes[0].legend()
        self.axes[0].grid(True)

        # -------- Reward --------
        self.reward_line, = self.axes[1].plot([], [], alpha=0.3, label="Reward")
        self.reward_ema_line, = self.axes[1].plot([], [], label=f"EMA {ema_window}")
        self.axes[1].set_title("Reward per Episode")
        self.axes[1].legend()
        self.axes[1].grid(True)

        # -------- Steps --------
        self.steps_line, = self.axes[2].plot([], [], alpha=0.3, label="Steps")
        self.steps_ema_line, = self.axes[2].plot([], [], label=f"EMA {ema_window}")
        self.axes[2].set_title("Steps per Episode")
        self.axes[2].legend()
        self.axes[2].grid(True)

        # -------- Foods --------
        self.foods_line, = self.axes[3].plot([], [], alpha=0.3, label="Foods")
        self.foods_ema_line, = self.axes[3].plot([], [], label=f"EMA {ema_window}")
        self.axes[3].set_title("Foods per Episode")
        self.axes[3].legend()
        self.axes[3].grid(True)
        
        # -------- Progress bar -----
        self.progress = self.axes[4].barh(0,0, height=0.5)
        self.axes[4].set_xlim(0,100)
        self.axes[4].set_ylim(-1,1)
        self.axes[4].set_yticks([])
        self.axes[4].set_xlabel("Progress")
        self.axes[4].grid(False)

        plt.tight_layout()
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
        self.axes[0].set_ylim(0.0, 1.05)
        
        # Progress
        progress = (episode / self.episodes)*100
        self.progress[0].set_width(progress)
        self.axes[4].set_title(f"{progress:.1f}%")

        self.fig.canvas.draw_idle()
        plt.pause(0.001)
