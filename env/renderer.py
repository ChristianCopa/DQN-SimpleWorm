import matplotlib.pyplot as plt
import numpy as np
import time


class WormRenderer:
    def __init__(self, env, tick_time=0.5):
        self.env = env
        self.tick_time = tick_time

        # =========================
        # FIGURE LAYOUT
        # =========================
        self.fig = plt.figure(figsize=(9, 5))
        gs = self.fig.add_gridspec(1, 2, width_ratios=[4, 1])

        # =========================
        # WORLD AXIS (LEFT)
        # =========================
        self.ax_world = self.fig.add_subplot(gs[0])
        self.ax_world.set_title("Worm RL Evaluation")

        self.grid = np.zeros((env.height, env.width))

        self.im = self.ax_world.imshow(
            self.grid,
            cmap="viridis",
            vmin=-1,
            vmax=2
        )

        self.ax_world.set_xticks(range(env.width))
        self.ax_world.set_yticks(range(env.height))
        self.ax_world.grid(True)

        # =========================
        # ENERGY AXIS (RIGHT)
        # =========================
        self.ax_energy = self.fig.add_subplot(gs[1])
        self.ax_energy.set_title("Energy")

        self.max_energy = env.config["max_energy"]

        self.ax_energy.set_ylim(0, self.max_energy)
        self.ax_energy.set_xlim(0, 1)
        self.ax_energy.set_xticks([])
        self.ax_energy.set_ylabel("Energy")

        # ⚠️ Inicializar en 0 (energy aún no existe)
        self.energy_bar = self.ax_energy.bar(
            0.5,
            0,
            width=0.6,
            color="orange"
        )[0]

        plt.tight_layout()

    # =========================
    # GRID UPDATE
    # =========================
    def _update_grid(self):
        # Defensive guard (renderer should never crash)
        if not (0 <= self.env.worm_x < self.env.width and 0 <= self.env.worm_y < self.env.height):
            return

        self.grid.fill(0)

        # Obstacles
        if hasattr(self.env, "obstacles"):
            for (x, y) in self.env.obstacles:
                if 0 <= x < self.env.width and 0 <= y < self.env.height:
                    self.grid[y, x] = -1

        # Food
        if 0 <= self.env.food_x < self.env.width and 0 <= self.env.food_y < self.env.height:
            self.grid[self.env.food_y, self.env.food_x] = 1

        # Worm
        self.grid[self.env.worm_y, self.env.worm_x] = 2


    # =========================
    # ENERGY UPDATE
    # =========================
    def _update_energy(self):
        if not hasattr(self.env, "energy"):
            return  # todavía no hay estado válido

        energy = self.env.energy
        self.energy_bar.set_height(energy)

        if energy <= 0.3 * self.max_energy:
            self.energy_bar.set_color("red")
        else:
            self.energy_bar.set_color("orange")

        self.ax_energy.set_title(f"Energy: {int(energy)}")

    # =========================
    # RENDER STEP
    # =========================
    def render_step(self):
        if not plt.fignum_exists(self.fig.number):
            return # window closes
        
        self._update_grid()
        self._update_energy()

        self.im.set_data(self.grid)
        plt.draw()
        if(self.tick_time > 0.5):
            plt.pause(0.001)
        else:
            plt.pause(0.0005)
        
        time.sleep(self.tick_time)

    # =========================
    # CLOSE
    # =========================
    def close(self):
        plt.close(self.fig)
