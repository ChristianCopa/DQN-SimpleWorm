import time
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import torch
import pygame
from matplotlib.colors import ListedColormap

from env.world import WormWorld
from agent.dqn.dqn_agent import DQNAgent
from utils.persistence import load_dqn

import matplotlib

matplotlib.use("QtAgg")

# =========================
# SOUND (non-blocking)
# =========================
pygame.mixer.pre_init(
    frequency=44100,
    size=-16,
    channels=2,
    buffer=128   
)
pygame.mixer.init()
pygame.mixer.set_num_channels(4)

def load_sound(path="assets/beep.mp3", channel:int=0, volume:int=0.2):
    if not os.path.exists(path):
        print(f"[WARN] {path} not found")
        return None, None
    
    sound = pygame.mixer.Sound(path)
    sound.set_volume(volume)  
    channel = pygame.mixer.Channel(channel)
    channel.stop()
    return sound, channel

def play_sound(sound, channel):
    if sound and channel:
        channel.play(sound)

# =========================
# FOOD SPRITE LOADER
# =========================
def load_food_sprite(path="assets/apple.png", zoom=0.04):
    if not os.path.exists(path):
        return None
    img = plt.imread(path)
    return OffsetImage(img, zoom=zoom)

def load_die_splash(path="assets/die_splash.png", zoom=0.2):
    if not os.path.exists(path):
        return None
    img = plt.imread(path)
    return OffsetImage(img, zoom=zoom)

# =========================
# MAIN PRESENTATION
# =========================
def evaluate_visual_presentation(
    models,
    env_config,
    width,
    height,
    tick_time=0.01,
    max_steps=20_000,
    presentation=True
):

    plt.ion()

    # =========================
    # CONFIG
    # =========================
    labels = [
        ("EXPERTO", "Entrenado (30k)", "#fbb23c"),
        ("APRENDIZ", "Semi-entrenado (10k)", "#fbb23c"),
        ("PRINCIPIANTE", "Minimamente-entrenado (2k)", "#fbb23c"),
    ]

    WORLD_CMAP = ListedColormap([
        "#ffffff",  # empty
        "#fbb23c",  # obstacle
        "#3ef9bb",  # worm
    ])

    # =========================
    # AGENTS + ENVS
    # =========================
    agents = []
    envs = []

    for path in models:
        agent = DQNAgent(state_dim=13, gamma=0.75, epsilon=0.02)
        load_dqn(agent, path, reset=False)
        agents.append(agent)

        env = WormWorld(width, height, env_config, is_training=False)
        env.reset()
        envs.append(env)

    foods = [0, 0, 0]
    deaths = [0, 0, 0]
    qmax_avg = [0.0, 0.0, 0.0]

    # =========================
    # FIGURE (VERTICAL)
    # =========================
    fig = plt.figure(figsize=(6, 12))


    fig.subplots_adjust(
        left=0.0,
        right=1.0,
        top=1.0,
        bottom=0.0
    )
    outer = gridspec.GridSpec(
        3, 1,
        hspace=0.03,
        left=0.02,
        right=0.62,
        top=0.98,
        bottom=0.02
    )


    axes = []
    food_artists = [None, None, None]
    food_sprite = load_food_sprite()
    die_splash = load_die_splash(zoom=0.18)
    beep_sound, beep_channel = load_sound("assets/beep.mp3", 0, 0.4)
    dead_sound, dead_channel = load_sound("assets/dead.mp3", 1, 0.1)

    for i in range(3):
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2,
            subplot_spec=outer[i],
            width_ratios=[3.8, 1.2],
            wspace=0.02
        )

        ax_world = fig.add_subplot(inner[0])
        ax_info = fig.add_subplot(inner[1])

        ax_info.set_xlim(0, 1.15)  
        ax_info.set_ylim(0, 1)
        ax_info.axis("off")

        ax_world.set_xlim(-0.5, width - 0.5)
        ax_world.set_ylim(height - 0.5, -0.5)
        ax_world.set_aspect("equal", adjustable="box")
        ax_world.margins(0)

        ax_world.set_xticks([])
        ax_world.set_yticks([])

        grid = np.zeros((height, width))
        im = ax_world.imshow(
            grid,
            cmap=WORLD_CMAP,
            vmin=0,
            vmax=2,
            interpolation="nearest",
            origin="upper"
        )


        axes.append((ax_world, ax_info, grid, im))

    # =========================
    # LOOP
    # =========================
    # ORDEN FIJO DE PRESENTACIÓN (arriba → abajo)
    ORDER = [0, 1, 2]  # 0=Experto, 1=Aprendiz, 2=Principiante

    for _ in range(max_steps):

        for slot_idx, agent_idx in enumerate(ORDER):
            agent = agents[agent_idx]
            env = envs[agent_idx]

            ax_world, ax_info, grid, im = axes[slot_idx]

            # -------------------------
            # STEP
            # -------------------------
            state = env._get_state()
            action = agent.choose_action(state)
            next_state, reward, eat, done = env.step(action)

            # -------------------------
            # EAT
            # -------------------------
            if eat:
                play_sound(beep_sound, beep_channel)
                foods[agent_idx] += 1

            # -------------------------
            # QMAX
            # -------------------------
            s_vec = agent.encode_state(state)
            with torch.no_grad():
                qvals = agent.q_net(
                    torch.tensor(s_vec, dtype=torch.float32).unsqueeze(0)
                ).cpu().numpy()

            qmax_avg[agent_idx] = (
                0.95 * qmax_avg[agent_idx] + 0.05 * np.max(qvals)
            )

            # -------------------------
            # WORLD RENDER
            # -------------------------
            grid.fill(0)

            for (x, y) in env.obstacles:
                grid[y, x] = 1

            grid[env.worm_y, env.worm_x] = 2
            im.set_data(grid)

            if food_artists[slot_idx]:
                food_artists[slot_idx].remove()

            if food_sprite:
                food_artists[slot_idx] = AnnotationBbox(
                    food_sprite,
                    (env.food_x, env.food_y),
                    frameon=False,
                    xycoords="data"
                )
                ax_world.add_artist(food_artists[slot_idx])

            # -------------------------
            # INFO PANEL
            # -------------------------
            ax_info.clear()
            ax_info.axis("off")

            title, kind, color = labels[agent_idx]

            ax_info.text(0.05, 0.9, title, color=color, weight="bold")
            ax_info.text(0.05, 0.8, kind)

            ax_info.text(0.05, 0.6, f"Comió: {foods[agent_idx]}")
            ax_info.text(0.05, 0.5, f"Muertes: {deaths[agent_idx]}")
            #ax_info.text(0.05, 3, f"QMax: {qmax_avg[agent_idx]:.2f}")

            # Energy bar
            ax_info.add_patch(
                plt.Rectangle(
                    (0.05, 0.3),
                    0.9 * (env.energy / env.config["max_energy"]),
                    0.05,
                    color=color
                )
            )

            # -------------------------
            # DEATH
            # -------------------------
            if done:
                deaths[agent_idx] += 1

                if die_splash:
                    play_sound(dead_sound, dead_channel)
                    ab = AnnotationBbox(
                        die_splash,
                        (width / 2, height / 2),
                        frameon=False,
                        xycoords="data",
                        zorder=10
                    )

                    ab.set_clip_path(ax_world.patch)
                    ax_world.add_artist(ab)
                    plt.pause(0.5)
                    ab.remove()

                foods[agent_idx] = 0
                qmax_avg[agent_idx] = 0.0
                env.reset()

        plt.pause(tick_time)


    plt.close(fig)
