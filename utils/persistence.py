from datetime import datetime
import os
import pickle
from collections import defaultdict
import torch

def save_qtable(qtable, path: str):
    """
    Save Q-table to disk using pickle.

    Args:
        qtable: defaultdict(lambda: defaultdict(float))
        path: file path (e.g. "qtable.pkl")
    """
    if qtable is None:
        raise ValueError("Q-table is None, nothing to save")

    # Ensure directory exists
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(qtable, f)

    print(f"[Persistence] Q-table saved to {path}")


def load_qtable(path: str):
    """
    Load Q-table from disk.

    Args:
        path: file path (e.g. "qtable.pkl")

    Returns:
        qtable or None if file does not exist
    """
    if not os.path.exists(path):
        print(f"[Persistence] No Q-table found at {path}")
        return None

    with open(path, "rb") as f:
        qtable = pickle.load(f)

    # Safety check (optional but recommended)
    if not isinstance(qtable, defaultdict):
        print("[Persistence] Warning: loaded object is not defaultdict")

    print(f"[Persistence] Q-table loaded from {path}")
    return qtable


def qtable_exists(path: str) -> bool:
    """
    Check if a Q-table file exists.

    Args:
        path: file path

    Returns:
        True if exists, False otherwise
    """
    return os.path.exists(path)

def qtable_factory():
    return defaultdict(float)


# =========================
# DQN MODEL PERSISTENCE
# =========================

def save_dqn(agent, path: str):
    """
    Save DQN agent (networks + optimizer).
    """
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

    torch.save({
        "q_net": agent.q_net.state_dict(),
        "target_net": agent.target_net.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
    }, path)

    print(f"[Persistence] DQN model saved to {path}")


def load_dqn(agent, path: str, reset:bool):
    """
    Load DQN agent (networks + optimizer).
    """
    if reset:
        if os.path.exists(path):
            os.remove(path)
            print(f"[Persistence] DQN checkpoint deleted: {path}")
        else:
            print(f"[Persistence] No checkpoint to delete at {path}")
        return  # ← clave: salir sin afectar el programa

    if not os.path.exists(path):
        raise FileNotFoundError(f"DQN model not found at {path}")

    checkpoint = torch.load(path, map_location=agent.device)

    agent.q_net.load_state_dict(checkpoint["q_net"])
    agent.target_net.load_state_dict(checkpoint["target_net"])
    agent.optimizer.load_state_dict(checkpoint["optimizer"])

    print(f"[Persistence] DQN model loaded from {path}")


def dqn_exists(path: str) -> bool:
    return os.path.exists(path)

def save_train_graphs (env, episodes, fig):
    # =========================
    # SAVE FINAL METRICS GRAPH
    # =========================
    os.makedirs("models/dqn/graphs", exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    world_tag = f"{env.width}x{env.height}"
    episodes_tag = f"ep{episodes}"

    filename = (
        f"{timestamp}."
        f"{episodes_tag}."
        f"{world_tag}."
        f"maxE{env.config['max_energy']}.png"
    )

    save_path = os.path.join("models/dqn/graphs", filename)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")

    print(f"[Graphs] Live metrics saved to {save_path}")