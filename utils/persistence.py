import os
import pickle
from collections import defaultdict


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