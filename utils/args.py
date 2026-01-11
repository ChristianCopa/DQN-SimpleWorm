import argparse

from utils.constants import DEFAULT_EPISODES

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete DQN checkpoint before starting"
    )
    
    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Number of training episodes"
    )

    return parser.parse_args()
