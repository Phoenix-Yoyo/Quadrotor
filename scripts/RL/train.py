import argparse

from src.controller.rl import RLController

parser = argparse.ArgumentParser(description="RL Controller Training")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments")
parser.add_argument(
    "--max_episode_length", type=int, default=500, help="Maximum episode length"
)
parser.add_argument(
    "--entropy_coef", type=float, default=0.001, help="Entropy coefficient"
)
parser.add_argument(
    "--num_learning_iterations",
    type=int,
    default=1000,
    help="Number of learning iterations",
)
parser.add_argument(
    "--no_random_ep_len",
    dest="init_at_random_ep_len",
    action="store_false",
    help="Disable random episode-length initialization",
)
parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")

args = parser.parse_args()

rl_controller = RLController(
    device=args.device,
)

rl_controller.train(
    num_envs=args.num_envs,
    max_episode_length=args.max_episode_length,
    entropy_coef=args.entropy_coef,
    num_learning_iterations=args.num_learning_iterations,
    init_at_random_ep_len=args.init_at_random_ep_len,
)
