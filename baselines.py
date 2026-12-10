import csv
import os
from collections import Counter
from collections.abc import Callable

import numpy as np

from config import ACTION_COUNT, BASELINE_EPISODES, EVAL_SEED, LEVEL_PATHS, RUNS_DIR
from snake_env import SnakeEnv
from state import area_view, build_state, move_view

Policy = Callable[[np.ndarray, np.random.Generator], int]
BLOCKED, CLOSER = 0, 1
BASELINES_CSV = os.path.join(RUNS_DIR, "baselines.csv")
BASELINE_EPISODES_CSV = os.path.join(RUNS_DIR, "baselines_episodios.csv")
SUMMARY_FIELDS = ["policy", "level", "win_rate", "reasons"]
EPISODE_FIELDS = ["policy", "level", "seed", "reason", "steps", "apples"]


def random_policy(state: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.integers(ACTION_COUNT))


def roomy_actions(state: np.ndarray, free: list[int]) -> list[int]:
    return [action for action in free if area_view(state)[action] >= 1.0]


def heuristic_policy(state: np.ndarray, rng: np.random.Generator) -> int:
    moves = move_view(state)
    free = [action for action in range(ACTION_COUNT) if moves[action, BLOCKED] == 0]
    roomy = roomy_actions(state, free)
    closer = [action for action in roomy if moves[action, CLOSER] == 1]
    return (closer or roomy or free or [0])[0]


def run_episode(env: SnakeEnv, policy: Policy, seed: int, rng: np.random.Generator) -> dict:
    env.reset(seed)
    done = truncated = False
    steps, reason = 0, ""
    while not (done or truncated):
        _, done, truncated, reason = env.step(policy(build_state(env), rng))
        steps += 1
    return {"level": env.level_id, "seed": seed, "reason": reason, "steps": steps, "apples": env.apples_eaten}


def play_episodes(level_path: str, policy: Policy, episodes: int) -> list[dict]:
    env, rng = SnakeEnv(level_path), np.random.default_rng(EVAL_SEED)
    return [run_episode(env, policy, EVAL_SEED + index, rng) for index in range(episodes)]


def win_rate(reasons: Counter) -> float:
    return reasons["win"] / sum(reasons.values())


def summary_row(name: str, level_path: str, results: list[dict]) -> dict:
    reasons = Counter(result["reason"] for result in results)
    return {"policy": name, "level": level_path, "win_rate": win_rate(reasons), "reasons": dict(reasons)}


def measure(policies: dict[str, Policy], episodes: int) -> tuple[list[dict], list[dict]]:
    summaries, episode_rows = [], []
    for name, policy in policies.items():
        for level_path in LEVEL_PATHS:
            results = play_episodes(level_path, policy, episodes)
            summaries.append(summary_row(name, level_path, results))
            episode_rows.extend({"policy": name, **result} for result in results)
    return summaries, episode_rows


def print_table(rows: list[dict]) -> None:
    print(f"{'policy':<10} {'level':<22} {'win_rate':>8}  reasons")
    for row in rows:
        print(f"{row['policy']:<10} {row['level']:<22} {row['win_rate']:>8.3f}  {row['reasons']}")


def save_csv(rows: list[dict], path: str, fields: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    summaries, episode_rows = measure({"random": random_policy, "heuristic": heuristic_policy}, BASELINE_EPISODES)
    print_table(summaries)
    save_csv(summaries, BASELINES_CSV, SUMMARY_FIELDS)
    save_csv(episode_rows, BASELINE_EPISODES_CSV, EPISODE_FIELDS)


if __name__ == "__main__":
    main()
