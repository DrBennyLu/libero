#!/usr/bin/env python3
"""Smoke test all libero_object tasks: reset, set_init_state, and zero-action steps."""

import argparse
import os
import sys
import traceback

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def run_smoke_test(num_steps: int = 10, task_ids=None, verbose: bool = True):
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict["libero_object"]()
    num_tasks = task_suite.get_num_tasks()
    if task_ids is None:
        task_ids = list(range(num_tasks))

    passed = 0
    failed = []

    for task_id in task_ids:
        task = task_suite.get_task(task_id)
        task_bddl_file = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        env = None
        try:
            env = OffScreenRenderEnv(
                bddl_file_name=task_bddl_file,
                camera_heights=128,
                camera_widths=128,
            )
            env.seed(0)
            env.reset()
            init_states = task_suite.get_task_init_states(task_id)
            obs = env.set_init_state(init_states[0])
            dummy_action = [0.0] * 7
            for _ in range(num_steps):
                obs, reward, done, info = env.step(dummy_action)
            if verbose:
                print(
                    f"[PASS] task_id={task_id} name={task.name} "
                    f"instruction={task.language!r} obs_keys={sorted(obs.keys())}"
                )
            passed += 1
        except Exception as exc:
            failed.append((task_id, task.name, str(exc)))
            if verbose:
                print(f"[FAIL] task_id={task_id} name={task.name}: {exc}")
                traceback.print_exc()
        finally:
            if env is not None:
                env.close()

    print(f"\nSummary: {passed}/{len(task_ids)} tasks passed")
    if failed:
        print("Failed tasks:")
        for task_id, name, err in failed:
            print(f"  - task_id={task_id} ({name}): {err}")
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description="Smoke test libero_object tasks")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument(
        "--task-ids",
        type=int,
        nargs="*",
        default=None,
        help="Optional subset of task ids (default: all)",
    )
    args = parser.parse_args()
    sys.exit(run_smoke_test(num_steps=args.num_steps, task_ids=args.task_ids))


if __name__ == "__main__":
    main()
