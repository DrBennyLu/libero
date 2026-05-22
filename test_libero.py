import os

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

benchmark_dict = benchmark.get_benchmark_dict()
task_suite_name = "libero_object"
task_suite = benchmark_dict[task_suite_name]()

task_id = 0
task = task_suite.get_task(task_id)
task_name = task.name
task_description = task.language
task_bddl_file = os.path.join(
    get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
)
print(
    f"[info] retrieving task {task_id} from suite {task_suite_name}, the "
    f"language instruction is {task_description}, and the bddl file is {task_bddl_file}"
)

env_args = {
    "bddl_file_name": task_bddl_file,
    "camera_heights": 128,
    "camera_widths": 128,
}
env = OffScreenRenderEnv(**env_args)
env.seed(0)
env.reset()
init_states = task_suite.get_task_init_states(task_id)
init_state_id = 0
obs = env.set_init_state(init_states[init_state_id])

dummy_action = [0.0] * 7
print(f"[info] obs keys after set_init_state: {sorted(obs.keys())}")
for step in range(10):
    obs, reward, done, info = env.step(dummy_action)
    if step == 9:
        print(
            f"[info] final step={step + 1}, reward={reward}, done={done}, "
            f"agentview shape={obs['agentview_image'].shape}"
        )
env.close()
print("[info] smoke test passed")
