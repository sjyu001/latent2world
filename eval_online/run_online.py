"""AndroidWorld runner for the online evaluation: M3A with (latent) or without (base) the latent world-action judge.

    PYTHONPATH=<AndroidWorld tree> python eval_online/run_online.py --agent base|latent --checkpoint_dir <run dir>

The agent LLM is an OpenAI-compatible endpoint (AW_LLM_* environment, llm.py); the latent agent also calls the
judge service (JUDGE_URL, CAND_K, GATE_CONF; m3a_latent_wam.py). Finished tasks are checkpointed and skipped on
re-run. Prints the success rate by difficulty over all tasks; a task that was not initialised (NaN) is a failure.
"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repository root (latent2world)

LEVELS = ("easy", "medium", "hard", "overall")


def is_nan(v):
    try:
        return v is None or math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def is_success(v):
    """Success = is_successful >= 1; NaN (environment not initialised) is a failure."""
    return (not is_nan(v)) and float(v) >= 1.0


def success_table(result, task_names, difficulty):
    """{level: (solved, total)} over `task_names`; `result` = {task: is_successful}, NaN or absent = failure."""
    table = {}
    for level in LEVELS:
        names = [t for t in task_names if level == "overall" or difficulty.get(t) == level]
        table[level] = (sum(is_success(result.get(t)) for t in names), len(names))
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, choices=("base", "latent"))
    ap.add_argument("--checkpoint_dir", required=True, help="run directory (one <task>_0.pkl.gz per task)")
    ap.add_argument("--tasks", default=None, help="comma-separated task names (default: all 116)")
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--perform_emulator_setup", action="store_true", help="first-time app setup of the emulator")
    ap.add_argument("--console_port", type=int, default=5554)
    ap.add_argument("--grpc_port", type=int, default=8554)
    ap.add_argument("--adb_path", default=os.environ.get("ADB_PATH") or shutil.which("adb") or "adb")
    args = ap.parse_args()

    import android_world
    from android_world import checkpointer as checkpointer_lib
    from android_world import registry as registry_lib
    from android_world import suite_utils
    from android_world.agents import m3a
    from android_world.env import env_launcher
    import llm
    import m3a_latent_wam

    env = env_launcher.load_and_setup_env(
        console_port=args.console_port, grpc_port=args.grpc_port,
        emulator_setup=args.perform_emulator_setup, adb_path=args.adb_path,
    )
    reg = registry_lib.TaskRegistry()
    suite = suite_utils.create_suite(
        reg.get_registry(family=reg.ANDROID_WORLD_FAMILY), n_task_combinations=1,
        seed=args.seed, tasks=args.tasks.split(",") if args.tasks else None,
    )
    suite.suite_family = reg.ANDROID_WORLD_FAMILY

    backbone = llm.OpenAICompatWrapper()
    agent = m3a.M3A(env, backbone) if args.agent == "base" else m3a_latent_wam.M3ALatentWAM(env, backbone)
    agent.name = args.agent
    agent.transition_pause = None

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    episodes = suite_utils.run(
        suite, agent,
        checkpointer=checkpointer_lib.IncrementalCheckpointer(args.checkpoint_dir),
        demo_mode=False,
    )
    env.close()

    meta = json.load(open(Path(android_world.__file__).parent / "task_metadata.json"))
    last = {e.get("task_template"): e for e in episodes}       # a task re-run after an error appears twice
    result = {t: e.get("is_successful") for t, e in last.items()}
    table = success_table(result, list(suite), {t["task_name"]: t["difficulty"] for t in meta})
    ran = [e for e in last.values() if not is_nan(e.get("is_successful"))]
    summary = {"agent": args.agent, "seed": args.seed,
               "success": {k: {"solved": s, "total": n} for k, (s, n) in table.items()},
               "not_initialised": len(suite) - len(ran),
               "mean_steps": sum(float(e.get("episode_length") or 0) for e in ran) / max(len(ran), 1),
               "mean_run_time": sum(float(e.get("run_time") or 0) for e in ran) / max(len(ran), 1),
               "llm_usage": dict(backbone.totals), "gate": getattr(agent, "stats", None)}
    (Path(args.checkpoint_dir) / "SR_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[run_online] agent={args.agent} seed={args.seed}")
    for level in LEVELS:
        s, n = table[level]
        print(f"  {level:8s} {100.0 * s / max(n, 1):6.2f} %  ({s}/{n})")
    print(f"  not initialised (NaN, counted as failures): {summary['not_initialised']}"
          f" | mean steps {summary['mean_steps']:.2f} | mean run time {summary['mean_run_time']:.1f} s")


if __name__ == "__main__":
    main()
