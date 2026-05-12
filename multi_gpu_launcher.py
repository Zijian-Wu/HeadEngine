import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch one HeadEngine worker per local GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
        epilog=(
            "Arguments not recognized by this launcher are forwarded to "
            "run_headengine.py. Use '--' before forwarded arguments for clarity, "
            "for example: python multi_gpu_launcher.py 0 -- --vis-mesh"
        ),
    )
    parser.add_argument("node", type=non_negative_int, help="Node index.")
    parser.add_argument(
        "--num-gpus",
        type=positive_int,
        default=int(os.environ.get("NUM_GPUS", 8)),
        help="Number of GPU workers to launch. Can also be set with NUM_GPUS.",
    )
    parser.add_argument(
        "--start-delay",
        type=float,
        default=float(os.environ.get("START_DELAY", 2)),
        help="Delay in seconds between worker launches. Can also be set with START_DELAY.",
    )
    parser.add_argument(
        "--log-dir",
        default=os.environ.get("LOG_DIR", "data_pool/log"),
        help="Directory for per-worker logs. Can also be set with LOG_DIR.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print worker commands without launching them.",
    )
    args, headengine_args = parser.parse_known_args()
    if args.start_delay < 0:
        parser.error("--start-delay must be non-negative")
    if headengine_args and headengine_args[0] == "--":
        headengine_args = headengine_args[1:]
    args.headengine_args = headengine_args
    return args


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def worker_log_file(log_dir: Path, node: int, local_rank: int) -> Path:
    return log_dir / f"node_{node}_rank_{local_rank}.log"


def worker_command(args: argparse.Namespace, local_rank: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        "run_headengine.py",
        "--node",
        str(args.node),
        "--local-rank",
        str(local_rank),
        *args.headengine_args,
    ]


def print_summary(args: argparse.Namespace, log_dir: Path):
    print(f"Log directory: {log_dir}")
    print(f"Node: {args.node}")
    print(f"GPU workers: {args.num_gpus}")
    print(f"Start delay: {args.start_delay}s")
    if args.headengine_args:
        print(f"Forwarded args: {' '.join(args.headengine_args)}")


def start_worker(args: argparse.Namespace, local_rank: int, log_file: Path) -> tuple[subprocess.Popen, threading.Thread]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(local_rank)
    cmd = worker_command(args, local_rank)
    log_handle = log_file.open("w", buffering=1)

    print(f"Starting worker local_rank={local_rank}; log={log_file}")
    process = subprocess.Popen(
        cmd,
        cwd=repo_root(),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    process.log_handle = log_handle  # type: ignore[attr-defined]
    reader = threading.Thread(
        target=stream_worker_output,
        args=(process, local_rank),
        daemon=True,
    )
    reader.start()
    return process, reader


def stream_worker_output(process: subprocess.Popen, local_rank: int):
    assert process.stdout is not None
    log_handle = process.log_handle  # type: ignore[attr-defined]
    prefix = f"[rank {local_rank}] "
    for line in process.stdout:
        print(prefix + line, end="")
        log_handle.write(line)


def stop_workers(processes: list[tuple[int, subprocess.Popen]]):
    running = [(rank, proc) for rank, proc in processes if proc.poll() is None]
    if not running:
        return
    print(f"Stopping {len(running)} running worker(s)...", file=sys.stderr)
    for _, proc in running:
        proc.terminate()
    time.sleep(2)
    for _, proc in running:
        if proc.poll() is None:
            proc.kill()


def close_logs(processes: list[tuple[int, subprocess.Popen]]):
    for _, proc in processes:
        log_handle = getattr(proc, "log_handle", None)
        if log_handle is not None:
            log_handle.close()


def main() -> int:
    args = parse_args()
    os.chdir(repo_root())

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print_summary(args, log_dir)

    commands = [
        (local_rank, worker_log_file(log_dir, args.node, local_rank), worker_command(args, local_rank))
        for local_rank in range(args.num_gpus)
    ]
    if args.dry_run:
        for local_rank, log_file, cmd in commands:
            print(f"[dry-run] local_rank={local_rank} CUDA_VISIBLE_DEVICES={local_rank} log={log_file}")
            print(f"[dry-run] {' '.join(cmd)}")
        return 0

    processes: list[tuple[int, subprocess.Popen]] = []
    readers: list[threading.Thread] = []

    def handle_signal(signum, _frame):
        print(f"Received signal {signum}.", file=sys.stderr)
        stop_workers(processes)
        close_logs(processes)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        print("Launching HeadEngine workers...")
        for local_rank, log_file, _cmd in commands:
            proc, reader = start_worker(args, local_rank, log_file)
            processes.append((local_rank, proc))
            readers.append(reader)
            if local_rank != args.num_gpus - 1:
                time.sleep(args.start_delay)

        exit_code = 0
        for local_rank, proc in processes:
            rc = proc.wait()
            if rc != 0:
                exit_code = 1
                print(f"Worker local_rank={local_rank} failed with exit code {rc}.", file=sys.stderr)

        for reader in readers:
            reader.join(timeout=5)

        if exit_code == 0:
            print("All workers completed successfully.")
        else:
            print(f"At least one worker failed. Check logs under {log_dir}.", file=sys.stderr)
        return exit_code
    finally:
        close_logs(processes)


if __name__ == "__main__":
    raise SystemExit(main())
