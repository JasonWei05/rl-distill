#!/usr/bin/env python3
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch rl-distill jobs on ScaleTrain.

This mirrors the lightweight launcher pattern used by SkyRL/slime: it creates a
temporary k8s-preset job config, then calls `scale-train train` with the local
build manifest and remote run environment.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

JOB_CONFIG = {
    "job_type": "k8s-preset",
    "preset_instance_type": None,
    "num_instances": None,
    "job_name": None,
    "image": "${image}",
    "team": None,
    "product": None,
    "allow_borrowing": None,
    "priority": None,
    "active_deadline_seconds": None,
    "command": None,
}


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            values[key] = value
    return values


def _parse_env_vars(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    parts = raw.split(",")
    merged: list[str] = []
    for part in parts:
        if "=" in part:
            merged.append(part)
        elif merged:
            merged[-1] += "," + part
    values = {}
    for item in merged:
        key, value = item.split("=", 1)
        values[key] = value
    return values


def _redacted(command: list[str], secret_keys: set[str]) -> list[str]:
    rendered = []
    for item in command:
        if "=" in item and item.split("=", 1)[0] in secret_keys:
            rendered.append(f"{item.split('=', 1)[0]}=<redacted>")
        else:
            rendered.append(item)
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", choices=["eks", "gke", "local"], default="eks")
    parser.add_argument(
        "--build-env",
        choices=["local", "remote"],
        default="local",
        help="Build locally or submit the Docker context to ScaleTrain's remote image builder",
    )
    parser.add_argument("--n-instances", type=int, default=2)
    parser.add_argument(
        "--gpus-per-instance",
        type=int,
        choices=[1, 2, 4, 8],
        default=8,
        help="GPUs per instance; <8 uses the fractional presets (p5.48xlarge:N / a3.megagpu.8g:N)",
    )
    parser.add_argument("--team", default="egp")
    parser.add_argument("--product", default="train.enterprise_rlvr")
    parser.add_argument("--job-name", default="rl-distill")
    parser.add_argument("--priority", choices=["normal", "high"], default="high")
    parser.add_argument("--allow-borrowing", action="store_true")
    parser.add_argument("--active-deadline-hours", type=int, default=240)
    parser.add_argument("--build-config-key", default="train-rl-distill")
    parser.add_argument(
        "--image",
        default=None,
        help="Existing remote image URI; skips the local build and push when supplied",
    )
    parser.add_argument("--build-manifest-path", default="st_config/build_manifest.yaml")
    parser.add_argument("--env-build-values-path", default="st_config/.env.build.values")
    parser.add_argument("--run-file", default="run_gemma4_pt_deepscaler_4of4strict_rl.sh")
    parser.add_argument("--container-project-root", default="/workspace/rl-distill")
    parser.add_argument("--env-vars", default=None)
    parser.add_argument(
        "--code-s3-uri",
        default=None,
        help="git-archive tarball of the commit to run (s3://...). The job command first unpacks it over the container "
             "project root, so a pre-built --image can run a run-file that did not exist when the image was built.",
    )
    parser.add_argument("--dotenv", default="../../.env")
    parser.add_argument("--dotenv-keys", default="HF_TOKEN,WANDB_API_KEY,WANDB_BASE_URL")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated ScaleTrain command without launching",
    )
    args = parser.parse_args()

    # scale-train's ECR build/push uses botocore, which errors with NoRegionError unless a region
    # is on the env (the default AWS profile here has no region). The ECR registry is us-west-2.
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")
    os.environ.setdefault("AWS_REGION", "us-west-2")
    # --build-env remote uploads the Docker context to s3://scale-ml; the bare EC2 instance role cannot write
    # there (AccessDenied on CreateMultipartUpload, 2026-09-07). Use the ml-worker profile when one is configured.
    if "AWS_PROFILE" not in os.environ:
        try:
            profiles = subprocess.run(["aws", "configure", "list-profiles"], capture_output=True, text=True, check=False).stdout.split()
        except OSError:
            profiles = []
        if "ml-worker" in profiles:
            os.environ["AWS_PROFILE"] = "ml-worker"

    here = Path(__file__).resolve().parent
    build_manifest = (here / args.build_manifest_path).resolve()
    env_build_values = (here / args.env_build_values_path).resolve()
    project_root = here.parents[1]
    if args.run_file.startswith("/"):
        local_run_file = Path(args.run_file).resolve()
    else:
        local_run_file = (here / args.run_file).resolve()

    env = _parse_env_vars(args.env_vars)
    dotenv_path = (here / args.dotenv).resolve()
    dotenv = _parse_env_file(dotenv_path)
    dotenv_keys = {key.strip() for key in args.dotenv_keys.split(",") if key.strip()}
    for key in dotenv_keys:
        if key in dotenv and key not in env:
            env[key] = dotenv[key]
    # Workspace preference for new runs; retries keep their recorded entity so
    # changing the default cannot split an existing W&B history.
    wandb_defaults_path = project_root / ".scale_train_supervisors/wandb_defaults.json"
    if "WANDB_ENTITY" not in env and wandb_defaults_path.exists():
        wandb_defaults = json.loads(wandb_defaults_path.read_text())
        env["WANDB_ENTITY"] = wandb_defaults.get("existing_run_entities", {}).get(
            env.get("WANDB_RUN_ID"), wandb_defaults["entity"]
        )
    env.setdefault("SCALE_CLUSTER", args.cluster)
    env.setdefault("NNODES", str(args.n_instances))

    if args.cluster == "local":
        if args.n_instances != 1:
            raise SystemExit("--cluster local requires --n-instances 1")
        instance_type = "p5.48xlarge"
        run_env = "local"
    elif args.cluster == "gke":
        instance_type = "a3.megagpu.8g"
        run_env = "remote"
    else:
        instance_type = "p5.48xlarge"
        run_env = "remote"

    if args.gpus_per_instance != 8:
        if args.n_instances != 1:
            raise SystemExit("fractional-GPU presets are single-instance; use --n-instances 1")
        instance_type = f"{instance_type}:{args.gpus_per_instance}"

    if run_env == "remote":
        try:
            run_relpath = local_run_file.relative_to(project_root)
        except ValueError as exc:
            raise SystemExit(f"--run-file must be inside {project_root} for remote launches: {local_run_file}") from exc
        run_file = str(Path(args.container_project_root) / run_relpath)
    else:
        run_file = str(local_run_file)

    if args.code_s3_uri:
        env.setdefault("CODE_S3_URI", args.code_s3_uri)
        # The pod runs this in a login shell that drops the image PATH (no `aws` on PATH): use the image's
        # FSDP2 venv binary (setup_env.sh installs awscli there) and /bin/tar by absolute path. No `$` anywhere.
        aws_bin = f"{args.container_project_root}/.venv/bin/aws"
        bootstrap = (
            f"{aws_bin} s3 cp --only-show-errors {args.code_s3_uri} /tmp/rl-distill-code.tar.gz"
            f" && /bin/tar -xzf /tmp/rl-distill-code.tar.gz --unlink-first --recursive-unlink -C {args.container_project_root}"
            f" && echo CODE_BOOTSTRAPPED"   # no '$(...)': the job config is rendered through string.Template
            f" && exec bash {run_file}"
        )
        command = ["sudo", "-E"] + [f"{key}={value}" for key, value in sorted(env.items())] + ["bash", "-c", bootstrap]
    else:
        command = ["sudo", "-E"] + [f"{key}={value}" for key, value in sorted(env.items())] + ["bash", run_file]
    secret_keys = dotenv_keys | {
        key for key in env if key.upper().endswith(("_TOKEN", "_API_KEY", "_SECRET", "_PASSWORD"))
    }

    user = os.getenv("USER", "unknown")
    start = datetime.now().replace(microsecond=0).strftime("%y-%m-%d-%H-%M-%S")
    tmp_dir = Path.home() / "tmp_st_job_configs_rl_distill"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    job_config_path = tmp_dir / f"rl_distill_st_job_config_{start}_{os.getpid()}.yaml"

    job = JOB_CONFIG.copy()
    job.update(
        {
            "preset_instance_type": instance_type,
            "num_instances": args.n_instances,
            "job_name": f"{args.job_name}-{user}"[:32].rstrip("-"),
            "team": args.team,
            "product": args.product,
            "command": command,
            "priority": args.priority,
            "allow_borrowing": args.allow_borrowing,
            "active_deadline_seconds": args.active_deadline_hours * 3600,
        }
    )

    with job_config_path.open("w") as f:
        yaml.safe_dump(job, f, default_flow_style=False)
    # The rendered job command includes runtime credentials loaded from the
    # dotenv file. Keep the short-lived config private until the launcher
    # removes it in its finally block.
    job_config_path.chmod(0o600)

    print(f"build_manifest: {build_manifest}")
    print(f"env_build_values: {env_build_values}")
    print(f"job_config: {job_config_path}")
    print(f"command: {_redacted(command, secret_keys)}")

    launch_cmd = [
        "scale-train",
        "train",
        "--build-env",
        args.build_env,
        "--run-env",
        run_env,
        "--build-manifest-path",
        str(build_manifest),
        "--job-config-path",
        str(job_config_path),
        "--build-config-key",
        args.build_config_key,
        "--env-build-values-path",
        str(env_build_values),
    ]
    if args.image:
        launch_cmd.extend(["--image", args.image])
    print(launch_cmd)

    if args.dry_run:
        print("dry-run: not launching ScaleTrain job")
        try:
            job_config_path.unlink()
        except FileNotFoundError:
            pass
        return

    try:
        subprocess.run(launch_cmd, check=True)
    finally:
        try:
            job_config_path.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
