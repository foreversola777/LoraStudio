from __future__ import annotations

import json
import os
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import tomlkit

from ..schemas import ProjectRecord, TrainingStartRequest, TrainingStatus, utc_now
from ..storage import load_settings, save_project
from .model_catalog import resolve_model_reference


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class _TrainingJob:
    project_id: str
    project_root: Path
    status: str = "idle"
    message: str | None = None
    command: list[str] = field(default_factory=list)
    output_dir: str | None = None
    dataset_config_path: str | None = None
    log_path: str | None = None
    produced_files: list[str] = field(default_factory=list)
    latest_log_lines: deque[str] = field(default_factory=lambda: deque(maxlen=200))
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    process: subprocess.Popen[str] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self) -> TrainingStatus:
        with self.lock:
            return TrainingStatus(
                project_id=self.project_id,
                status=self.status,  # type: ignore[arg-type]
                message=self.message,
                command=list(self.command),
                output_dir=self.output_dir,
                dataset_config_path=self.dataset_config_path,
                log_path=self.log_path,
                produced_files=list(self.produced_files),
                latest_log_lines=list(self.latest_log_lines),
                started_at=self.started_at,
                finished_at=self.finished_at,
                exit_code=self.exit_code,
            )


class TrainingService:
    def __init__(self) -> None:
        self._jobs: dict[str, _TrainingJob] = {}
        self._jobs_lock = threading.Lock()

    def _get_or_create_job(self, project: ProjectRecord) -> _TrainingJob:
        with self._jobs_lock:
            job = self._jobs.get(project.id)
            if job is None:
                job = _TrainingJob(project_id=project.id, project_root=Path(project.paths["project_root"]))
                self._jobs[project.id] = job
            return job

    def get_status(self, project: ProjectRecord) -> TrainingStatus:
        return self._get_or_create_job(project).snapshot()

    def _dataset_config_document(self, project: ProjectRecord, request: TrainingStartRequest) -> tomlkit.TOMLDocument:
        document = tomlkit.document()
        general = tomlkit.table()
        general["caption_extension"] = ".txt"
        general["shuffle_caption"] = request.shuffle_caption
        general["keep_tokens"] = max(0, request.keep_tokens)
        document["general"] = general

        dataset = tomlkit.table()
        dataset["resolution"] = [request.resolution, request.resolution]
        dataset["batch_size"] = max(1, request.batch_size)
        dataset["enable_bucket"] = True
        dataset["bucket_no_upscale"] = False
        dataset["bucket_reso_steps"] = 64
        dataset["min_bucket_reso"] = 512
        dataset["max_bucket_reso"] = min(max(request.resolution * 2, 1024), 2048)

        subset = tomlkit.table()
        subset["image_dir"] = project.paths["dataset_dir"]
        subset["caption_extension"] = ".txt"
        subset["num_repeats"] = max(1, request.num_repeats)
        subset["class_tokens"] = project.trigger_word

        dataset["subsets"] = tomlkit.aot()
        dataset["subsets"].append(subset)

        document["datasets"] = tomlkit.aot()
        document["datasets"].append(dataset)
        return document

    def _build_command(self, project: ProjectRecord, request: TrainingStartRequest, dataset_config_path: Path, output_dir: Path) -> list[str]:
        settings = load_settings()
        python_exe = Path(settings.local_venv_python_path)
        if not python_exe.exists():
            raise ValueError(f"Local backend Python was not found: {python_exe}")

        sdxl_script = Path(settings.sd_scripts_root) / "sdxl_train_network.py"
        if not sdxl_script.exists():
            raise ValueError(f"sd-scripts SDXL training script was not found: {sdxl_script}")

        save_precision = "float" if request.mixed_precision == "no" else request.mixed_precision
        base_model = resolve_model_reference(request.base_model or settings.txt2img_model_id)

        command = [
            str(python_exe),
            str(sdxl_script),
            "--pretrained_model_name_or_path",
            base_model,
            "--dataset_config",
            str(dataset_config_path),
            "--output_dir",
            str(output_dir),
            "--output_name",
            project.slug,
            "--save_model_as",
            "safetensors",
            "--save_precision",
            save_precision,
            "--train_batch_size",
            str(max(1, request.batch_size)),
            "--max_train_epochs",
            str(max(1, request.epochs)),
            "--save_every_n_epochs",
            str(max(1, request.save_every_n_epochs)),
            "--network_module",
            "networks.lora",
            "--network_dim",
            str(max(1, request.network_dim)),
            "--network_alpha",
            str(max(1, request.network_alpha)),
            "--optimizer_type",
            request.optimizer_type,
            "--learning_rate",
            str(request.learning_rate),
            "--lr_scheduler",
            request.lr_scheduler,
            "--resolution",
            f"{request.resolution},{request.resolution}",
            "--caption_extension",
            ".txt",
            "--max_token_length",
            str(request.max_token_length),
            "--seed",
            str(request.seed),
        ]

        if request.lr_warmup_steps > 0:
            command.extend(["--lr_warmup_steps", str(request.lr_warmup_steps)])
        if request.clip_skip > 0:
            command.extend(["--clip_skip", str(request.clip_skip)])
        if request.min_snr_gamma > 0:
            command.extend(["--min_snr_gamma", str(request.min_snr_gamma)])
        if request.noise_offset > 0:
            command.extend(["--noise_offset", str(request.noise_offset)])
        if request.mixed_precision != "no":
            command.extend(["--mixed_precision", request.mixed_precision])
        if request.train_unet_only:
            command.append("--network_train_unet_only")
        if request.cache_latents:
            command.append("--cache_latents")
        if request.cache_latents_to_disk:
            command.append("--cache_latents_to_disk")
        if request.cache_text_encoder_outputs:
            command.append("--cache_text_encoder_outputs")
        if request.cache_text_encoder_outputs_to_disk:
            command.append("--cache_text_encoder_outputs_to_disk")
        if request.gradient_checkpointing:
            command.append("--gradient_checkpointing")
        if request.sdpa:
            command.append("--sdpa")

        # Prodigy-specific optimizer args
        if request.optimizer_type.lower() == "prodigy":
            command.extend([
                "--optimizer_args",
                "decouple=True",
                "weight_decay=0.01",
                "d_coef=0.8",
                "use_bias_correction=True",
                "safeguard_warmup=True",
                "betas=(0.9,0.99)",
            ])

        return command

    def start(self, project: ProjectRecord, request: TrainingStartRequest) -> TrainingStatus:
        job = self._get_or_create_job(project)
        with job.lock:
            if job.process is not None and job.process.poll() is None:
                raise ValueError("Training is already running for this project.")

        dataset_dir = Path(project.paths["dataset_dir"])
        dataset_images = [path for path in dataset_dir.iterdir() if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES]
        if not dataset_images:
            raise ValueError("Dataset is empty. Add at least one dataset image before training.")

        settings = load_settings()
        output_dir = Path(request.output_dir) if request.output_dir else Path(settings.training_output_root) / project.slug
        output_dir.mkdir(parents=True, exist_ok=True)

        training_dir = Path(project.paths["training_dir"])
        training_dir.mkdir(parents=True, exist_ok=True)
        dataset_config_path = training_dir / "dataset_config.toml"
        dataset_config_path.write_text(
            tomlkit.dumps(self._dataset_config_document(project, request)),
            encoding="utf-8",
        )

        request_path = training_dir / "training_request.json"
        request_path.write_text(json.dumps(request.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")

        command = self._build_command(project, request, dataset_config_path, output_dir)
        log_path = training_dir / f"train_{project.slug}.log"

        environment = os.environ.copy()
        environment["HF_HOME"] = settings.huggingface_cache_root
        environment["TRANSFORMERS_CACHE"] = settings.huggingface_cache_root
        environment["TORCH_HOME"] = settings.torch_cache_root
        environment["PIP_CACHE_DIR"] = str(Path(settings.cache_root) / "pip")
        environment["PYTHONUTF8"] = "1"

        with job.lock:
            job.status = "starting"
            job.message = "Launching sd-scripts training..."
            job.command = command
            job.output_dir = str(output_dir.resolve())
            job.dataset_config_path = str(dataset_config_path.resolve())
            job.log_path = str(log_path.resolve())
            job.produced_files = []
            job.latest_log_lines.clear()
            job.started_at = utc_now()
            job.finished_at = None
            job.exit_code = None

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        process = subprocess.Popen(
            command,
            cwd=settings.sd_scripts_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=environment,
            creationflags=creationflags,
        )

        with job.lock:
            job.process = process
            job.status = "running"
            job.message = "sd-scripts training is running."

        updated_project = project.model_copy(update={"status": "training"})
        save_project(updated_project)

        thread = threading.Thread(
            target=self._watch_process,
            args=(job, project, process, log_path, output_dir),
            daemon=True,
        )
        thread.start()
        return job.snapshot()

    def _watch_process(
        self,
        job: _TrainingJob,
        project: ProjectRecord,
        process: subprocess.Popen[str],
        log_path: Path,
        output_dir: Path,
    ) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            if process.stdout is not None:
                for line in process.stdout:
                    normalized = line.rstrip()
                    log_file.write(line)
                    log_file.flush()
                    with job.lock:
                        job.latest_log_lines.append(normalized)

        exit_code = process.wait()
        produced_files = sorted(str(path.resolve()) for path in output_dir.glob("*.safetensors"))

        with job.lock:
            job.process = None
            job.exit_code = exit_code
            job.produced_files = produced_files
            job.finished_at = utc_now()
            if exit_code == 0:
                job.status = "succeeded"
                job.message = "Training completed."
            else:
                job.status = "failed"
                job.message = f"Training exited with code {exit_code}."

        if exit_code == 0:
            save_project(project.model_copy(update={"status": "completed"}))


training_service = TrainingService()

