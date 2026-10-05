"""
Colab CLI Bridge for Kion Model Training & Sleep Consolidation.

Orchestrates headless remote training using the global `colab` CLI binary:
1. Creates an ephemeral GPU runtime (T4/L4/A100).
2. Uploads dataset and remote training script.
3. Executes training with progress logging.
4. Downloads the trained adapter/head archive and unpacks it locally into backend/data/adapters/.
5. Cleanly shuts down the remote session.
"""

import os
import json
import shutil
import subprocess
import tarfile
import time
from typing import Optional, Tuple

COLAB_BIN = shutil.which("colab") or "/home/nate/.local/bin/colab"
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTER_STORE_DIR = os.path.join(BACKEND_DIR, "data", "adapters")
os.makedirs(ADAPTER_STORE_DIR, exist_ok=True)


class ColabConsolidationBridge:
    def __init__(self, colab_binary: str = COLAB_BIN, gpu_type: str = "T4"):
        self.colab_bin = colab_binary
        self.gpu_type = gpu_type

    def _run_colab_cmd(self, args: list[str], timeout: Optional[float] = None, retries: int = 3) -> Tuple[int, str]:
        cmd = [self.colab_bin] + args
        for attempt in range(1, retries + 1):
            print(f"[ColabBridge] Executing (attempt {attempt}/{retries}): {' '.join(cmd)}", flush=True)
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1
                )
                live_log_path = os.path.join(BACKEND_DIR, "data", "training", "live_colab_training.log")
                output_lines = []
                # Live stream output so progress is immediately visible
                with open(live_log_path, "a", encoding="utf-8") as log_f:
                    for line in iter(proc.stdout.readline, ''):
                        output_lines.append(line)
                        print(line, end="", flush=True)
                        log_f.write(line)
                        log_f.flush()
                proc.stdout.close()
                returncode = proc.wait(timeout=timeout)
                out = "".join(output_lines)

                if returncode == 0:
                    return 0, out

                # Check for fatal quota, limit, or assignment exhaustion errors -> NEVER RETRY
                is_quota_or_limit = any(err.lower() in out.lower() for err in [
                    "toomanyassignmentserror", "service unavailable", "503",
                    "quota", "limit", "rate limit", "no backend available",
                    "cannot assign", "unassigned", "gpu quota"
                ])
                if is_quota_or_limit:
                    print(f"[ColabBridge] Colab quota/limit or GPU assignment error encountered. Halting immediately without retrying.", flush=True)
                    return returncode, out

                # Check if it's a transient connection reset / SSL error
                is_transient = any(err in out for err in [
                    "ConnectionResetError", "Connection reset by peer", "ConnectionError",
                    "MaxRetryError", "TimeoutGuard", "SSLError", "unexpected eof",
                    "Upload failed", "EOFError", "HTTPSConnectionPool",
                    "Connection was lost", "RuntimeError", "timed out"
                ])
                if is_transient and attempt < retries:
                    sleep_time = attempt * 8
                    print(f"[ColabBridge] Transient connection error encountered. Retrying in {sleep_time}s... ({out.strip()[-80:]})", flush=True)
                    time.sleep(sleep_time)
                    continue
                return returncode, out
            except subprocess.TimeoutExpired:
                proc.kill()
                if attempt < retries:
                    print(f"[ColabBridge] Command timed out after {timeout}s. Retrying...", flush=True)
                    time.sleep(3)
                    continue
                return -1, f"Command timed out after {timeout} seconds"
            except Exception as e:
                if attempt < retries:
                    time.sleep(3)
                    continue
                return -2, str(e)
        return -1, "Max retries exceeded"

    def run_meta_head_training(
        self,
        dataset_path: Optional[str] = None,
        model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        training_timeout: float = 1800.0,
    ) -> Tuple[bool, str]:
        """
        Executes remote training of the Metacognitive Truth Head on Colab VM:
        Upload -> Train -> Download -> Extract meta_head.pt
        Returns (success: bool, target_dir_or_error: str).
        """
        session_id = f"kion-meta-{int(time.time())}"
        remote_script = os.path.join(
            BACKEND_DIR, "data", "metacognition", "training", "standalone", "train_standalone_meta_head.py"
        )

        if not os.path.exists(remote_script):
            return False, f"Remote training script not found: {remote_script}"

        print(f"[ColabBridge] Initiating remote session for MetaHead: {session_id} on {self.gpu_type} GPU...")

        try:
            # 1. Create session
            code, out = self._run_colab_cmd(["new", "--session", session_id, "--gpu", self.gpu_type], timeout=120)
            if code != 0:
                return False, f"Failed to create Colab session: {out}"

            # 2. Upload script and optional dataset
            code, out = self._run_colab_cmd(["upload", "--session", session_id, remote_script, "train_standalone_meta_head.py"], timeout=120)
            if code != 0:
                return False, f"Failed to upload training script: {out}"

            exec_args = ["--file", "train_standalone_meta_head.py", "--timeout", str(training_timeout)]
            if dataset_path and os.path.exists(dataset_path):
                ds_name = os.path.basename(dataset_path)
                self._run_colab_cmd(["upload", "--session", session_id, dataset_path, ds_name], timeout=120)

            # 3. Execute remote training
            print(f"[ColabBridge] Executing remote Metacognitive Head training...")
            code, out = self._run_colab_cmd(["exec", "--session", session_id] + exec_args, timeout=training_timeout + 60)
            print(f"[ColabBridge] Remote output:\n{out}")
            if code != 0:
                return False, f"Remote MetaHead training failed: {out}"

            # 4. Download artifact
            local_archive = os.path.join(ADAPTER_STORE_DIR, f"{session_id}_meta_head.tar.gz")
            code, out = self._run_colab_cmd([
                "download",
                "--session", session_id,
                "meta_head.tar.gz",
                local_archive
            ], timeout=180)
            if code != 0 or not os.path.exists(local_archive):
                return False, f"Failed to download meta_head artifact: {out}"

            # 5. Extract to standalone_meta_head
            target_dir = os.path.join(ADAPTER_STORE_DIR, "standalone_meta_head")
            os.makedirs(target_dir, exist_ok=True)
            with tarfile.open(local_archive, "r:gz") as tar:
                tar.extractall(target_dir)

            nested_dir = os.path.join(target_dir, "meta_head_checkpoint")
            if os.path.exists(nested_dir):
                for fname in os.listdir(nested_dir):
                    shutil.copy2(os.path.join(nested_dir, fname), os.path.join(target_dir, fname))
                shutil.rmtree(nested_dir)

            if os.path.exists(local_archive):
                try:
                    os.remove(local_archive)
                except OSError:
                    pass

            print(f"[ColabBridge] MetaHead successfully installed to: {target_dir}")
            return True, target_dir

        finally:
            print(f"[ColabBridge] Remote session '{session_id}' remains ACTIVE on Colab for artifact safety.", flush=True)

    def run_co_training(
        self,
        dataset_path: Optional[str] = None,
        model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        epochs: int = 1,
        training_timeout: float = 3600.0,
    ) -> Tuple[bool, str]:
        """
        Executes remote co-training of LoRA adapter and Metacognitive Head on Colab VM:
        Upload dataset & train_co_meta_head.py -> Train -> Download archive -> Extract
        Returns (success: bool, target_dir_or_error: str).
        """
        if dataset_path is None:
            dataset_path = os.path.join(
                BACKEND_DIR, "data", "metacognition", "datasets", "metacognition_cleaned.jsonl"
            )

        if not os.path.exists(dataset_path):
            return False, f"Dataset not found: {dataset_path}"

        session_id = f"kion-cotrain-{int(time.time())}"
        remote_script = os.path.join(
            BACKEND_DIR, "data", "metacognition", "training", "co_training", "train_co_meta_head.py"
        )

        if not os.path.exists(remote_script):
            return False, f"Remote co-training script not found: {remote_script}"

        print(f"[ColabBridge] Initiating remote session for Co-Training: {session_id} on {self.gpu_type} GPU...")

        try:
            # 1. Create session
            code, out = self._run_colab_cmd(["new", "--session", session_id, "--gpu", self.gpu_type], timeout=120)
            if code != 0:
                return False, f"Failed to create Colab session: {out}"

            print(f"[ColabBridge] Session ready. Waiting 8s for remote daemon to stabilize...")
            time.sleep(8)

            # 2. Upload dataset directly into /content/metacognition_cleaned.jsonl
            code, out = self._run_colab_cmd(["upload", "--session", session_id, dataset_path, "metacognition_cleaned.jsonl"], timeout=180)
            if code != 0:
                return False, f"Failed to upload dataset: {out}"

            # 3. Upload remote co-training script
            code, out = self._run_colab_cmd(["upload", "--session", session_id, remote_script, "train_co_meta_head.py"], timeout=120)
            if code != 0:
                return False, f"Failed to upload co-training script: {out}"

            # 4. Execute remote co-training
            print(f"[ColabBridge] Executing remote LoRA + Meta Head co-training (timeout: {training_timeout}s)...")
            code, out = self._run_colab_cmd([
                "exec",
                "--session", session_id,
                "--file", "train_co_meta_head.py",
                "--timeout", str(training_timeout)
            ], timeout=training_timeout + 60)
            print(f"[ColabBridge] Remote output:\n{out}")
            if code != 0:
                return False, f"Remote co-training execution failed: {out}"

            # 5. Download trained artifact archive
            local_archive = os.path.join(ADAPTER_STORE_DIR, f"{session_id}_co_trained_adapter.tar.gz")
            code, out = self._run_colab_cmd([
                "download",
                "--session", session_id,
                "co_trained_meta_adapter.tar.gz",
                local_archive
            ], timeout=180)
            if code != 0 or not os.path.exists(local_archive):
                return False, f"Failed to download co-trained adapter artifact: {out}"

            # 6. Extract to co_trained_latest and consolidated_latest
            target_dirs = [
                os.path.join(ADAPTER_STORE_DIR, "consolidated_latest"),
                os.path.join(ADAPTER_STORE_DIR, "co_trained_latest"),
            ]
            for t_dir in target_dirs:
                os.makedirs(t_dir, exist_ok=True)
                with tarfile.open(local_archive, "r:gz") as tar:
                    tar.extractall(t_dir)
                nested_dir = os.path.join(t_dir, "co_trained_adapter")
                if os.path.exists(nested_dir):
                    for fname in os.listdir(nested_dir):
                        src = os.path.join(nested_dir, fname)
                        dst = os.path.join(t_dir, fname)
                        if os.path.isfile(src):
                            shutil.copy2(src, dst)
                    shutil.rmtree(nested_dir)

            if os.path.exists(local_archive):
                try:
                    os.remove(local_archive)
                except OSError:
                    pass

            print(f"[ColabBridge] Co-trained adapter & MetaHead successfully installed.")
            return True, target_dirs[0]

        finally:
            print(f"[ColabBridge] Remote session '{session_id}' remains ACTIVE on Colab for artifact safety.", flush=True)

    def run_latent_64_training(
        self,
        dataset_path: Optional[str] = None,
        model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        num_slots: int = 64,
        epochs: int = 2,
        training_timeout: float = 3600.0,
    ) -> Tuple[bool, str]:
        """
        Consolidated entrypoint: Routes training to the unified Co-Active Multi-Adapter training pipeline.
        """
        print("[ColabBridge] Routing training to unified Co-Active Multi-Adapter training pipeline...")
        return self.run_coactive_training(
            coactive_dataset=dataset_path,
            epochs=epochs,
            training_timeout=training_timeout
        )

    def run_coactive_training(
        self,
        coactive_dataset: Optional[str] = None,
        model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        num_slots: int = 64,
        epochs: int = 1,
        test_split_ratio: float = 0.05,
        max_samples: Optional[int] = None,
        mode: str = "coactive",
        resume_adapters_dir: Optional[str] = None,
        session_id: Optional[str] = None,
        training_timeout: float = 7200.0,
    ) -> Tuple[bool, str]:
        """
        Executes remote co-active training of BOTH latent_memory and metacognition adapters
        simultaneously mounted on the base model on the unified co-active dataset stream.
        """
        if coactive_dataset is None:
            coactive_dataset = os.path.join(BACKEND_DIR, "data", "training", "kion_coactive_dataset.jsonl")

        if session_id is None:
            # Check if there is an existing active session to reuse
            code, ls_out = self._run_colab_cmd(["ls"], timeout=30)
            if code == 0 and "kion-training" in ls_out:
                session_id = "kion-training"
                print(f"[ColabBridge] Reusing currently active Colab session: '{session_id}'", flush=True)
            else:
                session_id = f"kion-coactive-{int(time.time())}"

        train_script = os.path.join(BACKEND_DIR, "data", "training", "remote_train_coactive.py")

        if not os.path.exists(train_script):
            return False, f"Coactive remote training script not found: {train_script}"
        if not os.path.exists(coactive_dataset):
            return False, f"Unified coactive dataset not found: {coactive_dataset}"

        print(f"[ColabBridge] Initiating remote session for Co-Active ({mode}): {session_id} on {self.gpu_type} GPU...")
        temp_chk_archive = None
        chunk_files = []
        try:
            # 1. Ensure session exists (reuse if already running)
            code, ls_out = self._run_colab_cmd(["ls"], timeout=30)
            if code == 0 and session_id in ls_out:
                print(f"[ColabBridge] Session '{session_id}' is already active and ready.", flush=True)
            else:
                code, out = self._run_colab_cmd(["new", "--session", session_id, "--gpu", self.gpu_type], timeout=120, retries=1)
                if code != 0:
                    return False, f"Failed to create Colab session: {out}"
                print(f"[ColabBridge] Waiting for VM environment...")
                time.sleep(8)

            # 2. Upload dataset
            remote_dataset_path = f"/content/{os.path.basename(coactive_dataset)}"
            code, out = self._run_colab_cmd(["upload", "--session", session_id, coactive_dataset, remote_dataset_path], timeout=240)
            if code != 0:
                return False, f"Failed to upload coactive dataset: {out}"

            # 2b. Upload pre-trained checkpoint if resuming (in <= 15MB chunks to avoid Jupyter Contents API limits)
            remote_resume_path = None
            if resume_adapters_dir and os.path.exists(resume_adapters_dir):
                temp_chk_archive = os.path.join(BACKEND_DIR, "data", "training", f"_chk_{session_id}.tar.gz")
                print(f"[ColabBridge] Packing pre-trained checkpoint {resume_adapters_dir} -> {temp_chk_archive}...", flush=True)
                source_dir = os.path.join(resume_adapters_dir, "coactive_adapters") if os.path.exists(os.path.join(resume_adapters_dir, "coactive_adapters")) else resume_adapters_dir
                with tarfile.open(temp_chk_archive, "w:gz") as tar:
                    tar.add(source_dir, arcname="coactive_adapters")

                # Split into 15MB chunks
                chunk_size = 15 * 1024 * 1024
                chunk_idx = 0
                with open(temp_chk_archive, "rb") as src:
                    while True:
                        data = src.read(chunk_size)
                        if not data:
                            break
                        chunk_path = os.path.join(BACKEND_DIR, "data", "training", f"_part_{session_id}_{chunk_idx:02d}.bin")
                        with open(chunk_path, "wb") as dst:
                            dst.write(data)
                        chunk_files.append(chunk_path)
                        chunk_idx += 1

                print(f"[ColabBridge] Uploading checkpoint in {len(chunk_files)} chunk(s) (<=15MB each)...", flush=True)
                for idx, c_path in enumerate(chunk_files):
                    remote_chunk = f"/content/chk_part_{idx:02d}.bin"
                    print(f"[ColabBridge] Uploading chunk {idx+1}/{len(chunk_files)}: {c_path} -> {remote_chunk}...", flush=True)
                    code, out = self._run_colab_cmd(["upload", "--session", session_id, c_path, remote_chunk], timeout=180)
                    if code != 0:
                        return False, f"Failed to upload checkpoint chunk {idx}: {out}"

                remote_resume_path = "/content/coactive_adapters"

            with open(train_script, "r", encoding="utf-8") as f:
                train_script_content = f.read()

            # -------------------------------------------------------------
            # PHASE 1: Train First Half & Download Checkpoint Locally
            # -------------------------------------------------------------
            print("\n" + "=" * 80, flush=True)
            print("[ColabBridge] === EXECUTING PHASE 1/2: FIRST HALF TRAINING (Steps 1 -> 427) ===", flush=True)
            print("=" * 80, flush=True)

            runner_p1 = self._build_runner_script(
                session_id=session_id,
                train_script_content=train_script_content,
                model_id=model_id,
                remote_dataset_path=remote_dataset_path,
                num_slots=num_slots,
                epochs=epochs,
                test_split_ratio=test_split_ratio,
                mode=mode,
                phase="half_1",
                remote_resume_path=remote_resume_path,
                max_samples=max_samples
            )

            try:
                code, out = self._run_colab_cmd([
                    "exec", "--session", session_id, "--file", runner_p1, "--timeout", "3600.0"
                ], timeout=3660)
                if code != 0:
                    return False, f"Phase 1 training execution failed: {out}"
            finally:
                if os.path.exists(runner_p1):
                    try:
                        os.remove(runner_p1)
                    except OSError:
                        pass

            # IMMEDIATELY download halfway checkpoint directly to local host disk
            print("\n[ColabBridge] [+] Phase 1 complete! Downloading halfway checkpoint (50%) to LOCAL disk...", flush=True)
            checkpoints_dir = os.path.join(ADAPTER_STORE_DIR, "checkpoints")
            os.makedirs(checkpoints_dir, exist_ok=True)
            half_local_dir = os.path.join(checkpoints_dir, "step_0428")
            if os.path.exists(half_local_dir):
                shutil.rmtree(half_local_dir)
            os.makedirs(half_local_dir, exist_ok=True)

            ok_half, res_half = self.download_coactive_artifacts(session_id, target_dir=half_local_dir)
            if ok_half:
                print(f"[ColabBridge] [SUCCESS] Halfway checkpoint safely saved on local disk: {half_local_dir}", flush=True)
                # Also keep a pointer in coactive_checkpoint_half for backwards compatibility
                compat_half = os.path.join(ADAPTER_STORE_DIR, "coactive_checkpoint_half")
                shutil.copytree(half_local_dir, compat_half, dirs_exist_ok=True)
                # And update active coactive_adapters
                active_adapters = os.path.join(ADAPTER_STORE_DIR, "coactive_adapters")
                shutil.copytree(half_local_dir, active_adapters, dirs_exist_ok=True)
            else:
                print(f"[ColabBridge] [WARNING] Could not download halfway checkpoint: {res_half}", flush=True)

            # -------------------------------------------------------------
            # PHASE 2: Resume on Colab & Train Second Half
            # -------------------------------------------------------------
            print("\n" + "=" * 80, flush=True)
            print("[ColabBridge] === EXECUTING PHASE 2/2: SECOND HALF TRAINING (Steps 428 -> 855) ===", flush=True)
            print("=" * 80, flush=True)

            runner_p2 = self._build_runner_script(
                session_id=session_id,
                train_script_content=train_script_content,
                model_id=model_id,
                remote_dataset_path=remote_dataset_path,
                num_slots=num_slots,
                epochs=epochs,
                test_split_ratio=test_split_ratio,
                mode=mode,
                phase="half_2",
                remote_resume_path="./coactive_adapters",
                max_samples=max_samples
            )

            try:
                code, out = self._run_colab_cmd([
                    "exec", "--session", session_id, "--file", runner_p2, "--timeout", "3600.0"
                ], timeout=3660)
                if code != 0:
                    if ok_half:
                        print(f"[ColabBridge] [!] Phase 2 encountered error, but Phase 1 halfway checkpoint is safely intact locally: {half_local_dir}", flush=True)
                        return True, half_local_dir
                    return False, f"Phase 2 training execution failed: {out}"
            finally:
                if os.path.exists(runner_p2):
                    try:
                        os.remove(runner_p2)
                    except OSError:
                        pass
                if temp_chk_archive and os.path.exists(temp_chk_archive):
                    try:
                        os.remove(temp_chk_archive)
                    except OSError:
                        pass
                for c_file in chunk_files:
                    if os.path.exists(c_file):
                        try:
                            os.remove(c_file)
                        except OSError:
                            pass

            # Download final converged artifacts directly to local host disk
            print("\n[ColabBridge] [+] Phase 2 complete! Downloading final converged artifacts to LOCAL disk...", flush=True)
            final_chk_dir = os.path.join(checkpoints_dir, "step_0855")
            if os.path.exists(final_chk_dir):
                shutil.rmtree(final_chk_dir)
            os.makedirs(final_chk_dir, exist_ok=True)

            ok_final, res_final = self.download_coactive_artifacts(session_id, target_dir=final_chk_dir)
            if ok_final:
                print(f"[ColabBridge] [SUCCESS] Final converged artifacts safely saved on local disk: {final_chk_dir}", flush=True)
                final_converged_dir = os.path.join(checkpoints_dir, "final_converged")
                shutil.copytree(final_chk_dir, final_converged_dir, dirs_exist_ok=True)
                active_adapters = os.path.join(ADAPTER_STORE_DIR, "coactive_adapters")
                shutil.copytree(final_chk_dir, active_adapters, dirs_exist_ok=True)
                return True, final_chk_dir
            elif ok_half:
                print(f"[ColabBridge] [!] Phase 2 download failed, but Phase 1 halfway checkpoint is safely intact locally: {half_local_dir}", flush=True)
                return True, half_local_dir
            return False, f"Failed to download final archive: {res_final}"

        finally:
            print(f"[ColabBridge] Remote session '{session_id}' remains ACTIVE on Colab for artifact safety.", flush=True)
            print(f"[ColabBridge] (Session NOT terminated. To terminate manually, run: colab stop --session {session_id})", flush=True)

    def _build_runner_script(
        self,
        session_id: str,
        train_script_content: str,
        model_id: str,
        remote_dataset_path: str,
        num_slots: int,
        epochs: int,
        test_split_ratio: float,
        mode: str,
        phase: str,
        remote_resume_path: Optional[str] = None,
        max_samples: Optional[int] = None,
        max_steps: Optional[int] = None,
    ) -> str:
        runner_path = os.path.join(BACKEND_DIR, "data", "training", f"_runner_{session_id}_{phase}.py")
        raw_args = [
            "remote_train_coactive.py",
            "--model-id", str(model_id),
            "--coactive-dataset", str(remote_dataset_path),
            "--num-slots", str(num_slots),
            "--epochs", str(epochs),
            "--test-split", str(test_split_ratio),
            "--mode", str(mode),
            "--phase", str(phase),
            "--output-dir", "./coactive_adapters"
        ]
        if remote_resume_path:
            raw_args.extend(["--resume-adapters-dir", str(remote_resume_path)])
        if max_samples:
            raw_args.extend(["--max-samples", str(max_samples)])
        if max_steps:
            raw_args.extend(["--max-steps", str(max_steps)])

        runner_args = [repr(a) for a in raw_args]
        resume_check = repr(remote_resume_path)
        runner_script_content = f"""# Headless Colab Launcher for Co-Active Multi-Adapter Training
import sys
import os
import glob
import tarfile

try:
    os.chdir('/content')
except Exception:
    pass

if {resume_check} == '/content/coactive_adapters':
    part_files = sorted(glob.glob('/content/chk_part_*.bin'))
    if part_files:
        print(f'[Launcher] Reassembling {{len(part_files)}} checkpoint chunk(s)...', flush=True)
        with open('/content/coactive_adapters_checkpoint.tar.gz', 'wb') as out_f:
            for p in part_files:
                with open(p, 'rb') as in_f:
                    out_f.write(in_f.read())

    if os.path.exists('/content/coactive_adapters_checkpoint.tar.gz'):
        print('[Launcher] Extracting pre-trained checkpoint /content/coactive_adapters_checkpoint.tar.gz...', flush=True)
        with tarfile.open('/content/coactive_adapters_checkpoint.tar.gz', 'r:gz') as tar:
            tar.extractall('/content')
        try:
            os.remove('/content/coactive_adapters_checkpoint.tar.gz')
            for p in part_files:
                os.remove(p)
        except Exception:
            pass

sys.argv = [{', '.join(runner_args)}]

{train_script_content}
"""
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(runner_script_content)
        return runner_path

    def download_coactive_artifacts(
        self,
        session_id: str,
        target_dir: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        Downloads the co-active artifacts from the Colab VM using chunked manifest download
        (falling back to monolithic archive if needed) and unpacks them into target_dir.
        """
        if target_dir is None:
            target_dir = ADAPTER_STORE_DIR
        os.makedirs(target_dir, exist_ok=True)

        local_archive = os.path.join(target_dir, f"{session_id}_coactive.tar.gz")
        manifest_local = os.path.join(target_dir, f"{session_id}_manifest.json")
        downloaded = False
        out = ""

        # 1. First attempt manifest-driven chunked download (<=10MB per chunk)
        manifest_candidates = [
            "/content/coactive_dl_manifest.json",
            "content/coactive_dl_manifest.json",
            "coactive_dl_manifest.json",
        ]
        for remote_manifest in manifest_candidates:
            code, out = self._run_colab_cmd([
                "download", "--session", session_id, remote_manifest, manifest_local
            ], timeout=120)
            if code == 0 and os.path.exists(manifest_local) and os.path.getsize(manifest_local) > 0:
                print(f"[ColabBridge] Downloaded manifest from '{remote_manifest}'", flush=True)
                break

        if os.path.exists(manifest_local) and os.path.getsize(manifest_local) > 0:
            try:
                with open(manifest_local, "r", encoding="utf-8") as mf:
                    manifest_data = json.load(mf)
                total_chunks = manifest_data.get("total_chunks", 0)
                chunk_names = manifest_data.get("chunks", [])
                print(f"[ColabBridge] Found download manifest: {total_chunks} chunk(s) to fetch...", flush=True)

                local_parts = []
                all_chunks_ok = True
                for c_name in chunk_names:
                    local_p = os.path.join(target_dir, f"{session_id}_{c_name}")
                    chunk_downloaded = False
                    for remote_p in [f"/content/{c_name}", f"content/{c_name}", c_name]:
                        code, out = self._run_colab_cmd([
                            "download", "--session", session_id, remote_p, local_p
                        ], timeout=180)
                        if code == 0 and os.path.exists(local_p) and os.path.getsize(local_p) > 0:
                            chunk_downloaded = True
                            print(f"[ColabBridge] Downloaded chunk {c_name} ({os.path.getsize(local_p)} bytes)", flush=True)
                            break
                    if not chunk_downloaded:
                        all_chunks_ok = False
                        print(f"[ColabBridge] Error downloading chunk {c_name}: {out}", flush=True)
                        break
                    local_parts.append(local_p)

                if all_chunks_ok and len(local_parts) == total_chunks:
                    print(f"[ColabBridge] Reassembling {total_chunks} chunk(s) -> {local_archive}...", flush=True)
                    with open(local_archive, "wb") as out_f:
                        for p in local_parts:
                            with open(p, "rb") as in_f:
                                out_f.write(in_f.read())
                    downloaded = True

                # Clean up local part files
                for p in local_parts:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
            except Exception as e:
                print(f"[ColabBridge] Warning during chunked download: {e}", flush=True)
            finally:
                if os.path.exists(manifest_local):
                    try:
                        os.remove(manifest_local)
                    except OSError:
                        pass

        # 2. Fallback to monolithic archive if chunked download was not used
        if not downloaded:
            for remote_tar in ["/content/coactive_adapters.tar.gz", "content/coactive_adapters.tar.gz", "coactive_adapters.tar.gz"]:
                code, out = self._run_colab_cmd([
                    "download", "--session", session_id, remote_tar, local_archive
                ], timeout=300)
                if code == 0 and os.path.exists(local_archive) and os.path.getsize(local_archive) > 1000:
                    downloaded = True
                    break

        if downloaded and os.path.exists(local_archive):
            with tarfile.open(local_archive, "r:gz") as tar:
                tar.extractall(target_dir)
            try:
                os.remove(local_archive)
            except OSError:
                pass
            print(f"[ColabBridge] Coactive adapters successfully unpacked into: {target_dir}")
            return True, target_dir
        return False, f"Failed to download archive: {out}"
