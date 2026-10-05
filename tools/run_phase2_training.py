"""
Phase 2 Launcher for Kion Multi-Head Cognitive Co-Active Training on Colab.
Resumes from 50% Checkpoint: backend/data/adapters/checkpoints/step_0428/
Executes Phase 2 (Steps 428 -> 855) on the second half of the dataset.
Downloads final converged artifacts to:
  - backend/data/adapters/checkpoints/step_0855/
  - backend/data/adapters/checkpoints/final_converged/
  - backend/data/adapters/coactive_adapters/
Session remains ACTIVE.
"""

import os
import sys
import time
import tarfile
import shutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.learning.colab_bridge import ColabConsolidationBridge, BACKEND_DIR, ADAPTER_STORE_DIR

def run_phase_2(session_id: str = "kion-train", gpu_type: str = "T4"):
    bridge = ColabConsolidationBridge(gpu_type=gpu_type)
    dataset_path = os.path.join(PROJECT_ROOT, "backend", "data", "training", "kion_coactive_dataset.jsonl")
    half_chk_dir = os.path.join(PROJECT_ROOT, "backend", "data", "adapters", "checkpoints", "step_0428")
    train_script = os.path.join(PROJECT_ROOT, "backend", "data", "training", "remote_train_coactive.py")

    print("=" * 80)
    print("KION CO-ACTIVE TRAINING - PHASE 2/2 (RESUMING FROM 50% CHECKPOINT)")
    print("=" * 80)
    print(f"Colab Session ID     : {session_id}")
    print(f"GPU Tier             : {gpu_type}")
    print(f"Resuming From 50%    : {half_chk_dir}")
    print(f"Dataset              : {dataset_path}")
    print(f"Final Dest           : backend/data/adapters/checkpoints/final_converged/ (step_0855/)")
    print("=" * 80, flush=True)

    if not os.path.exists(half_chk_dir):
        print(f"[-] Error: 50% checkpoint directory not found: {half_chk_dir}")
        sys.exit(1)

    # 1. Ensure Colab session exists
    code, ls_out = bridge._run_colab_cmd(["sessions"])
    if code != 0 or session_id not in ls_out:
        print(f"[*] Starting fresh Colab GPU ({gpu_type}) session '{session_id}'...", flush=True)
        code, out = bridge._run_colab_cmd(["new", "--session", session_id, "--gpu", gpu_type], timeout=180, retries=1)
        if code != 0:
            print(f"[-] Failed to create Colab session: {out}")
            sys.exit(1)
        print("[+] Session created. Waiting 8s for environment stabilization...", flush=True)
        time.sleep(8)
    else:
        print(f"[+] Reusing active session '{session_id}'.", flush=True)

    # 2. Upload dataset if not already present
    code, out = bridge._run_colab_cmd(["ls", "--session", session_id], timeout=30)
    remote_dataset = "/content/kion_coactive_dataset.jsonl"
    if "kion_coactive_dataset.jsonl" not in out:
        print(f"[*] Uploading dataset {dataset_path} -> {remote_dataset}...", flush=True)
        code, out = bridge._run_colab_cmd(["upload", "--session", session_id, dataset_path, remote_dataset], timeout=240)
        if code != 0:
            print(f"[-] Failed to upload dataset: {out}")
            sys.exit(1)
    else:
        print("[+] Dataset already present on Colab VM.", flush=True)

    # 3. Pack and upload 50% checkpoint (in <=15MB chunks)
    source_dir = os.path.join(half_chk_dir, "coactive_adapters") if os.path.exists(os.path.join(half_chk_dir, "coactive_adapters")) else half_chk_dir
    temp_tar = os.path.join(PROJECT_ROOT, "backend", "data", "training", f"_p2_chk_{session_id}.tar.gz")
    print(f"[*] Packing 50% checkpoint from {source_dir} -> {temp_tar}...", flush=True)
    with tarfile.open(temp_tar, "w:gz") as tar:
        tar.add(source_dir, arcname="coactive_adapters")

    chunk_size = 15 * 1024 * 1024
    chunk_idx = 0
    chunk_files = []
    with open(temp_tar, "rb") as src:
        while True:
            data = src.read(chunk_size)
            if not data:
                break
            c_path = os.path.join(PROJECT_ROOT, "backend", "data", "training", f"_p2_part_{session_id}_{chunk_idx:02d}.bin")
            with open(c_path, "wb") as dst:
                dst.write(data)
            chunk_files.append(c_path)
            chunk_idx += 1

    try:
        print(f"[*] Uploading 50% checkpoint in {len(chunk_files)} chunk(s)...", flush=True)
        for idx, c_path in enumerate(chunk_files):
            remote_chunk = f"/content/chk_part_{idx:02d}.bin"
            print(f"    - Uploading chunk {idx+1}/{len(chunk_files)} -> {remote_chunk}...", flush=True)
            code, out = bridge._run_colab_cmd(["upload", "--session", session_id, c_path, remote_chunk], timeout=180)
            if code != 0:
                print(f"[-] Failed to upload checkpoint chunk {idx}: {out}")
                sys.exit(1)

        with open(train_script, "r", encoding="utf-8") as f:
            train_script_content = f.read()

        # Build runner script for Phase 2: extract uploaded 50% checkpoint and run half_2
        runner_p2 = bridge._build_runner_script(
            session_id=session_id,
            train_script_content=train_script_content,
            model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            remote_dataset_path=remote_dataset,
            num_slots=64,
            epochs=1,
            test_split_ratio=0.05,
            mode="coactive",
            phase="half_2",
            remote_resume_path="/content/coactive_adapters"
        )

        print("\n" + "=" * 80)
        print("[ColabBridge] === EXECUTING PHASE 2/2: SECOND HALF TRAINING (Steps 428 -> 855) ===")
        print("=" * 80, flush=True)

        try:
            code, out = bridge._run_colab_cmd([
                "exec", "--session", session_id, "--file", runner_p2, "--timeout", "3600.0"
            ], timeout=3660)
            if code != 0:
                print(f"[-] Phase 2 execution failed: {out}")
                sys.exit(1)
        finally:
            if os.path.exists(runner_p2):
                try:
                    os.remove(runner_p2)
                except OSError:
                    pass

        # Download final converged artifacts directly to local host disk
        print("\n[ColabBridge] [+] Phase 2 complete! Downloading final converged artifacts to LOCAL disk...", flush=True)
        checkpoints_dir = os.path.join(ADAPTER_STORE_DIR, "checkpoints")
        final_chk_dir = os.path.join(checkpoints_dir, "step_0855")
        final_converged_dir = os.path.join(checkpoints_dir, "final_converged")
        active_adapters = os.path.join(ADAPTER_STORE_DIR, "coactive_adapters")

        if os.path.exists(final_chk_dir):
            shutil.rmtree(final_chk_dir)
        os.makedirs(final_chk_dir, exist_ok=True)

        ok_final, res_final = bridge.download_coactive_artifacts(session_id, target_dir=final_chk_dir)
        if ok_final:
            print(f"[ColabBridge] [SUCCESS] Final converged artifacts safely saved on local disk: {final_chk_dir}", flush=True)
            shutil.copytree(final_chk_dir, final_converged_dir, dirs_exist_ok=True)
            shutil.copytree(final_chk_dir, active_adapters, dirs_exist_ok=True)
            print("\n" + "=" * 80)
            print("[ALL PHASES COMPLETE! MULTI-HEAD ADAPTERS FULLY TRAINED]")
            print(f"1. 50% Checkpoint  : {half_chk_dir}")
            print(f"2. Step 855 Final  : {final_chk_dir}")
            print(f"3. Final Converged : {final_converged_dir}")
            print(f"4. Active Adapters : {active_adapters}")
            print("=" * 80, flush=True)
        else:
            print(f"[-] Failed to download final artifacts: {res_final}")
            sys.exit(1)

    finally:
        if os.path.exists(temp_tar):
            try:
                os.remove(temp_tar)
            except OSError:
                pass
        for c in chunk_files:
            if os.path.exists(c):
                try:
                    os.remove(c)
                except OSError:
                    pass
        print(f"[ColabBridge] Remote session '{session_id}' remains ACTIVE on Colab for artifact safety.", flush=True)

if __name__ == "__main__":
    run_phase_2()
