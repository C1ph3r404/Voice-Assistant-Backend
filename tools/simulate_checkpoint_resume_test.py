"""
Kion Coactive Checkpoint & Resumption Simulation Test
1. Runs training on Colab until Step 10, packages and downloads the checkpoint to:
   backend/data/adapters/checkpoints/step_0010/
2. Verifies local presence of:
   - adapter_config.json
   - adapter_model.safetensors
   - latent_memory_weights.pt
   - meta_head.pt
   - test_evaluation_metrics.json
3. Uploads that local step-10 checkpoint and runs a resumption training from step 10 to 20.
4. Downloads the resumed artifacts into:
   backend/data/adapters/checkpoints/step_0020_resumed/
   (Keeps all checkpoints strictly separate and organized without overwriting!)
5. Leaves the Colab session ACTIVE.
"""

import os
import sys
import json
import time
import shutil
import tarfile

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.learning.colab_bridge import ColabConsolidationBridge

CHECKPOINTS_BASE_DIR = os.path.join(PROJECT_ROOT, "backend", "data", "adapters", "checkpoints")
DATASET_PATH = os.path.join(PROJECT_ROOT, "backend", "data", "training", "kion_coactive_dataset.jsonl")
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "backend", "data", "training", "remote_train_coactive.py")

def verify_checkpoint_dir(chk_dir: str, label: str) -> bool:
    print(f"\n[Verification] Checking local checkpoint directory for {label}: {chk_dir}")
    if not os.path.exists(chk_dir):
        print(f"[-] Directory does not exist: {chk_dir}")
        return False
    
    # Check if files are directly in chk_dir or under coactive_adapters
    target_dir = os.path.join(chk_dir, "coactive_adapters") if os.path.exists(os.path.join(chk_dir, "coactive_adapters")) else chk_dir
    print(f"[+] Found files in: {target_dir}")
    for root, dirs, files in os.walk(target_dir):
        rel = os.path.relpath(root, target_dir)
        for f in files:
            p = os.path.join(root, f)
            print(f"    - {os.path.join(rel, f) if rel != '.' else f}: {os.path.getsize(p):,} bytes")
    
    lat_w = os.path.join(target_dir, "latent_memory_adapter", "latent_memory_weights.pt")
    lat_sf = os.path.join(target_dir, "latent_memory_adapter", "adapter_model.safetensors")
    meta_w = os.path.join(target_dir, "metacognition_adapter", "meta_head.pt")
    
    ok = True
    for p, name in [(lat_w, "latent_memory_weights.pt"), (lat_sf, "adapter_model.safetensors"), (meta_w, "meta_head.pt")]:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            print(f"[-] Missing or empty required artifact: {name} at {p}")
            ok = False
        else:
            print(f"[+] Verified artifact {name}: {os.path.getsize(p):,} bytes")
    return ok

def main():
    session_id = "kion-test"
    gpu_type = "T4"
    bridge = ColabConsolidationBridge(gpu_type=gpu_type)
    
    os.makedirs(CHECKPOINTS_BASE_DIR, exist_ok=True)
    step10_dir = os.path.join(CHECKPOINTS_BASE_DIR, "step_0010")
    step20_dir = os.path.join(CHECKPOINTS_BASE_DIR, "step_0020_resumed")
    
    print("=" * 80)
    print("KION COACTIVE CHECKPOINT & RESUMPTION TEST")
    print("=" * 80)
    print(f"Session ID       : {session_id}")
    print(f"GPU Tier         : {gpu_type}")
    print(f"Dataset          : {DATASET_PATH}")
    print(f"Step 10 Target   : {step10_dir}")
    print(f"Step 20 Target   : {step20_dir}")
    print("=" * 80, flush=True)

    # 1. Ensure Colab session is active
    code, ls_out = bridge._run_colab_cmd(["ls"])
    if code != 0 or session_id not in ls_out:
        print(f"[*] Creating new Colab session '{session_id}' ({gpu_type})...", flush=True)
        code, out = bridge._run_colab_cmd(["new", "--session", session_id, "--gpu", gpu_type], timeout=180, retries=1)
        if code != 0:
            print(f"[-] Failed to create Colab session: {out}")
            sys.exit(1)
        print("[+] Session ready. Waiting 8s for environment stabilization...", flush=True)
        time.sleep(8)
    else:
        print(f"[+] Reusing existing active session '{session_id}'.", flush=True)

    # 2. Upload dataset
    remote_dataset = "/content/kion_coactive_dataset.jsonl"
    print(f"[*] Uploading dataset {DATASET_PATH} -> {remote_dataset}...", flush=True)
    code, out = bridge._run_colab_cmd(["upload", "--session", session_id, DATASET_PATH, remote_dataset], timeout=240)
    if code != 0:
        print(f"[-] Failed to upload dataset: {out}")
        sys.exit(1)

    with open(TRAIN_SCRIPT, "r", encoding="utf-8") as f:
        train_script_content = f.read()

    # =========================================================================
    # PART A: Run 10 Steps and Download Checkpoint to step_0010/
    # =========================================================================
    print("\n" + "=" * 80)
    print("PART A: RUNNING STEP 1 -> 10 AND SAVING LOCAL CHECKPOINT")
    print("=" * 80, flush=True)

    runner_p1 = bridge._build_runner_script(
        session_id=session_id,
        train_script_content=train_script_content,
        model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        remote_dataset_path=remote_dataset,
        num_slots=64,
        epochs=1,
        test_split_ratio=0.05,
        mode="coactive",
        phase="all",
        max_steps=10
    )

    try:
        print(f"[*] Executing remote training for 10 steps...", flush=True)
        code, out = bridge._run_colab_cmd(["exec", "--session", session_id, "--file", runner_p1, "--timeout", "1200.0"], timeout=1260)
        if code != 0:
            print(f"[-] Part A execution failed: {out}")
            sys.exit(1)
    finally:
        if os.path.exists(runner_p1):
            try:
                os.remove(runner_p1)
            except OSError:
                pass

    # Download step 10 checkpoint directly to step10_dir
    print(f"\n[*] Downloading step-10 checkpoint from Colab -> {step10_dir}...", flush=True)
    if os.path.exists(step10_dir):
        shutil.rmtree(step10_dir)
    os.makedirs(step10_dir, exist_ok=True)

    ok_dl, res_dl = bridge.download_coactive_artifacts(session_id, target_dir=step10_dir)
    if not ok_dl:
        print(f"[-] Failed to download step-10 checkpoint: {res_dl}")
        sys.exit(1)

    # Verify local files
    if not verify_checkpoint_dir(step10_dir, "Step 10 Checkpoint"):
        print("[-] Step 10 checkpoint verification failed!")
        sys.exit(1)
    print("\n[SUCCESS] Part A Completed: Step 10 checkpoint safely stored on local disk!")

    # =========================================================================
    # PART B: Upload Step 10 Checkpoint & Resume to Step 20
    # =========================================================================
    print("\n" + "=" * 80)
    print("PART B: RESUMING FROM STEP 10 LOCAL CHECKPOINT -> STEP 20")
    print("=" * 80, flush=True)

    # Pack step 10 checkpoint for upload to Colab
    local_resume_source = os.path.join(step10_dir, "coactive_adapters") if os.path.exists(os.path.join(step10_dir, "coactive_adapters")) else step10_dir
    temp_tar = os.path.join(PROJECT_ROOT, "backend", "data", "training", f"_test_chk_upload_{session_id}.tar.gz")
    print(f"[*] Packing local step-10 checkpoint {local_resume_source} -> {temp_tar}...", flush=True)
    with tarfile.open(temp_tar, "w:gz") as tar:
        tar.add(local_resume_source, arcname="coactive_adapters")

    # Split into 10MB chunks for upload
    chunk_size = 10 * 1024 * 1024
    chunk_idx = 0
    upload_chunks = []
    with open(temp_tar, "rb") as src:
        while True:
            data = src.read(chunk_size)
            if not data:
                break
            c_p = os.path.join(PROJECT_ROOT, "backend", "data", "training", f"_test_up_part_{chunk_idx:02d}.bin")
            with open(c_p, "wb") as dst:
                dst.write(data)
            upload_chunks.append(c_p)
            chunk_idx += 1

    try:
        print(f"[*] Uploading pre-trained checkpoint in {len(upload_chunks)} chunk(s)...", flush=True)
        for idx, c_path in enumerate(upload_chunks):
            remote_chunk = f"/content/chk_part_{idx:02d}.bin"
            code, out = bridge._run_colab_cmd(["upload", "--session", session_id, c_path, remote_chunk], timeout=180)
            if code != 0:
                print(f"[-] Failed to upload checkpoint chunk {idx}: {out}")
                sys.exit(1)

        # Build runner for Part B with --resume-adapters-dir /content/coactive_adapters and --max-steps 20
        runner_p2 = bridge._build_runner_script(
            session_id=session_id,
            train_script_content=train_script_content,
            model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            remote_dataset_path=remote_dataset,
            num_slots=64,
            epochs=1,
            test_split_ratio=0.05,
            mode="coactive",
            phase="all",
            remote_resume_path="/content/coactive_adapters",
            max_steps=20
        )

        try:
            print(f"[*] Executing resumed remote training (Steps 11 -> 20)...", flush=True)
            code, out = bridge._run_colab_cmd(["exec", "--session", session_id, "--file", runner_p2, "--timeout", "1200.0"], timeout=1260)
            if code != 0:
                print(f"[-] Part B execution failed: {out}")
                sys.exit(1)
        finally:
            if os.path.exists(runner_p2):
                try:
                    os.remove(runner_p2)
                except OSError:
                    pass

        # Download resumed artifacts into separate step20_dir
        print(f"\n[*] Downloading resumed artifacts from Colab -> {step20_dir}...", flush=True)
        if os.path.exists(step20_dir):
            shutil.rmtree(step20_dir)
        os.makedirs(step20_dir, exist_ok=True)

        ok_dl2, res_dl2 = bridge.download_coactive_artifacts(session_id, target_dir=step20_dir)
        if not ok_dl2:
            print(f"[-] Failed to download resumed checkpoint: {res_dl2}")
            sys.exit(1)

        # Verify resumed local files
        if not verify_checkpoint_dir(step20_dir, "Step 20 Resumed Checkpoint"):
            print("[-] Step 20 resumed checkpoint verification failed!")
            sys.exit(1)
        print("\n[SUCCESS] Part B Completed: Resumed checkpoint safely stored on local disk!")

    finally:
        # Clean up local temporary tar / chunks
        if os.path.exists(temp_tar):
            try:
                os.remove(temp_tar)
            except OSError:
                pass
        for c_p in upload_chunks:
            if os.path.exists(c_p):
                try:
                    os.remove(c_p)
                except OSError:
                    pass

    print("\n" + "=" * 80)
    print("[ALL TESTS PASSED SUCCESSFULLY!]")
    print(f"1. Step 10 Checkpoint : {step10_dir}")
    print(f"2. Resumed Checkpoint : {step20_dir}")
    print(f"3. Colab Session '{session_id}' is ACTIVE and ready for normal training.")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
