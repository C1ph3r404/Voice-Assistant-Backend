"""
CLI Runner to trigger headless Colab GPU training for Kion:
- Metacognitive Head standalone training
- Metacognitive Head + LoRA co-training
- 64-Slot Latent Memory training
"""

import os
import sys
import argparse

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.learning.colab_bridge import ColabConsolidationBridge


def main():
    parser = argparse.ArgumentParser(description="Kion Headless Colab GPU Training Orchestrator")
    parser.add_argument(
        "--task",
        type=str,
        choices=["coactive", "meta_head", "co_training", "latent_64"],
        required=True,
        help="Training task to execute: 'coactive', 'meta_head', 'co_training', or 'latent_64'"
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="T4",
        help="Colab GPU tier (T4, L4, A100)"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        help="Hugging Face Model ID"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional custom dataset path"
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=0.05,
        help="Held-out test split ratio for coactive training (default: 0.05)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional max training samples cap"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["coactive", "meta_focus"],
        default="coactive",
        help="Training mode: 'coactive' (train both) or 'meta_focus' (freeze latent memory, focus on meta head + LoRA)"
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Path to pre-trained checkpoint dir (e.g. backend/data/adapters/coactive_adapters)"
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Optional existing Colab session ID to reuse (e.g. kion-training)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=7200.0,
        help="Execution timeout in seconds (default: 7200)"
    )

    args = parser.parse_args()

    print("=" * 80)
    print(f"KION HEADLESS COLAB TRAINING RUNNER: {args.task.upper()}")
    print("=" * 80)
    print(f"GPU Tier   : {args.gpu}")
    print(f"Model ID   : {args.model_id}")
    print(f"Mode       : {args.mode}")
    print(f"Epochs     : {args.epochs}")
    print(f"Session    : {args.session or 'auto/reuse'}")
    print(f"Resume Chk : {args.resume_checkpoint}")
    print(f"Test Split : {args.test_split * 100:.1f}%")
    print(f"Timeout    : {args.timeout}s")
    print("=" * 80)

    bridge = ColabConsolidationBridge(gpu_type=args.gpu)

    if args.task == "coactive":
        success, res = bridge.run_coactive_training(
            coactive_dataset=args.dataset,
            model_id=args.model_id,
            epochs=args.epochs,
            test_split_ratio=args.test_split,
            max_samples=args.max_samples,
            mode=args.mode,
            resume_adapters_dir=args.resume_checkpoint,
            session_id=args.session,
            training_timeout=args.timeout
        )
    elif args.task == "meta_head":
        success, res = bridge.run_meta_head_training(
            dataset_path=args.dataset,
            model_id=args.model_id,
            training_timeout=args.timeout
        )
    elif args.task == "co_training":
        success, res = bridge.run_co_training(
            dataset_path=args.dataset,
            model_id=args.model_id,
            training_timeout=args.timeout
        )
    elif args.task == "latent_64":
        success, res = bridge.run_latent_64_training(
            dataset_path=args.dataset,
            model_id=args.model_id,
            training_timeout=args.timeout
        )
    else:
        print(f"[Error] Unknown task: {args.task}")
        sys.exit(1)

    if success:
        print(f"\n[SUCCESS] Training session completed successfully! Artifact stored at: {res}")
    else:
        print(f"\n[FAILURE] Training session failed: {res}")
        sys.exit(1)


if __name__ == "__main__":
    main()
