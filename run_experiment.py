"""
Run ProSSL main experiment.

This script:
1. Generates/downloads data
2. Runs ProSSL with different label ratios (5%, 10%, 20%, 50%, 90%)
3. Reports results comparable to Table 4 in the paper

Paper results on LoRa dataset:
    5%:  59.88%
    10%: 73.22%
    20%: 86.26%
    50%: 91.60%
    90%: 96.48%
"""

import os
import sys
import time
import argparse
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from download_data import generate_synthetic_lora_data, print_download_instructions
from train import ProSSLTrainer, set_seed


def run_single_experiment(data_dir, label_ratio, args_override=None):
    """Run a single experiment with given label ratio."""
    
    class Args:
        pass
    
    args = Args()
    args.data_dir = data_dir
    args.label_ratio = label_ratio
    args.num_classes = 10
    args.slice_length = 8192
    args.batch_size = 20
    args.epochs = 300
    args.lr = 1e-4
    args.alpha = 0.2
    args.beta = 0.1
    args.gamma = 0.2
    args.E_step = 20
    args.C_theta = 3
    args.L_prime = 0.1
    args.E_f = 50
    args.seed = 42
    args.device = 'auto'
    args.save_dir = f'./checkpoints/label_{int(label_ratio*100)}pct'
    
    # Apply overrides
    if args_override:
        for k, v in args_override.items():
            setattr(args, k, v)
    
    set_seed(args.seed)
    trainer = ProSSLTrainer(args)
    accuracy = trainer.train()
    
    return accuracy


def main():
    parser = argparse.ArgumentParser(description='Run ProSSL Experiments')
    parser.add_argument('--data_dir', type=str, default='./data/lora',
                        help='Data directory')
    parser.add_argument('--generate_data', action='store_true',
                        help='Generate synthetic data first')
    parser.add_argument('--label_ratios', type=float, nargs='+',
                        default=[0.05, 0.10, 0.20, 0.50, 0.90],
                        help='Label ratios to test')
    parser.add_argument('--epochs', type=int, default=300,
                        help='Training epochs')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode with fewer epochs for testing')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cuda/cpu/mps/auto)')
    
    args = parser.parse_args()
    
    # Generate data if needed
    if args.generate_data or not os.path.exists(os.path.join(args.data_dir, 'lora_data.npy')):
        print("Generating synthetic LoRa data for pipeline testing...")
        print("(For real results, download the actual dataset - see instructions below)")
        print()
        generate_synthetic_lora_data(args.data_dir, num_devices=10)
        print()
    
    # Quick mode for testing
    if args.quick:
        epochs = 50
        E_f = 20
    else:
        epochs = args.epochs
        E_f = 50
    
    # Run experiments
    results = {}
    
    print("\n" + "=" * 70)
    print("ProSSL Main Experiment - Semi-supervised SEI on LoRa Dataset")
    print("=" * 70)
    print(f"\nLabel ratios to test: {[f'{r*100:.0f}%' for r in args.label_ratios]}")
    print(f"Epochs: {epochs}, Fine-tune epochs: {E_f}")
    print()
    
    for ratio in args.label_ratios:
        print(f"\n{'='*70}")
        print(f"Running experiment with {ratio*100:.0f}% labeled data")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        accuracy = run_single_experiment(
            args.data_dir, ratio,
            args_override={
                'epochs': epochs,
                'E_f': E_f,
                'device': args.device
            }
        )
        
        elapsed = time.time() - start_time
        results[ratio] = accuracy
        
        print(f"\nResult: {ratio*100:.0f}% labels -> {accuracy:.2f}% accuracy "
              f"(Time: {elapsed:.1f}s)")
    
    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Label Ratio':<15} {'Our Result':<15} {'Paper Result':<15}")
    print("-" * 45)
    
    paper_results = {0.05: 59.88, 0.10: 73.22, 0.20: 86.26, 0.50: 91.60, 0.90: 96.48}
    
    for ratio in sorted(results.keys()):
        paper_val = paper_results.get(ratio, '-')
        print(f"{ratio*100:.0f}%{'':<12} {results[ratio]:.2f}%{'':<10} "
              f"{paper_val}%")
    
    print("-" * 45)
    print("\nNote: Synthetic data results will differ from paper results.")
    print("Download the real LoRa dataset for comparable results.")
    print_download_instructions()
    
    # Save results
    results_file = os.path.join('./checkpoints', 'results.txt')
    os.makedirs('./checkpoints', exist_ok=True)
    with open(results_file, 'w') as f:
        f.write("ProSSL Experiment Results\n")
        f.write("=" * 50 + "\n")
        for ratio in sorted(results.keys()):
            f.write(f"Label ratio {ratio*100:.0f}%: {results[ratio]:.2f}%\n")
    
    print(f"\nResults saved to: {results_file}")
    
    return results


if __name__ == '__main__':
    main()
