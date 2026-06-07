"""
Main Experiment: ProSSL vs DCR (Strongest Baseline)

Reproduces Table 4 from the paper:
  "Progressive semi-supervised learning for specific emitter identification:
   An iterative clustering and pseudo-label refinement approach"

Compares ProSSL with DCR (Dual Consistency Regularization) under varying
label ratios: 5%, 10%, 20%, 50%, 90%.

Paper results on LoRa dataset:
    Method    |  5%    | 10%   | 20%   | 50%   | 90%
    DCR       | 56.98% | 67.88%| 79.97%| 86.55%| 90.47%
    ProSSL    | 59.88% | 73.22%| 86.26%| 91.60%| 96.48%
"""

import os
import sys
import time
import argparse
import numpy as np
import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from train import ProSSLTrainer, set_seed, get_device
from dcr import DCRTrainer


def run_prossl(data_dir, label_ratio, epochs=300, E_f=50, device='auto', seed=42):
    """Run ProSSL experiment."""
    class Args:
        pass
    
    args = Args()
    args.data_dir = data_dir
    args.label_ratio = label_ratio
    args.num_classes = 10
    args.slice_length = 8192
    args.batch_size = 20
    args.epochs = epochs
    args.lr = 1e-4
    args.alpha = 0.2
    args.beta = 0.1
    args.gamma = 0.2
    args.E_step = 20
    args.C_theta = 3
    args.L_prime = 0.1
    args.E_f = E_f
    args.seed = seed
    args.device = device
    args.save_dir = f'./checkpoints/prossl_label_{int(label_ratio*100)}pct'
    
    set_seed(seed)
    trainer = ProSSLTrainer(args)
    accuracy = trainer.train()
    return accuracy


def run_dcr(data_dir, label_ratio, epochs=300, device='auto', seed=42):
    """Run DCR experiment."""
    class Args:
        pass
    
    args = Args()
    args.data_dir = data_dir
    args.label_ratio = label_ratio
    args.num_classes = 10
    args.slice_length = 8192
    args.batch_size = 20
    args.epochs = epochs
    args.lr = 1e-4
    args.tau = 0.95       # confidence threshold
    args.lambda_u = 1.0   # unsupervised loss weight
    args.device = device
    args.seed = seed
    
    set_seed(seed)
    trainer = DCRTrainer(args)
    accuracy = trainer.train()
    return accuracy


def main():
    parser = argparse.ArgumentParser(description='ProSSL vs DCR Main Experiment')
    parser.add_argument('--data_dir', type=str, default='./data/lora',
                        help='Data directory (must contain lora_data.npy and lora_labels.npy)')
    parser.add_argument('--label_ratios', type=float, nargs='+',
                        default=[0.05, 0.10, 0.20, 0.50, 0.90],
                        help='Label ratios to test')
    parser.add_argument('--epochs', type=int, default=300,
                        help='Training epochs for main loop')
    parser.add_argument('--E_f', type=int, default=50,
                        help='Fine-tuning epochs for ProSSL')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cuda/cpu/mps/auto)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode (fewer epochs for testing)')
    parser.add_argument('--method', type=str, default='both',
                        choices=['both', 'prossl', 'dcr'],
                        help='Which method to run')
    
    args = parser.parse_args()
    
    # Quick mode
    if args.quick:
        args.epochs = 80
        args.E_f = 30
    
    # Check data exists
    data_file = os.path.join(args.data_dir, 'lora_data.npy')
    if not os.path.exists(data_file):
        print(f"Error: {data_file} not found!")
        print("Run 'python src/prepare_data.py' first to generate the dataset.")
        sys.exit(1)
    
    # Print experiment setup
    print("\n" + "=" * 70)
    print("MAIN EXPERIMENT: ProSSL vs DCR (Strongest Baseline)")
    print("Reproducing Table 4 from the paper")
    print("=" * 70)
    print(f"\nDataset: LoRa RF Fingerprint")
    print(f"Data directory: {args.data_dir}")
    print(f"Label ratios: {[f'{r*100:.0f}%' for r in args.label_ratios]}")
    print(f"Epochs: {args.epochs} (ProSSL fine-tune: {args.E_f})")
    print(f"Device: {args.device}")
    print(f"Seed: {args.seed}")
    print(f"Methods: {args.method}")
    print()
    
    # Results storage
    results = {'prossl': {}, 'dcr': {}}
    
    for ratio in args.label_ratios:
        print(f"\n{'='*70}")
        print(f"  LABEL RATIO: {ratio*100:.0f}%")
        print(f"{'='*70}")
        
        # Run DCR
        if args.method in ['both', 'dcr']:
            print(f"\n--- Running DCR (label_ratio={ratio*100:.0f}%) ---")
            start_time = time.time()
            try:
                dcr_acc = run_dcr(
                    args.data_dir, ratio,
                    epochs=args.epochs,
                    device=args.device,
                    seed=args.seed
                )
                dcr_time = time.time() - start_time
                results['dcr'][ratio] = dcr_acc
                print(f"\n[DCR] {ratio*100:.0f}% labels -> {dcr_acc:.2f}% (Time: {dcr_time:.1f}s)")
            except Exception as e:
                print(f"[DCR] Error: {e}")
                results['dcr'][ratio] = 0.0
        
        # Run ProSSL
        if args.method in ['both', 'prossl']:
            print(f"\n--- Running ProSSL (label_ratio={ratio*100:.0f}%) ---")
            start_time = time.time()
            try:
                prossl_acc = run_prossl(
                    args.data_dir, ratio,
                    epochs=args.epochs,
                    E_f=args.E_f,
                    device=args.device,
                    seed=args.seed
                )
                prossl_time = time.time() - start_time
                results['prossl'][ratio] = prossl_acc
                print(f"\n[ProSSL] {ratio*100:.0f}% labels -> {prossl_acc:.2f}% (Time: {prossl_time:.1f}s)")
            except Exception as e:
                print(f"[ProSSL] Error: {e}")
                results['prossl'][ratio] = 0.0
    
    # Print final summary
    print("\n\n" + "=" * 70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 70)
    
    # Paper results for reference
    paper_dcr = {0.05: 56.98, 0.10: 67.88, 0.20: 79.97, 0.50: 86.55, 0.90: 90.47}
    paper_prossl = {0.05: 59.88, 0.10: 73.22, 0.20: 86.26, 0.50: 91.60, 0.90: 96.48}
    
    print(f"\n{'Label':<8}", end='')
    if args.method in ['both', 'dcr']:
        print(f"{'DCR(ours)':<12} {'DCR(paper)':<12}", end='')
    if args.method in ['both', 'prossl']:
        print(f"{'ProSSL(ours)':<14} {'ProSSL(paper)':<14}", end='')
    if args.method == 'both':
        print(f"{'Delta':<8}", end='')
    print()
    print("-" * 70)
    
    for ratio in sorted(set(list(results['prossl'].keys()) + list(results['dcr'].keys()))):
        print(f"{ratio*100:.0f}%{'':<5}", end='')
        
        if args.method in ['both', 'dcr']:
            our_dcr = results['dcr'].get(ratio, 0)
            ref_dcr = paper_dcr.get(ratio, '-')
            print(f"{our_dcr:.2f}%{'':<6} {ref_dcr}%{'':<6}", end='')
        
        if args.method in ['both', 'prossl']:
            our_prossl = results['prossl'].get(ratio, 0)
            ref_prossl = paper_prossl.get(ratio, '-')
            print(f"{our_prossl:.2f}%{'':<8} {ref_prossl}%{'':<8}", end='')
        
        if args.method == 'both' and ratio in results['prossl'] and ratio in results['dcr']:
            delta = results['prossl'][ratio] - results['dcr'][ratio]
            print(f"+{delta:.2f}%", end='')
        
        print()
    
    print("-" * 70)
    print("\nNote: Our results use semi-synthetic data (real LoRa base + simulated devices).")
    print("Paper results are on the full real LoRa dataset with actual distinct devices.")
    print("The relative ranking (ProSSL > DCR) should still hold.")
    
    # Save results
    os.makedirs('./results', exist_ok=True)
    results_file = './results/main_experiment.txt'
    with open(results_file, 'w') as f:
        f.write("ProSSL vs DCR Main Experiment Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Epochs: {args.epochs}, Seed: {args.seed}\n")
        f.write(f"Quick mode: {args.quick}\n\n")
        
        f.write(f"{'Label':<8} {'DCR':<12} {'ProSSL':<12} {'Delta':<8}\n")
        f.write("-" * 40 + "\n")
        for ratio in sorted(set(list(results['prossl'].keys()) + list(results['dcr'].keys()))):
            dcr_val = results['dcr'].get(ratio, 0)
            prossl_val = results['prossl'].get(ratio, 0)
            delta = prossl_val - dcr_val
            f.write(f"{ratio*100:.0f}%{'':<5} {dcr_val:.2f}%{'':<6} {prossl_val:.2f}%{'':<6} +{delta:.2f}%\n")
    
    print(f"\nResults saved to: {results_file}")
    return results


if __name__ == '__main__':
    main()
