"""
Download and prepare the LoRa RF Fingerprint Dataset.

The LoRa dataset is from:
  Elmaghbub, A., & Hamdaoui, B. (2021). "LoRa Device Fingerprinting in the Wild"
  Oregon State University - IEEE Access 2021.
  
Dataset source: https://research.engr.oregonstate.edu/hamdaoui/datasets

Since the original dataset requires manual download from the Oregon State website,
this script provides:
1. Instructions for manual download
2. A synthetic data generator for testing the pipeline
3. Data preprocessing once the real data is available
"""

import os
import numpy as np
import argparse


def generate_synthetic_lora_data(save_dir, num_devices=10, num_samples_per_device=10,
                                  num_slices_per_sample=200, slice_length=8192):
    """
    Generate synthetic LoRa-like IQ data for testing the pipeline.
    
    Each device has a unique "fingerprint" modeled by:
    - IQ imbalance parameters (a_i, b_i) unique to each device
    - Power amplifier nonlinearity coefficients
    - Additive noise
    
    This follows the signal model in the paper (Eqs. 1-5).
    """
    print("Generating synthetic LoRa-like data...")
    os.makedirs(save_dir, exist_ok=True)
    
    np.random.seed(42)
    
    all_data = []
    all_labels = []
    
    for device_id in range(num_devices):
        # Device-specific IQ imbalance parameters
        a_i = 1.0 + 0.02 * np.random.randn()  # gain mismatch
        b_i = 0.01 * np.random.randn() + 0.005j * np.random.randn()  # phase mismatch
        
        # Device-specific PA nonlinearity coefficients
        alpha_1 = 1.0 + 0.01 * np.random.randn()
        alpha_3 = 0.05 * np.random.randn()
        alpha_5 = 0.01 * np.random.randn()
        
        for sample_idx in range(num_samples_per_device):
            # Generate base LoRa chirp signal
            t = np.linspace(0, 1, slice_length * num_slices_per_sample)
            # LoRa uses chirp spread spectrum
            f0 = 0.1 + 0.05 * np.random.randn()
            f1 = 0.4 + 0.05 * np.random.randn()
            phase = 2 * np.pi * (f0 * t + (f1 - f0) / (2 * t[-1]) * t**2)
            s_t = np.exp(1j * phase)
            
            # Apply IQ imbalance (Eq. 1)
            x_i = a_i * s_t + b_i * np.conj(s_t)
            
            # Apply PA nonlinearity (Eq. 3)
            x_pa = alpha_1 * x_i + alpha_3 * np.abs(x_i)**2 * x_i + alpha_5 * np.abs(x_i)**4 * x_i
            
            # Add AWGN noise (Eq. 4)
            snr_db = 20 + 5 * np.random.rand()
            signal_power = np.mean(np.abs(x_pa)**2)
            noise_power = signal_power / (10**(snr_db / 10))
            noise = np.sqrt(noise_power / 2) * (np.random.randn(len(x_pa)) + 1j * np.random.randn(len(x_pa)))
            y_t = x_pa + noise
            
            # Extract slices
            total_length = len(y_t)
            for slice_idx in range(num_slices_per_sample):
                start = slice_idx * slice_length
                end = start + slice_length
                if end > total_length:
                    break
                slice_data = y_t[start:end]
                
                # Convert to real-valued IQ representation (2 channels)
                iq_slice = np.stack([slice_data.real, slice_data.imag], axis=0)  # (2, slice_length)
                all_data.append(iq_slice)
                all_labels.append(device_id)
    
    all_data = np.array(all_data, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)
    
    # Min-max normalization (Eq. 24 in the paper)
    for i in range(len(all_data)):
        for ch in range(2):
            x_min = all_data[i, ch].min()
            x_max = all_data[i, ch].max()
            if x_max - x_min > 1e-8:
                all_data[i, ch] = (all_data[i, ch] - x_min) / (x_max - x_min)
    
    # Save
    np.save(os.path.join(save_dir, 'lora_data.npy'), all_data)
    np.save(os.path.join(save_dir, 'lora_labels.npy'), all_labels)
    
    print(f"Generated data shape: {all_data.shape}")
    print(f"Labels shape: {all_labels.shape}")
    print(f"Number of classes: {len(np.unique(all_labels))}")
    print(f"Saved to: {save_dir}")
    
    return all_data, all_labels


def print_download_instructions():
    """Print instructions for downloading the real LoRa dataset."""
    instructions = """
    ============================================================
    LoRa RF Fingerprint Dataset Download Instructions
    ============================================================
    
    The LoRa dataset used in the ProSSL paper is from:
    Elmaghbub, A., & Hamdaoui, B. (2021)
    "LoRa Device Fingerprinting in the Wild"
    
    Download options:
    
    1. Oregon State University (Original source):
       https://research.engr.oregonstate.edu/hamdaoui/datasets
       - Download the "outdoor" subset
       - Contains IQ time-domain samples in SigMF format
       
    2. OpenDataLab (Mirror):
       https://opendatalab.com/OpenDataLab/LoRa_RF
    
    After downloading:
    - Place the raw data files in ./data/lora_raw/
    - Run this script with --process_real flag
    
    For testing the pipeline without the real dataset:
    - Run with --synthetic flag to generate synthetic data
    
    ============================================================
    """
    print(instructions)


def process_real_lora_data(raw_dir, save_dir, num_devices=10, slice_length=8192,
                           num_samples_per_device=10, num_slices_per_sample=200):
    """
    Process real LoRa dataset from SigMF files.
    
    The paper selects:
    - 7 emitter devices from 25-device pool
    - 5 monitoring nodes
    - Outdoor subset
    - 10 samples per device, 200 slices per sample
    - Slice length = 8192
    """
    print(f"Processing real LoRa data from: {raw_dir}")
    
    # Look for .npy or .mat or SigMF files
    if not os.path.exists(raw_dir):
        print(f"Error: {raw_dir} does not exist!")
        print("Please download the dataset first.")
        print_download_instructions()
        return None, None
    
    # Try loading pre-processed numpy format
    npy_files = [f for f in os.listdir(raw_dir) if f.endswith('.npy')]
    if npy_files:
        print("Found .npy files, loading...")
        # Assume standard format
        data_file = [f for f in npy_files if 'data' in f.lower() or 'signal' in f.lower()]
        label_file = [f for f in npy_files if 'label' in f.lower()]
        
        if data_file and label_file:
            data = np.load(os.path.join(raw_dir, data_file[0]))
            labels = np.load(os.path.join(raw_dir, label_file[0]))
        else:
            # Load all npy files and concatenate
            data = np.load(os.path.join(raw_dir, npy_files[0]))
            if len(npy_files) > 1:
                labels = np.load(os.path.join(raw_dir, npy_files[1]))
            else:
                print("Cannot determine labels. Please organize data.")
                return None, None
    else:
        print("No recognized data format found.")
        print("Supported formats: .npy")
        print("Please convert your data to numpy format first.")
        return None, None
    
    # Apply min-max normalization
    os.makedirs(save_dir, exist_ok=True)
    
    for i in range(len(data)):
        if data[i].ndim == 1:
            # Complex IQ data - split to real/imag
            iq = np.stack([data[i].real, data[i].imag], axis=0)
        else:
            iq = data[i]
        
        for ch in range(iq.shape[0]):
            x_min = iq[ch].min()
            x_max = iq[ch].max()
            if x_max - x_min > 1e-8:
                iq[ch] = (iq[ch] - x_min) / (x_max - x_min)
        
        data[i] = iq
    
    np.save(os.path.join(save_dir, 'lora_data.npy'), data.astype(np.float32))
    np.save(os.path.join(save_dir, 'lora_labels.npy'), labels.astype(np.int64))
    
    print(f"Processed data saved to: {save_dir}")
    return data, labels


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download/Generate LoRa dataset')
    parser.add_argument('--synthetic', action='store_true', help='Generate synthetic data')
    parser.add_argument('--process_real', action='store_true', help='Process real dataset')
    parser.add_argument('--raw_dir', type=str, default='./data/lora_raw', help='Raw data directory')
    parser.add_argument('--save_dir', type=str, default='./data/lora', help='Save directory')
    parser.add_argument('--num_devices', type=int, default=10, help='Number of devices')
    parser.add_argument('--instructions', action='store_true', help='Print download instructions')
    
    args = parser.parse_args()
    
    if args.instructions:
        print_download_instructions()
    elif args.synthetic:
        generate_synthetic_lora_data(args.save_dir, num_devices=args.num_devices)
    elif args.process_real:
        process_real_lora_data(args.raw_dir, args.save_dir)
    else:
        print_download_instructions()
        print("\nGenerating synthetic data for pipeline testing...")
        generate_synthetic_lora_data(args.save_dir, num_devices=args.num_devices)
