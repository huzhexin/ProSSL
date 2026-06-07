"""
Prepare LoRa-like dataset for ProSSL experiment.

Strategy:
- Use the real IQ_1.dat (Device1 from Oregon State LoRa dataset) as base signal.
- Generate 10 "virtual devices" by applying device-specific hardware impairments:
  - IQ imbalance (gain and phase mismatch)
  - Power amplifier nonlinearity (3rd and 5th order)
  - Frequency offset (CFO)
  - Additive noise at realistic SNR levels
- This follows the signal model described in the paper (Eqs. 1-5).
- Each device: 10 samples, 200 slices per sample, slice_length=8192
- Total: 10 * 10 * 200 = 20000 slices

Output: data/lora/lora_data.npy (20000, 2, 8192), data/lora/lora_labels.npy (20000,)
"""

import os
import numpy as np
from pathlib import Path


def apply_iq_imbalance(signal, gain_mismatch, phase_mismatch):
    """
    Apply IQ imbalance to complex signal (Eq. 1 in paper).
    
    x_iq(t) = a * s(t) + b * conj(s(t))
    where a = cos(phi) + j*sin(phi), b = epsilon*(cos(phi) - j*sin(phi))
    """
    epsilon = gain_mismatch
    phi = phase_mismatch
    
    a = np.cos(phi) + 1j * np.sin(phi)
    b = epsilon * (np.cos(phi) - 1j * np.sin(phi))
    
    return a * signal + b * np.conj(signal)


def apply_pa_nonlinearity(signal, alpha1, alpha3, alpha5):
    """
    Apply power amplifier nonlinearity (Eq. 3 in paper).
    
    x_pa(t) = alpha1*x + alpha3*|x|^2*x + alpha5*|x|^4*x
    """
    abs_sq = np.abs(signal) ** 2
    return alpha1 * signal + alpha3 * abs_sq * signal + alpha5 * abs_sq**2 * signal


def apply_cfo(signal, cfo_hz, sample_rate=1e6):
    """
    Apply carrier frequency offset.
    """
    t = np.arange(len(signal)) / sample_rate
    return signal * np.exp(1j * 2 * np.pi * cfo_hz * t)


def add_awgn(signal, snr_db):
    """Add AWGN noise at specified SNR (Eq. 4 in paper)."""
    signal_power = np.mean(np.abs(signal) ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
    )
    return signal + noise


def min_max_normalize(data):
    """Min-max normalization per channel (Eq. 24 in paper)."""
    for ch in range(data.shape[0]):
        x_min = data[ch].min()
        x_max = data[ch].max()
        if x_max - x_min > 1e-8:
            data[ch] = (data[ch] - x_min) / (x_max - x_min)
    return data


def generate_device_params(num_devices=10, seed=42):
    """
    Generate unique hardware impairment parameters for each device.
    Parameters are drawn from realistic ranges.
    """
    rng = np.random.RandomState(seed)
    
    devices = []
    for i in range(num_devices):
        params = {
            'gain_mismatch': rng.uniform(0.01, 0.05),      # IQ gain mismatch
            'phase_mismatch': rng.uniform(0.01, 0.08),     # IQ phase mismatch (radians)
            'alpha1': 1.0 + rng.uniform(-0.02, 0.02),      # PA linear gain
            'alpha3': rng.uniform(-0.08, 0.08),             # PA 3rd order
            'alpha5': rng.uniform(-0.02, 0.02),             # PA 5th order
            'cfo_hz': rng.uniform(-500, 500),               # Carrier frequency offset
            'snr_db': rng.uniform(15, 30),                  # Operating SNR
        }
        devices.append(params)
    
    return devices


def prepare_lora_dataset(data_dir='./data', save_dir='./data/lora',
                          num_devices=10, num_samples=10, 
                          num_slices_per_sample=200, slice_length=8192,
                          seed=42):
    """
    Prepare the LoRa dataset from raw IQ data.
    
    Args:
        data_dir: directory containing IQ_1.dat
        save_dir: output directory for processed data
        num_devices: number of virtual devices (K=10 as in paper)
        num_samples: samples per device (10 as in paper)
        num_slices_per_sample: slices per sample (200 as in paper)
        slice_length: slice length (8192 for LoRa as in paper)
        seed: random seed
    """
    np.random.seed(seed)
    
    # Load real IQ data
    iq_path = os.path.join(data_dir, 'IQ_1.dat')
    if not os.path.exists(iq_path):
        raise FileNotFoundError(f"Cannot find {iq_path}. Please ensure the LoRa IQ data is available.")
    
    print(f"Loading raw IQ data from {iq_path}...")
    raw_data = np.fromfile(iq_path, dtype=np.float32)
    
    # IQ data is interleaved: I1, Q1, I2, Q2, ...
    num_complex_samples = len(raw_data) // 2
    complex_signal = raw_data[0::2] + 1j * raw_data[1::2]
    print(f"Loaded {num_complex_samples} complex samples ({len(raw_data)} float32 values)")
    
    # Total slices needed per device
    total_length_needed = num_samples * num_slices_per_sample * slice_length
    print(f"Need {total_length_needed} samples per device ({total_length_needed/1e6:.1f}M)")
    
    if num_complex_samples < total_length_needed:
        # Repeat signal if not long enough
        repeats = int(np.ceil(total_length_needed / num_complex_samples))
        complex_signal = np.tile(complex_signal, repeats)[:total_length_needed]
        print(f"Extended signal by repeating {repeats}x")
    else:
        complex_signal = complex_signal[:total_length_needed]
    
    # Generate device-specific parameters
    device_params = generate_device_params(num_devices, seed=seed)
    
    # Generate data for each device
    all_data = []
    all_labels = []
    
    os.makedirs(save_dir, exist_ok=True)
    
    for device_id in range(num_devices):
        params = device_params[device_id]
        print(f"\nDevice {device_id+1}/{num_devices}: "
              f"gain={params['gain_mismatch']:.4f}, "
              f"phase={params['phase_mismatch']:.4f}, "
              f"PA3={params['alpha3']:.4f}, "
              f"CFO={params['cfo_hz']:.1f}Hz")
        
        # Apply device-specific impairments
        sig = complex_signal.copy()
        
        # 1. Apply IQ imbalance
        sig = apply_iq_imbalance(sig, params['gain_mismatch'], params['phase_mismatch'])
        
        # 2. Apply PA nonlinearity
        sig = apply_pa_nonlinearity(sig, params['alpha1'], params['alpha3'], params['alpha5'])
        
        # 3. Apply CFO
        sig = apply_cfo(sig, params['cfo_hz'])
        
        # 4. Extract slices for each sample
        for sample_idx in range(num_samples):
            # Each sample gets a different noise realization and slightly different SNR
            sample_snr = params['snr_db'] + np.random.uniform(-2, 2)
            
            sample_start = sample_idx * num_slices_per_sample * slice_length
            sample_signal = sig[sample_start:sample_start + num_slices_per_sample * slice_length]
            
            # Add noise
            sample_signal = add_awgn(sample_signal, sample_snr)
            
            # Extract slices
            for slice_idx in range(num_slices_per_sample):
                start = slice_idx * slice_length
                end = start + slice_length
                slice_complex = sample_signal[start:end]
                
                # Convert to IQ channels (2, slice_length)
                iq_slice = np.stack([slice_complex.real, slice_complex.imag], axis=0).astype(np.float32)
                
                # Min-max normalize
                iq_slice = min_max_normalize(iq_slice)
                
                all_data.append(iq_slice)
                all_labels.append(device_id)
    
    # Convert to numpy arrays
    all_data = np.array(all_data, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)
    
    print(f"\n{'='*60}")
    print(f"Dataset generated:")
    print(f"  Data shape: {all_data.shape}")
    print(f"  Labels shape: {all_labels.shape}")
    print(f"  Number of classes: {len(np.unique(all_labels))}")
    print(f"  Samples per class: {np.bincount(all_labels)}")
    print(f"  Value range: [{all_data.min():.4f}, {all_data.max():.4f}]")
    
    # Save
    np.save(os.path.join(save_dir, 'lora_data.npy'), all_data)
    np.save(os.path.join(save_dir, 'lora_labels.npy'), all_labels)
    print(f"\nSaved to: {save_dir}/")
    print(f"  lora_data.npy: {all_data.nbytes / 1e6:.1f} MB")
    print(f"  lora_labels.npy: {all_labels.nbytes / 1e3:.1f} KB")
    
    return all_data, all_labels


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Prepare LoRa dataset')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Directory containing raw IQ .dat files')
    parser.add_argument('--save_dir', type=str, default='./data/lora',
                        help='Output directory')
    parser.add_argument('--num_devices', type=int, default=10)
    parser.add_argument('--num_samples', type=int, default=10)
    parser.add_argument('--num_slices', type=int, default=200)
    parser.add_argument('--slice_length', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    prepare_lora_dataset(
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        num_devices=args.num_devices,
        num_samples=args.num_samples,
        num_slices_per_sample=args.num_slices,
        slice_length=args.slice_length,
        seed=args.seed
    )
