"""
Dataset class for ProSSL semi-supervised learning.

Handles:
- Loading preprocessed LoRa IQ data
- Splitting into labeled/unlabeled sets based on label ratio
- Train/test split (80%/20% as per paper)
- Random slice extraction (2 slices per sample for contrastive pairs)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class LoRaDataset(Dataset):
    """
    LoRa RF Fingerprint Dataset for semi-supervised SEI.
    
    Each sample returns two slices from the same signal for contrastive learning.
    """
    
    def __init__(self, data, labels, pseudo_labels=None, is_labeled=None):
        """
        Args:
            data: numpy array of shape (N, 2, slice_length) - IQ data
            labels: numpy array of shape (N,) - ground truth labels
            pseudo_labels: numpy array of shape (N,) or None - pseudo labels for unlabeled
            is_labeled: boolean array indicating which samples are labeled
        """
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
        self.pseudo_labels = pseudo_labels
        self.is_labeled = is_labeled if is_labeled is not None else np.ones(len(data), dtype=bool)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]  # (2, slice_length)
        y = self.labels[idx]
        is_lab = self.is_labeled[idx]
        
        # Get pseudo label if available
        if self.pseudo_labels is not None:
            pl = self.pseudo_labels[idx]
        else:
            pl = -1  # no pseudo label
        
        return x, y, is_lab, pl, idx


class ProSSLDataset(Dataset):
    """
    Dataset that provides two slices per sample for contrastive learning.
    
    Following the paper: "two slices are randomly extracted from each sample 
    to construct a training batch"
    """
    
    def __init__(self, samples, labels, slice_length=8192, is_labeled=None, 
                 pseudo_labels=None):
        """
        Args:
            samples: list of full-length signals, each of shape (2, total_length)
            labels: array of labels for each sample
            slice_length: length of each slice (8192 for LoRa, 4800 for ADS-B)
            is_labeled: boolean mask
            pseudo_labels: pseudo labels array
        """
        self.samples = samples
        self.labels = torch.LongTensor(labels)
        self.slice_length = slice_length
        self.is_labeled = is_labeled if is_labeled is not None else np.ones(len(samples), dtype=bool)
        self.pseudo_labels = pseudo_labels if pseudo_labels is not None else -np.ones(len(samples), dtype=np.int64)
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]  # (2, total_length)
        label = self.labels[idx]
        is_lab = self.is_labeled[idx]
        pl = self.pseudo_labels[idx]
        
        total_length = sample.shape[1]
        
        # Extract two random slices
        if total_length > self.slice_length:
            start1 = np.random.randint(0, total_length - self.slice_length)
            start2 = np.random.randint(0, total_length - self.slice_length)
        else:
            start1 = 0
            start2 = 0
        
        slice1 = torch.FloatTensor(sample[:, start1:start1 + self.slice_length])
        slice2 = torch.FloatTensor(sample[:, start2:start2 + self.slice_length])
        
        return slice1, slice2, label, is_lab, pl, idx


def prepare_data(data_dir, label_ratio=0.1, test_ratio=0.2, seed=42):
    """
    Prepare train/test data with specified label ratio.
    
    Args:
        data_dir: directory containing lora_data.npy and lora_labels.npy
        label_ratio: proportion of labeled data (5%, 10%, 20%, 50%, 90%)
        test_ratio: proportion of test data (20% as per paper)
        seed: random seed
    
    Returns:
        train_data, train_labels, is_labeled, test_data, test_labels
    """
    import os
    
    np.random.seed(seed)
    
    data = np.load(os.path.join(data_dir, 'lora_data.npy'))
    labels = np.load(os.path.join(data_dir, 'lora_labels.npy'))
    
    num_classes = len(np.unique(labels))
    print(f"Loaded data: {data.shape}, labels: {labels.shape}, classes: {num_classes}")
    
    # Train/test split - stratified
    train_indices = []
    test_indices = []
    
    for c in range(num_classes):
        class_indices = np.where(labels == c)[0]
        np.random.shuffle(class_indices)
        n_test = int(len(class_indices) * test_ratio)
        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])
    
    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    
    train_data = data[train_indices]
    train_labels = labels[train_indices]
    test_data = data[test_indices]
    test_labels = labels[test_indices]
    
    # Create labeled/unlabeled split - stratified
    is_labeled = np.zeros(len(train_data), dtype=bool)
    
    for c in range(num_classes):
        class_mask = train_labels == c
        class_indices = np.where(class_mask)[0]
        n_labeled = max(1, int(len(class_indices) * label_ratio))
        np.random.shuffle(class_indices)
        is_labeled[class_indices[:n_labeled]] = True
    
    n_labeled = is_labeled.sum()
    n_unlabeled = len(train_data) - n_labeled
    print(f"Train: {len(train_data)} (labeled: {n_labeled}, unlabeled: {n_unlabeled})")
    print(f"Test: {len(test_data)}")
    print(f"Label ratio: {n_labeled / len(train_data):.2%}")
    
    return train_data, train_labels, is_labeled, test_data, test_labels, num_classes


def get_dataloaders(data_dir, label_ratio=0.1, batch_size=20, slice_length=8192, 
                    seed=42, num_workers=0):
    """
    Create DataLoaders for training and testing.
    """
    train_data, train_labels, is_labeled, test_data, test_labels, num_classes = \
        prepare_data(data_dir, label_ratio=label_ratio, seed=seed)
    
    train_dataset = LoRaDataset(train_data, train_labels, is_labeled=is_labeled)
    test_dataset = LoRaDataset(test_data, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    
    return train_loader, test_loader, num_classes, is_labeled
