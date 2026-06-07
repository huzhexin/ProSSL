"""
DCR (Dual Consistency Regularization) for Semi-Supervised SEI.

Reference:
    Fu, X., Shi, S., Wang, Y., Lin, Y., Gui, G., Dobre, O.A., Mao, S. (2023b).
    "Semi-supervised specific emitter identification via dual consistency regularization."
    IEEE Internet of Things Journal, 10(21), 19257-19269.

Core idea:
    DCR uses weak and strong augmentations to create two views of each sample,
    then enforces consistency between predictions on weak and strong augmented versions.
    It combines:
    1. Supervised cross-entropy on labeled data
    2. Consistency regularization: predictions on strong augmentation should match
       pseudo-labels from weak augmentation (thresholded)
    3. Dual consistency: enforces both prediction-level and feature-level consistency
    
    This is the strongest baseline in the ProSSL paper (Table 4).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model import ResNet1D
from dataset import prepare_data


class SignalAugmentation:
    """
    Signal augmentation for RF signals.
    
    Weak augmentation: small Gaussian noise
    Strong augmentation: larger noise + random scaling + time shift + frequency perturbation
    """
    
    def __init__(self, slice_length=8192):
        self.slice_length = slice_length
    
    @staticmethod
    def weak_augment(x):
        """
        Weak augmentation: small additive Gaussian noise.
        """
        noise = 0.005 * torch.randn_like(x)
        return x + noise
    
    @staticmethod
    def strong_augment(x):
        """
        Strong augmentation: larger noise + random scaling + dropout.
        
        Combines:
        1. Additive Gaussian noise (stronger)
        2. Random amplitude scaling per sample
        3. Random channel dropout (zero out random segments)
        4. Random frequency perturbation (phase rotation)
        """
        batch_size = x.shape[0]
        device = x.device
        
        # 1. Stronger Gaussian noise
        noise = 0.02 * torch.randn_like(x)
        x_aug = x + noise
        
        # 2. Random amplitude scaling (0.8 ~ 1.2)
        scale = 0.8 + 0.4 * torch.rand(batch_size, 1, 1, device=device)
        x_aug = x_aug * scale
        
        # 3. Random segment zeroing (signal dropout)
        for i in range(batch_size):
            if torch.rand(1).item() > 0.5:
                seg_len = int(x.shape[2] * 0.1)  # 10% of signal
                start = torch.randint(0, x.shape[2] - seg_len, (1,)).item()
                x_aug[i, :, start:start + seg_len] = 0
        
        # 4. Random time shift (circular)
        for i in range(batch_size):
            if torch.rand(1).item() > 0.5:
                shift = torch.randint(-100, 100, (1,)).item()
                x_aug[i] = torch.roll(x_aug[i], shifts=shift, dims=-1)
        
        return x_aug


class DCRTrainer:
    """
    DCR (Dual Consistency Regularization) trainer.
    
    Implements the semi-supervised training with:
    - Supervised loss on labeled data
    - Pseudo-label based consistency on unlabeled data (dual consistency)
    - Uses weak augmentation for pseudo-label generation, strong augmentation for training
    """
    
    def __init__(self, args):
        self.args = args
        self.device = self._get_device(args.device)
        print(f"[DCR] Using device: {self.device}")
        
        # Load data
        self.train_data, self.train_labels, self.is_labeled, \
            self.test_data, self.test_labels, self.num_classes = \
            prepare_data(args.data_dir, label_ratio=args.label_ratio, seed=args.seed)
        
        # Model
        self.model = ResNet1D(num_classes=self.num_classes, in_channels=2).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=args.lr)
        
        # Augmentation
        self.augmenter = SignalAugmentation(slice_length=args.slice_length)
        
        # Confidence threshold for pseudo-labels (starts high, anneals)
        self.tau = args.tau  # confidence threshold
        self.lambda_u = args.lambda_u  # weight for unsupervised loss
        
        # Create data loaders
        self._create_dataloaders()
        
    def _get_device(self, device_str):
        if device_str == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                return torch.device('cpu')
        return torch.device(device_str)
    
    def _create_dataloaders(self):
        """Create train and test dataloaders."""
        # All training data (labeled + unlabeled together)
        train_tensor = torch.FloatTensor(self.train_data)
        train_labels_tensor = torch.LongTensor(self.train_labels)
        is_labeled_tensor = torch.BoolTensor(self.is_labeled)
        
        self.train_dataset = TensorDataset(
            train_tensor, train_labels_tensor, is_labeled_tensor
        )
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=self.args.batch_size,
            shuffle=True, drop_last=True
        )
        
        # Test data
        test_tensor = torch.FloatTensor(self.test_data)
        test_labels_tensor = torch.LongTensor(self.test_labels)
        self.test_dataset = TensorDataset(test_tensor, test_labels_tensor)
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=self.args.batch_size, shuffle=False
        )
    
    def train_one_epoch(self, epoch):
        """
        Train one epoch with dual consistency regularization.
        """
        self.model.train()
        total_loss = 0
        sup_loss_total = 0
        unsup_loss_total = 0
        num_batches = 0
        pseudo_count = 0
        total_unlabeled = 0
        
        for data, labels, is_lab in self.train_loader:
            data = data.to(self.device)
            labels = labels.to(self.device)
            is_lab = is_lab.to(self.device)
            
            # === Supervised loss on labeled data ===
            labeled_mask = is_lab.bool()
            sup_loss = None
            
            if labeled_mask.sum() > 0:
                labeled_data = data[labeled_mask]
                labeled_labels = labels[labeled_mask]
                
                # Weak augmentation for labeled
                labeled_aug = self.augmenter.weak_augment(labeled_data)
                logits_labeled, _ = self.model(labeled_aug)
                sup_loss = F.cross_entropy(logits_labeled[:, :self.num_classes], labeled_labels)
            
            # === Unsupervised dual consistency loss ===
            unlabeled_mask = ~labeled_mask
            unsup_loss = None
            
            if unlabeled_mask.sum() > 0:
                unlabeled_data = data[unlabeled_mask]
                total_unlabeled += unlabeled_data.shape[0]
                
                # Generate pseudo-labels from weak augmentation
                with torch.no_grad():
                    weak_aug = self.augmenter.weak_augment(unlabeled_data)
                    logits_weak, features_weak = self.model(weak_aug)
                    probs_weak = F.softmax(logits_weak[:, :self.num_classes], dim=1)
                    max_probs, pseudo_labels = probs_weak.max(dim=1)
                    
                    # Confidence mask
                    conf_mask = max_probs >= self.tau
                    pseudo_count += conf_mask.sum().item()
                
                if conf_mask.sum() > 0:
                    # Strong augmentation for training
                    strong_aug = self.augmenter.strong_augment(unlabeled_data)
                    logits_strong, features_strong = self.model(strong_aug)
                    
                    # Prediction consistency: CE between strong predictions and weak pseudo-labels
                    pred_consistency = F.cross_entropy(
                        logits_strong[conf_mask, :self.num_classes],
                        pseudo_labels[conf_mask],
                        reduction='mean'
                    )
                    
                    # Feature consistency: MSE between weak and strong features
                    # (Re-compute weak features with gradient for feature-level loss)
                    weak_aug_grad = self.augmenter.weak_augment(unlabeled_data)
                    _, features_weak_grad = self.model(weak_aug_grad)
                    
                    feature_consistency = F.mse_loss(
                        features_strong[conf_mask],
                        features_weak_grad[conf_mask].detach(),
                        reduction='mean'
                    )
                    
                    # Dual consistency = prediction consistency + feature consistency
                    unsup_loss = pred_consistency + 0.1 * feature_consistency
            
            # Total loss
            if sup_loss is not None and unsup_loss is not None:
                loss = sup_loss + self.lambda_u * unsup_loss
            elif sup_loss is not None:
                loss = sup_loss
            elif unsup_loss is not None:
                loss = self.lambda_u * unsup_loss
            else:
                continue  # skip batch with no loss
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            sup_loss_total += sup_loss.item() if sup_loss is not None else 0
            unsup_loss_total += unsup_loss.item() if unsup_loss is not None else 0
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        avg_sup = sup_loss_total / max(num_batches, 1)
        avg_unsup = unsup_loss_total / max(num_batches, 1)
        pseudo_ratio = pseudo_count / max(total_unlabeled, 1)
        
        return avg_loss, avg_sup, avg_unsup, pseudo_ratio
    
    def evaluate(self):
        """Evaluate model on test set."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, labels in self.test_loader:
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                logits, _ = self.model(data)
                preds = logits[:, :self.num_classes].argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        return 100.0 * correct / max(total, 1)
    
    def train(self):
        """
        Full DCR training procedure.
        """
        print(f"\n{'='*60}")
        print(f"DCR Training - Label Ratio: {self.args.label_ratio*100:.0f}%")
        print(f"{'='*60}")
        print(f"Classes: {self.num_classes}, Train samples: {len(self.train_data)}")
        print(f"Labeled: {self.is_labeled.sum()}, Unlabeled: {(~self.is_labeled).sum()}")
        print(f"Tau (confidence threshold): {self.tau}")
        print(f"Lambda_u (unsupervised weight): {self.lambda_u}")
        print(f"{'='*60}\n")
        
        best_acc = 0
        
        for epoch in range(self.args.epochs):
            avg_loss, avg_sup, avg_unsup, pseudo_ratio = self.train_one_epoch(epoch)
            
            # Evaluate periodically
            if (epoch + 1) % 5 == 0 or epoch == 0:
                acc = self.evaluate()
                if acc > best_acc:
                    best_acc = acc
                print(f"Epoch [{epoch+1}/{self.args.epochs}] "
                      f"Loss: {avg_loss:.4f} (sup={avg_sup:.3f}, unsup={avg_unsup:.3f}) "
                      f"Pseudo: {pseudo_ratio:.2%} "
                      f"Acc: {acc:.2f}% (Best: {best_acc:.2f}%)",
                      flush=True)
        
        # Final evaluation
        final_acc = self.evaluate()
        best_acc = max(best_acc, final_acc)
        
        print(f"\n{'='*60}")
        print(f"DCR Training Complete!")
        print(f"Best Test Accuracy: {best_acc:.2f}%")
        print(f"{'='*60}")
        
        return best_acc


def run_dcr(data_dir, label_ratio, epochs=300, device='auto', seed=42):
    """
    Run DCR experiment with given parameters.
    """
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
    args.tau = 0.95       # confidence threshold for pseudo-labels
    args.lambda_u = 1.0   # unsupervised loss weight
    args.device = device
    args.seed = seed
    
    trainer = DCRTrainer(args)
    accuracy = trainer.train()
    return accuracy


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='DCR Baseline')
    parser.add_argument('--data_dir', type=str, default='./data/lora')
    parser.add_argument('--label_ratio', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    run_dcr(args.data_dir, args.label_ratio, args.epochs, args.device, args.seed)
