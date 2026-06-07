"""
ProSSL Training Script.

Implements the full progressive semi-supervised learning pipeline:
1. Main training loop with composite loss
2. Iterative clustering and pseudo-label refinement
3. Final fine-tuning with all labeled + pseudo-labeled data

Following Algorithm 1 in the paper.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset

from model import ResNet1D
from losses import ProSSLLoss
from clustering import PseudoLabelRefiner
from dataset import prepare_data


def parse_args():
    parser = argparse.ArgumentParser(description='ProSSL Training')
    parser.add_argument('--data_dir', type=str, default='./data/lora', help='Data directory')
    parser.add_argument('--label_ratio', type=float, default=0.1, help='Label ratio')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes K')
    parser.add_argument('--slice_length', type=int, default=8192, help='Slice length')
    parser.add_argument('--batch_size', type=int, default=20, help='Batch size')
    parser.add_argument('--epochs', type=int, default=300, help='Total training epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--alpha', type=float, default=0.2, help='Weight for L_l')
    parser.add_argument('--beta', type=float, default=0.1, help='Weight for L_p')
    parser.add_argument('--gamma', type=float, default=0.2, help='Weight for L_u')
    parser.add_argument('--E_step', type=int, default=20, help='Epochs per clustering cycle')
    parser.add_argument('--C_theta', type=int, default=3, help='Class diversity threshold')
    parser.add_argument('--L_prime', type=float, default=0.1, help='Loss convergence threshold')
    parser.add_argument('--E_f', type=int, default=50, help='Fine-tuning epochs')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='auto', help='Device (cuda/cpu/auto)')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Save directory')
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_str):
    if device_str == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    return torch.device(device_str)


class ProSSLTrainer:
    """
    Full ProSSL training pipeline implementing Algorithm 1.
    """
    
    def __init__(self, args):
        self.args = args
        self.device = get_device(args.device)
        print(f"Using device: {self.device}")
        
        # Load and prepare data
        self.train_data, self.train_labels, self.is_labeled, \
            self.test_data, self.test_labels, self.num_classes = \
            prepare_data(args.data_dir, label_ratio=args.label_ratio, seed=args.seed)
        
        if args.num_classes != self.num_classes:
            print(f"Warning: specified num_classes={args.num_classes}, but data has {self.num_classes} classes")
            self.num_classes = self.num_classes
        
        # Create model
        self.model = ResNet1D(num_classes=self.num_classes, in_channels=2).to(self.device)
        
        # Create loss function
        self.criterion = ProSSLLoss(
            num_classes=self.num_classes,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma
        )
        
        # Create optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=args.lr)
        
        # Create pseudo-label refiner
        self.refiner = PseudoLabelRefiner(
            num_classes=self.num_classes,
            E_step=args.E_step,
            C_theta=args.C_theta,
            L_prime=args.L_prime
        )
        
        # Pseudo labels array (-1 means no pseudo label)
        self.pseudo_labels = -np.ones(len(self.train_data), dtype=np.int64)
        
        # Create data loaders
        self._create_dataloaders()
        
        # Save directory
        os.makedirs(args.save_dir, exist_ok=True)
        
    def _create_dataloaders(self):
        """Create train and test dataloaders."""
        # Training data - store indices for pseudo-label lookup
        self.train_indices = np.arange(len(self.train_data))
        
        train_tensor = torch.FloatTensor(self.train_data)
        train_labels_tensor = torch.LongTensor(self.train_labels)
        is_labeled_tensor = torch.BoolTensor(self.is_labeled)
        indices_tensor = torch.LongTensor(self.train_indices)
        
        self.train_dataset = TensorDataset(
            train_tensor, train_labels_tensor, is_labeled_tensor, indices_tensor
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
    
    @staticmethod
    def _augment_view(data, strength=0.02):
        """
        Create an augmented view for contrastive learning.
        Simulates extracting different slices from the same signal:
        - Additive noise
        - Random amplitude scaling
        - Small circular time shift
        """
        batch_size = data.shape[0]
        device = data.device
        
        # Additive noise
        aug = data + strength * torch.randn_like(data)
        
        # Random amplitude scaling (0.9 ~ 1.1)
        scale = 0.9 + 0.2 * torch.rand(batch_size, 1, 1, device=device)
        aug = aug * scale
        
        # Random circular shift (small)
        for i in range(batch_size):
            shift = torch.randint(-50, 50, (1,)).item()
            aug[i] = torch.roll(aug[i], shifts=shift, dims=-1)
        
        return aug

    def train_one_epoch(self, epoch):
        """
        Train for one epoch with composite loss.
        
        Each sample provides two "slices" for contrastive learning.
        We use data augmentation to create two views (simulating two random slices).
        """
        self.model.train()
        total_loss = 0
        loss_components = {'L_l': 0, 'L_p': 0, 'L_u': 0, 'L_c': 0}
        num_batches = 0
        
        for batch_idx, (data, labels, is_lab, indices) in enumerate(self.train_loader):
            data = data.to(self.device)
            labels = labels.to(self.device)
            is_lab = is_lab.to(self.device)
            
            # Create two augmented views for contrastive learning
            data_view1 = self._augment_view(data, strength=0.01)
            data_view2 = self._augment_view(data, strength=0.02)
            
            # Forward pass for both views
            logits1, features1 = self.model(data_view1)
            logits2, features2 = self.model(data_view2)
            
            # Get pseudo-labels for this batch using indices
            pseudo_labels_batch = torch.tensor(
                self.pseudo_labels[indices.cpu().numpy()], dtype=torch.long, device=self.device
            )
            
            # Compute loss
            loss, loss_dict = self.criterion(
                logits1, logits2, features1, features2,
                labels, is_lab, pseudo_labels_batch
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            for k in loss_components:
                loss_components[k] += loss_dict.get(k, 0)
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        avg_components = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
        
        return avg_loss, avg_components
    
    def collect_predictions(self):
        """
        Collect predictions for all training samples for clustering analysis.
        """
        self.model.eval()
        all_preds = []
        all_features = []
        
        with torch.no_grad():
            # Process in batches
            train_tensor = torch.FloatTensor(self.train_data)
            for i in range(0, len(train_tensor), self.args.batch_size):
                batch = train_tensor[i:i + self.args.batch_size].to(self.device)
                logits, features = self.model(batch)
                preds = logits[:, :self.num_classes].argmax(dim=1)
                all_preds.append(preds.cpu())
                all_features.append(features.cpu())
        
        all_preds = torch.cat(all_preds).numpy()
        all_features = torch.cat(all_features).numpy()
        
        return all_preds, all_features
    
    def update_predictions_for_refiner(self):
        """Update the refiner with current epoch's predictions."""
        preds, features = self.collect_predictions()
        
        # Update predictions for unlabeled samples
        unlabeled_indices = np.where(~self.is_labeled)[0]
        self.refiner.update_predictions(unlabeled_indices, preds[unlabeled_indices])
        self.refiner.epoch_counter += 1
        
        return preds, features
    
    def run_clustering(self):
        """Execute clustering and pseudo-label refinement."""
        print("\n  [Clustering] Running iterative clustering...")
        
        unlabeled_indices = np.where(~self.is_labeled)[0]
        labeled_indices = np.where(self.is_labeled)[0]
        
        new_labels, converged = self.refiner.run_clustering_iteration(
            unlabeled_indices.tolist(),
            labeled_indices.tolist(),
            self.train_labels,
            self.is_labeled
        )
        
        # Update pseudo-labels
        self.pseudo_labels = self.refiner.get_pseudo_labels_array(len(self.train_data))
        
        stats = self.refiner.get_stats()
        print(f"  [Clustering] New pseudo-labels: {len(new_labels)}, "
              f"Total pseudo-labeled: {stats['num_pseudo_labeled']}, "
              f"Clusters: {stats['num_clusters']}, "
              f"Converged: {converged}")
        
        return converged
    
    def fine_tune(self):
        """
        Final fine-tuning using all labeled + pseudo-labeled data.
        (Last step in Algorithm 1)
        """
        print(f"\n{'='*60}")
        print(f"Fine-tuning for {self.args.E_f} epochs with labeled + pseudo-labeled data")
        print(f"{'='*60}")
        
        # Create fine-tuning dataset: labeled + pseudo-labeled samples
        ft_mask = self.is_labeled.copy()
        pseudo_mask = self.pseudo_labels >= 0
        ft_mask = ft_mask | pseudo_mask
        
        ft_indices = np.where(ft_mask)[0]
        ft_data = self.train_data[ft_indices]
        
        # Use ground truth for labeled, pseudo-labels for others
        ft_labels = np.zeros(len(ft_indices), dtype=np.int64)
        for i, idx in enumerate(ft_indices):
            if self.is_labeled[idx]:
                ft_labels[i] = self.train_labels[idx]
            else:
                ft_labels[i] = self.pseudo_labels[idx]
        
        print(f"Fine-tuning samples: {len(ft_data)} "
              f"(labeled: {self.is_labeled[ft_indices].sum()}, "
              f"pseudo-labeled: {(~self.is_labeled[ft_indices]).sum()})")
        
        # Create fine-tuning dataloader
        ft_tensor = torch.FloatTensor(ft_data)
        ft_labels_tensor = torch.LongTensor(ft_labels)
        ft_dataset = TensorDataset(ft_tensor, ft_labels_tensor)
        ft_loader = DataLoader(ft_dataset, batch_size=self.args.batch_size, 
                              shuffle=True, drop_last=True)
        
        # Fine-tuning with standard cross-entropy
        ce_loss = nn.CrossEntropyLoss()
        
        best_acc = 0
        for epoch in range(self.args.E_f):
            self.model.train()
            total_loss = 0
            num_batches = 0
            
            for data, labels in ft_loader:
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                logits, _ = self.model(data)
                # Only use first K classes for fine-tuning
                loss = ce_loss(logits[:, :self.num_classes], labels)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / max(num_batches, 1)
            
            # Evaluate
            if (epoch + 1) % 10 == 0 or epoch == self.args.E_f - 1:
                acc = self.evaluate()
                if acc > best_acc:
                    best_acc = acc
                    self.save_model('best_model.pth')
                print(f"  Fine-tune Epoch [{epoch+1}/{self.args.E_f}] "
                      f"Loss: {avg_loss:.4f}, Test Acc: {acc:.2f}%")
        
        return best_acc
    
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
                # Only use first K classes for prediction
                preds = logits[:, :self.num_classes].argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        accuracy = 100.0 * correct / max(total, 1)
        return accuracy
    
    def save_model(self, filename):
        """Save model checkpoint."""
        path = os.path.join(self.args.save_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes,
            'args': vars(self.args)
        }, path)
    
    def train(self):
        """
        Full ProSSL training procedure (Algorithm 1).
        """
        print(f"\n{'='*60}")
        print(f"ProSSL Training - Label Ratio: {self.args.label_ratio*100:.0f}%")
        print(f"{'='*60}")
        print(f"Classes: {self.num_classes}, Train samples: {len(self.train_data)}")
        print(f"Labeled: {self.is_labeled.sum()}, Unlabeled: {(~self.is_labeled).sum()}")
        print(f"Hyperparameters: alpha={self.args.alpha}, beta={self.args.beta}, "
              f"gamma={self.args.gamma}")
        print(f"E_step={self.args.E_step}, C_theta={self.args.C_theta}, "
              f"L'={self.args.L_prime}")
        print(f"{'='*60}\n")
        
        best_acc = 0
        loss_converged = False
        clustering_done = False
        
        for epoch in range(self.args.epochs):
            # Main training
            avg_loss, loss_components = self.train_one_epoch(epoch)
            
            # Update predictions for refiner
            self.update_predictions_for_refiner()
            
            # Check loss convergence (Eq. 18)
            if not clustering_done:
                loss_converged = self.refiner.check_loss_convergence(avg_loss)
                
                # Check if ready for clustering
                if loss_converged and self.refiner.should_cluster():
                    converged = self.run_clustering()
                    
                    if converged:
                        clustering_done = True
                        print("\n  [Info] Clustering converged. Starting fine-tuning...", flush=True)
                        break
                    else:
                        # Reset for next cycle
                        self.refiner.reset_epoch_tracking()
            
            # Periodic evaluation - every epoch for progress tracking
            if (epoch + 1) % 2 == 0 or epoch == 0:
                acc = self.evaluate()
                if acc > best_acc:
                    best_acc = acc
                print(f"Epoch [{epoch+1}/{self.args.epochs}] "
                      f"Loss: {avg_loss:.4f} "
                      f"(L_l={loss_components['L_l']:.3f}, "
                      f"L_p={loss_components['L_p']:.3f}, "
                      f"L_u={loss_components['L_u']:.3f}, "
                      f"L_c={loss_components['L_c']:.3f}) "
                      f"Test Acc: {acc:.2f}% (Best: {best_acc:.2f}%)",
                      flush=True)
        
        # Fine-tuning phase
        final_acc = self.fine_tune()
        
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best Test Accuracy: {max(best_acc, final_acc):.2f}%")
        print(f"Label Ratio: {self.args.label_ratio*100:.0f}%")
        print(f"Pseudo-labeled samples: {(self.pseudo_labels >= 0).sum()}")
        print(f"{'='*60}")
        
        return max(best_acc, final_acc)


def main():
    args = parse_args()
    set_seed(args.seed)
    
    trainer = ProSSLTrainer(args)
    accuracy = trainer.train()
    
    return accuracy


if __name__ == '__main__':
    main()
