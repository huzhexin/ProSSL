"""
Loss functions for ProSSL.

The total loss is defined as (Eq. 17):
    L_total = alpha * L_l + beta * L_p + gamma * L_u + L_c

Where:
    L_l: Cross-entropy loss for labeled samples (Eq. 9)
    L_p: Pseudo-label loss for confidently clustered unlabeled samples (Eq. 10)
    L_u: Uncertainty loss for low-confidence unlabeled samples (Eq. 11)
    L_c: Contrastive loss based on positive & negative pairs (Eq. 16)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProSSLLoss(nn.Module):
    """
    Composite loss function for ProSSL framework.
    
    Components:
    1. Cross-entropy for labeled data
    2. Pseudo-label cross-entropy for confident pseudo-labeled data
    3. Uncertainty loss directing low-confidence samples to K+1 class
    4. Contrastive loss (Euclidean + Cosine) for feature learning
    """
    
    def __init__(self, num_classes, alpha=0.2, beta=0.1, gamma=0.2, epsilon=1e-8):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.epsilon = epsilon
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
        
    def labeled_loss(self, logits, labels):
        """
        Cross-entropy loss for labeled samples (Eq. 9).
        
        Args:
            logits: (N_l, K+1) predictions for labeled samples
            labels: (N_l,) ground truth labels (0 to K-1)
        """
        if len(labels) == 0:
            return torch.tensor(0.0, device=logits.device)
        return self.ce_loss(logits, labels).mean()
    
    def pseudo_label_loss(self, logits, pseudo_labels, mask):
        """
        Cross-entropy loss for pseudo-labeled samples (Eq. 10).
        
        Args:
            logits: (N, K+1) predictions
            pseudo_labels: (N,) pseudo labels
            mask: (N,) boolean mask indicating which samples have pseudo-labels
        """
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        
        loss = self.ce_loss(logits[mask], pseudo_labels[mask])
        return loss.mean()
    
    def uncertainty_loss(self, logits, unlabeled_mask, pseudo_mask):
        """
        Uncertainty loss for low-confidence unlabeled samples (Eq. 11).
        Directs samples without pseudo-labels to the K+1 "uncertain" class.
        
        Args:
            logits: (N, K+1) predictions
            unlabeled_mask: (N,) mask for unlabeled samples
            pseudo_mask: (N,) mask for samples that already have pseudo-labels
        """
        # Samples that are unlabeled AND don't have pseudo-labels
        uncertain_mask = unlabeled_mask & (~pseudo_mask)
        
        if uncertain_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        
        # Target is the K+1 class (index = num_classes)
        uncertain_target = torch.full(
            (uncertain_mask.sum(),), self.num_classes, 
            dtype=torch.long, device=logits.device
        )
        
        loss = self.ce_loss(logits[uncertain_mask], uncertain_target)
        return loss.mean()
    
    def contrastive_loss(self, features1, features2, labels, is_labeled, 
                          pseudo_labels, cluster_mask=None):
        """
        Contrastive loss combining Euclidean distance and cosine similarity (Eq. 16).
        
        L_c = L+_dist + L-_dist + L+_sim + L-_sim
        
        Positive pairs: slices from the same signal
        Negative pairs: slices from different signals
        
        Args:
            features1: (B, D) features from slice 1
            features2: (B, D) features from slice 2
            labels: (B,) labels (ground truth or pseudo)
            is_labeled: (B,) boolean mask
            pseudo_labels: (B,) pseudo labels
            cluster_mask: (B, B) binary mask indicating same-cluster pairs
        """
        batch_size = features1.shape[0]
        device = features1.device
        
        # Determine effective labels for each sample
        effective_labels = labels.clone()
        has_pseudo = pseudo_labels >= 0
        effective_labels[~is_labeled & has_pseudo] = pseudo_labels[~is_labeled & has_pseudo]
        
        # === Positive pair loss (same signal, two slices) ===
        # Euclidean distance for positive pairs (Eq. 12)
        pos_dist = torch.norm(features1 - features2, p=2, dim=1)  # (B,)
        L_pos_dist = -torch.log(1 - torch.tanh(pos_dist) + self.epsilon).mean()
        
        # Cosine similarity for positive pairs (Eq. 14)
        cos_sim_pos = F.cosine_similarity(features1, features2, dim=1)  # (B,)
        L_pos_sim = -torch.log(cos_sim_pos.clamp(min=0) + self.epsilon).mean()
        
        # === Negative pair loss (different signals) ===
        # Sample negative pairs from the batch
        # Use features1 across different batch elements
        L_neg_dist = torch.tensor(0.0, device=device)
        L_neg_sim = torch.tensor(0.0, device=device)
        
        if batch_size > 1:
            # Sample a limited number of negative pairs for efficiency
            # Negative pairs: samples from different classes
            max_neg_pairs = min(batch_size * 4, batch_size * (batch_size - 1) // 2)
            
            neg_pairs_i = []
            neg_pairs_j = []
            for i in range(batch_size):
                for j in range(i + 1, min(i + 5, batch_size)):
                    if effective_labels[i] != effective_labels[j]:
                        neg_pairs_i.append(i)
                        neg_pairs_j.append(j)
                        if len(neg_pairs_i) >= max_neg_pairs:
                            break
                if len(neg_pairs_i) >= max_neg_pairs:
                    break
            
            if len(neg_pairs_i) > 0:
                neg_i = torch.tensor(neg_pairs_i, device=device)
                neg_j = torch.tensor(neg_pairs_j, device=device)
                
                # Euclidean distance for negative pairs (Eq. 13)
                neg_dists = torch.norm(features1[neg_i] - features1[neg_j], p=2, dim=1)
                L_neg_dist = -torch.log(torch.tanh(neg_dists) + self.epsilon).mean()
                
                # Cosine similarity for negative pairs (Eq. 15)
                features1_norm = F.normalize(features1, p=2, dim=1)
                neg_cos = F.cosine_similarity(features1_norm[neg_i], features1_norm[neg_j], dim=1)
                L_neg_sim = -torch.log(torch.clamp(1 - neg_cos, min=0) + self.epsilon).mean()
        
        # Total contrastive loss (Eq. 16)
        L_c = L_pos_dist + L_neg_dist + L_pos_sim + L_neg_sim
        
        return L_c
    
    def forward(self, logits1, logits2, features1, features2, 
                labels, is_labeled, pseudo_labels, cluster_mask=None):
        """
        Compute total ProSSL loss (Eq. 17).
        
        Args:
            logits1: (B, K+1) logits from slice 1
            logits2: (B, K+1) logits from slice 2
            features1: (B, D) features from slice 1
            features2: (B, D) features from slice 2
            labels: (B,) ground truth labels
            is_labeled: (B,) boolean mask for labeled samples
            pseudo_labels: (B,) pseudo labels (-1 if none)
        """
        device = logits1.device
        batch_size = logits1.shape[0]
        
        # Use average logits of two slices
        logits = (logits1 + logits2) / 2
        
        # 1. Labeled loss (Eq. 9)
        labeled_mask = is_labeled.bool()
        if labeled_mask.sum() > 0:
            L_l = self.labeled_loss(logits[labeled_mask], labels[labeled_mask])
        else:
            L_l = torch.tensor(0.0, device=device)
        
        # 2. Pseudo-label loss (Eq. 10)
        pseudo_mask = (pseudo_labels >= 0) & (~labeled_mask)
        L_p = self.pseudo_label_loss(logits, pseudo_labels, pseudo_mask)
        
        # 3. Uncertainty loss (Eq. 11)
        unlabeled_mask = ~labeled_mask
        L_u = self.uncertainty_loss(logits, unlabeled_mask, pseudo_mask)
        
        # 4. Contrastive loss (Eq. 16)
        L_c = self.contrastive_loss(features1, features2, labels, is_labeled,
                                     pseudo_labels, cluster_mask)
        
        # Total loss (Eq. 17)
        L_total = self.alpha * L_l + self.beta * L_p + self.gamma * L_u + L_c
        
        return L_total, {
            'L_l': L_l.item(),
            'L_p': L_p.item(),
            'L_u': L_u.item(),
            'L_c': L_c.item(),
            'L_total': L_total.item()
        }
