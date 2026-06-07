"""
Iterative Clustering and Pseudo-Label Refinement for ProSSL.

This module implements the core progressive pseudo-labeling strategy:
1. Prediction Stability Analysis (Eq. 19)
2. Class Diversity Assessment (Eq. 20)
3. Sub-cluster formation and merging (Eq. 21)
4. Convergence check (Eq. 18)
"""

import numpy as np
import torch
from collections import defaultdict, Counter


class PseudoLabelRefiner:
    """
    Iterative clustering and pseudo-label refinement.
    
    Implements the dual-constraint selector:
    - Prediction stability: majority class proportion >= 0.5
    - Class diversity: number of distinct predicted classes <= C_theta
    """
    
    def __init__(self, num_classes, E_step=20, C_theta=3, L_prime=0.1):
        """
        Args:
            num_classes: K (number of known classes)
            E_step: number of epochs per clustering cycle
            C_theta: class diversity threshold
            L_prime: loss convergence threshold (Eq. 18)
        """
        self.num_classes = num_classes
        self.E_step = E_step
        self.C_theta = C_theta
        self.L_prime = L_prime
        
        # Track predictions over epochs for stability analysis
        self.prediction_history = {}  # sample_idx -> list of predicted classes
        self.epoch_counter = 0
        self.cluster_start_epoch = None
        
        # Stable cluster set S_old^(n)
        self.stable_clusters = {}  # cluster_id -> set of sample indices
        self.cluster_labels = {}   # cluster_id -> assigned label
        self.pseudo_labels = {}    # sample_idx -> pseudo label
        
        # Loss tracking for convergence
        self.loss_history = []
        self.converged = False
        self.iteration_count = 0
        
    def reset_epoch_tracking(self):
        """Reset prediction history for new clustering cycle."""
        self.prediction_history = {}
        self.epoch_counter = 0
        self.cluster_start_epoch = None
        
    def update_predictions(self, sample_indices, predictions):
        """
        Record predictions for each sample in current epoch.
        
        Args:
            sample_indices: indices of samples in the batch
            predictions: predicted class for each sample (argmax of logits[:, :K])
        """
        for idx, pred in zip(sample_indices, predictions):
            idx = idx.item() if torch.is_tensor(idx) else idx
            pred = pred.item() if torch.is_tensor(pred) else pred
            
            if idx not in self.prediction_history:
                self.prediction_history[idx] = []
            self.prediction_history[idx].append(pred)
    
    def check_loss_convergence(self, current_loss):
        """
        Check if loss has converged (Eq. 18).
        
        Returns True if |L_total^(t+1) - L_total^t| < L'
        """
        self.loss_history.append(current_loss)
        
        if len(self.loss_history) >= 2:
            loss_diff = abs(self.loss_history[-1] - self.loss_history[-2])
            if loss_diff < self.L_prime:
                if self.cluster_start_epoch is None:
                    self.cluster_start_epoch = self.epoch_counter
                return True
        return False
    
    def should_cluster(self):
        """Check if enough epochs have passed since last convergence for clustering."""
        if self.cluster_start_epoch is None:
            return False
        return (self.epoch_counter - self.cluster_start_epoch) >= self.E_step
    
    def prediction_stability(self, sample_idx):
        """
        Compute prediction stability for a sample (Eq. 19).
        
        p_n(e) = N(c_n(e)) / N_total
        
        Returns: (is_stable, majority_class, stability_score)
        """
        if sample_idx not in self.prediction_history:
            return False, -1, 0.0
        
        predictions = self.prediction_history[sample_idx]
        if len(predictions) == 0:
            return False, -1, 0.0
        
        # Count predictions per class
        counter = Counter(predictions)
        majority_class, majority_count = counter.most_common(1)[0]
        stability = majority_count / len(predictions)
        
        # Stable if majority class proportion >= 0.5
        is_stable = stability >= 0.5
        
        return is_stable, majority_class, stability
    
    def class_diversity(self, sample_idx):
        """
        Assess class diversity for a sample (Eq. 20).
        
        C_d(x_n) = c_n(1), c_n(2), ..., c_n(E_step)
        
        Returns: (passes_diversity, num_distinct_classes)
        """
        if sample_idx not in self.prediction_history:
            return False, 0
        
        predictions = self.prediction_history[sample_idx]
        distinct_classes = len(set(predictions))
        
        # Pass if distinct classes <= C_theta AND not classified as K+1
        # The paper says |C_d(x_n)| > C_theta means TOO diverse (excluded)
        # So we want |C_d(x_n)| <= C_theta (not too diverse = good)
        passes = distinct_classes <= self.C_theta
        
        return passes, distinct_classes
    
    def select_high_quality_samples(self, unlabeled_indices, is_labeled):
        """
        Apply dual-constraint selector to identify high-quality candidates.
        
        Samples must satisfy BOTH:
        1. Prediction stability >= 0.5 (Eq. 19)
        2. Class diversity <= C_theta (Eq. 20)
        3. Not classified as uncertain (K+1)
        
        Returns: dict mapping sample_idx -> predicted_class
        """
        candidates = {}
        
        for idx in unlabeled_indices:
            if is_labeled[idx]:
                continue
            if idx in self.pseudo_labels:
                continue  # Already has pseudo-label
                
            # Check prediction stability
            is_stable, majority_class, stability = self.prediction_stability(idx)
            if not is_stable:
                continue
            
            # Check not uncertain class
            if majority_class == self.num_classes:  # K+1 class
                continue
            
            # Check class diversity
            passes_diversity, num_distinct = self.class_diversity(idx)
            if not passes_diversity:
                continue
            
            candidates[idx] = majority_class
        
        return candidates
    
    def form_subclusters(self, candidates):
        """
        Group candidates into sub-clusters based on prediction class sequences.
        
        Samples sharing the same class sequence C_d form a sub-cluster.
        Then apply selection frequency threshold (median).
        """
        if not candidates:
            return {}
        
        # Group by majority class
        class_groups = defaultdict(list)
        for idx, cls in candidates.items():
            class_groups[cls].append(idx)
        
        # Form sub-clusters and apply selection count threshold
        subclusters = {}
        cluster_id = 0
        
        for cls, indices in class_groups.items():
            if len(indices) == 0:
                continue
            
            # Compute selection frequency (Count(x_i))
            # In our implementation, this is the stability score
            counts = []
            for idx in indices:
                _, _, stability = self.prediction_stability(idx)
                counts.append(stability)
            
            # Use median as threshold
            if len(counts) > 0:
                tau_median = np.median(counts)
                
                # Keep samples with count >= tau_median
                filtered_indices = [idx for idx, c in zip(indices, counts) if c >= tau_median]
                
                if filtered_indices:
                    subclusters[cluster_id] = {
                        'indices': set(filtered_indices),
                        'label': cls
                    }
                    cluster_id += 1
        
        return subclusters
    
    def merge_clusters(self, new_subclusters):
        """
        Merge new sub-clusters with existing stable clusters (Eq. 21).
        
        S_old^(n) = S_old^(n-1) ∪ S_new^(n)
        """
        merged = False
        
        for sc_id, subcluster in new_subclusters.items():
            sc_indices = subcluster['indices']
            sc_label = subcluster['label']
            
            # Check if this subcluster overlaps with existing clusters
            found_overlap = False
            for cl_id, cl_indices in self.stable_clusters.items():
                if sc_indices & cl_indices:  # Overlapping
                    # Merge into existing cluster
                    self.stable_clusters[cl_id] = cl_indices | sc_indices
                    found_overlap = True
                    merged = True
                    break
            
            if not found_overlap:
                # Add as new cluster
                new_id = max(self.stable_clusters.keys()) + 1 if self.stable_clusters else 0
                self.stable_clusters[new_id] = sc_indices
                self.cluster_labels[new_id] = sc_label
                merged = True
        
        return merged
    
    def assign_pseudo_labels(self, labeled_indices, labels):
        """
        Assign pseudo-labels to clustered samples via label propagation.
        
        If a cluster contains labeled samples, use that label.
        Otherwise, use the majority predicted class.
        """
        new_pseudo_labels = {}
        
        for cl_id, cl_indices in self.stable_clusters.items():
            # Check if cluster has labeled samples
            labeled_in_cluster = cl_indices & set(labeled_indices)
            
            if labeled_in_cluster:
                # Use ground truth label from labeled samples
                cluster_label = labels[list(labeled_in_cluster)[0]]
            elif cl_id in self.cluster_labels:
                # Use majority predicted class
                cluster_label = self.cluster_labels[cl_id]
            else:
                continue
            
            # Assign pseudo-label to all unlabeled samples in cluster
            for idx in cl_indices:
                if idx not in labeled_indices:
                    new_pseudo_labels[idx] = cluster_label
        
        self.pseudo_labels.update(new_pseudo_labels)
        return new_pseudo_labels
    
    def run_clustering_iteration(self, unlabeled_indices, labeled_indices, labels, is_labeled):
        """
        Execute one full clustering and pseudo-label refinement iteration.
        
        Returns:
            new_labels: dict of newly assigned pseudo-labels
            converged: whether cluster set has stabilized
        """
        self.iteration_count += 1
        
        # 1. Select high-quality candidates using dual constraints
        candidates = self.select_high_quality_samples(unlabeled_indices, is_labeled)
        
        if not candidates:
            return {}, True  # No new candidates, converged
        
        # 2. Form sub-clusters
        subclusters = self.form_subclusters(candidates)
        
        if not subclusters:
            return {}, True
        
        # 3. Store old cluster set for convergence check
        old_clusters = {k: v.copy() for k, v in self.stable_clusters.items()}
        
        # 4. Merge with existing clusters (Eq. 21)
        self.merge_clusters(subclusters)
        
        # 5. Assign pseudo-labels
        new_labels = self.assign_pseudo_labels(set(labeled_indices), labels)
        
        # 6. Check convergence: S_new^(n) == S_old^(n)
        clusters_unchanged = (old_clusters == self.stable_clusters)
        
        if clusters_unchanged:
            self.converged = True
        
        return new_labels, clusters_unchanged
    
    def get_pseudo_labels_array(self, num_samples):
        """
        Get pseudo-labels as a full array.
        
        Returns: numpy array of shape (num_samples,), -1 for samples without pseudo-labels
        """
        pl_array = -np.ones(num_samples, dtype=np.int64)
        for idx, label in self.pseudo_labels.items():
            if idx < num_samples:
                pl_array[idx] = label
        return pl_array
    
    def get_stats(self):
        """Get current clustering statistics."""
        return {
            'num_clusters': len(self.stable_clusters),
            'num_pseudo_labeled': len(self.pseudo_labels),
            'iteration': self.iteration_count,
            'converged': self.converged,
            'tracked_samples': len(self.prediction_history)
        }
