import torch
import numpy as np
from typing import Dict, Any
import os


class ModelSelector:
    """
    Hybrid model selector
    Core logic: safety first, performance second
    """

    def __init__(
            self,
            safety_thresholds: Dict[str, float] = None,
            weights: Dict[str, float] = None,
            save_dir: str = "checkpoints",
            patience: int = 20,
            min_delta: float = 0.001
    ):
        """
        Initialize model selector

        Parameters:
            safety_thresholds: safety red-line thresholds
            weights: weights for each metric
            save_dir: model save directory
            patience: early stopping patience
            min_delta: minimum improvement threshold
        """
        # 1. Safety red lines (must be met, otherwise directly eliminated)
        self.safety_thresholds = safety_thresholds or {
            'sensitivity': 0.90,  # recall must be extremely high (cannot miss hard palate)
            'precision': 0.90,  # precision must be high (cannot misclassify teeth as hard palate)
            'boundary_precision': 0.80,  # boundary precision
            'hd95_mm': 1.2,  # HD95 must be less than 1.2mm (intraoral scan has high accuracy)
        }

        # 2. Composite score weights (higher is better)
        self.weights = weights or {
            'dice': 0.25,  # Dice coefficient
            'sensitivity': 0.25,  # sensitivity (recall)
            'precision': 0.20,  # precision
            'boundary_precision': 0.15,  # boundary precision
            'hd95': -0.10,  # HD95 (negative weight, smaller is better)
            'asd': -0.05,  # ASD (negative weight, smaller is better)
        }

        # 3. State tracking
        self.best_score = -np.inf
        self.best_epoch = 0
        self.best_metrics = {}
        self.no_improvement_epochs = 0
        self.patience = patience
        self.min_delta = min_delta

        # 4. Save directory
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # 5. History records
        self.history = []

    def is_safe(self, metrics: Dict[str, float]) -> bool:
        """
        Check if the model passes the safety red lines

        Parameters:
            metrics: dictionary containing various metrics

        Returns:
            whether safety check is passed
        """
        checks = [
            metrics.get('sensitivity', 0) >= self.safety_thresholds['sensitivity'],
            metrics.get('precision', 0) >= self.safety_thresholds['precision'],
            metrics.get('boundary_precision', 0) >= self.safety_thresholds['boundary_precision'],
            metrics.get('hd95_mm', float('inf')) <= self.safety_thresholds['hd95_mm'],
        ]
        print(checks)
        return all(checks)

    def calculate_score(self, metrics: Dict[str, float]) -> float:
        """
        Compute composite score

        Parameters:
            metrics: dictionary containing various metrics

        Returns:
            composite score (higher is better)
        """
        score = 0.0
        for key, weight in self.weights.items():
            if key in metrics:
                score += weight * metrics[key]
        return score

    def step(
            self,
            metrics: Dict[str, float],
            model: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            epoch: int,
            scheduler: Any = None,
            save_name: str = None
    ) -> bool:
        """
        Perform one step of model selection

        Parameters:
            metrics: validation set metrics
            model: current model
            optimizer: optimizer
            epoch: current epoch
            scheduler: learning rate scheduler
            save_name: save file name (without extension)

        Returns:
            whether this is the new best model
        """
        # 1. Record history
        self.history.append({
            'epoch': epoch,
            'metrics': metrics.copy(),
            'score': self.calculate_score(metrics)
        })

        # 2. Safety check
        if not self.is_safe(metrics):
            print(f"Epoch {epoch}: ❌ Safety check failed | "
                  f"Sens:{metrics.get('sensitivity', 0):.4f}(≥{self.safety_thresholds['sensitivity']}) "
                  f"Prec:{metrics.get('precision', 0):.4f}(≥{self.safety_thresholds['precision']})")
            print(f"            | "
                  f"BP:{metrics.get('boundary_precision', 0):.4f}(≥{self.safety_thresholds['boundary_precision']}) "
                  f"HD95:{metrics.get('hd95_mm', 0):.4f}mm(≤{self.safety_thresholds['hd95_mm']})")

            self.no_improvement_epochs += 1
            return False

        # 3. Compute composite score
        current_score = self.calculate_score(metrics)

        # 4. Determine if it is the best model
        if current_score > self.best_score + self.min_delta:
            self.best_score = current_score
            self.best_epoch = epoch
            self.best_metrics = metrics.copy()
            self.no_improvement_epochs = 0

            # 5. Save model
            if save_name is None:
                save_name = f"best_model_epoch_{epoch}"

            save_path = save_name

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'metrics': metrics,
                'score': current_score,
                'history': self.history
            }

            torch.save(checkpoint, save_path)

            print(f"Epoch {epoch}: ✅ New best model!")
            print(f"  Composite score: {current_score:.4f}")
            print(f"  Dice: {metrics.get('dice', 0):.4f}")
            print(f"  Sensitivity: {metrics.get('sensitivity', 0):.4f}")
            print(f"  Precision: {metrics.get('precision', 0):.4f}")
            print(f"  HD95: {metrics.get('hd95_mm', 0):.4f}mm")
            print(f"  ASD: {metrics.get('asd_mm', 0):.4f}mm")
            print(f"  Saved to: {save_path}")

            return True

        else:
            print(f"Epoch {epoch}: 🆗 Safe but no improvement")
            print(f"  Current score: {current_score:.4f} (Best: {self.best_score:.4f})")
            self.no_improvement_epochs += 1
            return False

    def should_stop(self) -> bool:
        """
        Determine whether to stop early

        Returns:
            whether training should stop
        """
        if self.no_improvement_epochs >= self.patience:
            print(f"\n{'=' * 60}")
            print(f"Early stopping triggered! No improvement for {self.patience} epochs")
            print(f"Best epoch: {self.best_epoch}")
            print(f"Best score: {self.best_score:.4f}")
            print(f"{'=' * 60}")
            return True
        return False

    def get_best_model_info(self) -> Dict[str, Any]:
        """
        Get best model information

        Returns:
            dictionary of best model info
        """
        return {
            'epoch': self.best_epoch,
            'score': self.best_score,
            'metrics': self.best_metrics,
            'no_improvement_epochs': self.no_improvement_epochs
        }

    def print_summary(self):
        """Print training summary"""
        print(f"\n{'=' * 60}")
        print(f"Training Summary")
        print(f"{'=' * 60}")
        print(f"Best Epoch: {self.best_epoch}")
        print(f"Best Score: {self.best_score:.4f}")
        print(f"Best Metrics:")
        for key, value in self.best_metrics.items():
            if 'mm' in key:
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value:.4f}")

        # Find top 3 epochs with highest scores
        if len(self.history) > 0:
            sorted_history = sorted(
                self.history,
                key=lambda x: x['score'],
                reverse=True
            )[:3]

            print(f"\nTop 3 Epochs:")
            for i, record in enumerate(sorted_history):
                print(f"  #{i + 1}: Epoch {record['epoch']}, Score={record['score']:.4f}")

        print(f"{'=' * 60}")

