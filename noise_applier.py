"""
Symbolic Noise Applier Module
Applies coordinate noise and object dropout to symbolic detections

Version: 2.0 (Realistic Noise Levels)
Date: 2025-10-28
"""

import numpy as np
from typing import List, Dict, Tuple, Any, Optional
import copy
import json


class SymbolicNoiseApplier:
    """
    Applies combined coordinate noise + object dropout to symbolic detections

    Coordinate Noise: Gaussian perturbation to (x, y) positions
        x' = x + N(0, σ²)
        y' = y + N(0, σ²)

    Object Dropout: Random removal of detected objects
        Keep object with probability (1 - p)
    """

    def __init__(self,
                 sigma: float,
                 dropout_p: float,
                 seed: int = 42,
                 frame_width: int = 160,
                 frame_height: int = 210):
        """
        Initialize noise applier

        Args:
            sigma: Standard deviation for coordinate noise (relative to frame size)
            dropout_p: Probability of dropping each object [0, 1]
            seed: Random seed for reproducibility
            frame_width: Width of game frame (for relative coordinate conversion)
            frame_height: Height of game frame
        """
        self.sigma = sigma
        self.dropout_p = dropout_p
        self.seed = seed
        self.frame_width = frame_width
        self.frame_height = frame_height

        # Initialize random number generator
        self.rng = np.random.RandomState(seed)

        # Statistics tracking
        self.stats = {
            'frames_processed': 0,
            'total_objects_original': 0,
            'total_objects_dropped': 0,
            'total_noise_applied': 0,
            'noise_magnitudes': [],
            'dropped_object_types': {}
        }

    def apply_noise(self,
                    symbols: List[Dict[str, Any]],
                    frame_idx: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Apply coordinate noise + object dropout to list of symbol detections

        Args:
            symbols: List of detected objects, each with keys:
                     - 'id' or unique identifier
                     - 'label' or 'class_name'
                     - 'x', 'y' (center coordinates)
                     - Optional: 'confidence', 'bbox', etc.
            frame_idx: Optional frame number for logging

        Returns:
            perturbed_symbols: List of symbols after noise application (some may be dropped)
            noise_log: Dict with detailed logging of noise applied
        """
        perturbed_symbols = []
        noise_log = {
            'frame_idx': frame_idx,
            'original_count': len(symbols),
            'noise_applied': [],
            'dropped_ids': [],
            'dropped_labels': [],
            'perturbed_count': 0,
            'avg_noise_magnitude': 0.0
        }

        noise_magnitudes = []

        for obj in symbols:
            obj_id = obj.get('id', obj.get('object_id', None))
            obj_label = obj.get('label', obj.get('class_name', 'unknown'))

            # Step 1: Dropout decision (before noise application)
            if self.rng.rand() < self.dropout_p:
                noise_log['dropped_ids'].append(obj_id)
                noise_log['dropped_labels'].append(obj_label)

                # Track dropped object types
                self.stats['dropped_object_types'][obj_label] = \
                    self.stats['dropped_object_types'].get(obj_label, 0) + 1
                self.stats['total_objects_dropped'] += 1

                continue  # Skip this object

            # Step 2: Apply coordinate noise
            # Get original coordinates
            x_orig = obj.get('x', obj.get('cx', 0))
            y_orig = obj.get('y', obj.get('cy', 0))

            # Generate Gaussian noise (relative to frame dimensions)
            # σ is relative, convert to absolute pixels
            sigma_x = self.sigma * self.frame_width
            sigma_y = self.sigma * self.frame_height

            noise_x = self.rng.normal(0, sigma_x)
            noise_y = self.rng.normal(0, sigma_y)

            # Apply noise with boundary constraints
            x_perturbed = self._clamp(x_orig + noise_x, 0, self.frame_width)
            y_perturbed = self._clamp(y_orig + noise_y, 0, self.frame_height)

            # Calculate noise magnitude
            noise_magnitude = np.sqrt(noise_x**2 + noise_y**2)
            noise_magnitudes.append(noise_magnitude)

            # Create perturbed object (deep copy to avoid modifying original)
            perturbed_obj = copy.deepcopy(obj)
            perturbed_obj['x'] = x_perturbed
            perturbed_obj['y'] = y_perturbed

            # Store original coordinates for reference
            if 'x_original' not in perturbed_obj:
                perturbed_obj['x_original'] = x_orig
                perturbed_obj['y_original'] = y_orig

            # Add to result
            perturbed_symbols.append(perturbed_obj)

            # Log noise for this object
            noise_log['noise_applied'].append({
                'id': obj_id,
                'label': obj_label,
                'x_original': float(x_orig),
                'y_original': float(y_orig),
                'noise_x': float(noise_x),
                'noise_y': float(noise_y),
                'x_perturbed': float(x_perturbed),
                'y_perturbed': float(y_perturbed),
                'noise_magnitude_px': float(noise_magnitude),
                'dropped': False
            })

            self.stats['total_noise_applied'] += 1

        # Update log with aggregate stats
        noise_log['perturbed_count'] = len(perturbed_symbols)
        noise_log['dropout_count'] = noise_log['original_count'] - noise_log['perturbed_count']
        noise_log['dropout_rate_actual'] = noise_log['dropout_count'] / max(noise_log['original_count'], 1)

        if noise_magnitudes:
            noise_log['avg_noise_magnitude'] = float(np.mean(noise_magnitudes))
            noise_log['max_noise_magnitude'] = float(np.max(noise_magnitudes))
            noise_log['std_noise_magnitude'] = float(np.std(noise_magnitudes))
            self.stats['noise_magnitudes'].extend(noise_magnitudes)

        # Update global stats
        self.stats['frames_processed'] += 1
        self.stats['total_objects_original'] += noise_log['original_count']

        return perturbed_symbols, noise_log

    def _clamp(self, value: float, min_val: float, max_val: float) -> float:
        """Clamp value to [min_val, max_val]"""
        return max(min_val, min(max_val, value))

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get aggregate statistics across all frames processed

        Returns:
            Dict with statistics about noise application
        """
        stats = copy.deepcopy(self.stats)

        # Calculate aggregate metrics
        if stats['noise_magnitudes']:
            stats['avg_noise_magnitude_overall'] = float(np.mean(stats['noise_magnitudes']))
            stats['median_noise_magnitude'] = float(np.median(stats['noise_magnitudes']))
            stats['std_noise_magnitude_overall'] = float(np.std(stats['noise_magnitudes']))
            stats['max_noise_magnitude_overall'] = float(np.max(stats['noise_magnitudes']))

        if stats['total_objects_original'] > 0:
            stats['overall_dropout_rate'] = stats['total_objects_dropped'] / stats['total_objects_original']
            stats['overall_kept_rate'] = 1.0 - stats['overall_dropout_rate']

        # Remove raw noise magnitudes list (can be large)
        stats['num_noise_samples'] = len(stats['noise_magnitudes'])
        del stats['noise_magnitudes']

        return stats

    def reset_statistics(self):
        """Reset statistics counters"""
        self.stats = {
            'frames_processed': 0,
            'total_objects_original': 0,
            'total_objects_dropped': 0,
            'total_noise_applied': 0,
            'noise_magnitudes': [],
            'dropped_object_types': {}
        }

    def export_config(self) -> Dict[str, Any]:
        """Export configuration for logging"""
        return {
            'sigma': self.sigma,
            'dropout_p': self.dropout_p,
            'seed': self.seed,
            'frame_width': self.frame_width,
            'frame_height': self.frame_height,
            'sigma_absolute_px': {
                'x': self.sigma * self.frame_width,
                'y': self.sigma * self.frame_height
            }
        }


class NoiseApplierFactory:
    """Factory for creating noise appliers from configuration"""

    @staticmethod
    def from_config(config: Dict[str, Any], seed: int = 42) -> SymbolicNoiseApplier:
        """
        Create SymbolicNoiseApplier from experiment configuration

        Args:
            config: Experiment config dict with 'sigma' and 'dropout_p' keys
            seed: Random seed

        Returns:
            Configured SymbolicNoiseApplier instance
        """
        return SymbolicNoiseApplier(
            sigma=config['sigma'],
            dropout_p=config['dropout_p'],
            seed=seed
        )

    @staticmethod
    def from_yaml(yaml_path: str, experiment_id: int, seed: int = 42) -> SymbolicNoiseApplier:
        """
        Create noise applier from YAML config file and experiment ID

        Args:
            yaml_path: Path to ablation_config.yaml
            experiment_id: ID of experiment to load
            seed: Random seed

        Returns:
            Configured SymbolicNoiseApplier instance
        """
        import yaml

        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)

        # Find experiment config
        exp_config = None
        for exp in config['ablation_study']['experiments']:
            if exp['id'] == experiment_id:
                exp_config = exp
                break

        if exp_config is None:
            raise ValueError(f"Experiment ID {experiment_id} not found in config")

        return SymbolicNoiseApplier(
            sigma=exp_config['sigma'],
            dropout_p=exp_config['dropout_p'],
            seed=seed
        )


# Utility functions for testing and debugging

def test_noise_applier():
    """Test the noise applier with sample data"""
    print("Testing SymbolicNoiseApplier...")

    # Create sample symbols
    sample_symbols = [
        {'id': 1, 'label': 'ball', 'x': 80.0, 'y': 105.0, 'confidence': 0.95},
        {'id': 2, 'label': 'player_paddle', 'x': 20.0, 'y': 140.0, 'confidence': 0.90},
        {'id': 3, 'label': 'enemy_paddle', 'x': 140.0, 'y': 70.0, 'confidence': 0.88},
    ]

    # Test different noise levels
    test_configs = [
        {'sigma': 0.000, 'dropout_p': 0.0, 'label': 'Baseline (no noise)'},
        {'sigma': 0.025, 'dropout_p': 0.0, 'label': 'Small noise only'},
        {'sigma': 0.050, 'dropout_p': 0.0, 'label': 'Claude-level noise'},
        {'sigma': 0.000, 'dropout_p': 0.3, 'label': 'High dropout only'},
        {'sigma': 0.050, 'dropout_p': 0.2, 'label': 'Medium combined'},
    ]

    for config in test_configs:
        print(f"\n{'='*60}")
        print(f"Test: {config['label']}")
        print(f"  σ={config['sigma']}, p={config['dropout_p']}")
        print(f"{'='*60}")

        applier = SymbolicNoiseApplier(
            sigma=config['sigma'],
            dropout_p=config['dropout_p'],
            seed=42
        )

        perturbed, log = applier.apply_noise(sample_symbols, frame_idx=0)

        print(f"\nOriginal objects: {log['original_count']}")
        print(f"After noise: {log['perturbed_count']}")
        print(f"Dropped: {log['dropout_count']} (rate: {log['dropout_rate_actual']:.2f})")

        if log['noise_applied']:
            print(f"Avg noise magnitude: {log['avg_noise_magnitude']:.2f} px")
            print(f"\nNoise details:")
            for noise_info in log['noise_applied']:
                print(f"  {noise_info['label']}: "
                      f"({noise_info['x_original']:.1f}, {noise_info['y_original']:.1f}) → "
                      f"({noise_info['x_perturbed']:.1f}, {noise_info['y_perturbed']:.1f}) "
                      f"[Δ={noise_info['noise_magnitude_px']:.2f}px]")

        if log['dropped_labels']:
            print(f"\nDropped objects: {log['dropped_labels']}")

    print("\n" + "="*60)
    print("Test completed successfully!")


if __name__ == "__main__":
    test_noise_applier()
