"""
Ablation Study Runner: Symbolic Noise Robustness
Orchestrates execution of combined coordinate noise + object dropout experiments

Version: 2.0 (Realistic Noise Levels)
Date: 2025-10-28
"""

import yaml
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from tqdm import tqdm
import numpy as np

from noise_applier import SymbolicNoiseApplier, NoiseApplierFactory


class AblationStudyRunner:
    """Main runner for ablation study experiments"""

    def __init__(self, config_path: str, output_dir: Optional[str] = None):
        """
        Initialize ablation study runner

        Args:
            config_path: Path to ablation_config.yaml
            output_dir: Override output directory from config
        """
        self.config_path = config_path
        self.config = self._load_config()

        # Set up output directory
        self.output_dir = Path(output_dir) if output_dir else \
                         Path(self.config['ablation_study']['logging']['output_dir'])
        self._setup_output_dirs()

        # Track experiment state
        self.experiments_run = []
        self.current_experiment = None

        # Results storage
        self.results = []

    def _load_config(self) -> Dict[str, Any]:
        """Load YAML configuration"""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)

    def _setup_output_dirs(self):
        """Create output directory structure"""
        self.output_dir.mkdir(exist_ok=True, parents=True)

        subdirs = self.config['ablation_study']['logging']['subdirs']
        for subdir_name in subdirs.values():
            (self.output_dir / subdir_name).mkdir(exist_ok=True)

        print(f"Output directory: {self.output_dir}")

    def run_all_experiments(self):
        """Run all experiments in the configuration"""
        ablation_config = self.config['ablation_study']
        experiments = ablation_config['experiments']
        models = ablation_config['models']
        games = ablation_config['games']

        total_experiments = len(experiments) * len(models) * len(games)

        print(f"\n{'='*70}")
        print(f"Starting Ablation Study: {ablation_config['name']}")
        print(f"Version: {ablation_config['version']}")
        print(f"Total experiments: {total_experiments}")
        print(f"  - {len(experiments)} conditions × {len(models)} models × {len(games)} games")
        print(f"{'='*70}\n")

        with tqdm(total=total_experiments, desc="Overall Progress") as pbar:
            for exp_config in experiments:
                for model in models:
                    for game in games:
                        try:
                            result = self.run_single_experiment(
                                exp_config=exp_config,
                                model=model,
                                game=game
                            )
                            self.results.append(result)
                            self.experiments_run.append({
                                'exp_id': exp_config['id'],
                                'model': model['name'],
                                'game': game['name'],
                                'status': 'completed',
                                'timestamp': datetime.now().isoformat()
                            })

                        except Exception as e:
                            print(f"\n❌ Error in experiment {exp_config['id']}, "
                                  f"{model['name']}, {game['name']}: {e}")
                            self.experiments_run.append({
                                'exp_id': exp_config['id'],
                                'model': model['name'],
                                'game': game['name'],
                                'status': 'failed',
                                'error': str(e),
                                'timestamp': datetime.now().isoformat()
                            })

                        pbar.update(1)

        # Save final summary
        self._save_run_summary()
        print(f"\n✅ Ablation study complete! Results saved to {self.output_dir}")

    def run_single_experiment(self,
                             exp_config: Dict[str, Any],
                             model: Dict[str, Any],
                             game: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run a single ablation experiment

        Args:
            exp_config: Experiment configuration (sigma, dropout_p, etc.)
            model: Model configuration
            game: Game configuration

        Returns:
            Experiment results dictionary
        """
        # Create experiment ID
        exp_id = f"exp{exp_config['id']:03d}_{model['name']}_{game['name']}_" \
                 f"sigma{exp_config['sigma']:.3f}_p{exp_config['dropout_p']:.2f}"

        self.current_experiment = exp_id

        print(f"\n▶ Running: {exp_id}")
        print(f"  Scenario: {exp_config.get('scenario', 'N/A')}")
        print(f"  σ={exp_config['sigma']}, p={exp_config['dropout_p']}")

        # Initialize noise applier
        seed = self.config['ablation_study']['evaluation'].get('primary_seed', 42)
        noise_applier = SymbolicNoiseApplier(
            sigma=exp_config['sigma'],
            dropout_p=exp_config['dropout_p'],
            seed=seed
        )

        # Run gameplay with noise injection
        result = self._run_gameplay_with_noise(
            exp_id=exp_id,
            exp_config=exp_config,
            model=model,
            game=game,
            noise_applier=noise_applier
        )

        # Save experiment results
        self._save_experiment_results(exp_id, result)

        return result

    def _run_gameplay_with_noise(self,
                                exp_id: str,
                                exp_config: Dict[str, Any],
                                model: Dict[str, Any],
                                game: Dict[str, Any],
                                noise_applier: SymbolicNoiseApplier) -> Dict[str, Any]:
        """
        Run gameplay with noise injection

        This is the core integration point with your existing gameplay pipeline.
        You'll need to adapt this to your actual pipeline.

        Returns:
            Dict with experiment results
        """
        frames_per_experiment = self.config['ablation_study']['evaluation']['frames_per_experiment']

        # Initialize results containers
        frame_logs = []
        cumulative_reward = 0

        # TODO: Replace this with your actual gameplay pipeline initialization
        # This is a placeholder showing the expected structure
        print(f"  [PLACEHOLDER] Initializing gameplay for {game['name']} with {model['name']}")

        for frame_idx in range(frames_per_experiment):
            # ============================================================
            # TODO: Replace with your actual detection pipeline
            # ============================================================
            # Step 1: Get original symbols from VLM detector
            # original_symbols = your_detection_pipeline(frame_idx, model, game)

            # PLACEHOLDER: Simulate detection
            original_symbols = self._simulate_detection(game['name'], frame_idx)

            # ============================================================
            # Step 2: Apply noise (THIS IS THE CORE ABLATION PART)
            # ============================================================
            perturbed_symbols, noise_log = noise_applier.apply_noise(
                original_symbols,
                frame_idx=frame_idx
            )

            # ============================================================
            # TODO: Replace with your actual action selection
            # ============================================================
            # Step 3: Select action using perturbed symbols
            # action, reasoning = your_action_selection(perturbed_symbols, model, game)

            # PLACEHOLDER: Simulate action
            action = self._simulate_action(perturbed_symbols, game['name'])

            # ============================================================
            # TODO: Replace with your actual game execution
            # ============================================================
            # Step 4: Execute action in game, get reward
            # reward = your_game_step(action, game)

            # PLACEHOLDER: Simulate reward
            reward = 0  # Replace with actual reward

            cumulative_reward += reward

            # Log frame data
            if self.config['ablation_study']['logging']['log_per_frame']:
                frame_log = {
                    'frame': frame_idx,
                    'timestamp': datetime.now().isoformat(),
                    'original_symbols': original_symbols if self.config['ablation_study']['logging']['save_original_symbols'] else None,
                    'noise_log': noise_log if self.config['ablation_study']['logging']['log_noise_applied'] else None,
                    'perturbed_symbols': perturbed_symbols if self.config['ablation_study']['logging']['save_perturbed_symbols'] else None,
                    'action': action,
                    'reward': reward,
                    'cumulative_reward': cumulative_reward
                }
                frame_logs.append(frame_log)

        # Compute summary statistics
        noise_stats = noise_applier.get_statistics()

        summary = {
            'experiment_id': exp_id,
            'experiment_config': exp_config,
            'model': model['name'],
            'game': game['name'],
            'performance': {
                'final_reward': cumulative_reward,
                'frames': frames_per_experiment,
            },
            'noise_statistics': noise_stats,
            'timestamp': datetime.now().isoformat()
        }

        # Get baseline reward for comparison
        baseline_reward = self._get_baseline_reward(model['name'], game['name'])
        if baseline_reward is not None:
            summary['performance']['baseline_reward'] = baseline_reward
            summary['performance']['degradation'] = cumulative_reward - baseline_reward
            summary['performance']['percent_degradation'] = \
                ((cumulative_reward - baseline_reward) / abs(baseline_reward)) * 100

        return {
            'summary': summary,
            'frame_logs': frame_logs if self.config['ablation_study']['logging']['log_per_frame'] else None
        }

    def _simulate_detection(self, game_name: str, frame_idx: int) -> List[Dict[str, Any]]:
        """
        PLACEHOLDER: Simulate object detection
        Replace this with your actual detection pipeline
        """
        # Simple simulation for testing
        if game_name == "pong":
            return [
                {'id': 1, 'label': 'ball', 'x': 80.0, 'y': 105.0, 'confidence': 0.95},
                {'id': 2, 'label': 'player_paddle', 'x': 20.0, 'y': 140.0, 'confidence': 0.90},
                {'id': 3, 'label': 'enemy_paddle', 'x': 140.0, 'y': 70.0, 'confidence': 0.88}
            ]
        elif game_name == "breakout":
            # More objects for breakout
            objects = [
                {'id': 1, 'label': 'ball', 'x': 80.0, 'y': 150.0, 'confidence': 0.92},
                {'id': 2, 'label': 'paddle', 'x': 75.0, 'y': 200.0, 'confidence': 0.95}
            ]
            # Add some bricks
            for i in range(6):
                objects.append({
                    'id': 3 + i,
                    'label': 'brick',
                    'x': 20.0 + i * 20,
                    'y': 30.0,
                    'confidence': 0.85
                })
            return objects
        else:  # spaceinvaders
            # Many objects
            objects = [
                {'id': 1, 'label': 'player', 'x': 80.0, 'y': 200.0, 'confidence': 0.95}
            ]
            # Add aliens
            for i in range(12):
                objects.append({
                    'id': 2 + i,
                    'label': 'alien',
                    'x': 20.0 + (i % 6) * 20,
                    'y': 40.0 + (i // 6) * 20,
                    'confidence': 0.80
                })
            return objects

    def _simulate_action(self, symbols: List[Dict], game_name: str) -> int:
        """
        PLACEHOLDER: Simulate action selection
        Replace with your actual action selection
        """
        return 0  # NOOP action

    def _get_baseline_reward(self, model_name: str, game_name: str) -> Optional[float]:
        """
        Get baseline reward for comparison
        This should load from your baseline experiments (σ=0, p=0)
        """
        # TODO: Implement loading baseline rewards
        # For now, return None
        return None

    def _save_experiment_results(self, exp_id: str, result: Dict[str, Any]):
        """Save individual experiment results"""
        experiment_logs_dir = self.output_dir / self.config['ablation_study']['logging']['subdirs']['experiment_logs']

        # Save summary
        summary_path = experiment_logs_dir / f"{exp_id}_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(result['summary'], f, indent=2)

        # Save frame logs if available
        if result['frame_logs'] is not None:
            frames_path = experiment_logs_dir / f"{exp_id}_frames.jsonl"
            with open(frames_path, 'w') as f:
                for frame_log in result['frame_logs']:
                    f.write(json.dumps(frame_log) + '\n')

    def _save_run_summary(self):
        """Save overall run summary"""
        summary = {
            'config_path': str(self.config_path),
            'output_dir': str(self.output_dir),
            'start_time': datetime.now().isoformat(),
            'total_experiments': len(self.experiments_run),
            'completed': sum(1 for e in self.experiments_run if e['status'] == 'completed'),
            'failed': sum(1 for e in self.experiments_run if e['status'] == 'failed'),
            'experiments': self.experiments_run
        }

        summary_path = self.output_dir / 'run_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Run Ablation Study for Symbolic Noise Robustness')
    parser.add_argument('--config', type=str, default='ablation_config.yaml',
                       help='Path to ablation configuration YAML')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Override output directory from config')
    parser.add_argument('--dry-run', action='store_true',
                       help='Print experiment plan without running')
    parser.add_argument('--experiment-ids', type=str, default=None,
                       help='Comma-separated list of experiment IDs to run (e.g., "1,3,9")')
    parser.add_argument('--models', type=str, default=None,
                       help='Comma-separated list of models to run (e.g., "claude-4-sonnet,gemini-2.5-pro")')
    parser.add_argument('--games', type=str, default=None,
                       help='Comma-separated list of games to run (e.g., "pong,breakout")')

    args = parser.parse_args()

    # Initialize runner
    runner = AblationStudyRunner(
        config_path=args.config,
        output_dir=args.output_dir
    )

    if args.dry_run:
        # Print experiment plan
        ablation_config = runner.config['ablation_study']
        experiments = ablation_config['experiments']
        models = ablation_config['models']
        games = ablation_config['games']

        print("\n" + "="*70)
        print("ABLATION STUDY PLAN (DRY RUN)")
        print("="*70)
        print(f"\nConfiguration: {args.config}")
        print(f"Experiments: {len(experiments)}")
        print(f"Models: {len(models)} - {[m['name'] for m in models]}")
        print(f"Games: {len(games)} - {[g['name'] for g in games]}")
        print(f"Total experiments: {len(experiments) * len(models) * len(games)}")

        print("\nExperiment Details:")
        for exp in experiments:
            critical = " ⭐ CRITICAL" if exp.get('critical', False) else ""
            print(f"  Exp {exp['id']:2d}: σ={exp['sigma']:.3f}, p={exp['dropout_p']:.1f} - "
                  f"{exp['scenario']}{critical}")

        print("\n" + "="*70)
        return

    # Run experiments
    runner.run_all_experiments()


if __name__ == "__main__":
    main()
