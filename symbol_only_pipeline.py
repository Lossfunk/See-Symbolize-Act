#!/usr/bin/env python3
"""
Symbol-Only Pipeline: Pass only OCAtari ground-truth symbols (no frame) to VLM
This tests whether models can play games using pure symbolic reasoning without visual context.

Pipeline: OCAtari Symbols → VLM (text-only) → Action
"""

import os
import json
import time
import gymnasium as gym
import ale_py
import numpy as np
import cv2
from pathlib import Path
from datetime import datetime
import sys
import logging

# Add OCAtari to path
sys.path.append(str(Path(__file__).parent / "OC_Atari"))
from ocatari.core import OCAtari

# Import model clients
try:
    from aws_model import BedrockUnifiedClient
    import requests
    import base64
    HAS_MODELS = True
except ImportError as e:
    print(f"Warning: Could not import model classes: {e}")
    HAS_MODELS = False


class SymbolOnlyPipeline:
    """
    Pipeline that uses ONLY symbolic coordinates without any visual frame.
    Tests pure symbolic reasoning capability.
    """

    def __init__(self, game_name, model, model_name, output_dir, seed=456):
        """
        Args:
            game_name: 'pong', 'breakout', or 'spaceinvaders' (case-insensitive)
            model: Model instance (Bedrock, OpenAI, or Gemini)
            model_name: String identifier for the model
            output_dir: Where to save results
            seed: Random seed
        """
        # Store lowercase for internal consistency
        self.game_name = game_name.lower()
        self.model = model
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed

        # Setup logging
        self.setup_logging()

        # Map game names to ALE environment names and OCAtari names
        self.game_map = {
            'pong': 'ALE/Pong-v5',
            'breakout': 'ALE/Breakout-v5',
            'spaceinvaders': 'ALE/SpaceInvaders-v5'
        }

        # OCAtari requires capitalized names
        self.ocatari_game_map = {
            'pong': 'Pong',
            'breakout': 'Breakout',
            'spaceinvaders': 'SpaceInvaders'
        }

        # Game-specific object labels
        self.object_labels = {
            'pong': ['Player', 'Enemy', 'Ball'],
            'breakout': ['Player', 'Ball', 'Brick'],
            'spaceinvaders': ['Player', 'Enemy', 'PlayerBullet', 'EnemyBullet']
        }

        # Initialize environment
        # Note: Default frameskip=4 for ALE environments (same as vision pipeline)
        # This means 600 steps = 2400 actual game frames for fair comparison
        self.env = gym.make(
            self.game_map[self.game_name],
            render_mode=None
            # frameskip defaults to 4 (standard for ALE)
        )

        # Initialize OCAtari for ground-truth symbol extraction (requires capitalized name)
        self.ocatari_env = OCAtari(
            self.ocatari_game_map[self.game_name],
            mode="revised",
            render_mode=None
        )

        # Game context for prompts
        self.game_contexts = {
            'pong': """You are playing Pong. Your goal is to move the right paddle (Player) to hit the ball back.
Rules:
- If you miss the ball, opponent scores (+1 opponent)
- If opponent misses, you score (+1 you)
- Y-axis: 0 (top) to 210 (bottom)
- X-axis: 0 (left) to 160 (right)
- Your paddle is on the right side (x ≈ 140-150)""",

            'breakout': """You are playing Breakout. Control the paddle to bounce the ball and destroy bricks.
Rules:
- Hit bricks with the ball to destroy them and earn points
- Don't let the ball fall below the paddle
- Y-axis: 0 (top) to 210 (bottom)
- X-axis: 0 (left) to 160 (right)
- Paddle is at bottom (y ≈ 190)""",

            'spaceinvaders': """You are playing Space Invaders. Control the player ship to shoot aliens while avoiding enemy fire.
Rules:
- Shoot aliens to earn points
- Avoid enemy bullets
- Y-axis: 0 (top) to 210 (bottom)
- X-axis: 0 (left) to 160 (right)
- Your ship is at bottom (y ≈ 190)
- Aliens move from top downward"""
        }

    def setup_logging(self):
        """Setup comprehensive logging"""
        # Create logs directory
        log_dir = self.output_dir / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)

        # Create log file with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"symbol_only_{self.game_name}_{self.model_name}_seed{self.seed}_{timestamp}.log"

        # Configure logging
        self.logger = logging.getLogger(f"SymbolOnly_{self.game_name}_{self.model_name}")
        self.logger.setLevel(logging.DEBUG)

        # Remove existing handlers
        self.logger.handlers = []

        # File handler (detailed logs)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)

        # Console handler (less verbose)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        self.logger.info(f"="*80)
        self.logger.info(f"SYMBOL-ONLY PIPELINE INITIALIZED")
        self.logger.info(f"="*80)
        self.logger.info(f"Game: {self.game_name}")
        self.logger.info(f"Model: {self.model_name}")
        self.logger.info(f"Seed: {self.seed}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Log file: {log_file}")
        self.logger.info(f"="*80 + "\n")

        # Available actions
        self.action_meanings = {
            'pong': {0: 'NOOP', 2: 'UP', 3: 'DOWN'},
            'breakout': {0: 'NOOP', 1: 'FIRE', 2: 'RIGHT', 3: 'LEFT'},
            'spaceinvaders': {0: 'NOOP', 1: 'FIRE', 2: 'RIGHT', 3: 'LEFT'}
        }

    def extract_ocatari_symbols(self, obs):
        """Extract ground-truth symbols from OCAtari (no frame included)"""
        # Step OCAtari environment to get object annotations
        try:
            objects = self.ocatari_env._objects

            symbols = []
            for obj in objects:
                # Extract object information
                obj_dict = {
                    'label': obj.category if hasattr(obj, 'category') else str(type(obj).__name__),
                    'position': {'x': int(obj.x), 'y': int(obj.y)} if hasattr(obj, 'x') else {'x': 0, 'y': 0},
                    'size': {'w': int(obj.w), 'h': int(obj.h)} if hasattr(obj, 'w') else {'w': 0, 'h': 0}
                }

                # Add velocity if available
                if hasattr(obj, 'dx') and hasattr(obj, 'dy'):
                    obj_dict['velocity'] = {'dx': int(obj.dx), 'dy': int(obj.dy)}

                symbols.append(obj_dict)

            return symbols

        except Exception as e:
            print(f"Error extracting OCAtari symbols: {e}")
            return []

    def format_symbols_as_text(self, symbols):
        """Format symbols as readable text with spatial analysis (no visual frame)"""
        if not symbols:
            return "No objects detected in current frame."

        # Separate objects by type
        player_objects = []
        enemy_objects = []
        ball_objects = []
        bullet_objects = []
        other_objects = []

        for obj in symbols:
            label = obj['label'].lower()
            if 'player' in label or label == 'paddle':
                player_objects.append(obj)
            elif 'enemy' in label or 'alien' in label or 'opponent' in label:
                enemy_objects.append(obj)
            elif 'ball' in label:
                ball_objects.append(obj)
            elif 'bullet' in label or 'projectile' in label:
                bullet_objects.append(obj)
            else:
                other_objects.append(obj)

        text = "=== GAME STATE (Symbolic Coordinates) ===\n\n"

        # Player info
        if player_objects:
            text += "YOUR CONTROL (Player/Paddle):\n"
            for obj in player_objects:
                text += f"  • Position: x={obj['position']['x']}, y={obj['position']['y']}\n"
                text += f"  • Size: {obj['size']['w']}×{obj['size']['h']}\n"
                # Only show velocity for Space Invaders (needed for alien dodging)
                if 'velocity' in obj and self.game_name == 'spaceinvaders':
                    text += f"  • Movement: dx={obj['velocity']['dx']}, dy={obj['velocity']['dy']}\n"
            text += "\n"

        # Ball info
        if ball_objects:
            text += "BALL:\n"
            for obj in ball_objects:
                text += f"  • Position: x={obj['position']['x']}, y={obj['position']['y']}\n"
                # Only show velocity for Space Invaders (not needed for Pong/Breakout)
                # Pong and Breakout: position-only decisions are simpler and more effective
            text += "\n"

        # Enemies info
        if enemy_objects:
            text += f"ENEMIES ({len(enemy_objects)} total):\n"

            # For Space Invaders, group enemies by row to save space
            if self.game_name == 'spaceinvaders':
                # Group by y-coordinate (row)
                rows = {}
                for obj in enemy_objects:
                    y = obj['position']['y']
                    if y not in rows:
                        rows[y] = []
                    rows[y].append(obj['position']['x'])

                for y_pos in sorted(rows.keys()):
                    x_positions = sorted(rows[y_pos])
                    text += f"  Row y={y_pos}: x=[{', '.join(map(str, x_positions))}]\n"
            else:
                # For other games, show individual enemies
                for i, obj in enumerate(enemy_objects, 1):
                    text += f"  {i}. x={obj['position']['x']}, y={obj['position']['y']}"
                    if 'velocity' in obj:
                        text += f", velocity=({obj['velocity']['dx']},{obj['velocity']['dy']})"
                    text += "\n"
            text += "\n"

        # Bullets info
        if bullet_objects:
            text += f"PROJECTILES ({len(bullet_objects)} total):\n"
            for obj in bullet_objects:
                label = obj['label'].lower()
                is_player = 'player' in label
                text += f"  • {'Your' if is_player else 'Enemy'} bullet: "
                text += f"x={obj['position']['x']}, y={obj['position']['y']}\n"
            text += "\n"

        # Other objects (bricks, shields, etc.)
        if other_objects:
            text += f"OTHER OBJECTS ({len(other_objects)} total):\n"
            for obj in other_objects:  # Show ALL objects
                text += f"  • {obj['label']}: x={obj['position']['x']}, y={obj['position']['y']}\n"
            text += "\n"

        text += "=========================================\n"
        return text

    def create_action_prompt(self, symbols_text):
        """Create prompt with ONLY symbolic information (no frame)"""
        actions_str = ", ".join([f"{k}: {v}" for k, v in self.action_meanings[self.game_name].items()])

        # Game-specific strategic guidance
        strategy_guides = {
            'pong': """
STRATEGY:
- Calculate vertical distance between ball and your paddle (Player)
- If ball is moving toward you (dx > 0) and ball_y > paddle_y: move UP
- If ball is moving toward you (dx > 0) and ball_y < paddle_y: move DOWN
- Predict ball position when it reaches your paddle's x coordinate
- Anticipate ball trajectory using velocity (dx, dy)""",

            'breakout': """
STRATEGY:
- Calculate horizontal distance between ball and paddle
- Predict where ball will land when it falls (y ≈ 190)
- If ball is above paddle and falling (dy > 0): position paddle to intercept
- If ball_x > paddle_x: move RIGHT to align
- If ball_x < paddle_x: move LEFT to align
- Account for ball velocity to predict landing position""",

            'spaceinvaders': """
STRATEGY:
- Priority 1: Shoot at nearest aliens to get scores (if alien x ≈ player x, use FIRE)
- Priority 2: Dodge enemy bullets (check if any bullet has y > 150 and aligned with player_x)
- Priority 3: Position to shoot (move LEFT/RIGHT to align with aliens)
- Avoid edges (x < 20 or x > 140)
- Track enemy bullet positions and velocities to evade"""
        }

        prompt = f"""You are playing {self.game_name.upper()} using ONLY coordinate information (no visual display).

{self.game_contexts[self.game_name]}

{strategy_guides[self.game_name]}

AVAILABLE ACTIONS:
{actions_str}

CURRENT STATE:
{symbols_text}

INSTRUCTIONS:
You must make a decision based ONLY on the coordinate data above. No visual frame is provided.

Perform spatial analysis:
1. Parse all object positions, sizes, and velocities
2. Calculate critical distances (ball-to-paddle, bullets-to-player, etc.)
3. Predict future positions using velocities (position + velocity * time)
4. Identify immediate threats (enemies close, bullets approaching)
5. Select the action that best addresses the most critical situation

Think step-by-step, then output:
REASONING: [Your spatial analysis and calculations]
ACTION: [number only]

Output format example:
REASONING: Ball at (80,100) moving dx=2,dy=-3. My paddle at (140,120). Ball moving toward me. Ball is 20 pixels above, so I should move UP to intercept.
ACTION: 2
"""
        return prompt

    def get_action_from_model(self, symbols_text):
        """Get action from model using ONLY symbols (no image)"""
        try:
            prompt = self.create_action_prompt(symbols_text)

            # Call model with TEXT ONLY (no image)
            response = self.model.get_text_response(prompt)

            # Parse action from response
            action = self.parse_action_from_response(response)
            return action, response

        except Exception as e:
            print(f"Error getting action from model: {e}")
            return 0, str(e)  # Default to NOOP

    def parse_action_from_response(self, response):
        """Extract action number from model response"""
        import re

        # Try to find "Action: N" pattern
        match = re.search(r'Action:\s*(\d+)', response, re.IGNORECASE)
        if match:
            action = int(match.group(1))
            # Validate action is in valid set
            valid_actions = list(self.action_meanings[self.game_name].keys())
            if action in valid_actions:
                return action

        # Fallback: search for any digit in response
        matches = re.findall(r'\d+', response)
        if matches:
            for m in matches:
                action = int(m)
                if action in self.action_meanings[self.game_name].keys():
                    return action

        return 0  # Default to NOOP

    def load_checkpoint(self):
        """Load checkpoint if it exists"""
        checkpoint_path = self.output_dir / 'checkpoint.json'
        if checkpoint_path.exists():
            with open(checkpoint_path, 'r') as f:
                checkpoint = json.load(f)
            self.logger.info(f"✓ Found checkpoint at frame {checkpoint['last_frame']}")
            return checkpoint
        return None

    def save_checkpoint(self, frame_idx, cumulative_reward, results):
        """Save checkpoint for resuming later"""
        checkpoint_path = self.output_dir / 'checkpoint.json'
        checkpoint = {
            'last_frame': frame_idx,
            'cumulative_reward': float(cumulative_reward),
            'results': results,
            'seed': self.seed
        }
        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint, f, indent=2)

    def run_episode(self, num_frames=600, save_logs=True):
        """Run a single episode using symbol-only pipeline"""
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"STARTING EPISODE")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"Target frames: {num_frames}\n")

        # Game-specific frame skipping (skip uncontrollable start frames)
        skip_frames = {
            'spaceinvaders': 50,  # Skip frames where player isn't controllable yet
            'pong': 0,
            'breakout': 0
        }
        start_frame_skip = skip_frames.get(self.game_name, 0)
        if start_frame_skip > 0:
            self.logger.info(f"Will skip first {start_frame_skip} frames for {self.game_name}")
            self.logger.info(f"(Player not controllable during initialization)\n")

        # Create directories for saving artifacts
        prompts_dir = self.output_dir / 'prompts'
        responses_dir = self.output_dir / 'responses'
        frames_dir = self.output_dir / 'frames'
        prompts_dir.mkdir(exist_ok=True)
        responses_dir.mkdir(exist_ok=True)
        frames_dir.mkdir(exist_ok=True)

        self.logger.info(f"Saving artifacts:")
        self.logger.info(f"  Prompts:   {prompts_dir}")
        self.logger.info(f"  Responses: {responses_dir}")
        self.logger.info(f"  Frames:    {frames_dir}\n")

        # Check for existing checkpoint
        checkpoint = self.load_checkpoint()
        start_frame = 0
        cumulative_reward = 0
        results = {
            'model': self.model_name,
            'game': self.game_name,
            'pipeline': 'symbol_only',
            'seed': self.seed,
            'frames': [],
            'total_reward': 0,
            'num_frames': num_frames
        }

        if checkpoint:
            start_frame = checkpoint['last_frame'] + 1
            cumulative_reward = checkpoint['cumulative_reward']
            results = checkpoint['results']
            self.logger.info(f"🔄 RESUMING from frame {start_frame}")
            self.logger.info(f"   Cumulative reward so far: {cumulative_reward:.1f}\n")

        # Reset environments
        self.logger.info("Resetting environments...")
        obs, info = self.env.reset(seed=self.seed)
        self.ocatari_env.reset(seed=self.seed)
        self.logger.info("✓ Environments reset successfully\n")

        start_time = time.time()

        # Skip initial frames if needed (e.g., Space Invaders initialization)
        if start_frame_skip > 0 and start_frame == 0:  # Only skip if not resuming
            self.logger.info(f"Skipping first {start_frame_skip} frames...")
            for skip_idx in range(start_frame_skip):
                obs, reward, done, truncated, info = self.env.step(0)  # NOOP
                self.ocatari_env.step(0)  # Just step, don't unpack (we don't need return values)
                if done or truncated:
                    self.logger.warning(f"Episode ended during skip at frame {skip_idx}")
                    break
            self.logger.info(f"✓ Skipped {start_frame_skip} frames, starting control now\n")

        # Replay actions from checkpoint to get to the same state
        if checkpoint and start_frame > 0:
            self.logger.info(f"Replaying {start_frame} frames to restore state...")
            for i, frame_data in enumerate(checkpoint['results']['frames']):
                action = frame_data['action']
                obs, reward, terminated, truncated, info = self.env.step(action)
                self.ocatari_env.step(action)
                if terminated or truncated:
                    self.logger.warning(f"Episode ended during replay at frame {i}")
                    break
            self.logger.info(f"✓ State restored to frame {start_frame}\n")

        for frame_idx in range(start_frame, num_frames):
            frame_start = time.time()

            # Extract OCAtari ground-truth symbols (no frame)
            self.logger.debug(f"\n--- Frame {frame_idx} ---")
            symbols = self.extract_ocatari_symbols(obs)
            self.logger.debug(f"Extracted {len(symbols)} objects from OCAtari")

            symbols_text = self.format_symbols_as_text(symbols)
            self.logger.debug(f"Formatted symbols:\n{symbols_text[:300]}...")  # Log first 300 chars

            # Save frame image (for visualization, not sent to model)
            if save_logs:
                frame_path = frames_dir / f"frame_{frame_idx:04d}.png"
                cv2.imwrite(str(frame_path), obs)

            # Get action from model using ONLY symbols
            self.logger.debug("Querying model for action...")

            # Create and save prompt
            prompt = self.create_action_prompt(symbols_text)
            if save_logs:
                prompt_path = prompts_dir / f"prompt_{frame_idx:04d}.txt"
                with open(prompt_path, 'w') as f:
                    f.write(f"Frame {frame_idx}\n")
                    f.write("="*80 + "\n\n")
                    f.write(prompt)

            # Get response from model
            action, response = self.get_action_from_model(symbols_text)

            # Save full response
            if save_logs:
                response_path = responses_dir / f"response_{frame_idx:04d}.txt"
                with open(response_path, 'w') as f:
                    f.write(f"Frame {frame_idx}\n")
                    f.write("="*80 + "\n\n")
                    f.write(f"SYMBOLS:\n{symbols_text}\n\n")
                    f.write("="*80 + "\n\n")
                    f.write(f"MODEL RESPONSE:\n{response}\n\n")
                    f.write("="*80 + "\n\n")
                    f.write(f"PARSED ACTION: {action} ({self.action_meanings[self.game_name].get(action, 'UNKNOWN')})\n")

            self.logger.debug(f"Model response (truncated): {response[:150]}...")
            self.logger.debug(f"Selected action: {action} ({self.action_meanings[self.game_name].get(action, 'UNKNOWN')})")

            # Execute action
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.ocatari_env.step(action)

            cumulative_reward += reward
            frame_time = time.time() - frame_start

            # Log frame data
            frame_data = {
                'frame': frame_idx,
                'action': int(action),
                'action_name': self.action_meanings[self.game_name].get(action, 'UNKNOWN'),
                'reward': float(reward),
                'cumulative_reward': float(cumulative_reward),
                'num_objects': len(symbols),
                'model_response': response[:200],  # Truncate for storage
                'frame_time': float(frame_time)
            }
            results['frames'].append(frame_data)

            # Save checkpoint every 5 frames (more frequent to prevent data loss)
            if frame_idx % 5 == 0:
                self.save_checkpoint(frame_idx, cumulative_reward, results)

            # Log progress
            if frame_idx % 50 == 0:
                avg_time = (time.time() - start_time) / (frame_idx - start_frame + 1)
                self.logger.info(
                    f"Frame {frame_idx:3d} | Action: {action} ({self.action_meanings[self.game_name].get(action, '?')}) | "
                    f"Reward: {reward:+.1f} | Cumulative: {cumulative_reward:+.1f} | "
                    f"Avg time: {avg_time:.2f}s/frame"
                )

            # Log significant events
            if reward != 0:
                self.logger.info(f"  ★ Frame {frame_idx}: Reward {reward:+.1f} | Total: {cumulative_reward:+.1f}")

            if terminated or truncated:
                self.logger.info(f"\n⚠ Episode ended at frame {frame_idx}")
                self.logger.info(f"  Terminated: {terminated}, Truncated: {truncated}")
                break

        results['total_reward'] = float(cumulative_reward)
        results['episode_duration'] = time.time() - start_time

        # Save results
        if save_logs:
            self.save_results(results)

        # Delete checkpoint file since episode is complete
        checkpoint_path = self.output_dir / 'checkpoint.json'
        if checkpoint_path.exists():
            checkpoint_path.unlink()
            self.logger.info("✓ Checkpoint deleted (episode complete)")

        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"EPISODE COMPLETE")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"Total Reward: {cumulative_reward:.1f}")
        self.logger.info(f"Frames Played: {len(results['frames'])}")
        self.logger.info(f"Duration: {results['episode_duration']:.1f}s")
        self.logger.info(f"Avg time per frame: {results['episode_duration']/len(results['frames']):.2f}s")
        self.logger.info(f"{'='*80}\n")

        return results

    def save_results(self, results):
        """Save episode results to JSON"""
        self.logger.info("Saving results...")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"symbol_only_{self.game_name}_{self.model_name}_seed{self.seed}_{timestamp}.json"
        filepath = self.output_dir / filename

        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)

        self.logger.info(f"✓ Results saved to: {filepath}")

        # Also save CSV summary
        csv_filename = f"symbol_only_{self.game_name}_{self.model_name}_seed{self.seed}_actions.csv"
        csv_path = self.output_dir / csv_filename

        with open(csv_path, 'w') as f:
            f.write("frame,action,action_name,reward,cumulative_reward,frame_time\n")
            for frame in results['frames']:
                f.write(f"{frame['frame']},{frame['action']},{frame['action_name']},"
                       f"{frame['reward']},{frame['cumulative_reward']},{frame.get('frame_time', 0.0)}\n")

        self.logger.info(f"✓ CSV saved to: {csv_path}")

    def close(self):
        """Clean up environments"""
        self.env.close()


def main():
    """Example usage"""
    if not HAS_MODELS:
        print("ERROR: Model classes not available. Install required dependencies:")
        print("  pip install boto3 requests")
        print("  Set environment variables: OPENAI_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY")
        return

    print("\n" + "="*70)
    print("SYMBOL-ONLY PIPELINE")
    print("Testing pure symbolic reasoning without visual frames")
    print("="*70 + "\n")

    # Configuration
    game = 'pong'  # 'pong', 'breakout', or 'spaceinvaders'
    model_type = 'bedrock'  # 'bedrock', 'openai', 'gemini', 'openrouter', 'openrouter-gemini', 'openrouter-gpt4o'
    seed = 456
    num_frames = 600

    # Initialize model
    try:
        from models_for_symbol_only import get_model
        model, model_name = get_model(model_type, temperature=0.0, max_tokens=500)
    except Exception as e:
        print(f"Error initializing model: {e}")
        return

    # Create output directory
    output_dir = Path(f'symbol_only_results/{game}_{model_name}')

    # Run pipeline
    pipeline = SymbolOnlyPipeline(
        game_name=game,
        model=model,
        model_name=model_name,
        output_dir=output_dir,
        seed=seed
    )

    results = pipeline.run_episode(num_frames=num_frames)

    pipeline.close()

    print(f"\nFinal Score: {results['total_reward']}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
