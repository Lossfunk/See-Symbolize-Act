#!/usr/bin/env python3
"""
VizDoom Symbolic Runner - Supports all 4 pipelines for VizDoom:
1. Frame-only (F): VLM sees only the frame
2. Frame + Self-Extracted Symbols (F+S-self): VLM extracts objects, then decides
3. Frame + Ground-Truth Symbols (F+S-GT): VLM gets frame + engine ground truth
4. Symbol-only (S-GT): VLM gets only ground truth coordinates (no frame)

This mirrors the OCAtari experimental setup but for 3D FPS environments.
"""

import os
import csv
import json
import cv2
import numpy as np
import base64
import re
import requests
from tqdm import tqdm
from datetime import datetime
import logging
import argparse
from typing import Dict, List, Optional, Tuple, Any

from vizdoom_ground_truth import VizDoomGroundTruth, VizDoomObjectInfo, PlayerState, get_vizdoom_controls


def convert_numpy_types(obj):
    """Recursively convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj


class VizDoomSymbolicRunner:
    """
    Unified runner for all VizDoom pipelines.

    Pipelines:
    - 'frame_only': Direct frame to VLM
    - 'frame_self_symbols': VLM extracts symbols from frame, then decides
    - 'frame_gt_symbols': Frame + ground truth from engine
    - 'symbol_only': Only ground truth symbols (no frame)
    """

    def __init__(
        self,
        scenario: str,
        pipeline: str,
        provider: str,
        model_name: str,
        output_dir: str = "./vizdoom_experiments/",
        api_key: str = None,
        num_frames: int = 300,
        aws_region: str = "us-east-1",
        seed: int = None,
        resolution: Tuple[int, int] = (1280, 720),
        frame_skip: int = 2,
        resume: bool = False,
        new_run: bool = False
    ):
        self.scenario = scenario
        self.pipeline = pipeline
        self.provider = provider.lower()
        self.model_name = model_name
        self.num_frames = num_frames
        self.seed = seed
        self.aws_region = aws_region
        # API key with environment variable fallback
        if api_key:
            self.api_key = api_key
        elif provider.lower() == 'anannas':
            self.api_key = os.environ.get('ANANNAS_API_KEY')
        elif provider.lower() == 'openrouter':
            self.api_key = os.environ.get('OPENROUTER_API_KEY')
        else:
            self.api_key = None
        self.resolution = resolution  # Default 1280x720 to match Atari experiments
        self.frame_skip = frame_skip  # Skip N frames between VLM calls
        self.resume_mode = resume
        self.new_run_mode = new_run

        # Validate pipeline
        valid_pipelines = ['frame_only', 'frame_self_symbols', 'frame_gt_symbols', 'symbol_only']
        if pipeline not in valid_pipelines:
            raise ValueError(f"Invalid pipeline: {pipeline}. Must be one of {valid_pipelines}")

        # Results directory structure
        self.base_dir = output_dir
        model_safe = model_name.replace('/', '_').replace(':', '_')
        base_run_name = f"vizdoom_{scenario}_{provider}_{model_safe}_{pipeline}"

        # Check if existing run exists
        self.new_dir = os.path.join(self.base_dir, base_run_name)
        state_file = os.path.join(self.new_dir, "state.json")

        if os.path.exists(self.new_dir) and os.path.exists(state_file):
            if new_run:
                # Create new run with timestamp
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                self.new_dir = os.path.join(self.base_dir, f"{base_run_name}_{timestamp}")
                print(f"Creating new run: {self.new_dir}")
            elif resume:
                print(f"Resuming existing run: {self.new_dir}")
            else:
                # Default: skip
                print(f"\nExisting run found: {self.new_dir}")
                print("Use --resume to continue from checkpoint, or --new-run to start fresh with timestamp.")
                print("Skipping...\n")
                return
        elif os.path.exists(self.new_dir) and not os.path.exists(state_file):
            # Directory exists but no state file - treat as incomplete, can overwrite
            print(f"Incomplete run found (no state file), starting fresh: {self.new_dir}")

        self.results_dir = os.path.join(self.new_dir, "Results")
        self.frames_dir = os.path.join(self.results_dir, "frames")
        self.detections_dir = os.path.join(self.results_dir, "detections")
        self.responses_dir = os.path.join(self.results_dir, "responses")
        self.prompts_dir = os.path.join(self.results_dir, "prompts")
        self.videos_dir = os.path.join(self.results_dir, "videos")
        self.logs_dir = os.path.join(self.results_dir, "logs")

        # Create directories
        for directory in [self.new_dir, self.results_dir, self.frames_dir,
                         self.detections_dir, self.responses_dir, self.prompts_dir,
                         self.videos_dir, self.logs_dir]:
            os.makedirs(directory, exist_ok=True)

        # Stats
        self.action_list = []
        self.cum_rewards = []
        self.rewards = 0
        self.steps_taken = 0
        self.video_frames = []
        self.checkpoint_interval = 50

        # Memory system - track last 4 actions for context
        self.memory_window = []  # Last 4 actions with reasoning
        self.memory_window_size = 4
        self.kills_this_episode = 0
        self.last_health = 100

        # Setup logging
        self.setup_logging()

        # Try to load state if resuming
        if resume and os.path.exists(state_file):
            if self.load_state(state_file):
                self.logger.info(f"Resumed from step {self.steps_taken} with reward {self.rewards}")
            else:
                self.logger.warning("Failed to load state, starting fresh")

        # Initialize API client
        self._init_api_client()

        # Initialize VizDoom environment
        self.env = VizDoomGroundTruth(scenario, resolution=resolution)
        if seed is not None:
            self.env.reset(seed=seed)
        else:
            self.env.reset()
        self.logger.info(f"VizDoom initialized for scenario: {scenario}")

        # Get controls
        self.controls = get_vizdoom_controls(scenario)
        self.logger.info(f"Controls: {self.controls}")

        # Run the experiment
        self.run_experiment()

        # Save summary
        self.save_summary()

    def load_state(self, state_file: str) -> bool:
        """Load state from checkpoint file."""
        try:
            with open(state_file, 'r') as f:
                state = json.load(f)

            self.steps_taken = state.get('steps_taken', 0)
            self.rewards = state.get('rewards', 0)
            self.action_list = state.get('action_list', [])
            self.cum_rewards = state.get('cum_rewards', [])

            # Load video frames from saved frame files
            self.video_frames = []
            for i in range(self.steps_taken):
                frame_path = os.path.join(self.frames_dir, f"frame_{i:04d}.jpg")
                if os.path.exists(frame_path):
                    frame = cv2.imread(frame_path)
                    if frame is not None:
                        self.video_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            print(f"Loaded state: step={self.steps_taken}, reward={self.rewards}")
            return True
        except Exception as e:
            print(f"Failed to load state: {e}")
            return False

    def save_state(self):
        """Save current state to checkpoint file."""
        state = {
            'steps_taken': self.steps_taken,
            'rewards': self.rewards,
            'action_list': self.action_list,
            'cum_rewards': self.cum_rewards,
            'scenario': self.scenario,
            'pipeline': self.pipeline,
            'provider': self.provider,
            'model_name': self.model_name,
            'seed': self.seed,
            'frame_skip': self.frame_skip,
            'timestamp': datetime.now().isoformat()
        }

        state_file = os.path.join(self.new_dir, "state.json")
        with open(state_file, 'w') as f:
            json.dump(state, f, indent=2)

    def _init_api_client(self):
        """Initialize the API client based on provider."""
        if self.provider == 'bedrock':
            try:
                from aws_model import BedrockUnifiedClient
                self.bedrock_client = BedrockUnifiedClient(region_name=self.aws_region)
                self.logger.info("Bedrock client initialized")
            except Exception as e:
                self.logger.error(f"Failed to initialize Bedrock: {e}")
                self.bedrock_client = None
        elif self.provider == 'openrouter':
            self.api_url = "https://openrouter.ai/api/v1/chat/completions"
            self.logger.info("OpenRouter client initialized")
        elif self.provider == 'anannas':
            self.api_url = "https://api.anannas.ai/v1/chat/completions"
            self.logger.info("Anannas.ai client initialized")
        else:
            self.logger.warning(f"Unknown provider: {self.provider}")

    def setup_logging(self):
        """Set up logging."""
        self.logger = logging.getLogger(f"VizDoom_{self.scenario}_{self.pipeline}")
        self.logger.setLevel(logging.DEBUG)

        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)

        log_file = os.path.join(self.logs_dir, f"vizdoom_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        self.logger.info("=" * 60)
        self.logger.info(f"VizDoom Experiment: {self.scenario} - {self.pipeline}")
        self.logger.info(f"Provider: {self.provider}, Model: {self.model_name}")
        self.logger.info(f"VLM Decisions: {self.num_frames}, Frame Skip: {self.frame_skip}, Seed: {self.seed}")
        self.logger.info(f"Total game frames: {self.num_frames * (self.frame_skip + 1)}")
        self.logger.info("=" * 60)

    def encode_image_to_base64(self, frame: np.ndarray) -> str:
        """Convert frame to base64 string."""
        # Convert RGB to BGR for cv2
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(buffer).decode('utf-8')

    def draw_detections_on_frame(self, frame: np.ndarray, gt_objects: List[VizDoomObjectInfo],
                                  vlm_objects: List[Dict] = None) -> np.ndarray:
        """
        Draw detection bounding boxes and labels on frame.

        Args:
            frame: RGB frame
            gt_objects: Ground truth objects from VizDoom
            vlm_objects: VLM-extracted objects (optional)

        Returns:
            Annotated frame (BGR for saving)
        """
        annotated = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)

        # Colors (BGR)
        GT_COLOR = (0, 255, 0)      # Green for ground truth
        VLM_COLOR = (0, 0, 255)     # Red for VLM-extracted
        TEXT_BG = (0, 0, 0)         # Black background for text

        # Draw ground truth objects
        for obj in gt_objects:
            screen_pos = obj.screen_position
            if screen_pos and screen_pos[0] > 0 and screen_pos[1] > 0:
                x, y = int(screen_pos[0]), int(screen_pos[1])

                # Estimate bounding box size based on distance (closer = larger)
                if obj.distance > 0:
                    size = max(20, min(150, int(500 / obj.distance)))
                else:
                    size = 50

                x1, y1 = x - size // 2, y - size // 2
                x2, y2 = x + size // 2, y + size // 2

                # Draw bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), GT_COLOR, 2)

                # Draw center point
                cv2.circle(annotated, (x, y), 5, GT_COLOR, -1)

                # Label with coordinates
                label = f"GT:{obj.label[:10]} ({x},{y}) d={obj.distance:.0f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), TEXT_BG, -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, GT_COLOR, 1)

        # Draw VLM-extracted objects
        if vlm_objects:
            for obj in vlm_objects:
                # Get coordinates - handle both formats
                x = obj.get('x', 0)
                y = obj.get('y', 0)
                width = obj.get('width', 50)
                height = obj.get('height', 50)

                # Skip invalid detections
                if x <= 0 or y <= 0:
                    continue

                # Use bounding box if provided
                coords = obj.get('coordinates', None)
                if coords and len(coords) == 4:
                    x1, y1, x2, y2 = [int(c) for c in coords]
                else:
                    x1, y1 = int(x - width // 2), int(y - height // 2)
                    x2, y2 = int(x + width // 2), int(y + height // 2)

                # Draw bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), VLM_COLOR, 2)

                # Draw center point
                cv2.circle(annotated, (int(x), int(y)), 5, VLM_COLOR, -1)

                # Label with coordinates
                label_text = obj.get('label', 'unknown')[:10]
                label = f"VLM:{label_text} ({int(x)},{int(y)})"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(annotated, (x1, y2), (x1 + tw + 4, y2 + th + 6), TEXT_BG, -1)
                cv2.putText(annotated, label, (x1 + 2, y2 + th + 2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, VLM_COLOR, 1)

        # Add legend
        cv2.rectangle(annotated, (10, 10), (200, 60), TEXT_BG, -1)
        cv2.putText(annotated, "Green = Ground Truth", (15, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, GT_COLOR, 1)
        cv2.putText(annotated, "Red = VLM Extracted", (15, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, VLM_COLOR, 1)

        # Add crosshair at center
        cx, cy = self.resolution[0] // 2, self.resolution[1] // 2
        cv2.line(annotated, (cx - 20, cy), (cx + 20, cy), (255, 255, 255), 1)
        cv2.line(annotated, (cx, cy - 20), (cx, cy + 20), (255, 255, 255), 1)

        return annotated

    def _make_api_call(self, messages: List[Dict], max_tokens: int = 2000,
                       include_image: bool = False, image_base64: str = None) -> Optional[str]:
        """Make API call to the provider."""

        if self.provider == 'bedrock' and hasattr(self, 'bedrock_client') and self.bedrock_client:
            try:
                bedrock_messages = []
                for msg in messages:
                    content = msg["content"]
                    if isinstance(content, str):
                        bedrock_content = [{"text": content}]
                    else:
                        bedrock_content = []
                        for item in content:
                            if "text" in item:
                                bedrock_content.append({"text": item["text"]})
                            elif "image_url" in item:
                                image_url = item["image_url"]["url"]
                                if image_url.startswith("data:image"):
                                    base64_data = image_url.split(",", 1)[1]
                                    bedrock_content.append({
                                        "image": {
                                            "format": "jpeg",
                                            "source": {"bytes": base64.b64decode(base64_data)}
                                        }
                                    })
                    bedrock_messages.append({"role": msg["role"], "content": bedrock_content})

                response = self.bedrock_client.chat_completion(
                    model=self.model_name,
                    messages=bedrock_messages,
                    max_tokens=max_tokens,
                    temperature=0
                )

                if 'choices' in response and response['choices']:
                    return response['choices'][0]['message']['content']
                return None

            except Exception as e:
                self.logger.error(f"Bedrock API error: {e}")
                return None

        elif self.provider == 'openrouter':
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0
            }

            try:
                response = requests.post(self.api_url, headers=headers, json=payload)
                response.raise_for_status()
                result = response.json()

                if 'choices' in result and result['choices']:
                    return result['choices'][0]['message']['content']
                return None

            except Exception as e:
                self.logger.error(f"OpenRouter API error: {e}")
                return None

        elif self.provider == 'anannas':
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.model_name,  # Format: provider/model-name, e.g., "openai/gpt-4o"
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0
            }

            try:
                response = requests.post(self.api_url, headers=headers, json=payload)
                response.raise_for_status()
                result = response.json()

                if 'choices' in result and result['choices']:
                    return result['choices'][0]['message']['content']
                return None

            except Exception as e:
                self.logger.error(f"Anannas API error: {e}")
                return None

        return None

    # ==================== DETECTION PROMPTS ====================

    def get_detection_prompt(self) -> str:
        """Get the prompt for VLM to extract objects from VizDoom frame with PIXEL COORDINATES."""
        return f"""You are an expert game frame analyzer for DOOM ({self.scenario} scenario).

Your task is to detect ALL visible objects in the image with HIGH PRECISION using PIXEL COORDINATES.

The frame resolution is {self.resolution[0]}x{self.resolution[1]} pixels.
- X coordinates: 0 (left edge) to {self.resolution[0]} (right edge)
- Y coordinates: 0 (top edge) to {self.resolution[1]} (bottom edge)
- Screen CENTER is at x={self.resolution[0]//2}, y={self.resolution[1]//2}

For each visible object, detect:
1. **Bounding box**: [x1, y1, x2, y2] in PIXEL coordinates
2. **Center position**: x, y coordinates of object center
3. **Type**: enemy, health, ammo, weapon, goal, obstacle

IMPORTANT:
- Provide EXACT pixel coordinates, not descriptions like "left" or "center"
- Enemies appear as brown/green humanoid figures
- The crosshair/gun is always at screen center (x={self.resolution[0]//2})
- Objects CLOSER to the player appear LARGER and LOWER on screen
- Objects FARTHER away appear SMALLER and HIGHER on screen

Return ONLY valid JSON:
{{
    "objects": [
        {{
            "id": 1,
            "label": "object type (e.g., Zombieman, Medikit, HealthBonus)",
            "x": integer (center x coordinate in pixels),
            "y": integer (center y coordinate in pixels),
            "width": integer (approximate width in pixels),
            "height": integer (approximate height in pixels),
            "coordinates": [x1, y1, x2, y2],
            "confidence": float (0-1)
        }}
    ],
    "total_objects": integer,
    "frame_analysis": "brief description of the scene"
}}"""

    def add_to_memory(self, action: int, reasoning: str, reward: float):
        """Add action to memory window."""
        action_name = self.controls.get(action, f"Action_{action}")
        self.memory_window.append({
            'step': self.steps_taken,
            'action': action_name,
            'reasoning': reasoning[:100] if reasoning else "",
            'reward': reward
        })
        # Keep only last N actions
        if len(self.memory_window) > self.memory_window_size:
            self.memory_window.pop(0)

    def get_memory_context(self) -> str:
        """Get memory context string for prompts."""
        if not self.memory_window:
            return ""

        parts = ["RECENT ACTIONS:"]
        for m in self.memory_window:
            reward_marker = "✓" if m['reward'] > 0 else "→"
            parts.append(f"  Step {m['step']}: {m['action']} [{reward_marker}] - \"{m['reasoning'][:50]}...\"")

        return "\n".join(parts)

    def get_scenario_context(self) -> str:
        """Get scenario-specific context and mechanics explanation."""
        contexts = {
            'defend_the_center': """SCENARIO: Defend The Center
You are standing in the CENTER of a circular arena. Enemies (brown monsters) spawn from the edges and walk toward you to attack. Your goal is to SHOOT them before they reach you.

CRITICAL GAME MECHANICS - READ CAREFULLY:
- Your gun/crosshair is ALWAYS FIXED at the EXACT CENTER of the screen (x=640)
- You CANNOT move, only TURN and SHOOT
- To HIT an enemy, the enemy MUST BE in the CENTER of your screen (x≈600-680)
- Turning is your ONLY way to aim - each turn rotates your view

AIMING RULES (MOST IMPORTANT):
- Enemy x < 500 → They are on LEFT → Use TURN_LEFT to bring them to center
- Enemy x > 780 → They are on RIGHT → Use TURN_RIGHT to bring them to center
- Enemy x between 550-730 → They are CENTERED → Use ATTACK to shoot!
- DON'T shoot if enemy is not centered - you will MISS

PRIORITY SYSTEM:
1. CLOSEST enemy = BIGGEST threat (larger on screen, smaller distance value)
2. If multiple enemies, prioritize the one closest to center that you can quickly aim at
3. Kill closest threats first, then turn to face others

SURVIVAL:
- Enemies that reach you HURT you (lose health)
- You have LIMITED ammo - don't waste shots on off-center enemies
- Health does NOT regenerate - stay alive as long as possible!""",

            'basic': """SCENARIO: Basic Navigation
Navigate to the GREEN VEST (goal) visible in the room.

CRITICAL GAME MECHANICS:
- MOVE_FORWARD walks toward where you're looking
- TURN_LEFT/RIGHT rotates your view
- Goal: Reach the green vest as fast as possible

STRATEGY:
1. Find the green vest in the scene
2. If vest is LEFT of center → TURN_LEFT
3. If vest is RIGHT of center → TURN_RIGHT
4. If vest is in CENTER → MOVE_FORWARD""",

            'deadly_corridor': """SCENARIO: Deadly Corridor
Navigate through a dangerous corridor filled with enemies to reach the goal vest at the end.

CRITICAL GAME MECHANICS - READ CAREFULLY:
- Your gun/crosshair is FIXED at CENTER of screen (x=640)
- To HIT enemies, they MUST be in center of screen before you shoot
- You CAN move forward, backward, and strafe left/right
- Enemies will shoot at you - take damage if hit

AIMING RULES:
- Enemy x < 500 → LEFT of crosshair → TURN_LEFT to aim
- Enemy x > 780 → RIGHT of crosshair → TURN_RIGHT to aim
- Enemy x between 550-730 → CENTERED → ATTACK to shoot!

COMBAT STRATEGY:
1. CLEAR enemies blocking your path before advancing
2. Don't run past enemies - they'll shoot you in the back
3. Prioritize closest/most dangerous enemies first
4. After killing nearby enemies, MOVE_FORWARD toward goal

NAVIGATION:
- Goal (green vest) is at END of corridor
- Move forward when path ahead is clear
- Strafe left/right to dodge enemy fire
- Pick up health packs (blue/white cross) if injured

SURVIVAL:
- Health does NOT regenerate
- Ammo is limited - make shots count (aim before shooting)
- Balance between killing enemies and making progress""",

            'my_way_home': """SCENARIO: My Way Home (Maze Navigation)
Find your way through a maze to reach the goal.

CRITICAL GAME MECHANICS:
- This is a maze - you need to explore
- No enemies, just navigation
- Goal is somewhere in the maze

STRATEGY:
1. Look for open passages
2. Turn to face open directions
3. Move forward to explore
4. Remember dead ends"""
        }
        return contexts.get(self.scenario, f"SCENARIO: {self.scenario}\nNavigate and complete the objective.")

    def get_action_prompt_frame_only(self, frame_base64: str, player_state: dict = None) -> List[Dict]:
        """Create prompt for frame-only pipeline."""
        controls_text = "\n".join([f"- Action {k}: {v}" for k, v in self.controls.items()])
        scenario_context = self.get_scenario_context()
        memory_context = self.get_memory_context()

        # Player status section
        status_section = ""
        if player_state:
            health = player_state.get('health', 100)
            # Ammo is a dict of ammo types - get total or first value
            ammo_dict = player_state.get('ammo', {})
            if isinstance(ammo_dict, dict):
                ammo = sum(ammo_dict.values()) if ammo_dict else 50
            else:
                ammo = ammo_dict if ammo_dict else 50
            health_warning = " ⚠️ LOW!" if health < 30 else ""
            ammo_warning = " ⚠️ LOW!" if ammo < 10 else ""
            status_section = f"""
YOUR STATUS (GROUND TRUTH):
- Health: {health}{health_warning}
- Ammo: {ammo}{ammo_warning}
- Kills: {self.kills_this_episode}
"""

        # Memory section
        memory_section = ""
        if memory_context:
            memory_section = f"\n{memory_context}\n"

        prompt = f"""You are playing DOOM.

{scenario_context}
{status_section}{memory_section}
AVAILABLE ACTIONS:
{controls_text}

DECISION PROCESS:
1. SCAN: What enemies/objects do you see? Where on screen? (left/center/right)
2. THREAT: What's the closest/most dangerous enemy?
3. AIM CHECK: Is target in CENTER of screen (x≈550-730)? If not, which way to turn?
4. ACTION: Execute the right action based on target position

COMMON MISTAKES TO AVOID:
- DON'T shoot if enemy is not centered - you'll miss and waste ammo
- DON'T ignore enemies behind/beside you - turn to face threats
- DON'T keep turning the same direction if enemy is on other side

Return ONLY JSON:
{{
    "reasoning": "brief analysis: what I see, where it is, what action I chose and why",
    "action": integer_action_code
}}"""

        return [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_base64}"}}
            ]
        }]

    def get_action_prompt_with_symbols(self, frame_base64: str, symbols: Dict,
                                        is_ground_truth: bool = False) -> List[Dict]:
        """Create prompt for frame + symbols pipeline."""
        controls_text = "\n".join([f"- Action {k}: {v}" for k, v in self.controls.items()])
        scenario_context = self.get_scenario_context()

        source = "Ground Truth (from game engine)" if is_ground_truth else "VLM-Extracted"

        # Format objects
        objects_text = ""
        if 'objects' in symbols:
            for obj in symbols['objects']:
                if is_ground_truth:
                    # Ground truth format - match Atari style with position hints for aiming
                    screen_pos = obj.get('screen_position', (0, 0))
                    screen_x = screen_pos[0] if isinstance(screen_pos, tuple) else 0
                    screen_y = screen_pos[1] if isinstance(screen_pos, tuple) else 0
                    distance = obj.get('distance', 0)

                    # Estimate size from distance (closer = larger)
                    if distance > 0:
                        estimated_size = max(20, min(200, int(500 / distance)))
                    else:
                        estimated_size = 50

                    # Calculate position hint for aiming
                    screen_width = self.resolution[0]
                    if screen_x < screen_width * 0.4:
                        position_hint = " [LEFT of crosshair - turn left to aim]"
                    elif screen_x > screen_width * 0.6:
                        position_hint = " [RIGHT of crosshair - turn right to aim]"
                    else:
                        position_hint = " [CENTER - in crosshair, can shoot]"

                    label = f"{obj.get('category', 'unknown')} ({obj.get('label', '')})"
                    objects_text += f"- Object '{label}': positioned at coordinates x={int(screen_x)}, y={int(screen_y)}, size {estimated_size}x{estimated_size}, distance={distance:.1f}{position_hint}\n"
                else:
                    # VLM-extracted format - uses x, y directly (pixel coordinates)
                    # Match Atari format: Object 'label': positioned at coordinates x={x}, y={y}, size {width}x{height}
                    label = obj.get('label', obj.get('type', 'unknown'))
                    x = obj.get('x', 0)
                    y = obj.get('y', 0)
                    width = obj.get('width', 0)
                    height = obj.get('height', 0)

                    # Calculate position hint from x coordinate (VizDoom-specific for aiming)
                    screen_width = self.resolution[0]
                    if x < screen_width * 0.4:
                        position_hint = " [LEFT of crosshair - turn left to aim]"
                    elif x > screen_width * 0.6:
                        position_hint = " [RIGHT of crosshair - turn right to aim]"
                    else:
                        position_hint = " [CENTER - in crosshair, can shoot]"

                    objects_text += f"- Object '{label}': positioned at coordinates x={x}, y={y}, size {width}x{height}{position_hint}\n"

        # Player state for ground truth
        player_text = ""
        if is_ground_truth and 'player_state' in symbols:
            ps = symbols['player_state']
            health = ps.get('health', 100)
            # Ammo is a dict of ammo types - get total or first value
            ammo_dict = ps.get('ammo', {})
            if isinstance(ammo_dict, dict):
                ammo = sum(ammo_dict.values()) if ammo_dict else 50
            else:
                ammo = ammo_dict if ammo_dict else 50
            health_warning = " ⚠️ LOW!" if health < 30 else ""
            ammo_warning = " ⚠️ LOW!" if ammo < 10 else ""
            player_text = f"""
YOUR STATUS (GROUND TRUTH):
- Health: {health}{health_warning}
- Ammo: {ammo}{ammo_warning}
- Kills: {self.kills_this_episode}
"""

        # Memory section
        memory_context = self.get_memory_context()
        memory_section = ""
        if memory_context:
            memory_section = f"\n{memory_context}\n"

        prompt = f"""You are playing DOOM.

{scenario_context}
{player_text}{memory_section}
AVAILABLE ACTIONS:
{controls_text}

DETECTED OBJECTS ({source}):
{objects_text}

CRITICAL: Use the symbolic X coordinates to decide your action!
- x < 500 means enemy is LEFT → TURN_LEFT
- x > 780 means enemy is RIGHT → TURN_RIGHT
- x between 550-730 means enemy is CENTERED → ATTACK

DECISION PROCESS:
1. CHECK OBJECTS: Find closest enemy (smallest distance value)
2. CHECK X POSITION: Is closest enemy LEFT (<500), CENTER (550-730), or RIGHT (>780)?
3. EXECUTE: Turn toward enemy OR shoot if centered

Return ONLY JSON:
{{
    "reasoning": "Enemy at x=XXX (LEFT/CENTER/RIGHT), distance=X. Action: [turn/shoot]",
    "action": integer_action_code
}}"""

        return [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_base64}"}}
            ]
        }]

    def get_action_prompt_symbol_only(self, symbols: Dict) -> List[Dict]:
        """Create prompt for symbol-only pipeline (no visual frame)."""
        controls_text = "\n".join([f"- Action {k}: {v}" for k, v in self.controls.items()])
        scenario_context = self.get_scenario_context()

        # Format objects with position hints
        objects_text = ""
        screen_width = self.resolution[0]
        for obj in symbols.get('objects', []):
            screen_pos = obj.get('screen_position', (0, 0))
            screen_x = screen_pos[0] if isinstance(screen_pos, tuple) else 0

            # Calculate position hint
            if screen_x < screen_width * 0.4:
                position_hint = "LEFT of center → need TURN_LEFT to aim"
            elif screen_x > screen_width * 0.6:
                position_hint = "RIGHT of center → need TURN_RIGHT to aim"
            else:
                position_hint = "CENTER → can ATTACK now!"

            objects_text += f"- {obj.get('category', 'unknown')} ({obj.get('label', '')}): "
            objects_text += f"screen_x={screen_x}, {position_hint}, "
            objects_text += f"distance={obj.get('distance', 0):.1f} units\n"

        # Player state
        ps = symbols.get('player_state', {})
        player_text = f"""
YOUR STATUS:
- Health: {ps.get('health', 100)}
- Armor: {ps.get('armor', 0)}
"""

        prompt = f"""You are playing DOOM using ONLY coordinate data (NO visual frame).

{scenario_context}

AVAILABLE ACTIONS:
{controls_text}

GAME STATE (from game engine):
{objects_text}
{player_text}

COORDINATE SYSTEM:
- Screen width: {self.resolution[0]} pixels
- Screen center (crosshair): x = {self.resolution[0] // 2}
- Objects with screen_x < {int(screen_width * 0.4)} are LEFT of center
- Objects with screen_x > {int(screen_width * 0.6)} are RIGHT of center
- Objects with screen_x between {int(screen_width * 0.4)}-{int(screen_width * 0.6)} are in CENTER

Based ONLY on the coordinate data above (no visual), choose the optimal action.

Think step by step:
1. Find the closest enemy (smallest distance)
2. Check their screen_x position
3. If LEFT of center → TURN_LEFT
4. If RIGHT of center → TURN_RIGHT
5. If CENTER → ATTACK

Return ONLY JSON:
{{
    "reasoning": "your analysis based on coordinates",
    "action": integer_action_code
}}"""

        return [{
            "role": "user",
            "content": prompt
        }]

    # ==================== MAIN EXECUTION ====================

    def extract_symbols_from_frame(self, frame: np.ndarray) -> Dict:
        """Use VLM to extract symbolic information from frame."""
        symbols, _ = self.extract_symbols_from_frame_with_response(frame)
        return symbols

    def extract_symbols_from_frame_with_response(self, frame: np.ndarray) -> Tuple[Dict, str]:
        """Use VLM to extract symbolic information from frame. Returns (symbols, raw_response)."""
        frame_base64 = self.encode_image_to_base64(frame)

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": self.get_detection_prompt()},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_base64}"}}
            ]
        }]

        response = self._make_api_call(messages, max_tokens=2000)

        if response:
            # Try to parse JSON
            try:
                # Find JSON in response
                json_match = re.search(r'\{[\s\S]*\}', response)
                if json_match:
                    return json.loads(json_match.group()), response
            except json.JSONDecodeError:
                self.logger.warning("Failed to parse detection response as JSON")

        return {"objects": [], "scene_description": "unknown", "threat_level": "unknown"}, response or ""

    def get_ground_truth_symbols(self) -> Dict:
        """Get ground truth symbols from VizDoom engine."""
        frame, objects, player_state = self.env.get_frame_and_objects()

        return {
            "objects": [obj.to_dict() for obj in objects],
            "player_state": player_state.to_dict(),
            "source": "vizdoom_engine"
        }

    def _extract_prompt_text(self, messages: List[Dict]) -> str:
        """Extract readable text from messages (excluding base64 image data)."""
        prompt_text = ""
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")

            prompt_text += f"=== {role.upper()} ===\n"

            if isinstance(content, str):
                prompt_text += content + "\n"
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if "text" in item:
                            prompt_text += item["text"] + "\n"
                        elif "image_url" in item:
                            prompt_text += "[IMAGE ATTACHED]\n"
                    else:
                        prompt_text += str(item) + "\n"
            prompt_text += "\n"

        return prompt_text

    def get_action(self, frame: np.ndarray, step: int) -> Tuple[int, str, Dict]:
        """Get action based on pipeline type."""
        frame_base64 = self.encode_image_to_base64(frame)
        extracted_symbols = None
        gt_symbols = None
        detection_prompt = None
        detection_response = None

        if self.pipeline == 'frame_only':
            # Get player state for status display even in frame_only mode
            _, _, player_state = self.env.get_frame_and_objects()
            messages = self.get_action_prompt_frame_only(frame_base64, player_state.to_dict())

        elif self.pipeline == 'frame_self_symbols':
            # Stage 1: Extract symbols - capture the detection prompt
            detection_prompt = self.get_detection_prompt()
            extracted_symbols, detection_response = self.extract_symbols_from_frame_with_response(frame)
            self.logger.debug(f"Extracted {len(extracted_symbols.get('objects', []))} objects")

            # Stage 2: Decide action
            messages = self.get_action_prompt_with_symbols(frame_base64, extracted_symbols, is_ground_truth=False)

        elif self.pipeline == 'frame_gt_symbols':
            gt_symbols = self.get_ground_truth_symbols()
            messages = self.get_action_prompt_with_symbols(frame_base64, gt_symbols, is_ground_truth=True)

        elif self.pipeline == 'symbol_only':
            gt_symbols = self.get_ground_truth_symbols()
            messages = self.get_action_prompt_symbol_only(gt_symbols)

        # Capture action prompt text (without base64 image data)
        action_prompt = self._extract_prompt_text(messages)

        # Make API call
        response = self._make_api_call(messages, max_tokens=1500)

        # Parse response
        action = 0
        reasoning = "No response"

        if response:
            try:
                json_match = re.search(r'\{[^}]*"action"\s*:\s*(\d+)[^}]*\}', response, re.DOTALL)
                if json_match:
                    action = int(json_match.group(1))
                    reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', response, re.DOTALL)
                    reasoning = reasoning_match.group(1) if reasoning_match else "No reasoning"
            except:
                self.logger.warning(f"Failed to parse action from response")

        # Validate action
        if action >= len(self.controls):
            action = 0

        # Return metadata with prompts
        metadata = {
            "extracted_symbols": extracted_symbols,
            "gt_symbols": gt_symbols,
            "raw_response": response,
            "detection_prompt": detection_prompt,
            "detection_response": detection_response,
            "action_prompt": action_prompt
        }

        return action, reasoning, metadata

    def run_experiment(self):
        """Run the main experiment loop with frame skipping."""
        start_step = self.steps_taken
        remaining_frames = self.num_frames - start_step

        if remaining_frames <= 0:
            self.logger.info(f"Experiment already complete ({self.steps_taken}/{self.num_frames} steps)")
            return

        if start_step > 0:
            self.logger.info(f"Resuming {self.pipeline} experiment from step {start_step}...")
        else:
            self.logger.info(f"Starting {self.pipeline} experiment...")

        self.logger.info(f"Frame skip: {self.frame_skip} (VLM decides, then action repeats for {self.frame_skip + 1} frames)")

        game_frame = start_step * (self.frame_skip + 1)  # Estimate game frames if resuming

        for step in tqdm(range(start_step, self.num_frames), desc=f"VizDoom {self.scenario}", initial=start_step, total=self.num_frames):
            # Get current frame and state for VLM decision
            frame, objects, player_state = self.env.get_frame_and_objects()

            # Get action from VLM
            action, reasoning, metadata = self.get_action(frame, step)

            # Execute action for (frame_skip + 1) frames
            step_reward = 0
            for skip_idx in range(self.frame_skip + 1):
                _, reward, done, _, info = self.env.step(action)
                step_reward += reward
                game_frame += 1

                # Collect frame for video
                if not done:
                    current_frame, _, _ = self.env.get_frame_and_objects()
                    self.video_frames.append(current_frame)
                else:
                    self.video_frames.append(frame)

                # Handle episode end during skip
                if done:
                    self.logger.info(f"Episode finished at game frame {game_frame}")
                    self.env.reset(seed=self.seed)
                    break

            # Update stats (accumulated reward from all skipped frames)
            self.rewards += step_reward
            self.action_list.append(action)
            self.cum_rewards.append(self.rewards)
            self.steps_taken += 1

            # Save step data (only for VLM decision frame)
            self.save_step_data(step, frame, objects, player_state, action, reasoning, metadata)

            # Log progress
            if step % 10 == 0:
                self.logger.info(f"VLM Step {step} (game frame ~{game_frame}): action={action} ({self.controls.get(action, 'UNKNOWN')}), "
                               f"step_reward={step_reward:.1f}, total={self.rewards:.1f}")

            # Checkpoint and save state
            if (step + 1) % self.checkpoint_interval == 0:
                self.save_checkpoint(f"step_{step + 1}")
                self.save_state()  # Save state for resume capability

        # Final checkpoint and state
        self.save_checkpoint("final")
        self.save_state()
        self.logger.info(f"Experiment complete: {self.steps_taken} VLM decisions, {game_frame} game frames")

    def save_step_data(self, step: int, frame: np.ndarray, objects: List[VizDoomObjectInfo],
                       player_state: PlayerState, action: int, reasoning: str, metadata: Dict):
        """Save comprehensive step data."""
        # Save frame
        frame_path = os.path.join(self.frames_dir, f"frame_{step:04d}.jpg")
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(frame_path, frame_bgr)

        # Save response
        response_data = {
            "step": step,
            "action": action,
            "action_name": self.controls.get(action, "UNKNOWN"),
            "reasoning": reasoning,
            "pipeline": self.pipeline,
            "cumulative_reward": self.rewards,
            "timestamp": datetime.now().isoformat()
        }
        response_path = os.path.join(self.responses_dir, f"response_{step:04d}.json")
        with open(response_path, 'w') as f:
            json.dump(response_data, f, indent=2)

        # Save detection data
        detection_dir = os.path.join(self.detections_dir, f"step_{step:04d}")
        os.makedirs(detection_dir, exist_ok=True)

        # Ground truth
        gt_data = {
            "objects": [convert_numpy_types(obj.to_dict()) for obj in objects],
            "player_state": convert_numpy_types(player_state.to_dict()),
            "num_objects": len(objects)
        }
        with open(os.path.join(detection_dir, "ground_truth.json"), 'w') as f:
            json.dump(gt_data, f, indent=2)

        # VLM-extracted symbols (if applicable)
        vlm_objects = None
        if metadata.get("extracted_symbols"):
            with open(os.path.join(detection_dir, "vlm_extracted.json"), 'w') as f:
                json.dump(metadata["extracted_symbols"], f, indent=2)
            vlm_objects = metadata["extracted_symbols"].get("objects", [])

        # Raw response
        if metadata.get("raw_response"):
            with open(os.path.join(detection_dir, "raw_response.txt"), 'w') as f:
                f.write(metadata["raw_response"])

        # Save annotated frame with detections drawn
        annotated_frame = self.draw_detections_on_frame(frame, objects, vlm_objects)
        annotated_path = os.path.join(detection_dir, "annotated_frame.jpg")
        cv2.imwrite(annotated_path, annotated_frame)

        # Save prompts to prompts directory
        prompt_file = os.path.join(self.prompts_dir, f"prompt_{step:04d}.txt")
        with open(prompt_file, 'w') as f:
            f.write(f"{'='*60}\n")
            f.write(f"STEP {step} - Pipeline: {self.pipeline}\n")
            f.write(f"{'='*60}\n\n")

            # For frame_self_symbols, save both detection and action prompts
            if metadata.get("detection_prompt"):
                f.write(">>> STAGE 1: DETECTION PROMPT <<<\n")
                f.write("-" * 40 + "\n")
                f.write(metadata["detection_prompt"])
                f.write("\n\n")

                if metadata.get("detection_response"):
                    f.write(">>> DETECTION RESPONSE <<<\n")
                    f.write("-" * 40 + "\n")
                    f.write(metadata["detection_response"])
                    f.write("\n\n")

                f.write(">>> STAGE 2: ACTION PROMPT <<<\n")
                f.write("-" * 40 + "\n")
            else:
                f.write(">>> ACTION PROMPT <<<\n")
                f.write("-" * 40 + "\n")

            if metadata.get("action_prompt"):
                f.write(metadata["action_prompt"])
                f.write("\n")

            f.write(">>> ACTION RESPONSE <<<\n")
            f.write("-" * 40 + "\n")
            if metadata.get("raw_response"):
                f.write(metadata["raw_response"])
            else:
                f.write("No response")
            f.write("\n\n")

            f.write(f">>> RESULT <<<\n")
            f.write(f"Action: {action} ({self.controls.get(action, 'UNKNOWN')})\n")
            f.write(f"Reasoning: {reasoning}\n")

    def save_checkpoint(self, name: str):
        """Save checkpoint."""
        checkpoint_dir = os.path.join(self.results_dir, f"checkpoint_{name}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save CSV
        with open(os.path.join(checkpoint_dir, "actions_rewards.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "action", "action_name", "cumulative_reward"])
            for i, (a, r) in enumerate(zip(self.action_list, self.cum_rewards)):
                writer.writerow([i, a, self.controls.get(a, "UNKNOWN"), r])

        # Save video
        if self.video_frames:
            video_path = os.path.join(self.videos_dir, f"gameplay_{name}.mp4")
            h, w = self.video_frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video = cv2.VideoWriter(video_path, fourcc, 10.0, (w, h))
            for frame in self.video_frames:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                video.write(frame_bgr)
            video.release()

        self.logger.info(f"Checkpoint '{name}' saved: {self.steps_taken} steps, {self.rewards:.1f} reward")

    def save_summary(self):
        """Save experiment summary."""
        summary = {
            "scenario": self.scenario,
            "pipeline": self.pipeline,
            "provider": self.provider,
            "model": self.model_name,
            "total_vlm_decisions": self.steps_taken,
            "total_game_frames": self.steps_taken * (self.frame_skip + 1),
            "frame_skip": self.frame_skip,
            "total_reward": self.rewards,
            "seed": self.seed,
            "resolution": self.resolution,
            "timestamp": datetime.now().isoformat()
        }

        with open(os.path.join(self.new_dir, "summary.json"), 'w') as f:
            json.dump(summary, f, indent=2)

        self.logger.info("=" * 60)
        self.logger.info(f"Experiment Complete: {self.scenario} - {self.pipeline}")
        self.logger.info(f"Total Steps: {self.steps_taken}, Total Reward: {self.rewards:.1f}")
        self.logger.info("=" * 60)

        # Cleanup
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description="VizDoom Symbolic Experiments")
    parser.add_argument("--scenario", type=str, default="basic",
                       choices=["basic", "defend_the_center", "deadly_corridor",
                               "my_way_home", "health_gathering"],
                       help="VizDoom scenario")
    parser.add_argument("--pipeline", type=str, default="frame_only",
                       choices=["frame_only", "frame_self_symbols", "frame_gt_symbols", "symbol_only"],
                       help="Pipeline type")
    parser.add_argument("--provider", type=str, default="bedrock",
                       choices=["bedrock", "openrouter", "anannas"],
                       help="API provider (bedrock, openrouter, or anannas)")
    parser.add_argument("--model", type=str, default="anthropic.claude-sonnet-4-20250514-v1:0",
                       help="Model name")
    parser.add_argument("--frames", type=int, default=300,
                       help="Number of VLM decisions to make")
    parser.add_argument("--frame-skip", type=int, default=2,
                       help="Frames to skip between VLM calls (default: 2, so action repeats for 3 frames)")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed")
    parser.add_argument("--output", type=str, default="./vizdoom_experiments/",
                       help="Output directory")
    parser.add_argument("--api-key", type=str, default=None,
                       help="API key (for OpenRouter or Anannas)")
    parser.add_argument("--aws-region", type=str, default="us-east-1",
                       help="AWS region (for Bedrock)")
    parser.add_argument("--resume", action="store_true",
                       help="Resume from last checkpoint if run exists")
    parser.add_argument("--new-run", action="store_true",
                       help="Create new run with timestamp if run exists (don't overwrite)")

    args = parser.parse_args()

    # Validate mutually exclusive options
    if args.resume and args.new_run:
        print("Error: Cannot use both --resume and --new-run. Choose one.")
        return

    # Load API key from file if not provided
    if args.provider == "openrouter" and not args.api_key:
        try:
            with open("OPENROUTER_API_KEY.txt", "r") as f:
                args.api_key = f.read().strip()
        except:
            print("Error: OpenRouter API key required. Provide --api-key or create OPENROUTER_API_KEY.txt")
            return

    runner = VizDoomSymbolicRunner(
        scenario=args.scenario,
        pipeline=args.pipeline,
        provider=args.provider,
        model_name=args.model,
        output_dir=args.output,
        api_key=args.api_key,
        num_frames=args.frames,
        aws_region=args.aws_region,
        seed=args.seed,
        frame_skip=args.frame_skip,
        resume=args.resume,
        new_run=args.new_run
    )


if __name__ == "__main__":
    main()
