#!/usr/bin/env python3
"""
AI2-THOR Symbolic Runner - Supports all 4 pipelines for AI2-THOR:
1. Frame-only (F): VLM sees only the frame
2. Frame + Self-Extracted Symbols (F+S-self): VLM extracts objects, then decides
3. Frame + Ground-Truth Symbols (F+S-GT): VLM gets frame + simulator ground truth
4. Symbol-only (S-GT): VLM gets only ground truth coordinates (no frame)

This mirrors the Atari/VizDoom/Habitat experimental setup for indoor 3D environments.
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

from ai2thor_ground_truth import (
    AI2THORGroundTruth, AI2THORObjectInfo, AI2THORAgentState,
    get_ai2thor_controls
)


def convert_numpy_types(obj):
    """Recursively convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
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


class AI2THORSymbolicRunner:
    """
    Unified runner for all AI2-THOR pipelines.

    Pipelines:
    - 'frame_only': Direct frame to VLM
    - 'frame_self_symbols': VLM extracts symbols from frame, then decides
    - 'frame_gt_symbols': Frame + ground truth from simulator
    - 'symbol_only': Only ground truth symbols (no frame)
    """

    def __init__(
        self,
        scene_type: str,
        pipeline: str,
        provider: str,
        model_name: str,
        output_dir: str = "./ai2thor_experiments/",
        api_key: str = None,
        num_frames: int = 300,
        aws_region: str = "us-east-1",
        seed: int = None,
        resolution: Tuple[int, int] = (1280, 720),
        frame_skip: int = 0,
        resume: bool = False,
        new_run: bool = False,
        task_type: str = "explore"
    ):
        self.scene_type = scene_type
        self.task_type = task_type
        self.pipeline = pipeline
        self.provider = provider.lower()
        self.model_name = model_name
        self.num_frames = num_frames
        self.seed = seed
        self.aws_region = aws_region
        self.api_key = api_key
        self.resolution = resolution
        self.frame_skip = frame_skip
        self.resume_mode = resume
        self.new_run_mode = new_run

        # Validate pipeline
        valid_pipelines = ['frame_only', 'frame_self_symbols', 'frame_gt_symbols', 'symbol_only']
        if pipeline not in valid_pipelines:
            raise ValueError(f"Invalid pipeline: {pipeline}. Must be one of {valid_pipelines}")

        # Results directory structure
        self.base_dir = output_dir
        model_safe = model_name.replace('/', '_').replace(':', '_')
        base_run_name = f"ai2thor_{scene_type}_{task_type}_{provider}_{model_safe}_{pipeline}"

        # Check if existing run exists
        self.new_dir = os.path.join(self.base_dir, base_run_name)
        state_file = os.path.join(self.new_dir, "state.json")

        if os.path.exists(self.new_dir) and os.path.exists(state_file):
            if new_run:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                self.new_dir = os.path.join(self.base_dir, f"{base_run_name}_{timestamp}")
                print(f"Creating new run: {self.new_dir}")
            elif resume:
                print(f"Resuming existing run: {self.new_dir}")
            else:
                print(f"\nExisting run found: {self.new_dir}")
                print("Use --resume to continue from checkpoint, or --new-run to start fresh with timestamp.")
                print("Skipping...\n")
                return
        elif os.path.exists(self.new_dir) and not os.path.exists(state_file):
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
        self.objects_picked = 0
        self.objects_placed = 0

        # Task-specific tracking
        self.target_objects = self._get_target_objects()
        self.collected_objects = set()  # Track which target objects collected
        self.task_completed = False
        self.completion_step = None

        # Memory system - last 4 detailed, older summarized
        self.memory_window = []  # Last 4 detailed actions/reasoning
        self.memory_summary = ""  # Single summary of older actions
        self.memory_window_size = 4  # Keep last 4 detailed
        self._summary_actions = []  # Track actions in summary
        self._summary_start_step = None
        self._summary_end_step = None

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

        # Initialize AI2-THOR environment
        self.env = AI2THORGroundTruth(
            scene_type=scene_type,
            resolution=resolution
        )

        # Set pickup targets to filter what can be picked up
        # This ensures the agent can ONLY pick up target objects
        if self.target_objects:
            self.env.pickup_targets = self.target_objects
            self.logger.info(f"Pickup filter set: {self.target_objects}")

        # Pass collected types to environment to prevent re-collecting
        self.env.collected_types = self.collected_objects
        self.logger.info("Duplicate type prevention enabled")

        # Set target receptacle for PUT actions (task-specific)
        if task_type == 'collect_food':
            self.env.target_receptacle = 'CounterTop'
            self.logger.info("PUT action will prioritize CounterTop receptacle")

        if seed is not None:
            self.env.reset(seed=seed)
        else:
            self.env.reset()
        self.logger.info(f"AI2-THOR initialized: {scene_type}")

        # Get controls
        self.controls = get_ai2thor_controls(scene_type)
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
            self.objects_picked = state.get('objects_picked', 0)
            self.objects_placed = state.get('objects_placed', 0)

            # Load video frames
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
            'objects_picked': self.objects_picked,
            'objects_placed': self.objects_placed,
            'scene_type': self.scene_type,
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

    def _get_target_objects(self) -> set:
        """Get target objects for the current task."""
        task_targets = {
            'collect_food': {'Apple', 'Tomato', 'Bread', 'Potato', 'Lettuce', 'Egg'},
            'find_tomato': {'Tomato'},  # Single object task
            'find_apple': {'Apple'},
            'rearrange': set(),  # No specific targets
            'navigate_to_fridge': set(),
            'tidy_up': set(),
            'explore': set()
        }
        return task_targets.get(self.task_type, set())

    def _check_task_completion(self) -> bool:
        """Check if task goals are met."""
        if not self.target_objects:
            return False  # No specific completion criteria

        # For collect tasks, check if all targets collected
        return self.collected_objects >= self.target_objects

    def setup_logging(self):
        """Set up logging."""
        self.logger = logging.getLogger(f"AI2THOR_{self.scene_type}_{self.pipeline}")
        self.logger.setLevel(logging.DEBUG)

        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)

        log_file = os.path.join(self.logs_dir, f"ai2thor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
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
        self.logger.info(f"AI2-THOR Experiment: {self.scene_type} - {self.task_type} - {self.pipeline}")
        self.logger.info(f"Provider: {self.provider}, Model: {self.model_name}")
        self.logger.info(f"VLM Decisions: {self.num_frames}, Frame Skip: {self.frame_skip}, Seed: {self.seed}")
        self.logger.info("=" * 60)

    def encode_image_to_base64(self, frame: np.ndarray) -> str:
        """Convert frame to base64 string."""
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(buffer).decode('utf-8')

    def update_memory(self, step: int, action: int, reasoning: str, reward: float, success: bool):
        """Update rolling memory - always keep last 4 detailed, summarize older."""
        action_name = list(self.controls.values())[action] if action < len(self.controls) else "UNKNOWN"
        memory_entry = {
            "step": step,
            "action": action_name,
            "reasoning": reasoning,  # Keep full reasoning
            "reward": reward,
            "success": success
        }
        self.memory_window.append(memory_entry)

        # Keep only last 4 detailed, move older ones to summary
        if len(self.memory_window) > self.memory_window_size:
            oldest = self.memory_window.pop(0)
            self._add_to_summary(oldest)

    def _add_to_summary(self, entry: dict):
        """Add an entry to the running summary."""
        action_name = entry["action"].split()[0]
        self._summary_actions.append(action_name)

        if self._summary_start_step is None:
            self._summary_start_step = entry["step"]
        self._summary_end_step = entry["step"]

        # Rebuild summary string
        action_counts = {}
        for a in self._summary_actions:
            action_counts[a] = action_counts.get(a, 0) + 1

        actions_str = ", ".join([f"{k}x{v}" for k, v in action_counts.items()])
        self.memory_summary = f"Steps 0-{self._summary_end_step}: {actions_str}"

    def get_memory_context(self) -> str:
        """Get memory context string for prompts."""
        if not self.memory_summary and not self.memory_window:
            return ""

        parts = []

        if self.memory_summary:
            parts.append(f"HISTORY: {self.memory_summary}")

        if self.memory_window:
            parts.append("LAST 4 ACTIONS:")
            for m in self.memory_window:
                success_marker = "✓" if m['success'] else "✗ FAILED"
                parts.append(f"  Step {m['step']}: {m['action']} [{success_marker}] - \"{m['reasoning']}\"")

        return "\n".join(parts)

    def draw_detections_on_frame(self, frame: np.ndarray, gt_objects: List[AI2THORObjectInfo],
                                  vlm_objects: List[Dict] = None) -> np.ndarray:
        """Draw detection bounding boxes and labels on frame."""
        annotated = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)

        GT_COLOR = (0, 255, 0)      # Green for ground truth
        VLM_COLOR = (0, 0, 255)     # Red for VLM-extracted
        TEXT_BG = (0, 0, 0)         # Black background

        # Draw ground truth objects
        for obj in gt_objects:
            if not obj.visible:
                continue

            if obj.bounding_box:
                x1, y1, x2, y2 = obj.bounding_box
            else:
                x, y = obj.screen_position
                size = max(30, min(100, int(80 / max(obj.distance, 0.5))))
                x1, y1 = x - size // 2, y - size // 2
                x2, y2 = x + size // 2, y + size // 2

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), GT_COLOR, 2)

            # Label
            label = f"GT:{obj.label[:12]} d={obj.distance:.1f}m"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), TEXT_BG, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, GT_COLOR, 1)

        # Draw VLM-extracted objects
        if vlm_objects:
            for obj in vlm_objects:
                x = obj.get('x', 0)
                y = obj.get('y', 0)
                width = obj.get('width', 50)
                height = obj.get('height', 50)

                if x <= 0 or y <= 0:
                    continue

                x1, y1 = int(x - width // 2), int(y - height // 2)
                x2, y2 = int(x + width // 2), int(y + height // 2)

                cv2.rectangle(annotated, (x1, y1), (x2, y2), VLM_COLOR, 2)

                label_text = obj.get('label', 'unknown')[:12]
                label = f"VLM:{label_text}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(annotated, (x1, y2), (x1 + tw + 4, y2 + th + 6), TEXT_BG, -1)
                cv2.putText(annotated, label, (x1 + 2, y2 + th + 2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, VLM_COLOR, 1)

        # Legend
        cv2.rectangle(annotated, (10, 10), (200, 60), TEXT_BG, -1)
        cv2.putText(annotated, "Green = Ground Truth", (15, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, GT_COLOR, 1)
        cv2.putText(annotated, "Red = VLM Extracted", (15, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, VLM_COLOR, 1)

        return annotated

    def _make_api_call(self, messages: List[Dict], max_tokens: int = 2000) -> Optional[str]:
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

    def get_scene_context(self) -> str:
        """Get scene-specific context and task description based on task_type."""

        # Scene descriptions (shared across tasks)
        scene_desc = {
            'kitchen': "You are in a kitchen with appliances (fridge, microwave, stove), counters, and various objects (mugs, plates, food items).",
            'living_room': "You are in a living room with furniture (sofa, chairs, coffee table), electronics (TV), and decorative items.",
            'bedroom': "You are in a bedroom with a bed, dresser, desk, and personal items.",
            'bathroom': "You are in a bathroom with fixtures (toilet, sink, bathtub) and toiletries."
        }

        # Task-specific goals
        task_prompts = {
            'explore': {
                'kitchen': """TASK: Explore the kitchen and interact with objects.
- Navigate to find objects
- Pick up small items (mugs, apples, plates)
- Put items in receptacles (on counters, in fridge)

SUCCESS: Picking up and placing objects earns reward.""",

                'living_room': """TASK: Explore the living room and interact with objects.
- Navigate around furniture
- Pick up items (remote control, books, pillows)

SUCCESS: Picking up and placing objects earns reward.""",

                'bedroom': """TASK: Explore the bedroom and interact with objects.
- Navigate around furniture
- Pick up items (alarm clock, books, phone)

SUCCESS: Picking up and placing objects earns reward.""",

                'bathroom': """TASK: Explore the bathroom and interact with objects.
- Navigate the space
- Pick up items (towel, soap, toilet paper)

SUCCESS: Picking up and placing objects earns reward."""
            },

            'collect_food': {
                'kitchen': """TASK: FIND AND PICKUP ALL DIFFERENT FOOD ITEMS

CRITICAL: You must find and PICKUP as many DIFFERENT food items as possible. Do NOT pick up the same item twice!

TARGET FOOD ITEMS (pickup ONE of each):
- Apple (red/green fruit)
- Tomato (red, round vegetable)
- Bread (loaf or slices)
- Potato (brown, oval)
- Lettuce (green leafy)
- Egg (white/brown oval)

STRATEGY:
1. SCAN - Turn around 360 degrees to see the whole kitchen. COUNT food items visible.
2. EXPLORE - Navigate to DIFFERENT areas: kitchen island, back counters, near sink, near fridge, side counters
3. PICKUP - When you find a NEW food type you haven't collected yet, PICKUP it
4. TRACK - Keep mental checklist: "Collected: Tomato, Apple. Still need: Bread, Potato, Lettuce, Egg"
5. CONTINUE - After each pickup, actively EXPLORE different areas for remaining items

CRITICAL RULES - READ CAREFULLY:
- Each time you PICKUP a NEW food type = +1.0 reward
- You can only hold ONE item at a time - after PICKUP, you're holding it
- To collect another item, you must first PUT down what you're holding (on any nearby surface)
- DON'T pick up the same food TYPE twice! Track what you've already collected:
  * If you already picked up a Tomato, SKIP all other Tomatoes you see
  * If you already picked up an Apple, SKIP all other Apples you see
  * Only PICKUP food types you haven't collected yet
- The challenge: find DIFFERENT food types scattered across the kitchen

NAVIGATION TIP:
- Food items are scattered in DIFFERENT locations throughout the kitchen
- After collecting one item, actively TURN and MOVE to explore NEW areas
- Check: kitchen island center, back counters, left counters, right counters, near appliances
- If stuck (MOVE_FORWARD failing), TURN to find clear path
- Don't stay in one spot - keep exploring!

SUCCESS: Find and collect the MAXIMUM number of DIFFERENT food types.""",

                'default': """TASK: FIND AND PICKUP ALL DIFFERENT FOOD ITEMS
Navigate around kitchen and pickup ONE of each different food type.
Use DONE after each pickup to record collection and free hands.
Explore different areas to find all food types.

SUCCESS: Maximum DIFFERENT food types collected."""
            },

            'find_tomato': {
                'kitchen': """TASK: FIND AND PICKUP THE TOMATO

CRITICAL: You must find and pick up ONLY the TOMATO. Do NOT pick up any other object!

TOMATO IDENTIFICATION:
- Color: RED (bright red, not orange or brown)
- Shape: Round/spherical
- Size: Small, fits in hand
- Location: Often on counters, tables, near sink, or in bowls

DO NOT PICK UP:
- Vases, bowls, cups, plates (these are NOT tomatoes)
- Apples (red but different shape, has stem on top)
- Any object that is not clearly a red, round tomato

STRATEGY:
1. LOOK AROUND - Turn left/right to scan the kitchen for red objects
2. IDENTIFY - When you see something red, confirm it's round like a tomato
3. NAVIGATE - Move toward the tomato
4. PICKUP - Only use PICKUP when you are close to the TOMATO

IMPORTANT: If you don't see a tomato, keep searching! Do not pick up random objects.""",

                'default': """TASK: FIND AND PICKUP THE TOMATO
Find and pick up ONLY the Tomato (red, round vegetable).
Do NOT pick up other objects like bowls, vases, or cups.

SUCCESS: Pick up the Tomato."""
            },

            'find_apple': {
                'kitchen': """TASK: FIND AND PICKUP THE APPLE

CRITICAL: You must find and pick up ONLY the APPLE. Do NOT pick up any other object!

APPLE IDENTIFICATION:
- Color: RED or GREEN
- Shape: Round with a slight indent at top where stem is
- Size: Small, fits in hand
- Location: Often on counters, tables, in bowls, or near fridge

DO NOT PICK UP:
- Vases, bowls, cups, plates (these are NOT apples)
- Tomatoes (red but no stem indent, perfectly round)
- Any object that is not clearly an apple

STRATEGY:
1. LOOK AROUND - Turn left/right to scan the kitchen
2. IDENTIFY - Look for the distinctive apple shape with stem area
3. NAVIGATE - Move toward the apple
4. PICKUP - Only use PICKUP when you are close to the APPLE

IMPORTANT: If you don't see an apple, keep searching! Do not pick up random objects.""",

                'default': """TASK: FIND AND PICKUP THE APPLE
Find and pick up ONLY the Apple (red/green fruit with stem).
Do NOT pick up other objects like bowls, vases, or tomatoes.

SUCCESS: Pick up the Apple."""
            },

            'rearrange': {
                'kitchen': """TASK: REARRANGE - PUT FOOD IN THE FRIDGE
Your specific goal is to:
1. Find food items (Apple, Tomato, Bread, etc.)
2. Pick them up
3. Navigate to the Fridge
4. Put the food items IN the Fridge

STRATEGY:
1. First locate a food item
2. Pick it up
3. Turn to face the Fridge (large white/silver appliance)
4. Move toward the Fridge
5. Use PUT to place the food in the Fridge
6. Repeat for other food items

SUCCESS: Each food item placed in the Fridge = +1 reward.
The goal is to tidy up by putting food where it belongs.""",

                'default': """TASK: REARRANGE OBJECTS
Pick up objects and place them in appropriate receptacles.

SUCCESS: Placing objects in receptacles earns reward."""
            },

            'navigate_to_fridge': {
                'kitchen': """TASK: NAVIGATE TO THE FRIDGE
Your specific goal is to navigate directly to the Fridge.

TARGET: The Fridge is a large white or silver rectangular appliance, typically the tallest object in the kitchen.

STRATEGY:
1. Look around to locate the Fridge
2. Turn to face the Fridge directly
3. Move forward toward it
4. Stop when you are directly in front of the Fridge
5. Use DONE when you have reached the Fridge

SUCCESS: Reach the Fridge and call DONE. Navigation efficiency matters - fewer steps is better.
Each step has a small time penalty (-0.01).""",

                'default': """TASK: NAVIGATE TO TARGET
Find and navigate to a specific target in the room.

SUCCESS: Reach the target with minimal steps."""
            },

            'tidy_up': {
                'kitchen': """TASK: TIDY UP THE KITCHEN
Your goal is to pick up objects that are out of place and put them in proper locations.

TIDY RULES:
- Food items (Apple, Tomato, Bread) should go IN the Fridge
- Dishes (Plate, Bowl, Mug) should go ON the CounterTop near the sink
- Utensils (Knife, Fork, Spoon) should go ON the CounterTop

STRATEGY:
1. Identify objects that need to be moved
2. Pick up the object
3. Navigate to its proper location
4. Put the object down
5. Repeat until the kitchen is tidy

SUCCESS: Each object placed in its proper location = +1 reward.
Bonus for completing the task efficiently.""",

                'living_room': """TASK: TIDY UP THE LIVING ROOM
- Books should go ON the shelf or coffee table
- Remote controls should go ON the coffee table
- Pillows should go ON the sofa

SUCCESS: Placing objects in proper locations earns reward.""",

                'default': """TASK: TIDY UP
Pick up misplaced objects and put them where they belong.

SUCCESS: Placing objects in proper locations earns reward."""
            }
        }

        # Get scene description
        scene = scene_desc.get(self.scene_type, f"You are in a {self.scene_type}.")

        # Get task prompt
        task_dict = task_prompts.get(self.task_type, task_prompts['explore'])
        task = task_dict.get(self.scene_type, task_dict.get('default', task_dict.get('kitchen', '')))

        return f"""SCENE: {self.scene_type.replace('_', ' ').title()} Environment
{scene}

{task}"""

    def get_detection_prompt(self) -> str:
        """Get the prompt for VLM to extract objects from AI2-THOR frame."""
        return f"""You are an expert indoor scene analyzer for AI2-THOR simulator.

Your task is to detect ALL visible objects in this indoor scene with PIXEL COORDINATES.

The frame resolution is {self.resolution[0]}x{self.resolution[1]} pixels.
- X coordinates: 0 (left edge) to {self.resolution[0]} (right edge)
- Y coordinates: 0 (top edge) to {self.resolution[1]} (bottom edge)
- Screen CENTER is at x={self.resolution[0]//2}, y={self.resolution[1]//2}

For each visible object, detect:
1. **Bounding box**: [x1, y1, x2, y2] in PIXEL coordinates
2. **Center position**: x, y coordinates of object center
3. **Type**: furniture, appliance, food, container, tool, fixture, decor

IMPORTANT:
- Provide EXACT pixel coordinates
- Include common household objects: furniture, appliances, food, containers
- Estimate object size based on distance (closer = larger on screen)

Return ONLY valid JSON:
{{
    "objects": [
        {{
            "id": 1,
            "label": "object type (e.g., Fridge, Mug, Apple, Chair)",
            "category": "category (furniture, appliance, food, container, etc.)",
            "x": integer (center x coordinate in pixels),
            "y": integer (center y coordinate in pixels),
            "width": integer (approximate width in pixels),
            "height": integer (approximate height in pixels),
            "pickupable": boolean (can it be picked up?),
            "confidence": float (0-1)
        }}
    ],
    "total_objects": integer,
    "scene_description": "brief description of the room"
}}"""

    def get_action_prompt_frame_only(self, frame_base64: str, agent_state: AI2THORAgentState) -> List[Dict]:
        """Create prompt for frame-only pipeline."""
        controls_text = "\n".join([f"- Action {k}: {v}" for k, v in self.controls.items()])
        scene_context = self.get_scene_context()
        memory_context = self.get_memory_context()

        memory_section = ""
        if memory_context:
            memory_section = f"\n{memory_context}\n"

        # Add inventory status
        inventory_section = ""
        if agent_state.holding_object:
            inventory_section = f"\n⚠️ INVENTORY: You are HOLDING {agent_state.holding_object} (GROUND TRUTH)\n   → If you see a hovering/floating object in center-bottom of frame, that's what you're holding\n   → You CANNOT pick up more until you PUT this down!\n"
        else:
            inventory_section = "\n✓ INVENTORY: Your hands are EMPTY - you can pick up objects\n"

        prompt = f"""You are navigating an AI2-THOR indoor environment.

{scene_context}
{memory_section}{inventory_section}
AVAILABLE ACTIONS:
{controls_text}

PERCEPTION & NAVIGATION - READ CAREFULLY:
1. INVENTORY is GROUND TRUTH - if it says you're holding something, you ARE. Don't question it.
2. Hovering/floating object in center-bottom of frame = you are holding that object
3. If MOVE_FORWARD keeps FAILING [✗]:
   - You are BLOCKED by obstacle (table/counter/wall in front)
   - Use LOOK_DOWN to see what's blocking you
   - Use TURN_LEFT or TURN_RIGHT to find a clear path
   - DON'T keep retrying MOVE_FORWARD in same direction!
4. If PUT action shows [✗ FAILED] or you're still holding object after PUT:
   - Target receptacle is either TOO FAR or BLOCKED
   - MOVE closer to receptacle OR TURN to face it directly
   - Try PUT from different position/angle
5. Pay attention to what's DIRECTLY IN FRONT and BELOW you

IMPORTANT: You can only hold ONE object at a time! PUT it down before picking up another.

Look at the current frame and decide your next action.

Think step by step:
1. PERCEPTION: What objects do you see? Any obstacles in front or below?
2. INVENTORY: What are you holding? (Trust the inventory above - it's ground truth)
3. STUCK CHECK: Are recent actions failing? What's blocking you?
4. SPATIAL REASONING: If blocked, which direction should you turn?
5. GOAL: What's your current objective?
6. ACTION: What action achieves that goal?

Return ONLY JSON:
{{
    "reasoning": "brief analysis of scene and why you chose this action",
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
                                        agent_state: AI2THORAgentState,
                                        is_ground_truth: bool = False) -> List[Dict]:
        """Create prompt for frame + symbols pipeline."""
        controls_text = "\n".join([f"- Action {k}: {v}" for k, v in self.controls.items()])
        scene_context = self.get_scene_context()
        memory_context = self.get_memory_context()
        source = "Ground Truth (from simulator)" if is_ground_truth else "VLM-Extracted"

        # Format objects - unified Atari-style format
        objects_text = ""
        if 'objects' in symbols:
            for obj in symbols['objects']:
                if is_ground_truth:
                    label = obj.get('label', 'unknown')
                    x, y = obj.get('screen_position', (0, 0))
                    if isinstance(x, (list, tuple)):
                        x, y = x[0], x[1] if len(x) > 1 else 0
                    distance = obj.get('distance', 0)
                    visible = obj.get('visible', True)
                    pickupable = obj.get('pickupable', False)

                    if not visible:
                        continue

                    # Estimate size from distance
                    size = max(30, min(150, int(100 / max(distance, 0.3))))

                    pickup_hint = " [PICKUPABLE]" if pickupable else ""
                    objects_text += f"- Object '{label}': positioned at coordinates x={int(x)}, y={int(y)}, size {size}x{size}, distance={distance:.1f}m{pickup_hint}\n"
                else:
                    label = obj.get('label', 'unknown')
                    x = obj.get('x', 0)
                    y = obj.get('y', 0)
                    width = obj.get('width', 50)
                    height = obj.get('height', 50)
                    pickupable = obj.get('pickupable', False)

                    pickup_hint = " [PICKUPABLE]" if pickupable else ""
                    objects_text += f"- Object '{label}': positioned at coordinates x={x}, y={y}, size {width}x{height}{pickup_hint}\n"

        memory_section = ""
        if memory_context:
            memory_section = f"\n{memory_context}\n"

        # Add inventory status
        inventory_section = ""
        if agent_state.holding_object:
            inventory_section = f"\n⚠️ INVENTORY: You are HOLDING {agent_state.holding_object} (GROUND TRUTH)\n   → If you see a hovering/floating object in center-bottom of frame, that's what you're holding\n   → You CANNOT pick up more until you PUT this down!\n"
        else:
            inventory_section = "\n✓ INVENTORY: Your hands are EMPTY - you can pick up objects\n"

        prompt = f"""You are navigating an AI2-THOR indoor environment.

{scene_context}
{memory_section}{inventory_section}
AVAILABLE ACTIONS:
{controls_text}

DETECTED OBJECTS ({source}):
{objects_text}

Use BOTH the visual frame AND the symbolic coordinates to make your decision.

PERCEPTION & NAVIGATION - READ CAREFULLY:
1. INVENTORY is GROUND TRUTH - if it says you're holding something, you ARE. Don't question it.
2. Hovering/floating object in center-bottom of frame = you are holding that object
3. If MOVE_FORWARD keeps FAILING [✗]:
   - You are BLOCKED by obstacle (table/counter/wall in front)
   - Check symbolic data: is there an object directly ahead (distance < 1m)?
   - Use LOOK_DOWN to see what's blocking you
   - Use TURN_LEFT or TURN_RIGHT to navigate around obstacle
   - DON'T keep retrying MOVE_FORWARD in same direction!
4. If PUT action shows [✗ FAILED] or you're still holding object after PUT:
   - Check symbolic data: where is the target receptacle?
   - Target is either TOO FAR (>1.5m) or not directly visible
   - MOVE closer to receptacle OR TURN to face it directly
   - Try PUT from different position/angle
5. Use symbolic coordinates to understand spatial layout and plan navigation

IMPORTANT: You can only hold ONE object at a time! PUT it down before picking up another.

Think step by step:
1. PERCEPTION: What objects do you see? Check symbolic data for distances and positions
2. INVENTORY: What are you holding? (Trust the inventory - it's ground truth)
3. STUCK CHECK: Are recent actions failing? What's blocking you? Check nearby objects
4. SPATIAL REASONING: Use coordinates to plan path around obstacles
5. GOAL: What's your current objective?
6. ACTION: What action achieves that goal?

Return ONLY JSON:
{{
    "reasoning": "your analysis using both visual and symbolic data",
    "action": integer_action_code
}}"""

        return [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_base64}"}}
            ]
        }]

    def get_action_prompt_symbol_only(self, symbols: Dict, agent_state: AI2THORAgentState) -> List[Dict]:
        """Create prompt for symbol-only pipeline (no visual frame)."""
        controls_text = "\n".join([f"- Action {k}: {v}" for k, v in self.controls.items()])
        scene_context = self.get_scene_context()
        memory_context = self.get_memory_context()

        # Format objects with position hints
        objects_text = ""
        screen_center_x = self.resolution[0] // 2

        for obj in symbols.get('objects', []):
            if not obj.get('visible', True):
                continue

            label = obj.get('label', 'unknown')
            screen_pos = obj.get('screen_position', (0, 0))
            if isinstance(screen_pos, (list, tuple)):
                screen_x = screen_pos[0]
            else:
                screen_x = 0

            distance = obj.get('distance', 0)
            pickupable = obj.get('pickupable', False)

            # Position hint
            if screen_x < screen_center_x - 200:
                pos_hint = "FAR LEFT - turn left"
            elif screen_x < screen_center_x - 50:
                pos_hint = "LEFT - turn left slightly"
            elif screen_x > screen_center_x + 200:
                pos_hint = "FAR RIGHT - turn right"
            elif screen_x > screen_center_x + 50:
                pos_hint = "RIGHT - turn right slightly"
            else:
                pos_hint = "CENTER - move forward"

            pickup_hint = " [CAN PICKUP]" if pickupable else ""
            objects_text += f"- {label}: screen_x={screen_x}, {pos_hint}, distance={distance:.1f}m{pickup_hint}\n"

        memory_section = ""
        if memory_context:
            memory_section = f"\n{memory_context}\n"

        # Add inventory status
        inventory_section = ""
        if agent_state.holding_object:
            inventory_section = f"\n⚠️ INVENTORY: You are HOLDING {agent_state.holding_object} (GROUND TRUTH)\n   → You CANNOT pick up more until you PUT this down!\n"
        else:
            inventory_section = "\n✓ INVENTORY: Your hands are EMPTY - you can pick up objects\n"

        prompt = f"""You are navigating an AI2-THOR indoor environment using ONLY coordinate data (NO visual frame).

{scene_context}
{memory_section}{inventory_section}
AVAILABLE ACTIONS:
{controls_text}

VISIBLE OBJECTS (from simulator):
{objects_text}

COORDINATE SYSTEM:
- Screen width: {self.resolution[0]} pixels
- Screen center: x = {screen_center_x}
- Objects LEFT of center (x < {screen_center_x - 50}): turn left to face
- Objects RIGHT of center (x > {screen_center_x + 50}): turn right to face
- Objects at CENTER: move forward or interact

PERCEPTION & NAVIGATION - READ CAREFULLY:
1. INVENTORY is GROUND TRUTH - if it says you're holding something, you ARE. Trust it.
2. If MOVE_FORWARD keeps FAILING [✗]:
   - You are BLOCKED by obstacle (table/counter/wall)
   - Check coordinates: is there an object directly ahead (distance < 1m, near center)?
   - TURN_LEFT or TURN_RIGHT to navigate around obstacle
   - DON'T keep retrying MOVE_FORWARD in same direction!
3. If PUT action shows [✗ FAILED] or you're still holding object after PUT:
   - Check coordinates: where is the target receptacle?
   - Target is either TOO FAR (>1.5m) or not centered (x not near {screen_center_x})
   - TURN to center target, then MOVE closer, then try PUT again
4. Use distance values to understand spatial layout and avoid obstacles

IMPORTANT: You can only hold ONE object at a time! PUT it down before picking up another.

Think step by step:
1. INVENTORY: What are you holding? (Trust the inventory - it's ground truth)
2. STUCK CHECK: Are recent actions failing? Check coordinates for nearby obstacles
3. SPATIAL REASONING: Use distances and x-positions to plan path
4. GOAL: What's your current objective?
5. ACTION: What action achieves that goal?

Based ONLY on the coordinate data above, choose the optimal action.

Return ONLY JSON:
{{
    "reasoning": "your analysis based on coordinates",
    "action": integer_action_code
}}"""

        return [{
            "role": "user",
            "content": prompt
        }]

    def _extract_prompt_text(self, messages: List[Dict]) -> str:
        """Extract readable text from messages."""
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

    def extract_symbols_from_frame(self, frame: np.ndarray) -> Dict:
        """Use VLM to extract symbolic information from frame."""
        symbols, _ = self.extract_symbols_from_frame_with_response(frame)
        return symbols

    def extract_symbols_from_frame_with_response(self, frame: np.ndarray, max_retries: int = 2) -> Tuple[Dict, str]:
        """Use VLM to extract symbolic information from frame with retry logic."""
        frame_base64 = self.encode_image_to_base64(frame)

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": self.get_detection_prompt()},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_base64}"}}
            ]
        }]

        last_response = None
        for attempt in range(max_retries + 1):
            response = self._make_api_call(messages, max_tokens=2000)
            last_response = response

            if response:
                try:
                    json_match = re.search(r'\{[\s\S]*\}', response)
                    if json_match:
                        parsed = json.loads(json_match.group())
                        # Validate that it has expected structure
                        if 'objects' in parsed:
                            return parsed, response
                        else:
                            self.logger.warning(f"Attempt {attempt + 1}: Parsed JSON missing 'objects' key")
                    else:
                        self.logger.warning(f"Attempt {attempt + 1}: No JSON found in response")
                except json.JSONDecodeError as e:
                    self.logger.warning(f"Attempt {attempt + 1}: JSON decode error: {str(e)}")
                    self.logger.debug(f"Response preview: {response[:200]}...")

            if attempt < max_retries:
                self.logger.info(f"Retrying symbol extraction ({attempt + 1}/{max_retries})...")

        self.logger.error(f"Failed to extract symbols after {max_retries + 1} attempts")
        return {"objects": [], "scene_description": "unknown"}, last_response or ""

    def get_ground_truth_symbols(self) -> Dict:
        """Get ground truth symbols from AI2-THOR."""
        frame, objects, agent_state = self.env.get_frame_and_objects()

        return {
            "objects": [obj.to_dict() for obj in objects],
            "agent_state": agent_state.to_dict(),
            "source": "ai2thor_simulator"
        }

    def get_action(self, frame: np.ndarray, agent_state: AI2THORAgentState, step: int) -> Tuple[int, str, Dict]:
        """Get action based on pipeline type."""
        frame_base64 = self.encode_image_to_base64(frame)
        extracted_symbols = None
        gt_symbols = None
        detection_prompt = None
        detection_response = None

        if self.pipeline == 'frame_only':
            messages = self.get_action_prompt_frame_only(frame_base64, agent_state)

        elif self.pipeline == 'frame_self_symbols':
            detection_prompt = self.get_detection_prompt()
            extracted_symbols, detection_response = self.extract_symbols_from_frame_with_response(frame)
            self.logger.debug(f"Extracted {len(extracted_symbols.get('objects', []))} objects")
            messages = self.get_action_prompt_with_symbols(frame_base64, extracted_symbols, agent_state, is_ground_truth=False)

        elif self.pipeline == 'frame_gt_symbols':
            gt_symbols = self.get_ground_truth_symbols()
            messages = self.get_action_prompt_with_symbols(frame_base64, gt_symbols, agent_state, is_ground_truth=True)

        elif self.pipeline == 'symbol_only':
            gt_symbols = self.get_ground_truth_symbols()
            messages = self.get_action_prompt_symbol_only(gt_symbols, agent_state)

        action_prompt = self._extract_prompt_text(messages)
        response = self._make_api_call(messages, max_tokens=1500)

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
        """Run the main experiment loop."""
        start_step = self.steps_taken
        remaining_frames = self.num_frames - start_step

        if remaining_frames <= 0:
            self.logger.info(f"Experiment already complete ({self.steps_taken}/{self.num_frames} steps)")
            return

        if start_step > 0:
            self.logger.info(f"Resuming {self.pipeline} experiment from step {start_step}...")
        else:
            self.logger.info(f"Starting {self.pipeline} experiment...")

        for step in tqdm(range(start_step, self.num_frames), desc=f"AI2-THOR {self.scene_type}", initial=start_step, total=self.num_frames):
            # Get current frame and state
            frame, objects, agent_state = self.env.get_frame_and_objects()

            # Get action from VLM
            action, reasoning, metadata = self.get_action(frame, agent_state, step)

            # Execute action
            step_reward = 0
            for skip_idx in range(self.frame_skip + 1):
                _, reward, done, _, info = self.env.step(action)
                step_reward += reward

                # Track interactions
                if info.get('action') == 'PickupObject' and info.get('success'):
                    self.objects_picked += 1
                    # Get what object was picked up
                    picked_obj = info.get('objectType', '')
                    if picked_obj and picked_obj in self.target_objects:
                        self.collected_objects.add(picked_obj)
                        self.logger.info(f"✓ Collected target: {picked_obj} ({len(self.collected_objects)}/{len(self.target_objects)})")
                    elif picked_obj:
                        self.logger.info(f"Picked up non-target: {picked_obj}")
                elif info.get('action') == 'PutObject' and info.get('success'):
                    self.objects_placed += 1

                # Collect frame for video
                if not done:
                    current_frame, _, _ = self.env.get_frame_and_objects()
                    self.video_frames.append(current_frame)
                else:
                    self.video_frames.append(frame)

                if done:
                    self.logger.info(f"Episode finished at step {step}")
                    self.env.reset(seed=self.seed)
                    break

            # Update memory BEFORE incrementing step counter (so step number is correct)
            action_success = info.get('success', True) if info else True
            self.update_memory(step, action, reasoning, step_reward, action_success)

            # Check task completion
            if not self.task_completed and self._check_task_completion():
                self.task_completed = True
                self.completion_step = step
                self.logger.info(f"🎉 TASK COMPLETED at step {step}! Collected all {len(self.target_objects)} targets: {self.collected_objects}")

            # Update stats
            self.rewards += step_reward
            self.action_list.append(action)
            self.cum_rewards.append(self.rewards)
            self.steps_taken += 1

            # Save step data
            self.save_step_data(step, frame, objects, agent_state, action, reasoning, metadata)

            # Early termination if task completed
            if self.task_completed:
                self.logger.info(f"Task complete - terminating episode early")
                break

            # Log progress
            if step % 10 == 0:
                self.logger.info(f"Step {step}: action={action} ({list(self.controls.values())[action].split()[0]}), "
                               f"reward={step_reward:.2f}, total={self.rewards:.2f}")

            # Checkpoint
            if (step + 1) % self.checkpoint_interval == 0:
                self.save_checkpoint(f"step_{step + 1}")
                self.save_state()

        self.save_checkpoint("final")
        self.save_state()
        self.logger.info(f"Experiment complete: {self.steps_taken} steps")

    def save_step_data(self, step: int, frame: np.ndarray, objects: List[AI2THORObjectInfo],
                       agent_state: AI2THORAgentState, action: int, reasoning: str, metadata: Dict):
        """Save comprehensive step data."""
        # Save frame
        frame_path = os.path.join(self.frames_dir, f"frame_{step:04d}.jpg")
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(frame_path, frame_bgr)

        # Save response
        response_data = {
            "step": step,
            "action": action,
            "action_name": list(self.controls.values())[action] if action < len(self.controls) else "UNKNOWN",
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
            "agent_state": convert_numpy_types(agent_state.to_dict()),
            "visible_objects": len([o for o in objects if o.visible]),
            "total_objects": len(objects)
        }
        with open(os.path.join(detection_dir, "ground_truth.json"), 'w') as f:
            json.dump(gt_data, f, indent=2)

        # VLM-extracted symbols
        vlm_objects = None
        if metadata.get("extracted_symbols"):
            with open(os.path.join(detection_dir, "vlm_extracted.json"), 'w') as f:
                json.dump(metadata["extracted_symbols"], f, indent=2)
            vlm_objects = metadata["extracted_symbols"].get("objects", [])

        # Annotated frame
        visible_objects = [o for o in objects if o.visible]
        annotated_frame = self.draw_detections_on_frame(frame, visible_objects, vlm_objects)
        annotated_path = os.path.join(detection_dir, "annotated_frame.jpg")
        cv2.imwrite(annotated_path, annotated_frame)

        # Save prompts
        prompt_file = os.path.join(self.prompts_dir, f"prompt_{step:04d}.txt")
        with open(prompt_file, 'w') as f:
            f.write(f"{'='*60}\n")
            f.write(f"STEP {step} - Pipeline: {self.pipeline}\n")
            f.write(f"{'='*60}\n\n")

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
            f.write(metadata.get("raw_response") or "No response")
            f.write("\n\n")

            f.write(f">>> RESULT <<<\n")
            f.write(f"Action: {action} ({list(self.controls.values())[action] if action < len(self.controls) else 'UNKNOWN'})\n")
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
                action_name = list(self.controls.values())[a] if a < len(self.controls) else "UNKNOWN"
                writer.writerow([i, a, action_name, r])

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

        self.logger.info(f"Checkpoint '{name}' saved: {self.steps_taken} steps, {self.rewards:.2f} reward")

    def save_summary(self):
        """Save experiment summary."""
        # Calculate success metrics
        target_count = len(self.target_objects)
        collected_count = len(self.collected_objects)
        success_rate = (collected_count / target_count * 100) if target_count > 0 else 0.0

        summary = {
            "scene_type": self.scene_type,
            "task_type": self.task_type,
            "pipeline": self.pipeline,
            "provider": self.provider,
            "model": self.model_name,
            "total_steps": self.steps_taken,
            "total_reward": self.rewards,
            "objects_picked": self.objects_picked,
            "objects_placed": self.objects_placed,
            "seed": self.seed,
            "resolution": self.resolution,
            "frame_skip": self.frame_skip,
            "timestamp": datetime.now().isoformat(),
            # Task-specific metrics
            "task_completed": self.task_completed,
            "completion_step": self.completion_step,
            "target_objects": list(self.target_objects),
            "collected_objects": list(self.collected_objects),
            "collection_rate": f"{collected_count}/{target_count}",
            "success_rate_percent": round(success_rate, 2)
        }

        with open(os.path.join(self.new_dir, "summary.json"), 'w') as f:
            json.dump(summary, f, indent=2)

        self.logger.info("=" * 60)
        self.logger.info(f"Experiment Complete: {self.scene_type} - {self.task_type} - {self.pipeline}")
        self.logger.info(f"Total Steps: {self.steps_taken}, Total Reward: {self.rewards:.2f}")
        self.logger.info(f"Objects Picked: {self.objects_picked}, Objects Placed: {self.objects_placed}")
        if target_count > 0:
            self.logger.info(f"Task Success: {collected_count}/{target_count} targets collected ({success_rate:.1f}%)")
            self.logger.info(f"Collected: {self.collected_objects}")
            self.logger.info(f"Task Completed: {'YES' if self.task_completed else 'NO'}")
            if self.task_completed:
                self.logger.info(f"Completion Step: {self.completion_step}")
        self.logger.info("=" * 60)

        self.env.close()


def main():
    parser = argparse.ArgumentParser(description="AI2-THOR Symbolic Experiments")
    parser.add_argument("--scene-type", type=str, default="kitchen",
                       choices=["kitchen", "living_room", "bedroom", "bathroom"],
                       help="Scene type")
    parser.add_argument("--task-type", type=str, default="explore",
                       choices=["explore", "collect_food", "find_tomato", "find_apple", "rearrange", "navigate_to_fridge", "tidy_up"],
                       help="Task type: explore, collect_food, find_tomato, find_apple, rearrange, navigate_to_fridge, tidy_up")
    parser.add_argument("--pipeline", type=str, default="frame_only",
                       choices=["frame_only", "frame_self_symbols", "frame_gt_symbols", "symbol_only"],
                       help="Pipeline type")
    parser.add_argument("--provider", type=str, default="bedrock",
                       choices=["bedrock", "openrouter", "anannas"],
                       help="API provider (bedrock, openrouter, or anannas)")
    parser.add_argument("--model", type=str, default="claude-4-sonnet",
                       help="Model name")
    parser.add_argument("--frames", type=int, default=300,
                       help="Number of VLM decisions")
    parser.add_argument("--frame-skip", type=int, default=0,
                       help="Frames to skip between VLM calls")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed")
    parser.add_argument("--output", type=str, default="./ai2thor_experiments/",
                       help="Output directory")
    parser.add_argument("--api-key", type=str, default=None,
                       help="API key (for OpenRouter or Anannas)")
    parser.add_argument("--aws-region", type=str, default="us-east-1",
                       help="AWS region (for Bedrock)")
    parser.add_argument("--resume", action="store_true",
                       help="Resume from last checkpoint")
    parser.add_argument("--new-run", action="store_true",
                       help="Create new run with timestamp")

    args = parser.parse_args()

    if args.resume and args.new_run:
        print("Error: Cannot use both --resume and --new-run.")
        return

    if args.provider == "openrouter" and not args.api_key:
        # Try environment variable first, then file
        args.api_key = os.environ.get('OPENROUTER_API_KEY')
        if not args.api_key:
            try:
                with open("OPENROUTER_API_KEY.txt", "r") as f:
                    args.api_key = f.read().strip()
            except:
                print("Error: OpenRouter API key required. Set OPENROUTER_API_KEY env var or provide --api-key.")
                return

    if args.provider == "anannas" and not args.api_key:
        # Try environment variable
        args.api_key = os.environ.get('ANANNAS_API_KEY')
        if not args.api_key:
            print("Error: Anannas API key required. Set ANANNAS_API_KEY env var or provide --api-key.")
            return

    runner = AI2THORSymbolicRunner(
        scene_type=args.scene_type,
        task_type=args.task_type,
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
