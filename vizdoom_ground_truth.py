"""
VizDoom Ground Truth Extraction Module

This module provides a wrapper around VizDoom for extracting precise object positions
and game state from the Doom engine. It serves as the ground truth generator
for 3D spatial reasoning benchmarks, analogous to OCAtari for Atari games.

Usage:
    extractor = VizDoomGroundTruth('basic')
    frame, objects, game_vars = extractor.get_frame_and_objects()

Requirements:
    pip install vizdoom
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
import os

try:
    import vizdoom as vzd
except ImportError:
    raise ImportError("VizDoom not installed. Run: pip install vizdoom")


@dataclass
class VizDoomObjectInfo:
    """Standardized object information extracted from VizDoom."""
    id: int
    category: str  # 'enemy', 'item', 'projectile', 'player', etc.
    label: str  # Specific label (e.g., 'DoomPlayer', 'Zombieman', 'HealthBonus')
    position: Tuple[float, float, float]  # (x, y, z) world coordinates
    screen_position: Tuple[int, int]  # (x, y) screen coordinates
    distance: float  # Distance from player
    angle: float  # Angle relative to player view
    size: Tuple[int, int]  # (width, height) on screen
    properties: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'id': self.id,
            'category': self.category,
            'label': self.label,
            'position': self.position,
            'screen_position': self.screen_position,
            'distance': self.distance,
            'angle': self.angle,
            'size': self.size,
            'properties': self.properties
        }


@dataclass
class PlayerState:
    """Player state information from VizDoom."""
    position: Tuple[float, float, float]  # (x, y, z)
    angle: float  # View angle in degrees
    health: int
    armor: int
    ammo: Dict[str, int]  # Ammo counts by type
    weapon: int  # Current weapon slot

    def to_dict(self) -> Dict[str, Any]:
        return {
            'position': self.position,
            'angle': self.angle,
            'health': self.health,
            'armor': self.armor,
            'ammo': self.ammo,
            'weapon': self.weapon
        }


class VizDoomGroundTruth:
    """
    VizDoom wrapper for ground truth extraction and spatial reasoning evaluation.

    Provides standardized interface for:
    - Object position and property extraction (enemies, items, projectiles)
    - Player state (position, health, ammo)
    - 3D spatial relationship calculations
    - Screen-space object detection
    """

    # Scenario configurations
    SCENARIOS = {
        'basic': {
            'config': 'basic.cfg',
            'description': 'Navigate to goal (vest) in simple room',
            'complexity': 'low',
            'objects': ['goal'],
            'actions': ['MOVE_FORWARD', 'TURN_LEFT', 'TURN_RIGHT']
        },
        'defend_the_center': {
            'config': 'defend_the_center.cfg',
            'description': 'Shoot enemies approaching from all directions',
            'complexity': 'medium',
            'objects': ['enemies'],
            'actions': ['TURN_LEFT', 'TURN_RIGHT', 'ATTACK']
        },
        'deadly_corridor': {
            'config': 'deadly_corridor.cfg',
            'description': 'Navigate corridor with enemies to reach goal',
            'complexity': 'high',
            'objects': ['enemies', 'goal', 'health'],
            'actions': ['MOVE_FORWARD', 'TURN_LEFT', 'TURN_RIGHT', 'ATTACK', 'MOVE_LEFT', 'MOVE_RIGHT']
        },
        'my_way_home': {
            'config': 'my_way_home.cfg',
            'description': 'Navigate maze to find goal',
            'complexity': 'medium',
            'objects': ['goal'],
            'actions': ['MOVE_FORWARD', 'TURN_LEFT', 'TURN_RIGHT']
        },
        'health_gathering': {
            'config': 'health_gathering.cfg',
            'description': 'Collect health packs while avoiding poison',
            'complexity': 'medium',
            'objects': ['health', 'poison'],
            'actions': ['MOVE_FORWARD', 'TURN_LEFT', 'TURN_RIGHT']
        },
        'predict_position': {
            'config': 'predict_position.cfg',
            'description': 'Predict enemy movement and shoot',
            'complexity': 'high',
            'objects': ['enemies'],
            'actions': ['TURN_LEFT', 'TURN_RIGHT', 'ATTACK']
        }
    }

    # Object category mapping
    OBJECT_CATEGORIES = {
        # Enemies
        'Zombieman': 'enemy',
        'ShotgunGuy': 'enemy',
        'ChaingunGuy': 'enemy',
        'DoomImp': 'enemy',
        'Demon': 'enemy',
        'Spectre': 'enemy',
        'Cacodemon': 'enemy',
        'BaronOfHell': 'enemy',
        'HellKnight': 'enemy',
        'LostSoul': 'enemy',
        'PainElemental': 'enemy',
        'Revenant': 'enemy',
        'Arachnotron': 'enemy',
        'Mancubus': 'enemy',
        'Archvile': 'enemy',
        'Cyberdemon': 'enemy',
        'SpiderMastermind': 'enemy',

        # Items
        'HealthBonus': 'health',
        'Stimpack': 'health',
        'Medikit': 'health',
        'Soulsphere': 'health',
        'ArmorBonus': 'armor',
        'GreenArmor': 'armor',
        'BlueArmor': 'armor',

        # Ammo
        'Clip': 'ammo',
        'Shell': 'ammo',
        'RocketAmmo': 'ammo',
        'Cell': 'ammo',
        'ClipBox': 'ammo',
        'ShellBox': 'ammo',
        'RocketBox': 'ammo',
        'CellPack': 'ammo',

        # Weapons
        'Pistol': 'weapon',
        'Shotgun': 'weapon',
        'SuperShotgun': 'weapon',
        'Chaingun': 'weapon',
        'RocketLauncher': 'weapon',
        'PlasmaRifle': 'weapon',
        'BFG9000': 'weapon',

        # Goals/Keys
        'GreenCard': 'key',
        'BlueCard': 'key',
        'RedCard': 'key',
        'GreenSkull': 'key',
        'BlueSkull': 'key',
        'RedSkull': 'key',

        # Hazards
        'ExplosiveBarrel': 'hazard',

        # Default
        'Unknown': 'unknown'
    }

    def __init__(self, scenario: str = 'basic', render_mode: str = 'rgb_array',
                 resolution: Tuple[int, int] = (640, 480)):
        """
        Initialize VizDoom environment for ground truth extraction.

        Args:
            scenario: Scenario name (see SCENARIOS dict)
            render_mode: 'rgb_array' for frames
            resolution: Screen resolution (width, height)
        """
        self.scenario = scenario
        self.resolution = resolution

        # Initialize VizDoom game
        self.game = vzd.DoomGame()

        # Load scenario config
        if scenario in self.SCENARIOS:
            config_file = self.SCENARIOS[scenario]['config']
            # VizDoom scenarios are in the vizdoom package
            scenarios_path = os.path.join(vzd.scenarios_path, config_file)
            if os.path.exists(scenarios_path):
                self.game.load_config(scenarios_path)
            else:
                # Try default path
                self.game.load_config(config_file)
        else:
            raise ValueError(f"Unknown scenario: {scenario}. Available: {list(self.SCENARIOS.keys())}")

        # Configure for ground truth extraction
        self.game.set_screen_resolution(self._get_screen_resolution(resolution))
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)

        # Enable labels (object detection)
        self.game.set_labels_buffer_enabled(True)
        self.game.set_depth_buffer_enabled(True)
        self.game.set_automap_buffer_enabled(False)

        # Set window visibility
        self.game.set_window_visible(False)

        # Initialize
        self.game.init()

        # Track state
        self.frame_count = 0
        self.object_history = []

    def _get_screen_resolution(self, resolution: Tuple[int, int]) -> vzd.ScreenResolution:
        """Map resolution tuple to VizDoom ScreenResolution enum."""
        res_map = {
            (320, 240): vzd.ScreenResolution.RES_320X240,
            (640, 480): vzd.ScreenResolution.RES_640X480,
            (800, 600): vzd.ScreenResolution.RES_800X600,
            (1024, 768): vzd.ScreenResolution.RES_1024X768,
            (1280, 720): vzd.ScreenResolution.RES_1280X720,
            (1280, 960): vzd.ScreenResolution.RES_1280X960,
            (1920, 1080): vzd.ScreenResolution.RES_1920X1080,
        }
        return res_map.get(resolution, vzd.ScreenResolution.RES_640X480)

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and return initial observation."""
        if seed is not None:
            self.game.set_seed(seed)

        self.game.new_episode()
        self.frame_count = 0
        self.object_history = []

        state = self.game.get_state()
        frame = state.screen_buffer if state else np.zeros((*self.resolution[::-1], 3), dtype=np.uint8)

        return frame, {'episode_started': True}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take environment step and return observation."""
        # Get available actions
        available_actions = self.game.get_available_buttons_size()

        # Create action vector
        action_vector = [0] * available_actions
        if 0 <= action < available_actions:
            action_vector[action] = 1

        # Execute action
        reward = self.game.make_action(action_vector)

        done = self.game.is_episode_finished()
        truncated = False

        self.frame_count += 1

        # Get state
        if not done:
            state = self.game.get_state()
            frame = state.screen_buffer if state else np.zeros((*self.resolution[::-1], 3), dtype=np.uint8)

            # Update object history
            objects = self._extract_objects()
            self.object_history.append({
                'frame': self.frame_count,
                'objects': objects
            })
            if len(self.object_history) > 5:
                self.object_history.pop(0)
        else:
            frame = np.zeros((*self.resolution[::-1], 3), dtype=np.uint8)

        info = {
            'frame_count': self.frame_count,
            'game_variables': self._get_game_variables() if not done else {}
        }

        return frame, reward, done, truncated, info

    def get_frame_and_objects(self) -> Tuple[np.ndarray, List[VizDoomObjectInfo], PlayerState]:
        """
        Get current frame, extracted objects, and player state.

        Returns:
            frame: RGB frame
            objects: List of VizDoomObjectInfo with positions
            player_state: PlayerState with player info
        """
        state = self.game.get_state()

        if state is None:
            return (np.zeros((*self.resolution[::-1], 3), dtype=np.uint8),
                    [],
                    PlayerState((0,0,0), 0, 0, 0, {}, 0))

        frame = state.screen_buffer
        objects = self._extract_objects()
        player_state = self._get_player_state()

        return frame, objects, player_state

    def _extract_objects(self) -> List[VizDoomObjectInfo]:
        """Extract standardized object information from VizDoom labels."""
        objects = []
        state = self.game.get_state()

        if state is None or state.labels is None:
            return objects

        for i, label in enumerate(state.labels):
            # Get category from label name
            category = self.OBJECT_CATEGORIES.get(label.object_name, 'unknown')

            # Calculate screen position (center of bounding box)
            screen_x = label.x
            screen_y = label.y

            # Get world position if available
            world_pos = (
                label.object_position_x if hasattr(label, 'object_position_x') else 0,
                label.object_position_y if hasattr(label, 'object_position_y') else 0,
                label.object_position_z if hasattr(label, 'object_position_z') else 0
            )

            # Calculate distance and angle from player
            player_x = self.game.get_game_variable(vzd.GameVariable.POSITION_X) if hasattr(vzd.GameVariable, 'POSITION_X') else 0
            player_y = self.game.get_game_variable(vzd.GameVariable.POSITION_Y) if hasattr(vzd.GameVariable, 'POSITION_Y') else 0

            distance = np.sqrt((world_pos[0] - player_x)**2 + (world_pos[1] - player_y)**2) if world_pos[0] != 0 else 0

            # Angle calculation
            player_angle = self.game.get_game_variable(vzd.GameVariable.ANGLE) if hasattr(vzd.GameVariable, 'ANGLE') else 0

            objects.append(VizDoomObjectInfo(
                id=i,
                category=category,
                label=label.object_name,
                position=world_pos,
                screen_position=(int(screen_x), int(screen_y)),
                distance=float(distance),
                angle=float(player_angle),
                size=(int(label.width) if hasattr(label, 'width') else 0,
                      int(label.height) if hasattr(label, 'height') else 0),
                properties={
                    'value': label.value if hasattr(label, 'value') else 0,
                    'object_id': label.object_id if hasattr(label, 'object_id') else i
                }
            ))

        return objects

    def _get_player_state(self) -> PlayerState:
        """Get current player state."""
        try:
            position = (
                self.game.get_game_variable(vzd.GameVariable.POSITION_X),
                self.game.get_game_variable(vzd.GameVariable.POSITION_Y),
                self.game.get_game_variable(vzd.GameVariable.POSITION_Z)
            )
        except:
            position = (0, 0, 0)

        try:
            angle = self.game.get_game_variable(vzd.GameVariable.ANGLE)
        except:
            angle = 0

        try:
            health = int(self.game.get_game_variable(vzd.GameVariable.HEALTH))
        except:
            health = 100

        try:
            armor = int(self.game.get_game_variable(vzd.GameVariable.ARMOR))
        except:
            armor = 0

        # Get ammo for different weapon types
        ammo = {}
        try:
            ammo['bullets'] = int(self.game.get_game_variable(vzd.GameVariable.AMMO2))
            ammo['shells'] = int(self.game.get_game_variable(vzd.GameVariable.AMMO3))
            ammo['rockets'] = int(self.game.get_game_variable(vzd.GameVariable.AMMO4))
            ammo['cells'] = int(self.game.get_game_variable(vzd.GameVariable.AMMO5))
        except:
            ammo = {'bullets': 0, 'shells': 0, 'rockets': 0, 'cells': 0}

        try:
            weapon = int(self.game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON))
        except:
            weapon = 0

        return PlayerState(
            position=position,
            angle=angle,
            health=health,
            armor=armor,
            ammo=ammo,
            weapon=weapon
        )

    def _get_game_variables(self) -> Dict[str, float]:
        """Get all available game variables."""
        variables = {}

        # Common game variables
        var_names = [
            'KILLCOUNT', 'ITEMCOUNT', 'SECRETCOUNT', 'HEALTH', 'ARMOR',
            'DEAD', 'ON_GROUND', 'ATTACK_READY', 'ALTATTACK_READY',
            'SELECTED_WEAPON', 'SELECTED_WEAPON_AMMO',
            'AMMO0', 'AMMO1', 'AMMO2', 'AMMO3', 'AMMO4', 'AMMO5',
            'POSITION_X', 'POSITION_Y', 'POSITION_Z', 'ANGLE',
            'VELOCITY_X', 'VELOCITY_Y', 'VELOCITY_Z'
        ]

        for var_name in var_names:
            try:
                var = getattr(vzd.GameVariable, var_name)
                variables[var_name.lower()] = self.game.get_game_variable(var)
            except:
                pass

        return variables

    def get_available_actions(self) -> List[str]:
        """Get list of available action names for this scenario."""
        return self.SCENARIOS.get(self.scenario, {}).get('actions', [])

    def get_action_space_size(self) -> int:
        """Get the number of available actions."""
        return self.game.get_available_buttons_size()

    def get_scenario_info(self) -> Dict[str, Any]:
        """Get information about the current scenario."""
        return self.SCENARIOS.get(self.scenario, {})

    def export_frame_data(self, filename: str):
        """Export current frame data to JSON for analysis."""
        frame, objects, player_state = self.get_frame_and_objects()

        data = {
            'scenario': self.scenario,
            'frame_count': self.frame_count,
            'frame_shape': frame.shape,
            'resolution': self.resolution,
            'objects': [obj.to_dict() for obj in objects],
            'player_state': player_state.to_dict(),
            'game_variables': self._get_game_variables()
        }

        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)

    def close(self):
        """Close the VizDoom environment."""
        self.game.close()


def get_vizdoom_controls(scenario: str) -> Dict[int, str]:
    """Get control mapping for a VizDoom scenario."""
    # Standard control mappings
    controls = {
        'basic': {
            0: 'MOVE_LEFT',
            1: 'MOVE_RIGHT',
            2: 'ATTACK'
        },
        'defend_the_center': {
            0: 'TURN_LEFT',
            1: 'TURN_RIGHT',
            2: 'ATTACK'
        },
        'deadly_corridor': {
            0: 'MOVE_LEFT',
            1: 'MOVE_RIGHT',
            2: 'ATTACK',
            3: 'MOVE_FORWARD',
            4: 'MOVE_BACKWARD',
            5: 'TURN_LEFT',
            6: 'TURN_RIGHT'
        },
        'my_way_home': {
            0: 'MOVE_FORWARD',
            1: 'TURN_LEFT',
            2: 'TURN_RIGHT'
        },
        'health_gathering': {
            0: 'MOVE_FORWARD',
            1: 'TURN_LEFT',
            2: 'TURN_RIGHT'
        },
        'predict_position': {
            0: 'TURN_LEFT',
            1: 'TURN_RIGHT',
            2: 'ATTACK'
        }
    }
    return controls.get(scenario, {0: 'NOOP'})


if __name__ == "__main__":
    # Test the ground truth extractor
    print("Testing VizDoom Ground Truth Extractor...")

    try:
        extractor = VizDoomGroundTruth('basic', resolution=(640, 480))
        print(f"Initialized scenario: basic")
        print(f"Scenario info: {extractor.get_scenario_info()}")
        print(f"Action space size: {extractor.get_action_space_size()}")

        # Reset and get initial state
        frame, info = extractor.reset(seed=42)
        print(f"Initial frame shape: {frame.shape}")

        # Take a few steps
        for i in range(10):
            action = i % extractor.get_action_space_size()
            frame, reward, done, truncated, info = extractor.step(action)

            if done:
                print(f"Episode finished at step {i}")
                break

        # Get current state
        frame, objects, player_state = extractor.get_frame_and_objects()
        print(f"\nFrame shape: {frame.shape}")
        print(f"Objects found: {len(objects)}")
        print(f"Player state: health={player_state.health}, pos={player_state.position}")

        for obj in objects:
            print(f"  {obj.category} ({obj.label}): screen_pos={obj.screen_position}, dist={obj.distance:.1f}")

        # Export data
        extractor.export_frame_data("vizdoom_test_frame.json")
        print("\nExported frame data to vizdoom_test_frame.json")

        extractor.close()
        print("\nTest completed successfully!")

    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure VizDoom is installed: pip install vizdoom")
