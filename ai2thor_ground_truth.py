#!/usr/bin/env python3
"""
AI2-THOR Ground Truth Extraction Module

This module provides a wrapper around AI2-THOR for extracting precise object positions
and agent state from the interactive 3D indoor environment simulator.

AI2-THOR provides:
- Photorealistic indoor scenes (kitchens, living rooms, bedrooms, bathrooms)
- Object detection with 2D/3D bounding boxes
- Agent navigation and object interaction
- Ground truth object metadata

Usage:
    extractor = AI2THORGroundTruth('kitchen')
    frame, objects, agent_state = extractor.get_frame_and_objects()

Requirements:
    pip install ai2thor
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json

# Try to import AI2-THOR
AI2THOR_AVAILABLE = False
try:
    from ai2thor.controller import Controller
    AI2THOR_AVAILABLE = True
except ImportError:
    pass


@dataclass
class AI2THORObjectInfo:
    """Standardized object information extracted from AI2-THOR."""
    object_id: str
    category: str  # General category (furniture, appliance, food, etc.)
    label: str  # Specific object type (e.g., 'Mug', 'Apple', 'Chair')
    position: Tuple[float, float, float]  # (x, y, z) world coordinates
    screen_position: Tuple[int, int]  # (x, y) screen center coordinates
    bounding_box: Optional[Tuple[int, int, int, int]]  # [x1, y1, x2, y2] screen bbox
    distance: float  # Distance from agent
    visible: bool  # Is object currently visible
    interactable: bool  # Can agent interact with this object
    pickupable: bool  # Can agent pick up this object
    receptacle: bool  # Can this object contain other objects
    properties: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'object_id': self.object_id,
            'category': self.category,
            'label': self.label,
            'position': self.position,
            'screen_position': self.screen_position,
            'bounding_box': self.bounding_box,
            'distance': self.distance,
            'visible': self.visible,
            'interactable': self.interactable,
            'pickupable': self.pickupable,
            'receptacle': self.receptacle,
            'properties': self.properties
        }


@dataclass
class AI2THORAgentState:
    """Agent state information from AI2-THOR."""
    position: Tuple[float, float, float]  # (x, y, z)
    rotation: Tuple[float, float, float]  # (x, y, z) euler angles
    camera_horizon: float  # Camera tilt angle
    standing: bool  # Is agent standing (vs crouching)
    holding_object: Optional[str]  # Object ID if holding something

    def to_dict(self) -> Dict[str, Any]:
        return {
            'position': self.position,
            'rotation': self.rotation,
            'camera_horizon': self.camera_horizon,
            'standing': self.standing,
            'holding_object': self.holding_object
        }


class AI2THORGroundTruth:
    """
    AI2-THOR wrapper for ground truth extraction and spatial reasoning evaluation.

    Provides standardized interface for:
    - Object detection with positions and bounding boxes
    - Agent state (position, rotation, held objects)
    - Scene understanding
    - Navigation and interaction
    """

    # Scene types and their floor plans
    SCENE_TYPES = {
        'kitchen': {
            'scenes': [f'FloorPlan{i}' for i in range(1, 31)],
            'description': 'Kitchen environments with appliances and food items',
            'typical_objects': ['Fridge', 'Microwave', 'Toaster', 'Apple', 'Mug', 'Plate']
        },
        'living_room': {
            'scenes': [f'FloorPlan{i}' for i in range(201, 231)],
            'description': 'Living rooms with furniture and electronics',
            'typical_objects': ['Sofa', 'Television', 'RemoteControl', 'Pillow', 'Book']
        },
        'bedroom': {
            'scenes': [f'FloorPlan{i}' for i in range(301, 331)],
            'description': 'Bedrooms with beds, dressers, and personal items',
            'typical_objects': ['Bed', 'Pillow', 'Lamp', 'AlarmClock', 'Book']
        },
        'bathroom': {
            'scenes': [f'FloorPlan{i}' for i in range(401, 431)],
            'description': 'Bathrooms with fixtures and toiletries',
            'typical_objects': ['Toilet', 'Sink', 'Towel', 'SoapBottle', 'Mirror']
        }
    }

    # Object category mapping
    OBJECT_CATEGORIES = {
        # Furniture
        'Chair': 'furniture', 'Sofa': 'furniture', 'Bed': 'furniture',
        'Dresser': 'furniture', 'Desk': 'furniture', 'DiningTable': 'furniture',
        'CoffeeTable': 'furniture', 'SideTable': 'furniture', 'ArmChair': 'furniture',
        'Ottoman': 'furniture', 'Shelf': 'furniture', 'TVStand': 'furniture',

        # Appliances
        'Fridge': 'appliance', 'Microwave': 'appliance', 'Toaster': 'appliance',
        'CoffeeMachine': 'appliance', 'StoveBurner': 'appliance', 'Oven': 'appliance',
        'DishWasher': 'appliance', 'Television': 'appliance', 'Laptop': 'appliance',

        # Food
        'Apple': 'food', 'Bread': 'food', 'Egg': 'food', 'Lettuce': 'food',
        'Potato': 'food', 'Tomato': 'food', 'Orange': 'food', 'Banana': 'food',

        # Containers
        'Mug': 'container', 'Cup': 'container', 'Bowl': 'container',
        'Plate': 'container', 'Pot': 'container', 'Pan': 'container',
        'Box': 'container', 'Bottle': 'container',

        # Tools/Items
        'Knife': 'tool', 'Fork': 'tool', 'Spoon': 'tool', 'SpatulaTool': 'tool',
        'RemoteControl': 'item', 'CellPhone': 'item', 'KeyChain': 'item',
        'Book': 'item', 'Pen': 'item', 'Pencil': 'item',

        # Bathroom
        'Toilet': 'fixture', 'Sink': 'fixture', 'Bathtub': 'fixture',
        'ShowerHead': 'fixture', 'Towel': 'item', 'SoapBottle': 'item',
        'ToiletPaper': 'item', 'Cloth': 'item',

        # Lighting
        'FloorLamp': 'lighting', 'DeskLamp': 'lighting', 'Lamp': 'lighting',

        # Decor
        'Pillow': 'decor', 'Painting': 'decor', 'Statue': 'decor',
        'Vase': 'decor', 'HousePlant': 'decor',
    }

    def __init__(
        self,
        scene_type: str = 'kitchen',
        scene_name: str = None,
        resolution: Tuple[int, int] = (1280, 720),
        render_depth: bool = True,
        render_instance_segmentation: bool = True
    ):
        """
        Initialize AI2-THOR environment for ground truth extraction.

        Args:
            scene_type: Type of scene ('kitchen', 'living_room', 'bedroom', 'bathroom')
            scene_name: Specific scene name (e.g., 'FloorPlan1'), or None for random
            resolution: Screen resolution (width, height)
            render_depth: Enable depth rendering
            render_instance_segmentation: Enable instance segmentation
        """
        self.scene_type = scene_type
        self.resolution = resolution
        self.render_depth = render_depth
        self.render_instance_segmentation = render_instance_segmentation

        # Target objects for pickup filtering (if set, only these can be picked up)
        self.pickup_targets = None  # Set to e.g. {'Tomato', 'Apple'} to filter

        # Already collected object types (prevent re-collecting same type)
        self.collected_types = None  # Set to e.g. {'Tomato'} to prevent picking up more Tomatoes

        # Target receptacle for put actions (if set, prioritizes this receptacle type)
        self.target_receptacle = None  # Set to e.g. 'Fridge' to prioritize fridge

        # Select scene
        if scene_name:
            self.scene_name = scene_name
        elif scene_type in self.SCENE_TYPES:
            self.scene_name = self.SCENE_TYPES[scene_type]['scenes'][0]
        else:
            raise ValueError(f"Unknown scene type: {scene_type}. Available: {list(self.SCENE_TYPES.keys())}")

        # Initialize controller
        if AI2THOR_AVAILABLE:
            import os
            display_available = os.environ.get('DISPLAY') is not None

            init_success = False

            # Try display mode first if DISPLAY is available (gives proper frames)
            if display_available and not init_success:
                try:
                    self.controller = Controller(
                        scene=self.scene_name,
                        width=resolution[0],
                        height=resolution[1],
                        renderDepthImage=render_depth,
                        renderInstanceSegmentation=render_instance_segmentation,
                        gridSize=0.25,
                        rotateStepDegrees=90,
                        visibilityDistance=1.5,
                        fieldOfView=90
                    )
                    # Verify we can get frames
                    test_event = self.controller.step(action='Pass')
                    if test_event.frame is not None:
                        self.ai2thor_available = True
                        init_success = True
                        print(f"AI2-THOR initialized (display): {self.scene_name}")
                    else:
                        print("Display mode init succeeded but no frames - trying headless")
                        self.controller.stop()
                except Exception as e:
                    print(f"Display init failed: {e}")

            # Try headless CloudRendering if display mode failed
            if not init_success:
                try:
                    self.controller = Controller(
                        scene=self.scene_name,
                        width=resolution[0],
                        height=resolution[1],
                        renderDepthImage=render_depth,
                        renderInstanceSegmentation=render_instance_segmentation,
                        gridSize=0.25,
                        rotateStepDegrees=90,
                        visibilityDistance=1.5,
                        fieldOfView=90,
                        headless=True,
                        platform="CloudRendering"
                    )
                    test_event = self.controller.step(action='Pass')
                    if test_event.frame is not None:
                        self.ai2thor_available = True
                        init_success = True
                        print(f"AI2-THOR initialized (headless): {self.scene_name}")
                    else:
                        print("Headless mode gave no frames")
                        self.controller.stop()
                except Exception as e:
                    print(f"Headless init failed: {e}")

            if not init_success:
                print("Failed to initialize AI2-THOR with real rendering.")
                print("Falling back to mock environment.")
                self.ai2thor_available = False
                self.controller = None
        else:
            print("AI2-THOR not installed. Using mock environment.")
            print("Install with: pip install ai2thor")
            self.ai2thor_available = False
            self.controller = None

        # Mock state for testing
        self._mock_agent_position = [0.0, 0.9, 0.0]
        self._mock_agent_rotation = [0.0, 0.0, 0.0]
        self._mock_objects = self._generate_mock_objects()

        # Stats
        self.frame_count = 0
        self.episode_count = 0

    def _generate_mock_objects(self) -> List[Dict]:
        """Generate mock objects for testing without AI2-THOR.
        Objects are placed in front of the agent (positive z) at various x positions.
        """
        mock_objects = [
            # Large appliance - center-right, far
            {'objectId': 'Fridge|1', 'objectType': 'Fridge', 'position': {'x': 1.5, 'y': 0.9, 'z': 3.0},
             'visible': True, 'distance': 3.4, 'pickupable': False, 'receptacle': True},
            # Small object - center-left, close
            {'objectId': 'Mug|1', 'objectType': 'Mug', 'position': {'x': -0.3, 'y': 0.9, 'z': 1.5},
             'visible': True, 'distance': 1.5, 'pickupable': True, 'receptacle': True},
            # Small object - center, medium distance
            {'objectId': 'Apple|1', 'objectType': 'Apple', 'position': {'x': 0.2, 'y': 0.9, 'z': 2.0},
             'visible': True, 'distance': 2.0, 'pickupable': True, 'receptacle': False},
            # Furniture - far left
            {'objectId': 'Chair|1', 'objectType': 'Chair', 'position': {'x': -1.5, 'y': 0.5, 'z': 2.5},
             'visible': True, 'distance': 2.9, 'pickupable': False, 'receptacle': False},
            # Appliance - right, close
            {'objectId': 'Microwave|1', 'objectType': 'Microwave', 'position': {'x': 0.8, 'y': 1.0, 'z': 1.8},
             'visible': True, 'distance': 2.0, 'pickupable': False, 'receptacle': True},
            # Small object - center
            {'objectId': 'Plate|1', 'objectType': 'Plate', 'position': {'x': 0.0, 'y': 0.9, 'z': 1.2},
             'visible': True, 'distance': 1.2, 'pickupable': True, 'receptacle': True},
            # Table - center, medium
            {'objectId': 'DiningTable|1', 'objectType': 'DiningTable', 'position': {'x': 0.0, 'y': 0.4, 'z': 2.0},
             'visible': True, 'distance': 2.0, 'pickupable': False, 'receptacle': True},
            # Counter - far, spans view
            {'objectId': 'CounterTop|1', 'objectType': 'CounterTop', 'position': {'x': 0.0, 'y': 0.9, 'z': 4.0},
             'visible': True, 'distance': 4.0, 'pickupable': False, 'receptacle': True},
        ]
        return mock_objects

    def reset(self, seed: Optional[int] = None, scene_name: str = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and return initial observation."""
        self.frame_count = 0
        self.episode_count += 1

        if seed is not None:
            np.random.seed(seed)

        if self.ai2thor_available and self.controller:
            if scene_name:
                event = self.controller.reset(scene=scene_name)
            else:
                event = self.controller.reset()

            # Randomize agent position (optional)
            positions_event = self.controller.step(action='GetReachablePositions')
            if positions_event.metadata.get('actionReturn'):
                positions = positions_event.metadata['actionReturn']
                if positions:
                    pos = positions[np.random.randint(len(positions))]
                    event = self.controller.step(
                        action='Teleport',
                        position=pos,
                        rotation=dict(x=0, y=np.random.randint(0, 360), z=0)
                    )

            # Get frame from the latest event
            frame = event.frame if event and event.frame is not None else self.controller.last_event.frame

            # If still None, do a Pass action to get a valid frame
            if frame is None:
                event = self.controller.step(action='Pass')
                frame = event.frame
        else:
            # Mock reset - start facing forward (0 degrees) to see objects
            self._mock_agent_position = [0.0, 0.9, 0.0]
            self._mock_agent_rotation = [0.0, 0.0, 0.0]  # Face forward to see objects
            self._mock_objects = self._generate_mock_objects()  # Regenerate objects
            frame = self._generate_mock_frame()

        info = {
            'scene': self.scene_name,
            'episode': self.episode_count
        }

        return frame, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Take environment step.

        Actions:
            0: MoveAhead
            1: RotateLeft
            2: RotateRight
            3: LookUp
            4: LookDown
            5: PickupObject (nearest)
            6: PutObject (if holding)
            7: Done/Stop
        """
        self.frame_count += 1

        action_mapping = {
            0: 'MoveAhead',
            1: 'RotateLeft',
            2: 'RotateRight',
            3: 'LookUp',
            4: 'LookDown',
            5: 'PickupObject',
            6: 'PutObject',
            7: 'Done'
        }

        action_name = action_mapping.get(action, 'Pass')
        target_object_type = None  # Track object type for pickup/put actions

        actual_action = action_name  # Track what action was actually performed

        if self.ai2thor_available and self.controller:
            if action_name == 'PickupObject':
                # Find nearest pickupable visible object
                visible_objects = [o for o in self.controller.last_event.metadata['objects']
                                   if o['visible'] and o['pickupable']]

                # Filter by target objects if specified
                if self.pickup_targets and visible_objects:
                    target_objects = [o for o in visible_objects
                                      if o['objectType'] in self.pickup_targets]
                    if target_objects:
                        visible_objects = target_objects
                    else:
                        # No target objects visible - don't pick up anything
                        visible_objects = []

                # Filter out already collected types (prevent duplicate type collection)
                if self.collected_types and visible_objects:
                    uncollected_objects = [o for o in visible_objects
                                           if o['objectType'] not in self.collected_types]
                    if uncollected_objects:
                        visible_objects = uncollected_objects
                    else:
                        # All visible objects are types already collected
                        print(f"⚠️  PICKUP skipped: All visible items already collected ({self.collected_types})")
                        visible_objects = []

                if visible_objects:
                    nearest = min(visible_objects, key=lambda o: o['distance'])
                    target_object_type = nearest['objectType']  # Save object type
                    event = self.controller.step(
                        action='PickupObject',
                        objectId=nearest['objectId']
                    )
                else:
                    # No valid objects to pick up - do Pass instead
                    actual_action = 'Pass'
                    event = self.controller.step(action='Pass')
            elif action_name == 'PutObject':
                # Get the object currently being held (before putting it down)
                inventory = self.controller.last_event.metadata.get('inventoryObjects', [])
                if inventory:
                    # Get the held object's type from the inventory
                    held_obj_id = inventory[0]['objectId'] if inventory[0] else None
                    if held_obj_id:
                        for obj in self.controller.last_event.metadata['objects']:
                            if obj['objectId'] == held_obj_id:
                                target_object_type = obj['objectType']
                                break

                # Find visible receptacles
                visible_receptacles = [o for o in self.controller.last_event.metadata['objects']
                                       if o['visible'] and o['receptacle']]

                # If target receptacle is specified, ONLY put in that receptacle
                if self.target_receptacle:
                    target_receptacles = [o for o in visible_receptacles
                                          if o['objectType'] == self.target_receptacle]
                    if target_receptacles:
                        # Target receptacle found - use it
                        nearest = min(target_receptacles, key=lambda o: o['distance'])
                        event = self.controller.step(
                            action='PutObject',
                            objectId=nearest['objectId']
                        )
                    else:
                        # Target receptacle not visible - fail with Pass
                        # Check if target exists in scene at all
                        all_target_receptacles = [o for o in self.controller.last_event.metadata['objects']
                                                  if o['receptacle'] and o['objectType'] == self.target_receptacle]
                        if all_target_receptacles:
                            nearest_target = min(all_target_receptacles, key=lambda o: o['distance'])
                            print(f"⚠️  PUT failed: {self.target_receptacle} not visible (distance: {nearest_target['distance']:.2f}m, needs <1.5m)")
                        else:
                            print(f"⚠️  PUT failed: {self.target_receptacle} not found in scene")
                        actual_action = 'Pass'
                        event = self.controller.step(action='Pass')
                else:
                    # No target specified - use any nearest receptacle
                    if visible_receptacles:
                        nearest = min(visible_receptacles, key=lambda o: o['distance'])
                        event = self.controller.step(
                            action='PutObject',
                            objectId=nearest['objectId']
                        )
                    else:
                        # No receptacles visible at all
                        print("⚠️  PUT failed: No receptacles visible")
                        actual_action = 'Pass'
                        event = self.controller.step(action='Pass')
            else:
                event = self.controller.step(action=action_name)

            frame = event.frame
            success = event.metadata['lastActionSuccess']
            done = action_name == 'Done'

            # Calculate reward based on ACTUAL action performed
            reward = -0.01  # Time penalty
            if success and actual_action in ['PickupObject', 'PutObject']:
                reward += 1.0

        else:
            # Mock step
            if action == 0:  # MoveAhead
                rad = np.radians(self._mock_agent_rotation[1])
                self._mock_agent_position[0] += 0.25 * np.sin(rad)
                self._mock_agent_position[2] += 0.25 * np.cos(rad)
            elif action == 1:  # RotateLeft
                self._mock_agent_rotation[1] = (self._mock_agent_rotation[1] - 30) % 360
            elif action == 2:  # RotateRight
                self._mock_agent_rotation[1] = (self._mock_agent_rotation[1] + 30) % 360

            frame = self._generate_mock_frame()
            success = True
            done = action == 7
            reward = -0.01

        info = {
            'action': actual_action,  # Report actual action performed
            'success': success,
            'frame_count': self.frame_count,
            'objectType': target_object_type  # Include object type for pickup/put actions
        }

        return frame, reward, done, False, info

    def _generate_mock_frame(self) -> np.ndarray:
        """Generate a mock RGB frame for testing."""
        frame = np.zeros((self.resolution[1], self.resolution[0], 3), dtype=np.uint8)

        # Background (wall color)
        frame[:, :] = [220, 210, 200]

        # Floor region (bottom third)
        floor_start = int(self.resolution[1] * 0.65)
        frame[floor_start:, :] = [150, 130, 110]

        # Ceiling hint (top portion)
        ceiling_end = int(self.resolution[1] * 0.15)
        frame[:ceiling_end, :] = [240, 235, 230]

        # Add mock objects based on relative positions
        for obj in self._mock_objects:
            pos = obj['position']
            # Simple projection based on agent view
            rel_x = pos['x'] - self._mock_agent_position[0]
            rel_z = pos['z'] - self._mock_agent_position[2]

            # Rotate by agent heading
            rad = np.radians(-self._mock_agent_rotation[1])
            view_x = rel_x * np.cos(rad) - rel_z * np.sin(rad)
            view_z = rel_x * np.sin(rad) + rel_z * np.cos(rad)

            # Only show objects in front
            if view_z > 0.1:
                # Project to screen
                screen_x = int(self.resolution[0] / 2 + view_x / view_z * 400)
                screen_y = int(self.resolution[1] / 2 + (0.5 - pos['y']) / view_z * 300)

                # Size based on distance
                size = max(20, min(150, int(100 / view_z)))

                # Color based on category (RGB format)
                obj_type = obj['objectType']
                if obj_type in ['Fridge']:
                    color = [200, 200, 210]  # Light metallic gray
                elif obj_type in ['Microwave']:
                    color = [60, 60, 60]  # Dark gray/black
                elif obj_type in ['Apple', 'Tomato']:
                    color = [200, 50, 50]  # Red
                elif obj_type in ['Mug', 'Cup', 'Plate']:
                    color = [240, 240, 250]  # White ceramic
                elif obj_type in ['Chair']:
                    color = [139, 90, 43]  # Brown wood
                elif obj_type in ['DiningTable', 'CounterTop']:
                    color = [160, 120, 80]  # Light brown wood
                else:
                    color = [150, 150, 150]  # Gray default

                # Draw filled rectangle with border
                x1 = max(0, screen_x - size // 2)
                x2 = min(self.resolution[0], screen_x + size // 2)
                y1 = max(0, screen_y - size // 2)
                y2 = min(self.resolution[1], screen_y + size // 2)

                if x1 < x2 and y1 < y2:
                    # Fill
                    frame[y1:y2, x1:x2] = color
                    # Border (darker)
                    border_color = [max(0, c - 40) for c in color]
                    if y2 - y1 > 4 and x2 - x1 > 4:
                        frame[y1:y1+2, x1:x2] = border_color  # Top
                        frame[y2-2:y2, x1:x2] = border_color  # Bottom
                        frame[y1:y2, x1:x1+2] = border_color  # Left
                        frame[y1:y2, x2-2:x2] = border_color  # Right

        # Add some noise for realism
        noise = np.random.randint(-5, 5, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return frame

    def get_frame_and_objects(self) -> Tuple[np.ndarray, List[AI2THORObjectInfo], AI2THORAgentState]:
        """
        Get current frame, extracted objects, and agent state.

        Returns:
            frame: RGB frame
            objects: List of AI2THORObjectInfo with positions
            agent_state: AI2THORAgentState with agent info
        """
        if self.ai2thor_available and self.controller:
            event = self.controller.last_event
            frame = event.frame
            objects = self._extract_objects(event)
            agent_state = self._get_agent_state(event)
        else:
            frame = self._generate_mock_frame()
            objects = self._extract_mock_objects()
            agent_state = self._get_mock_agent_state()

        return frame, objects, agent_state

    def _extract_objects(self, event) -> List[AI2THORObjectInfo]:
        """Extract object information from AI2-THOR event."""
        objects = []

        for obj in event.metadata['objects']:
            # Get category
            obj_type = obj['objectType']
            category = self.OBJECT_CATEGORIES.get(obj_type, 'unknown')

            # Get position
            pos = obj['position']
            position = (pos['x'], pos['y'], pos['z'])

            # Get screen position from instance segmentation if available
            screen_pos = (0, 0)
            bbox = None

            if 'objectId' in obj and hasattr(event, 'instance_detections2D'):
                detections = event.instance_detections2D
                if obj['objectId'] in detections:
                    det = detections[obj['objectId']]
                    bbox = (det[0], det[1], det[2], det[3])
                    screen_pos = ((det[0] + det[2]) // 2, (det[1] + det[3]) // 2)

            objects.append(AI2THORObjectInfo(
                object_id=obj['objectId'],
                category=category,
                label=obj_type,
                position=position,
                screen_position=screen_pos,
                bounding_box=bbox,
                distance=obj.get('distance', 0.0),
                visible=obj.get('visible', False),
                interactable=obj.get('isInteractable', False),
                pickupable=obj.get('pickupable', False),
                receptacle=obj.get('receptacle', False),
                properties={
                    'isOpen': obj.get('isOpen', None),
                    'isToggled': obj.get('isToggled', None),
                    'temperature': obj.get('temperature', None),
                    'isFilledWithLiquid': obj.get('isFilledWithLiquid', None)
                }
            ))

        return objects

    def _extract_mock_objects(self) -> List[AI2THORObjectInfo]:
        """Extract mock objects with screen projections."""
        objects = []

        for i, obj in enumerate(self._mock_objects):
            pos = obj['position']

            # Calculate relative position
            rel_x = pos['x'] - self._mock_agent_position[0]
            rel_z = pos['z'] - self._mock_agent_position[2]

            # Distance
            distance = np.sqrt(rel_x**2 + rel_z**2)

            # Rotate by agent heading
            rad = np.radians(-self._mock_agent_rotation[1])
            view_x = rel_x * np.cos(rad) - rel_z * np.sin(rad)
            view_z = rel_x * np.sin(rad) + rel_z * np.cos(rad)

            # Check visibility (in front of agent, within FOV)
            visible = view_z > 0.1 and abs(np.degrees(np.arctan2(view_x, view_z))) < 45

            # Screen position
            if visible and view_z > 0.1:
                screen_x = int(self.resolution[0] / 2 + view_x / view_z * 400)
                screen_y = int(self.resolution[1] / 2 + (0.5 - pos['y']) / view_z * 300)

                size = max(20, min(150, int(100 / view_z)))
                bbox = (
                    max(0, screen_x - size // 2),
                    max(0, screen_y - size // 2),
                    min(self.resolution[0], screen_x + size // 2),
                    min(self.resolution[1], screen_y + size // 2)
                )
            else:
                screen_x, screen_y = 0, 0
                bbox = None

            obj_type = obj['objectType']
            category = self.OBJECT_CATEGORIES.get(obj_type, 'unknown')

            objects.append(AI2THORObjectInfo(
                object_id=obj['objectId'],
                category=category,
                label=obj_type,
                position=(pos['x'], pos['y'], pos['z']),
                screen_position=(screen_x, screen_y),
                bounding_box=bbox,
                distance=float(distance),
                visible=visible,
                interactable=True,
                pickupable=obj.get('pickupable', False),
                receptacle=obj.get('receptacle', False),
                properties={}
            ))

        return objects

    def _get_agent_state(self, event) -> AI2THORAgentState:
        """Extract agent state from AI2-THOR event."""
        agent = event.metadata['agent']

        pos = agent['position']
        rot = agent['rotation']

        return AI2THORAgentState(
            position=(pos['x'], pos['y'], pos['z']),
            rotation=(rot['x'], rot['y'], rot['z']),
            camera_horizon=agent.get('cameraHorizon', 0.0),
            standing=agent.get('isStanding', True),
            holding_object=event.metadata.get('inventoryObjects', [None])[0] if event.metadata.get('inventoryObjects') else None
        )

    def _get_mock_agent_state(self) -> AI2THORAgentState:
        """Get mock agent state."""
        return AI2THORAgentState(
            position=tuple(self._mock_agent_position),
            rotation=tuple(self._mock_agent_rotation),
            camera_horizon=0.0,
            standing=True,
            holding_object=None
        )

    def get_visible_objects(self) -> List[AI2THORObjectInfo]:
        """Get only visible objects."""
        _, objects, _ = self.get_frame_and_objects()
        return [obj for obj in objects if obj.visible]

    def get_interactable_objects(self) -> List[AI2THORObjectInfo]:
        """Get objects that can be interacted with."""
        _, objects, _ = self.get_frame_and_objects()
        return [obj for obj in objects if obj.visible and obj.interactable]

    def get_available_actions(self) -> List[str]:
        """Get list of available action names."""
        return ['MoveAhead', 'RotateLeft', 'RotateRight', 'LookUp', 'LookDown',
                'PickupObject', 'PutObject', 'Done']

    def get_action_space_size(self) -> int:
        """Get the number of available actions."""
        return 8

    def get_scene_info(self) -> Dict[str, Any]:
        """Get information about the current scene."""
        return {
            'scene_name': self.scene_name,
            'scene_type': self.scene_type,
            'resolution': self.resolution,
            **self.SCENE_TYPES.get(self.scene_type, {})
        }

    def export_frame_data(self, filename: str):
        """Export current frame data to JSON for analysis."""
        frame, objects, agent_state = self.get_frame_and_objects()

        data = {
            'scene': self.scene_name,
            'scene_type': self.scene_type,
            'frame_count': self.frame_count,
            'frame_shape': list(frame.shape),
            'resolution': self.resolution,
            'objects': [obj.to_dict() for obj in objects],
            'visible_objects': len([o for o in objects if o.visible]),
            'agent_state': agent_state.to_dict()
        }

        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)

    def close(self):
        """Close the AI2-THOR environment."""
        if self.ai2thor_available and self.controller:
            self.controller.stop()


def get_ai2thor_controls(scene_type: str = 'kitchen') -> Dict[int, str]:
    """Get control mapping for AI2-THOR."""
    controls = {
        0: 'MOVE_FORWARD (move 0.25m ahead)',
        1: 'TURN_LEFT (rotate 90 degrees left)',
        2: 'TURN_RIGHT (rotate 90 degrees right)',
        3: 'LOOK_UP (tilt camera up)',
        4: 'LOOK_DOWN (tilt camera down)',
        5: 'PICKUP (grab nearest object)',
        6: 'PUT (place held object)',
        7: 'DONE (end episode)'
    }
    return controls


if __name__ == "__main__":
    # Test the ground truth extractor
    print("Testing AI2-THOR Ground Truth Extractor...")
    print(f"AI2-THOR available: {AI2THOR_AVAILABLE}")

    try:
        extractor = AI2THORGroundTruth('kitchen', resolution=(1280, 720))
        print(f"Initialized scene: {extractor.scene_name}")
        print(f"Scene info: {extractor.get_scene_info()}")
        print(f"Action space size: {extractor.get_action_space_size()}")

        # Reset and get initial state
        frame, info = extractor.reset(seed=42)
        print(f"Initial frame shape: {frame.shape}")

        # Take a few steps
        for i in range(5):
            action = i % extractor.get_action_space_size()
            frame, reward, done, truncated, info = extractor.step(action)
            print(f"Step {i}: action={info['action']}, success={info['success']}")

            if done:
                print(f"Episode finished at step {i}")
                break

        # Get current state
        frame, objects, agent_state = extractor.get_frame_and_objects()
        print(f"\nFrame shape: {frame.shape}")
        print(f"Total objects: {len(objects)}")
        print(f"Visible objects: {len([o for o in objects if o.visible])}")
        print(f"Agent position: {agent_state.position}")
        print(f"Agent rotation: {agent_state.rotation}")

        print("\nVisible objects:")
        for obj in objects:
            if obj.visible:
                print(f"  {obj.label} ({obj.category}): pos={obj.screen_position}, dist={obj.distance:.1f}m")

        # Export data
        extractor.export_frame_data("ai2thor_test_frame.json")
        print("\nExported frame data to ai2thor_test_frame.json")

        extractor.close()
        print("\nTest completed successfully!")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
