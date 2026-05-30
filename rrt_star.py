import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree

class Node:
    def __init__(self, position):
        self.position = np.array(position)
        self.parent = None
        self.cost = 0.0
        self.children = set()  # Track children for efficient rewiring

class RRTStar:
    def __init__(self):
        self.nodes = []
        self.bounds = np.array([[0, 50], [0, 50], [0, 10]])
        self.obstacles = None
        self.start = None
        self.goal = None
        # Optimized parameters
        self.step_size = 1.5         # Increased step size
        self.search_radius = 4.0     # Optimized search radius
        self.max_iterations = 2000  # Adjusted iterations
        self.goal_sample_rate = 0.2  # Increased goal bias
        self.goal_threshold = 2.5    # Adjusted goal threshold
        self.adaptive_radius = True  # Enable adaptive search radius
        self.informed_sampling = True # Enable informed sampling
        
        # Cache for collision checking
        self.collision_cache = {}
        self.cache_hit = 0
        self.cache_miss = 0

    def create_environment(self):
        """Create and return the environment parameters."""
        self.obstacles = np.array([
            [0, 0, 0, 50, 2, 10],        # South wall
            [0, 48, 0, 50, 50, 10],      # North wall
            [0, 2, 0, 2, 48, 10],        # West wall
            [48, 2, 0, 50, 48, 10],      # East wall
            [2, 20, 0, 25, 22, 5],       # Horizontal corridor wall
            [25, 2, 0, 27, 35, 5],       # Vertical corridor wall
            [27, 20, 0, 48, 22, 5],      # Horizontal corridor wall
        ])
        self.start = np.array([10, 10, 2])
        self.goal = np.array([40, 30, 5])
        self.best_cost_to_goal = float('inf')
        return self.bounds, self.obstacles, self.start, self.goal

    def get_ellipsoid_sample(self, c_best):
        """Sample from an ellipsoid for informed RRT*."""
        c_min = np.linalg.norm(self.goal - self.start)
        if c_best < float('inf'):
            # Calculate ellipsoid parameters
            c = (c_best + c_min) / 2
            r = np.array([(c_best - c_min) / 2, 
                         np.sqrt(c_best**2 - c_min**2) / 2,
                         np.sqrt(c_best**2 - c_min**2) / 2])
            
            # Sample from unit ball
            while True:
                x = np.random.uniform(-1, 1)
                y = np.random.uniform(-1, 1)
                z = np.random.uniform(-1, 1)
                if x**2 + y**2 + z**2 <= 1:
                    break
            
            # Transform to ellipsoid
            point = np.array([x * r[0], y * r[1], z * r[2]])
            # Rotate and translate
            center = (self.start + self.goal) / 2
            direction = self.goal - self.start
            angle = np.arctan2(direction[1], direction[0])
            rotation = np.array([
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1]
            ])
            return rotation @ point + center
        return self.sample_random_point()

    def sample_random_point(self):
        """Sample a random point within bounds."""
        return np.array([
            np.random.uniform(self.bounds[0][0], self.bounds[0][1]),
            np.random.uniform(self.bounds[1][0], self.bounds[1][1]),
            np.random.triangular(self.bounds[2][0], 5, self.bounds[2][1])
        ])

    def sample_point(self):
        """Enhanced sampling strategy."""
        if np.random.random() < self.goal_sample_rate:
            return self.goal
        
        if self.informed_sampling and len(self.nodes) > 100:
            return self.get_ellipsoid_sample(self.best_cost_to_goal)
        
        return self.sample_random_point()

    def get_cache_key(self, point1, point2):
        """Generate cache key for collision checking."""
        return (tuple(np.round(point1, 3)), tuple(np.round(point2, 3)))

    def is_collision_free(self, point1, point2):
        """Optimized collision checking with caching."""
        cache_key = self.get_cache_key(point1, point2)
        if cache_key in self.collision_cache:
            self.cache_hit += 1
            return self.collision_cache[cache_key]
        
        self.cache_miss += 1
        # Adaptive collision checking resolution
        distance = np.linalg.norm(point2 - point1)
        steps = max(3, min(25, int(distance / self.step_size * 2)))
        
        result = True
        for t in np.linspace(0, 1, steps):
            point = point1 + t * (point2 - point1)
            if not self.is_point_valid(point):
                result = False
                break
        
        self.collision_cache[cache_key] = result
        return result

    def is_point_valid(self, point):
        """Optimized point validation."""
        x, y, z = point
        margin = 0.2
        
        # Quick bounds check
        if not (self.bounds[0][0] <= x <= self.bounds[0][1] and
                self.bounds[1][0] <= y <= self.bounds[1][1] and
                self.bounds[2][0] <= z <= self.bounds[2][1]):
            return False

        # Vectorized obstacle check
        obs_array = self.obstacles
        x_valid = (x < obs_array[:, 0] - margin) | (x > obs_array[:, 3] + margin)
        y_valid = (y < obs_array[:, 1] - margin) | (y > obs_array[:, 4] + margin)
        z_valid = (z < obs_array[:, 2] - margin) | (z > obs_array[:, 5] + margin)
        
        return np.all(x_valid | y_valid | z_valid)

    def find_nearest_node(self, point):
        """Vectorized nearest node search."""
        points = np.array([node.position for node in self.nodes])
        distances = np.linalg.norm(points - point, axis=1)
        return self.nodes[np.argmin(distances)]

    def find_neighbors(self, point, radius):
        """Vectorized neighbor search."""
        points = np.array([node.position for node in self.nodes])
        distances = np.linalg.norm(points - point, axis=1)
        return [self.nodes[i] for i in np.where(distances <= radius)[0]]

    def get_adaptive_radius(self, iteration):
        """Calculate adaptive search radius."""
        if not self.adaptive_radius:
            return self.search_radius
            
        n = len(self.nodes)
        if n < 10:
            return self.search_radius
            
        dimension = 3
        gamma = 2 * (1 + 1/dimension) ** (1/dimension)
        volume = np.prod([b[1] - b[0] for b in self.bounds])
        radius = min(self.search_radius,
                    gamma * (np.log(n) / n) ** (1/dimension) * (volume) ** (1/dimension))
        return max(radius, 2.0)

    def path_planning(self):
        """Enhanced RRT* algorithm."""
        self.nodes = [Node(self.start)]
        best_goal_node = None
        
        for i in range(self.max_iterations):
            if i % 1000 == 0:
                print(f"[RRT*] iteration={i}, nodes={len(self.nodes)}, best={self.best_cost_to_goal:.2f}")
            # Sample and attempt to add new node
            random_point = self.sample_point()
            nearest_node = self.find_nearest_node(random_point)
            new_point = self.steer(nearest_node.position, random_point)
            
            if not self.is_point_valid(new_point):
                continue
                
            if self.is_collision_free(nearest_node.position, new_point):
                # Find neighbors using adaptive radius
                radius = self.get_adaptive_radius(i)
                new_node = Node(new_point)
                neighbors = self.find_neighbors(new_point, radius)
                
                # Connect to best parent
                min_cost = float('inf')
                best_parent = None
                
                for neighbor in neighbors:
                    potential_cost = (neighbor.cost + 
                                    np.linalg.norm(neighbor.position - new_point))
                    
                    if (potential_cost < min_cost and 
                        self.is_collision_free(neighbor.position, new_point)):
                        min_cost = potential_cost
                        best_parent = neighbor
                
                if best_parent is not None:
                    new_node.parent = best_parent
                    new_node.cost = min_cost
                    self.nodes.append(new_node)
                    
                    # Rewire tree
                    for neighbor in neighbors:
                        potential_cost = (new_node.cost + 
                                        np.linalg.norm(new_node.position - neighbor.position))
                        
                        if (potential_cost < neighbor.cost and 
                            self.is_collision_free(new_node.position, neighbor.position)):
                            neighbor.parent = new_node
                            neighbor.cost = potential_cost
                    
                    # Check if we can reach the goal
                    dist_to_goal = np.linalg.norm(new_point - self.goal)
                    if dist_to_goal < self.goal_threshold:
                        goal_cost = new_node.cost + dist_to_goal
                        if goal_cost < self.best_cost_to_goal:
                            self.best_cost_to_goal = goal_cost
                            goal_node = Node(self.goal)
                            goal_node.parent = new_node
                            goal_node.cost = goal_cost
                            best_goal_node = goal_node
                            print(f"Found better path at iteration {i}, cost: {goal_cost:.2f}")
        
        if best_goal_node is not None:
            return self.extract_path(best_goal_node)
        return None

    def steer(self, from_point, to_point):
        """Enhanced steering function."""
        direction = to_point - from_point
        distance = np.linalg.norm(direction)
        
        if distance <= self.step_size:
            return to_point
        
        return from_point + (direction / distance) * self.step_size

    def extract_path(self, goal_node):
        """Extract and optimize the path."""
        path = []
        current = goal_node
        while current is not None:
            path.append(current.position)
            current = current.parent
        path = np.array(path[::-1])
        
        # Path shortcutting
        optimized_path = [path[0]]
        current_idx = 0
        
        while current_idx < len(path) - 1:
            for i in range(len(path) - 1, current_idx, -1):
                if self.is_collision_free(path[current_idx], path[i]):
                    optimized_path.append(path[i])
                    current_idx = i
                    break
            else:
                current_idx += 1
                optimized_path.append(path[current_idx])
        
        return np.array(optimized_path)

# Module level functions
def create_environment():
    """Optional: returns a default environment."""
    planner = RRTStar()
    return planner.create_environment()


def path_planning(bounds=None, obstacles=None, start=None, goal=None, seed=None, **kwargs):
    """
    Entry point used by benchmark.
    Allows passing an external environment.
    """
    if seed is not None:
        np.random.seed(seed)

    planner = RRTStar()

    # If external env is provided - use it
    if bounds is not None:
        planner.bounds = np.array(bounds)
    if obstacles is not None:
        planner.obstacles = np.array(obstacles)
    if start is not None:
        planner.start = np.array(start)
    if goal is not None:
        planner.goal = np.array(goal)

    # If something is missing - fallback to internal environment
    if planner.obstacles is None or planner.start is None or planner.goal is None:
        planner.create_environment()
    else:
        planner.best_cost_to_goal = float('inf')

    return planner.path_planning()
# def create_environment():
#     planner = RRTStar()
#     return planner.create_environment()
#
# def path_planning():
#     planner = RRTStar()
#     planner.create_environment()
#     return planner.path_planning()