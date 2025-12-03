import heapq

# --- 1.1 Node Class ---
class Node:
    """Represents a single cell in the weighted grid."""
    def __init__(self, r, c, terrain_cost):
        self.r = r  # Row index
        self.c = c  # Column index
        self.terrain_cost = terrain_cost  # Cost to enter this node (g(n) component)

    def __lt__(self, other):
        """Used for sorting/comparison in the priority queue (heapq)."""
        # We'll compare based on the f_score stored in the heap tuple,
        # but this allows Node objects to be compared if needed.
        return (self.r, self.c) < (other.r, other.c)

    def __hash__(self):
        """Allows Node objects to be used as keys in dictionaries/sets."""
        return hash((self.r, self.c))

    def __eq__(self, other):
        """Equality check based on coordinates."""
        return self.r == other.r and self.c == other.c

# --- 1.2 Grid Class ---
class WeightedGrid:
    """Manages the map, movement rules, and costs."""
   
    def __init__(self, cost_map):
        self.rows = len(cost_map)
        self.cols = len(cost_map[0])
        self.cost_map = cost_map # The input 2D array of terrain costs
       
        # Pre-create all Node objects for easy lookup and use
        self.grid_nodes = {}
        for r in range(self.rows):
            for c in range(self.cols):
                cost = cost_map[r][c]
                self.grid_nodes[(r, c)] = Node(r, c, cost)

        # Determine the minimum movement cost for heuristic admissibility
        self.min_cost = min(cost for row in cost_map for cost in row)
   
    def get_node(self, r, c):
        """Retrieves a Node object by coordinates."""
        return self.grid_nodes.get((r, c))

    def get_neighbors(self, node):
        """Returns a list of valid neighboring Node objects (4-way movement)."""
        neighbors = []
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]: # Right, Left, Down, Up
            nr, nc = node.r + dr, node.c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                neighbors.append(self.get_node(nr, nc))
        return neighbors

# --- 2. Heuristic Functions ---
class Heuristics:
    """A collection of static methods for calculating h(n) costs."""

    @staticmethod
    def heuristic_A_weighted_manhattan(node, goal_node, min_cost):
        """
        Heuristic A: Weighted Manhattan Distance.
        More informed, as it accounts for the minimum terrain cost.
        """
        dr = abs(node.r - goal_node.r)
        dc = abs(node.c - goal_node.c)
        # Distance * minimum possible step cost to maintain admissibility
        return (dr + dc) * min_cost

    @staticmethod
    def heuristic_B_simple_euclidean(node, goal_node, min_cost):
        """
        Heuristic B: Scaled Euclidean Distance.
        A simpler geometric distance, also scaled for admissibility.
        """
        dr = node.r - goal_node.r
        dc = node.c - goal_node.c
        distance = (dr**2 + dc**2)**0.5
        # Distance * minimum possible step cost to maintain admissibility
        return distance * min_cost

# --- 3. A* Search Algorithm ---
def a_star_search(grid, start_coords, goal_coords, heuristic_func):
    """
    Finds the optimal path using the A* algorithm.
    :param grid: The WeightedGrid object.
    :param start_coords: (r, c) tuple of the start node.
    :param goal_coords: (r, c) tuple of the goal node.
    :param heuristic_func: The specific h(n) function to use (e.g., Heuristics.heuristic_A).
    :returns: (path_cost, nodes_expanded, path_list)
    """
    start_node = grid.get_node(*start_coords)
    goal_node = grid.get_node(*goal_coords)

    # Instrumentation: Metrics for comparison
    nodes_expanded = 0

    # g_score: actual cost from start to current node
    g_score = {node: float('inf') for node in grid.grid_nodes.values()}
    g_score[start_node] = 0

    # came_from: to reconstruct the path
    came_from = {}

    # priority_queue (open set): (f_score, node)
    # The f_score for the start node is 0 + h(start)
    h_start = heuristic_func(start_node, goal_node, grid.min_cost)
    f_start = h_start
   
    #
    open_set = [(f_start, start_node)]

    while open_set:
        # Pop the node with the lowest f_score (f_score, current_node)
        current_f, current_node = heapq.heappop(open_set)
       
        # Log the expansion
        nodes_expanded += 1

        if current_node == goal_node:
            # Path found! Reconstruct and return metrics
            path = reconstruct_path(came_from, current_node)
            final_cost = g_score[current_node]
            return final_cost, nodes_expanded, path

        for neighbor in grid.get_neighbors(current_node):
            # The cost to move into the neighbor is its terrain_cost
            cost_to_neighbor = neighbor.terrain_cost
           
            # Calculate tentative g_score
            tentative_g_score = g_score[current_node] + cost_to_neighbor

            if tentative_g_score < g_score[neighbor]:
                # Found a better path to the neighbor
                came_from[neighbor] = current_node
                g_score[neighbor] = tentative_g_score
               
                # Calculate the new f_score: f(n) = g(n) + h(n)
                h_neighbor = heuristic_func(neighbor, goal_node, grid.min_cost)
                f_score = tentative_g_score + h_neighbor
               
                # Push/Update the neighbor in the priority queue
                heapq.heappush(open_set, (f_score, neighbor))

    return float('inf'), nodes_expanded, None # No path found

# Helper function to reconstruct the path
def reconstruct_path(came_from, current_node):
    path = []
    while current_node in came_from:
        path.append((current_node.r, current_node.c))
        current_node = came_from[current_node]
    path.append((current_node.r, current_node.c)) # Add start node
    return path[::-1] # Reverse to get start-to-end path    

# --- 4. Test Execution ---
if __name__ == '__main__':
    # Define a complex, weighted grid map (Scenario: High Cost Variance)
    # Costs: 1=Easy, 5=Swamp, 10=Mountain
    MAP_HIGH_COST = [
        [1, 1, 10, 10, 1],
        [1, 5, 5, 10, 1],
        [1, 5, 1, 5, 1],
        [1, 1, 1, 1, 1],
        [10, 10, 1, 5, 1]
    ]

    start = (0, 0)
    goal = (4, 4)
    grid = WeightedGrid(MAP_HIGH_COST)

    print("--- Running Tests ---")

    # TEST 1: Heuristic A (Weighted Manhattan)
    cost_A, expanded_A, path_A = a_star_search(
        grid, start, goal, Heuristics.heuristic_A_weighted_manhattan
    )

    # TEST 2: Heuristic B (Scaled Euclidean)
    cost_B, expanded_B, path_B = a_star_search(
        grid, start, goal, Heuristics.heuristic_B_simple_euclidean
    )

    # --- Print Analysis Report ---
    print("\nEMPIRICAL ANALYSIS REPORT (Scenario: High Cost Variance)")
    print(f"Start: {start}, Goal: {goal}")
    print("-" * 50)
    print(f"| Metric | Heuristic A | Heuristic B |")
    print(f"|----------------|---------------|---------------|")
    print(f"| Final Path Cost| {cost_A:<13}| {cost_B:<13}|")
    print(f"| Nodes Expanded | {expanded_A:<13}| {expanded_B:<13}|")
    print("-" * 50)
   
    # You would then run this for your other scenarios (Long Path, Maze, etc.)
    # and compile the results into the final plain-text report.
