import pygame
import sys
import math
import random
from queue import PriorityQueue
import pickle
import logging

# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Constants
WIDTH, HEIGHT = 800, 850
GRID_SIZE = 30
ROWS, COLS = 20, 20
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
PACMAN_COLOR = (255, 255, 0)
TARGET_COLOR = (0, 255, 0)
WALL_COLOR = (60, 60, 100)
BACKGROUND = (20, 20, 40)
GHOST_COLORS = [(255, 0, 0), (0, 255, 255)]  # Red, Cyan

# Initialize pygame
pygame.init()

# Set up the display
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Smart Route Planner: A* Path Finder and Q-Learning")
clock = pygame.time.Clock()

class Node:
    def __init__(self, row, col):
        self.row = row
        self.col = col
        self.x = col * GRID_SIZE
        self.y = row * GRID_SIZE
        self.neighbors = []
        self.type = "path"
        self.danger_level = 0
        
    def get_pos(self):
        return self.row, self.col
        
    def is_wall(self):
        return self.type == "wall"
        
    def is_path(self):
        return self.type == "path"
        
    def is_target(self):
        return self.type == "target"
        
    def make_wall(self):
        self.type = "wall"
        
    def make_path(self):
        self.type = "path"
        
    def make_target(self):
        self.type = "target"
        
    def update_danger(self, ghost_positions):
        self.danger_level = 0
        for ghost_pos in ghost_positions:
            if ghost_pos is not None:
                dist = math.sqrt((self.row - ghost_pos[0])**2 + (self.col - ghost_pos[1])**2)
                if dist < 5:
                    danger = max(0, 100 - (dist * 20))
                    self.danger_level = max(self.danger_level, danger)
        
    def draw(self, screen):
        if self.is_wall():
            pygame.draw.rect(screen, WALL_COLOR, (self.x, self.y, GRID_SIZE, GRID_SIZE))
        elif self.is_target():
            pygame.draw.circle(screen, TARGET_COLOR, (self.x + GRID_SIZE//2, self.y + GRID_SIZE//2), GRID_SIZE//3)


        
class LearningGhost:
    def __init__(self, ghost_id, learning_rate=0.5, discount_factor=0.9, exploration_rate=0.5, start_from_saved=True):
        self.ghost_id = ghost_id
        self.q_table = {}
        self.lr = learning_rate
        self.df = discount_factor
        self.er = exploration_rate
        self.last_state = None
        self.last_action = None
        self.iteration_count = 0
        self.save_file = f"q_table_ghost_{self.ghost_id}.pkl"
        if start_from_saved:
            self.load_q_table()
        else:
            logging.info("Starting with a new, empty Q-table.")

    def get_state(self, ghost_pos, pacman_pos):
        # The state is a combination of the ghost's and Pac-Man's coordinates.
        # This makes the state unique to every possible combination of positions.
        return (ghost_pos, pacman_pos)

    def choose_action(self, grid, ghost_pos, pacman_pos, target_pos):
        state = self.get_state(ghost_pos, pacman_pos)
        
        neighbors = grid[ghost_pos[0]][ghost_pos[1]].neighbors
        if not neighbors:
            logging.warning(f"Ghost at {ghost_pos} is in a dead-end with no neighbors.")
            return ghost_pos, 'stuck'

        if random.random() < self.er:
            next_node = random.choice(neighbors)
            action = next_node.get_pos()
            self.last_state = state
            self.last_action = action
            return next_node.get_pos(), 'explore'
        
        best_action = None
        max_q_value = -float('inf')
        
        actions = [n.get_pos() for n in neighbors]
        
        for action in actions:
            q_value = self.q_table.get((state, action), 0)
            if q_value > max_q_value:
                max_q_value = q_value
                best_action = action
        
        if best_action is None:
            return random.choice(actions), 'fallback'
            
        self.last_state = state
        self.last_action = best_action
        
        return best_action, 'exploit'

    def update_q_table(self, old_state, old_action, reward, new_state):
        if old_state is None or old_action is None:
            return

        current_q = self.q_table.get((old_state, old_action), 0)
        
        max_q_new = 0
        if new_state is not None:
            max_q_new = max([self.q_table.get((new_state, action), 0) for (state, action) in self.q_table.keys() if state == new_state] or [0])

        new_q = current_q + self.lr * (reward + self.df * max_q_new - current_q)
        self.q_table[(old_state, old_action)] = new_q
        self.iteration_count += 1
        
    def give_reward(self, ghost_pos, pacman_pos, old_ghost_pos, target_pos, final_reward=0):
        reward = 0
        
        old_dist_pacman = heuristic(old_ghost_pos, pacman_pos)
        new_dist_pacman = heuristic(ghost_pos, pacman_pos)
        old_dist_target = heuristic(old_ghost_pos, target_pos)
        new_dist_target = heuristic(ghost_pos, target_pos)
        
        reward += (old_dist_pacman - new_dist_pacman) * 10
        reward += (old_dist_target - new_dist_target) * 2

        if new_dist_pacman <= 2:
            reward += 50
        if new_dist_pacman == 0:
            reward = 500

        reward += final_reward
        
        old_state = self.get_state(old_ghost_pos, pacman_pos)
        new_state = self.get_state(ghost_pos, pacman_pos)
        logging.info(f"Updating Q-table: old_action={self.last_action}, reward={reward}")

        try:
            self.update_q_table(old_state, self.last_action, reward, new_state)
        except TypeError:
            logging.warning("Failed to update Q-table due to missing action.")

    def load_q_table(self):
        try:
            with open(self.save_file, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, dict):
                    self.q_table = data
                    self.iteration_count = len(self.q_table)
                else:
                    self.q_table, self.iteration_count = data
            logging.info(f"Loaded Q-table from {self.save_file} with {self.iteration_count} iterations.")
        except FileNotFoundError:
            logging.info("No saved Q-table found, starting with a new one.")
            self.q_table = {}
            self.iteration_count = 0
            
    def save_q_table(self):
        try:
            # Load old iteration count (if file exists)
            old_iter = 0
            with open(self.save_file, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, tuple):
                    _, old_iter = data
                elif isinstance(data, dict):
                    old_iter = len(data)

            # Only save if progress improved
            if self.iteration_count > old_iter:
                with open(self.save_file, 'wb') as f:
                    pickle.dump((self.q_table, self.iteration_count), f)
                logging.info(f"Saved Q-table (improved) to {self.save_file} with {self.iteration_count} iterations.")
            else:
                logging.info(f"Skipped saving Q-table (no improvement). Current={self.iteration_count}, Old={old_iter}")

        except FileNotFoundError:
            # First time save, always write
            with open(self.save_file, 'wb') as f:
                pickle.dump((self.q_table, self.iteration_count), f)
            logging.info(f"Saved Q-table (first save) to {self.save_file} with {self.iteration_count} iterations.")
class GhostManager:
    def __init__(self, ghost_config, start_from_saved=True):
        self.ghost_config = ghost_config
        self.positions = []
        self.algorithms = []
        self.learning_ghost = None
        self._init_ghosts(start_from_saved)
        
    def _init_ghosts(self, start_from_saved):
        self.positions.clear()
        self.algorithms.clear()
        self.learning_ghost = None
        ghost_id = 0
        
        if self.ghost_config.get("A_STAR_GHOST", False):
            self.positions.append(None)
            self.algorithms.append("A* Direct Chase")
            ghost_id += 1

        if self.ghost_config.get("LEARNING_GHOST", False):
            self.positions.append(None)
            self.learning_ghost = LearningGhost(ghost_id=ghost_id, start_from_saved=start_from_saved)
            self.algorithms.append("Learning Ghost")
            
    def switch_config(self, new_config, start_from_saved=True):
        """Switches ghost setup on the fly (F1/F2/F3)."""
        if self.learning_ghost is not None:
            self.learning_ghost.save_q_table()

        self.ghost_config = new_config
        self._init_ghosts(start_from_saved)
        
    def get_ghost_count(self):
        return len(self.positions)
    
    def set_positions(self, positions):
        self.positions = positions
    
    def get_positions(self):
        return self.positions
    
    def get_algorithms(self):
        return self.algorithms
    
    def update(self, grid, pacman_pos, target_pos, move_counter, game_over):
        if not game_over and move_counter % 3 == 0:
            ghost_idx = 0
            
            if self.ghost_config["A_STAR_GHOST"]:
                if len(self.positions) > ghost_idx and self.positions[ghost_idx] is not None:
                    old_pos = self.positions[ghost_idx]
                    new_pos = ghost_a_star_chase(grid, old_pos, pacman_pos, target_pos)
                    self.positions[ghost_idx] = new_pos
                ghost_idx += 1
                
            if self.ghost_config["LEARNING_GHOST"]:
                learning_ghost_idx = 0
                if self.ghost_config["A_STAR_GHOST"]:
                    learning_ghost_idx = 1
                    
                if len(self.positions) > learning_ghost_idx and self.positions[learning_ghost_idx] is not None:

                    old_pos = self.positions[ghost_idx]
                    new_pos, _ = self.learning_ghost.choose_action(grid, old_pos, pacman_pos, target_pos) 
                    
                    if new_pos == old_pos and grid[old_pos[0]][old_pos[1]].neighbors:
                        new_pos = random.choice(grid[old_pos[0]][old_pos[1]].neighbors).get_pos()
                    
                    self.positions[ghost_idx] = new_pos
                    self.learning_ghost.give_reward(new_pos, pacman_pos, old_pos, target_pos)
    
    def check_collision(self, pacman_pos):
        valid_ghost_positions = [pos for pos in self.positions if pos is not None]
        return pacman_pos in valid_ghost_positions
    
    def save_learning_data(self):
        if self.learning_ghost:
            self.learning_ghost.save_q_table()
    
    def draw(self, screen):
        ghost_idx = 0
        color_idx = 0
        
        if self.ghost_config["A_STAR_GHOST"]:
            if ghost_idx < len(self.positions) and self.positions[ghost_idx] is not None:
                draw_ghost(screen, self.positions[ghost_idx], GHOST_COLORS[color_idx])
            ghost_idx += 1
            color_idx += 1
            
        if self.ghost_config["LEARNING_GHOST"]:
            if ghost_idx < len(self.positions) and self.positions[ghost_idx] is not None:
                draw_ghost(screen, self.positions[ghost_idx], GHOST_COLORS[color_idx])
            
def create_grid(ghost_manager):
    grid = []
    for i in range(ROWS):
        grid.append([])
        for j in range(COLS):
            node = Node(i, j)
            grid[i].append(node)

    for i in range(ROWS):
        for j in range(COLS):
            grid[i][j].make_wall()

    path_nodes = []
    stack = [(1, 1)]
    grid[1][1].make_path()
    path_nodes.append((1, 1))

    while stack:
        current_pos = stack[-1]
        neighbors = []
        for dr, dc in [(0, 2), (2, 0), (0, -2), (-2, 0)]:
            new_row, new_col = current_pos[0] + dr, current_pos[1] + dc
            if 0 < new_row < ROWS - 1 and 0 < new_col < COLS - 1 and grid[new_row][new_col].is_wall():
                neighbors.append((new_row, new_col))
        
        if neighbors:
            next_pos = random.choice(neighbors)
            grid[next_pos[0]][next_pos[1]].make_path()
            path_nodes.append(next_pos)
            in_between_row = (current_pos[0] + next_pos[0]) // 2
            in_between_col = (current_pos[1] + next_pos[1]) // 2
            grid[in_between_row][in_between_col].make_path()
            path_nodes.append((in_between_row, in_between_col))
            stack.append(next_pos)
        else:
            stack.pop()

    for r in range(1, ROWS - 1):
        for c in range(1, COLS - 1):
            if grid[r][c].is_wall():
                if random.random() < 0.35:
                    grid[r][c].make_path()
                    path_nodes.append((r, c))

    pacman_start = (1, 1)
    farthest_node = None
    max_dist = -1
    for pos in path_nodes:
        dist = heuristic(pacman_start, pos)
        if dist > max_dist:
            max_dist = dist
            farthest_node = pos
    target_pos = farthest_node

    if target_pos:
        grid[target_pos[0]][target_pos[1]].make_target()
    
    ghost_count = ghost_manager.get_ghost_count()
    ghost_positions = []
    
    if ghost_count > 0:
        # Generate a list of all potential ghost start positions.
        possible_ghost_starts = []
        for pos in path_nodes:
            # Check for a sufficient distance from both Pac-Man and the target
            # Also, ensure the node isn't a dead-end with less than 2 neighbors
            if pos != pacman_start and pos != target_pos and heuristic(pos, pacman_start) > 15 and heuristic(pos, target_pos) > 5 and len(grid[pos[0]][pos[1]].neighbors) >= 2:
                possible_ghost_starts.append(pos)

        # Shuffle the list to randomize selection
        random.shuffle(possible_ghost_starts)
        
        # Select the required number of ghost positions
        if len(possible_ghost_starts) < ghost_count:
            logging.warning("Not enough valid start positions for ghosts. Placing them at a default, safe distance.")
            # **FIX: Change the fallback position to a safer, central location**
            for _ in range(ghost_count):
                ghost_positions.append((ROWS // 2, COLS // 2))
        else:
            for i in range(ghost_count):
                ghost_pos = possible_ghost_starts.pop()
                ghost_positions.append(ghost_pos)
    
    return grid, target_pos, pacman_start, ghost_positions

def draw_grid(screen, grid):
    screen.fill(BACKGROUND)
    for row in grid:
        for node in row:
            node.draw(screen)

def draw_pacman(screen, pos):
    row, col = pos
    x = col * GRID_SIZE + GRID_SIZE // 2
    y = row * GRID_SIZE + GRID_SIZE // 2
    pygame.draw.circle(screen, PACMAN_COLOR, (x, y), GRID_SIZE // 2 - 4)

def draw_ghost(screen, pos, color):
    row, col = pos
    x = col * GRID_SIZE + GRID_SIZE // 2
    y = row * GRID_SIZE + GRID_SIZE // 2
    
    pygame.draw.circle(screen, color, (x, y), GRID_SIZE // 2 - 4)
    
    eye_offset = GRID_SIZE // 5
    pygame.draw.circle(screen, WHITE, (x - eye_offset, y - eye_offset//2), GRID_SIZE // 6)
    pygame.draw.circle(screen, WHITE, (x + eye_offset, y - eye_offset//2), GRID_SIZE // 6)
    pygame.draw.circle(screen, BLACK, (x - eye_offset, y - eye_offset//2), GRID_SIZE // 10)
    pygame.draw.circle(screen, BLACK, (x + eye_offset, y - eye_offset//2), GRID_SIZE // 10)

def draw_path(screen, path):
    if path:
        for i, node in enumerate(path):
            if not node.is_target():
                alpha = 200 - (i * 3)
                path_color = (min(255, 150 + alpha//3), min(255, 150 + alpha//3), 255)
                pygame.draw.rect(screen, path_color, (node.x + 6, node.y + 6, GRID_SIZE - 12, GRID_SIZE - 12))

def draw_info(screen, status, path_length, score, time_elapsed, algorithms, game_number, pacman_wins, ghost_wins, start_from_saved, ghost_config, learning_iterations, timer_value, game_speed):
    font = pygame.font.SysFont(None, 24)
    
    screen.blit(font.render(f"Status: {status}", True, WHITE), (20, HEIGHT - 100))
    screen.blit(font.render(f"Path Length: {path_length}", True, (200, 200, 255)), (20, HEIGHT - 75))
    screen.blit(font.render(f"Score: {score}", True, (255, 255, 150)), (20, HEIGHT - 50))
    screen.blit(font.render(f"Time: {time_elapsed}s", True, (150, 255, 150)), (20, HEIGHT - 25))
    
    algo_y = HEIGHT - 100
    for i, algo in enumerate(algorithms):
        algo_text = font.render(f"Ghost {i+1}: {algo}", True, GHOST_COLORS[i % len(GHOST_COLORS)])
        screen.blit(algo_text, (WIDTH - 250, algo_y))
        algo_y += 25
    
    screen.blit(font.render(f"Game: {game_number}", True, (255, 255, 255)), (WIDTH - 250, algo_y + 10))
    screen.blit(font.render(f"Wins: Pacman {pacman_wins} | Ghost {ghost_wins}", True, (255, 255, 255)), (WIDTH - 250, algo_y + 35))
    
    save_info_color = (100, 255, 100) if start_from_saved else (255, 100, 100)
    screen.blit(font.render(f"Load from Saved: {'ON' if start_from_saved else 'OFF'} (S to Toggle)", True, save_info_color), (20, 650))
    screen.blit(font.render(f"Learning Iterations: {learning_iterations}", True, (255, 255, 255)), (20, 680))
    screen.blit(font.render(f"Auto-Restart Timer: {max(0, 40 - timer_value)}s", True, (255, 255, 255)), (20, 710))
    
    controls_font = pygame.font.SysFont(None, 22)
    screen.blit(controls_font.render("R: Restart | S: Toggle Learn", True, WHITE), (WIDTH - 300, HEIGHT - 45))
    screen.blit(controls_font.render("F1: A* | F2: Learning | F3: Both", True, WHITE), (WIDTH - 300, HEIGHT - 25))
    screen.blit(controls_font.render(f"Speed: {game_speed} (UP/DOWN)", True, WHITE), (WIDTH - 300, HEIGHT - 5))

def heuristic(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    return abs(x1 - x2) + abs(y1 - y2)

def update_all_neighbors(grid):
    for row in grid:
        for node in row:
            node.neighbors = []
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            for dr, dc in directions:
                new_row, new_col = node.row + dr, node.col + dc
                if 0 <= new_row < ROWS and 0 <= new_col < COLS and not grid[new_row][new_col].is_wall():
                    node.neighbors.append(grid[new_row][new_col])

def update_danger_levels(grid, ghost_positions):
    for row in grid:
        for node in row:
            node.update_danger(ghost_positions)

def a_star(grid, start, end):
    count = 0
    open_set = PriorityQueue()
    open_set.put((0, count, start))
    came_from = {}
    g_score = {node: float("inf") for row in grid for node in row}
    g_score[start] = 0
    f_score = {node: float("inf") for row in grid for node in row}
    f_score[start] = g_score[start] + heuristic(start.get_pos(), end.get_pos())
    
    open_set_hash = {start}
    
    while not open_set.empty():
        current = open_set.get()[2]
        open_set_hash.remove(current)
        
        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path
            
        for neighbor in current.neighbors:
            temp_g_score = g_score[current] + 1
            
            if temp_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = temp_g_score
                f_score[neighbor] = temp_g_score + heuristic(neighbor.get_pos(), end.get_pos())
                if neighbor not in open_set_hash:
                    count += 1
                    open_set.put((f_score[neighbor], count, neighbor))
                    open_set_hash.add(neighbor)
                    
    return None

def a_star_with_danger_avoidance(grid, start, end, ghost_positions, danger_weight=2.0):
    count = 0
    open_set = PriorityQueue()
    open_set.put((0, count, start))
    came_from = {}
    g_score = {node: float("inf") for row in grid for node in row}
    f_score = {node: float("inf") for row in grid for node in row}

    g_score[start] = 0
    f_score[start] = g_score[start] + heuristic(start.get_pos(), end.get_pos())
    
    open_set_hash = {start}
    
    while not open_set.empty():
        current = open_set.get()[2]
        open_set_hash.remove(current)
        
        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path
            
        for neighbor in current.neighbors:
            base_cost = 1
            danger_penalty = (neighbor.danger_level / 100.0) * danger_weight
            temp_g_score = g_score[current] + base_cost + danger_penalty
            
            if temp_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = temp_g_score
                f_score[neighbor] = temp_g_score + heuristic(neighbor.get_pos(), end.get_pos())
                if neighbor not in open_set_hash:
                    count += 1
                    open_set.put((f_score[neighbor], count, neighbor))
                    open_set_hash.add(neighbor)
                    
    return None

def get_pacman_move(grid, pacman_pos, target_pos, ghost_positions):
    update_all_neighbors(grid)
    update_danger_levels(grid, ghost_positions) # This must be called before A*
    
    start_node = grid[pacman_pos[0]][pacman_pos[1]]
    end_node = grid[target_pos[0]][target_pos[1]]
    
    path = a_star_with_danger_avoidance(grid, start_node, end_node, ghost_positions)
    
    if path and len(path) > 0:
        next_node = path[0]
        return (next_node.row, next_node.col), path
    return pacman_pos, []


def ghost_a_star_chase(grid, ghost_pos, pacman_pos, target_pos):
    update_all_neighbors(grid)
    start_node = grid[ghost_pos[0]][ghost_pos[1]]
    
    # Check if Pac-Man is within a certain range
    if heuristic(ghost_pos, pacman_pos) < 7:  # A chase threshold
        end_node = grid[pacman_pos[0]][pacman_pos[1]]
    else:
        end_node = grid[target_pos[0]][target_pos[1]]
    
    path = a_star(grid, start_node, end_node)
    
    if path and len(path) > 0:
        next_node = path[0]
        return (next_node.row, next_node.col)
    
    # Fallback to a random move if pathfinding fails
    neighbors = grid[ghost_pos[0]][ghost_pos[1]].neighbors
    if neighbors:
        return random.choice(neighbors).get_pos()
    
    return ghost_pos

def main():
    start_from_saved = True
    
    pacman_pos = (1, 1)
    status = ""
    pacman_path = []
    score = 0
    start_time = 0
    grid = []
    target_pos = (0, 0)
    game_number = 0
    pacman_wins = 0
    ghost_wins = 0
    
    ghost_config = {
        "A_STAR_GHOST": False,
        "LEARNING_GHOST": True,
    }

    game_speed = 6
    ghost_manager = GhostManager(ghost_config, start_from_saved=start_from_saved)
    
    def reset_game():
        nonlocal pacman_pos, status, pacman_path, score, start_time, grid, target_pos, game_number, game_over, ghost_manager, start_from_saved

        # ghost_manager = GhostManager(ghost_config, start_from_saved=start_from_saved)

        is_valid_maze = False
        while not is_valid_maze:
            grid, target_pos, pacman_start, ghost_positions = create_grid(ghost_manager)
            update_all_neighbors(grid)

            if pacman_start and target_pos:
                start_node = grid[pacman_start[0]][pacman_start[1]]
                end_node = grid[target_pos[0]][target_pos[1]]
                
                test_path = a_star(grid, start_node, end_node)
                
                if test_path and len(test_path) > 0:
                    is_valid_maze = True
                else:
                    logging.info("Generated maze is invalid. Retrying...")

        pacman_pos = pacman_start
        ghost_manager.set_positions(ghost_positions)

        status = "Finding Path..."
        pacman_path = []
        score = 0
        start_time = pygame.time.get_ticks()
        game_number += 1
        game_over = False
        return grid, target_pos, pacman_pos, pacman_path, status, score, start_time, game_number, game_over, ghost_manager
    
    game_over = False
    
    grid, target_pos, pacman_pos, pacman_path, status, score, start_time, game_number, game_over, ghost_manager = reset_game()

    move_counter = 0
    restart_timer = 0
    
    try:
        game_running = True
        while game_running:
            current_time = (pygame.time.get_ticks() - start_time) // 1000
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game_running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        if ghost_manager.learning_ghost:
                            ghost_manager.save_learning_data()
                        grid, target_pos, pacman_pos, pacman_path, status, score, start_time, game_number, game_over, ghost_manager = reset_game()
                        restart_timer = 0
                    elif event.key == pygame.K_s:
                        if ghost_manager.learning_ghost:
                            ghost_manager.save_learning_data()
                        start_from_saved = not start_from_saved
                        logging.info(f"Toggled: Start from saved data is now {'ON' if start_from_saved else 'OFF'}")
                        grid, target_pos, pacman_pos, pacman_path, status, score, start_time, game_number, game_over, ghost_manager = reset_game()
                        restart_timer = 0
                    elif event.key == pygame.K_F1:
                        ghost_manager.switch_config({"A_STAR_GHOST": True, "LEARNING_GHOST": False})
                        reset_game()

                    elif event.key == pygame.K_F2:
                        ghost_manager.switch_config({"A_STAR_GHOST": False, "LEARNING_GHOST": True}, start_from_saved=False)
                        reset_game()
                    elif event.key == pygame.K_F3:
                        ghost_manager.switch_config(
                            {"A_STAR_GHOST": False, "LEARNING_GHOST": True}, 
                            start_from_saved=True  # loads from latest saved Q-table
                        )
                        reset_game()
                    elif event.key == pygame.K_UP:
                        game_speed = min(20, game_speed + 1)
                    elif event.key == pygame.K_DOWN:
                        game_speed = max(3, game_speed - 1)

            if game_over:
                restart_timer += clock.get_time()
                if restart_timer >= 2000:
                    grid, target_pos, pacman_pos, pacman_path, status, score, start_time, game_number, game_over, ghost_manager = reset_game()
                    restart_timer = 0
            
            if not game_over:
                if current_time >= 40:
                    logging.info("40 seconds elapsed. Restarting game.")
                    ghost_wins += 1
                    game_over = True
                    continue

                if status != "Running":
                    status = "Running"
                    
                move_counter += 1
                
                if move_counter % 2 == 0 and pacman_pos != target_pos:
                    next_pos, new_path = get_pacman_move(grid, pacman_pos, target_pos, ghost_manager.get_positions())
                    if next_pos != pacman_pos:
                        pacman_pos = next_pos
                        pacman_path = new_path
                        score += 1
                    
                if pacman_pos == target_pos:
                    status = "Target Reached! +100"
                    score += 100
                    pacman_wins += 1
                    # Give reward to the learning ghost if it exists
                    learning_ghost_pos = get_learning_ghost_pos(ghost_manager)
                    if ghost_manager.learning_ghost and len(ghost_manager.get_positions()) > 1:
                        ghost_manager.learning_ghost.give_reward(
                            learning_ghost_pos, 
                            pacman_pos, 
                            learning_ghost_pos, 
                            target_pos, 
                            final_reward=-500
                        )
                        ghost_manager.save_learning_data()
                    game_over = True
                
                ghost_manager.update(grid, pacman_pos, target_pos, move_counter, game_over)
                
                if ghost_manager.check_collision(pacman_pos):
                    status = "Ghost Caught You! -50"
                    score = max(0, score - 50)
                    ghost_wins += 1
                    # Give reward to the learning ghost if it exists
                    if ghost_manager.learning_ghost and len(ghost_manager.get_positions()) > 1:
                        ghost_manager.learning_ghost.give_reward(
                            ghost_manager.get_positions()[1], 
                            pacman_pos, 
                            ghost_manager.get_positions()[1], 
                            target_pos,
                            final_reward=-500
                        )
                        ghost_manager.save_learning_data()
                    game_over = True

            draw_grid(screen, grid)
            draw_path(screen, pacman_path)
            draw_pacman(screen, pacman_pos)
            
            ghost_manager.draw(screen)
            
            learning_iterations = ghost_manager.learning_ghost.iteration_count if ghost_manager.learning_ghost else 0
            
            draw_info(screen, status, len(pacman_path) if pacman_path else 0, score, current_time, 
                        ghost_manager.get_algorithms(), game_number, pacman_wins, ghost_wins, start_from_saved, ghost_config, learning_iterations, current_time, game_speed)
            
            pygame.display.flip()
            clock.tick(game_speed)
    
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}", exc_info=True)
    finally:
        if ghost_manager.learning_ghost:
            ghost_manager.save_learning_data()
        pygame.quit()
        sys.exit()
        
def get_learning_ghost_pos(ghost_manager):
    if not ghost_manager.learning_ghost:
        return None
    
    learning_ghost_idx = 0
    if ghost_manager.ghost_config["A_STAR_GHOST"]:
        learning_ghost_idx = 1
        
    if len(ghost_manager.get_positions()) > learning_ghost_idx:
        return ghost_manager.get_positions()[learning_ghost_idx]
    return None

if __name__ == "__main__":
    main()