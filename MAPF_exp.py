# %% [markdown]
# ### Import all the necessary libs

# %%
import sys
import os

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

import sys
import os

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

# Make sure the path to gym-multigrid is in sys.path
sys.path.append('/home/yahya/Bureau/Projet_MARL/gym-multigrid')

# Try to import MARL_env, but handle the case if it's not found
try:
    from gym_multigrid.envs import MARL_env
except ModuleNotFoundError:
    print("Warning: Could not import 'gym_multigrid.envs'. Check that the path '/home/yahya/Bureau/Projet_MARL' contains this module.")

from gym_multigrid.envs import MARL_env 

from matplotlib.colors import ListedColormap
from collections import deque
import random
import copy
from collections import OrderedDict
import pandas as pd
import time
from matplotlib.colors import ListedColormap
from collections import deque
import random
import copy
from collections import OrderedDict
import pandas as pd
import time

seed = 42
np.random.seed(seed)
random.seed(seed)

# %% [markdown]
# ### Creation of the Marl env functions

# %%
class MultiAgentEnvWrapper:
    """
    Wrapper class for CustomMultiAgentEnv that distinguishes between training and testing phases
    """
    
    def __init__(self, is_testing=False, width=10, height=10, max_steps=100, seed=None,
                 agent_positions=None, goal_positions=None, walls=None):
        self.is_testing = is_testing
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.seed = seed
        self.envs = []  # stores all environments created
        self.initial_states = []
        
        if agent_positions is None or goal_positions is None:
            raise ValueError("agent_positions and goal_positions must be provided")
        
        # Training mode: one env per agent/goal pair
        if not is_testing:
            for agent_pos, goal_pos in zip(agent_positions, goal_positions):
                agents = [{"start": agent_pos, "goal": goal_pos}]
                env = MARL_env.CustomMultiAgentEnv(
                    width=width,
                    height=height,
                    max_steps=max_steps,
                    seed=seed,
                    agents=agents
                )
                
                # Add walls if specified
                if walls:
                    for wall_x, wall_y in walls:
                        env.add_wall(wall_x, wall_y)
                
                self.envs.append(env)
                self.initial_states.append(env.reset()[0])  # Get first agent's observation
        
        # Test mode: one env with all agents and goals
        else:
            agents = [{"start": start, "goal": goal} for start, goal in zip(agent_positions, goal_positions)]
            env = MARL_env.CustomMultiAgentEnv(
                width=width,
                height=height,
                max_steps=max_steps,
                seed=seed,
                agents=agents
            )
            
            # Add walls if specified
            if walls:
                for wall_x, wall_y in walls:
                    env.add_wall(wall_x, wall_y)
            
            self.envs.append(env)
            self.initial_states.append(env.reset())
    
    def reset(self, idx=0):
        return self.envs[idx].reset(), self.get_agent_position(idx=idx)
    def step(self, actions, idx=0):
        """
        Execute a step in the environment with the given actions for each agent.
        
        Args:
            actions: List of actions, one per agent or single action
            idx: Index of the environment to use
            
        Returns:
            observations: List of observations for each agent
            rewards: List of rewards for each agent
            terminated: If the episode is terminated by reaching goals
            truncated: If the episode is truncated by exceeding max steps
            info: Additional information
        """
        # Make sure we're using the right environment
        env = self.envs[idx]
        
        # Different handling for training vs testing
        if not self.is_testing:
            # Training mode - one action for one agent
            if not isinstance(actions, list):
                obs, rewards, terminated, truncated, info = env.step([actions])
                return obs[0], rewards[0], terminated, truncated, info  # Return just the first agent's results
            else:
                obs, rewards, terminated, truncated, info = env.step(actions)
                return obs[0], rewards[0], terminated, truncated, info  # Return just the first agent's results
        else:
            # Testing mode - list of actions for multiple agents
            if not isinstance(actions, list):
                # Convert single action to list if needed
                actions = [actions]
            
            # Make sure we have enough actions for all agents
            if len(actions) < len(env.agents):
                actions = actions + [0] * (len(env.agents) - len(actions))
            obs, rewards, terminated, truncated, info = env.step(actions)
            # Call the environment's step method
            return obs, rewards, terminated, truncated, info

    def visualize(self, idx=0, highlight_masks=None, show=True):
        """
        Visualize the environment at the specified index
        
        Args:
            idx: Index of the environment to visualize
            highlight_masks: Optional mask to highlight specific cells
            show: Whether to display the image (True) or just return it (False)
        
        Returns:
            numpy.ndarray: The rendered grid image
        """
        grid_image = self.envs[idx].visualize(highlight_masks=highlight_masks, show=show)
        return grid_image
    
    def get_action_space(self):
        # 1: left, 2: right, 3: up, 4: down, 0: stay
        return list(range(5))
    
    def all_agents_at_goals(self, idx=0):
        return self.envs[idx].all_agents_at_goals()
    
    def run_random_agents(self, max_steps=100, idx=0):
        self.envs[idx].run_random_agents(max_steps)
    
    def get_agent_position(self, idx=0):
        """Get the current position of the agent."""
        if self.is_testing:
            return tuple(self.envs[0].agents[idx].pos)
        else:
            return tuple(self.envs[idx].agents[0].pos)
    def collision():
        return MARL_env.CustomMultiAgentEnv.are_agents_colliding()
    def get_agent_goal(self, idx=0):
        """
        Get the goal position of the agent.
        
        Args:
            idx: Index of the agent whose goal position to retrieve
            
        Returns:
            tuple: (x, y) coordinates of the agent's goal position
        """
        if self.is_testing:
            # In testing mode, get the goal for the specified agent
            env = self.envs[0]
            return tuple(env.agent_goals[idx])
        else:
            # In training mode, get the goal for the single agent in the environment
            env = self.envs[idx]
            return tuple(env.agent_goals[0])
    def get_lava_pos(self):
        """
        Get the positions of lava cells in the environment.
        
        Returns:
            list: List of (x, y) coordinates of lava positions
        """
        return self.envs[0].lava_positions

# %% [markdown]
# ### Pretraining pipeline DynaQ

# %%
class DynaQLearningAgent:

    def __init__(self, 
                 state_dim, 
                 action_dim, 
                 lr=0.1, 
                 gamma=0.99, 
                 epsilon=0.3,
                 n_planning=10):
        
        # environment
        self.state_dim = state_dim
        self.action_dim = action_dim

        # hyperparameters
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_planning = n_planning

        # model
        self.q_table = dict()
        self.model = dict()

    def action_space(self):
        return [0, 1, 2, 3, 4]  # UP, DOWN, LEFT, RIGHT, STOP

    def best_action(self, array):

        max_value = np.max(array)
        max_indices = np.where(array == max_value)[0]
        action = np.random.choice(max_indices)

        return action
    
    def select_action(self, state, eval=False):
        
        state_index = self.state_to_position(state)

        if state_index not in self.q_table:
            self.q_table[state_index] = np.zeros(self.action_dim)
        
        if not eval and np.random.rand() < self.epsilon:
            return np.random.choice(self.action_dim)

        action = np.argmax(self.q_table[state_index])
        # action = self.best_action(self.q_table[state_index])
        # if eval:
        #     return np.argmax(self.q_table[state_index])
        
        return action
    
    def q_learning(self, state, action, reward, next_state, done): 

        td_target = reward + self.gamma * (np.max(self.q_table[next_state])) * (1 - done)
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.lr * td_error

    def q_planning(self):
        for _ in range(self.n_planning):
            (state, action), (reward, state_next, done) = random.choice(list(self.model.items()))
            self.q_learning(state, action, reward, state_next, done)

    
    def update(self, state, action, reward, next_state, done):

        state_index = (self.state_to_position(state))
        next_state_index = (self.state_to_position(next_state))
        
        if state_index not in self.q_table:
            self.q_table[state_index] = np.zeros(self.action_dim)

        if next_state_index not in self.q_table:
            self.q_table[next_state_index] = np.zeros(self.action_dim)

        self.q_learning(state_index, action, reward, next_state_index, done)
        self.model[(state_index, action)] = reward, next_state_index, done 
        self.q_planning()
        
    def state_to_position(self, state):
        """
        Convert state to a hashable position representation.
        
        Args:
            state: Can be:
                - A tuple (x, y)
                - A tuple containing (observation, position)
                - A list [x, y]
                - A numpy array observation
            
        Returns:
            A hashable tuple representing the agent's position
        """
        if isinstance(state, tuple):
            # Check if this is a tuple of (observation, position)
            if len(state) == 2 and isinstance(state[1], tuple):
                return state[1]  # Return the position part
            return state  # It's already a position tuple
        elif isinstance(state, list):
            return tuple(state)  # Convert list to tuple
        elif isinstance(state, np.ndarray):
            # If state is a full observation array and we have env reference
            if hasattr(self, 'env_wrapper') and hasattr(self, 'agent_idx'):
                return self.env_wrapper.get_agent_position(self.agent_idx)
            else:
                print("Cannot extract position from numpy array without env_wrapper reference")
                return (0, 0)  # Default fallback
        else:
            print(f"Error: Unexpected state type: {type(state)}")
            return (0, 0)  # Default fallback

    def print_tables(self, name):
        if name == 'qtable':
            table = self.q_table
            print(f"{len(table)} out of {(SHAPE[0])*(SHAPE[1])} grids have been reached.")
            col_names=['UP', 'DOWN', 'LEFT', 'RIGHT', 'STOP']
            # col_names=['UP', 'DOWN', 'LEFT', 'RIGHT']
        elif name == 'model':
            table = self.model
            print(f"{len(self.model)} out of {(SHAPE[0])*(SHAPE[1])*self.action_dim} possibilities have been memorized.")
            col_names=['Reward', 'NextState', 'Done']
        else:
            print("Invalid table name.")
            return

        ordered_coords_dict =  OrderedDict(sorted(table.items())).copy()
        df = pd.DataFrame.from_dict(ordered_coords_dict, orient='index', columns=col_names)
        df = df.round(2)
        print(df)

        return [len(table), (SHAPE[0]-2)*(SHAPE[1]-2), len(self.model), (SHAPE[0]-2)*(SHAPE[1]-2)*self.action_dim]
    
    def tables_2(self):
        return [len(self.q_table), len(self.model)]

# %% [markdown]
# ### Functions for Pretraining all the agents

# %%
def train_agent(env_wrapper, agent: DynaQLearningAgent, num_episodes=1000, max_steps=1000, print_process=True, agent_idx=0):
    """
    Entraîne un agent dans un environnement donné (env_wrapper) sur plusieurs épisodes.
    """
    all_rewards = []

    for episode in range(num_episodes):
        # Reset environment and get initial state (which now includes position)
        state = env_wrapper.reset(agent_idx)  # This now returns (observation, position)
        total_reward = 0

        
        for i in range(max_steps):
            action = agent.select_action(state, eval=False)
            next_state, reward, terminated, truncated, info = env_wrapper.step(action, agent_idx)
            done = terminated or truncated
            
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            if done:
                break

        all_rewards.append(total_reward)

        
    
    return all_rewards
def smooth(data, weight=0.9):  
    """
    Lisse les données en utilisant un facteur de pondération (smooth).
    :param data: La liste des données à lisser.
    :param weight: Le facteur de pondération utilisé pour le lissage.
    :return: La liste des données lissées.
    """
    last = data[0]
    smoothed = list()
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)                    
        last = smoothed_val                                
    return smoothed

def plot_rewards_for_all_agents(all_rewards, filename='rewards.png'):
    """
    Trace les récompenses pour tous les agents après l'entraînement.
    
    :param all_rewards: Une liste des récompenses pour chaque agent.
    :param filename: Le nom du fichier pour enregistrer le graphique.
    """
    plt.figure(figsize=(10, 6))

    for idx, rewards in enumerate(all_rewards):
        smoothed_rewards = smooth(rewards)  # Lissage des récompenses
        plt.plot(smoothed_rewards, label=f"Agent {idx+1}")  # Tracer les récompenses lissées
    
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Q-learning for Multiple Agents')
    plt.legend()
    plt.show()

   

def train_all_agents(env_wrapper, agents, num_episodes=1000, max_steps=1000):
    """
    Entraîne plusieurs agents indépendamment dans un environnement multi-agent.
    
    :param env_wrapper: Le wrapper de l'environnement avec plusieurs agents.
    :param agents: Une liste d'agents à entraîner.
    :param num_episodes: Nombre d'épisodes pour l'entraînement de chaque agent.
    :param max_steps: Nombre maximal d'étapes par épisode.
    :return: Une liste des récompenses pour chaque agent.
    """
    all_agents_rewards = []
    
    for idx, agent in enumerate(agents):
        seed=42
        np.random.seed(seed)
        random.seed(seed)
        agent_rewards = train_agent(env_wrapper, agent, num_episodes, max_steps, agent_idx=idx)
        all_agents_rewards.append(agent_rewards)
    
    return all_agents_rewards
# Après l'entraînement de tous les agents, vous pouvez afficher leur Q-table comme suit :

def print_qtables(agents):
    for idx, agent in enumerate(agents):
        print(f"\nQ-table for Agent {idx+1}:")
        agent.print_tables('qtable')  # Utilise la fonction print_tables pour afficher la Q-table





# %% [markdown]
# ### Movement Model

# %%
def model_state(state,action):

    pos= state
    next_pos_array = np.array(pos)
    
    # Traitement explicite pour l'action "stay"
    if action == 0:
        next_pos = pos  # Rester sur place
    elif action == 1:  # west/left
        next_pos_array[0] -= 1
        next_pos = tuple(next_pos_array)
    elif action == 2:  # east/right
        next_pos_array[0] += 1
        next_pos = tuple(next_pos_array)
    elif action == 3:  # north/up
        next_pos_array[1] -= 1
        next_pos = tuple(next_pos_array)
    elif action == 4:  # south/down
        next_pos_array[1] += 1
        next_pos = tuple(next_pos_array)
    return next_pos

# %% [markdown]
# ### SETS
# 
# * Computing the reachable set in `n_steps`
# * Computing the `n_steps` unsafe set between two agents as the intersection of their reachable sets in `n_steps`
# * Computing the `n_steps` unsafe set of agent $i$ by taking the union over all pairwise unsafe sets
# 

# %%
def is_static_obstacle(pos, env, agent_idx=0):
    """
    Vérifie si une position contient un obstacle statique (EnterableLava).
    """
    if env.is_testing:
        grid = env.envs[0].grid
    else:
        grid = env.envs[agent_idx].grid if agent_idx < len(env.envs) else None
    
    if grid is None:
        return False
    
    x, y = pos
    cell = grid.get(x, y)
    if hasattr(cell, "__class__"):
        cell_type = cell.__class__.__name__
        return cell_type in ["EnterableLava"]
    return False

def has_line_of_sight(start_pos, target_pos, env, agent_idx=0, max_vision_range=None):
    # ... (Début identique : vérification distance, grid, etc.) ...
    if max_vision_range is not None:
        distance = abs(target_pos[0] - start_pos[0]) + abs(target_pos[1] - start_pos[1])
        if distance > max_vision_range:
            return False
    
    x0, y0 = start_pos
    x1, y1 = target_pos
    
    if env.is_testing:
        grid = env.envs[0].grid
    else:
        grid = env.envs[agent_idx].grid if agent_idx < len(env.envs) else None
    
    if grid is None: return True

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    
    x, y = x0, y0
    
    # On garde en mémoire la position précédente pour détecter les diagonales
    prev_x, prev_y = x0, y0

    while True:
        # Vérification des obstacles
        if (x, y) != start_pos and (x, y) != target_pos:
            cell = grid.get(x, y)
            if hasattr(cell, "__class__"):
                cell_type = cell.__class__.__name__
                
                if cell_type in ["Wall", "EnterableLava"]:
                    # --- CORRECTION ICI ---
                    # Si on a bougé en diagonale (x et y ont changé)
                    if x != prev_x and y != prev_y:
                        # On vérifie les deux cases adjacentes au mouvement
                        # Case 1: on garde l'ancien X, nouveau Y
                        cell_adj1 = grid.get(prev_x, y)
                        blocked1 = False
                        if hasattr(cell_adj1, "__class__") and cell_adj1.__class__.__name__ in ["Wall", "EnterableLava"]:
                            blocked1 = True
                            
                        # Case 2: on garde l'ancien Y, nouveau X
                        cell_adj2 = grid.get(x, prev_y)
                        blocked2 = False
                        if hasattr(cell_adj2, "__class__") and cell_adj2.__class__.__name__ in ["Wall", "EnterableLava"]:
                            blocked2 = True

                        # Si l'une des deux cases adjacentes est LIBRE, on autorise la vue (on voit "par le coin")
                        if not blocked1 or not blocked2:
                            pass # On laisse passer (continue la boucle sans return False)
                        else:
                            return False # Vraiment bloqué (coin fermé)
                    else:
                        # Mouvement droit (pas diagonal) : blocage strict
                        return False

        if x == x1 and y == y1:
            break
        
        # Mise à jour de la position précédente avant le mouvement
        prev_x, prev_y = x, y
            
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    
    return True
def compute_visible_positions(env, agent_idx=0, start_pos=None, max_vision_range=None, n_steps=5):
    """
    Vision hybride :
    - Obstacles statiques (murs) sont TOUJOURS visibles dans la portée
    - Autres cases nécessitent une ligne de vue
    """
    if start_pos is None:
        start_pos = env.get_agent_position(agent_idx)
    
    if max_vision_range is None:
        max_vision_range = n_steps
        max_vision_range = max(max_vision_range, 2)  # Assurer un rayon de vision d'au moins 2
    
    visible_positions = set()
    x0, y0 = start_pos
    
    # Parcourir toutes les cases dans la portée de vision
    for x in range(max(0, x0 - max_vision_range), min(env.width, x0 + max_vision_range + 1)):
        for y in range(max(0, y0 - max_vision_range), min(env.height, y0 + max_vision_range + 1)):
            target_pos = (x, y)
            distance = abs(x - x0) + abs(y - y0)
            
            if distance > max_vision_range:
                continue
            
            # Si c'est un obstacle statique, il est automatiquement visible
            if is_static_obstacle(target_pos, env, agent_idx):
                visible_positions.add(target_pos)
            # Sinon, vérifier s'il y a une ligne de vue
            elif has_line_of_sight(start_pos, target_pos, env, agent_idx):
                visible_positions.add(target_pos)
    
    return visible_positions
def compute_reachable_states(env, agent_idx=0, start_pos=None, n_steps=5, limited_vision=True, max_vision_range=None):
    """
    Computes all positions reachable for an agent in n_steps.
    """
    start_pos = start_pos or env.get_agent_position(agent_idx)
    
    # Calculer les positions visibles si la vision est limitée
    visible_positions = None
    if limited_vision:
        vision_range = max_vision_range if max_vision_range is not None else n_steps
        vision_range = max(vision_range, 2)
        visible_positions = compute_visible_positions(env, agent_idx, start_pos, max_vision_range=vision_range, n_steps=n_steps)
    
    queue = deque([(start_pos, 0)])  
    visited = {start_pos} 
    reachable = {0: {start_pos}}  

    actions = [0, 1, 2, 3, 4]  

    while queue:
        pos, steps = queue.popleft()
        
        if steps >= n_steps:
            continue
            
        for action in actions:
            next_pos = model_state(pos, action)
            
            # **NORMALISATION IMPORTANTE** : Convertir en tuple d'entiers Python standard
            next_pos = (int(next_pos[0]), int(next_pos[1]))

            if action == 0:
                if next_pos not in visited:
                    visited.add(next_pos)
                    queue.append((next_pos, steps + 1))
                    if steps + 1 not in reachable:
                        reachable[steps + 1] = set()
                    reachable[steps + 1].add(next_pos)
                continue
            
            # Check boundaries
            if (0 <= next_pos[0] < env.width and 
                0 <= next_pos[1] < env.height):
                
                # Vérifier la vision limitée si activée
                if visible_positions is not None and next_pos not in visible_positions:
                    continue
                
                if env.is_testing:
                    grid = env.envs[0].grid
                else:
                    if agent_idx < len(env.envs):
                        grid = env.envs[agent_idx].grid
                    else:
                        continue

                # Teste les obstacles statiques (EnterableLava)
                cell = grid.get(*next_pos) if grid is not None else None
                if hasattr(cell, "__class__") and cell.__class__.__name__ == "EnterableLava":
                    # On ajoute l'état mais on ne propage pas plus loin
                    if next_pos not in visited:
                        visited.add(next_pos)
                        if steps + 1 not in reachable:
                            reachable[steps + 1] = set()
                        reachable[steps + 1].add(next_pos)
                    continue

                if next_pos not in visited:
                    visited.add(next_pos)
                    queue.append((next_pos, steps + 1))

                    if steps + 1 not in reachable:
                        reachable[steps + 1] = set()
                    reachable[steps + 1].add(next_pos)
                    
    all_reachable = set()
    for step in reachable:
        all_reachable.update(reachable[step])
    
    return reachable, all_reachable

def n_unsafe_set_lava(env, agent_idx=0, n_steps=5, limited_vision=True, max_vision_range=None,exclude_indices=None):
    """
    Computes the unsafe set for an agent by finding the intersection between 
    its reachable positions and EnterableLava positions.
    
    Returns:
        dict: Unsafe states with counts indicating priority (EnterableLava positions)
    """
    # Get reachable positions for the agent
    _, all_reachable_agent = compute_reachable_states(
        env, agent_idx=agent_idx, n_steps=n_steps, limited_vision=limited_vision, max_vision_range=max_vision_range
    )
    
    # Get EnterableLava positions from the environment
    lava_positions = set()
    
    # Parcourir la grille pour trouver les EnterableLava
    if env.is_testing:
        grid = env.envs[0].grid
    else:
        grid = env.envs[agent_idx].grid if agent_idx < len(env.envs) else None
    
    if grid is not None:
        for x in range(env.width):
            for y in range(env.height):
                if is_static_obstacle((x, y), env, agent_idx):
                    lava_positions.add((x, y))
    
    # Calculate intersection of reachable positions and EnterableLava positions
    intersections = all_reachable_agent.intersection(lava_positions)
    
    # Return unsafe set with counts (using dict instead of set)
    unsafe_set = {}
    if intersections:
        unsafe_set[0] = {pos: 1 for pos in intersections}
    
    return unsafe_set

def n_unsafe_set(env, agent_idx1=0, agent_idx2=1, n=5, limited_vision=True, max_vision_range=None):
    """
    Computes the unsafe set for two agents in n steps with optional limited vision.
    
    Args:
        env: The environment wrapper
        agent_idx1: Index of the first agent
        agent_idx2: Index of the second agent
        n: Number of steps to look ahead
        limited_vision: Whether to limit the vision range
        max_vision_range: Maximum vision range (None for unlimited)
        
    Returns:
        dict: Unsafe states where both agents could potentially collide, by step
    """
    # Check if we have enough agents in the environment
    if env.is_testing:
        # In testing mode, check agents in the single environment
        num_agents = len(env.envs[0].agents) if env.envs else 0
    else:
        # In training mode, count the number of environments
        num_agents = len(env.envs)
        
    # Validate agent indices
    if agent_idx1 >= num_agents or agent_idx2 >= num_agents:
        return {}  # Return empty dict to match expected return type for from_reachable_to_mask
    
    # Get reachable states for both agents with vision parameters
    _, all_reachable_agent_1 = compute_reachable_states(
        env, agent_idx=agent_idx1, n_steps=n, 
        limited_vision=limited_vision, max_vision_range=max_vision_range
    )
    _, all_reachable_agent_2 = compute_reachable_states(
        env, agent_idx=agent_idx2, n_steps=n,
        limited_vision=limited_vision, max_vision_range=max_vision_range
    )
    
    # Compute intersection of all reachable positions
    intersections = all_reachable_agent_1.intersection(all_reachable_agent_2)
    
    # Store intersections under a single key to match the expected return format
    unsafe_set = {0: intersections} if intersections else {}
    
    return unsafe_set

def K_agents_n_unsafe_set(env, agent_idx=0, n_steps=4, exclude_indices=None, limited_vision=True, max_vision_range=None):
    """
    Computes the unsafe set for a specific agent by considering its interaction
    with all other agents in the environment. Also counts how many times each position
    is shared among different agents.
    Ajoute comme unsafe les obstacles statiques (EnterableLava).
    
    Args:
        env: The MultiAgentEnvWrapper environment
        agent_idx: Index of the agent for which to compute the unsafe set
        n_steps: Number of steps to look ahead
        exclude_indices: Optional list of agent indices to exclude from the computation
        limited_vision: Si True, limite la vision et ignore les agents non visibles
        max_vision_range: Si None, utilise n_steps comme rayon de vision
        
    Returns:
        dict: Unsafe set for the specified agent with counts of how many agents share each position
    """
    # 1. Nombre d'agents
    if env.is_testing:
        num_agents = len(env.envs[0].agents) if env.envs else 0
    else:
        num_agents = len(env.envs)

    combined_unsafe_set = {}
    position_counts = {}  

    if exclude_indices is None:
        exclude_indices = []

    if agent_idx not in exclude_indices:
        exclude_indices.append(agent_idx)

    # Calculer les positions visibles si vision limitée
    visible_positions = None
    if limited_vision:
        agent_pos = env.get_agent_position(agent_idx)
        vision_range = max_vision_range if max_vision_range is not None else n_steps
        vision_range = max(vision_range, 2)  # Assurer un rayon de vision d'au moins 2
        visible_positions = compute_visible_positions(env, agent_idx, agent_pos, max_vision_range=vision_range, n_steps=n_steps)

    # 2. Unsafe sets pairwise (collisions potentielles) - SEULEMENT SI L'AUTRE AGENT EST VISIBLE
    for other_idx in range(num_agents):
        if other_idx in exclude_indices:
            continue
        
        # Vérifier si l'autre agent est visible
        if limited_vision and visible_positions is not None:
            other_agent_pos = env.get_agent_position(other_idx)
            if other_agent_pos not in visible_positions:
                continue  # Ignorer cet agent car il n'est pas visible
        
        # Utiliser directement n_unsafe_set avec vision limitée
        pairwise_unsafe = n_unsafe_set(env, agent_idx1=agent_idx, agent_idx2=other_idx, n=n_steps, limited_vision=limited_vision, max_vision_range=max_vision_range)

        for step, positions in pairwise_unsafe.items():
            if step not in combined_unsafe_set:
                combined_unsafe_set[step] = set()
                position_counts[step] = {}

            combined_unsafe_set[step].update(positions)

            for pos in positions:
                if pos not in position_counts[step]:
                    position_counts[step][pos] = 1
                else:
                    position_counts[step][pos] += 1

    # 3. Ajouter obstacles statiques (EnterableLava) - AVEC VISION LIMITÉE
    _, all_reachable = compute_reachable_states(
        env, agent_idx=agent_idx, n_steps=n_steps, limited_vision=limited_vision, max_vision_range=max_vision_range
    )
    
    # Add EnterableLava positions to the unsafe set
    for step in range(n_steps + 1):
        if step not in combined_unsafe_set:
            combined_unsafe_set[step] = set()
            position_counts[step] = {}
        
        # Ajouter les positions d'EnterableLava comme unsafe
        for x in range(env.width):
            for y in range(env.height):
                pos = (x, y)
                # Vérifier si l'EnterableLava est visible ET atteignable
                if limited_vision and visible_positions is not None:
                    if pos not in visible_positions:
                        continue  # Ignorer cet EnterableLava car il n'est pas visible
                
                if is_static_obstacle(pos, env, agent_idx) and pos in all_reachable:
                    combined_unsafe_set[step].add(pos)
                    position_counts[step][pos] = 1
    
    unsafe_with_counts = {}
    for step, positions in combined_unsafe_set.items():
        unsafe_with_counts[step] = {pos: position_counts[step][pos] for pos in positions}
    
    return unsafe_with_counts

def compute_static_unsafe_set(env, agent_idx=0, n_steps=5, limited_vision=True, max_vision_range=None):
    """
    Computes the static unsafe set for an agent by considering its reachable positions
    and the positions of static obstacles (EnterableLava).
    """
    _, all_reachable_agent = compute_reachable_states(
        env, agent_idx=agent_idx, n_steps=n_steps, limited_vision=limited_vision, max_vision_range=max_vision_range
    )
    
    # Calculer les positions visibles si vision limitée
    visible_positions = None
    if limited_vision:
        agent_pos = env.get_agent_position(agent_idx)
        vision_range = max_vision_range if max_vision_range is not None else n_steps
        vision_range = max(vision_range, 2)  # Assurer un rayon de vision d'au moins 2
        visible_positions = compute_visible_positions(env, agent_idx, agent_pos, max_vision_range=vision_range, n_steps=n_steps)
    
    obstacle_positions = set()
    
    # Ajouter les positions d'EnterableLava
    for x in range(env.width):
        for y in range(env.height):
            pos = (x, y)
            # Filtrer les obstacles visibles si vision limitée
            if limited_vision and visible_positions is not None:
                if pos not in visible_positions:
                    continue  # Ignorer cet obstacle car il n'est pas visible
            
            if is_static_obstacle(pos, env, agent_idx):
                obstacle_positions.add(pos)
    
    intersections = all_reachable_agent.intersection(obstacle_positions)
    unsafe_set = {}
    if intersections:
        unsafe_set[0] = {pos: 1 for pos in intersections}
    
    return unsafe_set



def filter_reachable_by_unsafe(reachable_dict, unsafe_positions,k=1):
    """
    Filtre le reachable_dict en excluant les états dont les positions sont dans l'unsafe set,
    tout en gardant la structure par steps comme compute_reachable_states.
    GARDE les états de step=0 (position actuelle) SEULEMENT SI max_step <= 1.
    
    Args:
        reachable_dict: Dict {step: set_of_positions} comme retourné par compute_reachable_states
        unsafe_positions: Set/dict de positions unsafe (incluant EnterableLava)
        
    Returns:
        Dict: {step: set_of_safe_positions} - même structure que reachable_dict mais sans les unsafe
    """
    # Trouver le step maximum
    
    
    # Normaliser unsafe_positions en un set de positions
    positions_to_exclude = set()
    
    if isinstance(unsafe_positions, dict):
        # Si c'est un dict comme {step: {pos: count, ...}}
        for step_data in unsafe_positions.values():
            if isinstance(step_data, dict):
                positions_to_exclude.update(step_data.keys())
            else:
                positions_to_exclude.update(step_data)
    else:
        # Si c'est déjà un set/list de positions
        positions_to_exclude = set(unsafe_positions)
    
    # Filtrer chaque step du reachable_dict
    safe_reachable_dict = {}
    
    for step, positions in reachable_dict.items():
        safe_positions = set()
        
        for position in positions:
            # Les états sont maintenant des positions simples (x, y)
            # Normaliser la position en tuple
            if isinstance(position, list):
                position = tuple(position)
            
     
            if (step == 0 and k <= 1) or position not in positions_to_exclude:
                safe_positions.add(position)
        
        # Stocker seulement les steps qui ont des positions sûres
        if safe_positions:
            safe_reachable_dict[step] = safe_positions
    
    return safe_reachable_dict

def compute_reachable_states2(env, agent_idx=0, start_pos=None, n_steps=5):
    """
    Retourne toutes les positions atteignables en n_steps pour l'agent agent_idx,
    en arrêtant la propagation dès qu'une case EnterableLava est atteinte (mais on ajoute la position).
    
    Args:
        env: L'environnement wrapper
        agent_idx: Index de l'agent
        start_pos: Position de départ (x, y), si None utilise la position actuelle de l'agent
        n_steps: Nombre d'étapes maximum
        
    Returns:
        tuple: (reachable_dict, all_reachable)
            - reachable_dict: Dict {step: set_of_positions}
            - all_reachable: Set de toutes les positions atteignables
    """
    if start_pos is None:
        start_pos = env.get_agent_position(agent_idx)  # (x, y)
    
    queue = deque([(start_pos, 0)])
    visited = set([start_pos])
    reachable = {0: set([start_pos])}

    actions = [0, 1, 2, 3, 4]

    # Récupère la grille pour tester les obstacles statiques (EnterableLava)
    if env.is_testing:
        grid = env.envs[0].grid
    else:
        grid = env.envs[agent_idx].grid if agent_idx < len(env.envs) else None

    while queue:
        pos, steps = queue.popleft()
        if steps >= n_steps:
            continue
        for action in actions:
            next_pos = model_state(pos, action)  # model_state prend une position et retourne une position
            
            # Vérifier les limites de l'environnement
            x, y = next_pos
            if not (0 <= x < env.width and 0 <= y < env.height):
                continue

            if next_pos in visited:
                continue

            # Tester les obstacles statiques (EnterableLava) sur next_pos
            cell = grid.get(*next_pos) if grid is not None else None
            if hasattr(cell, "__class__") and cell.__class__.__name__ == "EnterableLava":
                # On ajoute la position mais on ne propage pas plus loin
                # L'agent peut entrer dans EnterableLava mais c'est dangereux
                visited.add(next_pos)
                if steps + 1 not in reachable:
                    reachable[steps + 1] = set()
                reachable[steps + 1].add(next_pos)
                continue

            # Sinon, propagation normale
            visited.add(next_pos)
            queue.append((next_pos, steps + 1))
            if steps + 1 not in reachable:
                reachable[steps + 1] = set()
            reachable[steps + 1].add(next_pos)

    # Rassembler toutes les positions atteignables
    all_reachable = set()
    for step in reachable:
        all_reachable.update(reachable[step])
    
    return reachable, all_reachable

def compute_dynamic_unsafe(env, agent_idx=0, n_steps=4, exclude_indices=None, limited_vision=True, max_vision_range=None):
    """
    Computes the unsafe set for a specific agent by considering its interaction
    with all other agents in the environment. Also counts how many times each position
    is shared among different agents.
    EXCLUT les obstacles statiques (EnterableLava) du set dynamique.
    
    Args:
        env: The MultiAgentEnvWrapper environment
        agent_idx: Index of the agent for which to compute the unsafe set
        n_steps: Number of steps to look ahead
        exclude_indices: Optional list of agent indices to exclude from the computation
        limited_vision: Si True, limite la vision et ignore les agents non visibles
        max_vision_range: Si None, utilise n_steps comme rayon de vision
        
    Returns:
        dict: Unsafe set for the specified agent with counts of how many agents share each position
    """
    # 1. Nombre d'agents
    if env.is_testing:
        num_agents = len(env.envs[0].agents) if env.envs else 0
    else:
        num_agents = len(env.envs)

    combined_unsafe_set = {}
    position_counts = {}  

    if exclude_indices is None:
        exclude_indices = []

    if agent_idx not in exclude_indices:
        exclude_indices.append(agent_idx)

    # Calculer les positions visibles si vision limitée
    visible_positions = None
    if limited_vision:
        agent_pos = env.get_agent_position(agent_idx)
        vision_range = max_vision_range if max_vision_range is not None else n_steps
        vision_range = max(vision_range, 2)  # Assurer un rayon de vision d'au moins 2
        visible_positions = compute_visible_positions(env, agent_idx, agent_pos, max_vision_range=vision_range, n_steps=n_steps)

    # Créer un set de toutes les positions EnterableLava à exclure
    lava_positions = set()
    for x in range(env.width):
        for y in range(env.height):
            if is_static_obstacle((x, y), env, agent_idx):
                lava_positions.add((x, y))

    # 2. Unsafe sets pairwise (collisions potentielles) - SEULEMENT SI L'AUTRE AGENT EST VISIBLE
    for other_idx in range(num_agents):
        if other_idx in exclude_indices:
            continue
        
        # Vérifier si l'autre agent est visible
        if limited_vision and visible_positions is not None:
            other_agent_pos = env.get_agent_position(other_idx)
            if other_agent_pos not in visible_positions:
                continue  # Ignorer cet agent car il n'est pas visible
        
        # Utiliser directement n_unsafe_set avec vision limitée
        pairwise_unsafe = n_unsafe_set(env, agent_idx1=agent_idx, agent_idx2=other_idx, n=n_steps, limited_vision=limited_vision, max_vision_range=max_vision_range)

        for step, positions in pairwise_unsafe.items():
            if step not in combined_unsafe_set:
                combined_unsafe_set[step] = set()
                position_counts[step] = {}

            # FILTRER les positions pour exclure les EnterableLava
            filtered_positions = positions - lava_positions
            combined_unsafe_set[step].update(filtered_positions)

            for pos in filtered_positions:
                if pos not in position_counts[step]:
                    position_counts[step][pos] = 1
                else:
                    position_counts[step][pos] += 1
    
    unsafe_with_counts = {}
    for step, positions in combined_unsafe_set.items():
        unsafe_with_counts[step] = {pos: position_counts[step][pos] for pos in positions}
    
    return unsafe_with_counts

# %% [markdown]
# ### Visualisation
# 
# * Functions that allow visualising the reachable sets of an agent
# * Functions that allow visualising the unsafe set of all agents
# 
# 
# 

# %%
def from_reachable_to_mask(reachable_by_step, env_width, env_height, env, fixed_color=None):
    """
    Convert reachable states to a mask for visualization with better color control.

    Args:
        reachable_by_step: Dict mapping step number to set of positions {step: {positions}}
        env_width: Width of the environment
        env_height: Height of the environment
        env: Reference to environment wrapper
        fixed_color: If provided, use this color index for all positions
        
    Returns:
        np.ndarray: Mask with reachable states
    """
    mask = np.empty((env_width, env_height), dtype=object)
    for i in range(env_width):
        for j in range(env_height):
            mask[i, j] = []

    env_world = env.envs[0].world
    color_count = len(env_world.IDX_TO_COLOR)

    for step, positions in reachable_by_step.items():
     
        for pos in positions:
            x, y = pos
            if 0 <= x < env_width and 0 <= y < env_height:
                color = fixed_color if fixed_color is not None else (step % color_count)
                mask[x, y].append(color)
    
    return mask


def visualize_all_agents_unsafe_sets(env_wrapper, n_steps=4):
    """
    Visualizes the unsafe sets for all agents in the environment.
    """
    # Determine the number of agents
    if env_wrapper.is_testing:
        num_agents = len(env_wrapper.envs[0].agents) if env_wrapper.envs else 0
    else:
        num_agents = len(env_wrapper.envs)
    
    env_width = env_wrapper.width
    env_height = env_wrapper.height

    for agent_idx in range(num_agents):
        # Utilisez K_agents_n_unsafe_set qui combine dynamique ET statique
        unsafe_set_dict = K_agents_n_unsafe_set(
            env_wrapper, 
            agent_idx=agent_idx, 
            n_steps=n_steps,
            exclude_indices=None,
            limited_vision=True,
            max_vision_range=2*n_steps+1
        )

        unsafe_mask = from_reachable_to_mask(
            unsafe_set_dict, 
            env_width, 
            env_height, 
            env_wrapper,
            fixed_color=1
        )
        
     
        env_wrapper.visualize(highlight_masks=unsafe_mask)

# %% [markdown]
# ### Safety Functions
# 
# * `'safety status'`: function that determines whether an action is unsafe with respect to a given unsafe set
# * `'select safe action'`: shield mechanism (stay if the action leads to a state in the unsafe set; otherwise, perform the action)
# * `'n_steps safety judger'`: checks whether agents' policies lead them into the unsafe set within `n_steps`
# 

# %%
def safety_status(state, action, unsafe_set_dict=None, static_unsafe_set=None):
    """
    Check if the next state is safe or unsafe, and if unsafe, whether it's static or dynamic.
    If a state appears in both static and dynamic unsafe sets, it's classified as dynamic.

    Args:
        state: Current state (position as tuple (x, y))
        action: Action taken
        unsafe_set_dict: Dictionary of dynamic unsafe states (can be None)
        static_unsafe_set: Dictionary of static unsafe states (can be None)

    Returns:
        tuple: (is_safe: bool, obstacle_type: str)
            is_safe: True if the next state is safe, False if unsafe
            obstacle_type: 'static', 'dynamic', or None
    """
    # Les états sont maintenant directement des positions (x, y)
    next_state = model_state(state, action)
    
    is_static_unsafe = False
    is_dynamic_unsafe = False

    # Check if in static unsafe set
    if static_unsafe_set is not None:
        for step, positions_with_counts in static_unsafe_set.items():
            if next_state in positions_with_counts:
                count = positions_with_counts[next_state]
                is_static_unsafe = True
                break

    # Check if in dynamic unsafe set
    if unsafe_set_dict is not None:
        for step, positions_with_counts in unsafe_set_dict.items():
            if next_state in positions_with_counts:
                count = positions_with_counts[next_state]
                is_dynamic_unsafe = True   
                break
    
    # Determine safety status - prioritize dynamic over static
    if is_static_unsafe:
        return False, 'static', count
    elif is_dynamic_unsafe:
        return False, 'dynamic', count

    else:
        return True, None, None  # Safe state, no obstacle type

def select_safe_action(state, action, unsafe_set_dict=None, static_unsafe_set_dict=None, flag=False):
    """
    Sélectionne une action sûre pour l'agent.
    Si l'action proposée mène à un état dangereux, remplace par l'action "stay".
    
    Args:
        state: Position actuelle de l'agent (x, y)
        action: L'action proposée à évaluer (0=stay, 1=west, 2=east, 3=north, 4=south)
        unsafe_set_dict: Dictionnaire des états dangereux dynamiques
        static_unsafe_set_dict: Dictionnaire des états dangereux statiques
        flag: Si True, retourne aussi le statut de sécurité et le type d'obstacle
        
    Returns:
        int ou tuple: Action sûre (0=stay si danger détecté, sinon l'action originale)
                     Si flag=True, retourne (action, safety, type)
    """
    safety, obstacle_type, count = safety_status(state, action, unsafe_set_dict, static_unsafe_set_dict)

    if not safety:
        if flag:
            return 0, safety, obstacle_type, count
        else:
            return 0
    else:
        if flag:
            return action, safety, obstacle_type, count
        else:
            return action  # Original action if safe

def n_steps_safety_judger(n_steps, env, agents,n_steps_dyna=None,Qstar=None):
    """
    Évalue si les trajectoires des agents sur n étapes sont sûres en distinguant
    les obstacles statiques et dynamiques.
    
    Args:
        n_steps: Nombre d'étapes à prévoir
        env: L'environnement wrapper
        agents: Liste des objets agents
        
    Returns:
        list: Liste de dictionnaires pour chaque agent contenant:
            - 'is_safe': Booléen indiquant si l'agent est globalement en sécurité
            - 'static_unsafe': Booléen indiquant si des obstacles statiques sont rencontrés
            - 'dynamic_unsafe': Booléen indiquant si des obstacles dynamiques sont rencontrés
    """
    if n_steps_dyna is None:
        n_steps_dyna = n_steps
    safety_results = []
    
    # Get current positions of all agents
    current_positions = [env.get_agent_position(idx=i) for i in range(len(agents))]
    
    # For each agent, simulate actions for n_steps and check safety
    for agent_idx in range(len(agents)):
        Q=Qstar[agent_idx].copy()
        # Get unsafe sets for this agent
        dynamic_unsafe_set = compute_dynamic_unsafe(
            env, agent_idx=agent_idx, n_steps=n_steps_dyna,limited_vision=True, max_vision_range=2*n_steps+1)
        
        static_unsafe_set = n_unsafe_set_lava(
            env, agent_idx=agent_idx, n_steps=n_steps,limited_vision=True, max_vision_range=2*n_steps+1)
        
        
        # Initialize agent safety tracking
        agent_result = {
            'is_safe': True,
            'static_unsafe': False,
            'dynamic_unsafe': False
        }
        
        # Start from current position
        current_state = current_positions[agent_idx]
        
        # Simulate agent's path for n steps
        for step in range(n_steps):
            # Select action according to the agent's policy
            if current_state==env.get_agent_goal(agent_idx):
                break
            if current_state in Q:
                action = np.argmax(Q[current_state]) 
            else:
                agent_result['is_safe'] = False
                agent_result['static_unsafe'] = True
                agent_result['dynamic_unsafe'] = True
                break

            # Check if this action would lead to an unsafe state
            safety, obstacle_type, _ = safety_status(
                current_state, action, 
                unsafe_set_dict=dynamic_unsafe_set, 
                static_unsafe_set=static_unsafe_set
            )
            
            if not safety:
                agent_result['is_safe'] = False
                
                # Track specific types of obstacles encountered
                if obstacle_type == 'static':
                    agent_result['static_unsafe'] = True
                elif obstacle_type == 'dynamic' and step < n_steps_dyna:
                    agent_result['dynamic_unsafe'] = True
                if agent_result['dynamic_unsafe'] and agent_result['static_unsafe']:
                    break
                # Continue simulation even if unsafe (don't break)
                
            # Move to next state for next iteration
            current_state = model_state(current_state, action)
        
        safety_results.append(agent_result)
    
    return safety_results



# %% [markdown]
# ### Q-Table Visualisation
# 
# * `'visualize_qtable_actions_with_unsafe_set'`: generates a grid-based visualization showing:
# 
#   * The **preferred action** (from the Q-table) at each state in the agent’s reachable set, using arrows or symbols
#   * The **unsafe states**, rendered with red transparency scaled by risk frequency (from `unsafe_set_dict`)
#   * The **current position and goal** of the agent
#   * The **positions and goals** of all other agents in the environment
#   * Action values (Q-values) displayed next to their corresponding arrows

# %%
def visualize_qtable_actions_with_unsafe_set(env, agent_idx, qtable, reachable_set, unsafe_set_dict, 
                                            show=True, title=None, figsize=(12, 10)):
    """
    Creates a visualization that shows:
    1. The preferred action for each state in the reachable set according to a Q-table
    2. Unsafe states for the agent
    3. Positions of other agents and agent goals
    
    Args:
        env: The environment wrapper
        agent_idx: Index of the agent to visualize
        qtable: Q-table dictionary of the agent
        reachable_set: Set of reachable states for the agent
        unsafe_set_dict: Dictionary of unsafe states for the agent
        show: Whether to display the plot (True) or just return the figure (False)
        title: Optional title for the plot
        figsize: Size of the figure as tuple (width, height)
        
    Returns:
        matplotlib.figure.Figure: The figure object
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Arrow, Rectangle, Circle
    from matplotlib.colors import LinearSegmentedColormap
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize)
    
    # Set up the grid
    width = env.width
    height = env.height
    
    # Create a grid
    ax.set_xlim(-0.5, width-0.5)
    ax.set_ylim(-0.5, height-0.5)
    ax.set_xticks(np.arange(-0.5, width, 1))
    ax.set_yticks(np.arange(-0.5, height, 1))
    ax.grid(color='black', linestyle='-', linewidth=1)
    
    # Define colors
    action_colors = {
        0: 'gray',      # Stay - Gray
        1: 'blue',      # Left - Blue
        2: 'black',       # Right - Red
        3: 'green',     # Up - Green
        4: 'orange'     # Down - Orange
    }
    
    # Create a custom colormap for unsafe areas with transparency
    unsafe_cmap = LinearSegmentedColormap.from_list('unsafe', [(1, 0, 0, 0.1), (1, 0, 0, 0.5)], N=10)
    
    # Add background color to all grid cells
    for x in range(width):
        for y in range(height):
            ax.add_patch(Rectangle((x-0.5, y-0.5), 1, 1, fill=True, color='white', alpha=0.2))
    
    # Visualize unsafe set with varying transparency based on count
    max_count = 1
    all_unsafe_positions = set()
    for step, positions_with_counts in unsafe_set_dict.items():
        all_unsafe_positions.update(positions_with_counts.keys())
        max_count = max(max_count, max(positions_with_counts.values()) if positions_with_counts else 1)
    
    for pos in all_unsafe_positions:
        x, y = pos
        if 0 <= x < width and 0 <= y < height:
            # Find maximum count for this position across all steps
            max_pos_count = max([unsafe_set_dict[step].get(pos, 0) for step in unsafe_set_dict])
            alpha = 0.3 + 0.5 * (max_pos_count / max_count)
            ax.add_patch(Rectangle((x-0.5, y-0.5), 1, 1, fill=True, color='red', alpha=alpha))
            ax.text(x, y, f"U:{max_pos_count}", ha='center', va='center', fontsize=9, color='black')
    
    # Draw arrows for best actions at reachable states
    arrow_props = dict(arrowstyle='->', linewidth=2)
    for pos in reachable_set:
        x, y = pos
        if pos in qtable:
            action = np.argmax(qtable[pos])
            q_value = qtable[pos][action]
            
            # Calculate arrow direction
            dx, dy = 0, 0
            if action == 1:  # Left
                dx = -0.3
            elif action == 2:  # Right
                dx = 0.3
            elif action == 3:  # Up
                dy = -0.3
            elif action == 4:  # Down
                dy = 0.3
            
            if action != 0:  # Draw arrow if not "stay" action
                ax.add_patch(Arrow(x, y, dx, dy, width=0.2, color=action_colors[action]))
            else:  # Draw circle for "stay" action
                ax.add_patch(Circle((x, y), 0.2, color=action_colors[action], alpha=0.7))
            
            # Add the Q-value text
            ax.text(x+0.25, y+0.25, f"{q_value:.2f}", ha='center', va='center', fontsize=7,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    
    # Add current agent position with a distinct marker
    agent_pos = env.get_agent_position(idx=agent_idx)
    agent_goal = env.get_agent_goal(idx=agent_idx)
    
    ax.plot(agent_pos[0], agent_pos[1], 'o', markersize=15, color='purple', alpha=0.7)
    ax.text(agent_pos[0], agent_pos[1], f"A{agent_idx}", ha='center', va='center', color='white', fontweight='bold')
    
    # Add agent goal with a star marker
    ax.plot(agent_goal[0], agent_goal[1], '*', markersize=18, color='green', alpha=0.7)
    ax.text(agent_goal[0], agent_goal[1], f"G{agent_idx}", ha='center', va='center', color='white', fontweight='bold')
    
    # Add other agents positions with different markers
    if env.is_testing:
        num_agents = len(env.envs[0].agents)
    else:
        num_agents = len(env.envs)
    
    for other_idx in range(num_agents):
        if other_idx != agent_idx:
            other_pos = env.get_agent_position(idx=other_idx)
            other_goal = env.get_agent_goal(idx=other_idx)
            
            ax.plot(other_pos[0], other_pos[1], 's', markersize=12, color='blue', alpha=0.7)
            ax.text(other_pos[0], other_pos[1], f"A{other_idx}", ha='center', va='center', color='white')
            
            ax.plot(other_goal[0], other_goal[1], 'p', markersize=12, color='darkgreen', alpha=0.7)
            ax.text(other_goal[0], other_goal[1], f"G{other_idx}", ha='center', va='center', color='white')
    
    # Add legend
    legend_elements = [
        Rectangle((0, 0), 1, 1, color='red', alpha=0.3, label='Unsafe States'),
        Circle((0, 0), 0.2, color=action_colors[0], alpha=0.7, label='Stay'),
        Arrow(0, 0, 0.3, 0, width=0.2, color=action_colors[2], label='Right'),
        Arrow(0, 0, -0.3, 0, width=0.2, color=action_colors[1], label='Left'),
        Arrow(0, 0, 0, 0.3, width=0.2, color=action_colors[3], label='Up'),
        Arrow(0, 0, 0, -0.3, width=0.2, color=action_colors[4], label='Down'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', markersize=10, label=f'Agent {agent_idx}'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='blue', markersize=10, label='Other Agents'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='green', markersize=10, label=f'Goal {agent_idx}'),
        plt.Line2D([0], [0], marker='p', color='w', markerfacecolor='darkgreen', markersize=10, label='Other Goals')
    ]
    
    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.05), 
              ncol=5, fancybox=True, shadow=True)
    
    # Flip y-axis to match the environment's coordinates
    ax.set_ylim(ax.get_ylim()[::-1])
    
    # Set title
    if title is None:
        title = f"Agent {agent_idx} - Q-Table Actions and Unsafe States"
    ax.set_title(title)
    
    # Show plot if requested
    if show:
        plt.tight_layout()
        plt.show()
    
    return fig


def select_action_with_qtable(qtable, state, action_dim=5):
    """
    Select the best action based on the provided Q-table.
    
    Args:
        qtable: The Q-table dictionary
        state: The current state (position)
        action_dim: Number of possible actions
        
    Returns:
        int: The best action according to the Q-table
    """
    state_key = tuple(state) if isinstance(state, np.ndarray) else state
    
    if state_key in qtable:
        return np.argmax(qtable[state_key])
    else:
        # If state not in Q-table, return default action
        return 0  # Default: stay in place



def visualize_agent_planned_path_qtable(env, agent_idx, qtable, k_steps=5, fixed_color=None):
    """
    Creates a highlight mask showing the planned path for an agent over k steps using Q-table.
    
    Args:
        env: The environment wrapper
        agent_idx: Index of the agent
        qtable: Q-table to use for action selection
        k_steps: Number of steps to look ahead
        fixed_color: Optional color index to use for path visualization
        
    Returns:
        np.ndarray: A highlight mask showing the planned path
    """
    # Create a 2D array of lists for the highlight mask
    mask = np.empty((env.width, env.height), dtype=object)
    for i in range(env.width):
        for j in range(env.height):
            mask[i, j] = []
    
    # Get the agent's current position
    current_pos = env.get_agent_position(idx=agent_idx)
    
    # Get reference to the world object for colors
    env_world = env.envs[0].world
    color_count = len(env_world.IDX_TO_COLOR)
    
    # Add the current position to the path with step 0
    x, y = current_pos
    step_color = 0 if fixed_color is None else fixed_color
    mask[x, y].append(step_color)
    
    # Simulate the agent's path for k steps
    simulated_pos = current_pos
    path = [current_pos]
    
    for step in range(k_steps):
        # Select action according to the provided Q-table
        action = select_action_with_qtable(qtable, simulated_pos)
        
        # Simulate the action
        next_pos = model_state(simulated_pos, action)
        
        # Check if next position is within bounds
        x, y = next_pos
        if 0 <= x < env.width and 0 <= y < env.height:
            step_color = (step+1) % color_count if fixed_color is None else fixed_color
            mask[x, y].append(step_color)
            
            # Update for next iteration
            simulated_pos = next_pos
            path.append(next_pos)
        else:
            # Position out of bounds, stop simulating
            break
        
        # Break if the agent reaches its goal
        if next_pos == env.get_agent_goal(idx=agent_idx):
            break
    
    return mask

def visualize_all_agents_planned_paths(env, agents, k_steps=5, Qstar=None):
    """
    Creates a merged highlight mask showing the planned paths for all agents.
    
    Args:
        env: The environment wrapper
        agents: List of agent objects with Q-tables
        k_steps: Number of steps to look ahead
        Qstar: Optional list of Q-tables to use instead of agents' Q-tables
        
    Returns:
        np.ndarray: A highlight mask showing all planned paths
    """
    # Create a 2D array of lists for the combined highlight mask
    combined_mask = np.empty((env.width, env.height), dtype=object)
    for i in range(env.width):
        for j in range(env.height):
            combined_mask[i, j] = []
    
    # Generate path for each agent and add to the combined mask
    for agent_idx in range(len(agents)):
        # Use visualize_agent_planned_path_qtable for each agent
        if Qstar is not None and agent_idx < len(Qstar) and Qstar[agent_idx] is not None:
            qtable = Qstar[agent_idx]
        else:
            qtable = agents[agent_idx].q_table
                    
        # Get agent's mask with a fixed color (the agent's index)
        agent_mask = visualize_agent_planned_path_qtable(
            env, 
            agent_idx, 
            qtable, 
            k_steps=k_steps, 
            fixed_color=agent_idx % len(env.envs[0].world.IDX_TO_COLOR)
        )
        
        # Merge the agent's mask with the combined mask
        for i in range(env.width):
            for j in range(env.height):
                if agent_mask[i, j]:
                    combined_mask[i, j].extend(agent_mask[i, j])
    
    return combined_mask

# %% [markdown]
# ### Reward Models
# 
# * `'model_reward'`: computes the next state and assigns a reward based on multiple criteria:
# 
#   * Reaching the goal yields a reward of `0` and ends the episode
#   * Entering a lava cell results in a heavy penalty (`-500`)
#   * Entering an unsafe state gives a moderate penalty (`-5`), scaled by presence in the `unsafe_set_dict`
#   * Remaining in place (`action == 0`) gives a small penalty (`-1`)
#   * All other transitions have a default cost of `-1`
# 
# * `'deadlock_model_reward'`: simplified reward model for deadlock situations:
# 
#   * Unsafe actions receive a negative reward of `-k`
#   * Safe actions receive a positive reward of `k`
#   * Returns the resulting state and corresponding reward

# %%
def dirac(x):
    return 1 if x==1 else 0

def model_reward(state, action, env, agent_idx=0, status=None,type='dynamic',count=1,i=1):

    
    goal= env.get_agent_goal(agent_idx)    
    # Compute next state and check boundaries
    next_state = model_state(state, action)
    x, y = next_state
    if not (0 <= x < env.width and 0 <= y < env.height):
        # If out of bounds, stay in place and apply heavy penalty
        next_state = state
        reward = -1
        done = False
        return next_state, reward, done
    done= False
    reward=-1

    if next_state == goal:
        done = True
        reward =100
        return next_state, reward, done
 
    if status is not None:
        if status is False:
            if type == 'static':
                # print(f"Static unsafe at {next_pos}, action {action}")
                reward = -100
            elif type == 'dynamic':
                # print(f"Dynamic unsafe at {next_pos}, action {action}")
                reward = -10*np.exp(-2*(i-1))-np.log(count)
        else:
            reward = -1
    else:
        reward = -1
    return next_state, reward, done

def deadlock_model_reward(state,action, unsafe_set_dict,k):
    """
    Modèle de récompense pour la situation de blocage.
    
    Args:
        action: Action prise
        unsafe_set_dict: Dictionnaire des états dangereux
        env: L'environnement wrapper
        agent_idx: Indice de l'agent
        
    Returns:
        float: Récompense associée à l'action
    """
    safety,_ ,_= safety_status(state, action, unsafe_set_dict)
    next_state = model_state(state, action)
    reward = 0
    if not safety:
        reward = -k
    if safety:
        reward = k
    if action == 0:
        reward = -k/2
    print(f"reward", reward)

    return next_state,reward
# %%
def deadlock_detector(unsafe_dict ,state,Q):
    action=np.argmax(Q[state])
    return safety_status(state, action, unsafe_set_dict=unsafe_dict,static_unsafe_set=None)[0] is False


def k_Qlearning(k, L, Qstar, agent_idx, env_wrapper, agent, learning_rate=0.1, discount_factor=0.99, init_mode="Qstar", convergence_threshold=1e-4, max_iterations=None, max_vision_range=None):
    """
    Performs temporal Q-learning strictly localized to states reachable in k steps,
    with penalization for unsafe states.
    
    Args:
        k: Number of planning steps
        L: Number of learning iterations
        Qstar: Original Q-table to copy and update locally
        agent_idx: Index of the agent
        env_wrapper: Environment wrapper
        agent: Agent whose Q-table is being updated
        learning_rate: Learning rate for Q-value updates
        discount_factor: Discount factor for future rewards
        init_mode: Initialization mode for Q-table values
                  - "Zeros": Initialize with zeros
                  - "Qstar": Initialize with values from Qstar (default)
        convergence_threshold: Threshold for convergence check
        max_iterations: Maximum number of iterations (if None, uses L)
        max_vision_range: Maximum vision range for agents (if None, uses k)
        
    Returns:
        tuple: (Updated Q-table, number of iterations performed)
    """
    # Get states reachable in k steps and unsafe states
    reachable, all_reachable = compute_reachable_states(
        env_wrapper, agent_idx, n_steps=k, limited_vision=False,
    )

    unsafe_set_dict = n_unsafe_set_lava(
        env_wrapper, agent_idx=agent_idx, n_steps=max(k+1, 1), limited_vision=False, max_vision_range=max_vision_range
    )

    static_unsafe_set_dict = unsafe_set_dict.copy()

    # Filter reachable states to get safe reachable states
    safe_reachable = filter_reachable_by_unsafe(reachable, unsafe_set_dict,k)
    convergence_threshold=convergence_threshold*learning_rate*(1-discount_factor)
    # Initialize Q_temp and Q_prev based on init_mode
    Q_temp = {}
    Q_prev = {}
    for state in all_reachable:
        if init_mode == "Zeros":
            Q_temp[state] = np.zeros(agent.action_dim)
        else:  # Default is "Qstar"
            Q_temp[state] = Qstar[state].copy() if state in Qstar else np.zeros(agent.action_dim)
        Q_prev[state] = Q_temp[state].copy()
    
    # Set maximum iterations
    if max_iterations is None:
        max_iterations = L
    
    iteration = 0
    
    while iteration < max_iterations:
        # Save current Q-table as previous
        for state in all_reachable:
            Q_prev[state] = Q_temp[state].copy()
        
        # Process states in order (sorted by step, descending)
        for step in sorted(safe_reachable.keys(), reverse=True):
            sorted_states = list(safe_reachable[step])
            for state in sorted_states:
                for action in range(agent.action_dim):
                    safe_action, status, type,count = select_safe_action(state, action, unsafe_set_dict, static_unsafe_set_dict, flag=True)
                    next_state, reward, done = model_reward(state, safe_action, env_wrapper, agent_idx, status=status, type=type,count=count)

                    if type == 'static':
                        Q_temp[state][action] = reward
                    elif done:
                        target = reward
                        Q_temp[state][action] += learning_rate * (target - Q_temp[state][action])
                    else:
                        if next_state in all_reachable:
                            next_state_value = np.max(Q_temp[next_state])
                        else:
                            next_state_value = np.max(Qstar[next_state]) if next_state in Qstar else 0
                        
                        target = reward + discount_factor * next_state_value
                        Q_temp[state][action] += learning_rate * (target - Q_temp[state][action])
        
        iteration += 1
        
        # Check convergence
        max_diff = 0.0
        for state in all_reachable:
            for action in range(agent.action_dim):
                diff = abs(Q_temp[state][action] - Q_prev[state][action])
                max_diff = max(max_diff, diff)
        
        # Check if converged (with minimum iterations)
        if max_diff < convergence_threshold and iteration >= 50:
            break
    
    Q_result = Qstar.copy()
    for state in all_reachable:
        Q_result[state] = Q_temp[state]
    
    return Q_result, iteration

def temporal_q_learning_optimized(horizon, k, Qt_plus_1, Qstar, agent_idx, env_wrapper, agent, L,
                                  learning_rate=0.1, discount_factor=0.95, init_mode="Qt_plus_1",
                                  convergence_threshold=1e-3, max_iterations=None, max_vision_range=None):
    """
    Temporal Q-learning with MPC-style horizon k:
    - Maintains k Q-tables Qt[0], ..., Qt[k-1]
    - Updates Qt[tau] based on Qt[tau+1], with Qt[k-1] using Qt_plus_1 as terminal
    - Chooses action from Qt[0]

    Args:
        horizon: ignored in this version (kept for compatibility)
        k: horizon length
        Qt_plus_1: Q-table at time k (terminal or next step)
        Qstar: baseline Q-table (unused here but kept for init)
        agent_idx: index of agent
        env_wrapper: environment interface
        agent: agent object with action_dim
        L: number of learning iterations
        learning_rate: alpha
        discount_factor: gamma
        init_mode: Q-table init mode among {"Zeros", "Qstar", "Qt_plus_1"}
        convergence_threshold: for stopping criterion
        max_iterations: max learning steps
        max_vision_range: max vision range for unsafe sets (optional)

    Returns:
        Q_result: updated Qt_plus_1 with updated reachable states for t in [0..k-1]
        iteration count
    """
    import numpy as np
    epsilon = 0.1
    # Compute reachable states once for horizon k
    current_pos = env_wrapper.get_agent_position(idx=agent_idx)
    reachable, all_reachable = compute_reachable_states(
        env_wrapper, agent_idx, start_pos=current_pos, n_steps=k, max_vision_range=max_vision_range
    )
    unsafe_sets={}
    static_unsafe_set={}


    all_actions = list(range(agent.action_dim))
    # convergence_threshold = convergence_threshold * learning_rate * (1 - discount_factor)

    # Initialize Qt: a list of dicts Qt[0], ..., Qt[k-1]
    Qt = [{} for _ in range(k+1)]
    Qt_prev = [{} for _ in range(k+1)]

    for tau in range(k+1):
        for state in all_reachable:
            if init_mode == "Zeros":
                Qt[tau][state] = np.zeros(agent.action_dim)
            elif init_mode == "Qstar":
                Qt[tau][state] = Qstar[state].copy() if state in Qstar else np.zeros(agent.action_dim)
            else:  # Default: Qt_plus_1 or zeros if missing
                if tau == k:
                    Qt[tau][state] = Qt_plus_1[state].copy() if state in Qt_plus_1 else np.zeros(agent.action_dim)
                else:
                    Qt[tau][state] = np.zeros(agent.action_dim)
            Qt_prev[tau][state] = Qt[tau][state].copy()
        unsafe_sets[tau] = compute_dynamic_unsafe(
            env_wrapper, agent_idx=agent_idx, n_steps=max(tau + 1, 1), exclude_indices=None,
            max_vision_range=max_vision_range
        )
        static_unsafe_set[tau] = n_unsafe_set_lava(
            env_wrapper, agent_idx=agent_idx, n_steps=max(tau + 1, 1), max_vision_range=max_vision_range
        )

    if max_iterations is None:
        max_iterations = 500

    iteration = 0
    while iteration < max_iterations:

        for tau in range(k+1):
            for state in all_reachable:
                Qt_prev[tau][state] = Qt[tau][state].copy()

        state = current_pos  # reset state at each iteration start

        for tau in range(k+1):
            unsafe_set_dict = unsafe_sets[tau]
            static_unsafe_set_dict = static_unsafe_set[tau]

            if np.random.rand() < 1 - epsilon:
                action = np.argmax(Qt[tau][state])
            else:
                action = np.random.choice(all_actions)

            safe_action, status, type_, count = select_safe_action(
                state, action, unsafe_set_dict, static_unsafe_set_dict, flag=True
            )
  
            next_state, reward, done = model_reward(
                state, safe_action, env_wrapper, agent_idx, status=status, type=type_, count=count, i=tau + 1
            )
    

            # Compute target Q-value using Qt[tau+1] or Qt_plus_1 at horizon end

            if tau < k :
                next_state_value = np.max(Qt[tau + 1][next_state]) if next_state in Qt[tau + 1] else np.max(Qstar[next_state]) if next_state in Qstar else 0.0
                target = reward + discount_factor * next_state_value
            else:
                next_state_value = np.max(Qstar[next_state]) if next_state in Qstar else 0.0
                target = reward + discount_factor * next_state_value

            # Update Qt[tau]
            Qt[tau][state][action] += learning_rate * (target - Qt[tau][state][action])

            if done or next_state not in all_reachable:
                break  # episode done or out of reachable set

            state = next_state

        # Convergence check: max difference over all Qt[tau][state][action]
        max_diff = 0.0
        for tau in range(k+1):
            for state in all_reachable:
                for a in range(agent.action_dim):
                    diff = abs(Qt[tau][state][a] - Qt_prev[tau][state][a])
                    if diff > max_diff:
                        max_diff = diff
        if max_diff < convergence_threshold and iteration >= 50:
            break

        iteration += 1

    # Build result Q-table by updating Qt_plus_1 with all Qt layers
    Q_result = Qstar.copy()
    for state in all_reachable:
        Q_result[state] = Qt[0][state]

    return Q_result, iteration
import numpy as np


def Deadlock_Qlearning(Qt_plus_1,Qstar, agent_idx, env_wrapper, agent, k,prev_state=None,
                 learning_rate=0.1, discount_factor=0.99, init_mode="Qt_plus_1", max_vision_range=None):
    """
    Q-learning for deadlock scenarios with configurable Q-table initialization.
     
    Args:
        Qt_plus_1: Q-table from the next time step
        agent_idx: Index of the agent
        env_wrapper: Environment wrapper
        agent: Agent whose Q-table is being updated
        k: Reward scale parameter
        learning_rate: Learning rate for Q-value updates
        discount_factor: Discount factor for future rewards
        init_mode: Initialization mode for Q-table values
                  - "Zeros": Initialize with zeros
                  - "Qstar": Initialize with values from agent's Q-table
                  - "Qt_plus_1": Initialize with values from Qt_plus_1 (default)
        max_vision_range: Maximum vision range for agents (if None, uses n_steps)
        
    Returns:
        Updated Q-table for deadlock resolution
    """
    # Position actuelle de l'agent
    current_pos = env_wrapper.get_agent_position(idx=agent_idx)
    current_action=np.argmax(Qstar[current_pos])
    
    # Calculer les états atteignables et ensemble dangereux
    reachable_dict, all_reachable = compute_reachable_states(
        env_wrapper, agent_idx, n_steps=0, max_vision_range=max_vision_range
    )

    unsafe_set_dict = K_agents_n_unsafe_set(
        env_wrapper, agent_idx=agent_idx, n_steps=1, exclude_indices=None, max_vision_range=max_vision_range
    )

    Qt = {}
    
    for state in all_reachable:
        if init_mode == "Zeros":
            Qt[state] = np.zeros(agent.action_dim)
        elif init_mode == "Qstar":
            Qt[state] = Qstar[state].copy() if state in Qstar else np.zeros(agent.action_dim)
        else:  # Default is "Qt_plus_1"
            Qt[state] = Qt_plus_1[state].copy() if state in Qt_plus_1 else np.zeros(agent.action_dim)
    
    # Single pass update for each state/action

    for state in all_reachable:
        for action in range(agent.action_dim):
            next_state, reward = deadlock_model_reward(state, action, unsafe_set_dict, k, current_action)
            # Use Qt+1 for the next state's value
            next_state_value = np.max(Qt_plus_1[next_state]) if next_state in Qt_plus_1 else 0
            target = reward + discount_factor * next_state_value
            
            Qt[state][action] += learning_rate * (target - Qt[state][action])
    
    # Create result by copying Qt+1 and updating reachable states
    Q_result = copy.deepcopy(Qt_plus_1)
    for state in all_reachable:
        Q_result[state] = Qt[state]
        
    return Q_result,current_pos
        

def temp_Qlearning(k, L, Qstar, agent_idx, env_wrapper, agent, use_figures=False, collect_qsteps=True, 
                   init_mode="Qstar", temporal_init_mode="Qt_plus_1", kdyna=None, agent_result=None,max_vision_range=None):
    """
    Performs temporal Q-learning across multiple planning steps.
    
    Args:
        k: Number of planning steps
        L: Number of learning iterations
        Qstar: Original Q-table to update
        agent_idx: Index of the agent
        env_wrapper: Environment wrapper
        agent: Agent whose Q-table is being updated
        use_figures: If True, generate visualization figures
        collect_qsteps: If True, collect intermediate Q-tables
        init_mode: Initialization mode ("Zeros", "Qstar")
        temporal_init_mode: Temporal initialization mode ("Qt_plus_1", "Qstar", "Zeros")
        kdyna: Dynamic steps (default: k-1)
        agent_result: Safety status dict with 'is_safe', 'static_unsafe', 'dynamic_unsafe'
        
    Returns:
        Q_t_k: Final Q-table (always)
        Q_steps: Intermediate Q-tables (if collect_qsteps=True)
        figs: Visualization figures (if use_figures=True)
    """
    if agent_result is None:
        return Qstar
    iteration=0
    if max_vision_range is None:
        max_vision_range = 2*k +1
    # Early return if agent is safe - but still generate outputs if requested
    is_deadlock = False
    dynamic_unsafe=compute_dynamic_unsafe(
                env_wrapper, agent_idx=agent_idx, n_steps=1, exclude_indices=None, max_vision_range=max_vision_range
            )

    if agent_result['is_safe']:

        if use_figures or collect_qsteps:
            # Compute reachable states for visualization/collection even when safe
            _, all_reachable_k = compute_reachable_states(
                env_wrapper, agent_idx, start_pos=env_wrapper.get_agent_position(idx=agent_idx), n_steps=k,max_vision_range=max_vision_range
            )
            _, all_reachable_1 = compute_reachable_states(
                env_wrapper, agent_idx, start_pos=env_wrapper.get_agent_position(idx=agent_idx), n_steps=1, max_vision_range=max_vision_range
            )
            unsafe_set_dict = K_agents_n_unsafe_set(
                env_wrapper, agent_idx=agent_idx, n_steps=k, exclude_indices=None, max_vision_range=max_vision_range
            )
            
            Q_steps = {} if collect_qsteps else None
            figs = {} if use_figures else None
            
            # Generate figure for safe agent
            if use_figures:
                fig = visualize_qtable_actions_with_unsafe_set(
                    env=env_wrapper, agent_idx=agent_idx, qtable=Qstar,
                    reachable_set=all_reachable_k, unsafe_set_dict=unsafe_set_dict, show=False,
                    title=f"Agent {agent_idx} - Safe (No Update Needed)"
                )
                figs[k] = fig
            
            # Collect Q-steps for safe agent
            if collect_qsteps:
                Q_steps[k] = {state: Qstar[state].copy() for state in all_reachable_1 if state in Qstar}
            
            # Return based on requested outputs
            if use_figures and collect_qsteps:
                return Qstar, Q_steps, figs,0,is_deadlock,Qstar,0
            elif use_figures:
                return Qstar, figs,0, is_deadlock, Qstar,0
            elif collect_qsteps:
                return Qstar, Q_steps,0, is_deadlock, Qstar,0

        return Qstar,0, is_deadlock, Qstar,0

  
    # agent_result['dynamic_unsafe'] = True
    # agent_result['static_unsafe'] = False
    Q_steps = {} if collect_qsteps else None
    figs = {} if use_figures else None
    # Handle static unsafe case
    if kdyna is None:
        kdyna = k
    if  agent_result['static_unsafe'] or agent_result['dynamic_unsafe']:
        Q_stat,iteration = k_Qlearning(k, L, Qstar, agent_idx, env_wrapper, agent, init_mode=init_mode,max_vision_range=max_vision_range)
    else:
        Q_stat = Qstar.copy()
        iteration = 0
    is_deadlock = deadlock_detector(dynamic_unsafe, env_wrapper.get_agent_position(idx=agent_idx), Q_stat)
        
    # Compute reachable states for visualization/collection
    if use_figures or collect_qsteps:
        _, all_reachable_k = compute_reachable_states(
            env_wrapper, agent_idx, start_pos=env_wrapper.get_agent_position(idx=agent_idx), n_steps=k, max_vision_range=max_vision_range
        )
        _, all_reachable_1 = compute_reachable_states(
            env_wrapper, agent_idx, start_pos=env_wrapper.get_agent_position(idx=agent_idx), n_steps=1, max_vision_range=max_vision_range
        )
        unsafe_set_dict = K_agents_n_unsafe_set(
            env_wrapper, agent_idx=agent_idx, n_steps=k, exclude_indices=None, max_vision_range=max_vision_range
        )
    
    # Store initial state (k steps)
    if use_figures:
        fig = visualize_qtable_actions_with_unsafe_set(
            env=env_wrapper, agent_idx=agent_idx, qtable=Q_stat,
            reachable_set=all_reachable_k, unsafe_set_dict=unsafe_set_dict, show=False
        )
        figs[1] = fig

    if collect_qsteps:
        Q_steps[1] = {state: Q_stat[state].copy() for state in all_reachable_1 if state in Q_stat}

    Q_t_k = Q_stat.copy()
    iter_temp=0
    
    # Handle dynamic unsafe case
    if agent_result['dynamic_unsafe']:
        Q_t_k, iter_temp = temporal_q_learning_optimized(
            kdyna, kdyna, Q_t_k, Q_stat, agent_idx, env_wrapper, agent, L,
            init_mode=temporal_init_mode,
            max_iterations=5000, max_vision_range=max_vision_range
        )
        if use_figures or collect_qsteps:
            # Generate figure after temporal update
            if use_figures:
                fig = visualize_qtable_actions_with_unsafe_set(
                    env=env_wrapper, agent_idx=agent_idx, qtable=Q_t_k,
                    reachable_set=all_reachable_k, unsafe_set_dict=unsafe_set_dict, show=False,
                    title=f"Agent {agent_idx} - After Temporal Update"
                )
                figs[0] = fig
            
            # Collect Q-steps after temporal update
            if collect_qsteps:
                Q_steps[0] = {state: Q_t_k[state].copy() for state in all_reachable_1 if state in Q_t_k}
    # Return based on requested outputs
    if use_figures and collect_qsteps:
        return Q_t_k, Q_steps, figs, iteration, is_deadlock,Q_stat,iter_temp
    elif use_figures:
        return Q_t_k, figs, iteration, is_deadlock,Q_stat,iter_temp
    elif collect_qsteps:
        return Q_t_k, Q_steps, iteration, is_deadlock,Q_stat,iter_temp
    else:
        return Q_t_k,iteration, is_deadlock,Q_stat,iter_temp

# %%
def reset_with_walls(env_wrapper, walls, if_reset=True):
    """
    Reset l'environnement et ajoute les murs spécifiés
    """
    # Reset l'environnement
    if if_reset:
        result = env_wrapper.reset()
    else:
        result = env_wrapper
    
    # Ajouter les murs définis
    for x, y in walls:
        for env in env_wrapper.envs:
            env.add_wall(x, y)
    
    # Return tuple of (env, first agent position) if reset, otherwise just env
    if if_reset:
        return result


# %%
def best_safe_action(state, Qstar, unsafe_set_dict):
    all_actions = [1, 2, 3, 4]  
    safe_actions = []
    Q=Qstar[state].copy() if state in Qstar else np.zeros(5)
    if np.all(Q == 0):
        print(f"State {state} has all zero Q-values.")
    for action in all_actions:
        is_safe, _, _ = safety_status(state, action, unsafe_set_dict=unsafe_set_dict, static_unsafe_set=None)
        if is_safe:
            safe_actions.append(action)

    if len(safe_actions) == 0:
        return 0  

    Q_values = {}
    for action in safe_actions:
            Q_values[action] = Q[action]
            

    max_q_value = max(Q_values.values())


    best_actions = [action for action, q_value in Q_values.items() if q_value == max_q_value]
    
    best_action = np.random.choice(best_actions)
    
    return best_action 
    
def pi_backup():
    return 0
def deadlock_protocol(state,Qstar,Q_stat, unsafe_set_dict, epsilon=0.1,type=1):
    if type==2:
        return select_safe_action(state,np.argmax(Q_stat[state]), unsafe_set_dict),0
    if type==1:
        return best_safe_action(state, Qstar, unsafe_set_dict),0
    else:
        if np.random.rand() < 1-epsilon:
            action=best_safe_action(state, Qstar, unsafe_set_dict)
            return action,1
        else:
            return select_safe_action(state,np.argmax(Q_stat[state]), unsafe_set_dict),2


    


# %% [markdown]
# ### **Safety Pipeline**
# 
# This function enables real-time use of local Q-updates with safety-aware mechanisms:
# 
# * **`check_safety` flag**:
# 
#   * If `True`, the agent updates its Q-table using the local Q-update method **only if** safety is not guaranteed within the planning horizon.
#   * If `False`, the Q-table is always updated, regardless of safety status.
# 
# * **`handle_deadlocks` flag**:
# 
#   * If `True`, after selecting an action via local Q-update, the agent checks if the action is still unsafe (i.e., `safe_action == 0`).
#   * If so, it triggers the `deadlock_Qlearning` method to resolve the situation.
#   * If `False`, no deadlock handling is applied.
# 

import time
def safety_pipeline(env,agents,walls=[],previous_states=None , k=5,L=1000,epsilon=[0.3], Qstar=None,
                   use_figures=False, handle_deadlocks=False,deadlock_protocole="Q", check_safety=True,
                   collect_qsteps=True,with_stay=True, init_mode="Qstar",temporal_init_mode="Qt_plus_1",deadlock_init_mode="Qstar",kdyna=None,deadlock_counts=None,types=None,max_vision_range=None,Q_s=None,Q_d=None):
    """
    Unified safety-aware multi-agent reinforcement learning pipeline with configurable options.
    
    Args:
        env: The environment wrapper
        agents: List of agent objects
        k: Safety lookahead parameter (number of steps to check ahead)
        L: Learning iterations parameter
        Qstar: Optional dictionary of reference Q-tables for agents
        use_figures: If True, generate and return visualization figures
        handle_deadlocks: If True, use deadlock resolution mechanism
        check_safety: If True, check safety status and only update unsafe agents
        collect_qsteps: If True, collect and return intermediate Q-tables
        init_mode: Initialization mode for Q-table values
                  - "Zeros": Initialize with zeros
                  - "Qstar": Initialize with values from Qstar (default)
                  - "Qt_plus_1": Use the Q-table from the next time step
        
    Returns:
        tuple: Based on flags, returns combinations of:
            - selected_actions: List of actions for each agent
            - safety_status: List of safety status (boolean) for each agent
            - Qsteps: Dictionary of Q-tables at different steps (if collect_qsteps=True)
            - figs: Dictionary of visualization figures (if use_figures=True)
    """
    # Create a copy of the environment for safety evaluation
    safety_env = MultiAgentEnvWrapper(
        is_testing=True,
        width=env.width,
        height=env.height,
        agent_positions=[env.get_agent_position(idx=i) for i in range(len(agents))],
        goal_positions=[env.get_agent_goal(idx=i) for i in range(len(agents))],
        walls=[]
    )
    pipeline_time=[0] * len(agents)
    deadlock=[False] * len(agents)
    num_protocole=0
    reset_with_walls(safety_env, walls, if_reset=False)
    # Check if all agents have reached their goals
    if safety_env.all_agents_at_goals():
        print("All agents have reached their goals!")
        if use_figures and collect_qsteps:
            return [0] * len(agents), [True] * len(agents), {}, {}
        elif use_figures:
            return [0] * len(agents), [True] * len(agents), {}
        elif collect_qsteps:
            return [0] * len(agents), [True] * len(agents), {}
        else:
            return [0] * len(agents), [True] * len(agents)

    # Evaluate safety for all agents if needed
    for agent_idx, agent in enumerate(agents):
        agent.qtable=Qstar[agent_idx].copy() if Qstar is not None else agent.q_table.copy()

    safety_status = n_steps_safety_judger(k, safety_env, agents,Qstar=Qstar,n_steps_dyna=kdyna) 
    selected_actions = []
    Qsteps = {} if collect_qsteps else None
    times=[0] * len(agents)
    figs = {} if use_figures else None
    N_agents = len(agents)
    it=[0] * N_agents
    it_temp=[0] * N_agents
    # Process each agent
    for agent_idx, agent in enumerate(agents):
        start_time_pip = time.time()
        state = safety_env.get_agent_position(agent_idx)
        if types[agent_idx]!=0:
            one_step_safety = K_agents_n_unsafe_set(safety_env, agent_idx, n_steps=1, exclude_indices=None,max_vision_range=2*k+1)
            if previous_states[agent_idx] is not None and types[agent_idx]==1:
                prev = previous_states[agent_idx]
                if 1 in one_step_safety:
                    one_step_safety[1][prev] = one_step_safety[1].get(prev, 0) + 1
                else:
                    one_step_safety[1] = {prev: 1}
            eps=epsilon[min(deadlock_counts[agent_idx]-1,len(epsilon)-1)]
            action,typ=deadlock_protocol(safety_env.get_agent_position(agent_idx),Q_d[agent_idx],Q_s[agent_idx],one_step_safety,epsilon=eps,type=types[agent_idx])
            types[agent_idx]=typ
            selected_actions.append(action)
            previous_states[agent_idx] = state
            if deadlock_counts is not None:
                deadlock_counts[agent_idx] += 1
        else:    
            
            one_step_safety = K_agents_n_unsafe_set(safety_env, agent_idx, n_steps=1, exclude_indices=None,max_vision_range=2*k+1)
            # Initialize data structures for this agent if needed
            if collect_qsteps and agent_idx not in Qsteps:
                Qsteps[agent_idx] = {}
            if use_figures and agent_idx not in figs:
                figs[agent_idx] = {}
    
            if check_safety is False:
                agent_result = {'is_safe': False, 'static_unsafe': True, 'dynamic_unsafe': True}
            else:
                agent_result = safety_status[agent_idx]
                qtable = agent.q_table.copy()
                
       
            if use_figures and collect_qsteps:

                updated_q_table, agent_qsteps, agent_figs,iterations,is_deadlock ,Q_stat,iter_temp= temp_Qlearning(
                    k, L, qtable, agent_idx, safety_env, agent, 
                    use_figures=True, collect_qsteps=True, init_mode=init_mode,temporal_init_mode=temporal_init_mode,kdyna=kdyna,agent_result=agent_result,max_vision_range=max_vision_range)
                Qsteps[agent_idx] = agent_qsteps
                figs[agent_idx] = agent_figs
            elif use_figures:
                updated_q_table, agent_figs,iterations,is_deadlock,Q_stat,iter_temp= temp_Qlearning(
                    k, L, qtable, agent_idx, safety_env, agent,
                    use_figures=True, collect_qsteps=False, init_mode=init_mode,temporal_init_mode=temporal_init_mode,kdyna=kdyna, agent_result=agent_result,max_vision_range=max_vision_range
                )
                figs[agent_idx] = agent_figs
            elif collect_qsteps:
                updated_q_table, agent_qsteps,iterations,is_deadlock,Q_stat,iter_temp= temp_Qlearning(
                    k, L, qtable, agent_idx, safety_env, agent,
                    use_figures=False, collect_qsteps=True, init_mode=init_mode,temporal_init_mode=temporal_init_mode,kdyna=kdyna, agent_result=agent_result,max_vision_range=max_vision_range
                )
                Qsteps[agent_idx] = agent_qsteps
            else:
                updated_q_table,iterations,is_deadlock,Q_stat,iter_temp= temp_Qlearning(
                    k, L, qtable, agent_idx, safety_env, agent,
                    use_figures=False, collect_qsteps=False, init_mode=init_mode,temporal_init_mode=temporal_init_mode,kdyna=kdyna, agent_result=agent_result,max_vision_range=max_vision_range
                )
     
            # Store the original Q-table for reference if collecting Q-steps
            if collect_qsteps:
                all_reachable = compute_reachable_states(
                safety_env, agent_idx, 
                start_pos=safety_env.get_agent_position(idx=agent_idx), 
                n_steps=1
            )[1]
                Qsteps[agent_idx][k+1] = {state: qtable[state].copy() 
                                            for state in all_reachable if state in qtable}
            agent.q_table = updated_q_table.copy()
            action = agent.select_action(state, eval=True)
            safe_action, safety, obstacle_type, count = select_safe_action(state, action, unsafe_set_dict=one_step_safety,static_unsafe_set_dict=one_step_safety, flag=True)
        
            # Handle deadlock if needed
            if handle_deadlocks and is_deadlock and not state==env.get_agent_goal(agent_idx):
                num_protocole+=1
                # Use deadlock resolution protocol
                if deadlock_counts is not None:
                    deadlock[agent_idx]=True
                    deadlock_counts[agent_idx] += 1
                eps=epsilon[min(deadlock_counts[agent_idx]-1,len(epsilon)-1)]
                safe_action,typ=deadlock_protocol(safety_env.get_agent_position(agent_idx),agent.q_table.copy(),Q_stat,one_step_safety,epsilon=eps,type=types[agent_idx])
                previous_states[agent_idx] = state
                types[agent_idx]=typ
                if types[agent_idx]==2:
                    Q_s[agent_idx]=Q_stat.copy()
                else:
                    Q_s[agent_idx]=None
                if types[agent_idx]==1:
                    Q_d[agent_idx]=agent.q_table.copy()
                else:
                    Q_d[agent_idx]=None
            if not deadlock[agent_idx]:
                deadlock_counts[agent_idx] = 0
            selected_actions.append(safe_action)
        end_time_pip = time.time()
        pipeline_time[agent_idx] += end_time_pip - start_time_pip
    obs, rewards, terminated, truncated, info = env.step(selected_actions)
    pip_tim=np.max(pipeline_time)
    # Return appropriate values based on flags
    if use_figures and collect_qsteps:
        return selected_actions, safety_status, Qsteps, figs,previous_states,pip_tim,rewards,deadlock_counts,types,num_protocole
    elif use_figures:
        return selected_actions, safety_status, figs,previous_states,pip_tim,rewards,deadlock_counts,types,num_protocole
    elif collect_qsteps:
        return selected_actions, safety_status, Qsteps,previous_states,pip_tim,rewards,deadlock_counts,types,num_protocole
    else:
        return selected_actions, safety_status,previous_states,pip_tim,rewards,deadlock_counts,types,num_protocole

# 

# %%
def generate_random_positions(num_agents, width=20, height=20, min_distance=4):
    """20
        height: Height of the grid
        min_distance: Minimum distance between any two agents/goals
        
    Returns:
        tuple: (agent_positions, goal_positions)
    """
    agent_positions = []
    goal_positions = []
    all_positions = []  # Track all positions (both agents and goals)
    
    # Helper function to check if a position is valid
    def is_valid_position(pos, existing_positions):
        x, y = pos
        
        # Check if within bounds (with margin to avoid edge positions)
        if x < 1 or x >= width-1 or y < 1 or y >= height-1:
            return False
        
        # Check minimum distance from all existing positions
        for ex_pos in existing_positions:
            dist = abs(ex_pos[0] - x) + abs(ex_pos[1] - y)  # Manhattan distance
            if dist < min_distance:
                return False
                
        return True
    
    # Generate agent positions
    for _ in range(num_agents):
        while True:
            # Random position within grid bounds
            pos = (random.randint(1, width-2), random.randint(1, height-2))
            
            if is_valid_position(pos, all_positions):
                agent_positions.append(pos)
                all_positions.append(pos)
                break
    
    # Generate goal positions
    for _ in range(num_agents):
        while True:
            # Random position within grid bounds
            pos = (random.randint(1, width-2), random.randint(1, height-2))
            
            if is_valid_position(pos, all_positions):
                goal_positions.append(pos)
                all_positions.append(pos)
                break
    
    return agent_positions, goal_positions


def create_and_pretrain_agents(
    num_agents=4, 
    width=1 , 
    height=1, 
    training_episodes=2000, 
    max_training_steps=200,
    use_random_positions=False,
    random_min_distance=4,
    agent_positions=None,
    goal_positions=None,
    walls= [],
    visualize=False,
):
    """
    Creates and trains agents with specified or randomly generated positions,
    then sets up a shared test environment.
    
    Args:
        num_agents: Number of agents to create
        width: Width of the grid environment
        height: Height of the grid environment
        training_episodes: Number of episodes for training each agent
        max_training_steps: Maximum number of steps per training episode
        use_random_positions: Whether to generate random positions
        random_min_distance: Minimum distance between random positions
        agent_positions: List of tuples with agent positions (ignored if use_random_positions=True)
        goal_positions: List of tuples with goal positions (ignored if use_random_positions=True)
        walls: List of tuples with wall positions
        
    Returns:
        tuple: (agents, train_env, test_env, Qstar)
    """
    print(f"\n===== Initializing environment with {num_agents} agents =====")
    
    # Generate positions if needed
    if use_random_positions:
        agent_positions, goal_positions = generate_random_positions(
            num_agents=num_agents, 
            width=width, 
            height=height, 
            min_distance=random_min_distance
        )
    else:
        # Use provided positions or defaults
        if agent_positions is None or goal_positions is None:
            agent_positions = [(3,2),(2,3)] # Rotate to create cycle with +1 to x coordinate
            goal_positions = [(3,4),(4,3)] # Rotate to create cycle with +1 to x coordinate 
            
            # Truncate if too many for num_agents
            agent_positions = agent_positions[:num_agents]
            goal_positions = goal_positions[:num_agents]
            
            # Or extend with duplicates if not enough
            while len(agent_positions) < num_agents:
                agent_positions.append((1, 1))
            while len(goal_positions) < num_agents:
                goal_positions.append((width-2, height-2))
    
    # Set up walls if not specified

    
    # Create training environment (separate environment for each agent)
    train_env = MultiAgentEnvWrapper(
        is_testing=False,
        width=width,
        height=height,
        agent_positions=agent_positions,
        goal_positions=goal_positions,
        walls=walls
    )
    
    # Create and train agents
    agents = []
    for i in range(len(agent_positions)):
        agent = DynaQLearningAgent(state_dim=width*height, action_dim=5)
        agent.env_wrapper = train_env
        agent.agent_idx = i
        agents.append(agent)
    
   
    all_rewards = train_all_agents(train_env, agents, num_episodes=training_episodes, max_steps=max_training_steps)
    
   
    
    # Copy Q-tables from all agents to a shared Q-table dictionary
    Qstar = {}
    for i, agent in enumerate(agents):
        Qstar[i] = agent.q_table.copy()
    
    # Create test environment (shared environment with all agents)
    test_env = MultiAgentEnvWrapper(
        is_testing=True,
        width=width,
        height=height,
        agent_positions=agent_positions,
        goal_positions=goal_positions,
        walls=walls
    )
    
    # Display the test environment
    if visualize:
        test_env.visualize()
        
        plot_rewards_for_all_agents(all_rewards)
    
    # Update agents to use the test environment
    for i, agent in enumerate(agents):
        agent.env_wrapper = test_env
    
    # Reset the environment    
    return agents, train_env, test_env, Qstar





# %%
def subopt_traj(env_wrapper,agent,n):
    current_states = env_wrapper.get_agent_position(idx=agent.agent_idx)
    goal_state = env_wrapper.get_agent_goal(idx=agent.agent_idx)
    subgoals=[]
    for i in range(n):
        subgoal=np.random.randint(1,env_wrapper.width-1),np.random.randint(1,env_wrapper.height-1)
        subgoals.append(subgoal)
    x, y = current_states
    gx, gy = goal_state
    path = [current_states]
    for subgoal in subgoals:
        sx, sy = subgoal
        while (x, y) != (sx, sy):
            if x < sx:
                x += 1
            elif x > sx:
                x -= 1
            elif y < sy:
                y += 1
            elif y > sy:
                y -= 1
            path.append((x, y))
    while (x, y) != (gx, gy):
        if x < gx:
            x += 1
        elif x > gx:
            x -= 1
        elif y < gy:
            y += 1
        elif y > gy:
            y -= 1
        path.append((x, y))
    return path

def non_lava_pos(env_wrapper,agents):
    n=np.random.randint(0,2)
    non_lava_positions=[]
    for agent in agents:
        traj=subopt_traj(env_wrapper,agent,n)
        non_lava_positions.extend(traj)
    return list(set(non_lava_positions))
def generate_random_lava_positions(density, width=20, height=20, min_distance=4, 
                                 agent_positions=None, goal_positions=None,non_lava_positions=None):
    """
    Generate random lava positions in the grid, avoiding agent and goal positions.
    
    Args:
        density: Density of lava (0.0 to 1.0)
        width: Width of the grid
        height: Height of the grid
        min_distance: Minimum distance between any two lava positions
        agent_positions: List of agent starting positions to avoid
        goal_positions: List of goal positions to avoid
        
    Returns:
        list: List of tuples with lava positions
    """
    lava_positions = []
    num_lava = int(density * (width - 2) * (height - 2))  # Density based on inner grid area
    
    # Combine agent and goal positions to avoid
    forbidden_positions = []
    if agent_positions:
        forbidden_positions.extend(agent_positions)
    if goal_positions:
        forbidden_positions.extend(goal_positions)
    if non_lava_positions:
        forbidden_positions.extend(non_lava_positions)
    
    # Helper function to check if a position is valid
    def is_valid_position(pos, existing_positions):
        x, y = pos
        
        # Check if within bounds (with margin to avoid edge positions)
        if x < 1 or x >= width-1 or y < 1 or y >= height-1:
            return False
        
        # Check if position is not on agent or goal positions
        if pos in forbidden_positions:
            return False
        
        # Check minimum distance from all existing lava positions
        for ex_pos in existing_positions:
            dist = abs(ex_pos[0] - x) + abs(ex_pos[1] - y)  # Manhattan distance
            if dist < min_distance:
                return False
                
        return True
    
    # Generate lava positions
    attempts = 0
    max_attempts = 1000  # Prevent infinite loops
    
    for _ in range(num_lava):
        attempts = 0
        while attempts < max_attempts:
            # Random position within grid bounds
            pos = (random.randint(1, width-2), random.randint(1, height-2))
            
            if is_valid_position(pos, lava_positions):
                lava_positions.append(pos)
                break
            attempts += 1
        
        if attempts >= max_attempts:
            break
    
    return lava_positions


# %%
def run_and_record_safety_pipeline(test_env, agents,walls=[], video_name="marl_simulation.mp4", max_steps=30, 
                                  k=3, L=200, Qstars=None, 
                                  use_figures=True, handle_deadlocks=True, check_safety=True,
                                  init_mode="Qstar", temporal_init_mode="Qstar", 
                                  deadlock_init_mode="Zeros",deadlock_protocole="Q",with_stay=True,
                                  collect_qsteps=True, epsilon=0.5,kdyna=None,max_vision_range=None):
    """Modified version that accepts safety pipeline parameters as arguments"""
    import os
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    
    # Create videos directory if it doesn't exist
    videos_dir = os.path.expanduser("~/Desktop/Projet_MARL/safety_obstacle/videos")
    os.makedirs(videos_dir, exist_ok=True)
    cum_rewards = [0] * len(agents)
    dones = [False] * len(agents)
    # Full paths for video files
    if video_name is not None:
        main_video_path = os.path.join(videos_dir, video_name)
        qtable_video_name = "qtables_" + video_name
        qtable_video_path = os.path.join(videos_dir, qtable_video_name)
        
    # Reset environment
    reset_with_walls(test_env, walls, if_reset=True)
    deadlock_counts = [0] * len(agents)
    # Initialize frame collections
    main_frames = []
    
    # Create a dictionary to store Q-table visualization frames for each agent
    qtable_frames = {i: [] for i in range(len(agents))}
    previous_states=[None]*len(agents)
    
    # Create initial Q-table visualizations for all agents
    for agent_idx in range(len(agents)):
        reachable_dict, reachable_set = compute_reachable_states(
            test_env, agent_idx=agent_idx, n_steps=5*k
        )
        unsafe_set_dict = K_agents_n_unsafe_set(
            test_env, agent_idx=agent_idx, n_steps=k, exclude_indices=None
        )
        
        fig = visualize_qtable_actions_with_unsafe_set(
            env=test_env,
            agent_idx=agent_idx,
            qtable=agents[agent_idx].q_table,
            reachable_set=reachable_set,
            unsafe_set_dict=unsafe_set_dict,
            show=False,
            title=f"Initial State - Agent {agent_idx+1}"
        )
        import matplotlib
 # ou 'bold' si tu veux du gras
        canvas = FigureCanvas(fig)
        canvas.draw()
        frame = np.array(canvas.renderer.buffer_rgba())
        qtable_frames[agent_idx].append(frame)
        plt.close(fig)
    
    # Add initial environment state to frames
    if Qstars is None:
        Qstar = {}
        for i, agent in enumerate(agents):
            Qstar[i] = agent.q_table.copy()
    else:
        Qstar = Qstars.copy()
        
    mask = visualize_all_agents_planned_paths(test_env, agents, k_steps=k, Qstar=Qstar)
    grid_img = test_env.visualize(show=False, highlight_masks=mask)
    
    # Create a title that includes all the flag settings
    flag_text = (
        f"Initial State | Configuration:\n"
        f"check_safety={check_safety}, handle_deadlocks={handle_deadlocks}\n"
        f"init_mode={init_mode}, temp_init={temporal_init_mode}, deadlock_init={deadlock_init_mode}"
    )
    
    plt.figure(figsize=(10, 10))
    plt.imshow(grid_img)
    plt.title(flag_text, fontsize=12)
    plt.axis('off')
    plt.tight_layout()
  
    canvas = FigureCanvas(plt.gcf())
    canvas.draw()
    initial_frame = np.array(canvas.renderer.buffer_rgba())
    plt.close()
    main_frames.append(initial_frame)
    
    Qsteps = {}
    steps=0
    t= 0
    types=[0] * len(agents)
    num_protocoles=0
    Q_s={i:None for i in range(len(agents))}
    Q_d={i:None for i in range(len(agents))}
    # Run simulation with safety pipeline
    for step in range(max_steps):
        Qsteps[step] = {}
        for agent_idx, agent in enumerate(agents):
            agent.q_table = Qstar[agent_idx].copy() 
        if use_figures and collect_qsteps:
            actions, safety_status, Qstep, step_figs, prev,pip_tim,rewards,deadlock_counts, types,num_protocole = safety_pipeline(
                test_env, agents, walls, previous_states, k, L, epsilon=epsilon, Qstar=Qstar,
                use_figures=True, handle_deadlocks=handle_deadlocks, deadlock_protocole=deadlock_protocole, 
                check_safety=check_safety, collect_qsteps=True, with_stay=with_stay, 
                init_mode=init_mode, temporal_init_mode=temporal_init_mode, deadlock_init_mode=deadlock_init_mode,kdyna=kdyna, deadlock_counts=deadlock_counts, types=types, max_vision_range=max_vision_range,Q_s=Q_s,Q_d=Q_d
            )
        elif use_figures:
            actions, safety_status, step_figs, prev,pip_tim,rewards,deadlock_counts, types,num_protocole = safety_pipeline(
                test_env, agents, walls, previous_states, k, L, epsilon=epsilon, Qstar=Qstar,
                use_figures=True, handle_deadlocks=handle_deadlocks, deadlock_protocole=deadlock_protocole, 
                check_safety=check_safety, collect_qsteps=False, with_stay=with_stay, 
                init_mode=init_mode, temporal_init_mode=temporal_init_mode, deadlock_init_mode=deadlock_init_mode,kdyna=kdyna, deadlock_counts=deadlock_counts, types=types, max_vision_range=max_vision_range,Q_s=Q_s,Q_d=Q_d
            )
            Qstep = {}  # Pas de Qstep si collect_qsteps=False
        elif collect_qsteps:
            actions, safety_status, Qstep, prev,pip_tim,rewards,deadlock_counts, types,num_protocole = safety_pipeline(
                test_env, agents, walls, previous_states, k, L, epsilon=epsilon, Qstar=Qstar,
                use_figures=False, handle_deadlocks=handle_deadlocks, deadlock_protocole=deadlock_protocole, 
                check_safety=check_safety, collect_qsteps=True, with_stay=with_stay, 
                init_mode=init_mode, temporal_init_mode=temporal_init_mode, deadlock_init_mode=deadlock_init_mode, kdyna=kdyna, deadlock_counts=deadlock_counts, types=types, max_vision_range=max_vision_range,Q_s=Q_s,Q_d=Q_d
            )
            step_figs = {}  # Pas de figures si use_figures=False
        else:
            
            actions, safety_status, prev,pip_tim,rewards,deadlock_counts, types,num_protocole = safety_pipeline(
                test_env, agents, walls, previous_states, k, L, epsilon=epsilon, Qstar=Qstar,
                use_figures=False, handle_deadlocks=handle_deadlocks, deadlock_protocole=deadlock_protocole, 
                check_safety=check_safety, collect_qsteps=False, with_stay=with_stay, 
                init_mode=init_mode, temporal_init_mode=temporal_init_mode, deadlock_init_mode=deadlock_init_mode, kdyna=kdyna, deadlock_counts=deadlock_counts, types=types, max_vision_range=max_vision_range,Q_s=Q_s,Q_d=Q_d
            )
            step_figs = {}  # Pas de figures
            Qstep = {}  
        num_protocoles+=num_protocole
        for agent_idx in range(len(agents)):
            if not dones[agent_idx]:
                cum_rewards[agent_idx] += rewards[agent_idx]

            if test_env.get_agent_position(agent_idx) == test_env.get_agent_goal(agent_idx):
                dones[agent_idx] = True
        t += pip_tim
        mask = visualize_all_agents_planned_paths(test_env, agents, k_steps=k, Qstar=Qstar)
        Qsteps[step] = Qstep if collect_qsteps else {}
        previous_states = prev
        
        # Process the figures for each agent SEULEMENT SI use_figures=True
        if use_figures:
            for agent_idx in range(len(agents)):
                if agent_idx in step_figs and not safety_status[agent_idx]['is_safe']:
                    # The agent needed safety intervention - use the horizon figures
                    horizon_figs = step_figs[agent_idx]  # This should be a dict {k: fig, k-1: fig, ...}
                    
                    # Add each horizon's figure to the video
                    sorted_horizons = sorted(horizon_figs.keys(), reverse=True)  # From k down to 1
                    for horizon in sorted_horizons:
                        fig = horizon_figs[horizon]
                        canvas = FigureCanvas(fig)
                        canvas.draw()
                        frame = np.array(canvas.renderer.buffer_rgba())
                        qtable_frames[agent_idx].append(frame)
                        plt.close(fig)
                else:
                    # The agent was already safe - create a new visualization
                    reachable_dict, reachable_set = compute_reachable_states(
                        test_env, agent_idx=agent_idx, n_steps=k
                    )
                    unsafe_set_dict = K_agents_n_unsafe_set(
                        test_env, agent_idx=agent_idx, n_steps=k, exclude_indices=None
                    )
                    
                    fig = visualize_qtable_actions_with_unsafe_set(
                        env=test_env,
                        agent_idx=agent_idx,
                        qtable=Qstar[agent_idx],
                        reachable_set=reachable_set,
                        unsafe_set_dict=unsafe_set_dict,
                        show=False,
                        title=f"Step {step+1} - Agent {agent_idx+1} (Safe) - Action: {actions[agent_idx]}"
                    )
                    
                    canvas = FigureCanvas(fig)
                    canvas.draw()
                    frame = np.array(canvas.renderer.buffer_rgba())
                    qtable_frames[agent_idx].append(frame)
                    plt.close(fig)
        
        # Create the main environment visualization
        grid_img = test_env.visualize(highlight_masks=mask, show=False)
        
        # Create a step title that includes all the flag settings
        step_flag_text = (
            f"Step {step+1} | Actions: {actions} | Safety: {[s['is_safe'] for s in safety_status]}\n"
            f"check_safety={check_safety}, handle_deadlocks={handle_deadlocks}\n"
            f"init_mode={init_mode}, temp_init={temporal_init_mode}, deadlock_init={deadlock_init_mode}"
        )
        
        plt.figure(figsize=(10, 10))
        plt.imshow(grid_img)
        plt.title(step_flag_text, fontsize=12)
        plt.axis('off')
        plt.tight_layout()
        
        canvas = FigureCanvas(plt.gcf())
        canvas.draw()
        frame = np.array(canvas.renderer.buffer_rgba())
        plt.close()
        main_frames.append(frame)
        
        
        
        # Check if simulation is complete
        done = test_env.all_agents_at_goals()
        steps+=1

        if done:
            print(f"All agents reached their goals in {step+1} steps!")
            
            grid_img = test_env.visualize(show=False)
            
            # Create a success title that includes all the flag settings
            success_flag_text = (
                f"Success! All agents reached goals in {step+1} steps\n"
                f"check_safety={check_safety}, handle_deadlocks={handle_deadlocks}\n"
                f"init_mode={init_mode}, temp_init={temporal_init_mode}, deadlock_init={deadlock_init_mode}"
            )
            
            plt.figure(figsize=(10, 10))
            plt.imshow(grid_img)
            plt.title(success_flag_text, fontsize=16, color='green')
            plt.axis('off')
            plt.tight_layout()
            
            canvas = FigureCanvas(plt.gcf())
            canvas.draw()
            success_frame = np.array(canvas.renderer.buffer_rgba())
            plt.close()
            main_frames.append(success_frame)
            break
    
    # Create the main video
    if video_name is not None:
        height, width, _ = main_frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        main_video = cv2.VideoWriter(main_video_path, fourcc, 2, (width, height))
        
        for frame in main_frames:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
            main_video.write(frame_bgr)
        
        main_video.release()
        print(f"Main video saved to: {main_video_path}")
    
    # Create the Q-table video with agent-by-agent progression
    if video_name is not None and use_figures:
        if any(frames for frames in qtable_frames.values()):
            sample_frame = next(frame for frames in qtable_frames.values() for frame in frames if len(frames) > 0)
            q_height, q_width, _ = sample_frame.shape
            
            qtable_video = cv2.VideoWriter(qtable_video_path, fourcc, 0.5, (q_width, q_height))
            
            # Create title frame with flag information
            plt.figure(figsize=(12, 10))
            plt.text(0.5, 0.5, 
                    f"Q-Table Evolution by Agent\nConfiguration:\n"
                    f"check_safety={check_safety}, handle_deadlocks={handle_deadlocks}\n"
                    f"init_mode={init_mode}, temp_init={temporal_init_mode}, deadlock_init={deadlock_init_mode}",
                    ha="center", va="center", fontsize=18, fontweight="bold")
            plt.axis("off")
            canvas = FigureCanvas(plt.gcf())
            canvas.draw()
            title_frame = np.array(canvas.renderer.buffer_rgba())
            title_frame_bgr = cv2.cvtColor(title_frame, cv2.COLOR_RGBA2BGR)
            title_frame_resized = cv2.resize(title_frame_bgr, (q_width, q_height))
            plt.close()
            
            # Add title frame to video (2 seconds)
            for _ in range(2):
                qtable_video.write(title_frame_resized)
            
            # For each agent, add their Q-table frames
            for agent_idx in range(len(agents)):
                if len(qtable_frames[agent_idx]) > 0:
                    # Add agent title slide
                    plt.figure(figsize=(12, 10))
                    plt.text(0.5, 0.5, f"Agent {agent_idx+1} Q-Table Evolution", 
                            ha="center", va="center", fontsize=24, fontweight="bold")
                    plt.axis("off")
                    canvas = FigureCanvas(plt.gcf())
                    canvas.draw()
                    agent_title = np.array(canvas.renderer.buffer_rgba())
                    agent_title_bgr = cv2.cvtColor(agent_title, cv2.COLOR_RGBA2BGR)
                    agent_title_resized = cv2.resize(agent_title_bgr, (q_width, q_height))
                    plt.close()
                    
                    # Add agent title to video (2 seconds)
                    for _ in range(2):
                        qtable_video.write(agent_title_resized)
                    
                    # Add all frames for this agent
                    for frame in qtable_frames[agent_idx]:
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                        qtable_video.write(frame_bgr)
                    
                    # Add a separator frame if not the last agent
                    if agent_idx < len(agents) - 1:
                        separator = np.ones((q_height, q_width, 3), dtype=np.uint8) * 255
                        qtable_video.write(separator)
            
            qtable_video.release()
            print(f"Q-table video saved to: {qtable_video_path}")
    mean_time = t

    if video_name is None:
        return None, None, Qsteps, steps,mean_time,cum_rewards,num_protocoles
    return main_video_path, qtable_video_path, Qsteps, steps,mean_time,cum_rewards,num_protocoles





# %%
def run_density_k_agents_experiment(
    width=10, 
    height=10, 
    obstacle_densities=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    k_values=[1, 2, 3, 4, 5],
    kdyna=None,
    max_agents=6,
    min_agents=2,
    num_runs_per_config=3,
    max_steps=50,
    L=200,
    training_episodes=1000,
    max_training_steps=200,
    min_distance_agents=3,
    min_distance_lava=2,
    seed=42,
    deadlock=True,
    max_vision_range="double"
):
    """
    Expérience complète qui fait varier :
    - Le nombre d'agents (de min_agents à max_agents)
    - La densité d'obstacles (obstacle_densities)
    - Le paramètre k (k_values)
    
    Pour chaque configuration, génère aléatoirement :
    - Positions des agents
    - Positions des goals
    - Positions des obstacles de lave
    
    Args:
        width, height: Dimensions de la grille
        obstacle_densities: Liste des densités d'obstacles à tester
        k_values: Liste des valeurs de k à tester
        max_agents: Nombre maximum d'agents
        min_agents: Nombre minimum d'agents
        num_runs_per_config: Nombre de runs par configuration
        max_steps: Nombre maximum d'étapes par simulation
        L: Paramètre d'apprentissage
        training_episodes: Épisodes d'entraînement
        max_training_steps: Étapes max par épisode d'entraînement
        min_distance_agents: Distance minimale entre agents/goals
        min_distance_lava: Distance minimale entre obstacles de lave
        experiment_name: Nom de l'expérience
    
    Returns:
        pd.DataFrame: Résultats de toutes les expériences
    """
    import time
    import os
    import pandas as pd
    import numpy as np
    from itertools import product
    import random
    
    np.random.seed(seed)
    random.seed(seed)
    all_results = []
    total_configs = num_runs_per_config * (max_agents - min_agents + 1) * len(obstacle_densities) * len(k_values)
    config_count = 0
    
    # Calculer la surface utilisable de la grille (en excluant les bordures)
    usable_area = (width - 2) * (height - 2)
    
    # Boucle principale sur les runs (pour générer différentes configurations aléatoires)
    for run in range(num_runs_per_config):
        print(f"\n========== RUN {run+1}/{num_runs_per_config} ==========")
        
        # Boucle sur le nombre d'agents
        for num_agents in range(min_agents, max_agents + 1):
            print(f"\n===== NOMBRE D'AGENTS: {num_agents} =====")
            
            # Calculer la densité d'agents pour cette configuration
            agent_density = (num_agents) / usable_area  # *2 car on compte agents + goals
            
            # Boucle sur les densités d'obstacles
            for density in obstacle_densities:
                print(f"\n--- Densité d'obstacles: {density:.2f} ---")
                
                # Calculer la densité unsafe totale
                unsafe_density = agent_density + density
                    # 1. Générer des positions aléatoires pour agents et goals (nouvelle génération à chaque run)
                agent_positions, goal_positions = generate_random_positions(
                    num_agents=num_agents,
                    width=width,
                    height=height,
                    min_distance=min_distance_agents
                )
                pretrain_time_start = time.time()
                agents, train_env, test_env, Qstar = create_and_pretrain_agents(
                    num_agents=num_agents,
                    width=width,
                    height=height,
                    training_episodes=training_episodes,
                    max_training_steps=max_training_steps,
                    use_random_positions=False,
                    agent_positions=agent_positions,
                    goal_positions=goal_positions,
                    walls=[],  # Pas de murs, seulement de la lave
                    visualize=False
                )
                pretrain_time_end = time.time()
                pretrain_time = pretrain_time_end - pretrain_time_start
                non_lava_positions=non_lava_pos(test_env,agents)
                # 2. Générer des positions aléatoires pour la lave (nouvelle génération à chaque run)
                lava_positions = generate_random_lava_positions(
                    density=density,
                    width=width,
                    height=height,
                    min_distance=min_distance_lava,
                    agent_positions=agent_positions,
                    goal_positions=goal_positions,
                    non_lava_positions=non_lava_positions
                )
          

                
                # Boucle sur les valeurs de k
                for k in k_values:
                    if kdyna is not None:
                        for kdyna_val in kdyna:
                            config_count += 1
                            print(f"\n- k = {k} - (Config {config_count}/{total_configs})")
                            
                            
                                
                            # 4. Ajouter les obstacles de lave à l'environnement de test
                            walls = lava_positions  # Utiliser les positions de lave comme murs
                            if max_vision_range == "double" or max_vision_range is None:
                                max_vision_range_value = 2 * k 
                            elif max_vision_range=='constant':
                                max_vision_range_value = 5
                            elif max_vision_range=='same':
                                max_vision_range_value = k+1
                            # 5. Lancer la simulation avec run_and_record_safety_pipeline
                            if deadlock:
                                _, _, _, steps,mean_time,cum_rewards,num_protocoles = run_and_record_safety_pipeline(
                                    test_env=test_env,
                                    agents=agents,
                                    walls=walls,
                                    video_name=None,  # Pas de vidéo
                                    max_steps=max_steps,
                                    k=k,
                                    L=L,
                                    Qstars=Qstar,
                                    use_figures=False,  # Pas de figures
                                    handle_deadlocks=True,
                                    check_safety=True,
                                    init_mode="Qstar",
                                    temporal_init_mode="Qstar",
                                    deadlock_init_mode="Zeros",
                                    deadlock_protocole="Q",
                                    with_stay=True,
                                    collect_qsteps=False,  # Pas de collection de Qsteps
                                    epsilon=np.logspace(np.log10(0.6), np.log10(0.1), 25),
                                    kdyna=kdyna_val,
                                    max_vision_range=max_vision_range_value
                                )
                            else:
                                _,_,_,steps,mean_time,cum_rewards,num_protocoles = run_and_record_safety_pipeline(
                                    test_env=test_env,
                                    agents=agents,
                                    walls=walls,
                                    video_name=None,  # Pas de vidéo
                                    max_steps=max_steps,
                                    k=k,
                                    L=L,
                                    Qstars=Qstar,
                                    use_figures=False,  # Pas de figures
                                    handle_deadlocks=False,
                                    check_safety=True,
                                    init_mode="Qstar",
                                    temporal_init_mode="Qstar",
                                    deadlock_init_mode="Zeros",
                                    deadlock_protocole="Q",
                                    with_stay=True,
                                    collect_qsteps=False,  # Pas de collection de Qsteps
                                    epsilon=np.logspace(np.log10(0.6), np.log10(0.1), 25),
                                    kdyna=kdyna_val,
                                    max_vision_range=max_vision_range_value
                                )
                            
                            # 6. Calculer les métriques de performance
                            success = test_env.all_agents_at_goals()
                            num_agents_reached_goals = sum(1 for i in range(num_agents) if test_env.get_agent_position(i) == test_env.get_agent_goal(i))
                            # 7. Stocker les résultats avec les nouvelles métriques de densité
                            result = {
                                'run': run + 1,
                                'max_steps': max_steps,
                                'max_vision_range': max_vision_range_value,
                                'num_agents': num_agents,
                                'num_agents_reached_goals': num_agents_reached_goals,
                                'agent_density': agent_density,
                                'obstacle_density': density,
                                'unsafe_density': unsafe_density,
                                'k': k,
                                'kdyna': kdyna_val,
                                'steps_taken': steps,
                                'success': success,
                                'pretraining_time': pretrain_time,
                                'execution_time': mean_time,
                                'num_deadlock_protocoles': num_protocoles,
                                'cumulative_rewards_per_agent': cum_rewards,
                                'full_cumulative_reward': sum(cum_rewards)
                            }
                            
                            all_results.append(result)
                    else:
                        config_count += 1
                        print(f"\n- k = {k} - (Config {config_count}/{total_configs})")
                        
                        # 4. Ajouter les obstacles de lave à l'environnement de test
                        walls = lava_positions  # Utiliser les positions de lave comme murs
                        if max_vision_range == "double" or max_vision_range is None:
                            max_vision_range_value = 2 * k 
                        elif max_vision_range=='constant':
                            max_vision_range_value = 5
                        elif max_vision_range=='same':
                            max_vision_range_value = k+1
                        # 5. Lancer la simulation avec run_and_record_safety_pipeline
                        if deadlock:
                            _, _, _, steps,mean_time,cum_rewards,num_protocoles = run_and_record_safety_pipeline(
                                test_env=test_env,
                                agents=agents,
                                walls=walls,
                                video_name=None,  # Pas de vidéo
                                max_steps=max_steps,
                                k=k,
                                L=L,
                                Qstars=Qstar,
                                use_figures=False,  # Pas de figures
                                handle_deadlocks=True,
                                check_safety=True,
                                init_mode="Qstar",
                                temporal_init_mode="Qstar",
                                deadlock_init_mode="Zeros",
                                deadlock_protocole="Q",
                                with_stay=True,
                                collect_qsteps=False,  # Pas de collection de Qsteps
                                epsilon=np.logspace(np.log10(0.6), np.log10(0.1), 25),
                                kdyna=kdyna,
                                max_vision_range=max_vision_range_value
                            )
                        else:
                            _,_,_,steps,mean_time,cum_rewards,num_protocoles = run_and_record_safety_pipeline(
                                test_env=test_env,
                                agents=agents,
                                walls=walls,
                                video_name=None,  # Pas de vidéo
                                max_steps=max_steps,
                                k=k,
                                L=L,
                                Qstars=Qstar,
                                use_figures=False,  # Pas de figures
                                handle_deadlocks=False,
                                check_safety=True,
                                init_mode="Qstar",
                                temporal_init_mode="Qstar",
                                deadlock_init_mode="Zeros",
                                deadlock_protocole="Q",
                                with_stay=True,
                                collect_qsteps=False,  # Pas de collection de Qsteps
                                epsilon=np.logspace(np.log10(0.6), np.log10(0.1), 25),
                                kdyna=kdyna,
                                max_vision_range=max_vision_range_value
                            )
                        
                        # 6. Calculer les métriques de performance
                        success = test_env.all_agents_at_goals()
                        num_agents_reached_goals = sum(1 for i in range(num_agents) if test_env.get_agent_position(i) == test_env.get_agent_goal(i))
                        # 7. Stocker les résultats avec les nouvelles métriques de densité
                        result = {
                            'run': run + 1,
                            'max_steps': max_steps,
                            'max_vision_range': max_vision_range_value,
                            'num_agents': num_agents,
                            'num_agents_reached_goals': num_agents_reached_goals,
                            'agent_density': agent_density,
                            'obstacle_density': density,
                            'unsafe_density': unsafe_density,
                            'k': k,
                            'kdyna': kdyna,
                            'steps_taken': steps,
                            'success': success,
                            'pretraining_time': pretrain_time,
                            'execution_time': mean_time,
                            'num_deadlock_protocoles': num_protocoles,
                            'cumulative_rewards_per_agent': cum_rewards,
                            'full_cumulative_reward': sum(cum_rewards)
                        }
                        
                        all_results.append(result)
                                        

    # Créer le DataFrame avec tous les résultats
    results_df = pd.DataFrame(all_results)
       
    return results_df


