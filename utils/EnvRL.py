import gym
from gym import spaces
import numpy as np

class DiskWorldEnv(gym.Env):
    def __init__(self, hp):
        super(DiskWorldEnv, self).__init__()
        
        # Physical size (cm) and grid settings
        self.disk_radius_cm = 46            # disk radius 46 cm (physical)
        self.grid_cm = 10                  # coarsened grid
        # Convert physical size to grid units (at least 1 cell)
        self.disk_radius = max(1, int(round(self.disk_radius_cm / self.grid_cm)))
        self.diameter = 2*self.disk_radius - 1
        self.disk_center = (self.disk_radius-1, self.disk_radius-1)
        # Obstacle: placed horizontally, midpoint at the disk center
        self.obstacle_half_length_cm = 31
        self.obstacle_half_length = max(1, int(round(self.obstacle_half_length_cm / self.grid_cm)))
        self.obstacle_x_range = (self.disk_radius - self.obstacle_half_length,
                                 self.disk_radius-2 + self.obstacle_half_length)
        
        # Start: x sampled across the disk, y sampled in the lower 10 cm
        self.initial_x_range = (0, self.diameter)   # np.random.randint upper bound is exclusive
        initial_y_cm = 10
        self.initial_y_range = (0, max(1, int(round(initial_y_cm / self.grid_cm))))

        # Shelter: a 5 cm circle near the top of the disk
        self.goal_radius_cm = 5
        self.goal_radius_cells = max(1, int(round(self.goal_radius_cm / self.grid_cm)))
        # Place shelter center near the top, inset by goal_radius_cells + 1
        self.goal_center = (self.disk_radius-1,
                            self.diameter - self.goal_radius_cells - 1)
        
        '''
            0 1 2
            3   4
            5 6 7
        '''
        self.action_space = spaces.Discrete(8)
        self.action_space.seed(hp['SEED'])

        # Observation space (x, y) in grid coordinates
        self.observation_space = spaces.Box(
            low=np.array([0, 0]),
            high=np.array([self.diameter, self.diameter]),
            dtype=np.int32
        )
        
        # Initialize state
        self.state = None
        # Accumulated path length of this trial, used for shelter reward
        self.total_distance = 0.0
        self.timestep = 0

        # hold-timer: when first entering reward zone start timer; trial ends when timer reaches zero,
        # regardless of whether agent remains inside zone.
        self.dt_ms = hp['T_update']
        self.hold_steps = round(3000 / self.dt_ms)
        self.reward_timer_started = False
        self.reward_hold_remaining = 0

    def _is_valid_position(self, x, y):
        # Check whether the position is inside the disk
        x = x - (self.disk_radius-1)
        y = y - (self.disk_radius-1)
        in_disk = (x**2 + y**2) <= (self.disk_radius-1)**2
        return in_disk 

    def _is_goal(self, x, y):
        # Check whether the position is inside the shelter
        gx, gy = self.goal_center
        dx = (x - gx)
        dy = (y - gy)
        return (dx**2 + dy**2) <= self.goal_radius_cells**2

    def _cross_obstacle(self,newx,newy):
        # The agent cannot cross the obstacle
        return (newy == self.disk_radius-1 and 
                self.obstacle_x_range[0]<=newx<=self.obstacle_x_range[1])
    
    def step(self, action):
        x, y = self.state  
        # Decode action
        if action == 0: dy = 1; dx = -1
        elif action == 1: dy = 1; dx = 0
        elif action == 2: dy = 1; dx = 1
        elif action == 3: dy = 0; dx = -1
        elif action == 4: dy = 0; dx = 1
        elif action == 5: dy = -1; dx = -1
        elif action == 6: dy = -1; dx = 0
        elif action == 7: dy = -1; dx = 1

        if self._is_goal(x, y):
            # Once inside the shelter, the agent cannot leave
            if not self._is_goal(x + dx, y + dy):
                dx = 0
                dy = 0
            
        # The agent cannot cross the obstacle
        if not self._cross_obstacle(x + dx,y + dy) and self._is_valid_position(x + dx, y + dy):
           new_x = x + dx
           new_y = y + dy
        else:
            new_x = x 
            new_y = y 
        
        # Add this step's Euclidean distance to total_distance
        if self._is_goal(x, y):  # distance is not counted inside the shelter
            step_dist = 0.0
        else:
            step_dist = np.sqrt(dx**2 + dy**2)
        self.total_distance += step_dist
        # Increment timestep
        self.timestep += 1
        self.state = (new_x, new_y)
            
        # Start the hold window on first entry into the reward zone
        in_zone = self._is_goal(new_x, new_y)
        # start the reward timer only on the first entry
        if in_zone and not self.reward_timer_started:
            self.reward_timer_started = True
            self.reward_hold_remaining = self.hold_steps

        # if timer started, decrement each step
        if self.reward_timer_started and self.reward_hold_remaining > 0:
            self.reward_hold_remaining -= 1

        # trial ends when the timer has run out after the first entry 
        done = False
        if self.reward_timer_started and self.reward_hold_remaining == 0:
            done = True

        # reward: during the 3s window (timer running) each step the agent is in the reward zone it receives step reward
        reward = 0.0
        if self.reward_timer_started and in_zone and self.reward_hold_remaining >= 0:
            reward = 2*np.sqrt(self.disk_radius**2 + self.obstacle_half_length**2) / float(self.total_distance)  # reward is inversely proportional to path length
  
        return np.array(self.state), reward, done

    def reset(self, seed=None, options=None):
        # Reset
        self.total_distance = 0.0
        self.timestep = 0
        self.reward_timer_started = False
        self.reward_hold_remaining = 0
        # Sample a valid initial position
        while True:
            x = np.random.randint(self.initial_x_range[0], self.initial_x_range[1])
            y = np.random.randint(self.initial_y_range[0], self.initial_y_range[1])
            if self._is_valid_position(x, y):
                self.state = (x, y)
                break
        return np.array(self.state)