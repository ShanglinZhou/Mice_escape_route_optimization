import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow
import os
from collections import deque
from scipy import io as scipy_io

class SARSA:
    """
    SARSA agent that uses a pretrained RNN to produce td-error.
    """
    def __init__(self, env, rnn, hp_rnn, alpha=0.1, lambda_=0.9, policy='epsilon_greedy', 
                  epsilon_max=1.0, epsilon_min=0.01, epsilon_decrease_factor=0.9, epsilon_increase_factor=1.1,
                  reward_window=100, reward_improve_threshold=0.0,
                  print_freq = 100, test_freq = 100, test_episodes = 100, test_max_step = 45,
                  suppress_neurons = None,
                  baseline_time = 600):
        self.env = env
        self.rnn = rnn
        self.hp_rnn = hp_rnn
        self.T_update = np.int32(self.hp_rnn['T_update']/self.hp_rnn['dt'])
        self.rnn_BaselineTime = np.int32(baseline_time/self.hp_rnn['dt'])
        self.alpha = alpha    # learning rate
        self.lambda_ = lambda_  # lambda parameter
        self.policy = policy
        self.print_freq = print_freq
        self.test_freq = test_freq
        self.test_episodes = test_episodes
        self.test_max_step = test_max_step
        self.suppress_neurons = suppress_neurons
        # --- adaptive epsilon params ---
        self.epsilon = epsilon_max                    # initial epsilon
        self.epsilon_min = epsilon_min                # minimum epsilon
        self.epsilon_max = epsilon_max                # maximum epsilon
        self.epsilon_decrease_factor = epsilon_decrease_factor    # multiply by this factor when recent reward rises (decrease epsilon)
        self.epsilon_increase_factor = epsilon_increase_factor    # multiply by this factor when recent reward falls (increase epsilon)
        self.reward_window = reward_window              # window size for recent average reward (episodes)
        self.reward_improve_threshold = reward_improve_threshold    # threshold for improvement/decline (can be 0)
        self.recent_rewards = deque(maxlen=self.reward_window)
        self.prev_reward_mean = None

        # initialize RNN baseline r-state
        r0, _ = self.rnn.forward(np.zeros((3,self.rnn_BaselineTime), dtype='float32'),
                                  suppress_neurons=self.suppress_neurons)
        self.r0 = r0
        # RNN activity of the current training trial; reset in initialize_rnn and appended on each update
        self.rnn_activities = []
        # Trajectory of the current training trial
        self.trajectory = []
        # Q table init (discrete grid)
        x_grid = env.disk_radius*2-1
        y_grid = x_grid

        x_coords, y_coords = np.indices((x_grid, y_grid))
        center = env.disk_radius-1  
        distances = np.sqrt((x_coords - center)**2 + (y_coords - center)**2)
        valid_mask = distances <= env.disk_radius-1
        self.valid_mask = valid_mask
        # Q init: upward actions (0,1,2) start higher because the goal is above
        self.q_table = np.zeros((x_grid, y_grid, env.action_space.n))
        self.eligibility_traces = np.zeros_like(self.q_table)
        # Action map (matches EnvRL.step)
        action_map = {
            0: (-1, 1),   # dy=1, dx=-1
            1: (0, 1),    # dy=1, dx=0
            2: (1, 1),    # dy=1, dx=1
            3: (-1, 0),   # dy=0, dx=-1
            4: (1, 0),    # dy=0, dx=1
            5: (-1, -1),  # dy=-1, dx=-1
            6: (0, -1),   # dy=-1, dx=0
            7: (1, -1),   # dy=-1, dx=1
        }
        # Initialize Q for each valid state and set invalid actions to 0
        for ix in range(x_grid):
            for iy in range(y_grid):
                if not valid_mask[ix, iy]:
                    continue  # skip states outside the disk
                
                for action in range(env.action_space.n):
                    dx, dy = action_map[action]
                    new_x = ix + dx
                    new_y = iy + dy
                    
                    # Check whether the action is valid
                    is_valid_action = (
                        env._is_valid_position(new_x, new_y) and 
                        not env._cross_obstacle(new_x, new_y)
                    )
                    
                    if is_valid_action:
                        # Valid actions: upward actions start with higher values
                        if action in [0, 1, 2]:  # upward actions
                            self.q_table[ix, iy, action] = np.random.uniform(0.2, 0.3)
                        else:  # other valid actions
                            self.q_table[ix, iy, action] = np.random.uniform(0.1, 0.2)
                    else:
                        # Invalid actions are set to 0
                        self.q_table[ix, iy, action] = 0.0

        print(f"Note that Q initialization:\n"
              f" - Forward actions (0,1,2) ~ Uniform(0.2, 0.3) for valid moves\n"
              f" - Other valid actions ~ Uniform(0.1, 0.2)\n"
              f" - Invalid actions = 0.0\n")

    def save_model(self, savepath):
        directory = os.path.dirname(savepath)
        if directory:  # ensure the path exists
            os.makedirs(directory, exist_ok=True)
        # ensure file extension .npz
        if not savepath.endswith('.npz'):
            savepath = savepath + '.npz'
        # package q_table and key training params
        np.savez_compressed(
            savepath,
            q_table=self.q_table,
            alpha=self.alpha,
            policy=self.policy,
            epsilon=self.epsilon,
            epsilon_min=self.epsilon_min,
            epsilon_max=self.epsilon_max,
            epsilon_decrease_factor=self.epsilon_decrease_factor,
            epsilon_increase_factor=self.epsilon_increase_factor,
            reward_window=self.reward_window,
            reward_improve_threshold=self.reward_improve_threshold,
            suppress_neurons=np.array(self.suppress_neurons, dtype=object)
        )
        print(f"Model and metadata saved to: \n{savepath}\n")

    def load_model(self, model_path):
        data = np.load(model_path, allow_pickle=True)
        self.q_table = data['q_table']
        self.alpha = float(data['alpha'].tolist())
        self.policy = str(data['policy'].tolist())
        self.epsilon = float(data['epsilon'].tolist())
        self.epsilon_min = float(data['epsilon_min'].tolist())
        self.epsilon_max = float(data['epsilon_max'].tolist())
        self.epsilon_decrease_factor = float(data['epsilon_decrease_factor'].tolist())
        self.epsilon_increase_factor = float(data['epsilon_increase_factor'].tolist())
        self.reward_window = int(data['reward_window'].tolist())
        self.reward_improve_threshold = float(data['reward_improve_threshold'].tolist())
        val = data['suppress_neurons']
        try:
            sn = val.tolist()
        except Exception:
            sn = None
        self.suppress_neurons = sn
        print(f"Loaded q_table and metadata from: {model_path}")

    def choose_action(self, state, policy='epsilon_greedy'):  
        if policy == 'epsilon_greedy':
            """Select an action with an epsilon-greedy policy"""
            if np.random.uniform() < self.epsilon:
                return self.env.action_space.sample()
            else:
                return np.argmax(self.q_table[state[0],state[1],:])
                
        elif policy == 'softmax':
            """Select an action with a softmax policy"""
            raise NotImplementedError("Softmax policy not implemented yet.")
    
    def initialize_rnn(self, state, action):
        """
        Initialize RNN before processing the first transition's update.
        Builds a stim where S1 ramps from 0->1 and calls self.rnn.forward.
        Sets self.rnn.r0 to the resulting final r-state.
        """
        T = self.T_update
        stim = np.zeros((3, T), dtype='float32')
        stim[0, :] = float(self.q_table[state[0], state[1], action])
        stim[1, :] = 0.0
        stim[2, :] = np.linspace(0.0, 1.0, T, dtype='float32')
        r_state, td_error = self.rnn.forward(stim, self.r0[:,-1],
                                    suppress_neurons=self.suppress_neurons)
        self.rnn.r0 = r_state[:,-1]  # save the final r state

        self.rnn_activities = []  # reset RNN activity log
        self.rnn_activities.append(np.mean(r_state[:,-self.T_update//2:],axis=1))

        return self.r0, r_state, td_error
    
    def update(self, state, action, reward, next_state, next_action):
        """
        Update Q-table using the transition (s,a,r,s',a'):
        Returns new r-state and td_error.
        """
        # get Q(s',a')
        Q_next = self.q_table[next_state[0], next_state[1], next_action]

        # prepare stim for rnn: stim[0]=Q_next, stim[1]=r, stim[2]=1
        stim = np.zeros((3, self.T_update), dtype='float32')
        stim[0, :] = Q_next
        stim[1, :] = reward
        stim[2, :] = 1.0

        # call pretrained rnn to get td-error (and r-state)
        rnn_r, td_error = self.rnn.forward(stim, self.rnn.r0,
                                    suppress_neurons=self.suppress_neurons)

        # guard and clip td_error
        td_error = np.nan_to_num(td_error)  # replace NaN with 0
        td_error = np.clip(td_error, -3, 3)  # clip TD error
        td_error = np.mean(td_error[:,-self.T_update//2:])
        
        # --- SARSA(λ) Q update with eligibility traces ---
        self.eligibility_traces *= self.lambda_  # decay eligibility traces
        # Update eligibility of the current state-action pair
        self.eligibility_traces[state[0], state[1], action] = 1
        # Update Q values of all state-action pairs
        self.q_table += self.alpha * td_error * self.eligibility_traces
        self.q_table = np.clip(self.q_table, -1.0, 1.0)  # clip Q values
        
        # update rnn baseline state to maintain continuity
        self.rnn.r0 = rnn_r[:,-1]

        # append rnn activities for this update
        self.rnn_activities.append(np.mean(rnn_r[:,-self.T_update//2:],axis=1))

        return rnn_r, td_error
    def train(self, episodes=1000, max_time_ms=30*1000, save_thr=None, save_win=10, save_prefix="", save_trailInfo=False):
        """
        For each episode, collect transitions and update Q-table once:
        For each transition (s,a,r,s',a') form stim with stim[0]=Q(s',a'), stim[1]=r, stim[2]=1,
        call rnn.forward(...) -> td_error, then Q[s,a] += alpha * td_error.
        
        Args:
            episodes: Number of training episodes
            max_time_ms: Maximum time per episode in milliseconds
            save_thr: List of reward thresholds for model saving
            save_win: Moving average window for threshold checking
            save_prefix: Prefix for saving trained models
            save_trailInfo: If True, save all trajectories, RNN activities, td_pred, and td_true to .mat file after training
        """
        # Initialize lists for trajectory collection if needed
        if save_trailInfo:
            all_trajectories = []
            all_rnn_activities = []
            all_td_preds = []
            all_td_trues = []
        
        max_step = int(max_time_ms / self.env.dt_ms)
        success_list = []
        return_list = []

        for episode in range(1, episodes+1):
            state = self.env.reset()
            action = self.choose_action(state, self.policy)
            self.initialize_rnn(state, action)
            self.trajectory = [state]  # reset trajectory log
            total_reward = 0.0
            step = 0
            self.eligibility_traces.fill(0)  # reset eligibility traces at episode start
            if save_trailInfo:
                ep_td_preds = [0] # so that len(ep_td_preds) == len(trajectory) == len(rnn_activities)
                ep_td_trues = [0] 
                Q_last = self.q_table[state[0], state[1], action]
                gamma = self.hp_rnn['gamma']
            while step < max_step:
                next_state, reward, done = self.env.step(action)
                next_action = self.choose_action(next_state, self.policy)
                _, td_pred = self.update(state, action, reward, next_state, next_action)
                if save_trailInfo:
                    ep_td_preds.append(td_pred)
                    Q_next = self.q_table[next_state[0], next_state[1], next_action]
                    td_true = reward + gamma * Q_next - Q_last
                    ep_td_trues.append(td_true)
                    Q_last = Q_next
                state = next_state
                action = next_action
                self.trajectory.append(state)  # record trajectory
                total_reward += reward
                step += 1
                if done:
                    break
            success_list.append(reward > 0 and done)
            return_list.append(total_reward)
            
            # save trajectory and rnn_activities if requested
            if save_trailInfo:
                all_trajectories.append(np.array(self.trajectory))
                all_rnn_activities.append(np.array(self.rnn_activities))
                all_td_preds.append(np.array(ep_td_preds))
                all_td_trues.append(np.array(ep_td_trues))
            
            # check for model saving
            if save_thr is not None:
               if episode >= save_win:
                   recent_avg = np.mean(return_list[-save_win:])
                   for thr in save_thr:
                       if recent_avg >= thr:
                           self.save_model(f"{save_prefix}_CrossThr{thr}")
                           save_thr.remove(thr) # avoid multiple saves for same thr
                           print(f"--- Save model at episode {episode} crossing threshold {thr}")

            # decay exploration parameters each episode
            self.recent_rewards.append(total_reward)
            if len(self.recent_rewards) >= self.reward_window:
                recent_mean = float(np.mean(self.recent_rewards))
                prev_mean = self.prev_reward_mean if self.prev_reward_mean is not None else recent_mean
                if recent_mean > prev_mean + self.reward_improve_threshold:
                    # reward improved -> decrease epsilon
                    self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decrease_factor)
                elif recent_mean < prev_mean - self.reward_improve_threshold:
                    # reward declined -> increase epsilon
                    self.epsilon = min(self.epsilon_max, self.epsilon * self.epsilon_increase_factor)
                else:
                    # no significant change -> keep epsilon
                    pass
                self.prev_reward_mean = recent_mean

            # logging
            if episode % self.print_freq == 0:
                start_idx = max(0, len(return_list) - self.print_freq)
                ave_success = sum(success_list[start_idx:]) / max(1, len(success_list[start_idx:]))
                ave_return = sum(return_list[start_idx:]) / max(1, len(return_list[start_idx:]))
                print(f"Episode {episode}/{episodes} epsilon={self.epsilon:.2f} "
                      f"ave_success={ave_success:.2f} "
                      f"ave_return={ave_return:.4f}")
            # periodic testing (evaluation)
            if self.test_freq > 0 and episode % self.test_freq == 0:
                test_avg = self.test(episodes=self.test_episodes, max_step=self.test_max_step)
                print(f"--- Eval at episode {episode}: test_avg_reward (over {self.test_episodes}) = {test_avg:.4f} ---")
        
        # Save trajectories and activities if requested
        if save_trailInfo:
            self.save_training_data(save_prefix, all_trajectories, all_rnn_activities, all_td_preds, all_td_trues)
        
        return success_list, return_list

    def save_training_data(self, save_prefix, all_trajectories, all_rnn_activities, all_td_preds, all_td_trues):
        """
        Save all trajectories, RNN activities and TD predictions during training to a .mat file.
        
        Args:
            save_prefix: Prefix for saving (will append '_training_data.mat')
            all_trajectories: List of trajectory arrays from training
            all_rnn_activities: List of RNN activity arrays from training
            all_td_preds: List of td_pred arrays from training
            all_td_trues: List of td_true arrays from training
        """
        if not all_trajectories:
            print("Warning: No trajectories were collected during training.")
            return
        
        # Create save path
        save_path = save_prefix + '_training_data.mat'
        
        # Create directory if needed
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        
        # Prepare data for .mat format (convert list of arrays to cell-like structure)
        mat_data = {
            'trajectories': np.empty(len(all_trajectories), dtype=object),
            'rnn_activities': np.empty(len(all_rnn_activities), dtype=object),
            'td_preds': np.empty(len(all_td_preds), dtype=object),
            'td_trues': np.empty(len(all_td_trues), dtype=object),
            'num_episodes': len(all_trajectories),
            # env metadata
            'env_dt_ms': float(self.env.dt_ms),
            'env_grid_cm': np.array(self.env.grid_cm, dtype=float),
            'env_goal_center': np.array(self.env.goal_center, dtype=float),
            'env_goal_radius_cells': float(self.env.goal_radius_cells),
            'env_obstacle_x_range': np.array(self.env.obstacle_x_range, dtype=float),
            'env_disk_center': np.array(self.env.disk_center, dtype=float),
            # rnn metadata
            'rnn_N_VTA': int(self.rnn.N_VTA),
            'rnn_N_vPAG': int(self.rnn.N_vPAG),
            'rnn_P_DA_VTA': float(self.rnn.P_DA_VTA),
            'rnn_P_Glut_VTA': float(self.rnn.P_Glut_VTA),
            'rnn_P_GABA_VTA': float(self.rnn.P_GABA_VTA),
            'rnn_P_inh_vPAG': float(self.rnn.P_inh_vPAG)
        }
        
        # Fill in the object arrays
        for i, traj in enumerate(all_trajectories):
            mat_data['trajectories'][i] = traj
        for i, activities in enumerate(all_rnn_activities):
            mat_data['rnn_activities'][i] = activities
        for i, td_pred in enumerate(all_td_preds):
            mat_data['td_preds'][i] = td_pred
        for i, td_true in enumerate(all_td_trues):
            mat_data['td_trues'][i] = td_true
        
        # Save to .mat file
        scipy_io.savemat(save_path, mat_data, oned_as='row')
        print(f"Saved training data for {len(all_trajectories)} episodes to: {save_path}")

    def test(self, episodes=10, max_step=10000):
        """Evaluate training results"""
        total_rewards = []
        for _ in range(episodes):
            state = self.env.reset()
            total_reward = 0
            step = 0
            while step < max_step:
                # action = self.choose_action(state,self.policy)
                action = np.argmax(self.q_table[state[0],state[1],:])
                state, reward, done = self.env.step(action)
                step += 1
                total_reward += reward    
                if done:
                    break
            total_rewards.append(total_reward)
        return np.mean(total_rewards)

    def visualize_q_table(self):
        """Visualize best-action as a 2D vector field (arrow at each valid state)"""
        x_grid, y_grid, _ = self.q_table.shape
        best_actions = np.argmax(self.q_table, axis=2)

        # action -> (dx, dy) mapping (matches EnvRL.step)
        action_map = {
            0: (-1, 1),
            1: (0, 1),
            2: (1, 1),
            3: (-1, 0),
            4: (1, 0),
            5: (-1, -1),
            6: (0, -1),
            7: (1, -1),
        }

        fig, ax = plt.subplots(figsize=(6,6))
        ax.set_aspect('equal')

        # draw disk boundary
        center = (self.env.disk_radius-1, self.env.disk_radius-1)
        circle = plt.Circle(center, radius=self.env.disk_radius-0.5, fill=False, color='k', linewidth=1.0)
        ax.add_patch(circle)

        # draw obstacle as a filled rectangle band at the obstacle y
        try:
            ox0, ox1 = self.env.obstacle_x_range
            oy = self.env.disk_radius-1
            # small height for visualization
            rect = plt.Rectangle((ox0, oy-0.1), ox1-ox0, 0.2, color='0.8')
            ax.add_patch(rect)
        except Exception:
            pass

        # draw goal zone
        try:
            gx, gy = self.env.goal_center
            gr = self.env.goal_radius_cells
            goal_circ = plt.Circle((gx, gy), radius=gr, color='green', alpha=0.25)
            ax.add_patch(goal_circ)
        except Exception:
            pass

        # plot arrows for each valid cell
        for ix in range(x_grid):
            for iy in range(y_grid):
                if not self.valid_mask[ix, iy] or self.env._cross_obstacle(ix, iy):
                    continue
                a = int(best_actions[ix, iy])
                dx, dy = action_map.get(a, (0,0))
                # scale arrow length for readability
                length = 0.4
                color = f'C{a % 10}'
                arr = FancyArrow(ix, iy, dx*length, dy*length,
                                 width=0.12, length_includes_head=True, color=color)
                ax.add_patch(arr)

        ax.set_xlim(-1, x_grid)
        ax.set_ylim(-1, y_grid)
        # ax.set_xticks([])
        # ax.set_yticks([])
        ax.set_title('Q-table best-action field')
        plt.tight_layout()
        plt.show()
