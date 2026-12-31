#%%
import numpy as np
import pickle
import matplotlib.pyplot as plt
import os
from scipy.io import savemat
from utils.model_np import RNN_Numpy
from utils.task import generate_td_error, plot_output
from utils.SARSA_tdRNN import SARSA
from utils.EnvRL import DiskWorldEnv

# Loop for training SARSAS agent with tdRNN
mode = 'normal' # 'normal' or 'suppressCCK' or 'suppressDA2CCK'

rnn_postfix = "final"

ALPHA = 0.1 # learning rate
LAMBDA = 0.6 # lambda for SARSA(lambda)
POLICY = 'epsilon_greedy'
if POLICY == 'epsilon_greedy':
    EPSILON_MIN = 0.1
    EPSILON_MAX = 0.3
    EPSILON_DECREASE_FACTOR = 0.6
    EPSILON_INCREASE_FACTOR = 1.2
    REWARD_WINDOW = 1
    REWARD_IMPROVE_THRESHOLD = 0.0
PRINT_FREQ = 1
TEST_FREQ = 10
TEST_EPISODES = 10
TEST_MAX_STEP = 45
BASELINETIME = 800 # ms

# Short folder name keeps Windows paths under MAX_PATH.
# Agent hyperparameters above match the final-figure models.
agent_postfix = "final"
rnn_path = rf"rnn_trained/{rnn_postfix}/"
savepath = rf"agent_trained/{rnn_postfix}/"


save_win = None # moving average window for saving model
save_thr_template = None # when recent average reward crosses save_thr, save model
save_trailInfo = True # whether to save detailed trial info during training
max_episodes = 20
reward_list_all = []
seed_min = 0
seed_max = 20
for seed in range(seed_min, seed_max):
    rnn_filename = f"seed{seed}"
    save_prefix = rf"{savepath}{mode}/seed{seed}"
    with open(rnn_path + "hp" + rnn_filename + '.pkl', 'rb') as f:
        hp = pickle.load(f)
    hp['batch_size'] = 1
    np.random.seed(seed)
    import random; random.seed(seed)
    rnn = RNN_Numpy(hp, rnn_path + f'{rnn_filename}.npz')

    # initialize environment and agent
    env = DiskWorldEnv(hp)
    if mode == 'normal':
        SUPPRESS_NEURONS = None 
    elif mode == 'suppressCCK':
        SUPPRESS_NEURONS=list( range(rnn.N_VTA, rnn.N_VTA + int(rnn.N_vPAG*(1-hp['P_inh_vPAG']))) )
    elif mode == 'suppressDA2CCK':
        SUPPRESS_NEURONS = None 
        rnn.ww[rnn.N_VTA:rnn.N_VTA+int(rnn.N_vPAG*(1-hp['P_inh_vPAG'])), rnn.da_idx] = 0
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'normal', 'suppressCCK', or 'suppressDA2CCK'.")

    agent = SARSA(env, rnn, hp, alpha=ALPHA, lambda_=LAMBDA, policy=POLICY,
                epsilon_max=EPSILON_MAX, epsilon_min=EPSILON_MIN,
                epsilon_decrease_factor=EPSILON_DECREASE_FACTOR, epsilon_increase_factor=EPSILON_INCREASE_FACTOR,
                reward_window=REWARD_WINDOW, reward_improve_threshold=REWARD_IMPROVE_THRESHOLD,
                print_freq=PRINT_FREQ, test_freq=TEST_FREQ, test_episodes=TEST_EPISODES, test_max_step=TEST_MAX_STEP,
                suppress_neurons=SUPPRESS_NEURONS,
                baseline_time=BASELINETIME)
    print(f"\n=== Training agent using RNN  (seed={seed}) ===")
    # start training
    save_thr = save_thr_template.copy() if save_thr_template is not None else None # Create a new copy for each training seed
    _, reward_list = agent.train(episodes=max_episodes, max_time_ms=30*1000, 
                                 save_thr=save_thr, save_win = save_win, save_prefix=save_prefix,
                                 save_trailInfo=save_trailInfo) 
    agent.save_model(f"{save_prefix}_Train{max_episodes}") # also save the final model
    
    # combine reward lists for this seed and append to global list
    reward_list_all.append(list(reward_list))

# after all seeds: save reward_list_all and plot learning curve with SEM
# make rectangular array (pad with nan if lengths differ)
max_len = max(len(r) for r in reward_list_all)
arr = np.full((len(reward_list_all), max_len), np.nan, dtype=float)
for i, r in enumerate(reward_list_all):
    arr[i, :len(r)] = r

# save aggregated rewards
out_mat = os.path.join(savepath, f"{mode}/reward_list_all_seed{seed_min}-{seed_max - 1}.mat")

savemat(out_mat, {'reward_list_all': arr})
print(f"Saved aggregated rewards to: {out_mat}")

# plot raw-learning-curve
x = np.arange(1, max_len + 1)
plt.figure(figsize=(10,6))
for i in range(arr.shape[0]):
    plt.plot(x, arr[i, :], label=f'seed {i+seed_min}')

plt.xlabel('Training episode')
plt.ylabel('Reward')
plt.title(f'Learning curve')
# plt.legend()
plt.show()

#%%
# --- smoothing before plotting ---
def moving_average(x, window_len):
    """
    Smooth x with a symmetric moving average without end-drop artefacts.
    Pads the signal by repeating edge values before convolution so the
    smoothed result preserves edge behaviour.
    """
    x = np.asarray(x, dtype=float)
    if window_len <= 1 or len(x) == 0:
        return x.copy()
    # ensure odd window for symmetry
    if window_len % 2 == 0:
        window_len -= 1
    window_len = max(1, min(window_len, len(x)))
    pad = window_len // 2
    # pad by repeating edge values to avoid artificial drop at ends
    x_padded = np.pad(x, (pad, pad), mode='edge')
    kernel = np.ones(window_len, dtype=float) / window_len
    y_padded = np.convolve(x_padded, kernel, mode='same')
    # extract central region corresponding to original signal
    start = pad
    end = start + len(x)
    return y_padded[start:end]

# compute mean and sem across seeds (ignore nan)
mean_curve = np.nanmean(arr, axis=0)
counts = np.sum(~np.isnan(arr), axis=0)
sem_curve = np.nanstd(arr, axis=0, ddof=0) / np.sqrt(np.maximum(1, counts))
# choose smoothing window (adjust as needed)
default_win = 101
auto_win = max(3, int(len(mean_curve) / 50) | 1)  # ensure odd via bitwise OR 1
window_len = min(default_win, auto_win, len(mean_curve))
sm_mean = moving_average(mean_curve, window_len)
sm_sem = moving_average(sem_curve, window_len)

# plot learning curve (plot raw faint and smoothed prominently)
x = np.arange(1, len(mean_curve) + 1)
plt.figure(figsize=(10,6))
plt.plot(x, sm_mean, color='tab:blue', linewidth=2.0, label=f'mean reward')
plt.fill_between(x, sm_mean - sm_sem, sm_mean + sm_sem, color='tab:blue', alpha=0.3, label='SEM')
plt.xlabel('Training episode')
plt.ylabel('Reward')
plt.title(f'Learning curve')
plt.grid(False)
plt.show()

# %%
# visualize trajectory and RNN activities for a trained agent
from utils.checkAgent import generateTrajectoryAndActivities, plot_td_errors, plot_schematic_trajectory
trajectory, totalreward, done, rnn_activities, td_preds, td_trues = generateTrajectoryAndActivities (agent, hp, max_step=int(30*1000/env.dt_ms), stop_on_first_reward=1)
plot_schematic_trajectory(env,trajectory)
plot_td_errors(env, td_preds,td_trues)
print(f"Total reward in trajectory: {totalreward}")

# %%
# display postfix information
print(f"{rnn_postfix}\n")
print(f"{agent_postfix}\n")