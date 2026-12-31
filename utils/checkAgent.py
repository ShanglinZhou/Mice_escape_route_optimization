#%%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import matplotlib as mpl
from matplotlib.collections import LineCollection
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False  # render minus signs correctly
plt.rcParams['svg.fonttype'] = 'none'

def generateTrajectoryAndActivities(agent, hp, max_step=20, stop_on_first_reward=False):
    initial_q_table = np.copy(agent.q_table)
    env = agent.env
    state = env.reset()
    action = agent.choose_action(state, agent.policy)
    agent.initialize_rnn(state, action)  # initialize RNN

    trajectory = [state]  # record coordinate trajectory
    rnn_activities = []   # record RNN activity once per step
    td_preds = []        # record network TD error once per step
    td_trues = []        # record true TD error once per step
    totalreward = 0
    step = 0
    agent.eligibility_traces.fill(0)  # reset eligibility traces at episode start
    Q_last = agent.q_table[state[0], state[1], action]
    done = False
    while step < max_step:
        next_state, reward, done = agent.env.step(action)
        next_action = agent.choose_action(next_state, agent.policy)
        Q_next = agent.q_table[next_state[0], next_state[1], next_action]
        rnn_r, td_pred = agent.update(state, action, reward, next_state, next_action)

        td_preds.append(td_pred)
        td_trues.append(reward + hp['gamma']*Q_next- Q_last)
        Q_last = Q_next
        rnn_activities.append(np.mean(rnn_r[:,-agent.T_update//2:],axis=1))
        trajectory.append(next_state)
        step += 1
        totalreward += reward    
        state = next_state
        action = next_action
        if stop_on_first_reward and reward > 0:
            break
        if done:
            break
    # restore the q table
    agent.q_table[:] = initial_q_table
    rnn_activities = np.array(rnn_activities)
    td_preds = np.array(td_preds)
    td_trues = np.array(td_trues)
    trajectory = np.array(trajectory)
    return trajectory, totalreward, done, rnn_activities, td_preds, td_trues

def plot_schematic_trajectory(env, traj_arr, outpath=None, title=None, normal=True):
    disk_r = env.disk_radius
    center = (disk_r-1, disk_r-1)
    mm_to_inch = 1/25.4  # 1 inch = 25.4 mm
    fig, ax = plt.subplots(figsize=(35. * mm_to_inch, 30. * mm_to_inch))
    # draw disk
    circ = Circle(center, disk_r, edgecolor='k', facecolor='lightgray', alpha=0.3)
    ax.add_patch(circ)
    # obstacle as a thin rectangle across midline using obstacle_x_range at y=disk_r
    ox0, ox1 = env.obstacle_x_range
    rect = Rectangle((ox0, disk_r-1-0.25), ox1-ox0+1, 0.5, color='saddlebrown', alpha=0.8)
    ax.add_patch(rect)
    # goal / safe zone
    gx, gy = env.goal_center
    goal = Circle((gx, gy), env.goal_radius_cells, facecolor='green', edgecolor='k', alpha=0.5)
    ax.add_patch(goal)

    # convert to array and draw trajectory as colored line (time -> color)
    traj_arr = np.asarray(traj_arr)
    if traj_arr.ndim == 2 and traj_arr.shape[1] == 2 and traj_arr.shape[0] > 1:
        # segments for colored line
        points = traj_arr.reshape(-1,1,2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        t_steps = np.arange(traj_arr.shape[0]-1)

        dt_ms = env.dt_ms
        times_s = (t_steps * dt_ms) / 1000.0

        # fix colorbar range to 0-7 seconds
        if normal:
            norm = mpl.colors.Normalize(vmin=0.0, vmax=7.0)
        else:
            norm = mpl.colors.Normalize(vmin=0.0, vmax=30.0)
        lc = LineCollection(segments, cmap='viridis', norm=norm, linewidths=0.5)
        lc.set_array(times_s)
        ax.add_collection(lc)
        cbar = plt.colorbar(lc, ax=ax)
        cbar.set_label('Time (s)')
        # set ticks 0..7s
        if normal:
            cbar.set_ticks(np.linspace(0, 7, 8))
            cbar.set_ticklabels([f"{t:.0f}" for t in np.linspace(0, 7, 8)])
        else:
            cbar.set_ticks(np.linspace(0, 30, 6))
            cbar.set_ticklabels([f"{t:.0f}" for t in np.linspace(0, 30, 6)])
        cbar.ax.tick_params(direction='in', length=1, width=1, colors='black')
        # draw simple solid line connecting first->last (for legend color)
        # ax.plot(traj_arr[:,0], traj_arr[:,1], color='k', linewidth=0.5, alpha=0.25)

        # mark start position
        start = traj_arr[0]
        ax.plot(start[0], start[1], marker='o', color='tab:blue', markersize=2, label='trial start')

    # aesthetics: remove ticks, set limits and aspect
    ax.set_xlim(-1, env.diameter+1)
    ax.set_ylim(-1, env.diameter+1)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    # legend: include start and safe zone proxy
    # proxy_start = Line2D([0],[0], marker='o', color='w', markerfacecolor='tab:blue', markersize=8, linestyle='None')
    # proxy_safe = mpl.patches.Patch(facecolor='green', edgecolor='k', alpha=0.5)
    # ax.legend([proxy_start, proxy_safe], ['Trial Start', 'Shelter'], loc='upper right')
    plt.gca().spines['left'].set_visible(False)
    plt.gca().spines['bottom'].set_visible(False)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    if title:
        ax.set_title(title)
    if outpath:
        svg_path = outpath + '.svg'
        plt.savefig(svg_path, format='svg', dpi=300, bbox_inches='tight')
    plt.show()


def plot_td_errors(env, td_pred, td_true=None, outpath=None, title=None, normal = True):
    mm_to_inch = 1/25.4
    plt.figure(figsize=(30. * mm_to_inch, 12. * mm_to_inch))
    n = len(td_pred)
    dt_ms = env.dt_ms
    times_s = np.arange(n) * dt_ms / 1000.0

    plt.plot(times_s[1:], td_pred[1:], label='module output', color='tab:orange')
    if td_true is not None and len(td_true)==len(td_pred):
        plt.plot(times_s[1:], td_true[1:], label='ground truth', color='tab:blue', linestyle='--')
    plt.xlabel('Time (s)')
    plt.ylabel('TD error')
    plt.ylim(-0.1,1.1)
    if normal:
        plt.xticks(np.linspace(0, np.floor(times_s[-1]), 3))  
    else:
        plt.xticks(np.linspace(0, np.ceil(times_s[-1]), 4))  
    plt.locator_params(axis='y', nbins=3) 
    # plt.legend()
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    if title:
        plt.title(title)
    if outpath:
        svg_path = outpath + '.svg'
        plt.savefig(svg_path, format='svg', dpi=300, bbox_inches='tight')
    plt.show()
