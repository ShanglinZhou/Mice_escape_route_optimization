#Task-related input signals
import numpy as np
import matplotlib.pyplot as plt

def generate_td_error(hp):
    batch_size = hp['batch_size']
    dt = hp['dt']
    T = np.int32(hp['T']/dt)
    T_update = np.int32(hp['T_update']/dt)
    gamma = hp['gamma']
    num_In = hp['num_In']
    num_Out = hp['num_Out']
    stim_on = hp['stim_on']
    # Initialize inputs and outputs
    stim = np.zeros((num_In, batch_size, T), dtype='float32')
    target = np.zeros((num_Out, batch_size, T), 'float32')
    target_mask = np.ones((num_Out, batch_size, T), 'float32')
    if not hp.get('baselineMask', 1):  # whether baseline period is included in the loss
        target_mask[:,:,0:stim_on] = 0
    target_mask[:,:,stim_on:stim_on+1*T_update] = 0

    if np.random.rand() < hp['p_noise']:  # probability of presenting S1
        stim[2,:,stim_on:] = 1  # S1 signal
    # Compute TD error
    for b in range(batch_size):
        Q_values = np.random.uniform(-1, 1, np.ceil((T - stim_on)/T_update).astype(int))  # first input channel is Q
        r_values = np.random.uniform(0, 1, np.ceil((T - stim_on)/T_update).astype(int))
        
        for i, t in enumerate(range(stim_on, T, T_update)):
            stim[0, b, t:min(t+T_update, T)] = Q_values[i]
            stim[1, b, t:min(t+T_update, T)] = r_values[i]

            if i>=1 and stim[2, b, t] != 0:  # compute TD error when S1 is 1
                target[0, b, t:min(t+T_update, T)] = r_values[i] + gamma*Q_values[i]- Q_values[i-1]
                target_mask[0, b, t:min(t+T_update//2, T)] = 0

    return stim, target, target_mask

def plot_output(hp, output,label='TD-error'):
    plt.figure(figsize=(12, 8))
    for b in range(hp['batch_size']):
        plt.subplot(hp['batch_size']//4, 4, b+1)
        plt.plot(output[0, b, :], label=label)
        plt.xlabel('Time Step')
        plt.ylabel('Value')
        plt.legend()
    plt.tight_layout()
    plt.show()
    