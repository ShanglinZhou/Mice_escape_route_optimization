#%% RNN Training Loop
import numpy as np
import tensorflow as tf
import time
import datetime
import scipy
import os
import sys
from utils.model_GPU import RNN_Dale
from utils.task import generate_td_error, plot_output
import matplotlib.pyplot as plt

tf.config.set_visible_devices([], 'GPU') # comment to use gpu

#Hyperparameter Dict
hp = {
    'task':     'td_error',  
    'train_w_flag': True, # True to train recurrent weights
    'train_wout_flag': True, # True to output recurrent weights
    'train_win_flag': True, # True to input recurrent weights
    'gamma': 0.95,
    'n_trials': 1000000,
    'N_VTA': 200,
    'N_vPAG': 200,
    'P_DA_VTA': 0.60,   # DA excitatory neurons proportion
    'P_Glut_VTA': 0.05, # Glutamatergic excitatory neurons proportion
    'P_GABA_VTA': 0.35, # GABAergic inhibitory neurons proportion
    'P_inh_vPAG': 0.2,  # Keep original vPAG proportion
    'num_In':   3, # number of inputs 
    'num_Out':  1,# number of outputs 
    'gain':     0.5,  # gain for the connectivity weight initialization
    'apply_dale': True, # True to allow Exc and Inh weights
    'P_rec':    0.5,  #connectivity probability
    'w_dist': 'gamma', #  weight distribution (Gaussian or Gamma)

    'activation': 'relu',  #activation function (sigmoid, relu)

    'dt':       10,  # discretization time step, ms
    
    'learning_rate':    0.001,  # learning rate
    'loss_thr':   0.02,  #loss threshold (when to stop training)
    'eval_freq':        100,  # how often to evaluate task performance                     
    'eval_tr':          20,  # number of trials for evaluation
    'batch_size':   64,
    'SEED':    None,
    'stim_on_min_ms':400,
    'stim_on_max_ms':1000,
    'baselineMask': 0  # whether baseline period is included in the loss
}
# Calculate neuron numbers
n_DA_VTA = int(hp['N_VTA'] * hp['P_DA_VTA'])
n_Glut_VTA = int(hp['N_VTA'] * hp['P_Glut_VTA'])
n_GABA_VTA = int(hp['N_VTA'] * hp['P_GABA_VTA'])
n_inh_vPAG = int(hp['N_vPAG'] * hp['P_inh_vPAG'])
hp['tau_rnn'] = np.concatenate([
    # VTA neurons
    np.full(n_DA_VTA, 100),    # DA excitatory neurons
    np.full(n_Glut_VTA, 80),   # Glutamatergic excitatory neurons  
    np.full(n_GABA_VTA, 50),   # GABAergic inhibitory neurons
    # vPAG neurons
    np.full(hp['N_vPAG'] - n_inh_vPAG, 80),  # vPAG excitatory neurons
    np.full(n_inh_vPAG, 50)    # vPAG inhibitory neurons
])
hp['N'] = hp['N_VTA'] + hp['N_vPAG']
hp['T']= np.int32(6000)
hp['T_update'] = np.int32(400)
hp['p_noise'] = 1  # probability of presenting S1
hp['sigma'] = 0.02 # noise level
hp['b_rec0'] = np.zeros((hp['N'],1))
hp['b_out0'] = np.zeros((hp['num_Out'],1))      
# Short folder name keeps Windows paths under MAX_PATH.
# Hyperparameters above match the final-figure models.
rnn_postfix = "final"
savepath = rf"rnn_trained/{rnn_postfix}"
# create save directory if not exist
if not os.path.exists(savepath):
    os.makedirs(savepath)
# Training Loop Starts here
for SEED in range(0,20):
    # set mode to train
    Mode = 'train'  
    hp['SEED'] = SEED
    print("Random Seed = ", hp['SEED'])
    np.random.seed(hp['SEED'])
    tf.random.set_seed(hp['SEED'])
    
    #new rnn
    rnn = RNN_Dale(hp)
    fname_time = datetime.datetime.now().strftime("%Y_%m_%d_%H%M")
    print("Create a new rnn for training ... " + fname_time)
        
    #% Train the network
    #        wrap everything into one function to speed up training
    @tf.function
    def train_step(stim,target,target_mask):
        with tf.GradientTape(persistent=False) as tape:
            t_r, t_o, t_o_net, t_loss = rnn(stim,target,target_mask)
    
        grads = tape.gradient(t_loss, rnn.train_var)
        clipmin = -10
        clipmax = 10
        for i in range(len(grads)):
            grads[i] = tf.where(tf.math.is_nan(grads[i]), 0., grads[i])
            grads[i] = tf.where(tf.math.is_inf(grads[i]), 0., grads[i])                  
            grads[i] = tf.clip_by_value(grads[i],clipmin,clipmax)

        optimizer.apply_gradients(zip(grads,rnn.train_var))
        
        del tape
        return  t_r, t_o, t_o_net, t_loss

    if Mode == 'train':
        print('TRAINING STARTED ...')
        optimizer = tf.keras.optimizers.Adam(learning_rate = hp['learning_rate'])
        training_success = False
        
        losses = np.zeros((hp['n_trials'],))
        lossEvals = np.zeros((hp['n_trials'],))
        evalCount = 0

        start_time = time.time()
        
        for tr in range(hp['n_trials']):         
            hp['stim_on'] = np.int32(np.random.uniform(hp['stim_on_min_ms'], hp['stim_on_max_ms'])/hp['dt'])
            stim,target,target_mask = generate_td_error(hp)  
            
            # Train using backprop
            t_r, t_o, t_o_net, t_loss = train_step(stim, target, target_mask)
            losses[tr] = t_loss
    
            # Evaluate the model and determine if the training termination criteria are met
            if (tr-1)%hp['eval_freq'] == 0:
                eval_losses = np.zeros((hp['eval_tr'],1))              
                
                for ii in range(hp['eval_tr']):                                                                    
                    hp['stim_on'] = np.int32(np.random.uniform(hp['stim_on_min_ms'], hp['stim_on_max_ms'])/hp['dt'])
                    stim,target,target_mask = generate_td_error(hp)
                    t_r, t_out, t_out_net, t_loss  = rnn(stim,target,target_mask)                       
                    
                    eval_losses[ii,0] = t_loss.numpy()
    
                eval_loss_mean = np.nanmean(eval_losses, 0)
                lossEvals[evalCount] = eval_loss_mean
                evalCount = evalCount + 1 

                print("Trial = %5d, Loss: %.4f"%(tr, eval_loss_mean))
                
                if eval_loss_mean < hp['loss_thr']:
                    training_success = True
                    break

        elapsed_time = time.time() - start_time
        print("elapsed_time=", elapsed_time, "s")

    tf.compat.v1.reset_default_graph()

    # Save the trained rnn 
    filename = f"seed{hp['SEED']}"
    rnn.save(hp, savepath, filename)
    rnn.save_np(hp, savepath, filename)

# %%
