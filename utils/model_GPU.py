# Define the RNN model and task related function

import numpy as np
import tensorflow as tf
import pickle

# define the RNN class 
class RNN_Dale:
    def __init__(self, hp, loadpath=None, filename=None):
        
        # Load model if loadpath and filename are provided
        if loadpath is not None and filename is not None:
            file = loadpath +'/'+ filename +'.npy'
            tf_var_trained = np.load(file,allow_pickle=True)           
            with open(loadpath + '/hp' + filename + '.pkl', 'rb') as f:
                hp = pickle.load(f)# update hp
                
        # load the hyperparameters
        self.task = hp['task']        
        self.train_w_flag = hp['train_w_flag']
        self.train_wout_flag = hp['train_wout_flag']
        self.train_win_flag = hp['train_win_flag'] 
        
        self.N_VTA = hp['N_VTA']
        self.N_vPAG = hp['N_vPAG']
        self.N = hp['N']
        self.vta_idx = slice(0, self.N_VTA)
        self.vpag_idx = slice(self.N_VTA, self.N)


        self.num_in = hp['num_In']
        self.num_out = hp['num_Out']
        self.P_rec = hp['P_rec']
        self.w_dist = hp['w_dist']
        self.gain = hp['gain']      
        self.sigma = hp['sigma']
        self.b_out0 = hp['b_out0']
        self.b_rec0 = hp['b_rec0']
        self.apply_dale = hp['apply_dale']
        self.batch_size = hp['batch_size']       
        self.T = hp['T']
        self.dt = hp['dt']
        self.tau_rnn = tf.reshape(tf.constant(hp['tau_rnn'], dtype=tf.float32), [self.N, 1]) if isinstance(hp['tau_rnn'], (int, float)) \
                      else tf.reshape(tf.constant(hp['tau_rnn'], dtype=tf.float32), [self.N, 1])
        self.activation = hp['activation'] 
        
        # Assign each unit as excitatory or inhibitory
        self.P_DA_VTA = hp['P_DA_VTA']
        self.P_Glut_VTA = hp['P_Glut_VTA']
        self.P_GABA_VTA = hp['P_GABA_VTA']
        self.P_inh_vPAG = hp['P_inh_vPAG']

        # Calculate indices for different neuron types
        self.n_DA_VTA = int(self.N_VTA * self.P_DA_VTA)
        self.n_Glut_VTA = int(self.N_VTA * self.P_Glut_VTA)
        self.n_GABA_VTA = int(self.N_VTA * self.P_GABA_VTA)

        # Define slices for different neuron types
        self.da_idx = slice(0, self.n_DA_VTA)
        self.glut_idx = slice(self.n_DA_VTA, self.n_DA_VTA + self.n_Glut_VTA)
        self.gaba_idx = slice(self.n_DA_VTA + self.n_Glut_VTA, self.N_VTA)

        inh, exc, NI, NE,  = self.assign_exc_inh()
        self.inh = inh
        self.exc = exc
        self.NI = NI
        self.NE = NE
        
        
        # Initialize the weight matrix: w_in0, w0, w_out0, w_inmask, w_mask, w_outmask
        self.w_in0, self.w0, self.w_out0, self.w_mask0, self.cross_wmask0, self.win_mask0 = self.initialize_W()
        
        # define variables
        self.w = tf.Variable(self.w0, dtype=tf.float32, trainable=self.train_w_flag)
        self.m = tf.Variable(self.w_mask0, dtype=tf.float32, trainable=False)
        self.cross_wmask = tf.Variable(self.cross_wmask0, dtype=tf.float32, trainable=False)

        self.win_mask = tf.Variable(self.win_mask0, dtype=tf.float32, trainable=False)
        self.w_in = tf.Variable(self.w_in0, dtype=tf.float32, trainable=self.train_win_flag)        
        self.w_out = tf.Variable(self.w_out0, dtype=tf.float32, trainable=self.train_wout_flag)
        
        self.b_out = tf.Variable(self.b_out0, dtype=tf.float32, name='b_out', trainable=True)
        self.b_rec = tf.Variable(self.b_rec0, dtype=tf.float32, name='b_rec', trainable=True)        
           
        self.train_var = [self.b_out,self.b_rec]
        self.tf_var = [self.b_out,self.b_rec]
        if self.train_w_flag:
            self.train_var.append(self.w)
            self.tf_var.append(self.w)
            
        if self.train_win_flag:
            self.train_var.append(self.w_in)
            self.tf_var.append(self.w_in)
            
        if self.train_wout_flag:
            self.train_var.append(self.w_out)
            self.tf_var.append(self.w_out)
            
        if 'tf_var_trained' in locals():
            print("Loading trained tf_var...")
            for i in range(len(self.tf_var)):
                self.tf_var[i].assign(tf_var_trained[i])
            self.hp = hp
        
    def assign_exc_inh(self):

        # Apply Dale's principle
        if self.apply_dale == True:
            exc = np.zeros((self.N,1), dtype = int)
            inh = np.zeros((self.N,1), dtype=int)

            # VTA neurons
            exc[self.da_idx] = 1    # DA neurons are excitatory
            exc[self.glut_idx] = 1  # Glutamatergic neurons are excitatory
            inh[self.gaba_idx] = 1  # GABAergic neurons are inhibitory

            vpag_exc_num = np.int32(self.N_vPAG*(1-self.P_inh_vPAG))
            exc[self.vpag_idx][0:vpag_exc_num] = 1
            inh[self.vpag_idx][vpag_exc_num:] = 1

            NI = np.sum(inh)
            NE = self.N - NI
        else:
            inh = np.random.rand(self.N, 1) < 0 # no separate inhibitory units
            exc = ~inh
            NI = len(np.where(inh == True)[0])
            NE = self.N - NI
        return inh, exc, NI, NE
    
    def initialize_W(self):
        # Weight matrix
        w0 = np.zeros((self.N, self.N), dtype = np.float32)
        idx = np.where(np.random.rand(self.N, self.N) < self.P_rec)
        if self.w_dist.lower() == 'gamma':
            w0[idx[0], idx[1]] = np.random.gamma(0.1, 1, len(idx[0]))*self.gain 
            if self.P_rec > 0:
                w0 = w0/np.sqrt(self.N*self.P_rec)
        elif self.w_dist.lower() == 'gaus':
            w0[idx[0], idx[1]] = np.random.normal(0, 1.0, len(idx[0]))
            if self.P_rec > 0:
                w0 = w0/np.sqrt(self.N*self.P_rec)*self.gain # scale by a gain to make it chaotic
        elif self.w_dist.lower() == 'orthogonal':
            orthogonal_initializer = tf.keras.initializers.Orthogonal()
            orthogonalW0 = orthogonal_initializer(shape=(self.N, self.N))
            orthogonalW0 = orthogonalW0.numpy()
            w0[idx[0], idx[1]]=orthogonalW0[idx[0], idx[1]]

        if self.apply_dale == True:
            w0 = np.abs(w0)
        w0[np.diag_indices(self.N,2)] = 0.
        # Mask matrix
        mask = np.eye((self.N), dtype=np.float32)
        mask[np.where(self.inh==True)[0], np.where(self.inh==True)[0]] = -1
        
        vta_inh = np.where(self.inh[self.vta_idx])[0]
        vpag_inh = np.where(self.inh[self.vpag_idx])[0] + self.N_VTA
        P_inh_VTA = self.P_GABA_VTA
        P_inh_vPAG = self.P_inh_vPAG

        mask_ini = np.eye((self.N), dtype=np.float32)
        mask_ini[vta_inh, vta_inh] = (1 - P_inh_VTA) / P_inh_VTA
        mask_ini[vpag_inh, vpag_inh] = (1 - P_inh_vPAG) / P_inh_vPAG
        
        w0 = np.matmul(w0,mask_ini) # set E/I balance to w

        cross_wmask = np.ones((self.N, self.N), dtype=np.float32)
        cross_wmask[np.arange(self.N_VTA), vpag_inh[:, None]] = 0  # inhibitory units do not project across regions
        cross_wmask[np.arange(self.N_VTA, self.N),vta_inh[:, None]] = 0  # inhibitory units do not project across regions
        vpag_exc = np.setdiff1d(np.arange(self.N_VTA, self.N), vpag_inh)  # indices of excitatory vPAG neurons
        cross_wmask[vta_inh, vpag_exc[:, None]] = 0  # excitatory vPAG units do not project to inhibitory VTA units
        cross_wmask[vpag_inh, self.vta_idx] = 0  # VTA does not project to inhibitory vPAG units
        w0 = w0 * cross_wmask  # excitatory vPAG projects to excitatory VTA and vice versa

        w_out0 = np.float32(np.random.randn(self.num_out,self.N))/np.sqrt(self.N)*0

        w_in0 = np.float32(np.random.gamma(0.1, 1, [self.N, self.num_in])) 
        # w_in0 = np.float32(np.random.normal(0, 1, [self.N, self.num_in]))
        # w_in0 = np.float32(np.zeros([self.N, self.num_in]))
        win_mask = np.ones((self.N, self.num_in), dtype=np.float32)
        win_mask[self.vta_idx,2] = 0  # VTA does not receive S1 noise
        win_mask[vpag_inh,2] = 0  # S1 noise goes only to excitatory vPAG neurons
        win_mask[self.vpag_idx,0] = 0  # vPAG does not receive Q input
        win_mask[self.vpag_idx,1] = 0  # vPAG does not receive reward input
        w_in0 = w_in0 * win_mask

        return w_in0, w0, w_out0, mask, cross_wmask, win_mask
      
    def save(self, hp, savepath, filename):
        file = savepath +'/'+ filename +'.npy'
        VAR = []
        for i in range(len(self.tf_var)):
            VAR.append(self.tf_var[i].numpy())
        VAR=np.asanyarray(VAR,dtype=object)
        np.save(file,VAR)
        with open(savepath + '/hp' + filename + '.pkl', 'wb') as f:
            pickle.dump(hp, f)
    
    def save_np(self, hp, savepath, filename):
        # Save in NumPy format
        file = savepath +'/'+ filename +'.npz'
        params = {
            'w': self.w.numpy(),
            'w_in': self.w_in.numpy(),
            'w_out': self.w_out.numpy(),
            'b_out': self.b_out.numpy(),
            'b_rec': self.b_rec.numpy(),
            'm': self.m.numpy(),
            'cross_wmask': self.cross_wmask.numpy(),
            'win_mask': self.win_mask.numpy(),
            'exc':self.exc
        }
        np.savez(file, **params)
        # Save hyperparameters
        with open(savepath + '/hp' + filename + '.pkl', 'wb') as f:
            pickle.dump(hp, f)

    @tf.function
    def __call__(self, stim, target, target_mask, suppress_neurons=None):
    
        r = [] # firing-rates
        out = [] #output
        out_net = [] # output currents
        if self.apply_dale == True:
           ww = tf.abs(self.w) # Parametrize the weight matrix to enforce exc/inh synaptic currents
        else:
            ww = self.w     

        ww = tf.matmul(ww, self.m)
        ww = ww * self.cross_wmask

        ww_in =  self.w_in * self.win_mask  
        ww_in = tf.abs(ww_in)
        # Output weights only from VTA DA neurons
        ww_out = self.w_out[:, self.da_idx]
        
        if self.activation == 'relu':
            r.append(tf.nn.relu( self.b_rec + tf.random.normal([self.N, self.batch_size], dtype=tf.float32)*self.sigma ) )     
        elif self.activation == 'sigmoid':
            r.append(tf.sigmoid( self.b_rec + tf.random.normal([self.N, self.batch_size], dtype=tf.float32)*self.sigma ) )     
        elif self.activation == 'softplus':
            r.append(tf.clip_by_value(tf.nn.softplus( self.b_rec + tf.random.normal([self.N, self.batch_size], dtype=tf.float32)*self.sigma), 0, 20))     
        elif self.activation == 'tanh':
            r.append((1+tf.nn.tanh( self.b_rec + tf.random.normal([self.N, self.batch_size], dtype=tf.float32)*self.sigma))/2)     

        if suppress_neurons is not None:  # optogenetically suppress selected neurons
            W_supress = tf.eye(self.N) 
            for idx in suppress_neurons:
                W_supress = tf.tensor_scatter_nd_update(W_supress, [[idx, idx]], [0]) 
            r[0] = tf.matmul(W_supress, r[0])

        out_net.append(tf.matmul(ww_out, r[0][self.da_idx])) 
        out.append(out_net[0] + self.b_out)
                
        
        # time loop        
        for t in range(1, np.int32(self.T/self.dt)):     
            recurrent_input = tf.matmul(ww_in, stim[:, :, t-1]) + \
                    tf.matmul(ww, r[t-1]) + self.b_rec + \
                    tf.random.normal([self.N, self.batch_size], dtype=tf.float32)*tf.math.sqrt(2*self.tau_rnn/self.dt)*self.sigma
            r_decay = tf.multiply((1 - self.dt/self.tau_rnn), r[t-1])
            
            if self.activation == 'relu':
                next_r = r_decay + tf.multiply( self.dt/self.tau_rnn, tf.nn.relu(recurrent_input))
            elif self.activation == 'sigmoid':
                next_r = r_decay + tf.multiply( self.dt/self.tau_rnn, tf.sigmoid(recurrent_input))
            elif self.activation == 'softplus':
                next_r = r_decay + tf.multiply( self.dt/self.tau_rnn, tf.clip_by_value(tf.nn.softplus(recurrent_input), 0, 20))
            elif self.activation == 'tanh':
                next_r = r_decay + tf.multiply( self.dt/self.tau_rnn, (1+tf.nn.tanh(recurrent_input))/2)
            
            if suppress_neurons is not None:
                next_r = tf.matmul(W_supress, next_r)

            r.append(next_r)
            
            next_o = tf.matmul(ww_out, r[t][self.da_idx])    
            out_net.append(next_o)
            out.append(next_o + self.b_out)
            
        out = tf.stack(out, axis=2)
        out_net = tf.stack(out_net, axis=2)
        
                
        r= tf.stack(r, axis=2)
        temp_error = tf.square(out - target) * target_mask
        nonzero_float = tf.cast(tf.math.count_nonzero(target_mask), tf.float32)  
        loss = tf.reduce_sum(temp_error)
        loss = loss / nonzero_float  
        loss = tf.sqrt(loss)
        return r, out, out_net, loss

