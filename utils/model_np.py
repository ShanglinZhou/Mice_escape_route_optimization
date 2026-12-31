import numpy as np

class RNN_Numpy:
    def __init__(self, hp, model_path):
        # Load hyperparameters
        self.hp = hp
        # Load model parameters
        data = np.load(model_path)
        self.w = data['w']
        self.w_in = data['w_in']
        self.w_out = data['w_out']
        self.b_out = data['b_out']
        self.b_rec = np.squeeze(data['b_rec'])
        self.m = data['m']
        self.cross_wmask = data['cross_wmask']
        self.win_mask = data['win_mask']
        self.exc = data['exc']
        
        # Remaining initialization
        self.N_VTA = hp['N_VTA']
        self.N_vPAG = hp['N_vPAG']
        self.N = hp['N']
        self.vta_idx = slice(0, self.N_VTA)
        self.vpag_idx = slice(self.N_VTA, self.N)
        self.dt = hp['dt']
        self.tau_rnn = np.reshape(hp['tau_rnn'], [self.N,])
        self.activation = hp['activation']
        self.sigma = hp['sigma']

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

        self.ww = np.abs(self.w) @ self.m * self.cross_wmask
        self.ww_in = self.w_in * self.win_mask
        # Output weights only from VTA DA neurons
        self.ww_out = self.w_out[:, self.da_idx]
        # vta_da_mask = self.exc[self.da_idx].flatten()
        # self.ww_out = self.ww_out * vta_da_mask

    def forward(self, stim, r0=None, target=None, target_mask=None, suppress_neurons=None):
        # Forward pass
        T = stim.shape[1]
        ww = self.ww
        ww_in = self.ww_in
        ww_in = np.abs(ww_in)  # input weights are non-negative
        ww_out = self.ww_out

        r = np.zeros((self.N, T))
        out_net = np.zeros((1, T))

        if r0 is not None:
            r[:, 0] = r0
        else:
            if self.activation == 'relu':
                r[:, 0] = np.maximum(0, self.b_rec + np.random.normal(0, self.sigma, (self.N,)))
            elif self.activation == 'sigmoid':
                r[:, 0] = 1/(1 + np.exp(-(self.b_rec + np.random.normal(0, self.sigma, (self.N,)))))
        if suppress_neurons is not None:
            r[suppress_neurons, 0] = 0

        out_net[:, 0] = ww_out @ r[self.da_idx, 0]

        for t in range(1, T):
            noise = np.random.normal(0.0, 1.0, (self.N,)) * np.sqrt(2.0 * self.tau_rnn / self.dt) * self.sigma
            recurrent_input = ww_in @ stim[:, t-1] + ww @ r[:, t-1] + self.b_rec + noise
            r_decay = (1 - self.dt/self.tau_rnn) * r[:, t-1]
            
            if self.activation == 'relu':
                r[:, t] = r_decay + (self.dt/self.tau_rnn) * np.maximum(0, recurrent_input)
            elif self.activation == 'sigmoid':
                r[:, t] = r_decay + (self.dt/self.tau_rnn) * 1/(1 + np.exp(-recurrent_input))
            if suppress_neurons is not None:
                r[suppress_neurons, t] = 0
            out_net[:, t] = ww_out @ r[self.da_idx, t]
        out = out_net + self.b_out
            
        if target is not None:          
            temp_error = (out - target)**2 * target_mask
            loss = np.sqrt(np.sum(temp_error) / np.count_nonzero(target_mask))
            return r, out, out_net, loss
        return r, out
    