# Testscript for first simulation of 2-DoF system 

import numpy as np
import numpy.linalg as linalg
from scipy import signal
import scipy.io
import matplotlib.pyplot as plt



def systemMatrices(N, mass, damping, stiffness):
    
    # Create matrices containing zeros to begin with
    # Size according to N DoFs
    M = np.eye(N)
    D = np.zeros(shape=(N, N))
    K = np.zeros(shape=(N, N))
    
    M = mass * M
    
    # Arrange entries in matrices to represent mechanical system
    # Important: Range goes from zero to N-1!
    for i in range(N):
        if i == 0:
            D[0,0] = damping[0] + damping[1]
            K[0,0] = stiffness[0] + stiffness[1]
            
            D[0,1] = -damping[1]
            K[0,1] = -stiffness[1]
            
        elif i == N-1:
            D[N-1,N-1] = damping[i] + damping[i+1]
            K[N-1,N-1] = stiffness[i] + stiffness[i+1]
            
            D[N-1,N-2] = -damping[i]
            K[N-1,N-2] = -stiffness[i]
            
        else:
            D[i, i-1] = -damping[i]
            D[i, i] = damping[i] + damping[i+1]
            D[i, i+1] = -damping[i+1]
            
            K[i, i-1] = -stiffness[i]
            K[i, i] = stiffness[i] + stiffness[i+1]
            K[i, i+1] = -stiffness[i+1]
            
    return M, D, K


def mechSys2SS(M, DD, K):
    
    dim = M.shape[1]
    
    # Initialize matrices in general dimensions
    A = np.zeros((dim*2, dim*2))
    B = np.zeros( (2*dim, dim) )
    C = np.zeros( (3*dim, 2*dim) )
    D = np.zeros( (3*dim, dim) )
    
    # Construct system matrix A as block matrix with blocks of size dim x dim
    A[0:dim, 0:dim] = np.zeros(M.shape)
    A[0:dim, dim:2*dim ] = np.eye(M.shape[0])
    A[dim:2*dim, 0:dim ] = np.matmul(-linalg.pinv(M), K)
    A[dim:2*dim, dim:2*dim ] = np.matmul(-linalg.pinv(M), DD)
    
    # Construct state-input matrix B
    B[0:dim, 0:dim] = np.zeros(M.shape)
    B[dim:2*dim, 0:dim] = linalg.pinv(M)
    
    #B[0:dim, 0:dim] = linalg.pinv(M)
    #B[dim:2*dim, 0:dim] = np.zeros(M.shape)
    
    # Construct state-output matrix C
    C[0:dim, 0:dim] = np.eye(M.shape[0])
    C[0:dim, dim:2*dim] = np.zeros(M.shape)
    C[dim:2*dim, 0:dim] = np.zeros(M.shape)
    C[dim:2*dim, dim:2*dim] = np.eye(M.shape[0])
    C[2*dim:3*dim, 0:dim] = np.matmul( -np.eye(M.shape[0]), np.matmul(-linalg.pinv(M), K) )
    C[2*dim:3*dim, dim:2*dim] = np.matmul( -np.eye(M.shape[0]), np.matmul(-linalg.pinv(M), DD))
    
    # Construct feedthrough matrix D
    D[0:dim, 0:dim] = np.zeros(M.shape)
    D[dim:2*dim, 0:dim] = np.zeros(M.shape)
    D[2*dim:3*dim, 0:dim] = np.eye(M.shape[0])*linalg.pinv(M)*np.eye(M.shape[0])                  
    
    return A, B, C, D

m1, m2, m3, m4 = 2, 1.5, 2.5, 3
k1, k2, k3, k4, k5 = 110000, 80000, 80000, 130000, 100000
c1, c2, c3, c4, c5 = 2.8, 3.7, 2.6, 2.5, 1.9
N = 4
m = np.array([m1, m2, m3, m4])
k = np.array([k1, k2, k3, k4, k5])
d = np.array([c1, c2, c3, c4, c5])

M, D, K = systemMatrices(N, m, d, k)

A, B, C, DD = mechSys2SS(M, D, K)

fs = 600
sys = signal.StateSpace(A, B, C, DD)

# Inputs to excite mechanical system
T= 600
t = np.linspace(0, T, fs*T)
u = np.array([1, 1, 1, 2]) * np.random.randn(fs*T, N)

T_sys, y, x = signal.lsim(sys, u, t)

# plt.plot(t, y[:, 6])
# plt.plot(t, y[:, 7])
# plt.plot(t, y[:, 8])
# plt.legend(['1', '2', '3'])

data = y[:, 8:12]
f, pxx_den = signal.welch(data.T, fs, window='hamming', nperseg=512, noverlap=128, scaling='spectrum')
plt.semilogy(f, pxx_den.T)
#plt.plot(data[0:1000, :], linewidth = 1)

scipy.io.savemat('test.mat', {'accData' : data})