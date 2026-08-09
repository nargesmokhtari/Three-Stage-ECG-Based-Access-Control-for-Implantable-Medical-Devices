import os
import random
import numpy as np
import torch

FS          = 200                # E-HOL sampling rate (Hz)
WINDOW_SIZE = 400                # Lw * FS = 2 s window
WINDOW_STEP = 200                
MAX_WIN_USER = 100               

# Stage 2 (Replay): one-cardiac-cycle delay
FRESH_DELAY  = (0, 15)           # label 0 (fresh)
REPLAY_DELAY = (160, 240)        # label 1 (replay)
REPLAY_SNR_DB_RANGE = (10, 25)   # randomized SNR range for apply_hardware_distortion() on replay windows

# Stage 3 (Distance bounding)
READER_LATENCY = (0, 8)          # genuine reader: tiny acquisition offset (samples)
STALE_MIN_GAP  = 600             # 'stale' distance: min separation from the live beat
CORR_GAIN      = (0.7, 1.3)      # 'corr' distance: affine gain for the matched forgery
Distance_MARGIN   = 16              # index headroom (samples)
NOISE_STD      = 0.02            # additive acquisition noise = 2% of windowed std
Distance_ATTACKS_TRAIN = ('xsub', 'stale', 'corr', 'noise')   # far-class attacker mixture

# distance->correlation model:  corr(x,y) = r_gen * rho(d),  rho(d)=exp(-d/lambda)
# NEAR (inside bound) - correlated (label 0); FAR (outside) - uncorrelated (1)
LAMBDA_DECAY = 8.0               # correlation fall-off length
D_BOUND      = 6.0               # verifier's neighbourhood radius (the bound)
D_NEAR       = (0.0, 4.0)        # NEAR sampling range - high corr
D_FAR        = (12.0, 40.0)      # FAR  sampling range - 0 corr

# baselines
ACIMD_WHT_LEN  = 512             
ACIMD_ALPHA    = 0.5             
REPLAY_LAG_THR = 80              

# data
SEED        = 42
N_USERS     = 201
ELEMENTS    = 50_000
TRAIN_RATIO = 0.8
DATASET_ROOTS = [os.environ.get('ECG_DATASET_ROOT', './data/raw')]
OUTPUT_ROOT   = os.environ.get('ECG_OUTPUT_ROOT', './data/processed')
SAVE_DIR      = os.environ.get('ECG_SAVE_DIR', './checkpoints')
RESULTS_DIR   = os.environ.get('ECG_RESULTS_DIR', './results')

# training
BATCH_SIZE     = 64
LR             = 1e-3
EPOCHS_IMP     = 100
EPOCHS_REP     = 100
EPOCHS_DIST    = 100
EPOCHS_JOINT   = 30              
PATIENCE       = 10
TRIPLET_MARGIN = 0.3

#(balanced loss weights for joint fine-tuning)
LOSS_WEIGHTS = {'imp': 1.0, 'rep': 1.0, 'dist': 0.5}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN    = torch.cuda.is_available()
RNG    = np.random.default_rng(SEED)

def set_seed(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

DATA_STORE = {}