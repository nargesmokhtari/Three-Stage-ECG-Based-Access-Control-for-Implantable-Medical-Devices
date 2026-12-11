import os
import random
import numpy as np
import torch

FS          = 200
WINDOW_SIZE = 400
WINDOW_STEP = 200
MAX_WIN_USER = 100

# Replay
FRESH_DELAY  = (0, 15)
REPLAY_DELAY = (160, 240)
REPLAY_SNR_DB = 18

# Proximity
READER_LATENCY = (0, 8)
STALE_MIN_GAP  = 600
CORR_GAIN      = (0.7, 1.3)
Distance_MARGIN   = 16
NOISE_STD      = 0.02
Distance_ATTACKS_TRAIN = ('xsub', 'stale', 'corr')


LAMBDA_DECAY = 8.0
D_BOUND      = 6.0
D_NEAR       = (0.0, 4.0)
D_FAR        = (12.0, 40.0)

# Baselines
ACIMD_WHT_LEN  = 512
ACIMD_ALPHA    = 0.5
REPLAY_LAG_THR = 80

# Data
SEED        = 42
N_USERS     = 201
ELEMENTS    = 50_000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
EXPECTED_SUBJECTS = 199
DATASET_ROOTS = [os.environ.get('ECG_DATA_ROOT', './data')]
OUTPUT_ROOT = os.environ.get('ECG_OUTPUT_ROOT', './ecg_run_70_15_15_fft')
SAVE_DIR = os.path.join(OUTPUT_ROOT, 'checkpoints')
RESULTS_DIR = os.path.join(OUTPUT_ROOT, 'results')

# Training
BATCH_SIZE     = 64
LR             = 1e-3
EPOCHS_IMP     = 100
EPOCHS_REP     = 100
EPOCHS_DIST    = 100
EPOCHS_JOINT   = 30
PATIENCE       = 10
TRIPLET_MARGIN = 0.3


LOSS_WEIGHTS = {'imp': 1.0, 'rep': 1.0, 'dist': 0.5}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN    = torch.cuda.is_available()
RNG    = np.random.default_rng(SEED)

DATA_STORE = {}

def set_seed(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def reset_rng(seed):
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state
