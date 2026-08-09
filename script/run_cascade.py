from src.config import *
from src.cascade import *

eer_thr = r1['eer_threshold']

cascade_rows = cascade_operating_curve(imp_head, rep_head, distance_head, val_u, eer_thr)
vote_rows = majority_vote_comparison(
    imp_head, rep_head, distance_head, val_u, eer_thr,
    replay_threshold=0.270,  
    distance_threshold=0.090
)