import os
import json
import math
from .config import DEVICE
from .acimd_fair_comparison import build_acimd_fair_table
from .proximity_comparison import proximity_comparison
from .cascade import collect_cascade_scores, cascade_operating_curve, majority_vote_comparison
from .adaptive_attacks import eval_adaptive_replay_attacks, eval_adaptive_attacks
from .stringent_far import stringent_far_report


def finite_report(value):
    if isinstance(value, dict):
        return {k: finite_report(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_report(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value


def run_extended_evaluation(heads,val_users,test_users,thresholds,results_dir):
    imp,rep,dist=(heads[k] for k in ('impersonation','replay','distance'))
    val=collect_cascade_scores(imp,rep,dist,val_users,seed=42)
    test=collect_cascade_scores(imp,rep,dist,test_users,seed=142)
    reports={
        'acimd_fair_comparison':build_acimd_fair_table(dist,val_users,test_users),
        'proximity_comparison':proximity_comparison(dist,val_users,test_users,thresholds['distance']),
        'cascade':cascade_operating_curve(val,test),
        'majority_vote':majority_vote_comparison(val,test),
        'adaptive_attacks':{'replay':eval_adaptive_replay_attacks(rep,test_users,threshold=thresholds['replay']),
                            'distance':eval_adaptive_attacks(dist,test_users,threshold=thresholds['distance'])},
        'stringent_far':stringent_far_report(rep,dist)
    }
    for name,value in reports.items():
        with open(os.path.join(results_dir,name+'.json'),'w') as f:
            json.dump(finite_report(value),f,indent=2,allow_nan=False)
    return reports
