import unittest
import numpy as np
import torch
from unittest.mock import patch
from src import config
from src.models import ECGTimeDomainBackbone, ImpersonationHead, ReplayHead, DistanceHead
from src.cascade import collect_cascade_scores, cascade_operating_curve, majority_vote_comparison
from src.acimd_fair_comparison import build_acimd_fair_table
from src.stringent_far import stringent_far_report
from src.proximity_comparison import proximity_comparison
from src.adaptive_attacks import eval_adaptive_attacks, eval_adaptive_replay_attacks

class ExtendedTests(unittest.TestCase):
    def test_evaluations(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(42)
        groups=[]
        for offset in (0,3):
            users=[]
            for i in range(3):
                x=rng.normal(size=4400).astype(np.float32)
                y=(0.8*x+0.2*rng.normal(size=len(x))).astype(np.float32)
                users.append(dict(user_id=str(i+offset),x_lead=x,y_lead=y))
            groups.append(users)
        val,test=groups
        bb=ECGTimeDomainBackbone().to(config.DEVICE).eval()
        imp,rep,dist=ImpersonationHead(bb),ReplayHead(bb),DistanceHead(bb)
        for m in (imp,rep,dist): m.to(config.DEVICE).eval()
        v=collect_cascade_scores(imp,rep,dist,val)
        t=collect_cascade_scores(imp,rep,dist,test,seed=142)
        self.assertEqual(len(cascade_operating_curve(v,t)),3)
        self.assertEqual(len(majority_vote_comparison(v,t)),4)
        self.assertEqual(len(build_acimd_fair_table(dist,val,test)),8)
        self.assertEqual(len(proximity_comparison(dist,val,test,.5)['rows']),5)
        with patch('src.stringent_far.collect_binary_scores',return_value=(np.array([0,0,1,1]),np.array([.1,.2,.7,.9]))):
            self.assertEqual(len(stringent_far_report(rep,dist)['distance']),3)
        self.assertIn('n_samples',eval_adaptive_replay_attacks(rep,test,n_samples=1))
        self.assertIn('n_samples',eval_adaptive_attacks(dist,test,n_samples=1))
