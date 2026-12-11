import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src import config, preprocessing, pipeline, training, joint_finetune
from src.models import ECGTimeDomainBackbone, AdvancedMultiTaskECG, ReplayHead, DistanceHead, count_all_params, fft_lag_features
from src.evaluation import roc_summary

class PrimaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_split(self):
        users = [{'user_id': str(i)} for i in range(199)]
        a, b, c = preprocessing.split_users(users)
        self.assertEqual([len(a),len(b),len(c)], [139,29,31])
        self.assertEqual(len({u['user_id'] for g in (a,b,c) for u in g}),199)
        self.assertEqual(preprocessing.split_users(users), (a,b,c))

    def test_model_shapes(self):
        bb=ECGTimeDomainBackbone().eval()
        x=torch.randn(4,2,400)
        m=AdvancedMultiTaskECG(bb).eval()
        with torch.no_grad():
            self.assertEqual(bb(x, return_sequential=True).shape,(4,256,25))
            out=m(x)
            self.assertEqual(out['impersonation'].shape,(4,64))
            self.assertEqual(out['replay'].shape,(4,))
            self.assertEqual(out['distance'].shape,(4,))
            self.assertTrue(torch.isfinite(fft_lag_features(x)).all())
            self.assertTrue(torch.equal(fft_lag_features(torch.zeros_like(x)),torch.zeros(4,2)))
        self.assertEqual(count_all_params(bb),180192)
        self.assertEqual(count_all_params(m),458018)
        self.assertEqual(count_all_params(DistanceHead(bb))-count_all_params(ReplayHead(bb)),128)

    def test_roc(self):
        self.assertEqual(roc_summary(np.array([0,0,1,1]),np.array([.1,.2,.7,.9]))['auc'],1.)
        self.assertTrue(np.isfinite(roc_summary(np.array([0,1]),np.array([.5,.5]))['eer_threshold']))

    def test_end_to_end_synthetic(self):
        rng=np.random.default_rng(42)
        users=[]
        for i in range(12):
            x=rng.normal(size=1600).astype(np.float32)
            y=(.8*x+.2*rng.normal(size=1600)).astype(np.float32)
            users.append(dict(user_id=f'synthetic_{i}',x_lead=x,y_lead=y,r_peaks=np.array([250,450,650,850])))
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'; ckpt=out/'checkpoints'; res=out/'results'

            with patch.object(pipeline,'load_users',return_value=users), patch.object(pipeline,'split_users',return_value=(users[:6],users[6:9],users[9:])), patch.object(pipeline,'OUTPUT_ROOT',str(out)), patch.object(pipeline,'SAVE_DIR',str(ckpt)), patch.object(pipeline,'RESULTS_DIR',str(res)), patch.object(training,'SAVE_DIR',str(ckpt)), patch.object(joint_finetune,'SAVE_DIR',str(ckpt)):
                metrics=pipeline.run_experiment(1,1,1,1,extended=False)
            self.assertEqual(set(metrics),{'impersonation','replay','distance'})
            self.assertTrue((ckpt/'joint_multitask.pt').exists())
            thresholds=json.loads((res/'validation_thresholds.json').read_text())
            self.assertEqual(json.loads((res/'test_metrics.json').read_text()),metrics)
            for k,v in metrics.items():
                self.assertEqual(v['threshold_from_validation'],thresholds[k])
                self.assertTrue(0 <= v['auc'] <= 1)
                self.assertTrue(np.isfinite(v['accuracy']))
            split=json.loads((res/'subject_split.json').read_text())
            self.assertEqual([len(split[k]) for k in ('train','val','test')],[6,3,3])
        config.DATA_STORE.clear()

if __name__=='__main__':
    unittest.main()
