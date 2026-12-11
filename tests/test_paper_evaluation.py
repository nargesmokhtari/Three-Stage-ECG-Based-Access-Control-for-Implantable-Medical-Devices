import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src import config, pipeline, training, joint_finetune, extended_evaluation
from src.paper_evaluation import tar_at_far, replay_lag_scores, xcorr_baseline, efficiency_report
from src.models import ECGTimeDomainBackbone, AdvancedMultiTaskECG


class PaperEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_far_ties_and_no_test_tuning(self):
        val = (np.array([0,0,0,0,1,1]), np.array([.5,.5,.2,.1,.7,.9]))
        test = (np.array([0,0,1,1]), np.array([.4,.8,.6,.7]))
        a = tar_at_far(val,test,targets=(.25,))[0]
        b = tar_at_far(val,(test[0],test[1]+1),targets=(.25,))[0]
        self.assertEqual(a['acceptance_threshold'], b['acceptance_threshold'])
        self.assertLessEqual(a['validation_far'], .25)
        self.assertEqual(a['test_far'], .5)
        self.assertEqual(a['test_tar'], 1.)

    def test_replay_baseline(self):
        x = np.zeros(400); x[130:133] = [1,3,1]
        y = np.roll(x,100)
        items = [(x,x,0),(x,y,1)]
        labels, scores = replay_lag_scores(items)
        np.testing.assert_array_equal(labels,[0,1]); np.testing.assert_array_equal(scores,[0,100])
        with patch.dict(config.DATA_STORE, {'replay':{'val':items,'test':items}},clear=True):
            r=xcorr_baseline()
        self.assertEqual(r['calibrated']['accuracy'],1.)
        self.assertEqual(r['calibrated']['threshold_from_validation'],100.)

    def test_efficiency_counts(self):
        m=AdvancedMultiTaskECG(ECGTimeDomainBackbone()).eval()
        heads={k:lambda x,k=k:m(x,task=k) for k in ('impersonation','replay','distance')}
        r=efficiency_report(m,heads,warmup=1,repeats=2)
        self.assertEqual(r['total_unique_parameters'],458018)
        self.assertEqual(sum(r['component_parameters'].values()),458018)
        self.assertEqual(r['component_parameters']['distance_head'],118401)
        self.assertTrue(all(v>0 for v in r['latency_ms'].values()))

    def test_full_pipeline_and_plots(self):
        rng=np.random.default_rng(42)
        users=[]
        for i in range(12):
            x=rng.normal(size=4400).astype(np.float32)
            y=(.8*x+.2*rng.normal(size=len(x))).astype(np.float32)
            users.append(dict(user_id=f'synthetic_{i}',x_lead=x,y_lead=y,r_peaks=np.arange(250,4000,200)))
        orig_rep=extended_evaluation.eval_adaptive_replay_attacks
        orig_dist=extended_evaluation.eval_adaptive_attacks
        try:
            with tempfile.TemporaryDirectory() as d:
                out=Path(d)/'run'; ckpt=out/'checkpoints'; res=out/'results'
                # Small synthetic attack sample for CI; full pipeline otherwise unchanged.
                with patch.object(pipeline,'load_users',return_value=users), patch.object(pipeline,'split_users',return_value=(users[:6],users[6:9],users[9:])), patch.object(pipeline,'OUTPUT_ROOT',str(out)), patch.object(pipeline,'SAVE_DIR',str(ckpt)), patch.object(pipeline,'RESULTS_DIR',str(res)), patch.object(training,'SAVE_DIR',str(ckpt)), patch.object(joint_finetune,'SAVE_DIR',str(ckpt)), patch.object(extended_evaluation,'eval_adaptive_replay_attacks',side_effect=lambda *a,**kw:orig_rep(*a,n_samples=1,**kw)), patch.object(extended_evaluation,'eval_adaptive_attacks',side_effect=lambda *a,**kw:orig_dist(*a,n_samples=1,**kw)):
                    pipeline.run_experiment(1,1,1,1,extended=True,example_signals=True)
                for name in ('paper_metrics','test_metrics','subject_split','validation_thresholds','acimd_fair_comparison','proximity_comparison','cascade','majority_vote','adaptive_attacks','stringent_far'):
                    self.assertTrue(json.loads((res/(name+'.json')).read_text()))
                paper=json.loads((res/'paper_metrics.json').read_text())
                self.assertEqual(paper['efficiency']['total_unique_parameters'],458018)
                self.assertEqual(len(paper['operating_points']['impersonation']),2)
                self.assertEqual(paper['identity_rank1']['n_subjects'],3)
                self.assertEqual(len(list((res/'figures').glob('*.png'))),8)
        finally:
            config.DATA_STORE.clear()
