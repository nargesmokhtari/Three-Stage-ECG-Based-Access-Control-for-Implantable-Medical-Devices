import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from .config import FS


def _save(fig, directory, name):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name+'.png')
    fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)
    return path


def plot_reports(val_scores, test_scores, results, paper, extended_reports, save_dir, results_dir, example_items=None):
    directory=os.path.join(results_dir,'figures')
    paths=[]
    fig,axes=plt.subplots(1,4,figsize=(15,4))
    for ax,stage in zip(axes,('stage1','replay','distance','joint_multitask')):
        with open(os.path.join(save_dir,stage+'_hist.json')) as f: hist=json.load(f)
        for k in ('train','total','val','imp','rep','dist'):
            if k in hist: ax.plot(np.arange(1,len(hist[k])+1),hist[k],label=k)
        ax.set(title=stage,xlabel='Epoch',ylabel='Loss'); ax.legend(fontsize=8)
    paths.append(_save(fig,directory,'training_curves'))
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,(stage,(y,s)) in zip(axes,test_scores.items()):
        fpr,tpr,_=roc_curve(y,s); ax.plot(fpr,tpr,label=f'AUC={auc(fpr,tpr):.4f}'); ax.plot([0,1],[0,1],'--',color='gray')
        ax.set(title=stage,xlabel='FPR',ylabel='TPR'); ax.legend()
    paths.append(_save(fig,directory,'test_roc'))
    fig,axes=plt.subplots(1,2,figsize=(8,4))
    for ax,stage in zip(axes,('replay','distance')):
        cm=np.asarray(results[stage]['confusion']); ax.imshow(cm,cmap='Blues')
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha='center',va='center')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Genuine','Attack'],yticklabels=['Genuine','Attack'],xlabel='Predicted',ylabel='Actual',title=stage)
    paths.append(_save(fig,directory,'test_confusion_matrices'))
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,(stage,(y,s)) in zip(axes,val_scores.items()):
        genuine=(y==1) if stage=='impersonation' else (y==0)
        acceptance=s if stage=='impersonation' else -s
        fpr,tpr,thr=roc_curve(genuine,acceptance,drop_intermediate=False)
        finite=np.isfinite(thr)
        ax.plot(thr[finite],fpr[finite],label='FAR'); ax.plot(thr[finite],1-tpr[finite],label='FRR')
        threshold=results[stage]['threshold_from_validation']*(1 if stage=='impersonation' else -1)
        ax.axvline(threshold,ls='--',color='gray',label='Operational threshold')
        ax.set(title=stage,xlabel='Acceptance score',ylabel='Validation rate'); ax.legend(fontsize=8)
    paths.append(_save(fig,directory,'validation_calibration'))
    eff=paper['efficiency']; fig,axes=plt.subplots(1,2,figsize=(10,4))
    params=eff['component_parameters']; lat=eff['latency_ms']
    axes[0].bar(params.keys(),params.values()); axes[0].set_ylabel('Parameters (component only)')
    axes[1].bar(lat.keys(),lat.values()); axes[1].set_ylabel('ms / window ('+eff['device']+')')
    for ax in axes: ax.tick_params(axis='x',rotation=25)
    paths.append(_save(fig,directory,'complexity_latency'))
    if extended_reports:
        rows=extended_reports['proximity_comparison']['rows']; fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(rows))
        for i,k in enumerate(('acimd','cnn','hybrid')): ax.bar(x+(i-1)*.25,[100*r[k] for r in rows],.25,label=k)
        ax.set(xticks=x,xticklabels=[r['scenario'] for r in rows],ylabel='Correct decisions (%)',ylim=(0,105)); ax.legend()
        paths.append(_save(fig,directory,'proximity_comparison'))
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,(stage,report) in zip(axes,extended_reports['adaptive_attacks'].items()):
            keys=[k for k in report if k!='n_samples']; ax.bar(keys,[report[k] for k in keys]); ax.set(title=stage,ylabel='Detected (%)',ylim=(0,105)); ax.tick_params(axis='x',rotation=25)
        paths.append(_save(fig,directory,'attack_robustness'))
    if example_items:
        fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True)
        for ax,label in zip(axes,(0,1)):
            x,y,_=next(item for item in example_items if item[2]==label); t=np.arange(len(x))/FS
            ax.plot(t,x,label='Lead X'); ax.plot(t,y,label='Lead Y'); ax.set_title('Genuine' if label==0 else 'Simulated replay'); ax.legend()
        axes[-1].set_xlabel('Time (s)')
        paths.append(_save(fig,directory,'private_example_signals'))
    return paths
