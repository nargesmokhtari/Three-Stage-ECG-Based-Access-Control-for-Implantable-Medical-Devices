import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ORDER=['config','preprocessing','models','datasets','attack_simulation','stage1_impersonation','stage2_replay','stage3_distance','training','joint_finetune','evaluation','acimd_fair_comparison','proximity_comparison','cascade','adaptive_attacks','stringent_far','extended_evaluation','paper_evaluation','plotting','pipeline']

def source_for(name):
    code=(ROOT/'src'/f'{name}.py').read_text()
    lines=code.splitlines(keepends=True)
    for node in ast.parse(code).body:
        if isinstance(node,ast.ImportFrom) and node.level:
            for i in range(node.lineno-1,node.end_lineno): lines[i]=''
    return ''.join(lines)

def build():
    cells=[]
    def add(kind,source):
        cell={'cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True)}
        if kind=='code': cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','# Three-Stage ECG-Based Access Control for Implantable Medical Devices\n\nSelf-contained research notebook generated from the repository modules. No real-data results are bundled. Do not use for clinical or live-device control. Use authorized ECG data only; all outputs are private.')
    add('code','%pip install ishneholterlib==2020.5.29 crccheck "numpy>=1.26,<3" "scipy>=1.11,<2" "scikit-learn>=1.4,<2" "matplotlib>=3.8,<4"\n# Install a compatible PyTorch build separately if not provided by your runtime.\n')
    add('markdown','## Configuration\nSet the paths before running the remaining cells. Use a new or empty output directory.')
    add('code','import os\nos.environ["ECG_DATA_ROOT"] = "/path/to/authorized/ecg"\nos.environ["ECG_OUTPUT_ROOT"] = "./ecg_run_01"\n')
    for name in ORDER:
        add('markdown','## '+name.replace('_',' ').title())
        add('code',source_for(name))
    add('markdown','## Run the full experiment\nIncludes held-out metrics, tables, benchmarks, extended evaluation and plots. Set `example_signals=True` only if permitted to save private ECG waveforms.')
    add('code','results = run_experiment(extended=True, plots=True, example_signals=False)\n')
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':4}
    (ROOT/'notebooks'/'ECG_IMD.ipynb').write_text(json.dumps(notebook,indent=1)+'\n')

if __name__=='__main__': build()
