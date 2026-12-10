"""Plot a Figure 6/7-style diagnostic from saved validation statistics (CPU only)."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from .core import FEATURES,select_neurons


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifact',type=Path)
    p.add_argument('--k',type=int,default=500)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    artifact=json.loads((args.artifact/'artifact.json').read_text())
    rho=np.load(args.artifact/'statistics.npz')['rho']
    _,by_feature=select_neurons(rho,dict.fromkeys(FEATURES,args.k))
    modules=['down_proj','up_proj','gate_proj','o_proj','v_proj','k_proj','q_proj']
    nlayer=max(int(re.search(r'layers\.(\d+)\.',e['name'])[1]) for e in artifact['layout'])+1
    fig,axes=plt.subplots(5,1,figsize=(11,13),layout='constrained')
    counts={}
    for ax,feature in zip(axes,FEATURES):
        ids=np.asarray(by_feature[feature]);matrix=np.zeros((7,nlayer),dtype=int)
        for e in artifact['layout']:
            layer=int(re.search(r'layers\.(\d+)\.',e['name'])[1])
            module=e['name'].rsplit('.',1)[-1]
            matrix[modules.index(module),layer]=np.sum((ids>=e['offset'])&(ids<e['offset']+e['width']))
        counts[feature]=matrix.tolist()
        im=ax.imshow(matrix,aspect='auto',cmap='viridis',interpolation='nearest')
        ax.set_yticks(range(7),modules)
        ax.set_xlabel('Layer');ax.set_title(f'{feature}: top and bottom {args.k} Spearman neurons')
        fig.colorbar(im,ax=ax,label='Number of selected neurons')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180)
    args.output.with_suffix('.json').write_text(json.dumps({'modules':modules,'k':args.k,'counts':counts},indent=2))
    plt.close(fig)

if __name__=='__main__':
    main()
