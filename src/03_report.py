"""Create presentation figures from completed experiment tables."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--output-dir',type=Path,default=Path('results')); args=p.parse_args()
r=args.output_dir; data=pd.read_csv(r/'model_comparison.csv')
fig,ax=plt.subplots(figsize=(9,5)); ax.bar(data.model,data.f1); ax.set_ylabel('Test F1'); ax.set_ylim(0,1); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); fig.savefig(r/'model_f1.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(data.serialized_kb,data.f1)
for _,row in data.iterrows(): ax.annotate(row.model,(row.serialized_kb,row.f1),xytext=(4,4),textcoords='offset points',fontsize=8)
ax.set_xscale('log'); ax.set_xlabel('Serialized model size (KB, log scale)'); ax.set_ylabel('Test F1'); fig.tight_layout(); fig.savefig(r/'f1_vs_size.png',dpi=160); plt.close(fig)
rob=pd.read_csv(r/'unseen_recording.csv').pivot(index='model',columns='held_out',values='recall')
fig,ax=plt.subplots(figsize=(8,5)); im=ax.imshow(rob, vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(len(rob.columns)),rob.columns); ax.set_yticks(range(len(rob.index)),rob.index)
for i in range(len(rob.index)):
    for j in range(len(rob.columns)): ax.text(j,i,f'{rob.iloc[i,j]:.2f}',ha='center',va='center')
ax.set_title('Recall on held-out recording'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(r/'unseen_recall.png',dpi=160); plt.close(fig)
print('Saved figures in',r)
