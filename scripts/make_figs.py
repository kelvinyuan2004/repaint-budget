#!/usr/bin/env python3
"""
Make the figures used in the final report (written to figs/).

Reads only result files that are in this repo:
  results/jump_profile/{jump_gains,jump_profile}.csv   Phase 1 grid (Fig. 3, Fig. 7)
  results/phase2/phase2_all.csv                         Phase 2, all masks (Fig. 4)
  results/rq2_per_interval/rq2_per_interval.csv         RQ2 part B (Fig. 6)
  results/theory/predicted_<mask>.csv                   RQ3 predictor (Fig. 7)
  figs/qual/*.png                                       example images, ex64, seed 0 (Fig. 5)

Usage:
    python scripts/make_figs.py
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import csv, collections as C, math, statistics as st
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'font.size':8,'axes.titlesize':8.5,
 'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'axes.linewidth':0.6})
OUT=str(ROOT/'figs')+'/'
MASKS=['thick','thin','genhalf','ex64']; NAME={'thick':'thick (25%)','thin':'thin (30%)','genhalf':'half (50%)','ex64':'expand (94%)'}
S=list(range(0,45,5))
# ---------- Phase 1 heatmaps
G=C.defaultdict(dict)
for r in csv.DictReader(open(str(ROOT/'results/jump_profile/jump_gains.csv'))):
    if r['metric']=='lpips': G[r['mask_type']][(int(r['s']),int(r['n']))]=float(r['gain_mean'])*1e3
fig,axs=plt.subplots(1,4,figsize=(5.5,2.05))
for ax,m in zip(axs,MASKS):
    A=np.array([[G[m][(s,n)] for n in (1,2,4,8)] for s in S[::-1]])
    v=np.abs(A).max(); im=ax.imshow(A,cmap='RdBu',vmin=-v,vmax=v,aspect='auto')
    for i in range(9):
        for j in range(4):
            ax.text(j,i,f'{A[i,j]:.0f}' if abs(A[i,j])>=9.5 else f'{A[i,j]:.1f}',ha='center',va='center',fontsize=5.6,color='white' if abs(A[i,j])>0.6*v else 'black')
    ax.set_xticks(range(4)); ax.set_xticklabels(['1','2','4','8']); ax.set_xlabel('rounds $n$')
    ax.set_yticks(range(9)); ax.set_yticklabels([str(s) for s in S[::-1]] if m=='thick' else [])
    if m=='thick': ax.set_ylabel('jump point $s$ (noisy $\\rightarrow$ clean)')
    ax.set_title(NAME[m]); ax.spines[:].set_visible(False); ax.tick_params(length=0)
fig.tight_layout(pad=0.3,w_pad=0.6); fig.savefig(OUT+'phase1_heat.pdf'); plt.close(fig)
# ---------- Phase 2 bars (gain vs uniform, per image avg over seeds)
def load(p):
    d=C.defaultdict(dict)
    for x in csv.DictReader(open(p)): d[(x['mask_type'],x['config'])][(x['seed'],x['name'])]=x
    return d
P=load(str(ROOT/'results/phase2/phase2_all.csv'))
def pair(d,m,a,b,met='lpips'):  # gain of a over b (positive = a better) for lower-better metrics
    A_,B_=d[(m,a)],d[(m,b)]; per=C.defaultdict(list)
    for k in set(A_)&set(B_): per[k[1]].append(float(B_[k][met])-float(A_[k][met]))
    v=[st.mean(x) for x in per.values()]; return st.mean(v)*1e3, st.stdev(v)/math.sqrt(len(v))*1e3
LS={('thick',36):'late_start_R36_s35',('thin',9):'late_start_R9_s35',('thin',36):'late_start_R36_s25',('ex64',9):'late_start_R9_s35'}
rules=[('late','late-start (tuned)','#9aa3b2'),('proportional','proportional (ours)','#f2a25c'),('exact','exact DP (ours)','#d9692b'),('theory','predictor (ours)','#7b3f9e')]
fig,axs=plt.subplots(1,2,figsize=(5.5,2.1),sharey=True)
for ax,R in zip(axs,(9,36)):
    w=0.19
    for k,(key,lab,col) in enumerate(rules):
        xs,ys,es=[],[],[]
        for i,m in enumerate(MASKS):
            cfg=LS.get((m,R)) if key=='late' else f'{key}_R{R}'
            if key=='late' and cfg is None: y,e=0.0,0.0
            else: y,e=pair(P,m,cfg,f'uniform_R{R}')
            xs.append(i+(k-1.5)*w); ys.append(y); es.append(e)
        ax.bar(xs,ys,w,yerr=es,color=col,label=lab,error_kw=dict(lw=0.6,capsize=1.2),zorder=3)
    ax.axhline(0,color='#333',lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels([NAME[m].replace(' (','\n(') for m in MASKS])
    ax.set_title(f'$R={R}$ ({50+5*R} NFE)'); ax.grid(axis='y',lw=0.3,color='#ddd',zorder=0)
axs[0].set_ylabel('LPIPS gain over uniform ($\\times10^{-3}$)')
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=4,frameon=False,fontsize=6.8,bbox_to_anchor=(0.53,1.0))
fig.tight_layout(pad=0.3,rect=(0,0,1,0.9)); fig.savefig(OUT+'phase2_bars.pdf'); fig.savefig(OUT+'phase2_bars.png',dpi=200); plt.close(fig)
# ---------- qualitative
I=str(ROOT/'figs/qual')+'/'
cols=[('input','Input'),('none','No resampling'),('densify_R9','Densify'),('uniform_R9','Uniform'),('exact_R9','Exact DP'),('theory_R9','Predictor'),('gt','Ground truth')]
fig,axs=plt.subplots(2,7,figsize=(5.5,1.75))
for r,n in enumerate(['000090','000013']):
    for c,(k,lab) in enumerate(cols):
        ax=axs[r,c]; ax.imshow(Image.open(f'{I}{n}_{k}.png')); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
        if r==0: ax.set_title(lab,fontsize=7)
fig.tight_layout(pad=0.15,w_pad=0.15,h_pad=0.15); fig.savefig(OUT+'qual.pdf',dpi=200); plt.close(fig)
# ---------- RQ2 per-interval
Q=C.defaultdict(dict)
for x in csv.DictReader(open(str(ROOT/'results/rq2_per_interval/rq2_per_interval.csv'))): Q[(x['mask_type'],x['config'])][x['name']]=float(x['lpips'])
fig,axs=plt.subplots(1,2,figsize=(5.5,1.75),sharey=False)
pts=[0,10,20,30,40]
for ax,m in zip(axs,['thin','ex64']):
    for n,col in zip((1,2,4),('#f2b48a','#e07a2f','#a3460f')):
        ys,es=[],[]
        for s in pts:
            a=Q[(m,f'resample_s{s:02d}_n{n}')]; b=Q[(m,f'densify_s{s:02d}_n{n}')]; v=[(b[k]-a[k])*1e3 for k in a]
            ys.append(st.mean(v)); es.append(st.stdev(v)/math.sqrt(len(v)))
        ax.errorbar(pts,ys,yerr=es,marker='o',ms=3,lw=1,capsize=1.5,color=col,label=f'$n={n}$ (+{5*n} NFE)')
    ax.axhline(0,color='#333',lw=0.6); ax.set_xticks(pts); ax.set_xlabel('jump point $s$'); ax.set_title(NAME[m]); ax.grid(lw=0.3,color='#ddd')
axs[0].set_ylabel('resample $-$ densify\nLPIPS gain ($\\times10^{-3}$)'); axs[1].legend(frameon=False,fontsize=6.3,loc='upper left')
fig.tight_layout(pad=0.3); fig.savefig(OUT+'rq2_interval.pdf'); plt.close(fig)
# ---------- RQ3 predicted vs measured (n=4, masked MSE), normalized
GM=C.defaultdict(dict); _raw=C.defaultdict(dict)
for x in csv.DictReader(open(str(ROOT/'results/jump_profile/jump_profile.csv'))):
    if x['phase']=='grid': _raw[(x['mask_type'],x['label'])][x['name']]=float(x['masked_mse'])
for m in MASKS:
    base=_raw[(m,'none')]
    for s in S:
        for n in (1,2,4,8):
            d=_raw[(m,f's{s:02d}_n{n}')]; v=[base[k]-d[k] for k in d]
            GM[m][(s,n)]=(st.mean(v),st.stdev(v)/math.sqrt(len(v)))
fig,axs=plt.subplots(1,4,figsize=(5.5,1.55),sharey=True)
for ax,m in zip(axs,MASKS):
    pred={int(r['s']):float(r['n4']) for r in csv.DictReader(open(str(ROOT/f'results/theory/predicted_{m}.csv')))}
    meas=[GM[m][(s,4)][0] for s in S]; sem=[GM[m][(s,4)][1] for s in S]; mx=max(meas)
    pv=[pred[s] for s in S]; pm=max(pv)
    ax.errorbar(S,[v/mx for v in meas],yerr=[e/mx for e in sem],marker='o',ms=2.5,lw=1,capsize=1.2,color='#d9692b',label='measured')
    ax.plot(S,[v/pm for v in pv],marker='s',ms=2.5,lw=1,color='#14213d',label='predicted')
    ax.axhline(0,color='#999',lw=0.5); ax.set_title(NAME[m]); ax.set_xticks([0,20,40]); ax.set_xlabel('jump point $s$'); ax.grid(lw=0.3,color='#ddd')
axs[0].set_ylabel('gain, $n=4$\n(scaled to max 1)'); axs[0].legend(frameon=False,fontsize=6.3)
fig.tight_layout(pad=0.3,w_pad=0.4); fig.savefig(OUT+'rq3_pred.pdf'); plt.close(fig)
print('figures written to', OUT)
