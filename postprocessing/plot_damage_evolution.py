import argparse, gzip, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from PIL import Image
from io import BytesIO
parser=argparse.ArgumentParser(description="Render Kalthoff–Winkler damage-field snapshots.")
parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
parser.add_argument("--output",type=Path,default=Path("rendered_figures"))
args=parser.parse_args()
root=args.results
output=args.output
output.mkdir(parents=True,exist_ok=True)
files=sorted((root/'damage_snapshots_csv').glob('*.csv'),key=lambda p:float(re.search(r'([0-9.]+)us',p.name)[1]))
times=np.array([float(re.search(r'([0-9.]+)us',p.name)[1]) for p in files])
cmap='viridis'; norm=Normalize(0,1,clip=True)
if len(files)<2:
    raise RuntimeError("At least two saved damage snapshots are required.")
if (root/'crack_tip_history.csv').exists():
    hist=np.genfromtxt(root/'crack_tip_history.csv',delimiter=',',names=True)
else:
    result_file=root/'global_results.csv.gz'
    if result_file.exists():
        with gzip.open(result_file,'rt') as f:
            g=np.genfromtxt(f,delimiter=',',names=True)
    else:
        g=np.genfromtxt(root/'global_results_sampled.csv',delimiter=',',names=True)
    hist={"tip_x_m":g["tip_x"],"tip_y_m":g["tip_y"],"crack_angle_deg":g["crack_angle_deg"]}
def get(i):
    a=np.loadtxt(files[i],delimiter=',',skiprows=1)
    return a
def draw(ax,i,small=False):
    a=get(i); xy=a[:,:2]*1000; d=a[:,2]
    # The supplied CSV has locations but no element connectivity. The attached
    # VTUs were also reconstructed using Delaunay. This triangulation is solely
    # for visualization; mask any reconstructed triangle crossing the real slit.
    # Collapse coincident points for display (take maximum only at coincident nodes).
    key=np.round(xy,8)
    q,ind,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
    vals=np.full(len(q),-np.inf); np.maximum.at(vals,inv,d)
    tri=mtri.Triangulation(q[:,0],q[:,1])
    vv=q[tri.triangles]; 
    cut=(vv[:,:,0].min(axis=1)<50-1e-7)&(vv[:,:,1].min(axis=1)<25-1e-7)&(vv[:,:,1].max(axis=1)>25+1e-7)&(vv[:,:,0].max(axis=1)<50+1e-7)
    tri.set_mask(cut)
    ax.set_facecolor(plt.get_cmap(cmap)(0))
    ax.tripcolor(tri,vals,shading='gouraud',cmap=cmap,norm=norm,rasterized=True)
    ax.plot([0,50],[25,25],c='#f4f4f4',lw=1.05 if small else 1.4,solid_capstyle='butt')
    ax.set(xlim=(0,100),ylim=(0,100),aspect='equal',xticks=[0,25,50,75,100],yticks=[0,25,50,75,100])
    ax.tick_params(labelsize=8 if small else 10,length=3)
    for s in ax.spines.values():s.set_color('#55606b')
    ax.set_title(f'{times[i]:.1f} μs',fontsize=12 if small else 16,fontweight='bold',pad=7)
    return len(a)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':'#333b45','text.color':'#182637','xtick.color':'#35414b','ytick.color':'#35414b'})
fig,axes=plt.subplots(2,4,figsize=(16,9.2),facecolor='white')
sel=[int(np.argmin(abs(times-t))) for t in (0,20,25,35,50,65,80,100)]
for ix,(ax,i) in enumerate(zip(axes.ravel(),sel)):
    n=draw(ax,i,True)
    if ix%4==0: ax.set_ylabel('y [mm]')
    if ix//4==1: ax.set_xlabel('x [mm]')
    ax.text(.98,.04,f'{n:,} nodes',transform=ax.transAxes,ha='right',va='bottom',color='white',fontsize=8,bbox=dict(boxstyle='round,pad=0.22',facecolor='#17233c',alpha=.8,edgecolor='none'))
    if i==0: ax.annotate('Initial notch',xy=(25,25),xytext=(9,42),fontsize=9,color='white',arrowprops={'arrowstyle':'->','color':'white','lw':.8})
fig.subplots_adjust(left=.055,right=.89,bottom=.105,top=.86,wspace=.28,hspace=.28)
cax=fig.add_axes([.914,.18,.018,.59]); cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,ticks=np.linspace(0,1,6)); cb.set_label('Damage, d  (0 = intact, 1 = fully damaged)',fontsize=10)
fig.suptitle('Kalthoff–Winkler dynamic shear benchmark',fontweight='bold',fontsize=20,y=.965)
fig.text(.5,.911,'AT2 phase-field fracture • explicit HHT-α • adaptive refinement',ha='center',fontsize=12,color='#52606e')
fig.text(.5,.028,'Saved nodal damage fields; display-only triangulation. White line: original geometric notch. Color scale clipped to [0,1].',ha='center',fontsize=10,color='#52606e')
fig.savefig(output/'Winkler_crack_evolution.png',dpi=170,bbox_inches='tight',pad_inches=.2)
plt.close(fig)
# Final field, larger
fig,ax=plt.subplots(figsize=(7,6.5),facecolor='white'); draw(ax,len(files)-1)
ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]');
cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,shrink=.85,pad=.04);cb.set_label('Damage, d')
fig.suptitle('Final crack pattern • Kalthoff–Winkler',fontsize=16,fontweight='bold')
# Geometric chord from notch to tracked final tip and angle
endx=hist['tip_x_m'][-1]*1000;endy=hist['tip_y_m'][-1]*1000
ax.plot([50,endx],[25,endy],ls='--',color='#fff',alpha=.75,lw=.9)
ax.annotate(f'{hist["crack_angle_deg"][-1]:.2f}°\nnotch-to-tip angle',xy=(endx,endy),xytext=(61,15),ha='left',va='bottom',fontsize=9,color='white',bbox=dict(facecolor='#24324c',alpha=.85,edgecolor='none',pad=5))
fig.text(.5,.015,'Nodal damage reconstruction; dashed line = notch-to-tip chord.',ha='center',fontsize=9,color='#52606e')
fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(output/'Winkler_final_crack.png',dpi=190,bbox_inches='tight',pad_inches=.22);plt.close(fig)
# Animate actual snapshots in 2-microsecond steps. Use the same 0-1 scale and fixed viewport.
fig=plt.figure(figsize=(6.4,6.0),dpi=95,facecolor='white')
ax=fig.add_axes([.115,.15,.75,.75]); cax=fig.add_axes([.89,.19,.025,.63])
cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,ticks=[0,.25,.5,.75,1]); cb.set_label('Damage, d',fontsize=10)
fig.text(.5,.965,'Kalthoff–Winkler | crack evolution',ha='center',fontsize=14,fontweight='bold')
fig.text(.5,.035,'Saved phase-field data • AT2 / HHT-α / AMR',ha='center',fontsize=9,color='#52606e')
frames=[]
# The complete run has 101 snapshots; selected archival frames are sparse.
# The checked-in GIF uses the complete sequence at 2-us sampling.
indices=list(range(0,len(files),2)) if len(files)>50 else list(range(len(files)))
if indices[-1]!=len(files)-1: indices.append(len(files)-1)
for i in indices:
    ax.clear(); draw(ax,i); ax.set_xlabel('x [mm]');ax.set_ylabel('y [mm]')
    bio=BytesIO();fig.savefig(bio,format='png',dpi=95);bio.seek(0)
    frames.append(Image.open(bio).convert('RGB'))
    if i%20==0: print('animation frame',i,flush=True)
dur=[125]*len(frames);dur[0]=650;dur[-1]=1700
if len(files)<=50: dur=[max(125,int((times[indices[min(k+1,len(indices)-1)]]-times[i])*62.5)) for k,i in enumerate(indices)];dur[0]=max(650,dur[0]);dur[-1]=1700
frames[0].save(output/'Winkler_crack_growth.gif',save_all=True,append_images=frames[1:],duration=dur,loop=0,optimize=True)
print('done',len(frames),'frames',flush=True)
