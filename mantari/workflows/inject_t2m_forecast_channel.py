#!/usr/bin/env python3
"""inject_t2m_forecast_channel.py
Live in-memory forecast-channel perturbation experiment.
"""
from mantari.common import *
import numpy as np, matplotlib.pyplot as plt, yaml
from mantari.fcst_emulator import ForecastEmulator
CHANNEL=123
EPS=1.0
PATCH_RADIUS=4

def load_config():
    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)

def save_t2m_plot(baseline, perturbed, outfile):
    diff=perturbed-baseline
    vmax=max(float(np.abs(diff).max()),1e-6)
    fig=plt.figure(figsize=(15,5))
    for i,(fld,title) in enumerate([(baseline,'Baseline T2M'),(perturbed,'Perturbed T2M'),(diff,'ΔT2M')],start=1):
        ax=fig.add_subplot(1,3,i)
        im=ax.imshow(fld,origin='lower',cmap='RdBu_r' if i==3 else None,
                     vmin=-vmax if i==3 else None,vmax=vmax if i==3 else None)
        ax.set_title(title)
        plt.colorbar(im,ax=ax)
    plt.tight_layout(); plt.savefig(outfile,dpi=150); plt.close()

def main():
    cfg=load_config()
    forecast=np.load(EXPERIMENTS_DIR/'archive'/'unpadded_output.npy')
    emulator=ForecastEmulator(cfg['hrrr_npz'])
    ds0=emulator.run(forecast)
    t2m0=np.squeeze(ds0['T2M'].values)
    pert=forecast.copy()
    H,W=forecast.shape[1],forecast.shape[2]
    cy,cx=H//2,W//2
    pert[0,cy-PATCH_RADIUS:cy+PATCH_RADIUS,cx-PATCH_RADIUS:cx+PATCH_RADIUS,CHANNEL]+=EPS
    ds1=emulator.run(pert)
    t2m1=np.squeeze(ds1['T2M'].values)
    diff=t2m1-t2m0
    print('ΔT2M mean',float(diff.mean()))
    print('ΔT2M std',float(diff.std()))
    print('ΔT2M max abs',float(np.abs(diff).max()))
    out=EXPERIMENTS_DIR/'figures'/'inject_t2m_channel_response.png'
    save_t2m_plot(t2m0,t2m1,out)
    print('saved',out)
if __name__=='__main__':
    main()
