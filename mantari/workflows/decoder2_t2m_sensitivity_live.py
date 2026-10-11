#!/usr/bin/env python3
"""decoder2_t2m_sensitivity_live.py
Live, no-intermediate-npy workflow.
Extracts decoder_2_recomp, time embedding, diff_inputs_scaled,
and noised_input_slice from the operational model, perturbs decoder_2,
replays output_refine_recomp, reconstructs forecast_norm, runs
ForecastEmulator, and plots T2M response.
"""
from mantari.common import *
import sys, yaml, numpy as np, tensorflow as tf, matplotlib.pyplot as plt
sys.path.insert(0, str(SRC_DIR))
import resnet
from mantari.fcst_emulator import ForecastEmulator

CHANNEL=0
EPS_FACTOR=0.01
PATCH_RADIUS=2

CUSTOM_OBJECTS={
 'CastLayer':resnet.CastLayer,
 'ChannelPoolAvg':resnet.ChannelPoolAvg,
 'ChannelSliceLayer':resnet.ChannelSliceLayer,
 'OutputMaskLayer':resnet.OutputMaskLayer,
 'RecomputeSubModel':resnet.RecomputeSubModel,
 'ReflectPadLayer':resnet.ReflectPadLayer,
 'SpatialGroupedLayer':resnet.SpatialGroupedLayer,
 'TimeCondLayer':resnet.TimeCondLayer,
 'UnpadLayer':resnet.UnpadLayer,
}

def load_config():
    with open(TEST_CONFIG) as f: return yaml.safe_load(f)

def build_operational_input(hrrr_npz,gfs_npz):
    h=np.load(hrrr_npz,allow_pickle=True); g=np.load(gfs_npz,allow_pickle=True)
    mh=h['model_input']; mg=g['model_input']
    pred=len(h['pl_vars'])*len(h['levels'])+len(h['sfc_vars'])
    nlat,nlon=mh.shape[1],mh.shape[2]
    X=np.concatenate([
      mh[:,:,:,:pred], mg[0:1],
      np.ones((1,nlat,nlon,pred),np.float32),
      mh[:,:,:,pred:],
      np.ones((1,nlat,nlon,7),np.float32),
      np.ones((1,nlat,nlon,1),np.float32),
      np.ones((1,nlat,nlon,1),np.float32)],axis=-1)
    return X.astype(np.float32)

def save_plot(t0,t1,outfile):
    d=t1-t0; vmax=max(float(np.abs(d).max()),1e-6)
    fig=plt.figure(figsize=(15,5))
    for i,(arr,title) in enumerate([(t0,'Baseline T2M'),(t1,'Perturbed T2M'),(d,'ΔT2M')],start=1):
        ax=fig.add_subplot(1,3,i)
        im=ax.imshow(arr,origin='lower',cmap='RdBu_r' if i==3 else None,
                     vmin=-vmax if i==3 else None,vmax=vmax if i==3 else None)
        ax.set_title(title); plt.colorbar(im,ax=ax)
    plt.tight_layout(); plt.savefig(outfile,dpi=150); plt.close()

def main():
    cfg=load_config()
    model=tf.keras.models.load_model(str(MODEL_PATH),custom_objects=CUSTOM_OBJECTS,compile=False,safe_mode=False)
    X=build_operational_input(cfg['hrrr_npz'],cfg['gfs_npz'])
    probe=tf.keras.Model(inputs=model.input,outputs=[
      model.get_layer('decoder_2_recomp').output,
      model.get_layer('time_bn_relu_relu').output,
      model.get_layer('diff_inputs_scaled').output,
      model.get_layer('noised_input_slice').output])
    dec2,time_emb,diff_scaled,noised=[t.numpy() for t in probe(X,training=False)]
    head_layer=model.get_layer('output_refine_recomp')
    decoder_head=tf.keras.Model(inputs=head_layer.input, outputs=head_layer.output)
    out0=decoder_head([dec2,time_emb],training=False).numpy()
    shortcut0=out0+diff_scaled+noised
    fcst0=shortcut0[:,3:-2,1:,:]
    dec2p=dec2.copy()
    eps=float(dec2[...,CHANNEL].std()*EPS_FACTOR)
    H,W=dec2.shape[1],dec2.shape[2]; cy,cx=H//2,W//2
    dec2p[0,cy-PATCH_RADIUS:cy+PATCH_RADIUS,cx-PATCH_RADIUS:cx+PATCH_RADIUS,CHANNEL]+=eps
    out1=decoder_head([dec2p,time_emb],training=False).numpy()
    shortcut1=out1+diff_scaled+noised
    fcst1=shortcut1[:,3:-2,1:,:]
    emu=ForecastEmulator(cfg['hrrr_npz'])
    t0=np.squeeze(emu.run(fcst0)['T2M'].values)
    t1=np.squeeze(emu.run(fcst1)['T2M'].values)
    d=t1-t0
    print('epsilon',eps)
    print('ΔT2M mean',float(d.mean()))
    print('ΔT2M std',float(d.std()))
    print('ΔT2M max abs',float(np.abs(d).max()))
    out=EXPERIMENTS_DIR/'figures'/'decoder2_t2m_response.png'
    save_plot(t0,t1,out)
    print('saved',out)

if __name__=='__main__':
    main()
