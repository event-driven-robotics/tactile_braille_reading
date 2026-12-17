"""Independent marker, schema, grid, identity and producer tests for D18–D22/D24."""
import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import train_test_split

from utils.data_loader import event_schema, load_and_extract, write_data_manifest
from utils.neuron_models import feedforward_layer, recurrent_layer
from utils.snn import expand_input_copies, run_snn
from utils.train_snn import apply_resume_weights
from utils.nni_event_transform import (EncodingConfig, encode_mechanoreceptor,
                                      encode_sigma_delta, save_encoded_output)

LABELS = ["A", "B", "C"] * 20
CLASSES = ["C", "A", "B"]
LAYOUTS = ["fa-sa-rows", "on-off-rows", "on-off-nested"]
KEYS = {"fa-sa-rows": ("fa_spikes", "sa_spikes"),
        "on-off-rows": ("ON_spikes", "OFF_spikes")}


def config(layout, selection=None, copies=1, **overrides):
    return dict(max_time=10, time_bin_size=3,
                encoding_type="mechanoreceptor" if layout=="fa-sa-rows" else "sigma-delta",
                selected_channels=selection, dtype_torch=torch.float64, validation=True,
                debug=False, split_seed=42, nb_input_copies=copies, **overrides)


def payload(layout, base=0, versioned=True):
    # Each stream has markers at both physical endpoints; time bins are known
    # directly: FA/ON t0 taxel0 and t1 taxel2; SA/OFF t2 taxel0 and t3 taxel2.
    rows=[np.array([[.001, base],[.004,2+base]]),
          np.array([[.007,base],[.009,2+base]])]
    p=dict(letter=LABELS.copy())
    if layout=="on-off-nested":
        p["events"]=[[[[.001],[.007]],[[],[]],[[.004],[.009]]] for _ in LABELS]
    else:
        p["taxel_data"]=[np.zeros((1,3)) for _ in LABELS]
        for k,r in zip(KEYS[layout],rows):
            p[k]=[r.copy() for _ in LABELS]
    if versioned: p["encoding_schema"]=event_schema(layout)
    return p


def load(tmp_path, p, cfg, filename="encoded.pkl", letters=CLASSES):
    path=tmp_path/filename
    with path.open("wb") as f: pickle.dump(p,f)
    return load_and_extract(cfg,str(path),letters)


@pytest.mark.parametrize("layout",LAYOUTS)
@pytest.mark.parametrize("selection",[None,[2,0],[0],[2]])
@pytest.mark.parametrize("copies",[1,2,3])
def test_physical_markers_copy_projection(tmp_path,layout,selection,copies):
    p=config(layout,selection,copies)
    train,val,test,labels=load(tmp_path,payload(layout),p)
    selected=[0,1,2] if selection is None else selection
    # Independent ordered physical map from requested semantic convention.
    streams=("FA","SA") if layout=="fa-sa-rows" else ("ON","OFF")
    pairs=([(s,ch) for s in streams for ch in selected] if layout=="fa-sa-rows"
           else [(s,ch) for ch in selected for s in streams])
    expected=torch.zeros(4,len(pairs),dtype=torch.float64)
    for t,(s,ch) in enumerate([(streams[0],0),(streams[0],2),
                               (streams[1],0),(streams[1],2)]):
        if (s,ch) in pairs: expected[t,pairs.index((s,ch))]=1
    assert p["selected_channels"]==selected
    assert p["data_steps"]==4 and p["preprocessing"]["simulation_horizon_ms"]==12
    assert p["preprocessing"]["class_map"]==[dict(class_id=i,letter=s) for i,s in enumerate(CLASSES)]
    assert [(r["stream"],r["taxel_id"]) for r in p["preprocessing"]["feature_map"]]==pairs
    expanded=p["preprocessing"]["expanded_feature_map"]
    assert [(r["feature_id"],r["copy_id"],r["stream"],r["taxel_id"]) for r in expanded]==[
        (c*len(pairs)+i,c,s,ch) for c in range(copies) for i,(s,ch) in enumerate(pairs)]
    for ds in (train,val,test):
        assert len(ds.tensors)==2
        torch.testing.assert_close(ds.tensors[0],expected.expand(len(ds),-1,-1),rtol=0,atol=0)
    x=train.tensors[0][:1]
    expected_expanded=torch.cat([expected]*copies,dim=1)[None]
    torch.testing.assert_close(expand_input_copies(x,copies),expected_expanded,rtol=0,atol=0)
    kw=dict(nb_neurons=1,batch_size=1,fwd_weight_scale=1.,alpha=0.,beta=0.,
            dtype=torch.float64,device=torch.device("cpu"),gamma=15.,spike_threshold=100.)
    rec=recurrent_layer(nb_inputs=len(expanded),rec_weight_scale=1.,**kw)
    ff=feedforward_layer(nb_inputs=1,**kw)
    with torch.no_grad():
        weights=torch.arange(1,len(expanded)+1,dtype=torch.float64)/32
        rec.ff_weights.copy_(weights[None]); rec.rec_weights.zero_()
        _,recs=run_snn(x,[rec,ff],dict(nb_input_copies=copies,data_steps=4,
                                       lower_bound=None,quantize_weights=None,eprop=False))
        target=(expected_expanded*weights).sum(dim=-1,keepdim=True)
    torch.testing.assert_close(recs[0],target,rtol=0,atol=0)


@pytest.mark.parametrize("layout",["fa-sa-rows","on-off-rows"])
def test_explicit_historical_base(tmp_path,layout):
    old=payload(layout,base=1,versioned=False)
    with pytest.raises(ValueError,match="Unversioned row schema"):
        load(tmp_path,old,config(layout))
    cfg=config(layout,source_channel_base=1,source_schema_provenance="synthetic historical base-1")
    a=load(tmp_path,old,cfg)[0]
    b=load(tmp_path,payload(layout),config(layout))[0]
    torch.testing.assert_close(a.tensors[0],b.tensors[0],rtol=0,atol=0)
    assert cfg["encoding_import"]["source_base"]==1
    with pytest.raises(ValueError,match="contradicts"):
        load(tmp_path,payload(layout),config(layout,source_channel_base=1))


@pytest.mark.parametrize("layout",LAYOUTS)
def test_exact_half_open_boundaries(tmp_path,layout):
    times=[0.,np.nextafter(.003,0.),.003,np.nextafter(.003,1.),
           .006,.009,np.nextafter(.010,0.),.010,np.nextafter(.010,1.)]
    p=payload(layout)
    if layout=="on-off-nested":
        p["events"]=[[[times.copy(),[]],[[],[]],[[],[]]] for _ in LABELS]
    else:
        a=np.array([[t,0] for t in times])
        p[KEYS[layout][0]]=[a.copy() for _ in LABELS]
        p[KEYS[layout][1]]=[np.empty((0,2)) for _ in LABELS]
    cfg=config(layout)
    train,*_=load(tmp_path,p,cfg)
    expected=torch.zeros(4,6,dtype=torch.float64); expected[:,0]=1
    torch.testing.assert_close(train.tensors[0],expected.expand(len(train),-1,-1),rtol=0,atol=0)
    assert cfg["event_counts"]==dict(raw_rows=9*60,excluded_taxel=0,late_rows=2*60,
                                      collisions=3*60,occupied_bins=4*60)


@pytest.mark.parametrize("bad_row",[[.001,-1],[.001,3],[.001,.5],[float("nan"),0],
                                      [.001,float("inf")],[-.001,0]])
def test_invalid_event_rejected_even_for_unselected_taxel(tmp_path,bad_row):
    p=payload("fa-sa-rows")
    p["fa_spikes"][0]=np.array([bad_row],dtype=float)
    with pytest.raises(ValueError,match="source row 0"):
        load(tmp_path,p,config("fa-sa-rows",[2]))


@pytest.mark.parametrize("selection",[[],[0,0],[-1],[3],[.5],[True]])
def test_bad_selection(tmp_path,selection):
    with pytest.raises(ValueError):
        load(tmp_path,payload("fa-sa-rows"),config("fa-sa-rows",selection))


@pytest.mark.parametrize("case",["length","empty","wrong_schema","ambiguous_schema","unknown_encoding",
                                  "wrong_unit","class_duplicate","absent_class","fractional_dt","taxel_count"])
def test_bad_contract(tmp_path,case):
    p=payload("fa-sa-rows"); cfg=config("fa-sa-rows"); letters=CLASSES
    if case=="length": p["sa_spikes"].pop()
    if case=="empty": p["fa_spikes"][0]=np.array([])
    if case=="wrong_schema": p["encoding_schema"]["layout"]="on-off-rows"
    if case=="ambiguous_schema": p["events"]=[[]]*60
    if case=="unknown_encoding": cfg["encoding_type"]="neuron-model"
    if case=="wrong_unit": p["encoding_schema"]["time_unit"]="milliseconds"
    if case=="class_duplicate": letters=["A","A"]
    if case=="absent_class": letters=["A","X"]
    if case=="fractional_dt": cfg["time_bin_size"]=1.5
    if case=="taxel_count": p["taxel_data"][1]=np.zeros((1,2))
    with pytest.raises(ValueError):
        load(tmp_path,p,cfg,letters=letters)


def test_historical_empty_rows_are_explicit_compatibility(tmp_path):
    p=payload("fa-sa-rows",versioned=False)
    p["fa_spikes"]=[np.empty(0) for _ in LABELS]
    cfg=config("fa-sa-rows",source_channel_base=0,source_schema_provenance="synthetic old producer")
    train,*_=load(tmp_path,p,cfg)
    assert torch.count_nonzero(train.tensors[0][:,:,:3])==0


def test_ordered_identity_and_record_only_metadata(tmp_path):
    p=payload("fa-sa-rows")
    p["trial_provenance"]=[dict(source_sha256="a"*64,source_row_id=i,source_file="raw",
                                repetition=i,perturbation=[1,2],experiment_name="exp") for i in range(60)]
    cfg=config("fa-sa-rows")
    train,val,_,_=load(tmp_path,p,cfg)
    y=[CLASSES.index(s) for s in LABELS]
    ids=np.arange(60)
    tr,rest,_,yr=train_test_split(ids,y,test_size=.30,stratify=y,random_state=42,shuffle=True)
    va,_,_,_=train_test_split(rest,yr,test_size=1/3,stratify=yr,random_state=42,shuffle=True)
    assert cfg["split_source_rows"]=={"train":tr.tolist(),"validation":va.tolist()}
    assert train.tensors[1].tolist()==[y[i] for i in tr]
    assert val.tensors[1].tolist()==[y[i] for i in va]
    assert [r["source_row_id"] for r in cfg["record_provenance"]["train"]]==tr.tolist()
    path=write_data_manifest(cfg,tmp_path,0)
    assert json.loads(path.read_text())["preprocessing"]==cfg["preprocessing"]
    with pytest.raises(FileExistsError): write_data_manifest(cfg,tmp_path,0)
    cfg2=config("fa-sa-rows",[2,0,1])
    load(tmp_path,p,cfg2)
    assert cfg2["dataset_identifier"]==cfg["dataset_identifier"]
    assert cfg2["split_fingerprint"]==cfg["split_fingerprint"]
    assert cfg2["preprocessing_identifier"]!=cfg["preprocessing_identifier"]
    # Alter only acquisition metadata: tensor/label/order and RNG unchanged.
    q=copy.deepcopy(p)
    for row in q["trial_provenance"]: row["perturbation"]=[4,9]; row["experiment_name"]="other"
    cfg3=config("fa-sa-rows")
    state=torch.get_rng_state().clone()
    train3,val3,_,_=load(tmp_path,q,cfg3)
    assert torch.equal(torch.get_rng_state(),state)
    assert cfg3["split_source_rows"]==cfg["split_source_rows"]
    assert cfg3["preprocessing_identifier"]==cfg["preprocessing_identifier"]
    assert cfg3["dataset_identifier"]!=cfg["dataset_identifier"]
    for a,b in ((train,train3),(val,val3)):
        for t,u in zip(a.tensors,b.tensors): assert torch.equal(t,u)
    with pytest.raises(ValueError,match="D28"):
        apply_resume_weights([],{},cfg)


@pytest.mark.parametrize("layout",["fa-sa-rows","on-off-rows"])
@pytest.mark.parametrize("silent",[False,True])
def test_actual_producer_schema_and_raw_mapping(tmp_path,layout,silent):
    raw=tmp_path/"raw.pkl"
    t=np.array([0.,.01,.02,.03,.04])
    x=np.array([[0.,0.,0.],[255.,128.,64.],[128.,255.,128.],[64.,128.,255.],[128.,64.,128.]])
    if silent: x[:]=0
    pd.DataFrame(dict(letter=LABELS,taxel_data=[x.copy() for _ in LABELS],
                      timestamp=[t.copy() for _ in LABELS],experiment_name=["exp"]*60,
                      repetition=np.arange(60),perturbation=[[0.,1.]]*60)).to_pickle(raw)
    enc="mechanoreceptor" if layout=="fa-sa-rows" else "sigma_delta"
    cfg=EncodingConfig(encoding_type=enc,data_path=tmp_path,data_files=(raw.name,),save_output=False)
    producer=encode_mechanoreceptor if layout=="fa-sa-rows" else encode_sigma_delta
    out,_,_=producer(cfg,CLASSES,False)
    assert out["encoding_schema"]==event_schema(layout)
    assert len(out["trial_provenance"])==60
    digest=hashlib.sha256(raw.read_bytes()).hexdigest()
    for i,record in enumerate(out["trial_provenance"]):
        assert record["source_sha256"]==digest
        assert record["repetition"]==record["source_row_id"]
        assert LABELS[record["source_row_id"]]==out["letter"][i]
        assert record["perturbation"]==[0.,1.]
        for k in KEYS[layout]:
            assert out[k][i].ndim==2 and out[k][i].shape[1]==2
            assert np.all((out[k][i][:,1]>=0)&(out[k][i][:,1]<3))
            if silent: assert out[k][i].shape==(0,2)
    p=config(layout); p.update(max_time=50,time_bin_size=1)
    train,val,test,_=load(tmp_path,out,p)
    for name,ds in (("train",train),("validation",val)):
        for j,i in enumerate(p["split_source_rows"][name]):
            # Independent marker scatter from actual producer output.
            expected=np.zeros((50,6),dtype=bool)
            from decimal import Decimal
            for s,k in enumerate(KEYS[layout]):
                for time,ch in out[k][i]:
                    tick=int((Decimal(str(float(time)))*1000)//1)
                    if tick<50:
                        col=int(ch)+3*s if layout=="fa-sa-rows" else 2*int(ch)+s
                        expected[tick,col]=True
            np.testing.assert_array_equal(ds.tensors[0][j].numpy(),expected)
    target=tmp_path/"new_encoded.pkl"
    save_encoded_output(out,target)
    before=target.read_bytes()
    with pytest.raises(FileExistsError): save_encoded_output(out,target)
    assert target.read_bytes()==before


@pytest.mark.parametrize("layout",LAYOUTS)
@pytest.mark.parametrize("time,bin_id",[(np.nextafter(.003,0.),0),(.003,1),
    (np.nextafter(.003,1.),1),(np.nextafter(.010,0.),3),(.010,None),
    (np.nextafter(.010,1.),None)])
def test_individual_boundary_markers(tmp_path,layout,time,bin_id):
    # A single marker avoids collision masking a wrong boundary decision.
    p=payload(layout)
    if layout=="on-off-nested":
        p["events"]=[[[[time],[]],[[],[]],[[],[]]] for _ in LABELS]
    else:
        p[KEYS[layout][0]]=[np.array([[time,0]]) for _ in LABELS]
        p[KEYS[layout][1]]=[np.empty((0,2)) for _ in LABELS]
    cfg=config(layout)
    train,*_=load(tmp_path,p,cfg)
    expected=torch.zeros(4,6,dtype=torch.float64)
    if bin_id is not None: expected[bin_id,0]=1
    torch.testing.assert_close(train.tensors[0],expected.expand(len(train),-1,-1),rtol=0,atol=0)


@pytest.mark.parametrize("duration,dt,steps",[(8,1,8),(9,1,9),(3501,1,3501),(3700,3,1234)])
def test_exact_simulation_length(tmp_path,duration,dt,steps):
    p=payload("fa-sa-rows"); cfg=config("fa-sa-rows")
    cfg.update(max_time=duration,time_bin_size=dt)
    train,*_=load(tmp_path,p,cfg)
    assert train.tensors[0].shape[1]==cfg["data_steps"]==steps
    assert cfg["preprocessing"]["simulation_horizon_ms"]==steps*dt


def test_malformed_excluded_class_is_not_silently_ignored(tmp_path):
    p=payload("fa-sa-rows")
    p["letter"][0]="X"
    p["fa_spikes"][0]=np.array([[.001,-1.]])
    with pytest.raises(ValueError,match="source row 0"):
        load(tmp_path,p,config("fa-sa-rows"))


@pytest.mark.parametrize("kind",["list","dataframe","mapping"])
def test_historical_nested_container_formats(tmp_path,kind):
    p=payload("on-off-nested",versioned=False)
    if kind=="list": p=[dict(letter=l,events=e) for l,e in zip(p["letter"],p["events"])]
    if kind=="dataframe": p=pd.DataFrame(p)
    cfg=config("on-off-nested")
    train,*_=load(tmp_path,p,cfg)
    expected=torch.zeros(4,6,dtype=torch.float64)
    expected[0,0]=expected[1,4]=expected[2,1]=expected[3,5]=1
    torch.testing.assert_close(train.tensors[0],expected.expand(len(train),-1,-1),rtol=0,atol=0)
