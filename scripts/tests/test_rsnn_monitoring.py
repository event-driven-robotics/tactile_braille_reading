"""D26/D30/D31 scientific monitoring and deployment regression gates."""
import copy
import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.tests.test_rsnn_checkpoint import case, forward, equal_records, DEVICES, MODES
from scripts.tests.test_rsnn_rng_contract import training_fixture
from utils import train_snn as training, validate_snn as validation
from utils.neuron_models import quantize_weight
from utils.rsnn_checkpoint import capture_model
from utils.rsnn_connectivity import connectivity, save_connectivity, load_active_connectivity
from utils.rsnn_trace import load_trace_archive, migrate_legacy_trace, validate_trace_split
from utils.weight_telemetry import WeightTelemetry
from scripts.create_circuit_level_spk_file import (
    load_spike_records, trace_address_maps, write_circuit_spike_file,
    infer_timing_header_values, load_selected_final_weights,
)
from scripts.load_experiment_data import load_selected_trace


def small_loaders(monkeypatch, *modules):
    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)
    for module in modules:
        monkeypatch.setattr(module, "DataLoader", loader)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bits", [None, 1, 8, 64])
def test_three_weight_representations_and_diagonal_invariance(tmp_path, device, mode, bits):
    p, layers, x = case(mode,torch.float32,bits,device)
    before = connectivity(layers,bits)
    rec = "rec_rec_weights"
    # Deliberately ensure diagonal sign changes, including binary Q.
    diag=layers[0].rec_weights.diagonal()
    with torch.no_grad(): diag.fill_(-.75)
    before = connectivity(layers,bits)
    original = forward(x,layers,p)
    telemetry = WeightTelemetry(layers,bits)
    with torch.no_grad(): diag.fill_(.75)
    after = connectivity(layers,bits)
    assert np.all(np.diag(after["active_"+rec])==0)
    assert not np.diag(after["mask_"+rec]).any()
    assert after["mask_"+rec].sum()==12
    if bits==1:
        assert np.all(np.diag(after["quantized_"+rec])==1)
        assert np.all(np.diag(before["quantized_"+rec])==-1)
    assert not np.array_equal(before["master_"+rec],after["master_"+rec])
    assert not np.array_equal(before["quantized_"+rec],after["quantized_"+rec])
    for key in ("rec_ff_weights",rec,"out_weights"):
        np.testing.assert_array_equal(before["active_"+key],after["active_"+key])
    equal_records(original,forward(x,layers,p))
    metrics=telemetry.measure(layers)
    assert metrics["weight_recurrent_master_mean_abs_change"]>0
    assert metrics["weight_recurrent_active_eligible_entries"]==12
    assert metrics["weight_recurrent_active_master_mean_abs_change"]==0
    assert metrics["weight_recurrent_active_effective_changed_fraction"]==0
    path=tmp_path/"best_model_connectivity_case.npz"
    save_connectivity(path,layers,p,2)
    active,masks,meta=load_active_connectivity(path)
    assert meta["repetition"]==2
    for key in active:
        np.testing.assert_array_equal(active[key],after["active_"+key])
        np.testing.assert_array_equal(masks[key],after["mask_"+key])
    with pytest.raises(FileExistsError): save_connectivity(path,layers,p,2)
    with np.load(path,allow_pickle=False) as archive:
        bad={k:archive[k].copy() for k in archive.files}
    bad["active_"+rec][0,0]=1
    corrupted=tmp_path/"bad.npz"
    np.savez(corrupted,**bad)
    with pytest.raises(ValueError): load_active_connectivity(corrupted)


def test_no_eligible_recurrent_connections():
    from types import SimpleNamespace
    layers=[SimpleNamespace(ff_weights=torch.ones((1,2)),rec_weights=torch.ones((1,1))),
            SimpleNamespace(ff_weights=torch.ones((2,1)))]
    result=WeightTelemetry(layers,1).measure(layers)
    assert result["weight_recurrent_active_eligible_entries"]==0
    for key in ("master_relative_l2_change","master_mean_abs_change",
                "effective_changed_fraction","effective_mean_abs_change"):
        assert np.isnan(result["weight_recurrent_active_"+key])


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("metric",["legacy_accuracy","expected_accuracy"])
@pytest.mark.parametrize("random_tie",[False,True])
@pytest.mark.parametrize("noise",["configured","disabled"])
def test_same_forward_capture_and_actual_export(tmp_path,monkeypatch,device,mode,metric,random_tie,noise):
    small_loaders(monkeypatch,validation)
    p,layers,x=case(mode,torch.float32,1,device)
    p.update(evaluation_metric=metric,random_tie_breaking=random_tie,
             evaluation_noise=noise,rng_master_seed=987,rng_evaluation_purpose="trace_test")
    x=torch.cat((x,x[:2])).cpu()
    y=torch.arange(5)%3
    ds=TensorDataset(x,y)
    original=validation.run_snn
    observed=[]
    def record(*args,**kwargs):
        out,recs=original(*args,**kwargs)
        observed.append([v.detach().cpu().numpy().copy() for v in [out]+list(recs)])
        return out,recs
    monkeypatch.setattr(validation,"run_snn",record)
    rng=torch.get_rng_state().clone()
    batches,rec=validation.capture_classification(ds,layers,p)
    assert torch.equal(rng,torch.get_rng_state())
    assert len(observed)==2
    assert rec["batch_sizes"]==[3,2]
    a={k:np.concatenate(v) for k,v in batches.items()}
    key="prob_rec_readout" if p["eprop"] else "spk_rec_readout"
    for index,name in enumerate((key,"mem_rec_hidden","spk_rec_hidden","mem_rec_readout","syn_rec_hidden","syn_rec_readout")):
        np.testing.assert_array_equal(a[name],np.concatenate([v[index] for v in observed]))
    assert np.array_equal(a["network_input_labels"],y.numpy())
    np.testing.assert_array_equal(a["network_input"],x.numpy())
    assert ("threshold_rec_readout" in a)==(not p["eprop"])
    assert ("refractory_rec_readout" in a)==(not p["eprop"])
    cp=capture_model(layers,p,2)
    meta=dict(schema="rsnn-trace-v2",repetition=2,readout_kind=rec["readout_kind"],
        preprocessing=p["preprocessing"],preprocessing_identifier=p["preprocessing_identifier"],
        dataset_identifier=p["dataset_identifier"],split_fingerprint=p["split_fingerprint"],
        time_step=p["time_step"],ref_per_timesteps=p["ref_per_timesteps"],
        master_sha256=cp.metadata["weight_sha256"],traces={"test":rec})
    assert validate_trace_split(meta,a,"test")
    path=tmp_path/"best_model_traces_case.npz"
    fields={("test_"+k if k.startswith("network_input") else k+"_test"):v for k,v in a.items()}
    np.savez_compressed(path,trace_schema_version=2,repetition=2,readout_kind=rec["readout_kind"],
                        metadata_json=json.dumps(meta),**fields)
    loaded_meta,loaded=load_selected_trace(path,cp)
    assert loaded_meta==meta
    for k in a: np.testing.assert_array_equal(loaded[k],a[k])
    save_connectivity(tmp_path/"best_model_connectivity_case.npz",layers,p,2)
    _,active=load_selected_final_weights(tmp_path,"case",trace_path=path)
    assert not np.diag(active["rec_rec_weights"]).any()
    if p["eprop"]:
        assert "spk_rec_readout_test" not in fields
        with pytest.raises(ValueError,match="probability"): load_spike_records(path)
        selected=load_spike_records(path,layers=("hidden_layer",))
    else:
        selected=load_spike_records(path)
    maps=trace_address_maps(path,selected)
    hidden=selected[-1][1]
    assert set(maps[-1].values())==set(range(3,7))
    timing=infer_timing_header_values(p,hidden.shape[1])
    event=tmp_path/"hidden.txt"
    write_circuit_spike_file(hidden,maps[-1],0,event,"test","test",timing)
    body=event.read_text().split("ADDRESS\n",1)[1].splitlines()
    assert len(body)==hidden.shape[1]+int(hidden[0].sum())
    if p["eprop"]:
        with pytest.raises(ValueError,match="binary"):
            write_circuit_spike_file(a[key],{0:2,1:1,2:0},0,tmp_path/"bad.txt","test","test",timing)
    bad=dict(a,scores=a["scores"].copy())
    bad["scores"][0,0]+=1
    with pytest.raises(ValueError,match="Scores"): validate_trace_split(meta,bad,"test")


@pytest.mark.parametrize("kind",["spikes","probability"])
def test_explicit_legacy_trace_migration(tmp_path,kind):
    source=tmp_path/"old.npz"; output=tmp_path/"new.npz"
    hidden=np.zeros((2,5,4),dtype=np.float32); hidden[:,1,0]=1
    readout=np.zeros((2,5,2),dtype=np.float32)
    if kind=="probability": readout[:]=.5
    else: readout[:,2,0]=1
    np.savez(source,spk_rec_hidden_test=hidden,spk_rec_readout_test=readout,eprop=kind=="probability")
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="legacy"): load_spike_records(source)
    with pytest.raises(ValueError): migrate_legacy_trace(source,output,readout_kind=kind,provenance="")
    migrate_legacy_trace(source,output,readout_kind=kind,provenance="synthetic source")
    with np.load(output,allow_pickle=False) as archive:
        assert not archive["legacy_same_forward_verified"].item()
        assert archive["legacy_source_sha256"].item()==digest
        assert ("spk_rec_readout_test" in archive.files)==(kind=="spikes")
    if kind=="probability":
        with pytest.raises(ValueError,match="probability"): load_spike_records(output)
        layers=load_spike_records(output,layers=("hidden_layer",))
        assert set(trace_address_maps(output,layers)[0].values())==set(range(2,6))
    else: assert len(load_spike_records(output))==2
    with pytest.raises(FileExistsError): migrate_legacy_trace(source,output,readout_kind=kind,provenance="synthetic source")
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest


def observe_training(module,mode,device,monkeypatch,*,debug=True,allow_autapses=False):
    """Actual native partial-batch training and independent reporting oracle."""
    p,ds,va=training_fixture(mode,device,20.,"expected_accuracy",0)
    p.update(epochs=1,debug=debug,weight_telemetry=True,return_extended_recs=False,
             allow_autapses=allow_autapses)
    history={}
    batch=[]
    snapshots=[]
    original=module.run_snn
    original_step=torch.optim.Adamax.step
    def record(*args,**kwargs):
        out,recs=original(*args,**kwargs)
        hidden=recs[1].detach()
        targets=None  # labels recovered independently from unique fixture bits
        inp=kwargs["inputs"]
        ids=(inp[:,:3,0]*inp.new_tensor([1,2,4])).sum(1).long()
        targets=ids%3
        activity=torch.softmax(recs[2].detach(),dim=2) if p["eprop"] else out.detach()
        scores=activity.sum(1)
        nll=torch.nn.functional.nll_loss(torch.log_softmax(scores,dim=1),targets)
        counts=hidden.sum(1)
        l1=counts.mean()*p["reg_spikes"] if not p["eprop"] else nll.new_zeros(())
        l2=counts.mean(0).square().mean()*p["reg_neurons"] if not p["eprop"] else nll.new_zeros(())
        q=quantize_weight(kwargs["layers"][1].ff_weights.detach(),p["quantize_weights"])
        h2=torch.einsum("abc,cd->abd",hidden,q.t())
        batch.append(dict(size=len(inp),classification=float(nll),l1=float(l1),l2=float(l2),
                          total=float(nll+(l1+l2)),counts=counts.mean(0).cpu().tolist(),
                          h2=h2.mean((0,1)).cpu().tolist(),
                          forward=[hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                                   for v in [inp,out]+list(recs)]))
        return out,recs
    def step(opt,*args,**kwargs):
        weights=[t for group in opt.param_groups for t in group["params"]]
        def digest(t):
            return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        grads=[digest(t.grad) for t in weights]
        result=original_step(opt,*args,**kwargs)
        snapshots.append(dict(gradients=grads,masters=[digest(t) for t in weights],
            moments=[{k:digest(v) for k,v in opt.state[t].items() if torch.is_tensor(v)} for t in weights]))
        return result
    with monkeypatch.context() as m:
        small_loaders(m,module,validation)
        m.setattr(module,"run_snn",record)
        m.setattr(torch.optim.Adamax,"step",step)
        losses,accuracy,best,_,initial=module.build_and_train(
            params=p,ds_train=ds,ds_test=va,ds_validation=va,metric_history=history)
    assert [b["size"] for b in batch]==[4,3] and len(snapshots)==2
    return dict(loss=float(losses[0]),accuracy=accuracy,batches=batch,steps=snapshots,
                history=history,initial={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in initial.items()},
                best={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in module.save_weights(best).items()},
                rng=p["rng_training_state"],initial_rng=p["rng_initialization_state"])


def check_reporting(record):
    b=record["batches"]; h=record["history"]
    sizes=[v["size"] for v in b]
    expected=np.average([v["total"] for v in b],weights=sizes)
    assert record["loss"]==pytest.approx(expected,rel=2e-6,abs=2e-7)
    assert h["loss_train_legacy_mean_of_batch_means"][0]==pytest.approx(np.mean([v["total"] for v in b]),rel=2e-6)
    for field,key in (("classification","loss_train_classification"),("l1","loss_train_reg_spikes"),("l2","loss_train_reg_neurons")):
        assert h[key][0]==pytest.approx(np.average([v[field] for v in b],weights=sizes),rel=2e-6,abs=2e-7)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
def test_actual_partial_batch_reporting_and_debug(mode,device,monkeypatch,caplog):
    with caplog.at_level(logging.DEBUG,logger="braille_training"):
        record=observe_training(training,mode,device,monkeypatch)
    check_reporting(record)
    text=caplog.text
    for phrase,key in (("Spike count distribution (mean across batch):","counts"),
                       ("Input current (h2) mean per output neuron:","h2")):
        match=re.search(re.escape(phrase)+r"\s*\[([^\]]+)\]",text)
        assert match is not None,phrase
        np.testing.assert_allclose(np.fromstring(match.group(1),sep=" "),
                                   record["batches"][0][key],rtol=2e-6,atol=2e-7)
    plain=observe_training(training,mode,device,monkeypatch,debug=False)
    for key in ("steps","initial","best","rng","initial_rng","accuracy","loss"):
        assert plain[key]==record[key]
