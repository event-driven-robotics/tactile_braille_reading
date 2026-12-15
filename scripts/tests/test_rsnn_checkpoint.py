"""D08/D28/D29: restricted model persistence and scientific identity tests."""
import copy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch

from utils.data_loader import _feature_maps, _identity
from utils.neuron_models import recurrent_layer, feedforward_layer
from utils.rsnn_rng import rng_scope
from utils.snn import run_snn
from utils import rsnn_checkpoint as ck
from utils.train_snn import apply_resume_weights, load_weights_from_model, save_weights
from scripts import braille_reading_rsnn as cli
from utils import nni_braille_reading_rsnn as nni
from scripts.migrate_rsnn_checkpoint import convert

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
MODES = ["bptt_linear", "bptt_exponential", "bellec", "frenkel"]


def identity(params, selected=(0, 3), copies=2, letters=("A", "B", "C")):
    fmap, expanded = _feature_maps("fa-sa-rows", list(selected), copies)
    steps = params["data_steps"]
    dt = int(round(params["time_step"]*1000))
    p = dict(version="rsnn-event-grid-v1", layout="fa-sa-rows", channel_base=0,
             source_channel_base=0, time_unit="seconds", time_origin="trial-relative",
             time_boundary="decimal-shortest-roundtrip-half-open-floor",
             max_time_ms=steps*dt, bin_ms=dt, steps=steps, simulation_horizon_ms=steps*dt,
             selected_taxels=list(selected), feature_map=fmap, expanded_feature_map=expanded,
             class_map=[dict(class_id=i, letter=x) for i, x in enumerate(letters)])
    ordered = dict(train=[0, 2, 4], validation=[1, 3])
    params.update(preprocessing=p, preprocessing_identifier=_identity(p),
                  dataset_identifier="sha256:"+"a"*64, split_seed=42,
                  split_fingerprint="ordered-source-membership-v2:"+
                      _identity(dict(dataset="a"*64, classes=list(letters), ordered=ordered)),
                  split_source_rows=ordered, nb_inputs=len(fmap), selected_channels=list(selected),
                  nb_input_copies=copies, letters=list(letters), time_bin_size=dt, max_time=steps*dt)
    return params


def case(mode="bptt_exponential", dtype=torch.float32, bits=8, device="cpu"):
    p = identity(dict(device=torch.device(device), dtype_torch=dtype, nb_hidden=4,
        batch_size=3, data_steps=8, time_step=.001, tau_mem=.01, tau_mem_rec=.02,
        tau_ratio=2., threshold_noise_std=15., spike_threshold=.8, gamma=3.,
        lower_bound=-1., readout_bias=.05, ref_per_timesteps=2,
        delayed_output=2, quantize_weights=bits, eprop=not mode.startswith("bptt"),
        linear_decay=mode=="bptt_linear", soft_reset=mode=="bellec",
        synapse=mode=="bptt_exponential", eprop_mode=mode if mode in ("bellec", "frenkel") else "frenkel",
        train_rec_ff=True, train_rec_rec=False, train_out_ff=True,
        return_extended_recs=True, random_tie_breaking=False))
    alpha = float(np.exp(-p["time_step"]/(p["tau_mem"]/p["tau_ratio"]))) if p["synapse"] else 0.
    beta = [(p["time_step"]/tau if p["linear_decay"] else float(np.exp(-p["time_step"]/tau)))
            for tau in (p["tau_mem_rec"], p["tau_mem"])]
    common = dict(batch_size=p["batch_size"], fwd_weight_scale=.5, alpha=alpha,
                  weight_variance=p["threshold_noise_std"], eprop=p["eprop"],
                  linear_decay=p["linear_decay"], device=p["device"], dtype=dtype,
                  ref_per=p["ref_per_timesteps"], gamma=p["gamma"],
                  spike_threshold=p["spike_threshold"], soft_reset=p["soft_reset"])
    with rng_scope(initialization=torch.Generator(device=device).manual_seed(17)):
        rec = recurrent_layer(nb_inputs=8, nb_neurons=4, rec_weight_scale=.4, beta=beta[0], **common)
        out = feedforward_layer(nb_inputs=4, nb_neurons=3, beta=beta[1], **common)
    rec.ff_weights.requires_grad_(True)
    rec.rec_weights.requires_grad_(False)
    out.ff_weights.requires_grad_(True)
    p.update(beta_mem=beta[1], beta_mem_rec=beta[0])
    x = ((torch.arange(3*8*4).reshape(3,8,4) % 3)==0).to(device=device,dtype=dtype)
    return p, [rec,out], x


def forward(x, layers, params):
    with torch.no_grad(), rng_scope(noise=torch.Generator(device="cpu").manual_seed(123)):
        output, histories = run_snn(x, layers, params)
    return [output] + histories


def equal_records(a, b):
    assert len(a) == len(b)
    for x, y in zip(a,b):
        assert x.dtype == y.dtype
        assert torch.equal(x,y)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("bits", [None,1,8])
@pytest.mark.parametrize("mode", MODES)
def test_exact_roundtrip_and_warm_start(tmp_path, device, dtype, bits, mode):
    p, layers, x = case(mode,dtype,bits,device)
    before = forward(x,layers,p)
    original = save_weights(layers)
    cp = ck.capture_model(layers,p,2)
    file = tmp_path/"best_model_test.pt"
    ck.save_model_checkpoint(file,cp)
    loaded = ck.load_model_checkpoint(file)
    assert loaded.metadata==cp.metadata
    assert loaded.metadata["repetition"]==2
    for key in ck.KEYS:
        assert torch.equal(loaded.weights[key], cp.weights[key])
        np.testing.assert_array_equal(load_weights_from_model(str(file))[key],original[key])
    cpu_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone() if device.startswith("cuda") else None
    private = torch.Generator(device=device).manual_seed(911)
    private_state=private.get_state().clone()
    with rng_scope(initialization=private):
        restored=ck.restore_model(loaded,p)
    assert torch.equal(cpu_state,torch.get_rng_state())
    if cuda_state is not None:
        assert torch.equal(cuda_state,torch.cuda.get_rng_state(device))
    assert torch.equal(private_state,private.get_state())
    equal_records(before,forward(x,restored,p))
    assert restored[0].ff_weights.requires_grad
    assert not restored[0].rec_weights.requires_grad
    assert restored[1].ff_weights.requires_grad
    assert all(t.grad is None for t in (restored[0].ff_weights,restored[0].rec_weights,restored[1].ff_weights))
    with torch.no_grad():
        restored[0].ff_weights.zero_()
        restored[0].rec_weights.zero_()
        restored[1].ff_weights.zero_()
    apply_resume_weights(restored,loaded,p)
    equal_records(before,forward(x,restored,p))
    for k,v in save_weights(restored).items():
        np.testing.assert_array_equal(v,original[k])
    # A model import does not carry optimizer state or live aliases.
    assert not torch.optim.Adamax([restored[0].ff_weights,restored[1].ff_weights]).state
    with torch.no_grad():
        restored[0].ff_weights.add_(1)
    np.testing.assert_array_equal(loaded.weights["rec_ff_weights"].numpy(),original["rec_ff_weights"])
    np.testing.assert_array_equal(save_weights(layers)["rec_ff_weights"],original["rec_ff_weights"])


@pytest.mark.parametrize("change", ["taxel_order","class_order","copy_layout","grid","dtype",
    "bits","noise","threshold","tau","reset","refractory","clamp","synapse","learning_rule",
    "supervision","trainability","dataset","split_seed","split_membership","unversioned","bad_map"])
def test_scientific_mismatch_is_rejected_before_copy(change):
    p,layers,_=case()
    cp=ck.capture_model(layers,p,1)
    other=copy.deepcopy(p)
    if change=="taxel_order": identity(other,selected=(3,0))
    elif change=="class_order": identity(other,letters=("B","A","C"))
    elif change=="copy_layout": identity(other,selected=(0,1,2,3),copies=1)
    elif change=="grid":
        other["time_step"]=.002
        identity(other)
    elif change=="dtype": other["dtype_torch"]=torch.float64
    elif change=="bits": other["quantize_weights"]=1
    elif change=="noise": other["threshold_noise_std"]=0.
    elif change=="threshold": other["spike_threshold"]=1.
    elif change=="tau": other["tau_mem"]*=2
    elif change=="reset": other["soft_reset"]=not other["soft_reset"]
    elif change=="refractory": other["ref_per_timesteps"]=None
    elif change=="clamp": other["lower_bound"]=None
    elif change=="synapse": other["synapse"]=False
    elif change=="learning_rule":
        other.update(eprop=True,synapse=False)
    elif change=="supervision": other["delayed_output"]=None
    elif change=="trainability": other["train_rec_rec"]=True
    elif change=="dataset": other["dataset_identifier"]="sha256:"+"c"*64
    elif change=="split_seed": other["split_seed"]=43
    elif change=="split_membership": other["split_fingerprint"]="ordered-source-membership-v2:"+"c"*64
    elif change=="unversioned": other.pop("preprocessing")
    elif change=="bad_map":
        other["preprocessing"]["expanded_feature_map"][0]["taxel_id"]=99
        other["preprocessing_identifier"]=_identity(other["preprocessing"])
    with torch.no_grad(): layers[0].ff_weights.zero_()
    original=save_weights(layers)
    with pytest.raises(ValueError):
        apply_resume_weights(layers,cp,other)
    for k,v in save_weights(layers).items():
        np.testing.assert_array_equal(v,original[k])


@pytest.mark.parametrize("fault", ["shape","dtype","nan","inf","missing","extra","finite_corruption",
    "schema","kind","policy","mapping_hash","split","origin","malformed_json"])
def test_corrupt_checkpoint_rejected(tmp_path,fault):
    p,layers,_=case()
    cp=ck.capture_model(layers,p,1)
    m=copy.deepcopy(cp.metadata)
    w={k:v.clone() for k,v in cp.weights.items()}
    if fault=="shape": w["out_weights"]=w["out_weights"][:1]
    elif fault=="dtype": w["out_weights"]=w["out_weights"].double()
    elif fault=="nan": w["rec_rec_weights"][0,0]=float("nan")
    elif fault=="inf": w["rec_rec_weights"][0,0]=float("inf")
    elif fault=="missing": w.pop("out_weights")
    elif fault=="extra": w["optimizer"]=torch.ones(1)
    elif fault=="finite_corruption": w["rec_ff_weights"][0,0]+=1
    elif fault=="schema": m["format"]="unknown"
    elif fault=="kind": m["kind"]="exact-continuation"
    elif fault=="policy": m["integrity_policy"]="old"
    elif fault=="mapping_hash": m["config"]["preprocessing_identifier"]="0"*64
    elif fault=="split": m["split_seed"]=None
    elif fault=="origin": m["origin"]["repository_commit"]="abc"
    file=tmp_path/"corrupt.pt"
    torch.save(dict(metadata_json="{" if fault=="malformed_json" else json.dumps(m),weights=w),file)
    with pytest.raises((ValueError,FloatingPointError)):
        ck.load_model_checkpoint(file)


class _WouldWriteFile:
    def __init__(self,path):
        self.path=path
    def __reduce__(self):
        return (Path.touch,(self.path,))


def test_legacy_and_executable_pickle_rejected_without_side_effect(tmp_path):
    p,layers,_=case()
    legacy=tmp_path/"old.pt"
    torch.save(layers,legacy)
    with pytest.raises((pickle.UnpicklingError,ValueError,RuntimeError)):
        ck.load_model_checkpoint(legacy)
    marker=tmp_path/"must_not_exist"
    payload=tmp_path/"payload.pt"
    torch.save(_WouldWriteFile(marker),payload)
    with pytest.raises((pickle.UnpicklingError,ValueError,RuntimeError)):
        ck.load_model_checkpoint(payload)
    assert not marker.exists()


def test_exclusive_atomic_publication(tmp_path,monkeypatch):
    p,layers,_=case()
    cp=ck.capture_model(layers,p,1)
    file=tmp_path/"model.pt"
    ck.save_model_checkpoint(file,cp)
    original=file.read_bytes()
    with pytest.raises(FileExistsError): ck.save_model_checkpoint(file,cp)
    assert file.read_bytes()==original
    export=tmp_path/"weights.npz"
    weights=save_weights(layers)
    ck.save_weight_export(export,weights)
    with np.load(export,allow_pickle=False) as data:
        for key in ck.KEYS: np.testing.assert_array_equal(data[key],weights[key])
    def fail(value,stream):
        stream.write(b"partial")
        raise OSError("injected write fault")
    monkeypatch.setattr(torch,"save",fail)
    failed=tmp_path/"failed.pt"
    with pytest.raises(OSError,match="injected"): ck.save_model_checkpoint(failed,cp)
    assert not failed.exists()
    assert sorted(x.name for x in tmp_path.iterdir())==["model.pt","weights.npz"]


@pytest.mark.parametrize("entrypoint",[cli,nni])
def test_entrypoint_restoration_and_explicit_selection(tmp_path,entrypoint):
    p,layers,x=case()
    models=tmp_path/"models"/"run"
    results=tmp_path/"results"/"run"
    models.mkdir(parents=True)
    results.mkdir(parents=True)
    (results/"experiment_parameters.json").write_text("{}")
    file=models/"best_model_a_rep_1.pt"
    ck.save_model_checkpoint(file,ck.capture_model(layers,p,1))
    equal_records(forward(x,layers,p),forward(x,entrypoint._prepare_layers_for_inference(file,p),p))
    ck.save_model_checkpoint(models/"best_model_a_rep_2.pt",ck.capture_model(layers,p,2))
    cfg=dict(model_path=str(models.parent),results_path=str(results.parent),resume_model_name="")
    with pytest.raises(ValueError,match="Multiple"): entrypoint._resolve_resume_paths("run",cfg)
    cfg["resume_model_name"]=file.name
    assert Path(entrypoint._resolve_resume_paths("run",cfg)[0])==file
    cfg["resume_model_name"]="../outside.pt"
    with pytest.raises(ValueError): entrypoint._resolve_resume_paths("run",cfg)


def test_source_split_and_best_repetition_metadata(tmp_path):
    p,layers,_=case()
    first=ck.capture_model(layers,p,1)
    p["split_seed"]=43
    p["split_fingerprint"]="ordered-source-membership-v2:"+"c"*64
    second=ck.capture_model(layers,p,2)
    assert first.metadata["split_seed"]==42 and second.metadata["split_seed"]==43
    assert first.metadata["split_fingerprint"]!=second.metadata["split_fingerprint"]
    assert ck.source_split_seed(first,43,explicit=False)==42
    with pytest.raises(ValueError,match="split"): ck.source_split_seed(first,43,explicit=True)
    ck.require_source_success(tmp_path)
    marker=tmp_path/"failed_rep_1.json"
    marker.write_text("{}")
    with pytest.raises(ValueError,match="failure markers"): ck.require_source_success(tmp_path)
    marker.unlink()
    path=tmp_path/"model_import.json"
    ck.write_import_manifest(path,first,"model.pt","warm-start")
    report=json.loads(path.read_text())
    assert report["source_repetition"]==1 and report["exact_continuation"] is False
    assert report["source_split_seed"]==42
    with pytest.raises(FileExistsError): ck.write_import_manifest(path,second,"model.pt","inference")


def test_trusted_migration_is_explicit_and_provenance_bound(tmp_path):
    p,layers,x=case()
    legacy=tmp_path/"best_model_a_rep_1.pt"
    torch.save(layers,legacy)
    digest=hashlib.sha256(legacy.read_bytes()).hexdigest()
    result=tmp_path/"result"
    result.mkdir()
    manifest={k:p[k] for k in ("preprocessing","preprocessing_identifier","dataset_identifier",
                               "split_fingerprint","split_seed","split_source_rows")}
    (result/"data_manifest_rep_0.json").write_text(json.dumps(manifest))
    params=dict(p, dtype_torch=str(p["dtype_torch"]), dtype="float32", device="cpu",
                repository_commit="179a1830bb94fd6b8dc742c73d58723a0f046719",
                repository_dirty=False, run_id="run")
    pp=result/"experiment_parameters.json"
    pp.write_text(json.dumps(params))
    dest=tmp_path/"converted.pt"
    with pytest.raises(ValueError,match="trust"): convert(legacy,result,dest,digest)
    with pytest.raises(ValueError,match="checksum"): convert(legacy,result,dest,"0"*64,trust_legacy_pickle=True)
    pp.write_text(json.dumps(dict(params,repository_dirty=True)))
    with pytest.raises(ValueError,match="certified"): convert(legacy,result,dest,digest,trust_legacy_pickle=True)
    pp.write_text(json.dumps(params))
    assert not dest.exists()
    convert(legacy,result,dest,digest,trust_legacy_pickle=True)
    loaded=ck.load_model_checkpoint(dest)
    assert loaded.metadata["origin"]["migration"]["legacy_sha256"]==digest
    equal_records(forward(x,layers,p),forward(x,ck.restore_model(loaded,p),p))
    assert hashlib.sha256(legacy.read_bytes()).hexdigest()==digest
