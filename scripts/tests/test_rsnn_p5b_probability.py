"""Independent probability semantics and reuse guards."""
import ast
from pathlib import Path
import pytest
import torch
from utils.rsnn_integrity import probability_softmax

@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("device",["cpu","cuda"])
def test_probability_history_reuse(dtype,device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    voltage=torch.tensor([[[0.,1.,-2.],[3.,-1.,0.]],[[1.,1.,1.],[-2.,0.,2.]]],dtype=dtype,device=device)
    activity=probability_softmax(voltage)
    expected=torch.softmax(voltage,dim=-1)
    torch.testing.assert_close(activity,expected,rtol=0,atol=0)
    assert torch.equal(activity,probability_softmax(voltage))
    assert torch.equal(activity[:, -1:],expected[:, -1:])

def test_training_reuses_forward_activity():
    path=Path(__file__).resolve().parents[2]/"utils/train_snn.py"
    tree=ast.parse(path.read_text())
    train=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="train")
    assignments=[n for n in ast.walk(train) if isinstance(n,ast.Assign) and
                 any(isinstance(t,ast.Name) and t.id=="readout_probabilities" for t in n.targets)]
    assert len(assignments)==1
    assert isinstance(assignments[0].value,ast.Name)
    assert assignments[0].value.id=="readout_activity"
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and
                   n.func.id=="probability_softmax" for n in ast.walk(train))
