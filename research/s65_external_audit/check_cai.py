"""Author tensor parity and independent Eq1/3/4/5 checks before Cai training."""
from audit_common import *
import importlib.util
import types
import numpy as np
import torch
from torch.nn import functional as F
from cai_models import Teacher,Student,phase,coral,all_receiver_coral,objective,materialize
from train import setup

PAPER=Path('D:/crossatten/.reference-s20/Receiver-Agnostic_Radio_Frequency_Fingerprinting_via_Domain-Invariant_Feature_Learning.pdf')
UPSTREAM=Path('D:/crossatten/.execution-s65/references/cai_official')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    setup(65069)
    complex_module=load('_s65_cai_complex',UPSTREAM/'complex.py')
    original_complex=sys.modules.get('complex')
    sys.modules['complex']=complex_module
    teacher_module=load('_s65_cai_teacher',UPSTREAM/'teacherNet.py')
    student_module=load('_s65_cai_student',UPSTREAM/'Network1.py')
    if original_complex is None:
        del sys.modules['complex']
    else:
        sys.modules['complex']=original_complex
    raw=torch.randn(8,2,256)
    observed=phase(raw).numpy()
    expected=np.angle(np.fft.fft(raw[:,0].numpy()+1j*raw[:,1].numpy(),axis=1))[:,None]
    phase_error=float(np.max(np.abs(np.exp(1j*observed)-np.exp(1j*expected))))
    assert phase_error<1e-5
    teacher=materialize(Teacher(6),True)
    native_teacher=teacher_module.DNN().eval()
    with torch.inference_mode():
        native_teacher(phase(raw))
    native_teacher.load_state_dict(teacher.state_dict(),strict=True)
    with torch.inference_mode():
        first=teacher(phase(raw))
        second=native_teacher(phase(raw))
    teacher_error=max(float((a-b).abs().max()) for a,b in zip(first,second))
    assert teacher_error==0
    student=materialize(Student(6))
    native_student=student_module.DNN().eval()
    native_student.fc2=torch.nn.LazyLinear(512)
    with torch.inference_mode():
        native_student(raw)
    native_student.load_state_dict(student.state_dict(),strict=True)
    with torch.inference_mode():
        first=student(raw)
        second=native_student(raw)
    student_error=max(float((a-b).abs().max()) for a,b in zip(first,second))
    assert student_error==0 and first[0].shape==(8,512)
    values=torch.randn(12,256,requires_grad=True)
    explicit=sum(coral(values[i*4:(i+1)*4],values[j*4:(j+1)*4]) for i in range(3) for j in range(i+1,3))/3
    vectorized=all_receiver_coral(values,3,4)
    first_grad=torch.autograd.grad(explicit,values,retain_graph=True)[0]
    second_grad=torch.autograd.grad(vectorized,values)[0]
    coral_error=float(abs(explicit.detach()-vectorized.detach()))
    gradient_error=float((first_grad-second_grad).abs().max())
    assert coral_error<1e-5 and gradient_error<1e-6
    rng=np.random.default_rng(69)
    a=rng.normal(size=(4,7))
    b=rng.normal(size=(5,7))
    numpy_coral=np.mean((a.mean(0)-b.mean(0))**2)+np.mean((np.cov(a,rowvar=False)-np.cov(b,rowvar=False))**2)
    assert abs(float(coral(torch.from_numpy(a),torch.from_numpy(b)))-numpy_coral)<1e-12
    student=materialize(Student(6),device='cuda').train()
    x=torch.randn(12,2,256,device='cuda')
    y=torch.arange(12,device='cuda')%6
    teacher_features=torch.randn(12,256,device='cuda')
    feature,logits=student(x)
    total,parts=objective(feature,logits,teacher_features,y,3,4)
    assert torch.allclose(total,parts[0]+.05*parts[1]+.01*parts[2])
    total.backward()
    active=[parameter for name,parameter in student.named_parameters() if not name.startswith('conv4.')]
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in active)
    assert student.fc2.weight.grad[:256].abs().sum()>0 and student.fc2.weight.grad[256:].abs().sum()>0
    record=dict(status='PASS',time=now(),paper_path=str(PAPER),paper_sha256=digest(PAPER),paper_pages_read=[2396,2397,2398,2399,2400],dimension_derivation='p2398 equal F1/F2; Eq3 MSE(F_teacher,F1); official teacher feature256 => F1=256,F2=256,total512',official_teacher_max_error=teacher_error,corrected_official_student_max_error=student_error,phase_unit_circle_error=phase_error,vectorized_CORAL_value_error=coral_error,vectorized_CORAL_gradient_error=gradient_error,CORAL_numpy_covariance_verified=True,all_active_student_gradients_finite=True,both_feature_halves_receive_gradient=True,unused_upstream_conv4_retained_and_reported=True,paper_Eq5_used_without_upstream_global_loss_scaling=True,scientific_IQ_loaded=False,code_sha256={str(path):digest(path) for path in (HERE/'cai_models.py',HERE/'check_cai.py',UPSTREAM/'Network1.py',UPSTREAM/'teacherNet.py',UPSTREAM/'complex.py')})
    write(EVIDENCE/'CAI_IMPLEMENTATION_CHECK.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
