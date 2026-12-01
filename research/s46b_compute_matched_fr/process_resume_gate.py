"""A true fresh-Python-process recovery check using synthetic tensors only."""
from pathlib import Path
import argparse,copy,hashlib,json,random,subprocess,sys
import numpy as np
import torch
from cm_lp_fr import build_fr,stable_seed
from engineering_gate import setup,cpu_state,same
from xa.frontends import awgn
HERE=Path(__file__).resolve().parent

def objects(seed,device):
    setup(seed);m=build_fr(seed).to(device).train();o=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0005)
    order=torch.Generator(device=device).manual_seed(seed);noise=torch.Generator(device=device).manual_seed(seed+1)
    data=torch.randn(4,2,8192,generator=torch.Generator().manual_seed(460301)).to(device)
    return m,o,order,noise,data

def step(m,o,order,noise,data):
    device=data.device;ids=torch.randperm(4,generator=order,device=device)[:2];x=awgn(data[ids],0,50,noise)
    stream=(random.random(),float(np.random.rand()),torch.rand(2).tolist(),torch.rand(2,device=device).cpu().tolist(),ids.cpu().tolist())
    logits=m(x);loss=torch.nn.functional.cross_entropy(logits,ids)
    o.zero_grad(set_to_none=True);loss.backward();o.step()
    return dict(stream=stream,logits=logits.detach().cpu(),loss=float(loss.detach()),model=cpu_state(m),optimizer=copy.deepcopy(o.state_dict()))

def child(checkpoint,output):
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);device=state['device'];m,o,order,noise,data=objects(state['seed'],device)
    m.load_state_dict(state['model']);o.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['cpu_rng'].cpu())
    if state['cuda_rng']:torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    order.set_state(state['order_rng'].cpu());noise.set_state(state['noise_rng'].cpu())
    torch.save(step(m,o,order,noise,data),output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--child',nargs=2);a=p.parse_args();torch.set_num_threads(2)
    if a.child:
        inputs,outputs=[Path(x).resolve() for x in a.child]
        assert all(x.is_relative_to((HERE/'scratch').resolve()) for x in (inputs,outputs))
        child(inputs,outputs);return
    device='cuda' if torch.cuda.is_available() else 'cpu';seed=stable_seed('P-H5x160',0,201)
    m,o,order,noise,data=objects(seed,device);step(m,o,order,noise,data)
    state=dict(seed=seed,device=device,model=m.state_dict(),optimizer=o.state_dict(),cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        order_rng=order.get_state(),noise_rng=noise.get_state())
    scratch=HERE/'scratch';scratch.mkdir(exist_ok=True);checkpoint=scratch/'crossprocess_checkpoint.pt';output=scratch/'crossprocess_output.pt'
    torch.save(state,checkpoint);expected=step(m,o,order,noise,data)
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child',str(checkpoint),str(output)],cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
    (HERE/'PROCESS_RESUME_LOG.txt').write_bytes(result.stdout);assert result.returncode==0,result.stdout.decode(errors='replace')
    actual=torch.load(output,map_location='cpu',weights_only=False);assert same(expected,actual)
    record=dict(client_date='2026-12-01',status='PASS',device=device,fold=0,seed_label=201,
        fresh_python_process=True,model_bn_optimizer_logits_loss_and_all_rng_exact=True,synthetic_optimizer_updates=3,formal_fits=0,
        scientific_waveform_reads=0,scientific_model_inference=0,os_crash_or_power_failure_tested=False,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),checkpoint_bytes=checkpoint.stat().st_size,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'S46B_PROCESS_RESUME_GATE.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('S46-B fresh-process resume: all model/BN/optimizer/logits/loss/RNG values bit-identical; formal fits 0.',flush=True)

if __name__=='__main__':main()
