"""Verify dropout/HSIC full-state recovery before freezing the external baseline code."""
import external as e


def main():
    assert not e.REG.exists()
    arrays=e.source('N210_to_RTL');x,y=arrays['train']['x'],arrays['train']['y'];table,rank=e.pools(y)
    ids=e.torch.stack([table[k,0] for k in range(10)]).repeat(3);checks=[]
    for arm in ('FAN','IB-RFF'):
        job=next(j for j in e.jobs() if j['arm']==arm);m,opt,_,order,noise=e.initialize(job);m.train();channel=e.Channel('cuda')
        def step():
            loss,_=e.objective(m,job,x,y,ids,noise,channel,table,rank)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            return float(loss),e.cpu_state(m)
        step();path=e.EXEC/'additional_resume.pt'
        e.atomic_torch(path,dict(model=e.cpu_state(m),optimizer=opt.state_dict(),rng=e.rng_state(order),noise=noise.get_state()))
        loss,expected=step();snap=e.torch.load(path,map_location='cpu',weights_only=True)
        m.load_state_dict(snap['model']);opt.load_state_dict(snap['optimizer']);e.restore_rng(snap['rng'],order);noise.set_state(snap['noise'])
        actual_loss,actual=step()
        assert loss==actual_loss and all(e.torch.equal(v,actual[k]) for k,v in expected.items())
        checks.append(dict(arm=arm,exact_next_step=True,finite_loss=loss,diagnostic_steps=3))
        del m,opt,expected,actual,snap;e.torch.cuda.empty_cache()
    e.write(e.PUB/'S60A_ADDITIONAL_RECOVERY.json',dict(status='PASS',checks=checks,diagnostic_updates=6,formal_stages=0,
        code_sha256=e.digest(e.HERE/'external.py')))


if __name__=='__main__':main()
