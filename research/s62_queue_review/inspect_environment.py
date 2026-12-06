"""Read-only local/remote availability and Windows sleep evidence."""
from qreview_common import *
import subprocess,re,os


def main():
    rows=[]
    result=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True)
    for line in result.stdout.splitlines():
        fields=[x.strip() for x in line.split(',')]
        if len(fields)==4:rows.append(dict(index=fields[0],name=fields[1],memory=fields[2],utilization=fields[3]))
    config=Path.home()/'.ssh/config';blocks=[];current={}
    if config.exists():
        for line in config.read_text(encoding='utf-8').splitlines():
            bits=line.strip().split(None,1)
            if len(bits)!=2:continue
            key,value=bits;key=key.lower()
            if key=='host':
                if current:blocks.append(current)
                current=dict(alias=value)
            elif key in ('hostname','user','port'):current[key]=value
        if current:blocks.append(current)
    selected=[];seen=set()
    for item in reversed(blocks):
        host=item.get('hostname');port=item.get('port','22');user=item.get('user')
        if not host or not user or not re.fullmatch(r'[a-zA-Z0-9_.-]+',host) or not re.fullmatch(r'[a-zA-Z0-9_-]+',user) or not port.isdigit():continue
        key=(host,port,user)
        if key in seen:continue
        seen.add(key);selected.append(item)
        if len(selected)==2:break
    remote=[]
    for i,item in enumerate(selected,1):
        host=item['hostname'];cmd=['ssh','-F','NUL','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','StrictHostKeyChecking=yes',
            '-p',item.get('port','22'),item['user']+'@'+host,'nvidia-smi --query-gpu=index,name,memory.total,utilization.gpu --format=csv,noheader']
        try:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=8,creationflags=subprocess.CREATE_NO_WINDOW)
            message=(r.stdout if r.returncode==0 else r.stderr).replace(host,'<configured-node>')[:1500]
            remote.append(dict(node=f'recent_configured_node_{i}',returncode=r.returncode,GPU_query_succeeded=r.returncode==0,result=message))
        except subprocess.TimeoutExpired:remote.append(dict(node=f'recent_configured_node_{i}',GPU_query_succeeded=False,result='Read-only SSH availability check timed out; not counted as available compute.'))
    write(PUB/'COMPUTE_AVAILABILITY.json',dict(time=now(),local_GPUs=rows,verified_local_GPU_count=len(rows),remote_read_only_checks=remote,
        remote_resources_started=False,remote_jobs_launched=False,ssh_config_or_known_hosts_changed=False,
        task_parallelism='Independent registered fold/seed fits can be distributed; only verified idle resources with source caches and equivalent runtime may enter a new dispatcher. No DDP is needed.',
        active_S60_parallelism_changed=False))
    print('Verified local GPUs:',len(rows),'; verified remote GPU queries:',sum(r['GPU_query_succeeded'] for r in remote),flush=True)


if __name__=='__main__':main()
