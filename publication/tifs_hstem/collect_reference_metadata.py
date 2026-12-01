"""Read-only DOI/primary-source reference verification; no model operations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,re,time,requests
from build_tables import HERE
OUT=HERE/'output/editorial_audit/references';OUT.mkdir(parents=True,exist_ok=True)
source=(HERE/'references.bib').read_text(encoding='utf-8')
entries=re.split(r'(?=@\w+\{)',source)
records=[]
for entry in entries:
    m=re.match(r'@(\w+)\{([^,]+),',entry)
    if not m:continue
    doi=re.search(r'\bdoi\s*=\s*\{([^}]+)\}',entry)
    title=re.search(r'\btitle\s*=\s*\{(.*?)\},\s*(?:\w+\s*=)',entry,re.S)
    records.append(dict(key=m[2],doi=doi[1] if doi else None,title=title[1] if title else '',original=entry))

def fetch(row):
    if row['doi']:
        url='https://api.crossref.org/works/'+row['doi']
    else:
        url='https://api.crossref.org/works'
    try:
        response=requests.get(url,params=None if row['doi'] else {'query.bibliographic':row['title'].replace('{','').replace('}',''),'rows':2},timeout=35,
            headers={'User-Agent':'HStem-manuscript-reference-audit/1.0'})
        result=dict(key=row['key'],request_url=response.url,http_status=response.status_code)
        if response.ok:result['crossref']=response.json()['message']
        else:result['error']=response.text[:250]
    except Exception as e:result=dict(key=row['key'],error=str(e))
    (OUT/(row['key']+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--summary',action='store_true');args=parser.parse_args()
    if args.summary:
        summary=[]
        for p in sorted(OUT.glob('*.json')):
            row=json.loads(p.read_text(encoding='utf-8'));m=row.get('crossref')
            if not m:continue
            m=m['items'][0] if 'items' in m else m
            summary.append(dict(key=row['key'],title=m.get('title'),authors=[a.get('given','')+' '+a.get('family','') for a in m.get('author',[])],
                venue=m.get('container-title'),date=m.get('published'),volume=m.get('volume'),issue=m.get('issue'),pages=m.get('page'),doi=m.get('DOI')))
        print(json.dumps(summary,ensure_ascii=True,indent=1))
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(fetch,records))
        print(json.dumps([dict(key=r['key'],status=r.get('http_status'),error=r.get('error')) for r in result],indent=2))
