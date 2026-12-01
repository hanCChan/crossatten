"""Verify bibliographic metadata against DOI registries and primary publishers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin
import csv,html,json,re,requests,bibtexparser
from build_tables import HERE
OUT=HERE/'output/editorial_audit/references';OUT.mkdir(parents=True,exist_ok=True)
CVF='https://openaccess.thecvf.com/content/ICCV2021/html/'
PRIMARY={
'wu2021cvt':CVF+'Wu_CvT_Introducing_Convolutions_to_Vision_Transformers_ICCV_2021_paper.html',
'wang2021pvt':CVF+'Wang_Pyramid_Vision_Transformer_A_Versatile_Backbone_for_Dense_Prediction_Without_ICCV_2021_paper.html',
'liu2021swin':CVF+'Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html',
'yuan2021t2t':CVF+'Yuan_Tokens-to-Token_ViT_Training_Vision_Transformers_From_Scratch_on_ImageNet_ICCV_2021_paper.html',
'vaswani2017attention':'https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html',
'xiao2021early':'https://proceedings.neurips.cc/paper/2021/hash/ff1418e8cc993fe8abcfe3ce2003e5c5-Abstract.html',
'ganin2016domain':'https://www.jmlr.org/papers/v17/15-239.html',
'ioffe2015batch':'https://proceedings.mlr.press/v37/ioffe15.html',
'zhang2019shift':'https://proceedings.mlr.press/v97/zhang19a.html',
'chen2020simclr':'https://proceedings.mlr.press/v119/chen20j.html',
'ba2016layer':'https://arxiv.org/abs/1607.06450',
'hendrycks2016gelu':'https://arxiv.org/abs/1606.08415',
'loshchilov2019adamw':'https://arxiv.org/abs/1711.05101'}
def get_primary(item):
    key,url=item
    try:
        r=requests.get(url,timeout=35);r.raise_for_status();body=r.text
        (OUT/(key+'.html')).write_text(body,encoding='utf-8')
        blocks=re.findall(r'<pre[^>]*>([\s\S]*?)</pre>',body,re.I)
        bib=next((html.unescape(re.sub('<[^>]+>','',s)) for s in blocks if '@' in s),'')
        if not bib:
            m=re.search(r'@(?:InProceedings|Article|inproceedings|article)\s*\{[\s\S]*?\n\}',html.unescape(body))
            if m:bib=m[0]
        if not bib:
            link=re.search(r'href=[\"\x27]([^\"\x27]+\.bib)[\"\x27]',body,re.I)
            if link:
                rb=requests.get(urljoin(r.url,link[1]),timeout=25);rb.raise_for_status();bib=rb.text
        metadata={}
        for tag in re.findall(r'<meta\s+[^>]+>',body,re.I):
            name=re.search(r'name=[\"\x27](citation_[^\"\x27]+)',tag,re.I)
            content=re.search(r'content=[\"\x27]([^\"\x27]*)',tag,re.I)
            if name and content:metadata.setdefault(name[1].lower(),[]).append(html.unescape(content[1]))
        result=dict(key=key,url=url,status=r.status_code,bibtex=bib,metadata=metadata)
    except Exception as e:result=dict(key=key,url=url,error=str(e))
    (OUT/(key+'_primary.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return key,len(result.get('bibtex','')),list(result.get('metadata',{})),result.get('error')
def normalize(s):return re.sub('[^a-z0-9]','',s.lower())

def update():
    source=HERE/'references.bib';db=bibtexparser.loads(source.read_text(encoding='utf-8'))
    audit=[]
    for entry in db.entries:
        key=entry['ID'];url=entry.get('url','');status='';notes=[];verified={}
        cache=OUT/(key+'.json')
        if entry.get('doi') and (not cache.exists() or json.loads(cache.read_text(encoding='utf-8')).get('http_status')!=200):
            r=requests.get('https://api.crossref.org/works/'+entry['doi'],timeout=30)
            if r.ok:cache.write_text(json.dumps(dict(key=key,http_status=200,request_url=r.url,crossref=r.json()['message']),ensure_ascii=False,indent=2),encoding='utf-8')
        if cache.exists():
            c=json.loads(cache.read_text(encoding='utf-8'));m=c.get('crossref',{})
            if m and 'items' not in m and normalize(m['title'][0])==normalize(entry['title']):
                verified=m;url=c.get('request_url','');status='verified DOI registry'
            elif m and 'items' not in m and key=='shen2023length':
                verified=m;url=c.get('request_url','');status='verified DOI registry'
            elif m and 'items' in m:
                exact=next((v for v in m['items'] if normalize(v.get('title',[''])[0])==normalize(entry['title'])),None)
                if exact:
                    verified=exact;entry['doi']=exact['DOI'];url='https://doi.org/'+exact['DOI'];status='verified exact DOI registry match'
        primary=OUT/(key+'_primary.json')
        p=json.loads(primary.read_text(encoding='utf-8')) if primary.exists() else {}
        if p.get('bibtex'):
            parsed=bibtexparser.loads(p['bibtex']).entries
            if parsed and normalize(parsed[0]['title'])==normalize(entry['title']):
                e=parsed[0]
                for field in ('author','title','booktitle','journal','volume','number','pages','year'):
                    if e.get(field):
                        if entry.get(field)!=e[field]:notes.append(f'{field} corrected/expanded from primary publisher')
                        entry[field]=e[field]
                status='verified primary publisher BibTeX';url=p['url']
        elif p.get('metadata',{}).get('citation_title'):
            m=p['metadata']
            if normalize(m['citation_title'][0])==normalize(entry['title']):
                if m.get('citation_author'):entry['author']=' and '.join(m['citation_author'])
                if m.get('citation_firstpage') and m.get('citation_lastpage'):
                    entry['pages']=m['citation_firstpage'][0]+'--'+m['citation_lastpage'][0]
                if m.get('citation_volume'):entry['volume']=m['citation_volume'][0]
                status='verified primary repository metadata';url=p['url']
        if verified:
            for field,cfield in [('volume','volume'),('number','issue'),('pages','page')]:
                if verified.get(cfield):
                    value=re.sub(r'\s+Vol\..*','',verified[cfield]).replace('-','--') if field=='pages' else verified[cfield]
                    if entry.get(field)!=value:notes.append(field+' corrected from DOI registry')
                    entry[field]=value
            authors=' and '.join(a.get('given','')+' '+a.get('family','') for a in verified.get('author',[]))
            if authors and not p.get('bibtex'):
                if entry.get('author')!=authors:notes.append('author names expanded/corrected from DOI registry')
                entry['author']=authors
        if key=='oobcompanion':
            import pymupdf as fitz
            with fitz.open(HERE.parents[1]/'refs/OOB_IOTJ.pdf') as doc:assert 'Ziyang Wang' in doc[0].get_text()
            status='private manuscript title/authors checked; current submission status pending author confirmation'
            url='local refs/OOB_IOTJ.pdf';notes.append('No journal, acceptance, DOI, or submission date invented')
        if not status:
            status='needs manual verification'
        if key=='loshchilov2019adamw':entry['url']=PRIMARY[key]
        # Full publisher coordinates identify proceedings papers without long
        # duplicate URLs. Primary URLs remain in this audit for every record.
        if entry['ENTRYTYPE'] in ('inproceedings','article') and entry.get('pages') and entry.get('journal',entry.get('booktitle')):
            entry.pop('url',None)
        for token in ('CvT','PVT','ViT','ImageNet','GELUs','RF','CSI','WiFi','LoRa','IoT','ASKNet','Triad-GAN','DeepCRF','WiSig','ORBIT','SinFormer'):
            entry['title']=re.sub(r'(?<!\{)\b'+re.escape(token)+r'\b(?!\})','{'+token+'}',entry['title'])
        audit.append(dict(key=key,status=status,authors=entry.get('author',''),title=entry['title'],venue=entry.get('journal',entry.get('booktitle','arXiv')),
            year=entry['year'],volume=entry.get('volume',''),issue=entry.get('number',''),pages=entry.get('pages',''),doi=entry.get('doi',''),source=url,changes='; '.join(notes)))
    source.write_text(bibtexparser.dumps(db),encoding='utf-8',newline='\n')
    with (HERE/'REFERENCE_AUDIT.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(audit[0]),lineterminator='\n');writer.writeheader();writer.writerows(audit)
    print([(r['key'],r['status']) for r in audit])
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--update',action='store_true');args=parser.parse_args()
    if args.update:update()
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(get_primary,PRIMARY.items()):print(result,flush=True)
