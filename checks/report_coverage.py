"""Feasibility check: who filed digitally in 2022, and did they later go bankrupt?"""
import zipfile,io,csv,re,glob,os,collections
from pathlib import Path
RAW=str(Path(__file__).resolve().parent.parent / "data" / "raw")
C=collections.Counter
FIELDS={"total assets":"Tillgangar","equity":"EgetKapital","net turnover":"Nettoomsattning","profit for year":"AretsResultat",
        "cash":"KassaBank|KassaBankExklRedovisningsmedel","short-term debt":"KortfristigaSkulder","equity ratio":"Soliditet",
        "signing date":"UndertecknandeDatum","registration certificate date":"UnderskriftFastallelseintygDatum"}
TAG=re.compile(r'<ix:non(?:Fraction|Numeric)\b([^>]*)>')
NAME=re.compile(r'\bname="[^":]+:([^"]+)"'); CTX=re.compile(r'\bcontextRef="([^"]+)"')

filers={}; reports=0; bad=0; present=C(); years=C()
for path in sorted(glob.glob(RAW+"/annual-2022/*.zip")):
    with zipfile.ZipFile(path) as z:
        for entry in z.namelist():
            m=re.match(r"(\d{10})_(\d{4})-\d\d-\d\d\.zip$",entry)
            if not m: bad+=1; continue
            try:
                inner=zipfile.ZipFile(io.BytesIO(z.read(entry)))
                doc="".join(inner.read(x).decode("utf-8","replace") for x in inner.namelist() if x.endswith(("html","htm")))
            except Exception: bad+=1; continue
            reports+=1; years[m.group(2)]+=1; filers[m.group(1)]=path
            have=set()
            for a in TAG.findall(doc):
                n=NAME.search(a); c=CTX.search(a)
                if not n: continue
                ctx=c.group(1) if c else ""
                for label,pat in FIELDS.items():
                    if re.fullmatch(pat,n.group(1)) and ("date" in label or ctx.lower() in("period0","balans0")): have.add(label)
            present.update(have)
print("reports",reports,"unique companies",len(filers),"unreadable",bad)
print("fiscal year end",sorted(years.items()))
for k in FIELDS: print(f"  {k}: {100*present[k]/reports:.1f}%")

z=zipfile.ZipFile(RAW+"/bolagsverket_bulkfil.zip")
f=io.TextIOWrapper(z.open("bolagsverket_bulkfil.txt"),encoding="utf-8",errors="replace",newline="")
r=csv.reader(f,delimiter=";"); h=next(r); ix={k:i for i,k in enumerate(h)}
ab={}
for row in r:
    if len(row)!=len(h) or row[ix["organisationsform"]]!="AB-ORGFO": continue
    k=re.sub(r"\D","",row[ix["organisationsidentitet"]].split("$")[0])[-10:]
    rec=(row[ix["avregistreringsdatum"]],row[ix["avregistreringsorsak"]],row[ix["pagandeAvvecklingsEllerOmstruktureringsforfarande"]],row[ix["registreringsdatum"]])
    ab[k]=rec if k not in ab else tuple(a or b for a,b in zip(ab[k],rec))

def bankrupt(rec,start="2022-01-01",end="2024-12-31"):
    dd,why,on,_=rec
    if why.startswith("KKAV"): return dd<=end
    return any(p.startswith("KK-AVOMFO$") and start<=p.split("$")[1][:10]<=end for p in on.split("|"))
def alive(rec): 
    dd,_,_,reg=rec
    return reg and reg<"2021-01-01" and not (dd and dd<"2022-01-01")

matched=[k for k in filers if k in ab]
cohort={k:v for k,v in ab.items() if alive(v)}
fc=[k for k in matched if k in cohort]
ev_all=sum(bankrupt(v) for v in cohort.values()); ev_f=sum(bankrupt(cohort[k]) for k in fc)
total=int(open(RAW+"/annual-2022/total_2022_bytes.txt").read()); sample=sum(os.path.getsize(p) for p in glob.glob(RAW+"/annual-2022/*.zip"))
scale=total/sample
print(f"matched to a limited company: {len(matched)}/{len(filers)}")
print(f"cohort (registered before 2021, alive 2022-01-01): {len(cohort)} companies, {ev_all} bankrupt 2022-2024 ({100*ev_all/len(cohort):.2f}%)")
print(f"sample filers in cohort: {len(fc)}, bankrupt {ev_f} ({100*ev_f/len(fc):.2f}%)")
print(f"scale factor by size {scale:.1f}")
print(f"estimated 2022 filers in cohort {len(fc)*scale:,.0f} = {100*len(fc)*scale/len(cohort):.0f}% of cohort")
print(f"estimated bankrupt companies with a 2022 filing {ev_f*scale:,.0f} = {100*ev_f*scale/ev_all:.0f}% of bankruptcies")
per=C()
for k in fc: per[os.path.basename(filers[k])]+=1
for name,n in sorted(per.items()):
    e=sum(bankrupt(cohort[k]) for k in fc if os.path.basename(filers[k])==name)
    print(f"  {name}: {n} companies, {e} bankrupt ({100*e/n:.2f}%)")
