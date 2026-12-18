import zipfile,io,csv,collections,re,json
from pathlib import Path
z=zipfile.ZipFile(Path(__file__).resolve().parent.parent / "data" / "raw" / "bolagsverket_bulkfil.zip")
f=io.TextIOWrapper(z.open("bolagsverket_bulkfil.txt"),encoding="utf-8",errors="replace",newline="")
r=csv.reader(f,delimiter=";"); h=next(r); ix={k:i for i,k in enumerate(h)}
C=collections.Counter
rows=bad=0; forms=C(); ab_ids={}; 
for row in r:
    rows+=1
    if len(row)!=len(h): bad+=1; continue
    forms[row[ix["organisationsform"]]]+=1
    if row[ix["organisationsform"]]!="AB-ORGFO": continue
    k=row[ix["organisationsidentitet"]]
    rec=(row[ix["avregistreringsdatum"]],row[ix["avregistreringsorsak"]],row[ix["pagandeAvvecklingsEllerOmstruktureringsforfarande"]],row[ix["registreringsdatum"]])
    old=ab_ids.get(k)
    if old is None: ab_ids[k]=rec
    else: ab_ids[k]=tuple(a or b for a,b in zip(old,rec))
print("rows",rows,"malformed",bad)
print("forms",forms.most_common(8))
reason=C(); kk_dereg=C(); ongoing=C(); ongoing_kk=C(); li=C(); both=0; newreg=C()
codes_example={}
for dd,why,on,reg in ab_ids.values():
    newreg[reg[:4]]+=1
    reason[why or ("(active)" if not dd else "(dereg, no reason)")]+=1
    if why.startswith("KKAV"):
        kk_dereg[dd[:4]]+=1
        if "KK" in on: both+=1
    if on:
        for part in on.split("|"):
            code=part.split("$")[0]; ongoing[code]+=1
            codes_example.setdefault(code,re.sub(r"\d{6}-?\d{4}","<id>",part)[:80])
            if code.startswith("KK"):
                m=re.search(r"(\d{4})-\d\d-\d\d",part)
                ongoing_kk[m.group(1) if m else "?"]+=1
print("unique AB",len(ab_ids))
print("status/reason",reason.most_common(20))
print("KKAV deregistrations by year", sorted(kk_dereg.items())[-16:], "total", sum(kk_dereg.values()), "earliest", min(k for k in kk_dereg if k))
print("ongoing codes",ongoing.most_common(12))
print("examples",codes_example)
print("ongoing bankruptcy by start year",sorted(ongoing_kk.items()))
print("concluded bankruptcies that also keep a start date",both)
print("AB registered per year", sorted(newreg.items())[-8:])

print("--- cohorts")
def kk_start(on):
    for p in on.split("|"):
        if p.startswith("KK-AVOMFO$"): return p.split("$")[1][:10]
    return ""
for start,end in (("2021-01-01","2023-12-31"),("2022-01-01","2024-12-31"),("2023-01-01","2025-12-31")):
    n=0; ev=C(); dur=0
    for dd,why,on,reg in ab_ids.values():
        if not reg or reg>=start or (dd and dd<start): continue
        n+=1
        s=kk_start(on)
        if why.startswith("KKAV") and dd<=end: ev["bankrupt (concluded)"]+=1
        elif s and start<=s<=end: ev["bankrupt (still ongoing)"]+=1
        elif why.startswith("KKAV"): ev["bankruptcy concluded after window"]+=1
        elif dd and dd<=end: ev["liquidation" if why.startswith("LIAV") else "merger" if why.startswith("FUAV") else "other exit"]+=1
    k=ev["bankrupt (concluded)"]+ev["bankrupt (still ongoing)"]
    print(start[:4],"-",end[:4],"companies",n,"bankrupt",k,f"({100*k/n:.1f}%)",dict(ev))
