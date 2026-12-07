from pathlib import Path
import json,time,requests
arm=Path('t2pressure');url='http://'+(arm/'endpoint').read_text().strip()
for n in range(80):
 if (arm/'pressure_plan.jsonl').exists():break
 try:
  if requests.get(url+'/is_paused',timeout=4).json().get('is_paused'):
   time.sleep(4)
   if requests.get(url+'/is_paused',timeout=4).json().get('is_paused'):
    r=requests.post(url+'/resume',timeout=8);print(time.time(),r.status_code,flush=True)
 except requests.RequestException as ex:print(str(ex),flush=True)
 time.sleep(3)
