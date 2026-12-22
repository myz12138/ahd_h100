"""Disjoint spans of the verbatim EoH prompt, using actual parent layout."""

def spans(prompt,evol,parents,operator):
 labels=['evolution']*len(prompt)
 def mark(a,b,g):labels[a:b]=[g]*(b-a)
 task=evol.prompt_task;assert prompt.startswith(task+'\n');mark(0,len(task)+1,'task');cursor=len(task)+1
 if operator in ['e1','e2']:
  for i,p in enumerate(parents):
   header=f'No.{i+1} algorithm and the corresponding code are: \n';a=prompt.index(header,cursor);d=a+len(header);c=d+len(p['algorithm'])+1;end=c+len(p['code']);assert prompt[d:c-1]==p['algorithm'] and prompt[c:end]==p['code'];mark(a,c,'parent_description');mark(c,end,'parent_code');cursor=end
 else:
  header='Algorithm description: ';a=prompt.index(header,cursor);d=a+len(header);c=d+len(parents[0]['algorithm'])+len('\nCode:\n');end=c+len(parents[0]['code']);assert prompt[d:d+len(parents[0]['algorithm'])]==parents[0]['algorithm'] and prompt[c:end]==parents[0]['code'];mark(a,c,'parent_description');mark(c,end,'parent_code');cursor=end
 marker='Thirdly, implement it in Python' if operator=='e2' else 'First, describe your new algorithm'
 a=prompt.index(marker,cursor);mark(a,len(prompt),'interface')
 out=[];a=0
 while a<len(prompt):
  z=a+1
  while z<len(prompt) and labels[z]==labels[a]:z+=1
  out.append({'message_index':0,'start':a,'end':z,'group':labels[a]});a=z
 assert set(x['group'] for x in out)=={'task','evolution','interface','parent_code','parent_description'}
 assert out[0]['start']==0 and out[-1]['end']==len(prompt) and all(x['end']==y['start'] for x,y in zip(out,out[1:]))
 return out
