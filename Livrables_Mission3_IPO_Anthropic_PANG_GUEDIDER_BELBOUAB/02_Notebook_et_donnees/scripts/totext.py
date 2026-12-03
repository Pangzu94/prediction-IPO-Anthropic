import sys
from bs4 import BeautifulSoup
s=BeautifulSoup(open(sys.argv[1],encoding='utf-8',errors='ignore').read(),'lxml')
for t in s(['script','style']): t.decompose()
txt=s.get_text('\n')
import re
txt=re.sub(r'\n\s*\n+','\n',txt)
open(sys.argv[2],'w').write(txt)
