import sys, re, bisect, collections
mapf, logf = sys.argv[1], sys.argv[2]
syms=[]
for line in open(mapf, errors='replace'):
    p=line.split()
    if len(p)>=4 and re.fullmatch(r'[0-9a-f]{8,16}', p[0]) and p[2]=='0' and p[1]=='00000000' and not p[3].startswith('.'):
        syms.append((int(p[0],16), ' '.join(p[3:])))
syms.sort()
addrs=[a for a,_ in syms]
def name(off):
    i=bisect.bisect_right(addrs, off)-1
    return syms[i][1] if i>=0 else '?'
lines=open(logf,errors='replace').read().splitlines()
# last report block
starts=[i for i,l in enumerate(lines) if l.startswith('Sampler[gpu]:')]
blocks=starts[-int(sys.argv[3]) if len(sys.argv)>3 else -1:]
selfc=collections.Counter(); incl=collections.Counter(); total=0; mods=collections.Counter()
for b in blocks:
    total+=int(lines[b].split()[1])
    for l in lines[b+1:b+2500]:
        m=re.match(r'Sampler(Self|Incl)\[gpu\]: 0x([0-9a-f]+) (\d+)',l)
        if m:
            (selfc if m.group(1)=='Self' else incl)[name(int(m.group(2),16))]+=int(m.group(3)); continue
        m=re.match(r'SamplerModule\[gpu\]: (.+?)\s+(\d+)$',l)
        if m: mods[m.group(1)]+=int(m.group(2)); continue
        if l.startswith('Sampler[gpu]:'): break
print('total samples', total)
print('--- foreign leaf modules'); [print(f'{c*100/total:6.1f}% {m}') for m,c in mods.most_common(15)]
print('--- self'); [print(f'{c*100/total:6.1f}% {n[:150]}') for n,c in selfc.most_common(45)]
print('--- inclusive'); [print(f'{c*100/total:6.1f}% {n[:150]}') for n,c in incl.most_common(90)]
