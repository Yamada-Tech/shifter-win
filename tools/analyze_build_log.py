import io, re, sys

path = sys.argv[1] if len(sys.argv) > 1 else 'build-win.log'
lines = io.open(path, encoding='utf-8').read().splitlines()

reconfigure = [l for l in lines if 'Configuring done' in l or 'Generating done' in l or 'Running CMake' in l]
print('reconfigure lines:', reconfigure)

fails = {}
order = []
for i, l in enumerate(lines):
    if l.startswith('FAILED'):
        name = l[8:].strip()
        fails[name] = None
        order.append(name)
    elif order and fails[order[-1]] is None and ('error' in l or 'Error' in l):
        fails[order[-1]] = l.strip()

print('FAILED targets:', len(order))
for name in order:
    print('== ' + name)
    print('   first error: ' + str(fails[name]))

lnks = [l.strip() for l in lines if re.search(r'LNK\d+', l)]
print('--- LNK lines ---')
for l in lnks:
    print(l)
