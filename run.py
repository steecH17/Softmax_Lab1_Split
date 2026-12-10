import argparse, json, os, platform, subprocess, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['cpu','gpu'])
parser.add_argument('--physical', type=int, default=None, help='Physical cores on host, verified separately')
parser.add_argument('--smoke', action='store_true')
a = parser.parse_args()
root = Path(__file__).resolve().parent
folder = root / (a.mode + ('_smoke' if a.smoke else '_results'))
folder.mkdir(exist_ok=True)
os.chdir(folder)

def run(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()

allowed = sorted(os.sched_getaffinity(0))
pairs = set()
for i in allowed:
    p = Path(f'/sys/devices/system/cpu/cpu{i}/topology')
    pairs.add(((p/'physical_package_id').read_text().strip(), (p/'core_id').read_text().strip()))
visible, logical = len(pairs), len(allowed)
p = a.physical if a.physical is not None else visible
if p < 1 or (a.mode == 'cpu' and (p > logical or p > visible)):
    raise SystemExit('Requested physical-core count exceeds visible CPU topology; inspect lscpu / WSL settings.')
if a.mode == 'cpu' and p < 4 and not a.smoke:
    raise SystemExit('At least 4 physical cores required for this experiment.')
flags = ['-std=c++17','-O3','-march=native','-fopenmp','-ffast-math','-fopt-info-vec-optimized=vectorization.txt']
Path('vectorization.txt').unlink(missing_ok=True)
if a.mode == 'cpu':
    commands = [['g++',*flags,str(root/'cpu.cpp'),'-o','softmax']]
else:
    arch = run(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader']).splitlines()[0].strip().replace('.','')
    if not arch.isdigit(): raise RuntimeError('Cannot identify CUDA compute capability')
    commands = [['g++',*flags,'-DWITH_CUDA','-c',str(root/'cpu.cpp'),'-o','cpu.o'],
                ['nvcc','-std=c++17','-O3',f'-arch=sm_{arch}','-c',str(root/'gpu.cu'),'-o','gpu.o'],
                ['nvcc','cpu.o','gpu.o','-Xcompiler=-fopenmp','-o','softmax']]
for cmd in commands:
    print(' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True)
cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor())
env=os.environ.copy()
for key in ['OMP_THREAD_LIMIT','OMP_PLACES','OMP_PROC_BIND','GOMP_CPU_AFFINITY']:
    env.pop(key,None)
env.update(OMP_DYNAMIC='FALSE',OMP_NUM_THREADS='4',OMP_WAIT_POLICY='PASSIVE')
if a.mode=='cpu':
    env.update(OMP_PLACES='cores',OMP_PROC_BIND='close')
meta = dict(mode=a.mode, cpu=cpu, gpu=run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']) if a.mode=='gpu' else 'not used',
            physical=p, visible_physical=visible, logical=logical, gcc=run(['g++','--version']).splitlines()[0], nvcc=run(['nvcc','--version']) if a.mode=='gpu' else 'not used',
            openmp=run(['bash','-c',"echo | g++ -fopenmp -dM -E -x c++ - | grep _OPENMP"]),
            libgomp=run(['g++','-print-file-name=libgomp.so']), libstdcpp=run(['g++','-print-file-name=libstdc++.so']),
            glibc=platform.libc_ver(), python=sys.version.split()[0], commands=[' '.join(x) for x in commands],
            lscpu=run(['lscpu']), os=platform.platform(), date=run(['date','-Is']),
            cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else 'unknown',
            omp_env={k:v for k,v in env.items() if k.startswith('OMP_')}, vectorization=Path('vectorization.txt').read_text())
if a.mode=='cpu' and visible!=p:
    print(f'WARNING: guest reports {visible} cores, host count {p}. WSL affinity may not reflect physical core placement.',flush=True)
Path('environment.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
subprocess.run(['./softmax',str(p)]+(['smoke'] if a.smoke else []),env=env,check=True)
print(f'Measurements saved: {folder}')
