"""Install a built wheel in an isolated venv and exercise it outside the checkout.

Reuses the caller's third-party CPU dependencies, but replaces the editable
project installation with a wheel. No model downloads or CUDA execution.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='medgemma wheel check ') as tmp:
        root = Path(tmp)
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(root / 'env')
        python = root / 'env' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        # venv's system site is the base interpreter, not necessarily the caller's
        # venv. Explicitly expose third-party packages from the testing environment.
        site_paths = json.loads(subprocess.check_output([sys.executable, '-c',
            'import json,site; print(json.dumps(site.getsitepackages()))'], text=True))
        target_site = Path(json.loads(subprocess.check_output([str(python), '-c',
            'import json,site; print(json.dumps(site.getsitepackages()))'], text=True))[0])
        (target_site / 'test_dependencies.pth').write_text('\n'.join(site_paths) + '\n')
        subprocess.run([str(python), '-m', 'pip', 'install', '--no-deps', '--ignore-installed', str(wheel)], check=True)
        test = root / 'test_installed_package.py'
        shutil.copyfile(repo / 'tests/test_installed_package.py', test)
        env = {**os.environ, 'MEDGEMMA_EXPECT_INSTALLED_ROOT': str(target_site),
               'HF_HUB_OFFLINE': '1', 'WANDB_MODE': 'disabled'}
        env.pop('PYTHONPATH', None)
        subprocess.run([str(python), '-I', str(test), '-v'], cwd=root, env=env, check=True)
    print('PASS: wheel validation, CLI imports and R resources work outside the checkout.')


if __name__ == '__main__':
    main()
