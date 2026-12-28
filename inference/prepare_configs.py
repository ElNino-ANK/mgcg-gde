#!/usr/bin/env python3
"""Write portable Cobaya configurations without launching an inference run."""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camb', type=Path, required=True,
                        help='Patched and compiled CAMB 1.6.5 source directory')
    parser.add_argument('--packages', type=Path, required=True,
                        help='Cobaya directory containing the likelihood data')
    parser.add_argument('--chains', type=Path, default=ROOT.parent / 'chains',
                        help='Directory containing the two chain covariance matrices')
    parser.add_argument('--out', type=Path, required=True,
                        help='New directory for configurations and future run outputs')
    parser.add_argument('--positive-de', action='store_true',
                        help='Add the explicit positive-present-DE support factor')
    args = parser.parse_args()
    for key in ('camb', 'packages', 'chains'):
        path = getattr(args, key).expanduser().resolve()
        if not path.is_dir():
            parser.error(f'--{key} directory does not exist: {path}')
        setattr(args, key, path)
    if not (args.camb / 'camb' / 'dark_energy.py').is_file():
        parser.error('--camb must name a CAMB source directory containing camb/dark_energy.py')
    for name in ('lcdm_pps', 'mgcg_pps_zd'):
        if not (args.chains / (name + '.covmat')).is_file():
            parser.error(f'Missing covariance matrix: {name}.covmat')
    import yaml
    destination = args.out.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for source in sorted((ROOT / 'mgcg_code' / 'yaml').glob('*.yaml')):
        info = yaml.safe_load(source.read_text())
        info['packages_path'] = str(args.packages)
        info['theory']['camb']['path'] = str(args.camb)
        info['likelihood']['likelihood_cmb3_zw.CMB3ZW']['python_path'] = str(ROOT / 'mgcg_code' / 'cmb_spa')
        if args.positive_de:
            info['likelihood']['positive_de_prior.PositiveDE'] = {
                'python_path': str(ROOT / 'run_checks'), 'stop_at_error': True}
        minimize = info.get('sampler', {}).get('minimize')
        if minimize and 'covmat' in minimize:
            minimize['covmat'] = str(args.chains / Path(minimize['covmat']).name)
        info['output'] = str(destination / 'runs' / source.stem)
        target = destination / source.name
        target.write_text('# Configured paths; no inference run has been launched.\n' +
                          yaml.safe_dump(info, sort_keys=False, allow_unicode=True))
        print(target)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
