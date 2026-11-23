"""Entrée commune : rails, objets, GPS, entraînement et livraison vidéo/CSV.

Les données et les modèles restent hors Git. Les sous-commandes délèguent aux
fonctions éprouvées dans src ; aucune commande shell n'est lue dans le JSON.
"""
from pathlib import Path
import argparse
import hashlib
import json
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
COMMANDS = {
    'inspecter': ('presentation/inspect_source.py', 'Examiner une vidéo et son orientation'),
    'detecter-rails': ('presentation/infer_rails.py', 'Calculer les deux limites des rails'),
    'objets': ('objets/infer_gabarit_2d.py', 'Détecter les silhouettes dans le couloir'),
    'gps': ('localisation/run_localisation.py', 'Lire le GPS par OCR ou CSV et localiser la voie'),
    'presentation': ('presentation/build_video.py', 'Assembler vidéo, carte, CSV et ZIP'),
    'preparer-egopath': ('preparation/prepare_railsem_egopath.py', 'Préparer les annotations publiques ego-path'),
    'annotations': ('preparation/export_labelme.py', 'Exporter les polygones Labelme reviewed'),
    'preparer-taco': ('objets/prepare_taco_seg.py', 'Préparer le jeu de déchets'),
    'entrainer-objets': ('objets/train_litter.py', 'Adapter le modèle de déchets'),
    'evaluer-objets': ('objets/evaluate_original_coco.py', 'Évaluer sur les masques COCO originaux'),
    'contours': ('objets/lire_contours.py', 'Lire les contours exportés'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def execute(config, stage='all', selected=None):
    """Contrôler les sources, reprendre les étapes complètes, puis assembler.

    Une sortie commencée ou provenant d'une autre vidéo n'est jamais réutilisée.
    Un nouveau rendu doit désigner un nouveau dossier de sortie.
    """
    if stage not in ('check', 'predictions', 'presentation', 'all'):
        raise ValueError('Étape inconnue')
    config = Path(config).resolve()
    cfg = json.loads(config.read_text())
    if cfg.get('schema_version') != 1:
        raise ValueError('schema_version=1 requis')
    ids = [v['video_id'] for v in cfg['videos']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Les video_id doivent être uniques et la liste non vide')
    if selected and (len(selected) != len(set(selected)) or not set(selected) <= set(ids)):
        raise ValueError('Identifiant vidéo inconnu ou répété')
    jobs = [v for v in cfg['videos'] if not selected or v['video_id'] in selected]

    def path(value):
        p = Path(value).expanduser()
        return p if p.is_absolute() else (config.parent / p).resolve()

    def python_command(key):
        command = [str(path(cfg.get(key, sys.executable)))]
        if cfg.get('python_arch'):
            if sys.platform != 'darwin' or cfg['python_arch'] not in ('arm64', 'x86_64'):
                raise ValueError('Architecture explicite réservée à macOS')
            command = ['/usr/bin/arch', '-' + cfg['python_arch']] + command
        return command

    for job in jobs:
        source = path(job['source'])
        if not source.is_file() or sha(source) != job['source_sha256']:
            raise ValueError('Source absente ou modifiée : ' + job['video_id'])
    # All input identities are checked before starting the first job.
    for job in jobs:
        source = path(job['source'])
        if stage == 'check':
            print('Source vérifiée : ' + job['video_id'], flush=True)
            continue
        if stage in ('predictions', 'all') and job.get('new_predictions'):
            steps = [('rails', 'SOURCE_ET_PARAMETRES.json')]
            if job.get('detect_objects', True):
                steps.append(('objects', 'MANIFESTE.json'))
            for name, marker in steps:
                out = path(job[name + '_result'])
                if out.exists():
                    m = json.loads((out / marker).read_text())
                    if m.get('status') != 'complete' or m.get('source_sha256') != job['source_sha256']:
                        raise ValueError('Étape existante incomplète ou autre vidéo : ' + str(out))
                    if name == 'rails' and m.get('checkpoint_sha256') != sha(path(cfg['rail_checkpoint'])):
                        raise ValueError('Autre modèle utilisé par les rails existants')
                    if name == 'objects':
                        for filename, digest in m.get('inputs_sha256', {}).items():
                            if sha(filename) != digest:
                                raise ValueError('Entrée des objets modifiée : ' + filename)
                    print('Étape déjà terminée : ' + str(out), flush=True)
                    continue
                if name == 'rails':
                    args = ['detecter-rails', '--source', str(source), '--checkpoint',
                            str(path(cfg['rail_checkpoint'])), '--out', str(out), '--video-id', job['video_id']]
                else:
                    args = ['objets', '--rail-delivery', str(path(job['rails_result'])),
                            '--public-model', str(path(cfg['public_objects_checkpoint'])),
                            '--litter-model', str(path(cfg['litter_checkpoint'])), '--out', str(out),
                            '--public-imgsz', '960', '--litter-imgsz', '960',
                            '--public-conf', '0.25', '--litter-conf', '0.15']
                out.parent.mkdir(exist_ok=True, parents=True)
                with out.with_suffix('.log').open('x') as log:
                    print('Calcul : ' + job['video_id'] + ' / ' + name, flush=True)
                    subprocess.run(python_command('inference_python') + [str(ROOT/'lancer.py')] + args,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
        if stage in ('presentation', 'all'):
            cmd = python_command('presentation_python') + [str(ROOT/'lancer.py'), 'presentation',
                  '--config', str(config), '--video-id', job['video_id']]
            subprocess.run(cmd, check=True)
    return {'status': 'complete', 'stage': stage, 'videos': [v['video_id'] for v in jobs]}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    description = 'Détection des rails et gabarit 2D — un seul point d’entrée'
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('commande', nargs='?', help='pipeline, rails, ou une commande ci-dessous')
    parser.epilog = ('pipeline : lancer le traitement depuis projet.local.json\n'
                     'tester : vérifier le profil inference ou rails\n'
                     'rails : entraînement, préparation et évaluation DeepLab\n' +
                     '\n'.join(f'{key} : {value[1]}' for key, value in COMMANDS.items()) +
                     '\n\nExemples :\n  python lancer.py pipeline --config projet.local.json\n'
                     '  python lancer.py rails train --help\n  python lancer.py gps --help')
    if not argv or argv == ['--help'] or argv == ['-h']:
        parser.print_help()
        return 0
    # Preserve the previous launcher's --config form during the migration.
    if argv[0] == '--config':
        argv.insert(0, 'pipeline')
    command, forwarded = argv[0], argv[1:]
    if command == 'tester':
        p = argparse.ArgumentParser(description='Tests CPU sans données privées')
        p.add_argument('--profil', choices=['inference', 'rails'], default='inference')
        a = p.parse_args(forwarded)
        rail_tests = sorted((ROOT/'tests').glob('test_rails_*.py')) + [ROOT/'tests/test_annotations.py']
        if a.profil == 'rails':
            chosen = rail_tests
        else:
            chosen = [p for p in sorted((ROOT/'tests').glob('test_*.py')) if p not in rail_tests]
        return subprocess.run([sys.executable, '-m', 'pytest', '-q', *map(str,chosen)], cwd=ROOT).returncode
    if command == 'pipeline':
        p = argparse.ArgumentParser(description='Traiter les vidéos définies dans la configuration locale')
        p.add_argument('--config', type=Path, required=True)
        p.add_argument('--stage', choices=['check','predictions','presentation','all'], default='all')
        p.add_argument('--video-id', action='append')
        a = p.parse_args(forwarded)
        print(json.dumps(execute(a.config, a.stage, a.video_id), indent=2, ensure_ascii=False))
        return 0
    if command != 'rails' and command not in COMMANDS:
        parser.error('Commande inconnue : ' + command)
    for folder in [SRC, SRC/'objets', SRC/'localisation', SRC/'presentation', SRC/'preparation']:
        sys.path.insert(0, str(folder))
    previous = sys.argv
    try:
        sys.argv = [f'{Path(__file__).name} {command}'] + forwarded
        if command == 'rails':
            runpy.run_module('railtsv.cli', run_name='__main__')
        else:
            runpy.run_path(str(SRC/COMMANDS[command][0]), run_name='__main__')
    finally:
        sys.argv = previous
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
