"""Exercise installed runtime paths from outside the repository, without a GPU."""
import csv
from importlib.resources import files
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def write_rows(path, rows, delimiter=','):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def tiny_export(root):
    """A synthetic image-only export; no patient data or model weights required."""
    site = root / 'clients/site-1'
    site.mkdir(parents=True)
    task = dict(task='comet_fusion', classes=['NEG', 'POS'], n_clients=1,
                sites=['site-1'], panel_mode='image', panel_id='image-only',
                probes=[], modality='image', image_layout='montage')
    (root / 'task.json').write_text(json.dumps(task))
    # The cohort validator checks file presence, not image decoding.
    (root / 'synthetic-image.png').write_bytes(b'synthetic fixture, not model input')
    manifest = []
    for split, label in [('train', 'NEG'), ('validation', 'POS'), ('test', 'NEG')]:
        row = dict(patient_id=split, canonical_uid=split, diagnosis=label,
                   split=split, site_id='site-1')
        manifest.append(row)
        write_rows(root / f'{split}.csv', [dict(patient_id=split, diagnosis=label)])
        record = dict(row, label_name=label, panel_id=task['panel_id'],
                      classes=task['classes'], modality='image', prompt='[H&E]',
                      image='synthetic-image.png', image_layout='montage')
        if split != 'test':
            (site / f'{split}.json').write_text(json.dumps([record]))
        if split != 'train':
            (root / f'{split}.json').write_text(json.dumps([record]))
    write_rows(root / 'splits.tsv', manifest, '\t')
    write_rows(root / 'site_assignments.tsv', manifest, '\t')
    return task


class InstalledPackageTests(unittest.TestCase):
    def test_patient_validation_works_without_checkout_and_still_rejects_tampering(self):
        from medgemma_fl.methylation_validate import validate_clients
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = tiny_export(root)
            original = Path.cwd()
            try:
                os.chdir(root)
                self.assertEqual(validate_clients(root / 'clients', 1, True), task)
                path = root / 'clients/site-1/train.json'
                rows = json.loads(path.read_text())
                rows[0]['canonical_uid'] = 'validation'
                path.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError, 'placement|manifest'):
                    validate_clients(root / 'clients', 1, True)
            finally:
                os.chdir(original)

    def test_training_and_evaluation_cli_imports_from_another_directory(self):
        modules = [
            'medgemma_fl.training.centralized', 'medgemma_fl.training.federated',
            'medgemma_fl.evaluation.evaluate_subtype',
            'medgemma_fl.evaluation.evaluate_federated_tiles16',
            'medgemma_fl.experiments.run_silver_federated',
            'medgemma_fl.risk.cli',
            'medgemma_fl.preprocessing.prepare_central_diagnostics',
            'medgemma_fl.preprocessing.prepare_federated_tiles16',
            'medgemma_fl.fusion_splits', 'pipelines.medgemma_student',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for module in modules:
                with self.subTest(module=module):
                    result = subprocess.run([sys.executable, '-I', '-m', module, '--help'],
                        cwd=tmp, text=True, capture_output=True, timeout=90,
                        env={**os.environ, 'HF_HUB_OFFLINE': '1', 'WANDB_MODE': 'disabled'})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('usage:', result.stdout.lower())

    def test_r_resources_are_present_in_the_installed_distribution(self):
        for name in ('prepare.R', 'ridge.R', 'runtime.R'):
            self.assertTrue(files('methylation').joinpath(name).is_file(), name)


if __name__ == '__main__':
    expected = os.environ.get('MEDGEMMA_EXPECT_INSTALLED_ROOT')
    if expected:
        import medgemma_fl
        if not Path(medgemma_fl.__file__).resolve().is_relative_to(Path(expected).resolve()):
            raise SystemExit('Package probe resolved the source checkout instead of the installed wheel')
    unittest.main()
