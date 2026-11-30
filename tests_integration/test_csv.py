"""Contrats d'intégration sur données synthétiques ; aucune précision terrain mesurée."""
from pathlib import Path
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import detection_rails as rails_module
import gabarit_2d as gabarit_module


class IntegrationCSVTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.image = np.zeros((48, 80, 3), np.uint8)
        self.mask = np.zeros((48, 80), np.uint8)
        self.mask[8:40, 20:60] = 1
        self.probs = np.stack([1-self.mask, self.mask]).astype(np.float32)
        self.info = dict(video='SYNTHETIC_TEST', frame='frame_0000', frame_video=0,
                         temps_s='0.000', image_width=80, image_height=48)
        # Inject a known segmentation: this tests the contract, not a trained model.
        self.detector = rails_module.RailDetector.__new__(rails_module.RailDetector)
        self.detector.model = None
        self.detector.device = 'cpu'
        self.detector.height, self.detector.width = 48, 80
        self.detector.min_score, self.detector.row_step = .55, 4
        self.detector.checkpoint_sha256 = 'synthetic-test-not-a-checkpoint'
        self.analyzer = gabarit_module.Gabarit2D()

    def prediction(self):
        with patch.object(rails_module, 'predict', return_value=(self.mask, self.probs)):
            return self.detector.detect(self.image, metadata=self.info)

    def object(self, x0, y0, x1, y1):
        mask = np.zeros((48, 80), bool)
        mask[y0:y1, x0:x1] = True
        return dict(mask=mask, class_name='synthetic_object', class_id=0)

    def test_import_is_passive(self):
        for name in ['detection_rails', 'gabarit_2d']:
            code = (f"import importlib.util,sys,os;sys.argv=['main','--other-option'];"
                    f"before=set(os.listdir('.'));s=importlib.util.spec_from_file_location('module',{str(ROOT/(name+'.py'))!r});"
                    "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
                    "assert not any(x in sys.modules for x in ['torch','ultralytics','numpy','cv2']);"
                    "assert before==set(os.listdir('.'))")
            subprocess.run([sys.executable, '-B', '-c', code], cwd=self.folder, check=True)

    def test_input_is_not_modified_and_midpoints_are_exact(self):
        image_before = self.image.copy()
        info_before = dict(self.info)
        result = self.prediction()
        np.testing.assert_array_equal(self.image, image_before)
        self.assertEqual(self.info, info_before)
        self.assertEqual(len(result['rows']), 12)
        for row in result['rows']:
            if row['valid']:
                self.assertEqual(row['x_centre'], (row['x_rail_gauche']+row['x_rail_droit'])/2)
            else:
                self.assertIsNone(row['x_centre'])

    def test_dimensions_are_checked(self):
        wrong = dict(self.info, image_width=800)
        with self.assertRaises(ValueError):
            self.detector.detect(self.image, metadata=wrong)

    def test_inside_outside_and_unknown(self):
        objects = [self.object(30, 12, 35, 16), self.object(2, 12, 7, 16), self.object(30, 0, 35, 4)]
        rows = self.analyzer.analyze(self.prediction(), objects)['rows']
        self.assertEqual([r['relation_2d'] for r in rows],
                         ['overlap_observed', 'no_overlap_observed', 'indeterminate'])
        self.assertEqual(rows[0]['overlap_pixel_count'], 20)
        self.assertIsNone(rows[2]['overlap_pixel_count'])

    def test_partial_support_is_not_a_negative(self):
        result = self.analyzer.analyze(self.prediction(), [self.object(2, 4, 7, 12)])
        row = result['rows'][0]
        self.assertEqual(row['support_status'], 'partial')
        self.assertEqual(row['overlap_pixel_count'], 0)
        self.assertEqual(row['relation_2d'], 'indeterminate')

    def test_boxes_are_not_masks(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze(self.prediction(), [{'class_name':'box', 'bbox':[1,2,3,4]}])

    def test_holes_survive_csv(self):
        obj = self.object(22, 10, 55, 32)
        obj['mask'][14:28, 28:48] = False
        result = self.analyzer.analyze(self.prediction(), [obj])
        target = gabarit_module.export_csv([result], self.folder/'gabarit.csv')
        with target.open(newline='') as handle:
            row = next(csv.DictReader(handle, delimiter=';'))
        contours = json.loads(row['full_contours_json'])
        restored = gabarit_module.reconstruct_mask(contours, 80, 48)
        np.testing.assert_array_equal(restored, obj['mask'])
        self.assertTrue(any(c['is_hole'] for c in contours))
        self.assertEqual([p.name for p in self.folder.iterdir()], ['gabarit.csv'])

    def test_no_object_frame_is_exported(self):
        result = self.analyzer.analyze(self.prediction(), [])
        self.assertEqual(result['rows'][0]['frame_status'], 'no_object_observation')
        self.assertEqual(result['rows'][0]['objects_detected'], 0)

    def test_existing_output_is_protected(self):
        target = self.folder/'rails.csv'
        target.write_text('KEEP')
        with self.assertRaises(FileExistsError):
            rails_module.export_csv([self.prediction()], target)
        self.assertEqual(target.read_text(), 'KEEP')

    def test_invalid_export_is_not_published(self):
        result = self.prediction()
        with self.assertRaises(ValueError):
            rails_module.export_csv([result, result], self.folder/'rails.csv')
        self.assertFalse((self.folder/'rails.csv').exists())

    def test_shared_preprocessing_and_two_csv(self):
        dataset = self.folder/'dataset'
        subprocess.run([sys.executable, str(ROOT/'preprocessing+object_detection_yolo26/extract_format.py'),
                        '--video', str(ROOT/'tests_integration/fixtures/video_synthetique.avi'),
                        '--out', str(dataset), '--step', '2', '--ext', 'png'],
                       check=True, capture_output=True, text=True)
        frames = list(rails_module.iter_dataset(dataset))
        self.assertEqual([info['frame_video'] for _,info in frames], [0,2,4])
        results = []
        for image, info in frames:
            h,w = image.shape[:2]
            mask = np.zeros((h,w), np.uint8); mask[8:h-8, w//3:2*w//3] = 1
            probs = np.stack([1-mask,mask]).astype(np.float32)
            with patch.object(rails_module, 'predict', return_value=(mask,probs)):
                results.append(self.detector.detect(image, metadata=info))
        rail_csv = rails_module.export_csv(results, self.folder/'rails.csv')
        class NoObjects:
            def detect(self, image, rails):
                return []
        gabarit_csv = gabarit_module.process_dataset(dataset, rail_csv, NoObjects(), self.folder/'gabarit.csv')
        with gabarit_csv.open(newline='') as handle:
            rows = list(csv.DictReader(handle, delimiter=';'))
        self.assertEqual([int(r['frame_video']) for r in rows], [0,2,4])
        self.assertEqual([float(r['temps_s']) for r in rows], [0,.2,.4])
        self.assertTrue(all(r['frame_status']=='no_object_observation' for r in rows))


if __name__ == '__main__':
    unittest.main()
