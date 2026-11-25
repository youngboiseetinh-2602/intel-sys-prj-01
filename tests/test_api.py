"""Integration checks against the supplied model and corpus (no mocked inference)."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from api import app, coordinator, predictor

ROOT = Path(__file__).resolve().parents[1]


class WebsiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.features = json.loads((ROOT / 'example_request.json').read_text())
        cls.audit_directory = TemporaryDirectory()
        cls.monitor = coordinator().monitor
        cls.original_audit_path = cls.monitor.path
        cls.monitor.path = Path(cls.audit_directory.name) / 'audit.jsonl'

    @classmethod
    def tearDownClass(cls):
        cls.monitor.path = cls.original_audit_path
        cls.client.close()
        cls.audit_directory.cleanup()

    def test_website_and_static_assets(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn('Đường An', response.text)
        for path, content in [('/static/styles.css', 'text/css'), ('/static/app.js', 'javascript')]:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(content, response.headers['content-type'])

    def test_health_and_metadata(self):
        self.assertTrue(self.client.get('/health').json()['model_loaded'])
        metadata = self.client.get('/model-info').json()
        self.assertEqual(len(metadata['features']), 8)
        self.assertFalse(metadata['calibrated'])

    def test_prediction_matches_direct_model(self):
        response = self.client.post('/predict', json=self.features)
        self.assertEqual(response.status_code, 200)
        prediction = response.json()
        self.assertIn(prediction['prediction'], [0, 1])
        self.assertGreaterEqual(prediction['score'], 0)
        self.assertLessEqual(prediction['score'], 1)
        import joblib
        import pandas as pd
        pipeline = joblib.load(ROOT / 'diabetes_model.pkl')
        expected = float(pipeline.predict_proba(pd.DataFrame([self.features]))[0, 1])
        self.assertAlmostEqual(prediction['score'], expected, places=5)

    def test_analysis_has_sources_and_six_agents(self):
        response = self.client.post('/analyze', json={
            'features': self.features, 'question': 'Tiểu đường type 2 có yếu tố nguy cơ nào?'
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn(result['status'], ['ok', 'partial'])
        self.assertTrue(result['report']['prediction_available'])
        self.assertGreater(len(result['report']['sources']), 0)
        self.assertEqual(len(result['trace']), 6)
        self.assertNotIn('messages', result)

    def test_knowledge_only_skips_prediction(self):
        response = self.client.post('/analyze', json={
            'features': None, 'question': 'Tiểu đường type 2 có yếu tố nguy cơ nào?'
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertFalse(result['report']['prediction_available'])
        self.assertNotIn('DLPredictionAgent', [item['agent'] for item in result['trace']])
        self.assertGreater(len(result['report']['sources']), 0)

    def test_unknown_question_has_no_fabricated_sources(self):
        result = self.client.post('/analyze', json={'question': 'xyzzy987654321'}).json()
        self.assertEqual(result['report']['sources'], [])
        self.assertEqual(result['status'], 'partial')

    def test_invalid_features_rejected(self):
        for body in [{}, {**self.features, 'age': -1}, {**self.features, 'bmi': 0},
                     {**self.features, 'gender': 'invalid'}, {**self.features, 'extra': 1}]:
            with self.subTest(body=body):
                self.assertEqual(self.client.post('/predict', json=body).status_code, 422)
        self.assertEqual(self.client.post('/analyze', json={'question': 'a' * 1001}).status_code, 422)


if __name__ == '__main__':
    unittest.main()
