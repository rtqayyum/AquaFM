"""Synthetic API replies only. No network calls or scientific claims."""
import unittest
from unittest.mock import Mock
from aquafm.preflight import probe


def response(status, features):
    r=Mock(status_code=status, headers={})
    r.json.return_value={'features':features}
    cm=Mock(); cm.__enter__=Mock(return_value=r); cm.__exit__=Mock(return_value=False)
    return cm


def params(cohort, code):
    return dict(f='json',hydrologic_unit_code='02',parameter_code=code,data_type='Continuous values',site_type_code='ST',computation_identifier='Instantaneous',limit=1000)


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.c=dict(start='2023-01-01',end='2025-01-01')
        self.row={'geometry':{'coordinates':[-75,40]},'properties':{**params('C03','00010'),'id':'series','monitoring_location_id':'site','begin':'2022-01-01T00:00:00Z','end':'2025-01-02T00:00:00Z','hydrologic_unit_code':'02040101'}}
        self.obs={'properties':dict(time='2024-01-01T00:00:00Z',value='12',approval_status='Approved',unit_of_measure='degC',time_series_id='series',qualifier=None)}
    def run_probe(self, responses):
        s=Mock(); s.get.side_effect=responses
        report=probe(s,'https://example.invalid',params,['C03'],self.c,'mock-secret-key')
        self.assertNotIn('mock-secret-key',str(report))
        return s,report
    def test_passed(self):
        s,r=self.run_probe([response(200,[self.row]),response(200,[self.obs])])
        self.assertEqual(r['status'],'passed'); self.assertEqual(s.get.call_count,2)
        self.assertEqual(s.get.call_args_list[0].kwargs['params']['limit'],10)
        self.assertEqual(s.get.call_args_list[1].kwargs['params']['limit'],5)
        self.assertFalse(s.get.call_args_list[0].kwargs['allow_redirects'])
    def test_400(self):
        s,r=self.run_probe([response(400,[])])
        self.assertEqual(r['status'],'failed'); self.assertEqual(r['checks'][0]['http_status'],400); self.assertEqual(s.get.call_count,1)
    def test_empty_metadata(self):
        s,r=self.run_probe([response(200,[])])
        self.assertEqual(r['status'],'inconclusive'); self.assertEqual(s.get.call_count,1)
    def test_missing_fields(self):
        row={'properties':{'id':'series'},'geometry':{'coordinates':[-75,40]}}
        s,r=self.run_probe([response(200,[row])])
        self.assertEqual(r['checks'][0]['status'],'metadata_fields_missing'); self.assertEqual(s.get.call_count,1)
    def test_wrong_series(self):
        self.obs['properties']['time_series_id']='wrong'
        _,r=self.run_probe([response(200,[self.row]),response(200,[self.obs])])
        self.assertEqual(r['status'],'failed')

if __name__=='__main__': unittest.main()
