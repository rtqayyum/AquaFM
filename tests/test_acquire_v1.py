"""Mocked API fixtures only; no network requests or scientific results."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aquafm import acquire


def feature(**overrides):
    p=dict(id='series-1',monitoring_location_id='USGS-01234567',begin='2022-01-01T00:00:00Z',end='2025-01-02T00:00:00Z',hydrologic_unit_code='02040101',parameter_code='00010',site_type_code='ST',data_type='Continuous values',computation_identifier='Instantaneous',unit_of_measure='degC')
    p.update(overrides)
    return {'id':'feature-1','geometry':{'type':'Point','coordinates':[-75,40]},'properties':p}


class TestV1Acquisition(unittest.TestCase):
    def setUp(self):
        self.c=dict(start='2023-01-01',end='2023-01-02',max_sites_per_parameter=8,usgs_parameters=['00010'],max_metadata_pages=30)

    def test_documented_query_fields(self):
        p=acquire.usgs_metadata_params('C03','00010')
        self.assertEqual(p['hydrologic_unit_code'],'02')
        self.assertEqual(p['data_type'],'Continuous values')
        self.assertNotIn('computation_period_identifier',p)

    def test_metadata_filters_and_utc(self):
        rows=[feature(),feature(id='wrong-huc',hydrologic_unit_code='05010101'),feature(id='daily',data_type='Daily values'),feature(id='well',site_type_code='GW'),feature(id='wrong-param',parameter_code='00300'),feature(id='short',end='2022-01-01T00:00:00Z')]
        got=acquire.usgs_candidates(rows,self.c,'C03','00010')
        self.assertEqual([(x[0],x[1]) for x in got],[('USGS-01234567','series-1')])

    def test_missing_key_blocks_bulk_download(self):
        with patch.dict('os.environ',{'USGS_API_KEY':''}), patch.object(acquire,'pages') as pages:
            self.assertEqual(acquire.usgs(self.c,'C03',None)['status'],'blocked')
            pages.assert_not_called()

    def test_mock_v1_download_uses_series_id_and_keeps_approved_only(self):
        props=dict(time='2023-01-01T00:15:00Z',value='12.5',approval_status='Approved',unit_of_measure='degC',time_series_id='series-1',qualifier=None,method_category='M')
        samples=[{'properties':props},{'properties':{**props,'time':'2023-01-01T00:30:00Z','approval_status':'Provisional'}},{'properties':{**props,'time':'2023-01-01T00:45:00Z','qualifier':['Ice']}},{'properties':{**props,'time':'2023-01-01T01:00:00Z','time_series_id':'other'}}]
        with tempfile.TemporaryDirectory(prefix='aquafm_mock_api_') as d, patch.object(acquire,'ROOT',Path(d)), patch.dict('os.environ',{'USGS_API_KEY':'fixture-not-a-real-key'}), patch.object(acquire,'pages',side_effect=[[feature()],samples]) as pages:
            got=acquire.usgs(self.c,'C03',None)
            self.assertEqual(got['status'],'downloaded')
            self.assertEqual(got['records'][0]['n'],1)
            self.assertTrue((Path(d)/got['records'][0]['path']).is_file())
            self.assertTrue(pages.call_args_list[0].args[1].endswith('/combined-metadata/items'))
            self.assertEqual(pages.call_args_list[1].args[2]['time_series_id'],'series-1')
            self.assertEqual(pages.call_count,2)


if __name__=='__main__': unittest.main()
