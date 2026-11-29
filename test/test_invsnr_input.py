import json

import pytest

import gnssrefl.gps as g
from gnssrefl.invsnr_cl import inv_json_candidates
from gnssrefl.invsnr_input import invsnr_input


@pytest.fixture
def refl_code(tmp_path, monkeypatch):
    monkeypatch.setenv('REFL_CODE', str(tmp_path))
    # the position is given, so the station is not looked up
    monkeypatch.setattr(g, 'queryUNR_modern', lambda station: (0, 0, 0))
    return tmp_path


def test_invsnr_looks_first_where_invsnr_input_writes(refl_code):
    invsnr_input('abcd', lat=-45.0, lon=170.0, height=10.0)
    written = refl_code / 'input' / 'abcd' / 'inv' / 'abcd.inv.json'
    assert written.is_file()
    assert inv_json_candidates('abcd')[0] == str(written)


def test_invsnr_still_looks_in_the_earlier_places(refl_code):
    assert inv_json_candidates('abcd')[1:] == [str(refl_code / 'input' / 'abcd' / 'abcd.inv.json'),
                                               str(refl_code / 'input' / 'abcd.inv.json')]


def test_a_named_strategy_is_looked_for_only_under_its_own_name(refl_code):
    invsnr_input('abcd', lat=-45.0, lon=170.0, height=10.0, extension='pier')
    assert inv_json_candidates('abcd', 'pier') == [str(refl_code / 'input' / 'abcd' / 'inv' / 'abcd.pier.json')]
    assert json.loads((refl_code / 'input' / 'abcd' / 'inv' / 'abcd.pier.json').read_text())['station'] == 'abcd'


def test_an_azimuth_range_through_north_is_written_as_given(refl_code):
    invsnr_input('abcd', lat=-45.0, lon=170.0, height=10.0, azim1=240, azim2=80)
    written = refl_code / 'input' / 'abcd' / 'inv' / 'abcd.inv.json'
    assert json.loads(written.read_text())['azilims'] == [240, 80]
