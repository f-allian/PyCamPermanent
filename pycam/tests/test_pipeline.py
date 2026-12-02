"""
Tests for the automated pipeline in pipeline/ (run_mvp.py, web_data.py).

These use small fake files in a temporary folder. PyCam itself is not run and nothing
is copied over the network
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import pytest
import yaml

# The pipeline scripts import each other as plain modules (from sources import ...)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pipeline'))

import run_mvp
import web_data

DATE = datetime.date(2026, 11, 24)


# Helpers

def make_template(folder, **changes):
    """Write a template whose path settings all point at files that exist. Returns its path."""
    data_dir = folder / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ['dark_img', 'dark_spec', 'cell_cal']:
        (data_dir / name).mkdir(exist_ok=True)
    for name in ['bg_A.npy', 'bg_B.npy', 'line_0.txt', 'reg.txt', 'dil.txt', 'ld1.npy', 'ld2.npy',
                 'ils.txt', 'geom.txt', 'so2.txt', 'o3.txt']:
        (data_dir / name).touch()

    config = {
        'img_dir': './old_images',
        'spec_dir': './old_spectra',
        'transfer_dir': './old_transfer',
        'dark_img_dir': 'data/dark_img',
        'dark_spec_dir': 'data/dark_spec',
        'cell_cal_dir': 'data/cell_cal',
        'bg_A_path': 'data/bg_A.npy',
        'bg_B_path': 'data/bg_B.npy',
        'pcs_lines': ['data/line_0.txt'],
        'img_registration': 'data/reg.txt',
        'dil_lines': ['data/dil.txt'],
        'ld_lookup_1': 'data/ld1.npy',
        'ld_lookup_2': 'data/ld2.npy',
        'ILS_path': 'data/ils.txt',
        'default_cam_geom': 'data/geom.txt',
        'species_paths': {'SO2': {'path': 'data/so2.txt'}, 'O3': {'path': 'data/o3.txt'}},
        'cal_type_int': 1,
        'img_buff_size': 1500,
    }
    config.update(changes)
    template = folder / 'template.yml'
    with open(template, 'w') as f:
        yaml.safe_dump(config, f)
    return template


def make_args(dry_run=False, date=None):
    return argparse.Namespace(dry_run=dry_run, date=date)


def image_names(date, start, end):
    """Image file names every 5 minutes from start to end ('HH:MM') on the given date."""
    t = datetime.datetime.combine(date, datetime.time.fromisoformat(start))
    last = datetime.datetime.combine(date, datetime.time.fromisoformat(end))
    names = []
    while t <= last:
        names.append(f"{t:%Y-%m-%dT%H%M%S}_fltrA_1ss_Plume.png")
        t += datetime.timedelta(minutes=5)
    return names


class FakeSource:
    """Stands in for LocalSource / SshSource: the recording times of each day are given up front."""

    def __init__(self, days, problem=None, copy_error=None):
        self.days = days               # {date: ('11:30', '17:00'), ...}
        self.problem = problem
        self.copy_error = copy_error   # message for a SourceError raised by fetch_day
        self.fetched = []
        self.hours_asked = []          # the hours setting passed to each call

    def describe(self):
        return 'fake source'

    def check(self):
        return self.problem

    def list_day_files(self, date, hours=None):
        self.hours_asked.append(hours)
        if date not in self.days:
            return []
        names = image_names(date, *self.days[date])
        if hours is not None:
            names = [n for n in names if n[11:13] in hours]
        return names

    def fetch_day(self, date, dest, extensions, hours=None):
        self.hours_asked.append(hours)
        self.fetched.append(date)
        if self.copy_error:
            raise run_mvp.SourceError(self.copy_error)


def write_emission_file(path, times, flux):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['# Emission rates', '# datetime, flux (kg/s), flux_err (kg/s)']
    for t in times:
        lines.append(f"{t:%Y-%m-%d %H:%M:%S}, {flux}, 0.1")
    path.write_text('\n'.join(lines) + '\n')


def write_calibration_file(path, times, r2_values):
    lines = ['header line'] * 5 + ['timepoint,col density (doas),r-squared']
    for t, r2 in zip(times, r2_values):
        lines.append(f"{t:%Y-%m-%d %H:%M:%S},1e17,{r2}")
    path.write_text('\n'.join(lines) + '\n')


def make_processed_hour(folder, hour, flux, r2_values):
    """A fake pyplis Processed_ folder for one hour with all three flow types."""
    times = [datetime.datetime.combine(DATE, datetime.time(hour, m)) for m in (0, 10, 20)]
    processed = folder / f"Processed_2026-11-24T{hour:02d}0000"
    for flow in web_data.FLOW_TYPES:
        write_emission_file(processed / 'line_0' / f"20261124_EmissionRates_flow_{flow}.txt", times, flux)
    write_calibration_file(processed / 'full_calibration.csv', times, r2_values)
    return processed


@pytest.fixture
def pipeline_root(tmp_path, monkeypatch):
    """A pipeline folder with one site, its clock set to 18:30 UTC on DATE and processing faked."""
    template = make_template(tmp_path / 'template')
    site = {'name': 'testsite', 'template': str(template), 'source': {'type': 'local'},
            'min_minutes': 45, 'quiet_minutes': 60, 'min_free_gb': 0}
    root = tmp_path / 'root'
    root.mkdir()
    paths = {'root': root, 'code': tmp_path / 'code', 'python': sys.executable}

    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 24, 18, 30))

    processed = []

    def fake_process_day(site, raw_dir, date, paths):
        processed.append(date)
        return {'files': 10, 'doas_rows': 5, 'emission_files': 3, 'rows_line0': 5}

    monkeypatch.setattr(run_mvp, 'process_day', fake_process_day)
    return site, paths, processed


def use_source(monkeypatch, source):
    monkeypatch.setattr(run_mvp, 'make_source', lambda settings: source)


def state(paths, name):
    return paths['root'] / 'state' / 'testsite' / name


# Choosing which days to process

def test_finished_day_is_processed_once_and_marked_done(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    source = FakeSource({DATE: ('11:30', '17:00')})
    use_source(monkeypatch, source)

    updated = run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == [DATE]
    assert source.fetched == [DATE]
    assert updated == {DATE}
    done = json.loads(state(paths, '2026-11-24.done').read_text())
    assert done['files'] == 10
    assert 'copy_seconds' in done


def test_day_still_recording_waits(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    # Newest file at 18:00, only 30 minutes before the clock's 18:30
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '18:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert not (paths['root'] / 'state').exists()


def test_ready_after_utc_holds_back_today(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    # The Pi stopped at 13:00 (long enough ago to look finished), but the day is not over yet
    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 24, 15, 0))
    site['ready_after_utc'] = '17:15'
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '13:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))
    assert processed == []

    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 24, 17, 20))
    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))
    assert processed == [DATE]


def test_ready_after_utc_without_quotes(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    # Unquoted in a YAML file, 17:15 is read as 1035 (minutes)
    site['ready_after_utc'] = yaml.safe_load('t: 17:15')['t']
    assert site['ready_after_utc'] == 1035
    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 24, 17, 0))
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '13:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))
    assert processed == []

    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 24, 17, 20))
    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))
    assert processed == [DATE]


def test_bad_ready_after_utc_skips_the_site(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    site['ready_after_utc'] = 'evening'
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert 'ready_after_utc must be HH:MM' in (paths['root'] / 'status.log').read_text()


def test_ready_after_utc_does_not_hold_back_earlier_days(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 25, 9, 0))
    site['ready_after_utc'] = '17:15'
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == [DATE]


def test_day_without_data_gets_no_marker(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    use_source(monkeypatch, FakeSource({}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    # No marker, so the day is still processed if its data turns up later
    assert not (paths['root'] / 'state').exists()


def test_day_with_too_little_data_is_skipped(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    use_source(monkeypatch, FakeSource({DATE: ('12:00', '12:30')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert json.loads(state(paths, '2026-11-24.skipped').read_text())['minutes'] == 30


def test_days_with_a_marker_are_left_alone(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    days = {DATE - datetime.timedelta(days=n): ('11:30', '17:00') for n in range(3)}
    use_source(monkeypatch, FakeSource(days))
    site['lookback_days'] = 3
    state_dir = paths['root'] / 'state' / 'testsite'
    state_dir.mkdir(parents=True)
    (state_dir / '2026-11-22.done').touch()
    (state_dir / '2026-11-23.failed').touch()

    run_mvp.run_site(site, paths, make_args())

    assert processed == [DATE]


def test_copy_failure_gets_no_marker_and_is_retried(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    source = FakeSource({DATE: ('11:30', '17:00')}, copy_error="rsync timed out")
    use_source(monkeypatch, source)

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert not state(paths, '2026-11-24.failed').exists()
    assert 'copy failed' in (paths['root'] / 'status.log').read_text()

    # The connection is back on the next run
    source.copy_error = None
    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))
    assert processed == [DATE]
    assert source.fetched == [DATE, DATE]


def test_failed_day_is_marked_and_the_next_day_still_runs(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    yesterday = DATE - datetime.timedelta(days=1)
    use_source(monkeypatch, FakeSource({yesterday: ('11:30', '17:00'), DATE: ('11:30', '17:00')}))
    site['lookback_days'] = 2

    def process_day(site, raw_dir, date, paths):
        processed.append(date)
        if date == yesterday:
            raise run_mvp.ProcessingError("DOAS results are empty")
        return {'files': 10}

    monkeypatch.setattr(run_mvp, 'process_day', process_day)

    updated = run_mvp.run_site(site, paths, make_args())

    assert processed == [yesterday, DATE]
    assert updated == {DATE}
    failed = state(paths, '2026-11-23.failed')
    assert json.loads(failed.read_text())['error'] == "DOAS results are empty"
    assert 'FAILED' in (paths['root'] / 'status.log').read_text()


def test_failed_day_keeps_its_raw_copy(pipeline_root, monkeypatch):
    # The Pi deletes data after about 5 days, so a failed day must be re-runnable from our copy
    site, paths, processed = pipeline_root
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}))

    def process_day(site, raw_dir, date, paths):
        (raw_dir / 'image.png').touch()
        raise run_mvp.ProcessingError("pyplis exited with code 1")

    monkeypatch.setattr(run_mvp, 'process_day', process_day)
    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert (paths['root'] / 'work' / 'testsite' / '2026-11-24' / 'raw' / 'image.png').exists()


def test_hours_setting_limits_listing_and_copying(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    site['hours'] = [11, 12]
    site['quiet_minutes'] = 60
    # At 14:10 the day is still recording, but hours 11 and 12 are finished
    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 24, 14, 10))
    source = FakeSource({DATE: ('11:30', '17:00')})
    use_source(monkeypatch, source)

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == [DATE]
    assert source.hours_asked == [['11', '12'], ['11', '12']]


def test_hours_setting_too_little_data_is_skipped(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    site['hours'] = [11]   # 11:30 to 11:55 only
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert state(paths, '2026-11-24.skipped').exists()


@pytest.mark.parametrize('hours', [[], '11', [24], [11.5]])
def test_bad_hours_setting_skips_the_site(pipeline_root, monkeypatch, hours):
    site, paths, processed = pipeline_root
    site['hours'] = hours
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert 'hours must be' in (paths['root'] / 'status.log').read_text()


def test_without_hours_setting_the_whole_day_is_used(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    source = FakeSource({DATE: ('11:30', '17:00')})
    use_source(monkeypatch, source)

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert source.hours_asked == [None, None]


def test_reprocessed_day_is_published_again(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}))
    state_dir = paths['root'] / 'state' / 'testsite'
    state_dir.mkdir(parents=True)
    (state_dir / '2026-11-24.published').touch()   # left from an earlier version of the day

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert not (state_dir / '2026-11-24.published').exists()


def test_dry_run_writes_nothing(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    source = FakeSource({DATE: ('11:30', '17:00'), DATE - datetime.timedelta(days=1): ('12:00', '12:10')})
    use_source(monkeypatch, source)
    site['lookback_days'] = 2

    run_mvp.run_site(site, paths, make_args(dry_run=True))

    assert processed == []
    assert source.fetched == []
    assert not (paths['root'] / 'state').exists()
    assert not (paths['root'] / 'status.log').exists()


def test_unreachable_source_skips_the_site(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}, problem="cannot connect to pi@host"))

    updated = run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert updated == set()
    assert not (paths['root'] / 'state').exists()
    assert 'cannot connect' in (paths['root'] / 'status.log').read_text()


def test_full_disk_skips_the_site(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    source = FakeSource({DATE: ('11:30', '17:00')})
    use_source(monkeypatch, source)
    site['min_free_gb'] = 10 ** 9   # more than any disk has

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert source.fetched == []
    assert 'GB free' in (paths['root'] / 'status.log').read_text()


def test_dates_to_check_uses_lookback_days(monkeypatch):
    monkeypatch.setattr(run_mvp, 'now_utc', lambda: datetime.datetime(2026, 11, 24, 18, 0))

    assert run_mvp.dates_to_check({'lookback_days': 2}, None) == [datetime.date(2026, 11, 23), DATE]
    assert run_mvp.dates_to_check({'lookback_days': 1}, None) == [DATE]
    assert len(run_mvp.dates_to_check({}, None)) == 3
    assert run_mvp.dates_to_check({'lookback_days': 2}, '2026-11-01') == [datetime.date(2026, 11, 1)]


def test_data_minutes():
    names = image_names(DATE, '12:00', '12:50') + ['notes.txt', '2026-11-24T120000_spec.json']
    times = run_mvp.file_times(names, ['.png', '.npy'])
    assert len(times) == 11
    assert run_mvp.data_minutes(times) == 50
    assert run_mvp.data_minutes(run_mvp.file_times(['2026-11-24T120000_fltrA.png'], ['.png'])) == 0


# Volcano position

def make_fake_pyplis(folder, known):
    """A stand-in pyplis package whose source list is a text file, one name per line."""
    package = folder / 'pyplis'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (folder / 'sources.txt').write_text('\n'.join(known))
    (package / 'inout.py').write_text(
        "from pathlib import Path\n"
        f"LIST = Path(r'{folder / 'sources.txt'}')\n"
        "def get_source_ids():\n"
        "    return [n for n in LIST.read_text().splitlines() if n]\n"
        "def save_default_source(info):\n"
        "    LIST.write_text(LIST.read_text() + '\\n' + info['name'])\n"
        "    (LIST.parent / 'saved.txt').write_text(repr(info))\n")


def register(tmp_path, site, known):
    make_fake_pyplis(tmp_path / 'fake', known)
    env = dict(os.environ, PYTHONPATH=str(tmp_path / 'fake'))
    paths = {'python': sys.executable, 'code': tmp_path}
    log_path = tmp_path / 'log.txt'
    with open(log_path, 'w') as log_file:
        run_mvp.register_volcano(site, paths, env, log_file)
    return log_path.read_text()


def test_volcano_is_added_to_pyplis(tmp_path):
    site = {'volcano': {'name': 'Lastarria', 'lat': -25.168, 'lon': -68.507, 'altitude': 5706}}

    log = register(tmp_path, site, ['Etna', 'Lascar'])

    assert 'added' in log
    saved = (tmp_path / 'fake' / 'saved.txt').read_text()
    assert "'name': 'Lastarria'" in saved and "'lat': '-25.168'" in saved and "'altitude': '5706'" in saved


def test_known_volcano_is_left_alone(tmp_path):
    site = {'volcano': {'name': 'lascar', 'lat': 0, 'lon': 0, 'altitude': 0}}

    log = register(tmp_path, site, ['Etna', 'Lascar'])

    assert 'already' in log
    assert not (tmp_path / 'fake' / 'saved.txt').exists()


def test_no_volcano_in_site_file_does_nothing(tmp_path):
    assert register(tmp_path, {}, ['Etna']) == ''


def test_incomplete_volcano_skips_the_site(pipeline_root, monkeypatch):
    site, paths, processed = pipeline_root
    site['volcano'] = {'name': 'Lastarria', 'lat': -25.168}
    use_source(monkeypatch, FakeSource({DATE: ('11:30', '17:00')}))

    run_mvp.run_site(site, paths, make_args(date='2026-11-24'))

    assert processed == []
    assert 'missing: lon, altitude' in (paths['root'] / 'status.log').read_text()


# Sources

def test_local_source_lists_and_copies_a_whole_day(tmp_path):
    day = tmp_path / 'Images' / '2026' / '11' / '24'
    for hour, name in [('12', '2026-11-24T120000_a.png'), ('13', '2026-11-24T130000_b.npy'),
                       ('13', '2026-11-24T130000_c.json')]:
        (day / hour).mkdir(parents=True, exist_ok=True)
        (day / hour / name).write_text('x')
    (day / '2026-11-24T140000_d.png').write_text('x')   # archive data without hour folders
    (day / 'other').mkdir()
    (day / 'other' / '2026-11-24T150000_e.png').write_text('x')   # not an hour folder, ignored

    source = run_mvp.make_source({'type': 'local', 'day_path': str(tmp_path / 'Images/{yyyy}/{mm}/{dd}')})
    dest = tmp_path / 'raw'
    dest.mkdir()
    source.fetch_day(DATE, dest, ['.png', '.npy'])

    assert source.list_day_files(DATE) == ['2026-11-24T120000_a.png', '2026-11-24T130000_b.npy',
                                           '2026-11-24T130000_c.json', '2026-11-24T140000_d.png']
    assert sorted(p.name for p in dest.iterdir()) == ['2026-11-24T120000_a.png', '2026-11-24T130000_b.npy',
                                                      '2026-11-24T140000_d.png']
    assert source.list_day_files(datetime.date(2026, 11, 25)) == []


def test_local_source_hours_filter(tmp_path):
    day = tmp_path / '2026-11-24'
    (day / '11').mkdir(parents=True)
    (day / '11' / '2026-11-24T113000_a.png').write_text('x')
    (day / '2026-11-24T124500_b.png').write_text('x')     # flat archive layout
    (day / '2026-11-24T130000_c.png').write_text('x')
    source = run_mvp.make_source({'type': 'local', 'day_path': str(tmp_path / '{date}')})
    dest = tmp_path / 'raw'
    dest.mkdir()

    source.fetch_day(DATE, dest, ['.png'], ['11', '12'])

    assert source.list_day_files(DATE, ['11', '12']) == ['2026-11-24T113000_a.png', '2026-11-24T124500_b.png']
    assert sorted(p.name for p in dest.iterdir()) == ['2026-11-24T113000_a.png', '2026-11-24T124500_b.png']


def test_copy_day_removes_old_doas_output_but_keeps_raw_files(tmp_path):
    paths = {'root': tmp_path}
    raw_dir = tmp_path / 'work' / 'testsite' / '2026-11-24' / 'raw'
    (raw_dir / 'Processed_spec_old').mkdir(parents=True)
    (raw_dir / 'image.png').write_text('copied by an earlier run')

    run_mvp.copy_day({'name': 'testsite'}, FakeSource({}), DATE, paths)

    assert not (raw_dir / 'Processed_spec_old').exists()
    assert (raw_dir / 'image.png').exists()


# Template check and run config

def test_template_check_passes_when_all_files_exist(tmp_path):
    site = {'template': str(make_template(tmp_path))}
    assert run_mvp.check_template(site, tmp_path / 'root', tmp_path / 'code') is None


def test_template_check_reports_missing_files(tmp_path):
    site = {'template': str(make_template(tmp_path, ILS_path='data/no_such_ils.txt'))}
    problem = run_mvp.check_template(site, tmp_path / 'root', tmp_path / 'code')
    assert 'ILS_path' in problem
    assert 'no_such_ils.txt' in problem


def test_template_check_reports_missing_species_file(tmp_path):
    species = {'SO2': {'path': 'data/so2.txt'}, 'O3': {'path': 'data/missing_o3.txt'}}
    site = {'template': str(make_template(tmp_path, species_paths=species))}
    problem = run_mvp.check_template(site, tmp_path / 'root', tmp_path / 'code')
    assert 'missing_o3.txt' in problem


def test_cal_series_path_only_needed_for_cal_type_3(tmp_path):
    site = {'template': str(make_template(tmp_path, cal_series_path='data/no_such_series.csv'))}
    assert run_mvp.check_template(site, tmp_path / 'root', tmp_path / 'code') is None

    site = {'template': str(make_template(tmp_path, cal_type_int=3,
                                          cal_series_path='data/no_such_series.csv'))}
    problem = run_mvp.check_template(site, tmp_path / 'root', tmp_path / 'code')
    assert 'cal_series_path' in problem


def test_template_check_reports_empty_template(tmp_path):
    template = tmp_path / 'template.yml'
    template.write_text('')
    problem = run_mvp.check_template({'template': str(template)}, tmp_path / 'root', tmp_path / 'code')
    assert 'cannot be read' in problem


def test_run_config_points_data_folders_at_the_hour(tmp_path):
    site = {'template': str(make_template(tmp_path)), 'overrides': {'img_buff_size': 500}}
    raw_dir = tmp_path / 'work' / 'raw'

    config = run_mvp.build_run_config(site, raw_dir, tmp_path / 'code')

    for key in ['img_dir', 'spec_dir', 'transfer_dir']:
        assert config[key] == str(raw_dir)
    assert config['img_buff_size'] == 500


def test_run_config_makes_paths_absolute(tmp_path):
    site = {'template': str(make_template(tmp_path))}
    config = run_mvp.build_run_config(site, tmp_path / 'raw', tmp_path / 'code')

    assert config['ILS_path'] == str((tmp_path / 'data' / 'ils.txt').resolve())
    assert config['pcs_lines'] == [str((tmp_path / 'data' / 'line_0.txt').resolve())]
    assert config['species_paths']['SO2']['path'] == str((tmp_path / 'data' / 'so2.txt').resolve())


def test_relative_paths_prefer_the_code_folder(tmp_path):
    # PyCam looks in its own folder first, so a file there wins over one next to the template
    site = {'template': str(make_template(tmp_path / 'template'))}
    code_dir = tmp_path / 'code'
    (code_dir / 'data').mkdir(parents=True)
    (code_dir / 'data' / 'ils.txt').touch()

    config = run_mvp.build_run_config(site, tmp_path / 'raw', code_dir)

    assert config['ILS_path'] == str((code_dir / 'data' / 'ils.txt').resolve())
    assert config['ld_lookup_1'] == str((tmp_path / 'template' / 'data' / 'ld1.npy').resolve())


# Checking the PyCam output

def test_combine_doas_results(tmp_path):
    doas_dir = tmp_path / 'Processed_spec_1'
    doas_dir.mkdir()
    (doas_dir / 'a.csv').write_text('time,column\n1,10\n2,20\n')
    (doas_dir / 'b.csv').write_text('time,column\n3,30\n')

    rows = run_mvp.combine_doas_results(doas_dir, tmp_path / 'all.csv')

    assert rows == 3
    assert len((tmp_path / 'all.csv').read_text().splitlines()) == 4


def test_combine_doas_results_fails_without_results(tmp_path):
    doas_dir = tmp_path / 'Processed_spec_1'
    doas_dir.mkdir()
    with pytest.raises(run_mvp.ProcessingError):
        run_mvp.combine_doas_results(doas_dir, tmp_path / 'all.csv')

    (doas_dir / 'a.csv').write_text('time,column\n')
    with pytest.raises(run_mvp.ProcessingError):
        run_mvp.combine_doas_results(doas_dir, tmp_path / 'all.csv')


def test_check_emission_files(tmp_path):
    processed = make_processed_hour(tmp_path, 12, flux=1.5, r2_values=[0.9, 0.9, 0.9])
    n_files, rows_line0 = run_mvp.check_emission_files(processed)
    assert n_files == 3
    assert rows_line0 == 3


def test_empty_emission_file_is_a_failure(tmp_path):
    processed = make_processed_hour(tmp_path, 12, flux=1.5, r2_values=[0.9, 0.9, 0.9])
    write_emission_file(processed / 'line_0' / '20261124_EmissionRates_flow_histo.txt', [], 1.5)

    with pytest.raises(run_mvp.ProcessingError, match='flow_histo'):
        run_mvp.check_emission_files(processed)


def test_missing_line_0_is_a_failure(tmp_path):
    with pytest.raises(run_mvp.ProcessingError, match='line_0'):
        run_mvp.check_emission_files(tmp_path)


# Dashboard JSON

def test_build_day_merges_hours(tmp_path):
    hour_12 = make_processed_hour(tmp_path / '12', 12, flux=1.0, r2_values=[0.9, 0.9, 0.9])
    hour_13 = make_processed_hour(tmp_path / '13', 13, flux=3.0, r2_values=[0.9, 0.9, 0.9])

    day = web_data.build_day([hour_12, hour_13], DATE)

    assert day['date'] == '2026-11-24'
    # 2 hours x 3 times x 3 flow types
    assert len(day['time_series_data']) == 18
    histo = day['summary_stats']['all_data']['histo']
    assert histo['min'] == 1.0
    assert histo['max'] == 3.0
    assert histo['mean'] == 2.0


def test_build_day_r2_quality(tmp_path):
    processed = make_processed_hour(tmp_path, 12, flux=1.0, r2_values=[0.9, 0.4, ''])

    day = web_data.build_day([processed], DATE)

    glob_records = [r for r in day['time_series_data'] if r['type'] == 'glob']
    assert [r['r2_quality'] for r in glob_records] == ['Excellent', 'Acceptable', 'nan']
    assert glob_records[2]['r2'] is None
    # Only the Excellent point counts as good data
    assert day['summary_stats']['good_data']['glob']['mean'] == 1.0


def test_build_day_without_data_returns_none(tmp_path):
    assert web_data.build_day([], DATE) is None
    assert web_data.build_day([tmp_path], DATE) is None


def test_build_day_output_is_valid_json(tmp_path):
    processed = make_processed_hour(tmp_path, 12, flux=1.0, r2_values=['', '', ''])
    day = web_data.build_day([processed], DATE)
    # allow_nan=False fails on NaN or inf, which browsers can't parse
    json.dumps(day, allow_nan=False)


def make_processed_day(root, date_text='2026-11-24', marker='.done', flux=1.0):
    """A processed day under results/ with its state marker, as run_site leaves it."""
    make_processed_hour(root / 'results' / 'testsite' / date_text, 12, flux=flux, r2_values=[0.9, 0.9, 0.9])
    state_dir = root / 'state' / 'testsite'
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / f'{date_text}{marker}').touch()


def test_update_web_data_writes_the_day(tmp_path):
    make_processed_day(tmp_path)

    web_file = run_mvp.update_web_data({'name': 'testsite'}, DATE, tmp_path)

    day = json.loads(web_file.read_text())
    assert web_file.name == 'testsite_data_2026-11-24.json'
    assert day['summary_stats']['all_data']['histo']['max'] == 1.0
    assert json.loads((tmp_path / 'web' / 'testsite_dates.json').read_text()) == ['2026-11-24']


def test_update_web_data_ignores_failed_days(tmp_path):
    # A failed day can leave partial output behind
    make_processed_day(tmp_path, marker='.failed')
    assert run_mvp.update_web_data({'name': 'testsite'}, DATE, tmp_path) is None


# Publishing to the website folder

def make_day_file(folder, date='2026-11-24'):
    folder.mkdir(parents=True, exist_ok=True)
    day_file = folder / f'testsite_data_{date}.json'
    day_file.write_text(json.dumps({'date': date, 'time_series_data': []}))
    return day_file


def test_publish_copies_the_day_and_keeps_old_dates(tmp_path):
    website = tmp_path / 'website'
    website.mkdir()
    (website / 'testsite_dates.json').write_text(json.dumps(['2025-12-06', '2025-12-05']))
    (website / 'testsite_data_2025-12-06.json').write_text('old file')
    day_file = make_day_file(tmp_path / 'web')

    published = web_data.publish_day(day_file, website, 'testsite', tmp_path / 'backup')

    assert published == website / 'testsite_data_2026-11-24.json'
    assert json.loads(published.read_text())['date'] == '2026-11-24'
    dates = json.loads((website / 'testsite_dates.json').read_text())
    assert dates == ['2026-11-24', '2025-12-06', '2025-12-05']
    assert (website / 'testsite_data_2025-12-06.json').read_text() == 'old file'


def test_publish_twice_adds_no_duplicate(tmp_path):
    website = tmp_path / 'website'
    website.mkdir()
    day_file = make_day_file(tmp_path / 'web')

    web_data.publish_day(day_file, website, 'testsite', tmp_path / 'backup')
    web_data.publish_day(day_file, website, 'testsite', tmp_path / 'backup')

    assert json.loads((website / 'testsite_dates.json').read_text()) == ['2026-11-24']


def test_publish_backs_up_the_original_date_list_once(tmp_path):
    website = tmp_path / 'website'
    website.mkdir()
    (website / 'testsite_dates.json').write_text(json.dumps(['2025-12-06']))
    backup = tmp_path / 'backup' / 'testsite_dates.original.json'

    web_data.publish_day(make_day_file(tmp_path / 'web', '2026-11-24'), website, 'testsite', tmp_path / 'backup')
    assert json.loads(backup.read_text()) == ['2025-12-06']

    # A later publish must not overwrite the original with our changed list
    web_data.publish_day(make_day_file(tmp_path / 'web', '2026-11-25'), website, 'testsite', tmp_path / 'backup')
    assert json.loads(backup.read_text()) == ['2025-12-06']


def test_publish_to_missing_folder_raises(tmp_path):
    day_file = make_day_file(tmp_path / 'web')
    with pytest.raises(FileNotFoundError):
        web_data.publish_day(day_file, tmp_path / 'no_such_website', 'testsite', tmp_path / 'backup')


def test_update_website_dry_run_publishes_nothing(tmp_path, monkeypatch):
    website = tmp_path / 'website'
    website.mkdir()
    site = {'name': 'testsite', 'publish_dir': str(website)}
    monkeypatch.setattr(run_mvp, 'update_web_data', lambda site, date, root: pytest.fail("should not run"))

    run_mvp.update_website(site, {DATE}, tmp_path, dry_run=True)

    assert list(website.iterdir()) == []


def test_failed_publish_is_logged_and_retried(tmp_path):
    website = tmp_path / 'website'
    site = {'name': 'testsite', 'publish_dir': str(website)}
    make_processed_day(tmp_path)

    # The website folder is missing, so publishing fails
    run_mvp.update_website(site, {DATE}, tmp_path, dry_run=False)
    assert 'publishing FAILED' in (tmp_path / 'status.log').read_text()
    assert run_mvp.dates_waiting_to_publish(site, [DATE], tmp_path) == {DATE}

    website.mkdir()
    run_mvp.update_website(site, run_mvp.dates_waiting_to_publish(site, [DATE], tmp_path), tmp_path, dry_run=False)
    assert (website / 'testsite_data_2026-11-24.json').exists()
    assert (tmp_path / 'state' / 'testsite' / '2026-11-24.published').exists()
    assert run_mvp.dates_waiting_to_publish(site, [DATE], tmp_path) == set()


def test_nothing_waits_to_publish_without_publish_dir(tmp_path):
    make_processed_day(tmp_path)
    assert run_mvp.dates_waiting_to_publish({'name': 'testsite'}, [DATE], tmp_path) == set()


def test_broken_results_are_logged_separately_from_publishing(tmp_path, monkeypatch):
    site = {'name': 'testsite', 'publish_dir': str(tmp_path)}

    def broken(site, date, root):
        raise ValueError("bad emission file")

    monkeypatch.setattr(run_mvp, 'update_web_data', broken)
    run_mvp.update_website(site, {DATE}, tmp_path, dry_run=False)

    assert 'building web data FAILED: bad emission file' in (tmp_path / 'status.log').read_text()


# The command line

def write_site_file(root, website):
    (root / 'sites').mkdir(parents=True, exist_ok=True)
    site = {'name': 'testsite', 'source': {'type': 'local', 'day_path': str(root / 'none')},
            'publish_dir': str(website)}
    (root / 'sites' / 'testsite.yml').write_text(yaml.safe_dump(site))


def test_main_web_only_rebuilds_and_publishes(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    website = tmp_path / 'website'
    website.mkdir()
    write_site_file(root, website)
    make_processed_day(root)
    monkeypatch.setattr(run_mvp, 'run_site', lambda *args: pytest.fail("--web-only must not process"))

    run_mvp.main(['--root', str(root), '--date', '2026-11-24', '--web-only'])

    assert (root / 'web' / 'testsite_data_2026-11-24.json').exists()
    assert (website / 'testsite_data_2026-11-24.json').exists()
    assert not (root / 'run.lock').exists()


def test_main_retries_a_day_waiting_to_publish(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    website = tmp_path / 'website'
    website.mkdir()
    write_site_file(root, website)
    make_processed_day(root)   # done earlier, but its publish failed
    monkeypatch.setattr(run_mvp, 'run_site', lambda *args: set())

    run_mvp.main(['--root', str(root), '--date', '2026-11-24'])

    assert (website / 'testsite_data_2026-11-24.json').exists()


def test_main_exits_when_another_run_holds_the_lock(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    write_site_file(root, tmp_path / 'website')
    (root / 'run.lock').write_text('another run')
    monkeypatch.setattr(run_mvp, 'run_site', lambda *args: pytest.fail("must not run"))

    run_mvp.main(['--root', str(root)])

    assert (root / 'run.lock').read_text() == 'another run'


# Lock file

def test_second_run_cannot_take_the_lock(tmp_path):
    lock_file = tmp_path / 'run.lock'
    assert run_mvp.take_lock(lock_file)
    assert not run_mvp.take_lock(lock_file)


def test_old_lock_is_removed(tmp_path):
    lock_file = tmp_path / 'run.lock'
    lock_file.write_text('left behind by a crashed run')
    long_ago = time.time() - (run_mvp.STALE_LOCK_HOURS + 1) * 3600
    os.utime(lock_file, (long_ago, long_ago))

    assert run_mvp.take_lock(lock_file)
    assert 'pid' in lock_file.read_text()


# Site files

def test_load_sites_ignores_templates_and_disabled_sites(tmp_path):
    sites_dir = tmp_path / 'sites'
    sites_dir.mkdir()
    (sites_dir / 'a.yml').write_text(yaml.safe_dump({'name': 'a', 'source': {'type': 'local'}}))
    (sites_dir / 'b.yml').write_text(yaml.safe_dump({'name': 'b', 'source': {}, 'enabled': False}))
    (sites_dir / 'a_template.yml').write_text(yaml.safe_dump({'img_dir': './data'}))

    assert [s['name'] for s in run_mvp.load_sites(tmp_path, None)] == ['a']
    assert run_mvp.load_sites(tmp_path, 'other') == []


# Peak memory

class FakeResource:
    RUSAGE_CHILDREN = -1

    @staticmethod
    def getrusage(who):
        return argparse.Namespace(ru_maxrss=5662310)   # kilobytes, as on Linux


def test_peak_memory_is_in_gb(monkeypatch):
    monkeypatch.setattr(run_mvp, 'resource', FakeResource)
    assert run_mvp.peak_child_memory_gb() == 5.4


def test_peak_memory_is_none_without_resource(monkeypatch):
    monkeypatch.setattr(run_mvp, 'resource', None)
    assert run_mvp.peak_child_memory_gb() is None