#!/usr/bin/env python3
"""
Automated headless processing of PyCam data, one whole day at a time.

Meant to be run by cron, for example every hour. For every site file in <root>/sites/ it
looks at the last few days (lookback_days) and processes each day that has finished
recording and hasn't been processed yet: it copies the whole day into one folder, runs
process_emission_rates.py (doas, then pyplis) once, checks the output and writes the
dashboard JSON for that day. See pipeline/sites/example_site.yml for the site settings.

A day counts as finished when its newest file is older than quiet_minutes and, for today,
the clock is past ready_after_utc (if set). With the hours setting (e.g. [11, 12]) only those
UTC hours are copied and processed, to limit how much data leaves the instrument. Running once over the whole day means the
calibration window is only needed once, and PyCam fills in the start of the day from its
buffer after calibrating.

Folders under --root:
    sites/      one .yml file per site
    work/       <site>/<date>/raw with the copied raw data (deleted after a successful run,
                kept after a failed one so it can be re-run after the Pi has deleted it)
    results/    <site>/<date>/ with the DOAS and pyplis output
    state/      <site>/<date>.done, .failed, .skipped and .published
    logs/       <site>/<date>.log with the full PyCam output
    web/        dashboard JSON files
    status.log  one line per processed, skipped or failed day

What happens to a day:
    no data yet           nothing written, checked again next run
    still recording       nothing written, checked again next run
    copy failed           nothing written, retried next run (rsync carries on where it stopped)
    too little data       .skipped
    processing failed     .failed (delete it to try again)
    processed             .done, then the web data is written (and published, see below)

Examples:
    python pipeline/run_mvp.py --root /root/pycam_mvp --dry-run
    python pipeline/run_mvp.py --root /root/pycam_mvp
    python pipeline/run_mvp.py --root /root/pycam_mvp --date 2026-11-29
    python pipeline/run_mvp.py --root /root/pycam_mvp --date 2026-11-29 --web-only

If a site file has publish_dir, each processed day is also copied to the website folder and
its date added to the website's date list (see web_data.publish_day). A day whose publish
failed is tried again on the next run.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

try:
    import resource   # Linux only; used for the peak memory of the PyCam runs
except ImportError:
    resource = None

from sources import SourceError, hour_names, make_source
from web_data import build_day, publish_day, write_day

# Config keys that hold file or folder paths (same list as path_params in so2_camera_processor.py)
PATH_KEYS = ['img_dir', 'dark_img_dir', 'transfer_dir', 'spec_dir', 'dark_spec_dir', 'bg_A_path', 'bg_B_path',
             'cell_cal_dir', 'pcs_lines', 'img_registration', 'dil_lines', 'ld_lookup_1', 'ld_lookup_2',
             'ILS_path', 'default_cam_geom', 'cal_series_path', 'species_paths']

# These point at the raw data and are set to the day's work folder for every run
DATA_KEYS = ['img_dir', 'spec_dir', 'transfer_dir']

# pyplis needs the volcano's position (for the distance to the plume). For volcanoes not in its
# own list it asks NOAA's website at run time, and the run stops if that site is down. This adds
# the site's volcano to pyplis's local list first (run with the PyCam python). An existing entry
# is left alone.
REGISTER_VOLCANO = """
import sys
import pyplis.inout as io
name, lat, lon, altitude = sys.argv[1:5]
if name.lower() in [known.lower() for known in io.get_source_ids()]:
    print(f"volcano {name} is already in pyplis's list")
else:
    io.save_default_source({'name': name, 'lat': lat, 'lon': lon, 'altitude': altitude})
    print(f"volcano {name} added to pyplis's list")
"""

STEP_TIMEOUT = 4 * 60 * 60   # seconds allowed for one doas or pyplis run
STALE_LOCK_HOURS = 12        # a lock older than this is left over from a crashed run


class ProcessingError(Exception):
    pass


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def log(message):
    print(f"{now_utc():%Y-%m-%d %H:%M:%S} {message}", flush=True)


def take_lock(lock_file):
    """Create the lock file so two cron runs never process at the same time."""
    if lock_file.exists():
        age_hours = (time.time() - lock_file.stat().st_mtime) / 3600
        if age_hours < STALE_LOCK_HOURS:
            return False
        log(f"Removing old lock file ({age_hours:.1f} hours old)")
        lock_file.unlink()

    lock_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        # O_EXCL makes this fail if another run created the file in the meantime
        fd = os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, 'w') as f:
        f.write(f"pid {os.getpid()}, started {now_utc():%Y-%m-%d %H:%M:%S}\n")
    return True


def make_absolute(path, template_dir, code_dir):
    """
    Resolve a relative config path the same way PyCam does: relative to the code folder if
    it exists there, otherwise relative to the template's folder.
    """
    if not isinstance(path, str) or path.strip() == '':
        return path
    path = path.strip()
    if os.path.isabs(path):
        return path
    if (code_dir / path).exists():
        return str((code_dir / path).resolve())
    return str((template_dir / path).resolve())


def build_run_config(site, raw_dir, code_dir):
    """Load the site's template, make every path absolute and point the data folders at raw_dir."""
    template = Path(site['template']).resolve()
    with open(template) as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ProcessingError(f"Template is empty or not valid YAML: {template}")

    config.update(site.get('overrides') or {})

    for key in PATH_KEYS:
        if key not in config or key in DATA_KEYS:
            continue
        value = config[key]
        if key == 'species_paths':
            for species in value.values():
                species['path'] = make_absolute(species['path'], template.parent, code_dir)
        elif isinstance(value, list):
            config[key] = [make_absolute(v, template.parent, code_dir) for v in value]
        else:
            config[key] = make_absolute(value, template.parent, code_dir)

    for key in DATA_KEYS:
        config[key] = str(raw_dir)
    return config


def find_missing_paths(config):
    """List the path settings in a run config that are not set or don't exist."""
    missing = []
    for key in PATH_KEYS:
        if key in DATA_KEYS:
            continue
        # cal_series_path is only used with cal_type_int 3
        if key == 'cal_series_path' and config.get('cal_type_int') != 3:
            continue
        if key not in config:
            missing.append(f"{key} (not set)")
            continue

        value = config[key]
        if key == 'species_paths':
            paths = [species['path'] for species in value.values()]
        elif isinstance(value, list):
            paths = value
        else:
            paths = [value]

        for path in paths:
            if not path or not os.path.exists(path):
                missing.append(f"{key}: {path}")
    return missing


def check_template(site, root, code_dir):
    """Check the site's template before any data is copied. Returns an error message or None."""
    try:
        config = build_run_config(site, root / 'work', code_dir)
    except (OSError, yaml.YAMLError, KeyError, AttributeError, ProcessingError) as e:
        return f"template cannot be read: {e}"
    missing = find_missing_paths(config)
    if missing:
        return "template paths not found: " + "; ".join(missing)
    return None


def check_disk(root, min_free_gb):
    """Returns an error message if the disk holding root has less than min_free_gb free."""
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / 1e9
    if free_gb < min_free_gb:
        return f"only {free_gb:.1f} GB free on the disk of {root} (minimum {min_free_gb} GB)"
    return None


def file_times(file_names, extensions):
    """The times in the names of the data files (names start with YYYY-MM-DDTHHMMSS)."""
    times = []
    for name in file_names:
        if Path(name).suffix.lower() not in extensions:
            continue
        match = re.match(r'^(\d{4}-\d{2}-\d{2}T\d{6})', name)
        if match:
            times.append(datetime.datetime.strptime(match.group(1), '%Y-%m-%dT%H%M%S'))
    return times


def data_minutes(times):
    """Minutes between the first and last data file."""
    if len(times) < 2:
        return 0.0
    return (max(times) - min(times)).total_seconds() / 60


def parse_utc_time(value):
    """A 'HH:MM' setting. YAML reads an unquoted 17:15 as the number of minutes (1035), so accept that too."""
    if isinstance(value, int):
        return datetime.time(value // 60, value % 60)
    return datetime.datetime.strptime(str(value), '%H:%M').time()


def day_is_finished(site, date, times):
    """
    Returns None if the day can be processed, otherwise the reason it has to wait.
    A day is finished when its newest file is older than quiet_minutes and, for today, the
    clock is past ready_after_utc (if the site sets it). File times are taken as UTC.
    """
    now = now_utc()
    quiet_minutes = site.get('quiet_minutes', 60)
    newest = max(times)
    if now - newest < datetime.timedelta(minutes=quiet_minutes):
        return f"still recording (newest file {newest:%H:%M:%S}, waiting for {quiet_minutes} quiet minutes)"

    ready_after = site.get('ready_after_utc')
    if ready_after is not None and date == now.date():
        ready_time = parse_utc_time(ready_after)
        if now.time() < ready_time:
            return f"waiting until {ready_time:%H:%M} UTC"
    return None


def run_pycam(args, code_dir, env, log_file, step, memory_max=None):
    """Run one PyCam step. With memory_max (e.g. '6800M') it runs under a memory cap if systemd-run exists."""
    if memory_max and shutil.which('systemd-run'):
        args = ['systemd-run', '--scope', '--quiet', '-p', f'MemoryMax={memory_max}'] + args
    log_file.write(f"\n===== {step}: {' '.join(args)}\n")
    log_file.flush()
    try:
        result = subprocess.run(args, cwd=code_dir, env=env, stdout=log_file, stderr=subprocess.STDOUT,
                                timeout=STEP_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise ProcessingError(f"{step} took longer than {STEP_TIMEOUT} s")
    if result.returncode != 0:
        raise ProcessingError(f"{step} exited with code {result.returncode} (see log)")


def peak_child_memory_gb():
    """
    Peak memory in GB of the biggest finished child process (in practice the PyCam doas or
    pyplis run), to see how close a day gets to memory_max. It covers every child of this run
    so far, so with several days in one run it is the peak over those days. None on Windows.
    """
    if resource is None:
        return None
    # ru_maxrss is in kilobytes on Linux
    return round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024 * 1024), 2)


def register_volcano(site, paths, env, log_file):
    """If the site file has a volcano (name, lat, lon, altitude), make sure pyplis knows it without going online."""
    volcano = site.get('volcano')
    if not volcano:
        return
    args = [paths['python'], '-c', REGISTER_VOLCANO, str(volcano['name']), str(volcano['lat']),
            str(volcano['lon']), str(volcano['altitude'])]
    run_pycam(args, paths['code'], env, log_file, 'register volcano')


def newest_folder(parent, prefix):
    folders = sorted(p for p in parent.glob(prefix + '*') if p.is_dir())
    if not folders:
        return None
    return folders[-1]


def combine_doas_results(doas_dir, combined_file):
    """Join all DOAS result CSVs into one file for pyplis. Returns the number of rows."""
    csv_files = sorted(doas_dir.glob('*.csv'))
    if not csv_files:
        raise ProcessingError(f"DOAS wrote no results in {doas_dir}")
    results = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    if results.empty:
        raise ProcessingError("DOAS results are empty")
    results.to_csv(combined_file, index=False)
    return len(results)


def count_rows(emission_file):
    with open(emission_file) as f:
        return sum(1 for line in f if re.match(r'^\d{4}-\d{2}-\d{2}', line))


def check_emission_files(processed_dir):
    """Every EmissionRates file must have data. Returns (number of files, rows on line_0)."""
    if not (processed_dir / 'line_0').is_dir():
        raise ProcessingError(f"pyplis wrote no line_0 folder in {processed_dir}")

    files = sorted(processed_dir.glob('line_*/*_EmissionRates_*.txt'))
    if not files:
        raise ProcessingError(f"pyplis wrote no emission rate files in {processed_dir}")

    empty = [f.name for f in files if count_rows(f) == 0]
    if empty:
        raise ProcessingError(f"empty emission rate files: {', '.join(empty)}")

    rows_line0 = max(count_rows(f) for f in (processed_dir / 'line_0').glob('*_EmissionRates_*.txt'))
    return len(files), rows_line0


def copy_day(site, source, date, paths):
    """
    Copy the whole day into work/<site>/<date>/raw. Files from an earlier, interrupted copy are
    kept, so the copy carries on where it stopped. Raises SourceError if the copy fails.
    Returns the raw folder.
    """
    raw_dir = paths['root'] / 'work' / site['name'] / str(date) / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    # DOAS output left in the raw folder by an earlier failed run
    for old in raw_dir.glob('Processed_*'):
        if old.is_dir():
            shutil.rmtree(old)
    source.fetch_day(date, raw_dir, site_extensions(site), site_hours(site))
    return raw_dir


def process_day(site, raw_dir, date, paths):
    """Run doas and pyplis on one copied day and check the output. Returns a dict of numbers for status.log."""
    work_dir = raw_dir.parent
    results_dir = paths['root'] / 'results' / site['name'] / str(date)
    log_path = paths['root'] / 'logs' / site['name'] / f"{date}.log"

    # Output of an earlier attempt at this day would be mixed up with the new one
    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    extensions = site_extensions(site)
    n_files = sum(1 for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if n_files == 0:
        raise ProcessingError("no files were copied")

    env = os.environ.copy()
    for key, value in (site.get('env') or {}).items():
        env[key] = str(value)
    memory_max = site.get('memory_max')

    script = str(paths['code'] / 'process_emission_rates.py')
    python = paths['python']

    with open(log_path, 'a') as log_file:
        log_file.write(f"\n##### {now_utc():%Y-%m-%d %H:%M:%S} {site['name']} {date}, {n_files} files\n")

        config_file = work_dir / 'run_config.yml'
        with open(config_file, 'w') as f:
            yaml.safe_dump(build_run_config(site, raw_dir, paths['code']), f, sort_keys=False)

        register_volcano(site, paths, env, log_file)
        run_pycam([python, script, 'doas', '--config_path', str(config_file)],
                  paths['code'], env, log_file, 'doas', memory_max)
        doas_dir = newest_folder(raw_dir, 'Processed_spec_')
        if doas_dir is None:
            raise ProcessingError("DOAS wrote no Processed_spec_ folder")
        doas_file = work_dir / 'doas_results.csv'
        doas_rows = combine_doas_results(doas_dir, doas_file)

        run_pycam([python, script, 'pyplis', '--config_path', str(config_file),
                   '--doas_results', str(doas_file), '--output_directory', str(results_dir)],
                  paths['code'], env, log_file, 'pyplis', memory_max)
        # 'Processed_2' matches Processed_<time> but not Processed_spec_<time>
        pyplis_dir = newest_folder(results_dir, 'Processed_2')
        if pyplis_dir is None:
            raise ProcessingError("pyplis wrote no Processed_ folder")
        n_emission_files, rows_line0 = check_emission_files(pyplis_dir)

        shutil.move(str(doas_dir), str(results_dir / doas_dir.name))
        shutil.copy2(config_file, results_dir / 'run_config.yml')

    shutil.rmtree(work_dir)
    result = {'files': n_files, 'doas_rows': doas_rows, 'emission_files': n_emission_files,
              'rows_line0': rows_line0}
    peak_gb = peak_child_memory_gb()
    if peak_gb is not None:
        result['peak_memory_gb'] = peak_gb
    return result


def site_extensions(site):
    return [ext.lower() for ext in site.get('extensions', ['.png', '.npy'])]


def site_hours(site):
    """The UTC hours to copy and process (e.g. ['11', '12']), or None for the whole day."""
    return hour_names(site.get('hours'))


def check_hours(site):
    """Returns an error message if the hours setting is not a list of whole hours 0 to 23."""
    hours = site.get('hours')
    if hours is None:
        return None
    if not isinstance(hours, list) or not hours:
        return f"hours must be a list of UTC hours, e.g. [11, 12], got {hours!r}"
    for hour in hours:
        if not isinstance(hour, int) or not 0 <= hour <= 23:
            return f"hours must be whole numbers from 0 to 23, got {hour!r}"
    return None


def dates_to_check(site, date_arg):
    if date_arg:
        return [datetime.date.fromisoformat(date_arg)]
    today = now_utc().date()
    days = site.get('lookback_days', 3)
    return [today - datetime.timedelta(days=n) for n in reversed(range(days))]


def marker_path(state_dir, date, ending):
    return state_dir / f"{date}{ending}"


def has_result_marker(state_dir, date):
    """True if the day has been dealt with (.done, .failed or .skipped)."""
    return any(marker_path(state_dir, date, ending).exists() for ending in ['.done', '.failed', '.skipped'])


def write_marker(state_dir, date, ending, info):
    state_dir.mkdir(parents=True, exist_ok=True)
    with open(marker_path(state_dir, date, ending), 'w') as f:
        json.dump(info, f, indent=2)


def write_status(root, text):
    with open(root / 'status.log', 'a') as f:
        f.write(f"{now_utc():%Y-%m-%d %H:%M:%S} {text}\n")


def run_site(site, paths, args):
    """Process the finished days of one site. Returns the dates that got new results."""
    name = site['name']
    root = paths['root']
    state_dir = root / 'state' / name
    min_minutes = site.get('min_minutes', 45)
    extensions = site_extensions(site)

    problem = check_disk(root, site.get('min_free_gb', 10))
    if problem is None:
        problem = check_hours(site)
    volcano = site.get('volcano')
    if problem is None and volcano is not None:
        if not isinstance(volcano, dict):
            volcano = {}
        missing = [key for key in ['name', 'lat', 'lon', 'altitude'] if key not in volcano]
        if missing:
            problem = f"volcano needs name, lat, lon and altitude (missing: {', '.join(missing)})"
    if problem is None and site.get('ready_after_utc') is not None:
        try:
            parse_utc_time(site['ready_after_utc'])
        except ValueError:
            problem = f"ready_after_utc must be HH:MM, got {site['ready_after_utc']!r}"
    if problem is None:
        problem = check_template(site, root, paths['code'])
    if problem is None:
        source = make_source(site['source'])
        problem = source.check()
    if problem:
        # Nothing copied and no markers written, so the days are picked up once this is fixed
        log(f"[{name}] skipped: {problem}")
        if not args.dry_run:
            write_status(root, f"{name} skipped: {problem}")
        return set()

    log(f"[{name}] template OK, data from {source.describe()}")
    updated_dates = set()

    for date in dates_to_check(site, args.date):
        if has_result_marker(state_dir, date):
            if args.dry_run:
                log(f"[{name}] {date} already handled (has a marker in {state_dir})")
            continue

        try:
            times = file_times(source.list_day_files(date, site_hours(site)), extensions)
        except SourceError as e:
            log(f"[{name}] cannot list {date}: {e}")
            continue

        if not times:
            # Not marked, so a day whose data turns up later is still processed
            log(f"[{name}] {date} no data")
            continue

        reason = day_is_finished(site, date, times)
        if reason:
            log(f"[{name}] {date} {reason}")
            continue

        minutes = data_minutes(times)
        if minutes < min_minutes:
            log(f"[{name}] {date} skip: {minutes:.1f} min of data (minimum {min_minutes})")
            if not args.dry_run:
                write_marker(state_dir, date, '.skipped', {'minutes': round(minutes, 1)})
                write_status(root, f"{name} {date} skipped, {minutes:.1f} min of data")
            continue

        span = f"{min(times):%H:%M}-{max(times):%H:%M}, {minutes:.0f} min of data, {len(times)} files"
        if args.dry_run:
            log(f"[{name}] {date} would be processed ({span})")
            continue

        log(f"[{name}] {date} copying ({span})")
        start = time.time()
        try:
            raw_dir = copy_day(site, source, date, paths)
        except SourceError as e:
            # No marker: the next run tries again and rsync carries on where it stopped
            log(f"[{name}] {date} copy failed, will retry next run: {e}")
            write_status(root, f"{name} {date} copy failed (will retry): {e}")
            continue
        copy_seconds = int(time.time() - start)

        log(f"[{name}] {date} processing (copy took {copy_seconds} s)")
        try:
            result = process_day(site, raw_dir, date, paths)
            error = None
        except ProcessingError as e:
            result, error = None, str(e)
        except Exception as e:
            # Unexpected error: record it and carry on with the next day
            result, error = None, f"{type(e).__name__}: {e}"
        seconds = int(time.time() - start)

        if error:
            # The raw copy is kept in work/ so the day can be re-run after the Pi has deleted it
            write_marker(state_dir, date, '.failed', {'error': error, 'seconds': seconds})
            write_status(root, f"{name} {date} FAILED after {seconds} s: {error}")
            log(f"[{name}] {date} FAILED: {error}")
        else:
            result = dict(result, copy_seconds=copy_seconds, seconds=seconds)
            write_marker(state_dir, date, '.done', result)
            # A re-processed day has to be published again
            marker_path(state_dir, date, '.published').unlink(missing_ok=True)
            numbers = ', '.join(f"{key} {value}" for key, value in result.items())
            write_status(root, f"{name} {date} ok in {seconds} s ({numbers})")
            log(f"[{name}] {date} ok in {seconds} s ({numbers})")
            updated_dates.add(date)

    return updated_dates


def dates_waiting_to_publish(site, dates, root):
    """Days that were processed but not yet published (e.g. because the last publish failed)."""
    if not site.get('publish_dir'):
        return set()
    state_dir = root / 'state' / site['name']
    return {date for date in dates
            if marker_path(state_dir, date, '.done').exists()
            and not marker_path(state_dir, date, '.published').exists()}


def update_web_data(site, date, root):
    """Write the dashboard JSON for one day from its pyplis output. Returns the file, or None."""
    state_dir = root / 'state' / site['name']
    # A failed day can leave partial output behind, so only use days marked done
    if not marker_path(state_dir, date, '.done').exists():
        return None
    pyplis_dir = newest_folder(root / 'results' / site['name'] / str(date), 'Processed_2')
    if pyplis_dir is None:
        return None

    day_data = build_day([pyplis_dir], date)
    if day_data is None:
        return None
    return write_day(root / 'web', site.get('web_prefix', site['name']), day_data)


def update_website(site, dates, root, dry_run):
    """Write the day files for these dates and, if the site has a publish_dir, copy them to the website."""
    name = site['name']
    publish_dir = site.get('publish_dir')
    state_dir = root / 'state' / name

    for date in sorted(dates):
        if dry_run:
            if publish_dir:
                log(f"[{name}] would update and publish web data for {date} to {publish_dir}")
            continue

        try:
            web_file = update_web_data(site, date, root)
        except Exception as e:
            write_status(root, f"{name} {date} building web data FAILED: {e}")
            log(f"[{name}] building web data for {date} failed: {e}")
            continue
        if web_file is None:
            log(f"[{name}] no processed data for {date}, nothing to publish")
            continue
        log(f"[{name}] web data updated: {web_file}")

        if not publish_dir:
            continue
        try:
            published = publish_day(web_file, Path(publish_dir), site.get('web_prefix', name), root / 'backup')
        except Exception as e:
            # No .published marker, so the next run tries again
            write_status(root, f"{name} {date} publishing FAILED (will retry): {e}")
            log(f"[{name}] publishing {date} failed, will retry next run: {e}")
            continue
        write_marker(state_dir, date, '.published', {'file': str(published)})
        write_status(root, f"{name} {date} published to {published}")
        log(f"[{name}] published: {published}")


def load_sites(root, only_site):
    sites = []
    for path in sorted((root / 'sites').glob('*.yml')):
        with open(path) as f:
            site = yaml.safe_load(f)
        # Templates live in sites/ too; site files are the ones with a 'name' and a 'source'
        if not isinstance(site, dict) or 'name' not in site or 'source' not in site:
            continue
        if not site.get('enabled', True):
            continue
        if only_site and site['name'] != only_site:
            continue
        sites.append(site)
    return sites


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Automated headless PyCam processing, one whole day at a time")
    parser.add_argument('--root', required=True, help="pipeline folder with sites/, results/, state/ etc.")
    parser.add_argument('--site', help="only process this site")
    parser.add_argument('--date', help="process this UTC date (YYYY-MM-DD) instead of the last lookback_days")
    parser.add_argument('--dry-run', action='store_true',
                        help="check templates and list what would be processed, without copying anything")
    parser.add_argument('--web-only', action='store_true',
                        help="don't process anything, just rebuild (and publish) the web data for the dates")
    parser.add_argument('--code-dir', default=str(Path(__file__).resolve().parent.parent),
                        help="PyCamPermanent folder with process_emission_rates.py")
    parser.add_argument('--python', default=sys.executable, help="python of the PyCam environment")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).resolve()
    paths = {'root': root, 'code': Path(args.code_dir).resolve(), 'python': args.python}

    lock_file = root / 'run.lock'
    if not take_lock(lock_file):
        log("Another run is still going, exiting")
        return
    try:
        sites = load_sites(root, args.site)
        if not sites:
            log(f"No site files in {root / 'sites'}")
        for site in sites:
            dates = dates_to_check(site, args.date)
            if args.web_only:
                update_website(site, dates, root, args.dry_run)
                continue
            updated_dates = run_site(site, paths, args)
            if args.dry_run and site.get('publish_dir'):
                log(f"[{site['name']}] publishing is on: new days will be copied to {site['publish_dir']}")
            update_website(site, updated_dates | dates_waiting_to_publish(site, dates, root), root, args.dry_run)
    finally:
        lock_file.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
