"""
Where the raw data for a site comes from.

The Pi stores one folder per day with one sub-folder per hour (00 to 23). The pipeline
processes a whole day at once, so both sources below list and copy every hour of a day
into one flat folder (PyCam does not look inside sub-folders).

LocalSource reads a folder on this machine (archive data, testing). It accepts files in
hour sub-folders and files directly in the day folder.
SshSource reads the Pi over SSH and copies with rsync. It looks in every sub-folder of the
day folder (on the Pi these are only the hour folders) and not at files directly in it.
"""
import re
import shutil
import subprocess
from pathlib import Path


class SourceError(Exception):
    pass


def day_folder(day_path, date):
    """Fill in the {date}, {yyyy}, {mm} and {dd} placeholders of a site's day_path."""
    return day_path.format(date=date.isoformat(),
                           yyyy=date.strftime('%Y'),
                           mm=date.strftime('%m'),
                           dd=date.strftime('%d'))


def is_hour_name(name):
    return re.fullmatch(r'\d{2}', name) is not None


def hour_names(hours):
    """Turn a site's hours setting (e.g. [11, 12]) into folder names ['11', '12']. None means all hours."""
    if hours is None:
        return None
    return [f"{int(hour):02d}" for hour in hours]


def file_hour(name):
    """The hour in a data file name (YYYY-MM-DDTHHMMSS...), or None if the name has no time."""
    match = re.match(r'^\d{4}-\d{2}-\d{2}T(\d{2})', name)
    if match:
        return match.group(1)
    return None


class LocalSource:
    def __init__(self, settings):
        self.day_path = settings['day_path']

    def describe(self):
        return f"local folder {self.day_path}"

    def check(self):
        """Nothing to check for a local folder."""
        return None

    def _day_files(self, date, hours=None):
        """
        All files of one day: those directly in the day folder and those in hour sub-folders.
        With hours (e.g. ['11', '12']) only files from those hours, judged by the time in the file name.
        """
        folder = Path(day_folder(self.day_path, date))
        if not folder.is_dir():
            return []
        files = []
        for path in folder.iterdir():
            if path.is_file():
                files.append(path)
            elif path.is_dir() and is_hour_name(path.name):
                files.extend(p for p in path.iterdir() if p.is_file())
        if hours is not None:
            files = [p for p in files if file_hour(p.name) in hours]
        return files

    def list_day_files(self, date, hours=None):
        return sorted(p.name for p in self._day_files(date, hours))

    def fetch_day(self, date, dest, extensions, hours=None):
        for path in self._day_files(date, hours):
            if path.suffix.lower() not in extensions:
                continue
            target = dest / path.name
            # Skip files already copied by an earlier, interrupted run
            if target.exists() and target.stat().st_size == path.stat().st_size:
                continue
            shutil.copy2(path, target)


class SshSource:
    def __init__(self, settings):
        self.host = settings['host']
        self.day_path = settings['day_path']
        self.bwlimit = settings.get('bwlimit_kbps')
        self.timeout = settings.get('timeout_s', 4 * 60 * 60)

    def describe(self):
        return f"{self.host}:{self.day_path}"

    def _ssh(self, command):
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30', self.host, command]
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            raise SourceError(f"ssh to {self.host} timed out")

    def check(self):
        """Return an error message if we can't reach the host or it has no rsync."""
        result = self._ssh('command -v rsync')
        if result.returncode == 255:
            return f"cannot connect to {self.host}: {result.stderr.strip()}"
        if result.returncode != 0:
            return f"rsync is not installed on {self.host}"
        return None

    def list_day_files(self, date, hours=None):
        """
        Names of the files in the day's hour sub-folders (only the given hours, if set).
        A missing day folder gives an empty list.
        """
        folder = day_folder(self.day_path, date)
        if hours is None:
            command = (f"if [ -d '{folder}' ]; then "
                       f"find '{folder}' -mindepth 2 -maxdepth 2 -type f -printf '%f\\n'; fi")
        else:
            command = (f"for h in {' '.join(hours)}; do if [ -d '{folder}'/$h ]; then "
                       f"find '{folder}'/$h -maxdepth 1 -type f -printf '%f\\n'; fi; done")
        result = self._ssh(command)
        if result.returncode != 0:
            raise SourceError(f"listing {folder} failed: {result.stderr.strip()}")
        return sorted(line.strip() for line in result.stdout.splitlines() if line.strip())

    def fetch_day(self, date, dest, extensions, hours=None):
        """
        Copy the day's hour sub-folders (only the given hours, if set) into dest.
        rsync carries on where an earlier copy stopped.
        """
        folder = day_folder(self.day_path, date)
        if hours is None:
            # The */ is expanded on the Pi, so the files of all hour folders land in one folder here
            self._rsync(f"{self.host}:{folder}/*/", dest, extensions)
            return
        existing = set(self.list_hour_folders(date))
        for hour in hours:
            if hour in existing:
                self._rsync(f"{self.host}:{folder}/{hour}/", dest, extensions)

    def list_hour_folders(self, date):
        folder = day_folder(self.day_path, date)
        result = self._ssh(f"if [ -d '{folder}' ]; then ls -1 '{folder}'; fi")
        if result.returncode != 0:
            raise SourceError(f"listing {folder} failed: {result.stderr.strip()}")
        return [name.strip() for name in result.stdout.splitlines() if is_hour_name(name.strip())]

    def _rsync(self, remote, dest, extensions):
        cmd = ['rsync', '-a', '--partial', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=30']
        if self.bwlimit:
            cmd.append(f'--bwlimit={self.bwlimit}')
        for ext in sorted(extensions):
            cmd.append(f'--include=*{ext}')
        cmd += ['--exclude=*', remote, f'{dest}/']

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise SourceError(f"rsync timed out after {self.timeout} s")
        if result.returncode != 0:
            raise SourceError(f"rsync failed: {result.stderr.strip()}")


def make_source(settings):
    if settings['type'] == 'local':
        return LocalSource(settings)
    if settings['type'] == 'ssh':
        return SshSource(settings)
    raise ValueError(f"Unknown source type '{settings['type']}', use 'local' or 'ssh'")
