#!/usr/bin/env python3
"""Prepare the controlled O2 injection population used by Example 03."""

import argparse
import configparser
import csv
import json
import math
import shlex
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import ligolw
import ligolw.lsctables
import ligolw.utils
from gwsegs import segment, segmentlist, segmentlistdict
from lal.utils.cache import CacheEntry
from ligolw.utils.segments import LigolwSegments


IFOS = ("H1", "L1", "V1")
CHANNEL = "GWOSC-4KHZ_R1_STRAIN"
FRAME_TYPE = {ifo: f"{ifo}_GWOSC_O2_4KHZ_R1" for ifo in IFOS}
GWOSC_FLAGS = (
	"DATA",
	"CBC_CAT1",
	"NO_BURST_HW_INJ",
	"NO_CBC_HW_INJ",
	"NO_DETCHAR_HW_INJ",
	"NO_STOCH_HW_INJ",
)


def run(command, cwd=None):
	print("+", " ".join(shlex.quote(str(item)) for item in command), flush=True)
	subprocess.run([str(item) for item in command], cwd=cwd, check=True)


def require_executables(names):
	missing = [name for name in names if shutil.which(name) is None]
	if missing:
		raise RuntimeError("missing required executable(s): " + ", ".join(missing))


def fetch_text(url, attempts=4):
	request = urllib.request.Request(url, headers={"User-Agent": "sphradiometer-example-03"})
	for attempt in range(1, attempts + 1):
		try:
			with urllib.request.urlopen(request, timeout=120) as response:
				return response.read().decode("utf-8")
		except Exception:
			if attempt == attempts:
				raise
			time.sleep(2 ** attempt)


def gwosc_timeline(ifo, flag, start, end, output_dir):
	url = (
		"https://gwosc.org/timeline/segments/O2_16KHZ_R1/"
		f"{ifo}_{flag}/{start}/{end - start}"
	)
	text = fetch_text(url)
	(output_dir / f"{ifo}_{flag}.txt").write_text(text, encoding="utf-8")
	result = segmentlist()
	for line_number, line in enumerate(text.splitlines(), 1):
		fields = line.split()
		if not fields:
			continue
		if len(fields) < 2:
			raise RuntimeError(f"malformed GWOSC timeline {url} at line {line_number}")
		result.append(segment(int(fields[0]), int(fields[1])))
	return result.coalesce()


def download_science_segments(start, end, output_dir, minimum_length):
	output_dir.mkdir(parents=True, exist_ok=True)
	seglists = segmentlistdict()
	for ifo in IFOS:
		usable = None
		for flag in GWOSC_FLAGS:
			timeline = gwosc_timeline(ifo, flag, start, end, output_dir)
			usable = timeline if usable is None else usable & timeline
		seglists[ifo] = segmentlist(
			seg for seg in usable.coalesce() if abs(seg) >= minimum_length
		).coalesce()
		if not seglists[ifo]:
			raise RuntimeError(f"no usable public O2 science segments for {ifo}")
	return seglists


def write_segments_xml(seglists, path, start, end):
	document = ligolw.Document()
	document.appendChild(ligolw.LIGO_LW())
	process = document.register_process(
		"sphradiometer_example_03_prepare_inputs", {"start": start, "end": end}
	)
	with LigolwSegments(document, process) as xml_segments:
		xml_segments.insert_from_segmentlistdict(seglists, name="datasegments")
	process.set_end_time_now()
	ligolw.utils.write_filename(document, str(path))
	document.unlink()
	run(["ligolw_no_ilwdchar", path])


def contains_window(seglist, start, end):
	return any(start >= seg[0] and end <= seg[1] for seg in seglist)


def injection_time(row):
	return float(row.geocent_end_time) + float(row.geocent_end_time_ns) * 1e-9


def load_template(path):
	document = ligolw.utils.load_filename(str(path))
	try:
		rows = list(ligolw.lsctables.SnglInspiralTable.get_table(document))
		if len(rows) != 1:
			raise RuntimeError(f"{path} must contain exactly one template")
		row = rows[0]
		return {
			"mass1": float(row.mass1),
			"mass2": float(row.mass2),
			"spin1z": float(row.spin1z),
			"spin2z": float(row.spin2z),
		}
	finally:
		document.unlink()


def generate_population(work, bank_path, seglists, start, end, count, padding):
	template = load_template(bank_path)
	candidates = work / "candidate_injections.xml"
	output = work / "o2_bns_injections.xml"
	if candidates.exists():
		candidates.unlink()
	epsilon = 1e-7
	run([
		"lalapps_inspinj",
		"--m-distr", "componentMass",
		"--min-mass1", template["mass1"], "--max-mass1", template["mass1"] + epsilon,
		"--min-mass2", template["mass2"], "--max-mass2", template["mass2"] + epsilon,
		"--gps-start-time", start, "--gps-end-time", end,
		"--disable-spin", "--dchirp-distr", "uniform",
		"--min-distance", "20000", "--max-distance", "200000",
		"--waveform", "TaylorF2threePointFivePN", "--f-lower", "15",
		"--i-distr", "uniform", "--l-distr", "random", "--t-distr", "uniform",
		"--time-step", "120", "--time-interval", "1",
		"--taper-injection", "startend", "--seed", "16893", "--output", candidates,
	])
	run(["ligolw_no_ilwdchar", candidates])
	document = ligolw.utils.load_filename(str(candidates))
	table = ligolw.lsctables.SimInspiralTable.get_table(document)
	eligible = []
	for row in sorted(table, key=injection_time):
		center = injection_time(row)
		active = tuple(
			ifo for ifo in IFOS
			if contains_window(seglists[ifo], center - padding, center + padding)
		)
		if len(active) < 2:
			continue
		eligible.append((row, active))
	if len(eligible) < count:
		raise RuntimeError(f"only {len(eligible)} injections fit in at least two-detector O2 data")
	# Preserve the full O2 time span instead of taking the first N eligible
	# injections.  The endpoint formula gives a deterministic, evenly spaced
	# subset while retaining the randomized extrinsic parameters from inspinj.
	selected = [
		eligible[round(index * (len(eligible) - 1) / (count - 1))]
		for index in range(count)
	] if count > 1 else [eligible[len(eligible) // 2]]
	selected_ids = {id(row) for row, _ in selected}
	for row in list(table):
		if id(row) not in selected_ids:
			table.remove(row)
	for simulation_id, (row, _) in enumerate(selected):
		row.simulation_id = simulation_id
		row.mass1 = template["mass1"]
		row.mass2 = template["mass2"]
		row.spin1x = row.spin1y = row.spin2x = row.spin2y = 0.0
		row.spin1z = template["spin1z"]
		row.spin2z = template["spin2z"]
		total = row.mass1 + row.mass2
		row.eta = row.mass1 * row.mass2 / total ** 2
		row.mchirp = total * row.eta ** (3.0 / 5.0)
		row.waveform = "TaylorF2threePointFivePN"
	ligolw.utils.write_filename(document, str(output))
	document.unlink()
	run(["ligolw_no_ilwdchar", output])
	candidates.unlink()
	return output, selected


def choose_psd_windows(seglists, duration=2048, count=8):
	windows = {}
	for ifo, segments in seglists.items():
		candidates = []
		for science_segment in segments:
			window_start = math.ceil(float(science_segment[0]))
			window_end = math.floor(float(science_segment[1]))
			while window_start + duration <= window_end:
				candidates.append(segment(window_start, window_start + duration))
				window_start += duration
		if not candidates:
			raise RuntimeError(f"no {duration}-second PSD segment for {ifo}")
		selected_count = min(count, len(candidates))
		windows[ifo] = [
			candidates[round(index * (len(candidates) - 1) / (selected_count - 1))]
			for index in range(selected_count)
		] if selected_count > 1 else [candidates[0]]
	return windows


def frame_urls(ifo, start, end):
	query = urllib.parse.urlencode({
		"detector": ifo, "start": start, "stop": end,
		"sample-rate": 4, "pagesize": 1000, "format": "json",
	})
	payload = json.loads(fetch_text(f"https://gwosc.org/api/v2/strain-files?{query}"))
	if payload.get("next"):
		raise RuntimeError(f"more than 1000 GWOSC frames returned for {ifo}")
	return [item["gwf_url"] for item in payload["results"]]


def overlaps_any(candidate, required):
	return any(candidate[0] < item[1] and item[0] < candidate[1] for item in required)


def prepare_and_download_frames(work, selected, psd_windows, start, end):
	frames_dir = work / "frames"
	frames_dir.mkdir(exist_ok=True)
	required = {ifo: segmentlist(psd_windows[ifo]) for ifo in IFOS}
	for row, active in selected:
		center = injection_time(row)
		window = segment(math.floor(center - 70), math.ceil(center + 70))
		for ifo in active:
			required[ifo].append(window)
	for intervals in required.values():
		intervals.coalesce()
	all_entries = []
	downloads = []
	for ifo in IFOS:
		entries = []
		for url in frame_urls(ifo, start, end):
			filename = Path(urllib.parse.urlparse(url).path).name
			if FRAME_TYPE[ifo] not in filename:
				raise RuntimeError(f"unexpected GWOSC frame name: {filename}")
			local_path = frames_dir / filename
			entry = CacheEntry.from_T050017(f"file://localhost{local_path.resolve()}")
			if overlaps_any(entry.segment, required[ifo]):
				entries.append(entry)
				downloads.append((url, local_path))
		(work / f"{ifo}_frame.cache").write_text(
			"".join(f"{entry}\n" for entry in entries), encoding="utf-8"
		)
		all_entries.extend(entries)
	cache = work / "frame.cache"
	cache.write_text(
		"".join(f"{entry}\n" for entry in sorted(all_entries, key=lambda item: item.segment)),
		encoding="utf-8",
	)
	print(f"Downloading {len(downloads)} required public O2 frame files into {frames_dir}")
	for index, (url, local_path) in enumerate(downloads, 1):
		if local_path.is_file() and local_path.stat().st_size:
			continue
		partial = local_path.with_suffix(local_path.suffix + ".part")
		print(f"[{index}/{len(downloads)}] {local_path.name}", flush=True)
		run([
			"curl", "--location", "--fail", "--retry", "5", "--continue-at", "-",
			"--output", partial, url,
		])
		partial.replace(local_path)
	missing = [str(path) for _, path in downloads if not path.is_file() or not path.stat().st_size]
	if missing:
		raise RuntimeError("missing downloaded frames:\n" + "\n".join(missing))
	return cache


def prepare_dag_products(work, example_dir, psd_windows):
	psd_dir = work / "psd"
	bank_dir = work / "banks"
	split_dir = work / "split_banks"
	svd_dir = work / "svd"
	psd_dir.mkdir(exist_ok=True)
	bank_dir.mkdir(exist_ok=True)
	split_dir.mkdir(exist_ok=True)
	svd_dir.mkdir(exist_ok=True)
	banks = {}
	split_banks = {}
	split_caches = {}
	svds = {}
	for ifo in IFOS:
		source = example_dir / "inputs" / f"{ifo}-one-template-bank.xml.gz"
		bank = bank_dir / source.name
		shutil.copy2(source, bank)
		run(["ligolw_no_ilwdchar", bank])
		banks[ifo] = bank
		split_banks[ifo] = split_dir / f"{ifo}-0000_GSTLAL_SPLIT_BANK-0-0.xml.gz"
		split_caches[ifo] = split_dir / f"{ifo}.cache"
		svds[ifo] = svd_dir / f"{ifo}-0000_SVD.xml.gz"
	reference_psds = []
	for ifo in IFOS:
		for index, window in enumerate(psd_windows[ifo]):
			reference_psds.append({
				"ifo": ifo,
				"start": int(window[0]),
				"end": int(window[1]),
				"output": str(psd_dir / f"{ifo}-REFERENCE_PSD-{index:04d}.xml.gz"),
			})
	median_psd = psd_dir / "H1L1V1-MEDIAN_REFERENCE_PSD.xml.gz"
	preparation = work / "preparation.json"
	preparation.write_text(json.dumps({
		"reference_psds": reference_psds,
		"median_psd": str(median_psd),
		"banks": {ifo: str(path) for ifo, path in banks.items()},
		"split_banks": {ifo: str(path) for ifo, path in split_banks.items()},
		"split_caches": {ifo: str(path) for ifo, path in split_caches.items()},
		"svd_banks": {ifo: str(path) for ifo, path in svds.items()},
	}, indent=2) + "\n", encoding="utf-8")
	return preparation, median_psd, svds


def write_manifest(path, selected, svds):
	# gstlal_inspiral_calc_snr emits SNR at 4096 Hz.  An arbitrary injection
	# time has an arbitrary phase relative to that grid, and the right endpoint
	# is not itself an output sample.  Reserve two samples: one for the endpoint
	# and one for the grid phase; the last sample can otherwise be almost two
	# sample intervals before the nominal end.
	snr_sample_interval = 1.0 / 4096.0
	snr_right_guard = 2 * snr_sample_interval
	fieldnames = (
		"simulation_id", "coinc_event_id", "center_time", "gps_start_time",
		"gps_end_time", "snr_start", "snr_end", "bank_number", "row_number",
		"row_counts", "instruments", "channel_name", "svd_bank", "ra_deg",
		"dec_deg", "pre_trigger",
	)
	with path.open("w", newline="", encoding="utf-8") as stream:
		writer = csv.DictWriter(stream, fieldnames=fieldnames)
		writer.writeheader()
		for row, active in selected:
			center = injection_time(row)
			simulation_id = int(row.simulation_id)
			writer.writerow({
				"simulation_id": simulation_id,
				"coinc_event_id": simulation_id,
				"center_time": f"{center:.9f}",
				"gps_start_time": math.floor(center - 70),
				"gps_end_time": math.ceil(center + 70),
				"snr_start": f"{center - 1:.9f}",
				"snr_end": f"{center + 1 - snr_right_guard:.9f}",
				"bank_number": 0, "row_number": 0, "row_counts": 1,
				"instruments": "".join(active),
				"channel_name": ",".join(f"{ifo}={CHANNEL}" for ifo in active),
				"svd_bank": ",".join(f"{ifo}:{svds[ifo]}" for ifo in active),
				"ra_deg": math.degrees(float(row.longitude)) % 360.0,
				"dec_deg": math.degrees(float(row.latitude)),
				"pre_trigger": 0.12,
			})


def installed_prefix():
	executable = Path(shutil.which("sph_skymap_injection_pipe.py")).resolve()
	return executable.parent.parent


def configure_workflow(config_path, username, webdir, manifest, injections, frame_cache, segments_xml, preparation, reference_psd, svds):
	config = configparser.ConfigParser()
	if not config.read(config_path):
		raise RuntimeError(f"could not read {config_path}")
	prefix = installed_prefix()
	python_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
	python_site = prefix / "lib" / python_version / "dist-packages"
	config["condor"]["accounting_group_user"] = username
	config["condor"]["install_prefix"] = str(prefix)
	config["condor"]["python_site_packages"] = str(python_site)
	config["injections"]["manifest"] = str(manifest)
	config["injections"]["injection_xml"] = str(injections)
	config["data"]["frame_cache"] = str(frame_cache)
	config["data"]["segments_xml"] = str(segments_xml)
	config["data"]["reference_psd"] = str(reference_psd)
	config["data"]["channel_name"] = ",".join(f"{ifo}={CHANNEL}" for ifo in IFOS)
	config["data"]["svd_bank"] = ",".join(f"{ifo}:{svds[ifo]}" for ifo in IFOS)
	config["preparation"]["enabled"] = "true"
	config["preparation"]["manifest"] = str(preparation)
	config["summary"]["output_dir"] = str(webdir)
	with config_path.open("w", encoding="utf-8") as stream:
		config.write(stream)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--username", required=True)
	parser.add_argument("--webdir", type=Path, required=True)
	parser.add_argument("--example-dir", type=Path, required=True)
	parser.add_argument("--count", type=int, default=2500)
	parser.add_argument("--psd-count", type=int, default=8)
	parser.add_argument("config", type=Path)
	args = parser.parse_args()
	config_path = args.config.resolve()
	work = config_path.parent
	example_dir = args.example_dir.resolve()
	webdir = args.webdir.resolve()
	work.mkdir(parents=True, exist_ok=True)
	webdir.mkdir(parents=True, exist_ok=True)
	require_executables((
		"curl", "lalapps_inspinj", "ligolw_no_ilwdchar", "ligolw_add",
		"gstlal_reference_psd", "gstlal_median_of_psds", "gstlal_bank_splitter",
		"gstlal_svd_bank", "sph_skymap_injection_pipe.py",
	))
	start, end = 1186624818, 1187312718
	seglists = download_science_segments(start, end, work / "segments", 512)
	segments_xml = work / "segments.xml.gz"
	write_segments_xml(seglists, segments_xml, start, end)
	prototype_bank = example_dir / "inputs" / "H1-one-template-bank.xml.gz"
	injections, selected = generate_population(work, prototype_bank, seglists, start, end, args.count, 70)
	psd_windows = choose_psd_windows(seglists, count=args.psd_count)
	frame_cache = prepare_and_download_frames(work, selected, psd_windows, start, end)
	preparation, reference_psd, svds = prepare_dag_products(work, example_dir, psd_windows)
	manifest = work / "injection_manifest.csv"
	write_manifest(manifest, selected, svds)
	configure_workflow(
		config_path, args.username, webdir, manifest, injections, frame_cache,
		segments_xml, preparation, reference_psd, svds,
	)
	print(f"Prepared {len(selected)} controlled O2 injections")
	print(f"Configured explicit-manifest workflow: {config_path}")


if __name__ == "__main__":
	main()
