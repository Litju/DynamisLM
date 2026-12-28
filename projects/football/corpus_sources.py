"""Read-only scientific anchors for the RES-1085 development corpus."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.harness.ledger import sha256
from projects.science import fact_corpus

WHITE = "white-cmj-acc-grf"
GYM = "gymaware-landmine-vision"
PINS = {
    WHITE: (
        "cmj_dataset_both.npz",
        "64769992b07f8eff9771431dbf6070cd673ae50dc95dfddd0c07fdb2f26aa53c",
        "10.5281/zenodo.19136480",
    ),
    GYM: (
        "LP_data.zip",
        "0133a720a7281e0a5ce274d3a4b68321094fbe09c09bc6efaeef2485b61704ae",
        "10.5281/zenodo.18598087",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measured(root: Path) -> dict[str, Any]:
    np = import_module("numpy")
    rights = root.parents[1] / "Projects/DynamisETL/sources/rights_evidence.json"
    commitment = "cd9315a30399ba835c5084f8e5fa8768aae8892b56ded97b4598adaeb4b3165c"
    if digest(rights) != commitment:
        raise ValueError("ETL licence evidence changed")
    evidence = {x["dataset_id"]: x for x in json.loads(rights.read_bytes())["evidence"]}
    results = {}
    for source, (name, expected, doi) in PINS.items():
        if (
            evidence[source]["license_identifier_observed"] != "cc-by-4.0"
            or evidence[source]["doi"] != doi
        ):
            raise ValueError("unauthorized deposit")
        path = root / "bronze" / source / "v1" / name
        manifest = root / "bronze/_manifests" / source / "v1.json"
        (item,) = [x for x in json.loads(manifest.read_bytes())["files"] if x["key"] == name]
        if item["local_sha256"] != expected or digest(path) != expected:
            raise ValueError("ETL deposit mismatch")
        series = {}
        if source == WHITE:
            with np.load(path, allow_pickle=False) as z:
                heights, labels = z["jump_height"], z["condition_labels"]
                if len(heights) != 663 or len(set(z["subject_ids"])) != 67:
                    raise ValueError("unexpected White cohort")
                for label in sorted(set(labels)):
                    series[str(label)] = heights[labels == label].astype(float).tolist()
            metric = "source jump height (m), by distributed condition code"
        else:
            speeds = []
            with zipfile.ZipFile(path) as archive:
                for member in sorted(archive.namelist()):
                    if re.fullmatch(r"LP_data/GymAware_rawdata/[^/]+\.csv", member):
                        with archive.open(member) as raw:
                            raw.readline()
                            text = io.TextIOWrapper(raw, encoding="ascii")

                            next(text)
                            for row in csv.DictReader(text):
                                if row["Row Type"] == "Rep":
                                    speeds.append(float(row["Conc Peak Velocity (m/s)"]))
            if len(speeds) != 653:
                raise ValueError(f"unexpected GymAware supply {len(speeds)}")
            series["landmine"] = speeds
            metric = "provider concentric peak velocity (m/s), pooled landmine reps"
        stats = {}
        for key, values in series.items():
            if not all(math.isfinite(x) for x in values):
                raise ValueError("non-finite source")
            stats[key] = dict(
                n=len(values), p05_p50_p95=np.percentile(values, [5, 50, 95]).tolist()
            )
        results[source] = dict(
            path=str(path),
            bytes=path.stat().st_size,
            sha256=expected,
            version="v1",
            doi=doi,
            license="CC BY 4.0",
            rights_digest=commitment,
            creator="Mark White" if source == WHITE else "Rui Zhao",
            manifest_sha256=digest(manifest),
            statistic=metric,
            groups=stats,
            scope="Descriptive trial summaries only. No subject linkage or football norms.",
        )
    return results


def papers(evidence: Path) -> dict[str, Any]:
    split = fact_corpus.load_split()
    sources = fact_corpus.load_sources(evidence)
    out = {}
    for pid, table, label in [
        ("PMC5969005", 1, "Jump Height (cm)"),
        ("PMC7824153", 2, "Jump Height (Imp-Mom) (cm)"),
        ("PMC7824153", 3, "Peak Vertical Force (N)"),
    ]:
        entry, raw = sources[pid]
        if (
            sha256(raw) != entry["xml_sha256"]
            or split["roles"][pid] != "train"
            or entry["license_uri"].replace("http:", "https:")
            != "https://creativecommons.org/licenses/by/4.0/"
        ):
            raise ValueError("ineligible paper")
        t = ET.fromstring(raw).findall(".//table-wrap")[table - 1]
        (cells,) = [
            row
            for tr in t.findall(".//tr")
            if (row := [" ".join("".join(c.itertext()).split()) for c in tr]) and row[0] == label
        ]
        out[f"{pid}-{table}"] = dict(
            source=pid,
            table=table,
            cells=cells,
            scope="14 male academy rugby league players (men columns), three force-platform jumps"
            if table == 1
            else (
                "112 collegiate sport and club athletes (25 men, 87 women), two maximal "
                "force-plate trials "
                "within session"
            ),
            **{k: entry[k] for k in ("title", "doi", "authors", "license_uri", "xml_sha256")},
        )
    return out


def mechanics(projects: Path, mass: float, height: float, duration: float) -> dict[str, float]:
    """A prescribed push from rest. Check sampled net impulse using the RES-812 integrator."""
    checks = {
        "BioSynGenBenchmark-res718/biosyngen/mechanics.py": (
            "c128b7907bc4c7fc9de29072384711a11b34c43539a127cf2943e126b052e665"
        ),
        (
            "DynamisNeuroTestsBench-res812-procedural/src/"
            "dynamisneurotestsbench/reference/procedural.py"
        ): ("883d317cd5bd46174dff971fe19b845660db661c9d6c11e2f0dce4d427baaf50"),
    }
    if any(digest(projects / path) != h for path, h in checks.items()):
        raise ValueError("external solver drift")
    sys.path[:0] = [
        str(projects / "BioSynGenBenchmark-res718"),
        str(projects / "DynamisNeuroTestsBench-res812-procedural/src"),
    ]
    try:
        bio = import_module("biosyngen.mechanics")
        reference = import_module("dynamisneurotestsbench.reference.procedural")
    finally:
        del sys.path[:2]
    np = import_module("numpy")
    g = 9.80665
    speed = math.sqrt(2 * g * height)
    force = mass * (g + speed / duration)
    phase = bio.Phase(duration, bio.PhaseMode.STANCE, force)
    trace = bio.simulate(bio.Scenario("synthetic-push", bio.MassProperties(mass), (phase,), 1.0))
    t = np.array([s.time_s for s in trace.samples])
    net = np.array([s.normal_force_n for s in trace.samples]) - mass * g
    impulse = float(reference._area(t, net))
    v = trace.samples[-1].body_com_velocity_m_s
    if not math.isclose(impulse, mass * v, rel_tol=1e-10) or not math.isclose(v, speed):
        raise ValueError("mechanics check failed")
    return dict(force=force, velocity=v, impulse=impulse)
