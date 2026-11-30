"""Focused reader/writer regression checks; run with python -m unittest -v."""
import json
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import openpmd_api as io

import laser_shim as shim
from conversion import reader, schema, writer


class ShimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def source(self, name="png-42-2026-09-25.h5", start=100., n=3, allocated=10, scan=False):
        path = self.root / name
        with h5py.File(path, "w") as f:
            f.attrs.update(N_requested=allocated, scalar_pvs=json.dumps(["PNG:RunNumber", "PNG:ShotNumber", "PNG:ModeTab:Index", "SPEX:Wavelength"]),
                           image_pvs=json.dumps(["CAM_PNG1:Pva1:Image"]), array_pvs=json.dumps(["Scope:Ch1:Trace", "Scope:Time"]),
                           script_name="acquire_actionlist.py" if scan else "acquire_Nlaser.py", WAIT_FOR_SLOW_SCOPES=.4)
            for key, values in {"epoch": np.arange(n)+start, "phoeniX:epoch": np.arange(n)+start-.5,
                                "PNG:RunNumber": np.full(n, 42.), "PNG:ShotNumber": np.arange(n)*2+10,
                                "PNG:ModeTab:Index": np.ones(n), "SPEX:Wavelength": np.arange(n)+500.}.items():
                ds = f.create_dataset(key, shape=(allocated,), dtype="f8")
                ds[:n] = values
                if key != "epoch":
                    ds.attrs["pvname"] = key
            f["SPEX:Wavelength"].attrs["units"] = "nm"
            ds = f.create_dataset("Scope:Ch1:Trace", shape=(allocated, 4), dtype="f8")
            ds[:n] = np.arange(n*4).reshape(n, 4)
            ds.attrs.update(pvname="Scope:Ch1:Trace", units="V")
            ds = f.create_dataset("Scope:Time", shape=(allocated, 4), dtype="f8")
            ds[:n] = np.tile(np.arange(4)*.25, (n, 1))
            ds.attrs.update(pvname="Scope:Time", units="ms")
            ds = f.create_dataset("timestamps/Scope:Ch1:Trace.timestamp", shape=(allocated,), dtype="f8")
            ds[:n] = np.arange(n)+start-.01
            group = f.create_group("CAM_PNG1:Pva1:Image")
            for row in (0, n-1):
                if f"image {row}" not in group:
                    group.create_dataset(f"image {row}", data=np.full((2, 3), row, dtype="u2")).attrs["timestamp"] = start+row-.1
            group.create_dataset("calibration_image_jpg", data=np.array([1, 2, 3], dtype="u1"))
            f.create_group("instruments").attrs.update({"CAM_PNG1:cam1:Manufacturer_RBV": "Example", "CAM_PNG1:cam1:Model_RBV": "camera"})
            if scan:
                f.attrs["actionlist_filename"] = "scan.txt"
                ds = f.create_dataset("actionlist/SPEX:Wavelength", shape=(allocated,), dtype="f8")
                ds[:n] = np.arange(n)+900.
                ds.attrs.update(pvname="SPEX:Wavelength", units="nm")
        return path

    def test_padding_and_real_event_rows(self):
        source = shim.read_source(self.source(), stream="laser")
        self.assertEqual(source.rows.tolist(), [0, 1, 2])
        self.assertEqual(source.times.tolist(), [100., 101., 102.])
        self.assertEqual(source.allocated_rows, 10)

    def test_script_author_and_experiment_people_are_separate(self):
        path = self.source()
        with h5py.File(path, "r+") as f:
            f.attrs.update({"Phoenix:PI": "Jackson Roth", "Phoenix:Operator": "Carmen"})
        source = shim.read_source(path, stream="laser")
        sections = shim.build_sections([source], checksums=False)
        self.assertEqual(shim.build_root_attributes({}, "now", {})["author"], "Chris Niemann")
        author = sections["provenance"]["author"]
        self.assertEqual(author["name"], "Jackson Roth")
        self.assertEqual(author["email"], "jeroth13@g.ucla.edu")
        self.assertEqual(author["affiliation"], "UCLA")
        self.assertEqual(author["orcid"], "")
        operator = sections["provenance"]["contributors"]["0000"]
        self.assertEqual(operator["name"], "Carmen Constantin")
        self.assertEqual(operator["role"], ["operator"])
        self.assertEqual(operator["email"], "constant@physics.ucla.edu")

    def test_external_people_do_not_inherit_ucla(self):
        path = self.source()
        with h5py.File(path, "r+") as f:
            f.attrs["Phoenix:PI"] = "Visiting PI"
        source = shim.read_source(path, stream="target")
        author = shim.build_sections([source], checksums=False)["provenance"]["author"]
        self.assertEqual((author["email"], author["affiliation"], author["orcid"]), ("", "", ""))
        configured = {"people": {"Visiting PI": {"affiliation": "External University", "email": "pi@example.org"}},
                      "contributors": {"guest": {"name": "Visiting scientist", "affiliation": "Another Institute"}}}
        people = shim.build_sections([source], configured, checksums=False)["provenance"]
        self.assertEqual(people["author"]["affiliation"], "External University")
        self.assertEqual(people["contributors"]["0000"]["affiliation"], "Another Institute")

    def test_recorded_contacts_override_directory_defaults(self):
        path = self.source()
        with h5py.File(path, "r+") as f:
            f.attrs.update({"Phoenix:PI": "Jackson Roth", "Phoenix:PIEmail": "recorded@example.org",
                            "Phoenix:PIAffiliation": "Recorded institution", "Phoenix:PIORCID": "provided-id"})
        author = shim.build_sections([shim.read_source(path, stream="laser")], checksums=False)["provenance"]["author"]
        self.assertEqual(author["email"], "recorded@example.org")
        self.assertEqual(author["affiliation"], "Recorded institution")
        self.assertEqual(author["orcid"], "provided-id")

    def test_hdf5_version_is_read_from_each_source_file(self):
        for latest, userblock in ((False, 0), (True, 512)):
            path = self.fixture_format_variant(latest, userblock)
            source = shim.read_source(path, stream="laser")
            with path.open("rb") as f:
                f.seek(userblock + 8)
                expected = f.read(1)[0]
            self.assertEqual(source.hdf5_superblock_version, expected)
            provenance = shim.build_sections([source], checksums=False)["provenance"]
            self.assertEqual(provenance["sourceFiles"]["0000"]["formatVersion"], f"superblock-{expected}")

    def fixture_format_variant(self, latest, userblock):
        source = self.source(name=f"png-42-2026-09-25-v{userblock}.h5")
        destination = self.root / f"png-42-2026-09-25-copy{userblock}.h5"
        with h5py.File(source, "r") as original, h5py.File(destination, "w", libver="latest" if latest else "earliest", userblock_size=userblock) as copy:
            copy.attrs.update(dict(original.attrs))
            for key in original:
                original.copy(key, copy)
        return destination

    def test_default_wait_is_milliseconds_and_source_software_is_optional(self):
        source = shim.read_source(self.source(), stream="laser")
        sections = shim.build_sections([source], checksums=False)
        self.assertEqual(sections["run"]["acquisitionSettings"]["waitForSlowScopesMs"], .4)
        seconds = shim.build_sections([source], {"waitForSlowScopesUnit": "s"}, checksums=False)
        self.assertEqual(seconds["run"]["acquisitionSettings"]["waitForSlowScopesMs"], 400.)
        self.assertNotIn("version", sections["provenance"]["sourceSoftware"])
        self.assertNotIn("name", sections["provenance"]["sourceSoftware"])
        self.assertEqual(sections["provenance"]["transformation"]["containerStatus"], "notUsed")
        self.assertEqual(sections["facility"]["contactEmail"], "cniemann@ucla.edu")
        self.assertTrue(sections["facility"]["description"])
        supplied = shim.build_sections([source], {"sourceSoftware": {"name": "upstream analysis", "version": "2.1"}}, checksums=False)
        self.assertEqual(supplied["provenance"]["sourceSoftware"]["name"], "upstream analysis")

    def test_metadata_survives_bp5_roundtrip_with_empty_orcid(self):
        source = self.source()
        with h5py.File(source, "r+") as f:
            f.attrs.update({"Phoenix:PI": "Jackson Roth", "Phoenix:Operator": "Carmen"})
            del f.attrs["N_requested"]
        output = self.root / "people.bp5"
        shim.convert_run([source], output, stream="laser", checksums=False)
        series = io.Series(str(output), io.Access_Type.read_linear)
        for iteration in series.read_iterations():
            self.assertEqual(series.get_attribute("author"), "Chris Niemann")
            self.assertEqual(series.get_attribute("provenance:author:name"), "Jackson Roth")
            self.assertEqual(series.get_attribute("provenance:author:orcid"), "")
            self.assertEqual(series.get_attribute("provenance:contributors:0000:role"), "operator")
            self.assertEqual(series.get_attribute("run:acquisitionSettings:waitForSlowScopesMs"), .4)
            self.assertEqual(series.get_attribute("run:requestedEventCount"), 10000)
            self.assertTrue(series.get_attribute("run:requestedEventCountAssumed"))
            self.assertEqual(series.get_attribute("run:recordedEventCount"), 3)
            self.assertEqual(len(series.get_attribute("provenance:transformation:codeChecksum")), 64)
            break
        series.close()

    def test_git_commit_only_identifies_clean_tracked_converter_code(self):
        project = self.root / "repository" / "nested" / "converter"
        (project / "conversion").mkdir(parents=True)
        for name in ("laser_shim.py", "convert_laser.py", "conversion/__init__.py"):
            (project / name).write_text("# test converter\n")

        def git(*args):
            subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True)

        git("init", "--quiet", str(project.parent))
        with patch.object(shim, "__file__", str(project / "laser_shim.py")):
            before = shim._conversion_metadata()
            self.assertEqual(before["softwareCommit"], "")
            self.assertEqual(before["softwareCommitStatus"], "untracked")
            git("add", ".")
            git("-c", "user.name=Shim tests", "-c", "user.email=shim@example.org", "commit", "--quiet", "-m", "Fixture")
            clean = shim._conversion_metadata()
            self.assertEqual(clean["softwareCommitStatus"], "clean")
            self.assertEqual(len(clean["softwareCommit"]), 40)
            (project / "laser_shim.py").write_text("# modified converter\n")
            modified = shim._conversion_metadata()
            self.assertEqual(modified["softwareCommit"], "")
            self.assertEqual(modified["softwareCommitStatus"], "modified")
            self.assertNotEqual(clean["codeChecksum"], modified["codeChecksum"])

    def test_public_api_uses_the_internal_modules(self):
        self.assertIs(shim.read_source, reader.read_source)
        self.assertIs(shim.build_sections, schema.build_sections)
        self.assertIs(shim.write_series, writer.write_series)
        self.assertEqual(shim.Source.__module__, "conversion.reader")

    def test_source_path_mapping_handles_a_renamed_run_dataset(self):
        path = self.source()
        with h5py.File(path, "r+") as f:
            f.move("PNG:RunNumber", "acquisitionRun")
        with patch.dict(reader.SOURCE_PATHS, {"runNumber": "/acquisitionRun"}):
            self.assertEqual(shim.read_source(path, stream="laser").run_number, 42)

    def test_root_attribute_mapping_handles_a_renamed_description(self):
        path = self.source()
        with h5py.File(path, "r+") as f:
            f.attrs["description_v2"] = "New acquisition description"
        with patch.dict(reader.ROOT_ATTRIBUTES, {"runDescription": "description_v2"}):
            sections = shim.build_sections([shim.read_source(path, stream="laser")], checksums=False)
            self.assertEqual(sections["run"]["description"], "New acquisition description")

    def test_backend_dependencies_do_not_leak_into_schema(self):
        import ast
        tree = ast.parse(Path(schema.__file__).read_text())
        imports = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        self.assertNotIn("h5py", imports)
        self.assertNotIn("openpmd_api", imports)

    def test_noncontiguous_event_rows(self):
        p = self.source()
        with h5py.File(p, "r+") as f:
            f["epoch"][1] = 0
        self.assertEqual(shim.read_source(p, stream="laser").rows.tolist(), [0, 2])

    def test_overflow_above_ten_thousand(self):
        a = self.source(n=10000, allocated=10000)
        b = self.source("png-42-2026-09-25_1.h5", start=10100., n=2, allocated=10000)
        sources = shim.read_run([b, a], stream="laser")
        self.assertEqual([len(s.rows) for s in sources], [10000, 2])
        self.assertEqual(sum(len(s.rows) for s in sources), 10002)

    def test_scan_does_not_replace_pv(self):
        source = shim.read_source(self.source(scan=True), stream="target")
        measured = next(r for r in source.records if r.pv == "SPEX:Wavelength")
        self.assertEqual(measured.path, "/SPEX:Wavelength")
        sections = shim.build_sections([source], checksums=False)
        self.assertEqual(sections["run"]["scan"]["variables"]["0000"]["actionValues"], [900., 901., 902.])
        with h5py.File(source.path) as f:
            data, _ = shim.build_record(measured, source, 0, f, {}, {})
            self.assertEqual(data.tolist(), [500.])

    def test_stream_separates_same_run(self):
        laser = self.source()
        target = self.source("target-42-2026-09-25.h5", scan=True)
        groups = shim.group_runs([laser, target])
        self.assertEqual(len(groups), 2)
        self.assertEqual({g[0].stream for g in groups}, {"laser", "targetDiagnostics"})

    def test_overlap_rejected(self):
        a = self.source()
        b = self.source("png-42-2026-09-25_1.h5", start=101.)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            shim.read_run([a, b], stream="laser")

    def test_different_runs_rejected(self):
        a = self.source()
        b = self.source("png-43-2026-09-25.h5", start=200.)
        with h5py.File(b, "r+") as f:
            f["PNG:RunNumber"][:3] = 43
        with self.assertRaisesRegex(ValueError, "share stream"):
            shim.read_run([a, b], stream="laser")

    def test_missing_requested_count_uses_labelled_fallback(self):
        p = self.source()
        with h5py.File(p, "r+") as f:
            del f.attrs["N_requested"]
        sections = shim.build_sections([shim.read_source(p, stream="laser")], checksums=False)
        self.assertEqual(sections["run"]["requestedEventCount"], 10000)
        self.assertTrue(sections["run"]["requestedEventCountAssumed"])
        self.assertEqual(sections["run"]["requestedEventCountSource"], "userConfirmedFallback")
        self.assertEqual(sections["run"]["recordedEventCount"], 3)
        configured = shim.build_sections([shim.read_source(p, stream="laser")], {"run": {"requestedEventCount": 37}}, checksums=False)
        self.assertEqual(configured["run"]["requestedEventCount"], 37)
        self.assertFalse(configured["run"]["requestedEventCountAssumed"])

    def test_recorded_requested_count_takes_precedence_over_fallback(self):
        source = shim.read_source(self.source(allocated=12), stream="laser")
        run = shim.build_sections([source], checksums=False)["run"]
        self.assertEqual(run["requestedEventCount"], 12)
        self.assertFalse(run["requestedEventCountAssumed"])
        self.assertEqual(run["requestedEventCountSource"], "sourceFiles:N_requested")

    def test_documented_beam_destination_mapping_and_unknown_values(self):
        path = self.source()
        labels = {0: "calorimeter", 1: "targetArea", 2: "LAPD"}
        for code, label in labels.items():
            with h5py.File(path, "r+") as f:
                if "PNG:TargetTab:Index" not in f:
                    f.create_dataset("PNG:TargetTab:Index", shape=(10,), dtype="f8")
                f["PNG:TargetTab:Index"][:3] = code
            run = shim.build_sections([shim.read_source(path, stream="target")], checksums=False)["run"]
            self.assertEqual((run["beamDestination"], run["beamDestinationLabel"]), (code, label))
        for values, status in (([0, 1, 2], "varies"), ([.5, .5, .5], "unrecognized"), ([1, np.nan, 1], "incomplete")):
            with h5py.File(path, "r+") as f:
                f["PNG:TargetTab:Index"][:3] = values
            run = shim.build_sections([shim.read_source(path, stream="target")], checksums=False)["run"]
            self.assertEqual(run["beamDestination"], "")
            self.assertEqual(run["beamDestinationStatus"], status)

    def test_target_setup_references_values_without_inventing_static_settings(self):
        path = self.source(scan=True)
        with h5py.File(path, "r+") as f:
            f.attrs["Phoenix:RunDescription"] = "Recorded experiment context"
            for pv, values, unit in (("Target:DeltaZ", [1.5, 1.5, 1.5], "mm"),
                                     ("Vacuum:DS:PressureMM", [.9, 1., 1.1], "Torr"),
                                     ("Vacuum:Gas:FlowRate2", [2., 3., 4.], "SCCM")):
                ds = f.create_dataset(pv, shape=(10,), dtype="f8")
                ds[:3] = values
                ds.attrs.update(pvname=pv, units=unit)
        run = shim.build_sections([shim.read_source(path, stream="target")], checksums=False)["run"]
        self.assertEqual(run["beamDestination"], "")
        settings = run["experimentSettings"]
        self.assertEqual(settings["description"], "Recorded experiment context")
        self.assertEqual(settings["target"]["positioning"]["coordinateSystem"], "")
        vacuum = settings["environment"]["vacuum"]
        self.assertEqual(vacuum["primaryGauge"], "")
        self.assertEqual(vacuum["recordReferences"][0]["sourcePV"], "Vacuum:DS:PressureMM")
        self.assertEqual(vacuum["recordReferences"][0]["sourceFiles"][0]["unit"], "Torr")
        self.assertEqual(settings["environment"]["gas"]["species"], "")
        self.assertEqual(run["scan"]["actionListFilePath"], "scan.txt")

    def test_uncertain_target_attributes_are_empty_in_bp5(self):
        path = self.source(scan=True)
        output = self.root / "unknown-target.bp5"
        shim.convert_run([path], output, stream="target", checksums=False)
        series = io.Series(str(output), io.Access_Type.read_linear)
        for iteration in series.read_iterations():
            self.assertEqual(series.get_attribute("run:beamDestination"), "")
            self.assertEqual(series.get_attribute("run:beamDestinationLabel"), "")
            self.assertEqual(series.get_attribute("run:experimentSettings:target:positioning:coordinateSystem"), "")
            self.assertEqual(series.get_attribute("run:experimentSettings:environment:gas:species"), "")
            self.assertEqual(series.get_attribute("provenance:validation:validatedAt"), "")
            break
        series.close()

    def test_directory_discovery_includes_loose_acquisitions_and_excludes_outputs(self):
        from convert_laser import discover_inputs
        loose = self.source()
        date = self.root / "2026-09-25"
        date.mkdir()
        nested = date / "png-43-2026-09-25.h5"
        nested.touch()
        derived = self.root / "bp_output_old"
        derived.mkdir()
        (derived / "derived.h5").touch()
        self.assertEqual(set(discover_inputs([str(self.root)])), {loose, nested})

    def test_fast_batch_planning_keeps_recorded_rows_and_overflow_grouping(self):
        a = self.source(n=3)
        b = self.source("png-42-2026-09-25_1.h5", start=200., n=2)
        planned = shim.group_runs([b, a], inspect_records=False)
        self.assertEqual(len(planned), 1)
        self.assertEqual([s.path for s in planned[0]], [a, b])
        self.assertEqual(sum(len(s.rows) for s in planned[0]), 5)
        self.assertTrue(all(not s.records for s in planned[0]))
        self.assertTrue(shim.read_source(a, stream="laser").records)

    def test_sparse_images_keep_source_indices(self):
        source = shim.read_source(self.source(), stream="laser")
        image = next(r for r in source.records if r.representation == "image")
        with h5py.File(source.path) as f:
            self.assertIsNone(shim.build_record(image, source, 1, f, {}, {}))
            data, attrs = shim.build_record(image, source, 2, f, {}, {})
            self.assertTrue(np.all(data == 2))
            self.assertEqual(attrs["sourcePath"], "/CAM_PNG1:Pva1:Image/image 2")

    def test_two_segment_bp5_roundtrip(self):
        a = self.source(scan=True)
        b = self.source("png-42-2026-09-25_1.h5", start=200., n=2, scan=True)
        out = self.root / "joined.bp5"
        result = shim.convert_run([b, a], out, stream="target", checksums=False)
        self.assertEqual(result["recordedEventCount"], 5)
        self.assertEqual(result["sourceFileCount"], 2)
        seen = []
        series = io.Series(str(out), io.Access_Type.read_linear)
        for iteration in series.read_iterations():
            seen.append((iteration.iteration_index, iteration.get_attribute("sourceFileIndex"), iteration.get_attribute("sourceEventIndex")))
            if iteration.iteration_index == 0:
                mesh = iteration.meshes["Scope_Ch1_Trace"]
                values = mesh["value"].load_chunk()
                series.flush()
                np.testing.assert_array_equal(values, [0, 1, 2, 3])
                self.assertAlmostEqual(mesh.grid_unit_SI, 1e-3)
                self.assertEqual(mesh.get_attribute("sourceTimestampSource"), "/timestamps/Scope:Ch1:Trace.timestamp")
            if iteration.iteration_index == 1:
                self.assertNotIn("CAM_PNG1_Pva1_Image", list(iteration.meshes))
        series.close()
        self.assertEqual(seen, [(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 1, 0), (4, 1, 1)])

    def test_integer_attributes_cross_255_without_changing_dtype(self):
        p = self.source(n=258, allocated=300)
        out = self.root / "integer-width.bp5"
        shim.convert_run([p], out, stream="laser", checksums=False)
        series = io.Series(str(out), io.Access_Type.read_linear)
        count = 0
        for it in series.read_iterations():
            self.assertEqual(it.get_attribute("eventIndex"), count)
            self.assertEqual(it.get_attribute("shotNumber"), count*2+10)
            count += 1
        series.close()
        self.assertEqual(count, 258)

    def test_existing_output_is_preserved(self):
        p = self.source()
        out = self.root / "existing.bp5"
        out.mkdir()
        (out / "keep.txt").write_text("preserve")
        with self.assertRaises(FileExistsError):
            shim.convert_run([p], out, stream="laser", checksums=False)
        self.assertEqual((out / "keep.txt").read_text(), "preserve")


if __name__ == "__main__":
    unittest.main(verbosity=2)
