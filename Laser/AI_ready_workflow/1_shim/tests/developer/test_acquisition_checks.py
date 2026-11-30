"""Check that acquisition validation detects actual data errors and schema gaps."""
import unittest

import h5py

import test_laser_shim as fixtures
from acquisition_checks import validate_file, compare_bp_sources
from laser_shim import convert_run


class AcquisitionCheckTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ShimTests()
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def test_intact_data_passes_but_missing_required_metadata_is_reported(self):
        source = self.fixture.source()
        output = self.fixture.root / "validation.bp5"
        convert_run([source], output, stream="laser", checksums=False)
        report = validate_file(source, output, "laser")
        self.assertEqual(report["dataIntegrityStatus"], "PASS", report["errors"])
        self.assertEqual(report["counts"]["iterations"], 3)
        self.assertEqual(report["sourceSummary"]["unusedRows"], 7)
        self.assertEqual(report["schemaStatus"], "INCOMPLETE")
        self.assertTrue(any(item["path"] == "provenance/author/email" and item["status"] == "EMPTY_ALLOWED" for item in report["schema"]))

    def test_bp_discovers_and_compares_overflow_sources(self):
        a=self.fixture.source(start=100., n=2)
        b=self.fixture.source(name='png-42-2026-09-25_1.h5',start=200.,n=2)
        out=self.fixture.root/'overflow.bp5'
        convert_run([a,b],out,stream='laser')
        report=compare_bp_sources(out)
        self.assertEqual(report['dataIntegrityStatus'],'PASS',report['errors'])
        self.assertEqual(len(report['sourceFiles']),2)
        self.assertEqual(report['counts']['iterations'],4)
        with h5py.File(b,'r+') as raw: raw['SPEX:Wavelength'][0]+=1
        self.assertEqual(compare_bp_sources(out)['dataIntegrityStatus'],'FAIL')

    def test_changed_values_are_detected(self):
        source = self.fixture.source()
        output = self.fixture.root / "changed.bp5"
        convert_run([source], output, stream="laser", checksums=False)
        with h5py.File(source, "r+") as raw:
            raw["SPEX:Wavelength"][1] += 123.
        report = validate_file(source, output, "laser")
        self.assertEqual(report["dataIntegrityStatus"], "FAIL")
        self.assertIn("numeric values", report["errorCounts"])

    def test_alignment_acquisition_is_a_valid_laser_input(self):
        source = self.fixture.source()
        with h5py.File(source, "r+") as raw:
            raw["PNG:ModeTab:Index"][:3] = 0
        output = self.fixture.root / "alignment.bp5"
        convert_run([source], output, stream="laser", checksums=False)
        report = validate_file(source, output, "laser")
        self.assertEqual(report["dataIntegrityStatus"], "PASS", report["errors"])
        self.assertFalse(report["firstIteration"]["fullSystemShot"])

    def test_target_scan_commands_are_checked_separately_from_readbacks(self):
        source = self.fixture.source(scan=True)
        output = self.fixture.root / "target-validation.bp5"
        convert_run([source], output, stream="targetDiagnostics", checksums=False)
        report = validate_file(source, output, "targetDiagnostics")
        self.assertEqual(report["dataIntegrityStatus"], "PASS", report["errors"])
        with h5py.File(source, "r+") as raw:
            raw["actionlist/SPEX:Wavelength"][1] += 50.
        report = validate_file(source, output, "targetDiagnostics")
        self.assertEqual(report["dataIntegrityStatus"], "FAIL")
        self.assertIn("scan command values", report["errorCounts"])


if __name__ == "__main__":
    unittest.main()
