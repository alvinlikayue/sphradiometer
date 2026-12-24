"""Run with python3 test/test_snr_reader.py in the localization environment."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/bin/skymap_workflow'))
import sph_skymap_from_calc_snr as reader


class ReaderTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def dump(self, name, epoch, samples):
        return f"""<LIGO_LW Name="COMPLEX8TimeSeries">
            <Time Type="GPS" Name="epoch">{epoch}</Time>
            <Array Name="{name}:array" Type="real_8">
            <Dim Name="Time" Unit="s" Start="0" Scale="0.000244140625">3</Dim>
            <Dim Name="Time,Real,Imaginary">3</Dim>
            <Stream Delimiter=" ">{samples}</Stream>
            </Array></LIGO_LW>"""

    def read(self, *blocks):
        data = ('<LIGO_LW>' + ''.join(blocks) + '</LIGO_LW>').encode()
        (self.root / 'H1-SNR-1186644478-1.xml.gz').write_bytes(gzip.compress(data))
        return reader.read_calc_snr(str(self.root), 0, 1)['H1']

    def test_epoch_from_selected_array(self):
        samples = '0 1 2 0.000244140625 3 4 0.00048828125 5 6'
        block = self.dump('H1_0_1', 1186644477.75, samples)
        t, y = self.read(self.dump('H1_0_0', 1186644476, samples), block)
        np.testing.assert_array_equal(t, 1186644477.75 + np.arange(3) / 4096)
        np.testing.assert_array_equal(y, [1+2j, 3+4j, 5+6j])
        self.assertEqual(y.dtype, np.complex128)
        _, native = reader.read_calc_snr(str(self.root), 0, 1, native_precision=True)['H1']
        self.assertEqual(native.dtype, np.complex64)
        absolute = ' '.join(f'{x:.12f} 1 2' for x in t)
        np.testing.assert_array_equal(self.read(self.dump('H1_0_1', t[0], absolute))[0], t)
        with self.assertRaises(ValueError):
            self.read(block, block)
        with self.assertRaises(ValueError):
            self.read(block.replace('0.00048828125', '0.0005'))

    def test_rate(self):
        t = np.arange(4096) / 4096
        y = np.exp(-2j * np.pi * 1500 * t)
        data = {'H1': (t, y)}
        self.assertIs(reader.match_rate(data, 1/4096)['H1'][1], y)
        a, b = reader.match_rate(data, 1/2048)['H1']
        np.testing.assert_array_equal(a, t[::2])
        self.assertLess(np.max(np.abs(b[32:-32])), 0.01)
        for dt in (1/8192, 1/3000):
            with self.assertRaises(ValueError):
                reader.match_rate(data, dt)

    def test_metadata(self):
        path = self.root / 'cache.metadata'
        path.mkdir()
        target = str(self.root / 'cache')
        ifos = ['H1', 'L1']
        with self.assertRaises(ValueError):
            reader.kernel_spacing(target, ifos, 438)
        meta = dict(instruments=ifos+['V1'], delta_t=1/2048, precalc_len=438)
        (path / 'all.json').write_text(json.dumps(meta))
        self.assertEqual(reader.kernel_spacing(target, ifos, 438), 1/2048)
        (path / 'H1L1.json').write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            reader.kernel_spacing(target, ifos, 438)


if __name__ == '__main__':
    unittest.main()
