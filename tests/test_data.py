import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data import parse_line, validate

class ParserTests(unittest.TestCase):
    def test_short_payload(self):
        self.assertEqual(parse_line('1.0,0316,2,aa,ff,T'), (1.0, 0x316, 2, [170,255], 1))
    def test_rejects_bad_input(self):
        for text in ['nan,1,0,R', '1,1,1,R', '1,1,1,100,R', '1,1,0,X', '1,1,9,R']:
            with self.subTest(text=text), self.assertRaises(ValueError): parse_line(text)
    def test_validation_reports_order(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.csv'; p.write_text('2,1,0,R\n1,1,0,T\n')
            counts,times=validate(p)
            self.assertEqual(counts['out_of_order_timestamp'],1)
            self.assertEqual(counts['attack'],1)
            self.assertEqual(times['first_attack'],1)

if __name__ == '__main__': unittest.main()
