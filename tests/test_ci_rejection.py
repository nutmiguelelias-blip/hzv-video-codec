"""Regressions for the CI checks that previously swallowed their own failure."""

import unittest

from ci_assertions import assert_rejected


class RejectionAssertionTests(unittest.TestCase):
    def test_accepting_decoder_fails(self):
        for result in (None, False, {"crc_all_passed": True}):
            with self.subTest(result=result):
                with self.assertRaisesRegex(AssertionError, "was accepted"):
                    assert_rejected(lambda: result)

    def test_crc_rejection_passes(self):
        for message in ("CRC-32 invalido en chunk b'HZV3'",
                        "CRC-32 invalido en bloque HZAB frame=0 (0x12345678 != 0x87654321)"):
            with self.subTest(message=message):
                def decode():
                    raise ValueError(message)

                assert_rejected(decode)

    def test_unrelated_value_error_fails(self):
        for message in ("Unknown device", "Chunk HZV truncado en datos/CRC"):
            with self.subTest(message=message):
                def decode():
                    raise ValueError(message)

                with self.assertRaisesRegex(AssertionError, "Expected rejection"):
                    assert_rejected(decode)

    def test_unexpected_failures_propagate(self):
        for failure in (AssertionError("decoder bug"), RuntimeError("missing library"),
                        FileNotFoundError("input missing"), SystemExit(1)):
            with self.subTest(failure=failure):
                def decode():
                    raise failure

                with self.assertRaises(type(failure)) as caught:
                    assert_rejected(decode)
                self.assertIs(caught.exception, failure)


if __name__ == "__main__":
    unittest.main()
