import unittest

from robovision.cameras.hikvision import _format_ipv4, _format_sdk_ret


class HikvisionDiagnosticsTest(unittest.TestCase):
    def test_format_ipv4_from_sdk_uint(self):
        self.assertEqual("169.254.50.170", _format_ipv4(0xA9FE32AA))

    def test_format_sdk_ret_includes_known_error_name(self):
        self.assertEqual("0x80000204 (MV_E_BUSY)", _format_sdk_ret(0x80000204))

    def test_format_sdk_ret_preserves_unknown_error_code(self):
        self.assertEqual("0x12345678", _format_sdk_ret(0x12345678))


if __name__ == "__main__":
    unittest.main()
