from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path


class StreamlitWidgetContractTests(unittest.TestCase):
    def test_number_input_formats_are_purely_numeric(self):
        """Streamlit number_input rejects literal prefixes and suffixes."""
        source = Path(__file__).parents[1].joinpath("app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        numeric_format = re.compile(r"^%[-+0 ]?\d*(?:\.\d+)?[defg]$")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "number_input":
                continue
            for keyword in node.keywords:
                if keyword.arg == "format" and isinstance(keyword.value, ast.Constant):
                    self.assertRegex(
                        keyword.value.value,
                        numeric_format,
                        msg=f"Invalid st.number_input format: {keyword.value.value}",
                    )

    def test_deprecated_container_width_is_not_used(self):
        source = Path(__file__).parents[1].joinpath("app.py").read_text(encoding="utf-8")
        self.assertNotIn("use_container_width", source)


if __name__ == "__main__":
    unittest.main()
