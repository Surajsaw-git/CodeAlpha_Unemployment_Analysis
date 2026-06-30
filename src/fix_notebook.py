"""Fix notebook's multi-line string titles."""
import json
import re

NB_PATH = "notebooks/unemployment_analysis.ipynb"

with open(NB_PATH, encoding="utf-8") as f:
    content = f.read()

nb = json.loads(content)

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    # Join source lines and look for problematic patterns
    if isinstance(cell["source"], list):
        src = "".join(cell["source"])
    else:
        src = cell["source"]

    # Fix multi-line title strings - replace newline within single-quoted strings
    fixed = src.replace(
        "ax.set_title('Mean Unemployment\nby COVID Period')",
        "ax.set_title('Mean Unemployment by COVID Period')"
    ).replace(
        "ax2.set_title('Distribution by COVID Period\n(Violin Plot)')",
        "ax2.set_title('Distribution by COVID Period (Violin Plot)')"
    )

    if fixed != src:
        print(f"Fixed cell {i}")
        cell["source"] = [fixed]

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Done - notebook fixed and saved.")
