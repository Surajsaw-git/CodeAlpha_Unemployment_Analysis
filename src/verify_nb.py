import json
with open("notebooks/unemployment_analysis.ipynb", encoding="utf-8") as f:
    nb = json.load(f)
executed = sum(1 for c in nb["cells"] if c["cell_type"]=="code" and c.get("outputs"))
total_code = sum(1 for c in nb["cells"] if c["cell_type"]=="code")
total_cells = len(nb["cells"])
print("Total cells:", total_cells)
print("Code cells:", total_code)
print("Executed cells with output:", executed)
