import nbformat
from nbclient import NotebookClient

with open("Phase4_NLP_Diagnostic_v2.ipynb", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

client = NotebookClient(nb, timeout=600, kernel_name="python3")
client.execute()

with open("Phase4_NLP_Diagnostic_v2.ipynb", "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("Execution complete.")
