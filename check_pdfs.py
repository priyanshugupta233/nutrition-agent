from pathlib import Path
from pypdf import PdfReader

print("Running from:", Path.cwd())
folder = Path("recipes")
print("Recipes folder exists:", folder.exists())

print("\nEverything inside recipes/:")
for f in folder.iterdir():
    print("  -", f.name)

print("\nPDF check:")
for pdf in folder.glob("*.pdf"):
    reader = PdfReader(pdf)
    text = "".join((p.extract_text() or "") for p in reader.pages)
    print(f"  {pdf.name}: {len(reader.pages)} pages, {len(text)} text characters")