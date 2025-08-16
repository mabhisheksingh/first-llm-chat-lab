from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

input_path = "ozone_layer_content.txt"
output_path = "file.pdf"

with open(input_path, "r") as f:
    lines = f.readlines()

c = canvas.Canvas(output_path, pagesize=letter)
width, height = letter
text_object = c.beginText(40, height - 40)
text_object.setFont("Helvetica", 12)
for line in lines:
    for subline in line.rstrip().split("\n"):
        text_object.textLine(subline)
c.drawText(text_object)
c.save()
print(f"PDF created at {output_path}")
