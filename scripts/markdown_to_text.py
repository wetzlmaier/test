import markdown
from bs4 import BeautifulSoup

# Read markdown file
with open("Documentation.md", "r", encoding="utf-8") as f:
    md_content = f.read()

# Convert markdown to HTML
html = markdown.markdown(md_content)

# Strip HTML to plain text
text = BeautifulSoup(html, "html.parser").get_text()

# Save plain text
with open("output.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("Converted to plain text.")
