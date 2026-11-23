"""Length of the Letter by the rules of the APS length guide (journals.aps.org/authors/length-guide).

Total = text + captions + displayed math (16 words per row) + figures, where a one-column figure counts
150 / aspect + 20 words and a two-column figure 300 / (0.5 aspect) + 40 words.  Title, authors, abstract,
acknowledgments, references and End Matter are not counted.  Limit for a Letter: 3750 words.
Also prints the length of the abstract in characters (limit 600).
Run:  make count   (or python3 tools/count_words.py)
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
src = open(os.path.join(ROOT, "letter.tex")).read()

abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S).group(1)
abstract = " ".join(abstract.split())
print(f"abstract: {len(abstract)} characters (limit 600)")

core = src[src.index(r"\maketitle") + len(r"\maketitle"):src.index(r"\begin{acknowledgments}")]

# displayed math: rows of each display
rows = 0
for body in re.findall(r"\\begin\{equation\}(.*?)\\end\{equation\}", core, re.S):
    rows += 1 + body.count(r"\\")                          # one row, plus one for every line break
print(f"displayed math: {rows} rows -> {16 * rows} words")

# figures: word equivalents from the page sizes of the PDF files
fig_words = 0.0
for name, two_col in (("scattering", False), ("nested", False), ("plane", False), ("levels", False)):
    out = subprocess.run(["pdfinfo", os.path.join(ROOT, "figs", name + ".pdf")], capture_output=True, text=True).stdout
    w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", out).groups())
    aspect = w / h
    words = 300.0 / (0.5 * aspect) + 40.0 if two_col else 150.0 / aspect + 20.0
    fig_words += words
    print(f"{name}: aspect {aspect:.2f} -> {words:.0f} words")

# text and captions: strip the displays and the commands, keep the words
text = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", core, flags=re.S)
captions = " ".join(re.findall(r"\\caption\{(.*?)\}\s*\\label", text, flags=re.S))
text = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", " ", text, flags=re.S)


def words(s):
    s = re.sub(r"%.*", " ", s)
    s = re.sub(r"\\cite\{[^}]*\}", " [1] ", s)
    s = re.sub(r"\\(eqref|ref|label)\{[^}]*\}", " 1 ", s)
    s = re.sub(r"\$[^$]*\$", " x ", s)                      # an inline formula counts as one word
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}~]", " ", s)
    return len([w for w in s.split() if re.search(r"[A-Za-z0-9]", w)])


n_text, n_cap = words(text), words(captions)
total = n_text + n_cap + 16 * rows + fig_words
print(f"text: {n_text} words, captions: {n_cap} words")
print(f"total: {total:.0f} words (limit 3750)")
sys.exit(0 if total <= 3750 and len(abstract) <= 600 else 1)
