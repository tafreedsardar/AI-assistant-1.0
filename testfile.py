import fitz

doc = fitz.open("FP3_ Final Project Complexity Analysis (1).pdf")
page = doc[2]
text = page.get_text()
print(text)