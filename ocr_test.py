import easyocr

reader = easyocr.Reader(['en'])

result = reader.readtext("plate.jpg")

print(result)