import pandas as pd

# df=pd.read_excel("QA-VC_3__transliterated_utf8(in).xlsx", engine="openpyxl")

with open("QA-VC_3__transliterated_utf8(in).xlsx", 'r', encoding='utf-8') as file:
            df = pd.read_excel(file)
print(df.head())