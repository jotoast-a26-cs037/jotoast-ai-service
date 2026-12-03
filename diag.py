from google import genai
from app import config

client = genai.Client(api_key=config.GEMINI_API_KEY)
model = config.GEMINI_MODEL
print("MODEL:", model)

# Tes 1: endpoint biasa (generate_content), teks saja
try:
    r = client.models.generate_content(model=model, contents="Balas satu kata: halo")
    print("1 generate_content OK:", r.text)
except Exception as e:
    print("1 generate_content GAGAL:", type(e).__name__, str(e)[:200])

# Tes 2: endpoint interactions yang dipakai analyzer.py, teks saja
try:
    r = client.interactions.create(model=model, input="Balas satu kata: halo")
    print("2 interactions OK:", r.output_text)
except Exception as e:
    print("2 interactions GAGAL:", type(e).__name__, str(e)[:200])