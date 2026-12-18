import os
import pinecone
from dotenv import load_dotenv
from google import genai
from pinecone import Pinecone

load_dotenv()

# 1. Test Pinecone
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
info = pc.indexes.describe(name=os.environ["PINECONE_INDEX"])
print("[OK] Pinecone SDK:", pinecone.__version__, "| Index:", info.name, "| Status:", info.status)
if getattr(info, "schema", None):
    print("[OK] Schema fields:", list(info.schema.fields.keys()))

# 2. Test Gemini
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
resp = client.models.generate_content(
    model=os.environ["GEMINI_MODEL"],
    contents="Reply with exactly: OK",
)
print("[OK] Gemini:", resp.text.strip())