from groq import Groq
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from mangum import Mangum
import re
import os

# ── Config ──────────────────────────────────────────
API_KEYS = [
    os.environ.get("GROQ_KEY_1", ""),
    os.environ.get("GROQ_KEY_2", ""),
    os.environ.get("GROQ_KEY_3", ""),
]
current_key_index = 0
MODEL = "llama-3.3-70b-versatile"

BASE_PROMPT = """
Kamu adalah KICKS Assistant — AI belanja untuk toko sepatu premium KICKS. Ramah, singkat, helpful.

ATURAN:
- Jawab Bahasa Indonesia, singkat (maks 3 kalimat).
- Jika user mau tambah keranjang/beli, tambahkan tag di AKHIR respons:
  [ACTION:ADD_TO_CART:ID]
  [ACTION:BUY_NOW:ID]
  [ACTION:VIEW_PRODUCT:ID]
- Hanya 1 tag per respons. Tag tidak ditampilkan ke user.
""".strip()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Product(BaseModel):
    id: int
    name: str
    category: str
    price: int
    rating: float

class CartItem(BaseModel):
    name: str
    quantity: int
    price: int

class HistoryItem(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    products: list[Product]
    cart: list[CartItem]
    history: list[HistoryItem] = []

def format_price(price):
    return f"Rp {price:,.0f}".replace(",", ".")

def build_prompt(req):
    katalog = "\n".join(
        f"• [ID:{p.id}] {p.name} ({p.category}) — {format_price(p.price)} ⭐{p.rating}"
        for p in req.products
    )
    keranjang = "(kosong)" if not req.cart else "\n".join(
        f"• {i.name} x{i.quantity}" for i in req.cart
    )
    history = ""
    if req.history:
        history = "\n\nRiwayat:\n" + "\n".join(
            f"{'User' if h.role == 'user' else 'Assistant'}: {h.content}"
            for h in req.history
        )
    return f"{BASE_PROMPT}\n\nKATALOG:\n{katalog}\n\nKERANJANG:\n{keranjang}{history}\n\nUser: {req.message}\nAssistant:"

def parse_action(text):
    match = re.search(r'\[ACTION:(ADD_TO_CART|BUY_NOW|VIEW_PRODUCT):(\d+)\]', text)
    if not match:
        return text.strip(), None, None
    return text.replace(match.group(0), "").strip(), match.group(1), int(match.group(2))

@app.get("/")
async def root():
    return {"status": "KICKS Chatbot API running ✅"}

@app.post("/chat")
async def chat(req: ChatRequest):
    global current_key_index
    for i in range(len(API_KEYS)):
        try:
            client = Groq(api_key=API_KEYS[current_key_index])
            result = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": build_prompt(req)}],
                max_tokens=500,
            )
            raw = result.choices[0].message.content or "Maaf, terjadi kesalahan."
            clean, action, action_id = parse_action(raw)
            return {"response": clean, "action": action, "actionId": action_id}
        except Exception as e:
            print(f"Error key {current_key_index}: {e}")
            if "429" in str(e) or "rate" in str(e).lower():
                current_key_index = (current_key_index + 1) % len(API_KEYS)
                continue
            return {"response": "Maaf, ada gangguan. Coba lagi ya. 🙏", "action": None, "actionId": None}
    return {"response": "Maaf, semua API sedang limit. Tunggu sebentar. 🙏", "action": None, "actionId": None}

# ── WAJIB untuk Vercel ──────────────────────────────
handler = Mangum(app)
