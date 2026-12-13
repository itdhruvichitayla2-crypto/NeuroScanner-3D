import base64, io, os, sqlite3, datetime
import numpy as np, requests, torch
from flask import Flask, render_template, request, send_file, jsonify
from PIL import Image
from train import CLASSES, DEVICE, eval_tf, make_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
model = make_model()
model.load_state_dict(torch.load("model.pth", map_location=DEVICE, weights_only=True))
model.eval()

def db():
    c = sqlite3.connect("history.db")
    c.execute("create table if not exists scans(id integer primary key, time text, result text, conf real, image blob)")
    return c

def analyse(img):
    """Prediction, probabilities and a heatmap (class activation map)."""
    x = eval_tf(img)[None].to(DEVICE)
    with torch.no_grad():
        f = torch.nn.Sequential(*list(model.children())[:-2])(x)
        probs = model.fc(f.mean((2, 3))).softmax(1)[0]
        i = int(probs.argmax())
        cam = (model.fc.weight[i][:, None, None] * f[0]).sum(0).relu()
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    grey = np.array(img.convert("L").resize((448, 448)), dtype=float)
    heat = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((448, 448), Image.BILINEAR)) / 255
    rgb = np.stack([grey] * 3, -1)
    rgb[..., 0] += heat * (255 - grey) * 0.7
    rgb[..., 1:] *= (1 - 0.5 * heat)[..., None]
    pic = np.concatenate([np.stack([grey] * 3, -1), rgb], 1).astype(np.uint8)
    return CLASSES[i], {c: float(p) for c, p in zip(CLASSES, probs)}, Image.fromarray(pic)

@app.route("/", methods=["GET", "POST"])
def home():
    r = None
    error = ""
    if request.method == "POST":
        try:
            label, probs, pic = analyse(Image.open(request.files["image"].stream))
            buf = io.BytesIO(); pic.save(buf, "PNG")
            with db() as c:
                sid = c.execute("insert into scans(time,result,conf,image) values(?,?,?,?)",
                    (datetime.datetime.now().strftime("%d %b %Y %H:%M"), label, probs[label], buf.getvalue())).lastrowid
            r = dict(id=sid, label=label, probs=probs, image=base64.b64encode(buf.getvalue()).decode())
        except Exception as e:
            app.logger.exception("failed"); error = f"Could not read this image: {e}"
    with db() as c:
        history = c.execute("select id,time,result,conf from scans order by id desc limit 10").fetchall()
    return render_template("index.html", r=r, error=error, history=history)

@app.route("/report/<int:sid>")
def report(sid):
    from PIL import ImageDraw, ImageFont
    with db() as c:
        row = c.execute("select time,result,conf,image from scans where id=?", (sid,)).fetchone()
    if not row: return "Not found", 404
    page = Image.new("RGB", (1000, 900), "white"); d = ImageDraw.Draw(page)
    lines = ["NeuroScan AI - research report", f"Scan #{sid}   {row[0]}",
             f"Model output: {row[1]}   (model score {row[2]:.0%})",
             "Left: MRI. Right: area that influenced the model (not a tumor outline).",
             "Not a diagnosis. Please show the original scan to a radiologist."]
    for n, text in enumerate(lines):
        d.text((50, 40 + n * 45), text, fill="black", font=ImageFont.load_default(size=24))
    page.paste(Image.open(io.BytesIO(row[3])), (52, 300))
    out = io.BytesIO(); page.save(out, "PDF"); out.seek(0)
    return send_file(out, as_attachment=True, download_name=f"report_{sid}.pdf")

@app.route("/chat", methods=["POST"])
def chat():
    key = os.getenv("GEMINI_API_KEY")
    if not key: return jsonify(reply="Chat is off. Set GEMINI_API_KEY first.")
    name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    rules = ("You explain brain MRI terms in simple words. You never diagnose, predict outcomes, "
             "or suggest medicines, surgery or doses. Send those questions to a doctor.\nQuestion: ")
    try:
        res = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent",
            headers={"x-goog-api-key": key}, timeout=30,
            json={"contents": [{"parts": [{"text": rules + str(request.json.get("q", ""))[:500]}]}]})
        res.raise_for_status()
        return jsonify(reply=res.json()["candidates"][0]["content"]["parts"][0]["text"])
    except Exception:
        app.logger.exception("chat failed")
        return jsonify(reply="The chat service did not answer. Try again in a minute.")

if __name__ == "__main__":
    app.run(debug=False)
