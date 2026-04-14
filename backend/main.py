from fastapi import FastAPI, UploadFile, Form, HTTPException, File
from fastapi.responses import HTMLResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from graph import app as langgraph_app
import os
import asyncio
import sys
import base64
import traceback

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

app = FastAPI(title="CRO Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── SHARED HELPER ────────────────────────────────────────────────
async def _run_graph(image_bytes: bytes, url: str) -> dict:
    """Run the LangGraph pipeline and return the raw result state."""
    initial_state = {
        "ad_image_bytes": image_bytes,
        "landing_page_url": url,
        "iterations": 0,
    }
    return await langgraph_app.ainvoke(initial_state)


# ── 1. DEMO UI — served at the web link root ─────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_demo_ui():
    """Serves the self-contained HTML frontend at the root URL."""
    html_path = os.path.join(os.path.dirname(__file__), "app.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        # Simple fallback UI
        return HTMLResponse(content="""
        <!DOCTYPE html>
        <html>
        <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>CRO Agent</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: system-ui; background: #f8f9fa; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 40px 20px; }
            .card { background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); padding: 40px; max-width: 550px; width: 100%; margin-bottom: 30px; }
            h2 { margin-bottom: 8px; color: #1a1a1a; font-size: 24px; }
            .subtitle { color: #666; font-size: 14px; margin-bottom: 28px; line-height: 1.5; }
            .section { margin-bottom: 24px; }
            label { display: block; margin-bottom: 6px; font-weight: 500; color: #333; font-size: 13px; }
            input { width: 100%; padding: 10px 12px; border: 1px solid #ddd; border-radius: 6px; font-size: 13px; font-family: inherit; }
            input:focus { outline: none; border-color: #2563eb; }
            button[type="submit"] { width: 100%; padding: 12px; background: #2563eb; color: white; border: none; border-radius: 6px; font-weight: 600; font-size: 14px; cursor: pointer; margin-top: 10px; transition: 0.2s; }
            button[type="submit"]:hover { background: #1d4ed8; }
            button:disabled { background: #93c5fd; cursor: not-allowed; }
            
            /* New styles for the image container */
            #result-container { max-width: 1000px; width: 100%; text-align: center; display: none; }
            #result-container h3 { margin-bottom: 15px; color: #333; }
            #result-container img { max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 4px 15px rgba(0,0,0,0.15); border: 1px solid #ddd; }
        </style>
        </head>
        <body>
        
        <div class="card">
            <h2>🎯 CRO Agent</h2>
            <p class="subtitle">Upload an ad creative and enter a landing page URL. The AI personalizes the page copy.</p>
            
            <form id="form" enctype="multipart/form-data">
                <div class="section">
                    <label>Ad Image (PNG/JPG)</label>
                    <input type="file" id="file" accept="image/png,image/jpeg" required>
                </div>

                <div class="section">
                    <label>Landing Page URL</label>
                    <input type="url" id="lpUrl" value="https://example.com" required>
                </div>

                <button type="submit">Generate Personalized Page</button>
            </form>
        </div>

        <div id="result-container">
            <h3>✨ AI Personalized Landing Page ✨</h3>
        </div>

        <script>
        document.getElementById('form').onsubmit = async function(e) {
            e.preventDefault();

            const lpUrl = document.getElementById('lpUrl').value.trim();
            if (!lpUrl) { alert('Enter landing page URL'); return; }

            const file = document.getElementById('file').files[0];
            if (!file) { alert('Select an image file'); return; }

            const imageBytes = await file.arrayBuffer();
            const formData = new FormData();
            formData.append('file', new Blob([imageBytes], { type: file.type }), file.name);
            formData.append('url', lpUrl);

            const btn = document.querySelector('button[type="submit"]');
            const resultContainer = document.getElementById('result-container');
            
            // UI Loading State
            btn.disabled = true;
            btn.textContent = '🕵️‍♂️ AI is rewriting the page... (~50 seconds)';
            resultContainer.style.display = 'none';

            try {
                const r = await fetch('/render-demo', { method: 'POST', body: formData });
                
                if (r.ok) {
                    const blob = await r.blob();
                    
                    // Remove old image if one exists
                    const oldImg = resultContainer.querySelector('img');
                    if (oldImg) oldImg.remove();

                    // Create and append the new image directly to the DOM
                    const img = new Image();
                    img.src = URL.createObjectURL(blob);
                    resultContainer.appendChild(img);
                    
                    // Reveal the container
                    resultContainer.style.display = 'block';
                    
                    // Scroll down so the user sees the result smoothly
                    setTimeout(() => {
                        resultContainer.scrollIntoView({ behavior: 'smooth' });
                    }, 100);
                    
                } else {
                    const text = await r.text();
                    alert('Error: ' + text.slice(0, 150));
                }
            } catch (err) {
                alert('Network error: ' + err.message);
            } finally {
                // Reset button state
                btn.disabled = false;
                btn.textContent = 'Generate Personalized Page';
            }
        };
        </script>
        </body>
        </html>
        """)

# ── 2. RENDER-DEMO — returns the AFTER screenshot as a PNG ───────
@app.post("/render-demo")
async def render_demo(file: UploadFile = File(...), url: str = Form(...)):
    """
    Simple demo endpoint: runs the full pipeline and streams back
    the personalized (AFTER) screenshot as a PNG image so browsers
    can display it directly.
    """
    if not os.environ.get("GROQ_API_KEY"):
        return HTMLResponse(content="<h3>Error: GROQ_API_KEY not set.</h3>",
                            status_code=500)
    try:
        image_bytes = await file.read()
        result = await _run_graph(image_bytes, url)

        after_png: bytes = result.get("after_screenshot", b"")
        if not after_png:
            return HTMLResponse(
                content="<h3>Error: no screenshot was produced.</h3>",
                status_code=500,
            )

        return Response(content=after_png, media_type="image/png")

    except Exception as e:
        print(traceback.format_exc(), flush=True)
        return HTMLResponse(
            content=f"<h3>Server Error</h3><p>{e}</p>", status_code=500
        )


# ── 3. JSON API — for the full HTML frontend (app.html) ──────────
@app.post("/api/personalize")
async def personalize_page_api(file: UploadFile, url: str = Form(...)):
    """
    Full API used by app.html.
    Returns ad_context, proposed_changes, and base64-encoded
    before/after screenshots so the frontend can render them.
    """
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY environment variable not set.",
        )

    try:
        image_bytes = await file.read()
        result = await _run_graph(image_bytes, url)

        before_b64 = base64.b64encode(
            result.get("before_screenshot", b"")
        ).decode()
        after_b64 = base64.b64encode(
            result.get("after_screenshot", b"")
        ).decode()

        return {
            "ad_context":        result.get("ad_context"),
            "proposed_changes":  result.get("proposed_changes"),
            "before_screenshot": before_b64,
            "after_screenshot":  after_b64,
        }

    except Exception as e:
        print(traceback.format_exc(), flush=True)
        raise HTTPException(
            status_code=500,
            detail=str(e) or "An error occurred — check server logs",
        )
