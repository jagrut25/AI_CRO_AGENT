import os
import asyncio
import re
import logging
from urllib.parse import urljoin
from typing import TypedDict, Dict, List
from pydantic import BaseModel, Field, RootModel
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

# Configure logging for deployment
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- 1. Define the State and Data Models ---
class AgentState(TypedDict):
    ad_image_bytes: bytes
    landing_page_url: str
    ad_context: str
    extracted_elements: Dict[str, str]
    proposed_changes: Dict[str, str]
    before_screenshot: bytes
    after_screenshot: bytes
    validation_passed: bool
    iterations: int

class CROChanges(RootModel[Dict[str, str]]):
    """Flat XPath -> rewritten text mapping."""

class ValidationResult(BaseModel):
    is_valid: bool = Field(description="Strict boolean value `true` if valid, `false` otherwise. Do not use quotes representation.")
    reason: str = Field(description="Reason for the validation result.")

# --- 2. Define the Nodes ---
# --- Helper for Playwright on Windows ---
def fetch_html_sync(url: str):
    """Runs Playwright, extracts text with exact XPaths, and returns the DOM."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        try:
            page.goto(url, wait_until="networkidle", timeout=30000)
            page.wait_for_load_state("domcontentloaded")

            # Scroll to trigger lazy loading in dynamic pages.
            page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
            page.wait_for_timeout(2000)
            page.evaluate("window.scrollBy(0, -document.body.scrollHeight)")

            xpath_script = """
            () => {
                function getXPath(el) {
                    if (el.nodeType !== 1) return '';
                    if (el.hasAttribute('id')) return `//*[@id="${el.getAttribute('id')}"]`;
                    if (el === document.body) return '/html/body';

                    let ix = 1;
                    let siblings = el.parentNode.childNodes;
                    for (let i = 0; i < siblings.length; i++) {
                        let sibling = siblings[i];
                        if (sibling === el) {
                            return `${getXPath(el.parentNode)}/${el.tagName.toLowerCase()}[${ix}]`;
                        }
                        if (sibling.nodeType === 1 && sibling.tagName === el.tagName) {
                            ix++;
                        }
                    }
                    return '';
                }

                const data = {};
                const elements = document.querySelectorAll('h1, h2, h3, p');
                elements.forEach(el => {
                    const text = (el.innerText || '').trim();
                    if (text.length > 5 && el.offsetParent !== null) {
                        const xpath = getXPath(el);
                        data[xpath] = text;
                    }
                });
                return data;
            }
            """

            extracted_elements = page.evaluate(xpath_script)
            html = page.content()
        except Exception as e:
            logger.warning(f"Warning during page fetch: {e}")
            extracted_elements = {}
            html = ""
        finally:
            browser.close()

        return {"html": html, "elements": extracted_elements}

# --- Helper for Playwright on Windows ---
def render_html_sync(url: str, proposed_changes: Dict[str, str], original_elements: Dict[str, str] = None):
    """Uses Playwright to load the LIVE site natively, inject changes, and take a screenshot."""
    from playwright.sync_api import sync_playwright
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        # Set a standard desktop viewport
        page = browser.new_page(viewport={'width': 1280, 'height': 800})
        
        try:
            # 1. Navigate to the actual live URL
            page.goto(url, wait_until="networkidle", timeout=30000)
            
            # 2. Force lazy-loaded images to load by scrolling
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1500)  # Wait for images to trigger
            page.evaluate("window.scrollTo(0, 0)")
            
            # Wait for any new network requests (images) to finish downloading
            page.wait_for_load_state("networkidle")
            
            # 3. Inject the new text using TEXT-BASED matching (more reliable than XPath)
            if proposed_changes and original_elements:
                # Create a mapping of original text -> new text
                text_replacements = {}
                for xpath, new_text in proposed_changes.items():
                    original_text = original_elements.get(xpath, "")
                    if original_text:
                        text_replacements[original_text] = new_text
                
                # Execute a single JavaScript function to replace all text
                replacement_script = """
                (textReplacements) => {
                    let replaced = 0;
                    const walker = document.createTreeWalker(
                        document.body,
                        NodeFilter.SHOW_TEXT,
                        null,
                        false
                    );
                    
                    let node;
                    const nodesToModify = [];
                    
                    while (node = walker.nextNode()) {
                        const text = node.textContent.trim();
                        if (text && textReplacements[text]) {
                            nodesToModify.push({ node: node, newText: textReplacements[text] });
                        }
                    }
                    
                    nodesToModify.forEach(({ node, newText }) => {
                        const span = document.createElement('span');
                        span.style.backgroundColor = '#fef08a';
                        span.style.transition = 'background-color 0.3s';
                        span.textContent = newText;
                        node.parentNode.replaceChild(span, node);
                        replaced++;
                    });
                    
                    return { replaced, total: Object.keys(textReplacements).length };
                }
                """
                
                result = page.evaluate(replacement_script, text_replacements)
                logger.info(f"✅ Text replacements: {result['replaced']} / {result['total']} succeeded")
            
            # Give the DOM a split second to apply styles
            page.wait_for_timeout(1000)
            
            # 4. Take the full-page screenshot
            screenshot_bytes = page.screenshot(full_page=True)
            
        except Exception as e:
            logger.error(f"Error during final render: {e}", exc_info=True)
            # Fallback blank image to prevent crashes
            screenshot_bytes = b""
            
        finally:
            browser.close()
            
        return screenshot_bytes
async def ingest_and_extract(state: AgentState):
    """Extracts context from the ad image and scrapes the landing page."""
    logger.info("--- INGESTING AD AND SCRAPING URL ---")
    # 1. Analyze Ad Image using Groq Vision
    vision_llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0.1
    )
    import base64
    base64_image = base64.b64encode(state["ad_image_bytes"]).decode('utf-8')
    
    vision_msg = HumanMessage(
        content=[
            {"type": "text", "text": "You are an expert Media Buyer. Analyze this ad creative. Extract the primary value proposition, the target demographic, and the core offer/angle. Keep it concise."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ]
    )
    
    logger.info(f"--- FETCHING (AND RENDERING JS) FOR {state['landing_page_url']} ---")
    playwright_data = await asyncio.to_thread(fetch_html_sync, state["landing_page_url"])
    extracted_elements = playwright_data.get("elements", {})
    
    # Use ainvoke for async
    ad_context_response = await vision_llm.ainvoke([vision_msg])
    ad_context = ad_context_response.content
    
    # Keep XPath-based extraction produced by Playwright. Limit for token safety.
    extracted_elements = dict(list(extracted_elements.items())[:10])

    # Capture a screenshot of the original page (before any changes)
    before_screenshot_bytes = await asyncio.to_thread(
        render_html_sync,
        state["landing_page_url"],
        {},  # No changes for the before screenshot
        {}   # No original elements needed for before screenshot
    )

    return {
        "ad_context": ad_context,
        "extracted_elements": extracted_elements,
        "before_screenshot": before_screenshot_bytes,
        "iterations": 0
    }

def executor_agent(state: AgentState):
    """Rewrites the extracted HTML text based on the ad context."""
    logger.info("--- EXECUTING COPY CHANGES ---")
    logger.info(f"Ad Context: {state['ad_context']}")
    logger.info(f"Elements to rewrite: {list(state['extracted_elements'].keys())}")
    
    llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0.2)
    structured_llm = llm.with_structured_output(CROChanges)
    
    sys_prompt = f"""You are an elite Conversion Rate Optimization (CRO) copywriter. 
    Your goal is to align a landing page's copy with the incoming ad creative.
    
    Ad Context: {state['ad_context']}
    
    CRITICAL RULES:
    1. Rewrite the provided website elements to directly match and emphasize the Ad Context.
    2. Make SUBSTANTIAL changes - don't just return the original text.
    3. Maintain the approximate length of the original text.
    4. Keep the same dictionary keys (these keys are XPath element selectors). Only change the text values.
    5. If an element can be rewritten to highlight the ad's key message, DO IT.
    6. Return your result as a flat dictionary with XPath keys and rewritten text as values.
    
    Example output format:
    {{
        "/html/body/div[1]/h1": "New headline that matches ad",
        "/html/body/div[1]/p": "New body copy aligned with ad context"
    }}
    """
    
    msg = HumanMessage(content=f"Original Elements to rewrite:\n{state['extracted_elements']}\n\nRewrite these to match the ad context above.")
    result = structured_llm.invoke([SystemMessage(content=sys_prompt), msg])
    
    proposed_changes = result.root if hasattr(result, "root") else result
    
    logger.info(f"Proposed changes: {proposed_changes}")
    return {
        "proposed_changes": proposed_changes,
        "iterations": state["iterations"] + 1
    }

def verifier_agent(state: AgentState):
    """Verifies that the new copy doesn't hallucinate offers not in the ad."""
    logger.info("--- VERIFYING CHANGES ---")
    llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0)
    structured_llm = llm.with_structured_output(ValidationResult)
    
    sys_prompt = f"""You are a strict QA Compliance Officer.
    Ad Context: {state['ad_context']}
    
    Review the proposed changes for the landing page.
    Fail the validation if:
    1. The copy promises features, discounts, or offers NOT explicitly mentioned in the Ad Context.
    2. The copy uses a completely disjointed tone from the Ad Context.
    Otherwise, pass it.
    
    IMPORTANT: You must return the `is_valid` field as a strict JSON boolean (the primitive value true or false), perfectly matching the tool's schema. Do NOT return the string "true" or "false".
    """
    
    msg = HumanMessage(content=f"Proposed Changes: {state['proposed_changes']}")
    result = structured_llm.invoke([SystemMessage(content=sys_prompt), msg])
    
    return {"validation_passed": result.is_valid}

async def render_html(state: AgentState):
    logger.info("--- TAKING SCREENSHOT VIA PLAYWRIGHT ---")
    logger.info(f"Replacing {len(state['proposed_changes'])} text elements via text-matching...")
    
    screenshot_bytes = await asyncio.to_thread(
        render_html_sync, 
        state["landing_page_url"],
        state["proposed_changes"],
        state["extracted_elements"]  # Pass original elements for text-based matching
    )
    
    if not screenshot_bytes:
        logger.warning("⚠️  Warning: render_html_sync returned empty screenshot!")
    else:
        logger.info(f"✅ Screenshot captured: {len(screenshot_bytes)} bytes")
            
    # We now pass the raw image bytes instead of HTML
    return {"after_screenshot": screenshot_bytes}

# --- 3. Build the Graph ---
workflow = StateGraph(AgentState)

workflow.add_node("ingest", ingest_and_extract)
workflow.add_node("executor", executor_agent)
workflow.add_node("verifier", verifier_agent)
workflow.add_node("render", render_html)

workflow.set_entry_point("ingest")
workflow.add_edge("ingest", "executor")
workflow.add_edge("executor", "verifier")

def check_validation(state: AgentState):
    if state["validation_passed"] or state["iterations"] >= 3:
        return "render"
    return "executor"

workflow.add_conditional_edges("verifier", check_validation)
workflow.add_edge("render", END)

# Compile the graph
app = workflow.compile()