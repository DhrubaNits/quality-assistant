# app.py
import json
import base64
import html
import re
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from urllib.parse import quote

import streamlit as st
import requests
from openai import OpenAI

# ==========================================================
# IKS Health | Select Medical - QA Assistant
# Team member: Dhruba Kalita
#
# Features:
#  - Step 0: (Optional) Fetch PBI from Azure DevOps by ID (title/description/AC + links + attachments)
#  - Step 1: Requirement Quality Gate (Checklist + LLM scoring + optional "Post comment to PBI")
#  - Step 2: Generate ADO Test Cases (RAG + templates.json prefix/suffix injection + approved examples)
#  - Step 3: Human Review (edit/approve) + Save as examples (learning loop)
#  - Step 4: Push Test Cases to Azure DevOps (clean title + steps XML + link to PBI)
#  - Step 5: Create QA Tasks (Design / Peer Review / Execution) under the PBI
#  - Metrics dashboard (events.jsonl)
#  - Chat: Memory + optional RAG
#
# Config:
#  - templates.json (configurable prefix/suffix + keyword matching)
#  - memory.json (chat memory)
#  - approved_testcases.jsonl (human-approved examples for stable generation)
#  - events.jsonl (metrics/telemetry events)
# Logs:
#  - app.log (tail view in sidebar)
# ==========================================================

# -----------------------------
# Files
# -----------------------------
MEMORY_FILE = Path("memory.json")
TEMPLATES_FILE = Path("templates.json")
APPROVED_FILE = Path("approved_testcases.jsonl")
EVENTS_FILE = Path("events.jsonl")
LOG_FILE = Path("app.log")

# Put your logo file in same folder as app.py:
LOGO_FILE = Path("iks_select_logo.png")

# Ensure events file exists
if not EVENTS_FILE.exists():
    EVENTS_FILE.write_text("", encoding="utf-8")

# -----------------------------
# Streamlit UI setup
# -----------------------------
st.set_page_config(
    page_title="IKS Health | Select Medical - QA Assistant",
    page_icon="🧪",
    layout="wide",
)

# -----------------------------
# Logging setup
# -----------------------------
logger = logging.getLogger("qa_assistant")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt)
    logger.addHandler(fh)


def timed(name: str):
    def deco(fn):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                ms = (time.perf_counter() - start) * 1000
                logger.info(f"[TIMER] {name} took {ms:.1f} ms")

        return wrapper

    return deco


def tail_log_lines(n: int = 200) -> str:
    if not LOG_FILE.exists():
        return ""
    try:
        lines = LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def log_event(event: str, payload: Dict[str, Any]):
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **(payload or {})}
    try:
        with open(EVENTS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        logger.exception("[METRICS] Failed to write event")


# -----------------------------
# Persistent chat memory (JSON)
# -----------------------------
def load_memory() -> List[Dict[str, str]]:
    if MEMORY_FILE.exists():
        try:
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def save_memory(messages: List[Dict[str, str]]) -> None:
    MEMORY_FILE.write_text(json.dumps(messages, indent=2), encoding="utf-8")


# -----------------------------
# Templates
# -----------------------------
def load_templates() -> Dict[str, Any]:
    if not TEMPLATES_FILE.exists():
        return {}
    try:
        data = json.loads(TEMPLATES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def auto_select_template_key(pbi_text: str, templates: Dict[str, Any]) -> Optional[str]:
    if not pbi_text or not templates:
        return None

    text = pbi_text.lower()
    best_key, best_score = None, 0

    for key, cfg in templates.items():
        kws = cfg.get("match_keywords", []) or []
        score = 0
        for kw in kws:
            kw = str(kw).strip().lower()
            if kw and kw in text:
                score += 1
        if score > best_score:
            best_score = score
            best_key = key

    return best_key if best_score > 0 else None


def apply_template(
    steps: List[str],
    expected: List[str],
    template_cfg: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """
    Inject prefix/suffix from selected template into steps/expected.
    """
    if not template_cfg:
        return steps, expected

    prefix = template_cfg.get("prefix", []) or []
    suffix = template_cfg.get("suffix", []) or []

    cleaned_steps: List[str] = []
    cleaned_expected: List[str] = []

    for a, e in zip(steps or [], expected or []):
        a = (a or "").strip()
        e = (e or "").strip()
        if not a:
            continue

        # prevent headings leaking as steps
        if re.match(
            r"^(negative scenarios|boundary|boundary/edge cases|tags|traceability|preconditions|test data)\s*:?\s*$",
            a,
            re.I,
        ):
            continue

        cleaned_steps.append(a)
        cleaned_expected.append(e)

    prefix_s = [
        str(x[0]).strip()
        for x in prefix
        if isinstance(x, (list, tuple)) and len(x) >= 1
    ]
    prefix_e = [
        str(x[1]).strip() if len(x) >= 2 else ""
        for x in prefix
        if isinstance(x, (list, tuple)) and len(x) >= 1
    ]

    suffix_s = [
        str(x[0]).strip()
        for x in suffix
        if isinstance(x, (list, tuple)) and len(x) >= 1
    ]
    suffix_e = [
        str(x[1]).strip() if len(x) >= 2 else ""
        for x in suffix
        if isinstance(x, (list, tuple)) and len(x) >= 1
    ]

    final_steps = prefix_s + cleaned_steps + suffix_s
    final_expected = prefix_e + cleaned_expected + suffix_e
    return final_steps, final_expected


# -----------------------------
# Approved examples (Human-in-the-loop learning)
# -----------------------------
def save_approved_example(record: Dict[str, Any]) -> None:
    with open(APPROVED_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_approved_examples(limit: int = 1000) -> List[Dict[str, Any]]:
    if not APPROVED_FILE.exists():
        return []
    out = []
    with open(APPROVED_FILE, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                continue
    return out


def simple_similarity(a: str, b: str) -> float:
    a_tokens = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    b_tokens = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def retrieve_approved_examples(pbi_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    examples = load_approved_examples(limit=1000)
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for ex in examples:
        score = simple_similarity(pbi_text, ex.get("pbi_text", ""))
        if score > 0:
            scored.append((score, ex))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [ex for _, ex in scored[:top_k]]


# -----------------------------
# Helpers: ADO constraints / cleaning
# -----------------------------
def clean_ado_title(title: str, max_len: int = 255) -> str:
    """
    Remove accidental 'Priority:'/'Steps:' etc from title.
    """
    t = (title or "").strip()
    if not t:
        return ""

    t = t.splitlines()[0].strip()

    cut_markers = [
        "Priority:",
        "Steps:",
        "Preconditions:",
        "Test Data:",
        "Tags:",
        "Traceability:",
    ]
    low = t.lower()
    cut_idx = None
    for m in cut_markers:
        idx = low.find(m.lower())
        if idx != -1:
            cut_idx = idx if cut_idx is None else min(cut_idx, idx)
    if cut_idx is not None:
        t = t[:cut_idx].strip()

    t = re.sub(r"\bpriority\s*\d+\b.*$", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"\bsteps\s*:\s*\d+\b.*$", "", t, flags=re.IGNORECASE).strip()

    if len(t) > max_len:
        t = t[: max_len - 3].rstrip() + "..."
    return t


def normalize_tags(tags: str, max_len: int = 400) -> str:
    if not tags:
        return ""

    t = tags.replace("\n", " ").replace("\r", " ").strip()
    t = re.sub(r"\s+", " ", t)

    parts = re.split(r"[;,|]", t)
    clean: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) > 60:
            continue
        p = re.sub(r"[^A-Za-z0-9 _\-]", "", p).strip()
        if p:
            clean.append(p)

    uniq: List[str] = []
    seen = set()
    for c in clean:
        k = c.lower()
        if k not in seen:
            uniq.append(c)
            seen.add(k)

    final = "; ".join(uniq).strip()

    if len(final) > max_len:
        final = final[:max_len].rstrip()
        if ";" in final:
            final = final.rsplit(";", 1)[0].strip()
    return final


def esc_xml(text: str) -> str:
    return html.escape(text or "")


def encode_project(project: str) -> str:
    return quote(project, safe="")


def ado_auth_headers(
    pat: str, content_type: str = "application/json"
) -> Dict[str, str]:
    auth = base64.b64encode(f":{pat}".encode("utf-8")).decode("utf-8")
    return {
        "Content-Type": content_type,
        "Authorization": f"Basic {auth}",
    }


def build_steps_xml(steps: List[str], expected: List[str]) -> str:
    last = min(len(steps), len(expected))
    step_nodes = []
    for i in range(last):
        action = esc_xml(str(steps[i]))
        exp = esc_xml(str(expected[i]))
        step_nodes.append(
            f"""
<step id="{i+1}" type="ActionStep">
  <parameterizedString isformatted="true">{action}</parameterizedString>
  <parameterizedString isformatted="true">{exp}</parameterizedString>
  <description/>
</step>
""".strip()
        )
    inner = "\n".join(step_nodes)
    return f"""<steps id="0" last="{last}">
{inner}
</steps>"""


# -----------------------------
# Azure DevOps API
# -----------------------------
def ado_secrets_ok() -> bool:
    return bool(
        os.getenv("AZURE_DEVOPS_ORG")
        and os.getenv("AZURE_DEVOPS_PROJECT")
        and os.getenv("AZURE_DEVOPS_PAT")
        # st.secrets.get("AZURE_DEVOPS_ORG")
        # and st.secrets.get("AZURE_DEVOPS_PROJECT")
        # and st.secrets.get("AZURE_DEVOPS_PAT")
    )


def ado_base() -> Tuple[str, str, str]:
    org = st.secrets["AZURE_DEVOPS_ORG"]
    project = st.secrets["AZURE_DEVOPS_PROJECT"]
    pat = st.secrets["AZURE_DEVOPS_PAT"]
    return org, project, pat


@timed("ADO read work item")
def ado_get_work_item(work_item_id: int) -> Dict[str, Any]:
    org, project, pat = ado_base()
    project_enc = encode_project(project)
    url = f"https://dev.azure.com/{org}/{project_enc}/_apis/wit/workitems/{work_item_id}?$expand=relations&api-version=7.0"
    headers = ado_auth_headers(pat, content_type="application/json")
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


def strip_html_to_text(html_text: str) -> str:
    if not html_text:
        return ""
    txt = re.sub(r"<br\s*/?>", "\n", html_text, flags=re.I)
    txt = re.sub(r"</p\s*>", "\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = html.unescape(txt)
    return re.sub(r"\n{3,}", "\n\n", txt).strip()


def extract_links(text: str) -> List[str]:
    if not text:
        return []
    urls = re.findall(r"(https?://[^\s\)>\]]+)", text, flags=re.I)
    cleaned = []
    for u in urls:
        u = u.rstrip(".,;:)]}")
        cleaned.append(u)
    out, seen = [], set()
    for u in cleaned:
        if u not in seen:
            out.append(u)
            seen.add(u)
    return out


def extract_figma_links(text: str) -> List[str]:
    urls = extract_links(text)
    return [u for u in urls if "figma.com" in u.lower()]


def extract_attachments(work_item: Dict[str, Any]) -> List[Dict[str, str]]:
    rels = work_item.get("relations", []) or []
    out = []
    for r in rels:
        if r.get("rel") == "AttachedFile":
            out.append(
                {
                    "name": r.get("attributes", {}).get("name", "attachment"),
                    "url": r.get("url", ""),
                }
            )
    return out


@timed("ADO create test case")
def create_ado_test_case(
    title: str,
    steps: List[str],
    expected: List[str],
    priority: int = 2,
    tags: str = "",
    area_path: Optional[str] = None,
    iteration_path: Optional[str] = None,
    link_to_pbi_id: Optional[int] = None,
) -> Tuple[int, Any]:
    """
    Create Azure DevOps Test Case work item using REST API.
    Optionally:
      - area_path / iteration_path forced
      - link_to_pbi_id: add Related link to PBI
    """
    org, project, pat = ado_base()
    project_enc = encode_project(project)
    headers = ado_auth_headers(pat, content_type="application/json-patch+json")

    url = f"https://dev.azure.com/{org}/{project_enc}/_apis/wit/workitems/$Test%20Case?api-version=7.0-preview"

    safe_title = clean_ado_title(title, max_len=255)
    safe_tags = normalize_tags(tags, max_len=400)
    steps_xml = build_steps_xml(steps, expected)

    body = [
        {"op": "add", "path": "/fields/System.Title", "value": safe_title},
        {
            "op": "add",
            "path": "/fields/Microsoft.VSTS.Common.Priority",
            "value": int(priority),
        },
        {"op": "add", "path": "/fields/Microsoft.VSTS.TCM.Steps", "value": steps_xml},
    ]

    if safe_tags:
        body.append({"op": "add", "path": "/fields/System.Tags", "value": safe_tags})
    if area_path:
        body.append(
            {"op": "add", "path": "/fields/System.AreaPath", "value": area_path}
        )
    if iteration_path:
        body.append(
            {
                "op": "add",
                "path": "/fields/System.IterationPath",
                "value": iteration_path,
            }
        )

    if link_to_pbi_id:
        pbi_url = f"https://dev.azure.com/{org}/{project_enc}/_apis/wit/workItems/{int(link_to_pbi_id)}"
        body.append(
            {
                "op": "add",
                "path": "/relations/-",
                "value": {
                    "rel": "System.LinkTypes.Related",
                    "url": pbi_url,
                    "attributes": {"comment": "Linked to PBI by QA Assistant"},
                },
            }
        )

    logger.info(
        f"[ADO] Create Test Case | Title='{safe_title}' | Priority={priority} | Tags='{safe_tags}' | LinkPBI={link_to_pbi_id}"
    )
    r = requests.post(url, headers=headers, json=body, timeout=30)

    try:
        payload = r.json()
    except Exception:
        payload = {"text": r.text}

    logger.info(f"[ADO] Response HTTP {r.status_code}")
    return r.status_code, payload


@timed("ADO add comment")
def ado_add_comment(work_item_id: int, comment: str) -> Tuple[int, Any]:
    org, project, pat = ado_base()
    project_enc = encode_project(project)
    url = f"https://dev.azure.com/{org}/{project_enc}/_apis/wit/workItems/{work_item_id}/comments?api-version=7.1-preview.4"
    headers = ado_auth_headers(pat, content_type="application/json")
    body = {"text": comment}
    r = requests.post(url, headers=headers, json=body, timeout=30)
    try:
        payload = r.json()
    except Exception:
        payload = {"text": r.text}
    return r.status_code, payload


@timed("ADO create task")
def ado_create_task(
    parent_id: int,
    title: str,
    description: str = "",
    tags: str = "",
) -> Tuple[int, Any]:
    org, project, pat = ado_base()
    project_enc = encode_project(project)
    headers = ado_auth_headers(pat, content_type="application/json-patch+json")
    url = f"https://dev.azure.com/{org}/{project_enc}/_apis/wit/workitems/$Task?api-version=7.0"

    safe_title = clean_ado_title(title, max_len=255)
    safe_tags = normalize_tags(tags, max_len=400)

    parent_url = (
        f"https://dev.azure.com/{org}/{project_enc}/_apis/wit/workItems/{parent_id}"
    )

    body = [{"op": "add", "path": "/fields/System.Title", "value": safe_title}]

    if description.strip():
        body.append(
            {"op": "add", "path": "/fields/System.Description", "value": description}
        )

    if safe_tags:
        body.append({"op": "add", "path": "/fields/System.Tags", "value": safe_tags})

    body.append(
        {
            "op": "add",
            "path": "/relations/-",
            "value": {
                "rel": "System.LinkTypes.Hierarchy-Reverse",
                "url": parent_url,
                "attributes": {"comment": "Auto-created by QA Assistant"},
            },
        }
    )

    r = requests.post(url, headers=headers, json=body, timeout=30)
    try:
        payload = r.json()
    except Exception:
        payload = {"text": r.text}

    return r.status_code, payload


# -----------------------------
# OpenAI (LLM)
# -----------------------------
import os

api_key = os.getenv("OPENAI_API_KEY")
# api_key = st.secrets.get("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY not found. Add it to .streamlit/secrets.toml")
    st.stop()

client = OpenAI(api_key=api_key)

SYSTEM_MESSAGE = """You are a QA Assistant for software testing.

You must:
- Convert PBIs (title/description/acceptance criteria) into Azure DevOps Test Cases.
- Generate clear, atomic steps with expected results.
- Avoid headings inside Steps.
- If information is missing, state assumptions.
- Use ISO-29119 style: purpose, preconditions, test data, steps, expected results, pass/fail criteria.
- Be strict about formatting when asked.

Always be precise and professional.
"""


@timed("LLM call")
def call_llm(messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content


# -----------------------------
# Requirement Quality Gate (Step 1)
# -----------------------------
REQ_CHECKLIST = [
    {
        "id": "R1",
        "name": "Title present and specific",
        "hint": "Title should include feature + action + scope",
    },
    {
        "id": "R2",
        "name": "Description present (user story / context)",
        "hint": "As a <role>, I want <goal>, so that <value>",
    },
    {
        "id": "R3",
        "name": "Acceptance Criteria present",
        "hint": "AC must be testable and measurable",
    },
    {
        "id": "R4",
        "name": "AC is unambiguous",
        "hint": "Avoid 'should work', 'etc', 'properly', 'as expected'",
    },
    {
        "id": "R5",
        "name": "Positive + Negative behavior described",
        "hint": "Validation/error paths ideally mentioned",
    },
    {
        "id": "R6",
        "name": "Edge/boundary conditions mentioned",
        "hint": "Limits, max length, empty/null, special chars",
    },
    {
        "id": "R7",
        "name": "Dependencies/assumptions listed",
        "hint": "Roles, permissions, environment, data setup",
    },
    {
        "id": "R8",
        "name": "Attachments/links referenced if UI change",
        "hint": "Figma/spec/screenshots referenced",
    },
]


def build_requirement_prompt(pbi_text: str) -> List[Dict[str, str]]:
    checklist_text = "\n".join(
        [f"- {c['id']}: {c['name']} (hint: {c['hint']})" for c in REQ_CHECKLIST]
    )
    user = f"""
You are validating a requirement (PBI) quality for QA readiness.

Return STRICT JSON only (no markdown, no commentary) with this schema:
{{
  "score": <0-100 integer>,
  "verdict": "PASS" | "FAIL",
  "summary": "<one sentence>",
  "items": [
    {{
      "id": "R1",
      "status": "PASS" | "FAIL" | "PARTIAL",
      "severity": "LOW" | "MEDIUM" | "HIGH",
      "issue": "<what is missing/wrong>",
      "fix": "<what BA should change>"
    }}
  ],
  "missing_fields": ["title"|"description"|"acceptance_criteria"|...],
  "assumptions": ["..."]
}}

Checklist:
{checklist_text}

PBI TEXT:
{pbi_text}
""".strip()

    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user},
    ]


def safe_json_loads(s: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"(\{.*\})", s, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
    return None


# -----------------------------
# RAG (optional)
# -----------------------------
try:
    from pypdf import PdfReader
    from sentence_transformers import SentenceTransformer
    import faiss
except Exception:
    PdfReader = None
    SentenceTransformer = None
    faiss = None

if "rag_index" not in st.session_state:
    st.session_state.rag_index = None
    st.session_state.rag_chunks = []
    st.session_state.rag_doc_name = None
    st.session_state.rag_embedder = None


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


@timed("RAG build index")
def build_index(chunks: List[str]):
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = embedder.encode(chunks, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index, embedder


@timed("RAG retrieve")
def retrieve_context(query: str, k: int = 4) -> str:
    if st.session_state.rag_index is None or st.session_state.rag_embedder is None:
        return ""
    q_vec = st.session_state.rag_embedder.encode([query], convert_to_numpy=True).astype(
        "float32"
    )
    _, ids = st.session_state.rag_index.search(q_vec, k)
    picked = []
    for i in ids[0]:
        if i == -1:
            continue
        picked.append(st.session_state.rag_chunks[int(i)])
    return "\n\n---\n\n".join(picked)


# ==========================================================
# Header + Sidebar
# ==========================================================
with st.sidebar:
    if LOGO_FILE.exists():
        st.image(str(LOGO_FILE), use_container_width=True)
    st.title("Tools")

st.title("🧪 IKS Health | Select Medical - QA Assistant")
st.caption("Team member: Dhruba Kalita")

# Session init (chat memory)
if "messages" not in st.session_state:
    past = load_memory()
    st.session_state.messages = (
        past if past else [{"role": "system", "content": SYSTEM_MESSAGE}]
    )
    save_memory(st.session_state.messages)

# UI state
if "pbi_text" not in st.session_state:
    st.session_state.pbi_text = ""
if "pbi_id" not in st.session_state:
    st.session_state.pbi_id = ""
if "pbi_figma_links" not in st.session_state:
    st.session_state.pbi_figma_links = []
if "pbi_attachments" not in st.session_state:
    st.session_state.pbi_attachments = []
if "req_gate_result" not in st.session_state:
    st.session_state.req_gate_result = None

# Sidebar controls
templates = load_templates()

with st.sidebar:
    st.header("🧩 Templates")
    if not templates:
        st.warning("templates.json not found or invalid.")
        template_key = None
        template_cfg = None
        use_auto_template = False
    else:
        keys = list(templates.keys())
        use_auto_template = st.checkbox(
            "Auto-select template from PBI text", value=True
        )
        template_key = st.selectbox(
            "Select template (manual override)",
            keys,
            format_func=lambda k: f"{templates[k].get('name', k)} ({k})",
            index=0,
        )
        template_cfg = templates.get(template_key)

    st.divider()
    st.header("📄 Project Documents (RAG)")
    st.caption("Upload SRS/BRD/API Spec as PDF (optional).")

    if PdfReader is None:
        st.info(
            "RAG deps missing (optional). Install:\npython -m pip install faiss-cpu sentence-transformers pypdf numpy"
        )
    else:
        doc = st.file_uploader("Upload PDF", type=["pdf"])
        if doc is not None:
            try:
                reader = PdfReader(doc)
                raw_text = "\n".join(
                    [(p.extract_text() or "") for p in reader.pages]
                ).strip()
                if not raw_text:
                    st.error(
                        "Could not extract text (PDF may be scanned). Try a text-based PDF."
                    )
                else:
                    chunks = chunk_text(raw_text)
                    with st.spinner("Indexing document..."):
                        index, embedder = build_index(chunks)
                    st.session_state.rag_index = index
                    st.session_state.rag_embedder = embedder
                    st.session_state.rag_chunks = chunks
                    st.session_state.rag_doc_name = doc.name
                    st.success(f"Indexed ✅ {len(chunks)} chunks from {doc.name}")
                    logger.info(f"[RAG] Indexed doc '{doc.name}' chunks={len(chunks)}")
            except Exception as e:
                logger.exception("[RAG] Failed to process PDF")
                st.error(f"Failed to process PDF: {e}")

        if st.session_state.get("rag_doc_name"):
            st.info(f"Active doc: {st.session_state.rag_doc_name}")

        if st.button("Clear document"):
            st.session_state.rag_index = None
            st.session_state.rag_chunks = []
            st.session_state.rag_doc_name = None
            st.session_state.rag_embedder = None
            st.success("Cleared document index")
            logger.info("[RAG] Cleared document index")

    st.divider()
    if st.button("Clear chat memory"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
        save_memory(st.session_state.messages)
        st.success("Cleared chat memory")
        logger.info("[MEM] Cleared chat memory")
        st.rerun()

    st.divider()
    st.header("🔧 Azure DevOps")
    st.write("Org:", st.secrets.get("AZURE_DEVOPS_ORG", "❌ missing"))
    st.write("Project:", st.secrets.get("AZURE_DEVOPS_PROJECT", "❌ missing"))
    st.write("PAT:", "✅ set" if st.secrets.get("AZURE_DEVOPS_PAT") else "❌ missing")

    st.divider()
    st.header("🪵 Logs")
    with st.expander("View latest logs"):
        st.text_area("app.log (tail)", tail_log_lines(200), height=220)

# ==========================================================
# Step 0: Fetch PBI from Azure DevOps (Optional)
# ==========================================================
st.markdown("## 🔗 Fetch PBI from Azure DevOps (Optional)")

fetch_col1, fetch_col2 = st.columns([2, 1])
with fetch_col1:
    pbi_id_input = st.text_input(
        "Azure DevOps PBI ID (optional)",
        value=st.session_state.pbi_id,
        placeholder="e.g., 13",
    )
with fetch_col2:
    fetch_clicked = st.button("Fetch PBI", disabled=not ado_secrets_ok())

st.caption(
    "Fetches Title, Description, Acceptance Criteria, Figma links, and attachments from ADO."
)

if fetch_clicked:
    try:
        wid = int(pbi_id_input.strip())
        wi = ado_get_work_item(wid)
        fields = wi.get("fields", {}) or {}

        title = fields.get("System.Title", "") or ""
        desc_html = fields.get("System.Description", "") or ""
        ac_html = fields.get("Microsoft.VSTS.Common.AcceptanceCriteria", "") or ""

        desc = strip_html_to_text(desc_html)
        ac = strip_html_to_text(ac_html)

        figma_links = extract_figma_links(desc + "\n" + ac)
        attachments = extract_attachments(wi)

        merged = f"""Title: {title}

Description:
{desc}

Acceptance Criteria:
{ac}
""".strip()

        st.session_state.pbi_text = merged
        st.session_state.pbi_id = str(wid)
        st.session_state.pbi_figma_links = figma_links
        st.session_state.pbi_attachments = attachments
        st.session_state.req_gate_result = None

        st.success("PBI fetched successfully.")
        logger.info(
            f"[PBI] Fetched work item {wid} | figma_links={len(figma_links)} | attachments={len(attachments)}"
        )
        log_event(
            "pbi_fetched",
            {
                "pbi_id": wid,
                "figma_links": len(figma_links),
                "attachments": len(attachments),
            },
        )
    except Exception as e:
        logger.exception("[PBI] Fetch failed")
        st.error(f"Failed to fetch PBI: {e}")

if st.session_state.pbi_figma_links:
    with st.expander("🎨 Figma links found in PBI"):
        for u in st.session_state.pbi_figma_links:
            st.write(u)

if st.session_state.pbi_attachments:
    with st.expander("📎 Attachments found in PBI"):
        for a in st.session_state.pbi_attachments:
            st.write(f"- {a.get('name','attachment')}: {a.get('url','')}")

# ==========================================================
# Step 1: Requirement Quality Gate (Checklist)
# ==========================================================
st.markdown("## ✅ Requirement Quality Gate (Step 1)")

gate_col1, gate_col2 = st.columns([3, 1])

with gate_col1:
    st.session_state.pbi_text = st.text_area(
        "Paste PBI (Title + Description + Acceptance Criteria + attachments info)",
        value=st.session_state.pbi_text,
        height=240,
        placeholder="Title:\nDescription:\nAcceptance Criteria:\n1.\n2.\n3.\n\nAttachments:\n- Figma: ...\n- Screenshot: ...",
    )

with gate_col2:
    st.session_state.pbi_id = st.text_input(
        "Azure DevOps PBI ID (for posting comment)",
        value=st.session_state.pbi_id,
        placeholder="optional",
    )
    validate_clicked = st.button("Validate Requirement")
    post_comment_clicked = st.button(
        "Post FAIL comment to PBI", disabled=not ado_secrets_ok()
    )

# checklist always visible
with st.expander("📋 Requirement Checklist (ISO-29119 aligned)", expanded=True):
    for c in REQ_CHECKLIST:
        st.write(f"**{c['id']}** — {c['name']}")
        st.caption(c["hint"])

if validate_clicked:
    if not st.session_state.pbi_text.strip():
        st.warning("Paste requirement first.")
    else:
        try:
            logger.info("[REQ] Validating requirement")
            out = call_llm(
                build_requirement_prompt(st.session_state.pbi_text), temperature=0.1
            )
            data = safe_json_loads(out)
            if not data:
                st.error("Model returned invalid JSON. Check logs. (Tip: retry)")
                logger.error(f"[REQ] Invalid JSON from model: {out[:700]}")
            else:
                st.session_state.req_gate_result = data
                verdict = data.get("verdict", "FAIL")
                score = data.get("score", 0)
                if verdict == "PASS":
                    st.success(f"PASS ✅ | Score = {score}")
                else:
                    st.error(f"FAIL ❌ | Score = {score}")
                st.write(data.get("summary", ""))

                items = data.get("items", []) or []
                if items:
                    st.markdown("### Findings")
                    for it in items:
                        st.write(
                            f"- **{it.get('id','?')}** [{it.get('status','?')}/{it.get('severity','?')}] — {it.get('issue','')}"
                        )
                        st.caption(f"Fix: {it.get('fix','')}")
                logger.info(f"[REQ] Result verdict={verdict} score={score}")
                log_event(
                    "requirement_validation", {"verdict": verdict, "score": score}
                )
        except Exception as e:
            logger.exception("[REQ] Validation failed")
            st.error(f"Validation failed: {e}")

if post_comment_clicked:
    gate = st.session_state.req_gate_result
    if not gate:
        st.warning("Run 'Validate Requirement' first.")
    else:
        try:
            wid = int(st.session_state.pbi_id.strip())
            verdict = gate.get("verdict", "FAIL")
            if verdict != "FAIL":
                st.info("Last validation was PASS. No FAIL comment posted.")
            else:
                score = gate.get("score", 0)
                items = gate.get("items", []) or []
                bullets = "\n".join(
                    [
                        f"- {i.get('id','')}: {i.get('issue','')} | Fix: {i.get('fix','')}"
                        for i in items[:10]
                    ]
                )
                comment = f"""Requirement Quality Gate: FAIL ❌ (Score={score})

Please update the PBI to meet QA-ready template:
{bullets}

Generated by QA Assistant (IKS Health | Select Medical).
"""
                status, resp = ado_add_comment(wid, comment)
                if status in (200, 201):
                    st.success("Comment posted to PBI ✅")
                else:
                    st.error(f"Failed to post comment (HTTP {status})")
                    st.json(resp)
                logger.info(f"[REQ] Posted comment to PBI {wid} status={status}")
                log_event("pbi_comment_posted", {"pbi_id": wid, "status": status})
        except Exception as e:
            logger.exception("[REQ] Comment post failed")
            st.error(f"Failed to post comment: {e}")

gate = st.session_state.req_gate_result or {}
gate_verdict = gate.get("verdict")
allow_generate = True if gate_verdict == "PASS" else False
override = st.checkbox("Override gate and allow generation (manual)", value=False)
if override:
    allow_generate = True

# ==========================================================
# Step 2: Generate Test Cases (Templates + optional RAG + approved examples)
# ==========================================================
st.markdown("## 🧪 Generate Azure DevOps Test Cases (Step 2)")

active_template_key = template_key if "template_key" in locals() else None
active_template_cfg = template_cfg if "template_cfg" in locals() else None

if (
    templates
    and ("use_auto_template" in locals())
    and use_auto_template
    and st.session_state.pbi_text.strip()
):
    auto_key = auto_select_template_key(st.session_state.pbi_text, templates)
    if auto_key:
        active_template_key = auto_key
        active_template_cfg = templates.get(auto_key)
        st.info(
            f"Auto-selected template: {templates[auto_key].get('name', auto_key)} ({auto_key})"
        )
        logger.info(f"[TPL] Auto-selected template: {auto_key}")

tc_col1, tc_col2, tc_col3 = st.columns([1, 1, 1])
with tc_col1:
    include_negative = st.checkbox("Include negative scenarios", value=True)
with tc_col2:
    include_boundary = st.checkbox("Include boundary/edge cases", value=True)
with tc_col3:
    default_priority = st.selectbox(
        "Default Priority", [1, 2, 3], index=1, help="1=High,2=Medium,3=Low"
    )

gen_clicked = st.button("Generate ADO Test Cases", disabled=not allow_generate)


def parse_testcases_from_text(
    text: str, fallback_priority: int
) -> List[Dict[str, Any]]:
    blocks = re.split(r"\n(?=Test Case Title:)", text.strip())
    results: List[Dict[str, Any]] = []

    for b in blocks:
        b = b.strip()
        if not b:
            continue

        m_title = re.search(
            r"^Test Case Title:\s*(.+)$", b, flags=re.IGNORECASE | re.MULTILINE
        )
        title = clean_ado_title(m_title.group(1).strip()) if m_title else ""

        m_pri = re.search(r"^Priority:\s*(.+)$", b, flags=re.IGNORECASE | re.MULTILINE)
        priority_str = m_pri.group(1).strip() if m_pri else ""

        m_tags = re.search(r"^Tags:\s*(.*)$", b, flags=re.IGNORECASE | re.MULTILINE)
        tags = m_tags.group(1).strip() if m_tags else ""

        m_steps = re.search(
            r"Steps:\s*(.*?)(?:\nTags:|$)", b, flags=re.IGNORECASE | re.DOTALL
        )
        steps_block = m_steps.group(1).strip() if m_steps else ""
        lines = [ln.strip() for ln in steps_block.splitlines() if ln.strip()]

        steps, expected = [], []
        for ln in lines:
            if not re.match(r"^\d+\.", ln):
                continue
            ln = re.sub(r"^\d+\.\s*", "", ln)
            if "—" in ln:
                a, e = ln.split("—", 1)
            elif " - " in ln:
                a, e = ln.split(" - ", 1)
            elif "-" in ln:
                a, e = ln.split("-", 1)
            else:
                a, e = ln, ""
            steps.append(a.strip())
            expected.append(e.strip())

        if not title:
            continue

        try:
            priority = (
                int(re.findall(r"\d+", priority_str)[0])
                if priority_str
                else fallback_priority
            )
        except Exception:
            priority = fallback_priority

        results.append(
            {
                "title": title,
                "priority": priority,
                "steps": steps,
                "expected": expected,
                "tags": tags,
                "raw": b,
            }
        )

    return results


def build_generation_prompt(
    pbi_text: str, rag_context: str, template_cfg: Optional[Dict[str, Any]]
) -> str:
    template_note = ""
    if template_cfg:
        template_note = f"""
TEMPLATE SELECTED: {template_cfg.get("name","")}

IMPORTANT:
- Do NOT include template prefix/suffix items in Steps.
- The system will add them automatically.
""".strip()

    approved = retrieve_approved_examples(pbi_text, top_k=3)
    examples_block = ""
    if approved:
        blocks = []
        for i, ex in enumerate(approved, 1):
            ex_steps = ex.get("steps", []) or []
            ex_exp = ex.get("expected", []) or []
            lines = []
            for idx, s in enumerate(ex_steps):
                exp = ex_exp[idx] if idx < len(ex_exp) else ""
                lines.append(f"{idx+1}. {s} — {exp}")
            blocks.append(
                f"""EXAMPLE {i} (approved):
Title: {ex.get("title","")}
Steps:
{chr(10).join(lines)}
Tags: {ex.get("tags","")}
"""
            )
        examples_block = f"""
APPROVED EXAMPLES (Follow style/step patterns if relevant; do not copy unrelated details):
{chr(10).join(blocks)}
""".strip()

    return f"""
You are a Senior QA Engineer.
Generate Azure DevOps Test Cases from the PBI.

{examples_block}

OUTPUT FORMAT (STRICT — follow exactly):
For EACH test case, return:

Test Case Title: <ONLY the title text. Single line. No Priority/Steps on this line>
Priority: (1=High,2=Medium,3=Low)
Steps:
1. Action — Expected Result
2. Action — Expected Result
Tags: tag1; tag2; tag3

Rules:
- Steps MUST be atomic and UI-actionable.
- Steps MUST contain only numbered lines under Steps.
- Do NOT include headings inside Steps.
- If negative/boundary enabled: create separate test cases (each with its own Steps).
- Keep tags short (<= 6 tags; each tag <= 30 chars).

ISO-29119 guidance:
- Steps must be executable, expected results observable, pass/fail clear.
- Assume standard preconditions and test data are handled by template prefix.

{template_note}

Include negative scenarios: {include_negative}
Include boundary/edge cases: {include_boundary}

DOCUMENT CONTEXT (may be empty):
{rag_context}

PBI:
{pbi_text}
""".strip()


if gen_clicked:
    try:
        rag_context = ""
        if st.session_state.get("rag_index") is not None:
            rag_context = retrieve_context(st.session_state.pbi_text, k=6)

        prompt = build_generation_prompt(
            st.session_state.pbi_text, rag_context, active_template_cfg
        )
        logger.info("[GEN] Generating test cases")
        out = call_llm(
            [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        st.session_state["ado_output"] = out
        st.session_state["parsed_testcases"] = parse_testcases_from_text(
            out, fallback_priority=default_priority
        )
        logger.info(
            f"[GEN] Output chars={len(out)} parsed={len(st.session_state['parsed_testcases'])}"
        )
        log_event(
            "testcases_generated", {"count": len(st.session_state["parsed_testcases"])}
        )
    except Exception as e:
        logger.exception("[GEN] Failed")
        st.error(f"Generation failed: {e}")

if st.session_state.get("ado_output"):
    st.text_area("ADO Test Cases Output", st.session_state["ado_output"], height=280)

# ==========================================================
# Step 3: Human Review + Approve to learn
# ==========================================================
parsed = st.session_state.get("parsed_testcases", [])
selected_idx: Optional[int] = None

if parsed:
    st.markdown("## 👤 Human Review & Approval (Step 3)")

    titles = [f"[P{tc['priority']}] {tc['title']}" for tc in parsed]
    selected_idx = st.selectbox(
        "Select a test case to review/edit",
        list(range(len(titles))),
        format_func=lambda i: titles[i],
    )

    tc = parsed[selected_idx]

    edit_title = st.text_input(
        "Edit Test Case Title", value=tc["title"], key="edit_title"
    )

    st.write("Edit Steps / Expected (one per line, format: Action — Expected)")
    default_lines = []
    for i in range(len(tc["steps"])):
        exp = tc["expected"][i] if i < len(tc["expected"]) else ""
        default_lines.append(f"{tc['steps'][i]} — {exp}")

    edited = st.text_area(
        "Steps Editor",
        value="\n".join(default_lines),
        height=260,
        key="steps_editor",
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("✅ Approve & Save as Example (learn)"):
            lines = [ln.strip() for ln in edited.splitlines() if ln.strip()]
            new_steps, new_expected = [], []
            for ln in lines:
                if "—" in ln:
                    a, e = ln.split("—", 1)
                elif " - " in ln:
                    a, e = ln.split(" - ", 1)
                else:
                    a, e = ln, ""
                new_steps.append(a.strip())
                new_expected.append(e.strip())

            record = {
                "feature": active_template_key or "unknown",
                "pbi_id": st.session_state.pbi_id,
                "pbi_text": st.session_state.pbi_text,
                "title": clean_ado_title(edit_title),
                "steps": new_steps,
                "expected": new_expected,
                "tags": normalize_tags(tc.get("tags", "")),
                "priority": int(tc.get("priority", default_priority)),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_approved_example(record)
            st.success(
                "Saved ✅ This approved test case will be used as an example next time."
            )
            logger.info(
                f"[LEARN] Saved approved example | feature={record['feature']} | title={record['title']}"
            )
            log_event(
                "testcase_approved",
                {"title": record["title"], "feature": record["feature"]},
            )

            # update current in-memory test case
            tc["title"] = record["title"]
            tc["steps"] = record["steps"]
            tc["expected"] = record["expected"]
            tc["tags"] = record["tags"]
            st.session_state["parsed_testcases"][selected_idx] = tc

    with col_b:
        st.info(
            "Tip: Approve a few real test cases per feature. Output becomes much more consistent."
        )

# ==========================================================
# Step 4: Push Test Cases to ADO
# ==========================================================
if parsed:
    st.markdown("## 📤 Push Test Cases to Azure DevOps (Step 4)")

    st.success(
        f"Parsed ✅ {len(parsed)} test case(s). Active template: {active_template_key or 'None'}"
    )

    with st.expander("Optional: Force Area/Iteration"):
        area_path = st.text_input(
            "System.AreaPath", value="", placeholder="e.g., QA Dhruba"
        )
        iteration_path = st.text_input(
            "System.IterationPath", value="", placeholder="e.g., QA Dhruba"
        )

    link_to_pbi = None
    if st.session_state.pbi_id.strip().isdigit():
        link_to_pbi = int(st.session_state.pbi_id.strip())

    ado_col1, ado_col2 = st.columns([1, 1])

    with ado_col1:
        if st.button(
            "Push selected to Azure DevOps",
            disabled=not ado_secrets_ok() or selected_idx is None,
        ):
            tc = parsed[int(selected_idx)]
            steps2, expected2 = apply_template(
                tc["steps"], tc["expected"], active_template_cfg
            )

            status, resp = create_ado_test_case(
                title=tc["title"],
                steps=steps2,
                expected=expected2,
                priority=tc["priority"],
                tags=tc.get("tags", ""),
                area_path=area_path.strip() or None,
                iteration_path=iteration_path.strip() or None,
                link_to_pbi_id=link_to_pbi,
            )
            log_event("testcase_pushed", {"title": tc["title"], "status": status})
            if status in (200, 201):
                st.success("✅ Test case created in Azure DevOps!")
                st.json(resp)
            else:
                st.error(f"❌ Failed (HTTP {status})")
                st.json(resp)

    with ado_col2:
        if st.button("Push ALL to Azure DevOps", disabled=not ado_secrets_ok()):
            successes, failures = 0, 0
            results = []
            for tc in parsed:
                steps2, expected2 = apply_template(
                    tc["steps"], tc["expected"], active_template_cfg
                )
                status, resp = create_ado_test_case(
                    title=tc["title"],
                    steps=steps2,
                    expected=expected2,
                    priority=tc["priority"],
                    tags=tc.get("tags", ""),
                    area_path=area_path.strip() or None,
                    iteration_path=iteration_path.strip() or None,
                    link_to_pbi_id=link_to_pbi,
                )
                log_event("testcase_pushed", {"title": tc["title"], "status": status})
                ok = status in (200, 201)
                successes += 1 if ok else 0
                failures += 0 if ok else 1
                results.append({"title": tc["title"], "status": status})
            st.success(f"Done. ✅ {successes} created, ❌ {failures} failed.")
            st.json(results)

# ==========================================================
# Step 5: Create QA Tasks under PBI
# ==========================================================
st.markdown("## 🧾 Create QA Tasks under PBI (Step 5)")

task_pbi_id = st.text_input(
    "Parent PBI ID for tasks",
    value=st.session_state.pbi_id,
    placeholder="required for task creation",
)
task_tags = st.text_input(
    "Task tags (optional)",
    value="qa; testing",
    placeholder="semicolon separated tags",
)
create_tasks_clicked = st.button(
    "Create tasks (Design / Peer Review / Execution)", disabled=not ado_secrets_ok()
)

if create_tasks_clicked:
    if not task_pbi_id.strip():
        st.warning("Enter a PBI ID.")
    else:
        try:
            pid = int(task_pbi_id.strip())
            task_defs = [
                (
                    "Test Case Design",
                    "Create test cases based on acceptance criteria and attachments (Figma/screenshots).",
                ),
                (
                    "Test Case Peer Review",
                    "Peer review test cases for completeness, ISO-29119 alignment, and coverage.",
                ),
                (
                    "Test Case Execution",
                    "Execute test cases and record results; raise bugs for failures.",
                ),
            ]
            created = []
            for t, d in task_defs:
                status, resp = ado_create_task(
                    parent_id=pid,
                    title=t,
                    description=d,
                    tags=task_tags,
                )
                created.append({"task": t, "http": status})
            st.success("Tasks created (or attempted).")
            st.json(created)
            logger.info(f"[TASK] Created tasks under PBI {pid}: {created}")
            log_event("tasks_created", {"pbi_id": pid, "count": len(task_defs)})
        except Exception as e:
            logger.exception("[TASK] Failed")
            st.error(f"Failed to create tasks: {e}")

# ==========================================================
# Metrics Dashboard
# ==========================================================
st.divider()
st.markdown("## 📊 Metrics Dashboard")

try:
    if EVENTS_FILE.exists():
        events = [
            json.loads(l)
            for l in EVENTS_FILE.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines()
            if l.strip()
        ]
    else:
        events = []
except Exception:
    events = []

if events:
    req = [e for e in events if e.get("event") == "requirement_validation"]
    gen = [e for e in events if e.get("event") == "testcases_generated"]
    appr = [e for e in events if e.get("event") == "testcase_approved"]
    pushed = [e for e in events if e.get("event") == "testcase_pushed"]

    pass_rate = (
        100 * sum(1 for r in req if r.get("verdict") == "PASS") / len(req) if req else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Req PASS %", f"{pass_rate:.1f}%")
    c2.metric("TC Generated", sum(int(e.get("count", 0) or 0) for e in gen))
    c3.metric("TC Approved", len(appr))
    c4.metric("TC Pushed", len(pushed))

    with st.expander("View raw events (latest 200)"):
        st.json(events[-200:])
else:
    st.info("No metrics yet. Use Validate/Generate/Approve/Push to populate metrics.")

# ==========================================================
# Chat (RAG + Memory)
# ==========================================================
st.divider()
st.subheader("💬 Chat (RAG + Memory)")

for m in st.session_state.messages:
    if m["role"] == "system":
        continue
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_input = st.chat_input(
    "Ask QA questions (and/or ask about the uploaded document)..."
)
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    save_memory(st.session_state.messages)
    logger.info(f"[CHAT] User: {user_input[:120]}")
    log_event("chat_user", {"text": user_input[:200]})

    with st.chat_message("user"):
        st.markdown(user_input)

    context = ""
    if st.session_state.get("rag_index") is not None:
        context = retrieve_context(user_input, k=4)

    model_messages = list(st.session_state.messages)
    if context:
        model_messages.insert(
            1,
            {
                "role": "system",
                "content": f"DOCUMENT CONTEXT (use this first; do not invent beyond it):\n\n{context}",
            },
        )

    with st.chat_message("assistant"):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=model_messages,
                temperature=0.2,
            )
            answer = resp.choices[0].message.content
            logger.info(f"[CHAT] Assistant response length={len(answer)}")
            log_event("chat_assistant", {"len": len(answer)})
        except Exception as e:
            logger.exception("[CHAT] Assistant error")
            answer = f"❌ Error: {e}"

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    save_memory(st.session_state.messages)
