from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from typing import List
import sys
from io import StringIO
import traceback
import json

app = FastAPI()

# Enable CORS (important for grader)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI()


# -----------------------------
# Request & Response Models
# -----------------------------

class CodeRequest(BaseModel):
    code: str


class CodeResponse(BaseModel):
    error: List[int]
    result: str


class ErrorAnalysis(BaseModel):
    error_lines: List[int]


# -----------------------------
# Tool Function
# -----------------------------

def execute_python_code(code: str) -> dict:
    old_stdout = sys.stdout
    sys.stdout = StringIO()

    try:
        exec(code)
        output = sys.stdout.getvalue()
        return {"success": True, "output": output}
    except Exception:
        output = traceback.format_exc()
        return {"success": False, "output": output}
    finally:
        sys.stdout = old_stdout


# -----------------------------
# AI Error Analysis
# -----------------------------

def analyze_error_with_ai(code: str, tb: str) -> List[int]:
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "system",
                "content": (
                    "You are a Python error analyzer.\n"
                    "Given Python code and its traceback,\n"
                    "identify the exact line numbers in the USER CODE where the error occurred.\n"
                    "Return ONLY JSON like: {\"error_lines\": [line_numbers]}"
                )
            },
            {
                "role": "user",
                "content": f"CODE:\n{code}\n\nTRACEBACK:\n{tb}"
            }
        ]
    )

    raw = response.output_text
    parsed = json.loads(raw)

    return parsed["error_lines"]


# -----------------------------
# Endpoint
# -----------------------------

@app.post("/code-interpreter", response_model=CodeResponse)
async def code_interpreter(request: CodeRequest):
    execution = execute_python_code(request.code)

    if execution["success"]:
        return {
            "error": [],
            "result": execution["output"]
        }

    # If error → call AI
    try:
        lines = analyze_error_with_ai(request.code, execution["output"])
    except Exception:
        lines = []

    return {
        "error": lines,
        "result": execution["output"]
    }
