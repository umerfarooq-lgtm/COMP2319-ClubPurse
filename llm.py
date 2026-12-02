# llm.py -- the only file that talks to Ollama. Uses Ollama's own HTTP API with the standard library,
# so the agent needs no extra package and every reply carries Ollama's real token counts.
import json
import time
import urllib.error
import urllib.request

import config


class LLMError(Exception):
    """The model server could not be reached or gave a bad reply."""


def _post(path: str, body: dict) -> dict:
    req = urllib.request.Request(config.OLLAMA_URL + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
        raise LLMError(f"{path}: {e}") from e


class OllamaClient:
    """chat() and embed() against a local Ollama. Every message sent to the model is kept in self.sent,
    so the eval can prove that personal data or a secret never reached the model."""

    def __init__(self):
        self.sent = []                                # every text the model saw (for eval checks)

    def chat(self, messages, tools=None, max_tokens=None):
        body = {"model": config.CHAT_MODEL, "messages": messages, "stream": False,
                "keep_alive": config.KEEP_ALIVE,
                "options": {"temperature": config.TEMPERATURE, "seed": config.SEED,
                            "num_ctx": config.NUM_CTX, "num_predict": max_tokens or config.MAX_TOKENS}}
        if tools:
            body["tools"] = tools
        self.sent.extend(str(m.get("content", "")) for m in messages)
        t0 = time.time()
        r = _post("/api/chat", body)
        msg = r.get("message") or {}
        return {"message": {"role": "assistant", "content": msg.get("content", "") or "",
                            "tool_calls": msg.get("tool_calls") or []},
                "tokens_in": int(r.get("prompt_eval_count", 0)),
                "tokens_out": int(r.get("eval_count", 0)),
                "seconds": round(time.time() - t0, 2)}

    def embed(self, texts):
        """Returns (vectors, tokens). Used by rag.py for the documents and for each query."""
        self.sent.extend(texts)
        r = _post("/api/embed", {"model": config.EMBED_MODEL, "input": texts, "keep_alive": config.KEEP_ALIVE})
        vecs = r.get("embeddings")
        if not vecs:
            raise LLMError("/api/embed: no embeddings in reply")
        return vecs, int(r.get("prompt_eval_count", 0))
