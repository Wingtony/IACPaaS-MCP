"""Adapters for local and hosted model APIs."""
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re

import httpx

from .credentials import protect

from .paths import DATA
SETTINGS_FILE = DATA / "llm.dpapi"
PROVIDERS = {
    "ollama": {"name": "Ollama · ваш сервер", "models": ["qwen-agent"], "env": "", "url": ""},
    "llama_cpp": {"name": "llama.cpp CUDA", "models": ["qwen4:35b-a3b"], "env": "", "url": ""},
    "openai": {"name": "OpenAI", "models": ["gpt-4.1-mini", "gpt-4.1"], "env": "OPENAI_API_KEY", "url": "https://api.openai.com/v1"},
    "anthropic": {"name": "Anthropic · Claude", "models": ["claude-haiku-4-5", "claude-sonnet-4-5"], "env": "ANTHROPIC_API_KEY", "url": "https://api.anthropic.com/v1"},
    "gemini": {"name": "Google · Gemini", "models": ["gemini-3.8-flash", "gemini-2.5-flash"], "env": "GEMINI_API_KEY", "url": "https://generativelanguage.googleapis.com/v1beta/openai"},
    "deepseek": {"name": "DeepSeek", "models": ["deepseek-flash"], "env": "DEEPSEEK_API_KEY", "url": "https://api.deepseek.com"},
    "openrouter": {"name": "OpenRouter", "models": ["openai/gpt-4.1-mini", "anthropic/claude-haiku-4.5"], "env": "OPENROUTER_API_KEY", "url": "https://openrouter.ai/api/v1"},
}


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    api_key: str = field(default="", repr=False)
    endpoint: str = ""

    @property
    def cloud(self):
        return self.provider not in {"ollama", "llama_cpp"}

    @property
    def uses_completions(self):
        return self.cloud or self.provider == "llama_cpp"

    @property
    def ollama_url(self):
        from .paths import ollama_url
        return self.endpoint or ollama_url()


def load_settings():
    if not SETTINGS_FILE.exists():
        return {}
    try:
        return json.loads(protect(SETTINGS_FILE.read_bytes(), decrypt=True).decode("utf-8"))
    except (OSError, ValueError):
        raise ValueError("Не удалось прочитать локальное хранилище настроек моделей") from None


def validate_ollama_url(value, label="Ollama"):
    from urllib.parse import urlsplit
    if not isinstance(value,str) or len(value)>500 or any(c.isspace() for c in value):
        raise ValueError(f"Укажите HTTP(S)-адрес {label}")
    url=urlsplit(value)
    try: port=url.port
    except ValueError: raise ValueError(f"Неверный порт {label}") from None
    if url.scheme not in {"http","https"} or not url.hostname or url.username or url.password or url.query or url.fragment or url.path not in {"", "/"}:
        raise ValueError(f"Укажите адрес {label} без пароля, пути и параметров")
    return value.rstrip("/")


def validate_choice(provider, model):
    if provider not in PROVIDERS:
        raise ValueError("Неизвестный провайдер модели")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,149}", model):
        raise ValueError("Укажите корректный API ID модели, до 150 символов")


def get_config(default_model=None, provider=None, model=None):
    settings = load_settings()
    selected = provider or settings.get("provider") or os.getenv("LLM_PROVIDER", "ollama")
    if selected not in PROVIDERS:
        raise ValueError("Неизвестный провайдер модели")
    chosen = model or settings.get("models", {}).get(selected) or (
        default_model or os.getenv("OLLAMA_MODEL", "qwen-agent") if selected == "ollama" else PROVIDERS[selected]["models"][0])
    validate_choice(selected, chosen)
    key = os.getenv(PROVIDERS[selected]["env"], "") or settings.get("keys", {}).get(selected, "")
    endpoint = ""
    if selected == "ollama":
        endpoint = settings.get("ollama_url", "")
    elif selected == "llama_cpp":
        endpoint = validate_ollama_url(settings.get("llama_cpp_url") or os.getenv("LLAMA_CPP_URL", "http://127.0.0.1:11438"), "llama.cpp")
    return ModelConfig(selected, chosen, key, endpoint)


def public_settings(default_model=None):
    settings = load_settings()
    selected = get_config(default_model)
    from .paths import ollama_url
    return {"provider": selected.provider, "model": selected.model, "cloud": selected.cloud,
            "ollama_url": settings.get("ollama_url") or ollama_url(),
            "llama_cpp_url": settings.get("llama_cpp_url") or os.getenv("LLAMA_CPP_URL", "http://127.0.0.1:11438"),
            "providers": [{"id": key, "name": value["name"], "models": value["models"],
                           "saved_model": settings.get("models", {}).get(key, ""),
                           "key_source": "environment" if value["env"] and os.getenv(value["env"]) else "saved" if settings.get("keys", {}).get(key) else "none",
                           "key_saved": bool(os.getenv(value["env"], "") or settings.get("keys", {}).get(key))}
                          for key, value in PROVIDERS.items()]}


def save_settings(data):
    if not isinstance(data, dict) or set(data) - {"provider", "model", "api_key", "delete_key", "ollama_url", "llama_cpp_url"}:
        raise ValueError("Некорректные настройки модели")
    provider, model = data.get("provider"), data.get("model")
    validate_choice(provider, model)
    key = data.get("api_key", "")
    if not isinstance(key, str) or len(key) > 4096 or any(c.isspace() for c in key):
        raise ValueError("API-ключ не должен содержать пробелы; максимум 4096 символов")
    if type(data.get("delete_key", False)) is not bool:
        raise ValueError("Некорректный флаг удаления ключа")
    if key and data.get("delete_key"):
        raise ValueError("Нельзя одновременно заменить и удалить ключ")
    settings = load_settings()
    if "ollama_url" in data:
        settings["ollama_url"] = validate_ollama_url(data["ollama_url"])
    if "llama_cpp_url" in data:
        if provider != "llama_cpp":
            raise ValueError("Адрес llama.cpp относится только к этому профилю")
        settings["llama_cpp_url"] = validate_ollama_url(data["llama_cpp_url"], "llama.cpp")
    if provider == "llama_cpp" and key:
        raise ValueError("Локальный профиль llama.cpp работает без облачного ключа")
    settings["provider"] = provider
    settings.setdefault("models", {})[provider] = model
    if data.get("delete_key"):
        settings.setdefault("keys", {}).pop(provider, None)
    elif key and provider not in {"ollama", "llama_cpp"}:
        settings.setdefault("keys", {})[provider] = key
    encrypted = protect(json.dumps(settings, ensure_ascii=False).encode("utf-8"))
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = SETTINGS_FILE.with_suffix(".tmp")
    temp.write_bytes(encrypted)
    if os.name != "nt": temp.chmod(0o600)
    temp.replace(SETTINGS_FILE)


async def local_models(config, timeout=5):
    """Discover model IDs on the selected local server."""
    llama = config.provider == "llama_cpp"
    url = config.endpoint + "/v1/models" if llama else config.ollama_url + "/api/tags"
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False) as client:
        response = await client.get(url)
        response.raise_for_status()
        data = response.json()
    return [item["id" if llama else "name"] for item in data["data" if llama else "models"]]


def model_is_available(config, names):
    if config.provider == "llama_cpp":
        return config.model in names
    return any(name.removesuffix(":latest") == config.model.removesuffix(":latest") for name in names)


def wire_schema(schema):
    """Portable strict subset; original Pydantic constraints still validate locally."""
    result = copy.deepcopy(schema)
    def visit(node):
        if isinstance(node, list):
            for item in node: visit(item)
        elif isinstance(node, dict):
            for key in ("default", "title", "maximum", "minimum", "maxLength", "minLength", "maxItems", "minItems"):
                node.pop(key, None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for child in node.values(): visit(child)
    visit(result)
    return result


async def complete(config, messages, schema, output_limit):
    """Normalize compatible-server responses into the agent's Ollama-shaped envelope."""
    validate_choice(config.provider, config.model)
    llama = config.provider == "llama_cpp"
    if not llama and (not config.cloud or not config.api_key):
        raise ValueError("Для облачной модели сохраните API-ключ в настройках моделей")
    base = validate_ollama_url(config.endpoint, "llama.cpp") + "/v1" if llama else PROVIDERS[config.provider]["url"]
    headers = {} if llama else {"Authorization": "Bearer " + config.api_key}
    if llama:
        endpoint = "/chat/completions"
        body = {"model": config.model, "messages": messages, "max_tokens": output_limit,
                "temperature": 0, "stream": False, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "schema": schema}}
    else:
        schema = wire_schema(schema)
    if config.provider == "openai":
        endpoint = "/responses"
        body = {"model": config.model, "input": messages, "store": False, "max_output_tokens": output_limit,
                "text": {"format": {"type": "json_schema", "name": "knowledge_plan", "strict": True, "schema": schema}}}
    elif config.provider == "anthropic":
        endpoint = "/messages"
        headers = {"x-api-key": config.api_key, "anthropic-version": "2023-06-01"}
        # Messages API has a single top-level system prompt. Compaction memory is
        # retained there; JSON repair guidance is retained as well.
        body = {"model": config.model, "max_tokens": output_limit,
                "system": "\n\n".join(m["content"] for m in messages if m["role"] == "system"),
                "messages": [m for m in messages if m["role"] != "system"],
                "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    elif not llama:
        endpoint = "/chat/completions"
        # JSON mode is common to DeepSeek/OpenRouter. Include schema in the
        # prompt too; never silently retry without validation or change provider.
        prompt = {"role": "system", "content": "Return JSON matching this schema: " + json.dumps(schema)}
        body = {"model": config.model, "messages": [prompt, *messages], "max_tokens": output_limit,
                "response_format": {"type": "json_object"}}
        if config.provider == "gemini":
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "knowledge_plan", "schema": schema}}
    try:
        async with httpx.AsyncClient(timeout=120, follow_redirects=False, **({"trust_env": False} if llama else {})) as client:
            response = await client.post(base + endpoint, headers=headers, json=body)
    except httpx.HTTPError:
        name = "llama.cpp" if llama else "Облачный API"
        raise ValueError(f"{name} недоступен или истёк таймаут. Проверьте подключение.") from None
    if response.status_code != 200:
        reason = {401: "Неверный API-ключ", 403: "Нет доступа к модели или региону", 404: "Модель или API не найдены",
                  429: "Исчерпан лимит запросов или баланс"}.get(response.status_code, "Запрос отклонён провайдером")
        # Do not expose error bodies, URLs, headers or SDK exceptions with keys.
        raise ValueError(f"{PROVIDERS[config.provider]['name']}: {reason} (HTTP {response.status_code})")
    try:
        data = response.json()
        usage = data.get("usage", {})
        if config.provider == "openai":
            if data.get("status") not in (None, "completed"):
                raise ValueError()
            blocks = [c for item in data.get("output", []) if item.get("type") == "message" for c in item.get("content", [])]
            if any(c.get("type") == "refusal" for c in blocks): raise ValueError()
            content = "".join(c["text"] for c in blocks if c.get("type") == "output_text")
        elif config.provider == "anthropic":
            if data.get("stop_reason") in {"max_tokens", "refusal"}: raise ValueError()
            content = "".join(c["text"] for c in data["content"] if c.get("type") == "text")
        else:
            choice = data["choices"][0]
            if choice.get("finish_reason") not in (None, "stop"): raise ValueError()
            content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip() or len(content) > 64000: raise ValueError()
        return {"message": {"role": "assistant", "content": content},
                "prompt_eval_count": usage.get("input_tokens", usage.get("prompt_tokens", 0)),
                "eval_count": usage.get("output_tokens", usage.get("completion_tokens", 0))}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        raise ValueError("Модель вернула отказ, неполный или некорректный ответ") from None
