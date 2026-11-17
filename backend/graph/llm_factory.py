"""
LLM Factory for Demo 4.
Instantiates chat model instances based on settings (Groq, OpenAI, OpenRouter, Ollama, Custom OpenAI-Compatible).
"""

from langchain_core.language_models.chat_models import BaseChatModel
from config import settings


def get_chat_model(temperature: float = None, max_tokens: int = 1500) -> BaseChatModel:
    """Returns an initialized LangChain ChatModel instance with automatic fallbacks."""
    temp = temperature if temperature is not None else settings.AI_TEMPERATURE
    provider = (settings.AI_PROVIDER or "groq").lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        primary_model = settings.AI_DEFAULT_MODEL or "openai/gpt-oss-20b"
        main_llm = ChatGroq(
            model=primary_model,
            groq_api_key=settings.GROQ_API_KEY,
            temperature=temp,
            max_tokens=max_tokens,
        )

        # Fallbacks for gpt-oss models
        fallback_models = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
        fallbacks = [
            ChatGroq(
                model=m,
                groq_api_key=settings.GROQ_API_KEY,
                temperature=temp,
                max_tokens=max_tokens,
            )
            for m in fallback_models if m != primary_model
        ]

        return main_llm.with_fallbacks(fallbacks) if fallbacks else main_llm

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        
        primary_model = settings.AI_DEFAULT_MODEL or "gpt-4o"
        main_llm = ChatOpenAI(
            model=primary_model,
            openai_api_key=settings.OPENAI_API_KEY,
            temperature=temp,
            max_tokens=max_tokens,
            stream_usage=True,
        )
        return main_llm
        
    elif provider == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.AI_DEFAULT_MODEL,
            openai_api_key=settings.OPENROUTER_API_KEY,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=temp,
            max_tokens=max_tokens,
        )
        
    elif provider == "deepseek":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.AI_DEFAULT_MODEL or "deepseek-flash",
            openai_api_key=settings.DEEPSEEK_API_KEY,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=temp,
            max_tokens=max_tokens,
            stream_usage=True,  # token usage is reported even when the answer is streamed
        )

    elif provider == "custom_openai":
        # Any OpenAI-compatible server: Kaggle-hosted Ollama via Cloudflare tunnel,
        # LM Studio, vLLM, llama.cpp --server, Tabby ML, etc.
        from langchain_openai import ChatOpenAI
        base_url = settings.CUSTOM_OPENAI_BASE_URL
        if not base_url:
            raise ValueError(
                "CUSTOM_OPENAI_BASE_URL is not set. "
                "Add it to your .env file, e.g.:\n"
                "  CUSTOM_OPENAI_BASE_URL=https://cyber-legendary-steal-christopher.trycloudflare.com/v1"
            )
        api_key = settings.CUSTOM_OPENAI_API_KEY or "dummy"
        model = settings.AI_DEFAULT_MODEL or "qwen3.8-27b-uncensored-mtp"
        return ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            temperature=temp,
            max_tokens=max_tokens,
            stream_usage=True,
        )

    else:
        # Default fallback to Groq
        from langchain_groq import ChatGroq
        return ChatGroq(
            model="openai/gpt-oss-20b",
            groq_api_key=settings.GROQ_API_KEY,
            temperature=temp,
            max_tokens=max_tokens,
        )


def get_guard_model() -> BaseChatModel:
    """Returns a fast, deterministic model instance dedicated for security/content guardrail verification."""
    provider = (settings.AI_PROVIDER or "deepseek").lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        # Llama 3.1 8B Instant is optimized for low-latency guardrail checks (~150ms)
        return ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=settings.GROQ_API_KEY,
            temperature=0.0,
            max_tokens=100,
        )

    elif provider == "deepseek":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.AI_DEFAULT_MODEL or "deepseek-chat",
            openai_api_key=settings.DEEPSEEK_API_KEY,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0.0,
            max_tokens=100,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o-mini",
            openai_api_key=settings.OPENAI_API_KEY,
            temperature=0.0,
            max_tokens=100,
        )

    else:
        return get_chat_model(temperature=0.0, max_tokens=100)


