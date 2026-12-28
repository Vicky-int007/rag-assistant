import time
from typing import List, Dict, Any, Tuple
from logger import logger, RequestTimer, log_metric
from config import settings


class GenerationService:
    """
    Coordinates LLM generation, prompting, confidence thresholds, and hallucination guardrails.
    Supports Gemini, Anthropic (Claude), OpenAI, and Mock local generation for testing.
    """
    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()
        self.gemini_client = None
        self.gemini_sdk = None  # 'google-genai' or 'google-generativeai'
        self.anthropic_client = None
        self.openai_client = None

        if self.provider == "gemini" and settings.GEMINI_API_KEY:
            try:
                from google import genai
                self.gemini_client = genai.Client(api_key=settings.GEMINI_API_KEY)
                self.gemini_sdk = "google-genai"
            except ImportError:
                try:
                    import google.generativeai as genai_legacy
                    if hasattr(genai_legacy, "GenerativeModel"):
                        genai_legacy.configure(api_key=settings.GEMINI_API_KEY)
                        self.gemini_client = genai_legacy.GenerativeModel(settings.GEMINI_MODEL)
                        self.gemini_sdk = "google-generativeai"
                    else:
                        raise ImportError("Installed google-generativeai is too old")
                except ImportError:
                    # Works on any Python version (including 3.8) via standard REST API
                    self.gemini_client = "rest"
                    self.gemini_sdk = "rest"
                    logger.info(f"Using Gemini REST API fallback (model={settings.GEMINI_MODEL}).")
        elif self.provider == "anthropic" and settings.ANTHROPIC_API_KEY:
            try:
                import anthropic
                self.anthropic_client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
            except ImportError:
                logger.warning("Package 'anthropic' is not installed. Falling back to 'mock' mode.")
                self.provider = "mock"
        elif self.provider == "openai" and settings.OPENAI_API_KEY:
            try:
                import openai
                self.openai_client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            except ImportError:
                logger.warning("Package 'openai' is not installed. Falling back to 'mock' mode.")
                self.provider = "mock"
        else:
            if self.provider != "mock":
                logger.warning(f"Requested LLM provider '{self.provider}' but missing API key. Falling back to 'mock' mode.")
                self.provider = "mock"

    def build_prompt(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Constructs a structured prompt template injecting retrieved chunks.
        Applies strong systemic guardrails against hallucinations.
        """
        context_str = ""
        for idx, chunk in enumerate(context_chunks):
            meta = chunk.get("metadata", {})
            source = meta.get("source_doc", "Unknown")
            page = meta.get("page_number", "N/A")
            section = meta.get("section", "N/A")
            context_str += f"--- CONTEXT BLOCK {idx+1} (Source: {source}, Page: {page}, Section: {section}) ---\n"
            context_str += f"{chunk['text']}\n\n"

        prompt = f"""You are a precise internal knowledge assistant for querying company documents.
You are given a user query and relevant text blocks from the company's knowledge base.

Guidelines you MUST follow:
1. Answer the query CLEARLY and CONCISELY based ONLY on the provided Context Blocks below.
2. If the answer cannot be found or inferred from the provided context blocks, state EXACTLY:
   "I cannot find the answer in the provided documents."
3. Do not make up facts, guess, or incorporate external knowledge.
4. When stating a fact, add a citation pointing to the Source and Page (e.g. [source_doc.pdf, Page 3]).
5. If the context is empty or insufficient, do not attempt to answer.

Here is the context to use:
{context_str}

User Query: {query}

Provide your grounded, cited answer below:"""
        return prompt

    def generate_mock_response(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Simulates LLM response generation for offline testing and portfolio demos."""
        if not context_chunks:
            return "I cannot find the answer in the provided documents."

        logger.info("[MOCK-LLM] Synthesizing simulated response from context chunks...")
        time.sleep(1.0)

        main_chunk = context_chunks[0]
        meta = main_chunk.get("metadata", {})
        source = meta.get("source_doc", "doc.pdf")
        page = meta.get("page_number", 1)

        snippet = main_chunk["text"]
        sentences = snippet.split(".")
        response_text = ". ".join([s.strip() for s in sentences[:3] if s.strip()]) + "."

        return f"[Simulated LLM Response]\nBased on the document '{source}' (Page {page}), here is the relevant information: {response_text} [{source}, Page {page}]"

    def generate_response(self, query: str, retrieved_chunks: List[Tuple[Dict[str, Any], float]]) -> Dict[str, Any]:
        """
        Executes the generation step:
        1. Checks similarity scores against confidence threshold.
        2. Builds the prompt.
        3. Calls the designated LLM API.
        4. Monitors latency and errors.
        """
        if not retrieved_chunks:
            return {
                "answer": "I cannot find any documents relevant to your query.",
                "confidence_check": "FAILED (No chunks retrieved)",
                "max_similarity_score": 0.0,
                "context_used": []
            }

        max_score = retrieved_chunks[0][1]

        if max_score < settings.CONFIDENCE_THRESHOLD:
            logger.warning(f"Confidence score {max_score:.4f} below threshold {settings.CONFIDENCE_THRESHOLD}. Triggering fallback.")
            log_metric("confidence_fallback_triggered", 1, {"query": query, "max_score": max_score})
            return {
                "answer": "I'm sorry, but I couldn't find any relevant information in the uploaded documents to answer your question with sufficient confidence. (Confidence similarity score is too low)",
                "confidence_check": f"FAILED (Max score {max_score:.4f} < Threshold {settings.CONFIDENCE_THRESHOLD:.4f})",
                "max_similarity_score": max_score,
                "context_used": [chunk for chunk, _ in retrieved_chunks]
            }

        chunks = [chunk for chunk, _ in retrieved_chunks]
        prompt = self.build_prompt(query, chunks)

        start_time = time.perf_counter()
        answer = ""

        try:
            with RequestTimer("llm_generation", query=query):
                if self.provider == "gemini" and self.gemini_client:
                    logger.info(f"Calling Gemini API ({settings.GEMINI_MODEL}, sdk={self.gemini_sdk})...")
                    if self.gemini_sdk == "google-genai":
                        from google.genai import types
                        response = self.gemini_client.models.generate_content(
                            model=settings.GEMINI_MODEL,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                temperature=0.0,
                                max_output_tokens=1000,
                            ),
                        )
                        answer = response.text or "I cannot find the answer in the provided documents."
                    elif self.gemini_sdk == "rest":
                        import requests
                        url = (
                            f"https://generativelanguage.googleapis.com/v1beta/models/"
                            f"{settings.GEMINI_MODEL}:generateContent"
                        )
                        resp = requests.post(
                            url,
                            headers={
                                "Content-Type": "application/json",
                                "x-goog-api-key": settings.GEMINI_API_KEY,
                            },
                            json={
                                "contents": [{"parts": [{"text": prompt}]}],
                                "generationConfig": {
                                    "temperature": 0.0,
                                    "maxOutputTokens": 1000,
                                },
                            },
                            timeout=30,
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        candidates = data.get("candidates", [])
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            answer = "".join(p.get("text", "") for p in parts).strip()
                        else:
                            answer = "I cannot find the answer in the provided documents."
                        if not answer:
                            answer = "I cannot find the answer in the provided documents."
                    else:
                        response = self.gemini_client.generate_content(
                            prompt,
                            generation_config={
                                "temperature": 0.0,
                                "max_output_tokens": 1000,
                            },
                        )
                        answer = response.text or "I cannot find the answer in the provided documents."

                elif self.provider == "anthropic" and self.anthropic_client:
                    logger.info(f"Calling Anthropic Claude API ({settings.ANTHROPIC_MODEL})...")
                    message = self.anthropic_client.messages.create(
                        model=settings.ANTHROPIC_MODEL,
                        max_tokens=1000,
                        temperature=0.0,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    if isinstance(message.content, list):
                        answer = message.content[0].text
                    else:
                        answer = str(message.content)

                elif self.provider == "openai" and self.openai_client:
                    logger.info(f"Calling OpenAI Chat API ({settings.OPENAI_MODEL})...")
                    response = self.openai_client.chat.completions.create(
                        model=settings.OPENAI_MODEL,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=1000
                    )
                    answer = response.choices[0].message.content

                else:
                    answer = self.generate_mock_response(query, chunks)

            generation_time_ms = (time.perf_counter() - start_time) * 1000
            log_metric("llm_generation_time_ms", generation_time_ms, {"provider": self.provider})

            return {
                "answer": answer,
                "confidence_check": "PASSED",
                "max_similarity_score": max_score,
                "context_used": chunks
            }

        except Exception as e:
            logger.error(f"Error in LLM Generation stage: {e}", exc_info=True)
            log_metric("llm_generation_error", 1, {"provider": self.provider, "error": str(e)})

            return {
                "answer": "An error occurred during response generation. However, here is the context extracted from files:\n\n" + \
                          "\n\n".join([f"[{c['metadata']['source_doc']}, Page {c['metadata']['page_number']}]: {c['text']}" for c in chunks]),
                "confidence_check": "FAILED (API ERROR)",
                "max_similarity_score": max_score,
                "context_used": chunks
            }
