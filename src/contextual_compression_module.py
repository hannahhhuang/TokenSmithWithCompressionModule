
import subprocess
from .generator import resolve_llama_binary
from .config import QueryPlanConfig

LLAMA_CPP_PATH = resolve_llama_binary()


def run_local_inference(
    prompt: str,
    model_path: str,
    max_tokens: int,
    temperature: float = 0.5
) -> str:

    command = [
        LLAMA_CPP_PATH,
        "-m", model_path,
        "-n", str(max_tokens),
        "--temp", str(temperature),
        "--ctx-size", "2048",
    ]

    try:

        result = subprocess.run(
            command,
            input=prompt,
            text=True,
            capture_output=True,
            check=True,
            # timeout=30,
        )

        return result.stdout.strip()

    except subprocess.CalledProcessError as e:
        print(f"llama.cpp error: {e.stderr.strip()}")
        return "(ERROR: LLM inference failed)"
    except Exception as e:
        print(f"Inference execution failed: {e}")
        return "(ERROR: Inference execution failed)"


def compress_chunks(query: str, ranked_chunks: list, cfg: QueryPlanConfig) -> list:

    # print("LLAMA_CPP_PATH =", LLAMA_CPP_PATH)
    compressed_chunks = []

    COMPRESSION_PROMPT_TEMPLATE = (
        "You are an expert text filter. Your goal is to keep the original document's facts "
        "while removing all unnecessary text. Based on the question: '{query}', "
        "extract only the sentences and key facts that directly and explicitly relate to answering the question. "
        "Preserve specific numbers and original source text verbatim. "
        "Do not generate a summary or new sentences. Output only the extracted text."
        "\n\n--- DOCUMENT CHUNK ---\n{chunk}"
        "\n\n--- EXTRACTED RELEVANT TEXT ---\n"
    )

    for chunk in ranked_chunks:
        prompt = COMPRESSION_PROMPT_TEMPLATE.format(query=query, chunk=chunk)
        compressed_text = run_local_inference(
            prompt,
            model_path=cfg.compressor_model_path,
            max_tokens=cfg.compression_max_tokens,
            temperature=cfg.compression_temperature
        )
        # print(f"Compressed chunk: {compressed_text}...")

        if compressed_text and len(compressed_text.strip()) > 10 and not compressed_text.startswith("(ERROR:"):
            compressed_chunks.append(compressed_text.strip())
        else:
            print(
                f"Filtered out low-signal chunk or failed inference: {chunk[:40]}...")

    return compressed_chunks
