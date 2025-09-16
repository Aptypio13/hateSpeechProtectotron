from transformers import AutoTokenizer


def split_text_by_tokens(text: str, max_tokens: int = 500):
    """
    Splits a text into chunks based on a maximum token count using a llm tokenizer.
    """
    # Use a tokenizer from a BERT-based model (like RoBERTa)
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    # Encode the text to get token IDs
    tokens = tokenizer.encode(text, add_special_tokens=False)

    chunks = []
    # Loop through the tokens in chunks of max_tokens size
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)

    return chunks