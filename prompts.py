SAMPLE_TEXT = """
Scientists have discovered that regular exercise not only improves physical health but also
significantly boosts mental well-being. Studies show that just 30 minutes of moderate activity
per day can reduce symptoms of depression and anxiety by up to 48%. The effect is linked to
increased production of endorphins and neuroplasticity — the brain's ability to reorganize itself.
"""

SAMPLE_QUESTION = "What is the main benefit of regular exercise according to the passage?"

TASKS = {
    "summarization": {
        "input": SAMPLE_TEXT,
        "variants": [
            "Summarize the following text:\n\n{input}",
            "Give me a brief summary of this passage:\n\n{input}",
            "TL;DR the text below in one sentence:\n\n{input}",
            "What are the key points of the following? Be concise:\n\n{input}",
            "You are a helpful assistant. Please provide a short summary of the text:\n\n{input}",
        ]
    },
    "sentiment": {
        "input": SAMPLE_TEXT,
        "variants": [
            "Is the following text positive, negative, or neutral? Answer in one word:\n\n{input}",
            "Classify the sentiment of this passage (positive/negative/neutral):\n\n{input}",
            "How does this text feel emotionally? Respond with: positive, negative, or neutral:\n\n{input}",
            "What is the overall tone of the following passage?\n\n{input}",
            "Analyze the sentiment: does this text convey a positive, negative, or neutral message?\n\n{input}",
        ]
    },
    "qa": {
        "input": SAMPLE_TEXT,
        "question": SAMPLE_QUESTION,
        "variants": [
            "{question}\n\n{input}",
            "Please answer the following question based on the passage below.\nQuestion: {question}\nPassage: {input}",
            "Read the passage and answer briefly.\nPassage: {input}\nQuestion: {question}",
            "Based on the text, answer this question in one sentence: {question}\n\nText: {input}",
            "You are a reading comprehension assistant. Answer accurately and concisely.\nContext: {input}\nQ: {question}",
        ]
    }
}

VARIANT_LABELS = {
    "summarization": ["Direct", "Friendly ask", "TL;DR", "Key points", "System-primed"],
    "sentiment":     ["One-word ask", "Classify",  "Emotional feel", "Tone ask", "Analyze"],
    "qa":            ["Raw Q+P",  "Formal Q&A", "Read then answer", "One-sentence", "System-primed"],
}