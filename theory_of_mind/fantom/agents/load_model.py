# Patched: the agents are imported inside their branch, so only the libraries of
# the model being run have to be installed. Added the claude-code/ models.

def load_model(model_name, **kwargs):
    if model_name.startswith("claude-code/"):
        from .claude_code import ClaudeCodeAgent
        model = ClaudeCodeAgent({'model': model_name.removeprefix("claude-code/"), **kwargs})
    elif model_name.startswith("text-"):
        from .gpt import GPT3BaseAgent
        model = GPT3BaseAgent({'engine': model_name, 'temperature': 0, 'top_p': 1.0, 'frequency_penalty': 0.0, 'presence_penalty': 0.0})
    elif model_name.startswith("gpt-"):
        from .gpt import AsyncConversationalGPTBaseAgent
        model = AsyncConversationalGPTBaseAgent({'model': model_name, 'temperature': 0, 'top_p': 1.0, 'frequency_penalty': 0.0, 'presence_penalty': 0.0})
    elif model_name.startswith('gemini-'):
        from .gemini import AsyncGeminiAgent
        model = AsyncGeminiAgent({'model': model_name, 'temperature': 0, 'max_tokens': 256})
    elif model_name.startswith('claude-'):
        from .claude import AsyncClaudeAgent
        model = AsyncClaudeAgent({'model': model_name, **kwargs})
    elif model_name in ["meta-llama/Llama-3-70b-chat-hf-tg", "meta-llama/Llama-3-8b-chat-hf-tg"]:
        from .together_ai import AsyncLlama3Agent
        model = AsyncLlama3Agent({'model': model_name, 'temperature': 0, 'max_tokens': 256, **kwargs})
    elif model_name.endswith('-tg'):
        from .together_ai import AsyncTogetherAIAgent
        model = AsyncTogetherAIAgent({'model': model_name.removesuffix("-tg"), 'temperature': 0, 'max_tokens': 128, **kwargs})
    elif model_name.startswith('zephyr'):
        from .huggingface import ZephyrAgent
        model = ZephyrAgent(**kwargs)
    else:
        raise NotImplementedError

    return model
