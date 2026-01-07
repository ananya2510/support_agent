import os
from typing import List, Dict
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))

class LLMError(RuntimeError):
    pass

def call_llm(messages: List[Dict[str, str]]) -> str:
    """
    Call Gemini 2.5 Flash model with the provided messages.
    
    Args:
        messages: List of message dicts with 'role' and 'content' keys.
                 Roles can be 'system', 'user', or 'assistant'.
    
    Returns:
        The model's response as a string.
    
    Raises:
        LLMError: If the API call fails or API key is missing.
    """
    if not GEMINI_API_KEY:
        raise LLMError("GEMINI_API_KEY environment variable is not set. Please set it in your .env file.")
    
    try:
        # Configure the API
        genai.configure(api_key=GEMINI_API_KEY)
        
        # Separate system messages from conversation messages
        system_parts = []
        conversation_history = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                system_parts.append(content)
            elif role == "user":
                conversation_history.append({"role": "user", "parts": [content]})
            elif role == "assistant":
                conversation_history.append({"role": "model", "parts": [content]})
        
        # Combine all system messages into a single instruction
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        
        # Initialize the model with system instruction
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=system_instruction
        )
        
        # Configure generation parameters
        generation_config = genai.types.GenerationConfig(
            temperature=0.2,
        )
        
        # Handle conversation history
        if len(conversation_history) == 0:
            raise LLMError("No user messages found in the conversation")
        
        if len(conversation_history) == 1 and conversation_history[0]["role"] == "user":
            # Single user message - use generate_content
            response = model.generate_content(
                conversation_history[0]["parts"][0],
                generation_config=generation_config
            )
        else:
            # Multi-turn conversation - use chat
            # Separate history from the last message
            history = conversation_history[:-1]
            last_message = conversation_history[-1]["parts"][0]
            
            # Start chat with history
            chat = model.start_chat(history=history)
            response = chat.send_message(
                last_message,
                generation_config=generation_config
            )
        
        return response.text
    
    except Exception as e:
        raise LLMError(f"Failed to call Gemini API: {e}") from e

