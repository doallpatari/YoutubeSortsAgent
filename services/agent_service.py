from services.llm_service import ask_llm
import json
from loguru import logger

# Import memory service if available
try:
    from services.memory_service import store_memory, recall_memory
    logger.debug("Memory service imported successfully.")
except (ImportError, Exception) as e:
    logger.warning(f"Memory service failed to load. Long-term memory disabled. {e}")
    store_memory = None
    recall_memory = None

def run_agent(user_input: str) -> dict:
    logger.debug(f"Agent triggered with user_input: '{user_input}'")

    # Recall relevant past memories if memory service is available
    memory_context = ""
    if recall_memory:
        try:
            memory_context = recall_memory(user_input, top_k=3)
            if memory_context:
                logger.info(f"Injecting {memory_context.count('[Memory')} recalled memories into agent context.")
        except Exception as e:
            logger.warning(f"Memory recall failed: {e}")

    memory_block = ""
    if memory_context:
        memory_block = f"\nRelevant context from previous conversations:\n{memory_context}\n"

    prompt = f"""You are a tool-routing AI agent. You have powerful external tools that handle tasks for you. You NEVER say "I cannot" — you ALWAYS delegate to the correct tool.

CRITICAL RULES:
- If the user mentions ANY file path containing .mp4, .mkv, .avi, or .mov — you MUST set "tool" to "video_processor" and put the EXACT file path in tool_args.file_path. You DO have the ability to analyze videos through your video_processor tool.
- If the user mentions a folder/directory path containing videos — you MUST set "tool" to "video_processor" and put the directory path in tool_args.file_path.
- If the user asks to read or write a text file — set "tool" to "file_processor" and put the path in tool_args.file_path.
- If the user asks to fetch data from a URL — set "tool" to "api_fetch" and put the URL in tool_args.url.
- If the user asks to generate speech/audio — set "tool" to "tts".
- If the user has a complex research task — set "tool" to "crew" and put the topic in tool_args.topic.
- If no tool is needed — set "tool" to null.

Your "text" field should contain a brief, helpful response acknowledging what you are doing.
{memory_block}
User Query: {user_input}"""
    
    # Load Structured Output JSON Schema dynamically from config file
    import os
    schema_path = os.path.join(os.path.dirname(__file__), "..", "agent_schema.json")
    try:
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load schema JSON from {schema_path}: {e}")
        schema = None

    logger.trace(f"Generated prompt for LLM:\n{prompt}")
    response_text = ask_llm(prompt, format_schema=schema)
    logger.debug(f"Raw response received from LLM: {response_text}")
    
    try:
        # Clean up markdown if LLM adds it
        cleaned = response_text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        
        cleaned = cleaned.strip()
        plan = json.loads(cleaned)
        
        # Normalize tool value: Llama 3 often returns "none"/"null" strings instead of actual null
        tool_val = plan.get("tool")
        if isinstance(tool_val, str) and tool_val.lower() in ("none", "null", ""):
            plan["tool"] = None
        
        logger.info(f"Agent successfully extracted execution plan: {plan}")
    except Exception as e:
        logger.error(f"Failed to parse LLM response into JSON. Error: {e}")
        # Fallback if invalid JSON
        plan = {"text": response_text, "tool": None}
        logger.warning(f"Returning fallback plan: {plan}")

    # Store this exchange in long-term memory
    if store_memory:
        try:
            agent_text = plan.get("text", str(plan)) if isinstance(plan, dict) else str(plan)
            store_memory(user_input, agent_text)
        except Exception as e:
            logger.warning(f"Failed to store memory: {e}")

    return plan