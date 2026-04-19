# services/crew_service.py
"""
Crew Orchestration Service
===========================
Uses CrewAI to orchestrate multiple specialized AI agents for complex
research and creative tasks. The Researcher agent extracts insights
while the Writer agent generates engaging content.
"""

from loguru import logger
import asyncio

def run_crew_sync(topic, files=None):
    """Synchronously runs the CrewAI multi-agent pipeline."""
    logger.info(f"Initializing Crew orchestration for topic: '{topic}'")
    try:
        from crewai import Agent, Task, Crew
        from langchain_community.llms import Ollama
    except ImportError as e:
        logger.error(f"CrewAI or LangChain dependencies not installed: {e}")
        return f"Crew orchestration unavailable: {e}"

    llm = Ollama(model="llama3")

    researcher = Agent(
        role="Researcher",
        goal=f"Extract deep insights and key facts about: {topic}",
        backstory="You are an expert researcher who digs deep into topics and extracts actionable intelligence.",
        llm=llm,
        verbose=True
    )

    writer = Agent(
        role="Script Writer",
        goal="Write an engaging, viral-ready short-form script based on research findings",
        backstory="You are a masterful storyteller who transforms raw research into captivating narratives.",
        llm=llm,
        verbose=True
    )

    file_context = f" Reference files: {files}" if files else ""
    
    research_task = Task(
        description=f"Thoroughly analyze the topic '{topic}'.{file_context} Extract key insights, interesting angles, and viral-worthy facts.",
        agent=researcher,
        expected_output="A detailed research brief with key findings, insights, and interesting angles."
    )

    script_task = Task(
        description="Using the research findings, generate a 60-second viral script with hooks, dramatic pacing, and a strong call-to-action.",
        agent=writer,
        expected_output="A polished 60-second viral script with clear structure and engaging narrative."
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, script_task],
        verbose=True
    )

    try:
        result = crew.kickoff()
        logger.success(f"Crew orchestration completed successfully for topic: '{topic}'")
        return str(result)
    except Exception as e:
        logger.error(f"Crew orchestration failed: {e}")
        return f"Crew execution error: {e}"


# Async wrapper for use in async contexts
async def run_agents(files, topic):
    """Async wrapper around the synchronous crew pipeline."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, run_crew_sync, topic, files
    )
    return result