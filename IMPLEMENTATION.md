# AI Agent Backend — Implementation & Architecture Flow

This document outlines the current state, architecture flow, and achieved goals of the **Local AI Agent System**. It serves as a living blueprint of how the entire pipeline functions from user request to multimodal AI execution.

---

## 🏗 High-Level Architecture Flow

The system operates as a recursive, brain-driven API backend. When a REST request drops in, a Local Large Language Model (Llama 3) acts as the central router, determining which tools it needs to fulfill the user's intent. It remembers past conversations via ChromaDB and can delegate complex tasks to a multi-agent crew.

```mermaid
graph TD
    User([User]) -->|POST /process| API[FastAPI Layer]
    API --> Job[Job Service Workflow]
    Job --> Agent[Agent Service Brain]
    
    subgraph Core AI Intelligence
    Memory[(ChromaDB Memory)] -->|Recalled Context| Agent
    Agent -->|Prompt & Extract| Llama3[(Ollama: Llama 3)]
    Llama3 -->|Returns JSON Plan| Agent
    Agent -->|Store Exchange| Memory
    end

    Agent -->|Extracted plan & tools| Job

    subgraph Tool Execution Layer
    Job -->|If "tts"| TTS[TTS Service]
    Job -->|If "api_fetch"| API_TOOL[API Tool]
    Job -->|If "file_processor"| File[Syntax/Text Processor]
    Job -->|If "video_processor"| Video[Video & Vision Pipeline]
    Job -->|If "crew"| Crew[Crew Orchestration]
    end
    
    subgraph Multimodal Vision Pipeline
    Video -->|Parallel ThreadPool| Workers[3x Worker Threads]
    Workers -->|MoviePy Extraction| Frame[Extract Frame + Audio]
    Frame -->|Base64 Encoding| Encoder[Pillow JPEG]
    Encoder -->|Image + Prompt| LlaVA[(Ollama: LlaVA)]
    Frame -->|Audio Slice| Whisper[(OpenAI Whisper)]
    end

    subgraph Crew Orchestration
    Crew -->|Research| Researcher[Researcher Agent]
    Crew -->|Writing| Writer[Writer Agent]
    Researcher --> CrewOut[Combined Output]
    Writer --> CrewOut
    end

    subgraph Batch Processing
    Video -->|Directory Input| Batch[Parallel Batch Engine]
    Batch -->|ThreadPool max_workers=2| Video
    end

    TTS --> Response[Aggregated Output]
    File --> Response
    API_TOOL --> Response
    LlaVA --> Response
    Whisper --> Response
    CrewOut --> Response
    
    Response -->|Final JSON Payload| API
    API --> User
```

---

## 🎯 Goals Achieved

We successfully transformed a basic script design into a fully autonomous, dynamic tool-using agent capable of true multimodal reasoning entirely locally!

### 1. Robust Core Networking (`main.py` & `routes`)
- **Implemented FastAPI Server:** Successfully bound the `uvicorn` web server into the native `main.py` script so that it handles runtime independently.
- **Dynamic Routing:** API accepts simple standard text parameters and intelligently routes the background workflow without crashing.
- **Startup Cleanup:** Automatically removes stale temporary audio files on server boot.
- **Output Directory:** All generated clips and audio are organized in the `output/` directory.

### 2. Autonomous Local Brain (`agent_service.py` & `llm_service.py`)
- **JSON Structure Forcing:** Prompted the local `llama3` model to dynamically deduce user intent and lock its outputs to a strict, executable JSON format.
- **Fail-safe Parsing:** Implemented markdown stripping so that anomalous formatting from the LLM does not crash the system.
- **Intense Debug Tracing:** Embedded `loguru` everywhere! Developers now trace exact agent deductions without needing an IDE debugger attached.

### 3. Comprehensive Tool Ecosystem (`tool_service.py` & `job_service.py`)
We built a generalized `tool_service` hook system, decoupling tool execution from the AI. The Agent simply *requests* tools, and the `job_service` *executes* them.

- ✅ **Text-to-Speech (TTS):** Intercepts outputs and encodes spoken `.mp3` files via edge-tts (with Coqui TTS fallback). Error-handled aggressively to bypass Windows C++ DLL (`torch`) collisions during development.
- ✅ **API Extractor:** Fully wired `api_fetch` tool allowing the agent to fetch URL properties and return structured JSON data.
- ✅ **File IO:** Dynamic ability to read and write pure text files based on exact filepaths provided by Llama 3 inference.

### 4. Multimodal Video Intelligence (The Highlight)
We successfully broke the barrier of Llama 3's text-only capabilities by introducing **LlaVA Integration!**

- **Audio/Visual Decoding:** The agent intelligently detects if a user is referencing a `.mp4`, `.mkv`, or `.avi` file.
- **Frame Targeting:** Uses `moviepy` to extract 15 frames across the video timeline with multithreaded worker pools.
- **Vision Inference:** Intercepts raw NumPy frames, dynamically converts to `JPEG Base64` strings in-memory via `Pillow`, and routes directly to Ollama's `llava` model.
- **Whisper Transcription:** Extracts 15-second audio slices around each frame and transcribes dialogue via OpenAI Whisper.
- **Combined Intelligence:** LlaVA vision descriptions + Whisper transcripts are combined and fed to Llama 3 for viral clip extraction.

### 5. Massively Parallel Processing Engine
- **Frame-Level Threading:** `ThreadPoolExecutor(max_workers=3)` inside `tool_service.py` processes 15 timestamps simultaneously with thread-safe I/O locking.
- **Batch-Level Threading:** `ThreadPoolExecutor(max_workers=2)` inside `job_service.py` processes entire directories of video files in parallel.
- **Chronological Reconstruction:** Results are sorted back into timeline order after parallel completion.

### 6. Vector Database Memory (`memory_service.py`)
- **ChromaDB Integration:** Persistent on-disk vector store that embeds every user/agent exchange.
- **Context Recall:** Before each prompt, the most relevant past interactions are recalled and injected into the agent's context window.
- **Smart Embedding:** Uses ChromaDB's built-in embedding function — no external API required.

### 7. Crew Orchestration (`crew_service.py`)
- **Multi-Agent Pipeline:** CrewAI orchestration with a Researcher agent and a Script Writer agent.
- **Llama 3 Powered:** Both agents use the local `llama3` model via LangChain's Ollama integration.
- **Tool-Accessible:** The main agent can trigger crew orchestration via the `"crew"` tool for complex research tasks.

---

## 🚀 How Data Moves (Example Flow)

If a user sends:
> `"message": "Analyze The.Bad.Guys.Breaking.In.S01E01.mkv"`

1. **Memory Recall:** ChromaDB searches for relevant past interactions about this show.
2. **Agent Parse:** Llama 3 observes the `.mkv` extension and decides: `"tool": "video_processor"`.
3. **Tool Dispatch:** `job_service.py` calls `process_video(filepath)`. 
4. **Parallel Extraction:** 15 worker threads extract frames + audio slices simultaneously (3 at a time).
5. **Agent Vision:** LlaVA receives each frame → *"I see a group of friends laughing and driving..."*
6. **Audio Transcription:** Whisper transcribes: *"Come on, let's get out of here before they see us!"*
7. **Viral Clip Generation:** Llama 3 identifies 7+ epic timelines and generates narration scripts.
8. **Video Rendering:** Each clip is rendered with TTS voiceover, ducked audio, and burned-in subtitles.
9. **Memory Store:** The entire exchange is embedded and persisted for future context.
10. **Final Aggregation:** JSON response contains metadata report, rendered clip paths, and AI commentary.

---

## 🗺️ Next Steps & Future Enhancements

* **Frontend Dashboard:** Build a React/Next.js web interface for real-time job monitoring, clip preview, and batch management.
* **Streaming Responses:** Add WebSocket support for real-time progress updates during long video processing jobs.
* **Custom Voice Cloning:** Integrate voice cloning models for branded narrator voices on generated clips.
* **Social Media Auto-Upload:** Direct API integration with YouTube Shorts, TikTok, and Instagram Reels for one-click publishing.
