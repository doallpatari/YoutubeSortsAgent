from services.agent_service import run_agent
from services.tool_service import generate_tts, fetch_api, file_processor, process_video
from loguru import logger

def process_job(message: str, voice: bool, upload: bool = False):
    logger.info(f"Starting process_job for message: '{message}' with voice={voice}, upload={upload}")
    
    # Step 1: AI response
    logger.debug("Calling run_agent to get AI plan...")
    plan = run_agent(message)
    
    text_resp = plan.get("text", str(plan)) if isinstance(plan, dict) else str(plan)
    tool_requested = plan.get("tool") if isinstance(plan, dict) else None

    result = {
        "response": text_resp
    }

    if tool_requested:
        logger.info(f"Agent decided to request the tool: '{tool_requested}'")
        result["tool_used"] = tool_requested
    else:
        logger.info("Agent did not request any special tools.")

    # Step 2: Tool Execution layer
    logger.debug("Entering Step 2: Tool Execution Layer")
    
    # Handle TTS Tool
    if tool_requested == "tts" or voice:
        logger.info("Executing TTS generation...")
        audio_file = generate_tts(text_resp)
        result["audio_file"] = audio_file
        logger.success(f"TTS generated locally at file: {audio_file}")

    tool_args = plan.get("tool_args", {}) if isinstance(plan, dict) else {}
    file_path = tool_args.get("file_path")
    
    # Handle File Processor Tool
    if tool_requested == "file_processor":
        if file_path:
            logger.info(f"Executing File Processor tool for: {file_path}")
            file_result = file_processor(file_path)
            result["file_content"] = file_result
            logger.success("File processed successfully.")
        else:
            msg = "Error: No file_path provided by agent."
            logger.error(msg)
            result["file_content"] = msg

    # Handle API Fetch Tool
    if tool_requested == "api_fetch":
        url = tool_args.get("url")
        if url:
            logger.info(f"Executing API Fetch tool for URL: {url}")
            api_result = fetch_api(url)
            result["api_response"] = api_result
            logger.success(f"API data fetched successfully from {url}")
        else:
            msg = "Error: No url provided by agent for api_fetch."
            logger.error(msg)
            result["api_response"] = {"error": msg}

    # Handle Crew Orchestration Tool
    if tool_requested == "crew":
        topic = tool_args.get("topic", message)
        files = tool_args.get("file_path")
        logger.info(f"Executing Crew Orchestration for topic: '{topic}'")
        try:
            from services.crew_service import run_crew_sync
            crew_result = run_crew_sync(topic, files)
            result["crew_output"] = crew_result
            logger.success("Crew orchestration completed successfully.")
        except Exception as e:
            msg = f"Crew orchestration failed: {e}"
            logger.error(msg)
            result["crew_output"] = msg

    # Handle Video Processor Tool
    if tool_requested == "video_processor":
        if file_path:
            import os
            from pathlib import Path
            from services.tool_service import process_video, render_video_clip
            from concurrent.futures import ThreadPoolExecutor, as_completed
            
            target_files = []
            if os.path.isdir(file_path):
                logger.info(f"Directory detected. Scanning for video files in {file_path}")
                extensions = {".mp4", ".mkv", ".mov", ".avi"}
                for root, _, files in os.walk(file_path):
                    for f in files:
                        if Path(f).suffix.lower() in extensions:
                            target_files.append(os.path.join(root, f))
            elif os.path.isfile(file_path):
                target_files.append(file_path)
                
            if not target_files:
                msg = f"Error: No valid video files found at {file_path}"
                logger.error(msg)
                result["video_metadata_report"] = msg
            else:
                all_reports = []
                all_rendered = []
                
                # Process videos sequentially — finish all clips from one before moving to next
                for vi, video_file in enumerate(target_files):
                    logger.info(f"[{vi+1}/{len(target_files)}] Processing Video: {os.path.basename(video_file)}")
                    try:
                        video_report, timelines_struct = process_video(video_file)
                        
                        local_rendered = []
                        if timelines_struct and "significant_timelines" in timelines_struct:
                            timelines = timelines_struct["significant_timelines"]
                            
                            # Create a subfolder for this video's clips inside output/
                            video_name = os.path.splitext(os.path.basename(video_file))[0]
                            output_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
                            video_output_dir = os.path.join(output_base, video_name)
                            os.makedirs(video_output_dir, exist_ok=True)
                            
                            # Render clips — max 2 concurrent, rest queued to prevent OOM
                            total = len(timelines)
                            logger.info(f"[{vi+1}/{len(target_files)}] Rendering {total} clips (max 2 concurrent)...")
                            
                            from concurrent.futures import ThreadPoolExecutor as RenderPool, as_completed as render_done
                            
                            def _render_one(idx, tl):
                                logger.info(f"[Render {idx+1}/{total}] {os.path.basename(video_file)}...")
                                return render_video_clip(video_file, tl, output_dir=video_output_dir)
                            
                            with RenderPool(max_workers=2) as render_executor:
                                futures = {render_executor.submit(_render_one, i, tl): i for i, tl in enumerate(timelines)}
                                for future in render_done(futures):
                                    try:
                                        out_path = future.result()
                                        local_rendered.append(out_path)
                                        
                                        # Auto-upload as Shorts if configured
                                        if upload:
                                            try:
                                                from services.youtube_service import upload_short
                                                # We use the title from the clip filename or timeline
                                                tl_idx = futures[future]
                                                c_title = timelines[tl_idx].get("caption_title", "Viral Clip")
                                                c_desc = timelines[tl_idx].get("commentary", "")
                                                
                                                yt_url = upload_short(
                                                    file_path=out_path,
                                                    title=c_title,
                                                    description=c_desc,
                                                    privacy_status="private"  # Keep private initially for user safety
                                                )
                                                if yt_url:
                                                    logger.success(f"[{c_title}] uploaded to YouTube => {yt_url}")
                                            except Exception as ye:
                                                logger.warning(f"YouTube upload failed or skipped: {ye}")
                                        else:
                                            logger.info(f"Upload flag is false, skipping YouTube upload for {out_path}.")
                                            
                                    except Exception as e:
                                        logger.error(f"[Render] Clip failed: {e}")
                        
                        all_reports.append(video_report)
                        all_rendered.extend(local_rendered)
                        logger.success(f"[{vi+1}/{len(target_files)}] Finished {os.path.basename(video_file)} — {len(local_rendered)} clips rendered.")
                            
                    except Exception as e:
                        logger.error(f"[{vi+1}/{len(target_files)}] Failed: {video_file}: {e}")
                        all_reports.append(f"Error processing {video_file}: {e}")
                
                result["video_metadata_report"] = "\n---\n".join(all_reports) if all_reports else "No reports generated."
                result["rendered_clips"] = all_rendered
                logger.success(f"Processed {len(target_files)} videos sequentially. Generated {len(all_rendered)} clips total.")
        else:
            msg = "Error: No file_path provided by agent for video processing."
            logger.error(msg)
            result["video_metadata_report"] = msg

    logger.debug(f"Final resolved result keys: {list(result.keys())}")
    return result