import httpx
import os
import threading
from loguru import logger

# Centralized output directory for generated files
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Centralized music directory
MUSIC_DIR = os.path.join(os.path.dirname(__file__), "..", "music")
os.makedirs(MUSIC_DIR, exist_ok=True)

# Import TTS if available
try:
    from services.tts_service import text_to_speech
    logger.debug("TTS service imported successfully.")
except (ImportError, OSError) as e:
    logger.warning(f"TTS service failed to load. {e}")
    text_to_speech = None

# Import MoviePy if available
try:
    from moviepy.editor import VideoFileClip
    logger.debug("MoviePy imported successfully.")
except (ImportError, Exception) as e:
    logger.warning(f"MoviePy failed to load. Video processing disabled. {e}")
    VideoFileClip = None

_whisper_model = None
_whisper_lock = threading.Lock()

def get_whisper_model():
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is not None:
            return _whisper_model
        try:
            import whisper
            import imageio_ffmpeg
            import os
            import shutil
            
            # Whisper strictly requires 'ffmpeg.exe' to be in the Windows PATH.
            # Since MoviePy installs its own version, it is usually renamed to 
            # something like 'ffmpeg-win32-v4.2.2.exe'. We copy it to 'ffmpeg.exe'.
            exe_path = imageio_ffmpeg.get_ffmpeg_exe()
            ffmpeg_dir = os.path.dirname(exe_path)
            target_exe = os.path.join(ffmpeg_dir, "ffmpeg.exe")
            
            if not os.path.exists(target_exe) and exe_path != target_exe:
                try:
                    shutil.copy(exe_path, target_exe)
                except Exception as e:
                    logger.warning(f"Could not copy ffmpeg.exe: {e}")
                    
            if ffmpeg_dir not in os.environ["PATH"]:
                # Prepend to PATH so it finds this version first
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ["PATH"]

            logger.info("Loading Whisper 'base' model into memory... (This may take a moment)")
            _whisper_model = whisper.load_model("base")
            return _whisper_model
        except ImportError:
            logger.warning("openai-whisper is not installed. Audio cue transcription will be disabled.")
            return None

def generate_tts(text: str) -> str:
    """Converts text to speech using TTS service"""
    logger.trace(f"generate_tts called with text: '{text[:50]}...'")
    if text_to_speech:
        return text_to_speech(text)
    logger.error("Attempted to generate_tts but TTS service is not available.")
    return "TTS service is not available."

def fetch_api(url: str) -> dict:
    """Fetches data from an external API"""
    logger.debug(f"fetch_api called with url: {url}")
    try:
        response = httpx.get(url)
        response.raise_for_status()
        logger.info(f"Successfully fetched API response from {url}")
        return response.json()
    except Exception as e:
        logger.error(f"Failed to fetch API from url {url}. Error: {e}")
        return {"error": str(e)}

def file_processor(filepath: str, content: str = None) -> str:
    """Reads from or writes to a file"""
    logger.debug(f"file_processor called for filepath: '{filepath}' | writing: {bool(content)}")
    if content:
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            logger.info(f"Successfully wrote content to {filepath}")
            return f"File {filepath} written successfully."
        except Exception as e:
            logger.error(f"Error writing to file {filepath}: {e}")
            return f"Error writing to file: {e}"
    else:
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = f.read()
                logger.info(f"Successfully read data from {filepath}")
                return data
            except Exception as e:
                logger.error(f"Error reading from file {filepath}: {e}")
                return f"Error reading file: {e}"
        logger.warning(f"Requested file does not exist: {filepath}")
        return f"File {filepath} not found."

def process_video(filepath: str) -> str:
    """Extracts metadata from a video file and requests a visual description from LlaVA"""
    import base64
    import io
    try:
        from PIL import Image
    except ImportError:
        Image = None
    from services.llm_service import ask_vision_llm
    
    logger.debug(f"process_video called for filepath: '{filepath}'")
    if not VideoFileClip:
        logger.error("Attempted to process_video but moviepy is not available.")
        return "Video processing library (moviepy) is not available."
    
    if not os.path.exists(filepath):
        logger.warning(f"Requested video file does not exist: {filepath}")
        return f"Video File {filepath} not found."
        
    try:
        clip = VideoFileClip(filepath)
        duration = clip.duration
        fps = clip.fps
        size = clip.size
        has_audio = clip.audio is not None
        # Verify whisper
        w_model = get_whisper_model()
        
        import uuid
        # We will extract multiple frames to build a chronological timeline for LlaVA to analyze
        # Massive Multithreaded AI Extractor Logic
        num_segments = 15
        timestamps = [duration * (i / (num_segments + 1.0)) for i in range(1, num_segments + 1)]
        
        visual_analyses = []
        
        if Image is None:
            visual_analyses.append((0, "Visual analysis unavailable (Pillow not installed)."))
        else:
            import threading
            from concurrent.futures import ThreadPoolExecutor, as_completed
            
            io_lock = threading.Lock()
            
            def process_segment(t):
                # 1. Thread-safe frame extraction (only MoviePy clip access needs locking)
                with io_lock:
                    logger.info(f"Extracting video frame at timestamp {t:.2f}s")
                    frame_array = clip.get_frame(t)
                    
                # 2. Audio extraction via ffmpeg (standalone process, no lock needed)
                audio_transcript = "Audio cue disabled/unavailable."
                temp_audio_file = None
                if w_model and has_audio:
                    start_t = max(0, t - 7.5)
                    end_t = min(duration, t + 7.5)
                    try:
                        import subprocess
                        import imageio_ffmpeg
                        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                        temp_audio_file = f"temp_whisper_{uuid.uuid4().hex[:8]}.wav"
                        # Extract audio directly via ffmpeg — far more reliable than MoviePy for MKV
                        subprocess.run([
                            ffmpeg_exe, "-y",
                            "-ss", str(start_t),
                            "-to", str(end_t),
                            "-i", filepath,
                            "-vn",              # no video
                            "-acodec", "pcm_s16le",  # 16-bit PCM WAV
                            "-ar", "16000",     # 16kHz (what Whisper expects)
                            "-ac", "1",         # mono
                            temp_audio_file
                        ], capture_output=True, timeout=30)
                    except Exception as e:
                        logger.error(f"Failed extracting audio at {t}s: {e}")
                        temp_audio_file = None
                            
                # 2. Parallel Processing (Outside the lock)
                if temp_audio_file and os.path.exists(temp_audio_file):
                    try:
                        # Skip empty/corrupt wav files that crash Whisper with tensor reshape errors
                        file_size = os.path.getsize(temp_audio_file)
                        if file_size < 1024:
                            logger.warning(f"[{t:.2f}s] Audio file too small ({file_size} bytes), skipping Whisper.")
                            audio_transcript = "[Silence / Audio Too Short]"
                        else:
                            try:
                                logger.info(f"[{t:.2f}s] Transcribing whisper snippet sequentially...")
                                with _whisper_lock:
                                    res = w_model.transcribe(temp_audio_file)
                                if res["text"].strip():
                                    audio_transcript = res["text"].strip()
                                else:
                                    audio_transcript = "[Silence / No Dialogue Detected]"
                            except Exception as e:
                                logger.error(f"Whisper inference failed for {t}s: {e}")
                                audio_transcript = "[Audio transcription unavailable]"
                    finally:
                        try:
                            if os.path.exists(temp_audio_file):
                                os.remove(temp_audio_file)
                        except:
                            pass
                
                # --- Vision Decoding ---
                img = Image.fromarray(frame_array)
                buffered = io.BytesIO()
                img.save(buffered, format="JPEG")
                b64_string = base64.b64encode(buffered.getvalue()).decode("utf-8")
                
                logger.info(f"[{t:.2f}s] Requesting LlaVA scene analysis concurrently...")
                prompt = f"This is a frame captured at precisely {t:.2f} seconds into the TV episode. Describe what you see in extreme detail, what action is taking place, and any notable elements."
                analysis = ask_vision_llm(prompt, b64_string)
                
                return (t, f"Timestamp [{t:.2f}s]:\nVisual Cue: {analysis}\nAudio Transcript: {audio_transcript}\n")

            # Fire off ThreadPool Queue
            logger.info("Initializing high-velocity simultaneous parallel thread engine (max_workers=3)...")
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = {executor.submit(process_segment, t): t for t in timestamps}
                for future in as_completed(futures):
                    try:
                        res = future.result()
                        visual_analyses.append(res)
                    except Exception as e:
                        logger.error(f"Worker thread failed: {e}")
            
            # Reconstruct chronological integrity backwards since threads finish dynamically!
            visual_analyses.sort(key=lambda x: x[0])
            visual_analyses = [tup[1] for tup in visual_analyses]
            
        # Free up clip
        clip.close()

        timeline_report_text = "\n".join(visual_analyses)

        # Let Llama 3 read the LlaVA scenes and pick out the most epic commentary!
        import json
        from services.llm_service import ask_llm
        schema_path = os.path.join(os.path.dirname(__file__), "..", "video_schema.json")
        try:
            with open(schema_path, "r", encoding="utf-8") as f:
                v_schema = json.load(f)
        except Exception:
            v_schema = None

        logger.info("Sending LlaVA timeline to Llama 3 to generate structured commentary...")
        prompt = (
            "You are an expert, viral storyteller and narrator for video clips. Review the following chronological timeline of scenes from a television episode. "
            "Your task is to extract AT LEAST 7 completely distinct, highly monumental and epic timeline sequences for viral clips! \n"
            "1. For 'startTimestamp' and 'duration', output accurate numbers. \n"
            "2. For 'caption_title', invent an incredibly catchy, 3 to 6 word viral hook for this clip (e.g. 'He Did NOT Expect This'). \n"
            "3. For 'summary', provide a rich, narrative summary of the action. \n"
            "4. For 'commentary', you MUST creatively GENERATE an intense, captivating, and incredibly detailed pacing script (at least 350-400 words) that a narrator will speak in the background! Focus on intent, high drama, what characters are thinking, what led up to this, and what the stakes are! \n"
            "5. For 'subtitles', break your massive commentary script down into an array of short, punchy, timed subtitle strings so they can be overlaid on the video exactly as spoken. \n\n"
            "Make ABSOLUTELY SURE you output at least 7 highly engaging timelines within the JSON array.\n\n"
            f"--- LlaVA Video Timeline ---\n{timeline_report_text}"
        )
        final_struct_str = ask_llm(prompt, format_schema=v_schema)
        
        try:
            timelines_struct = json.loads(final_struct_str)
        except:
            timelines_struct = {"significant_timelines": []}

        report = (
            f"Video Metadata Report:\n"
            f"- Path: {filepath}\n"
            f"- Duration: {duration} seconds\n"
            f"- Output Dimensions: {size[0]}x{size[1]}\n"
            f"- Frames Per Second: {fps}\n"
            f"- Audio Track Present: {has_audio}"
        )
        logger.info(f"Successfully extracted video metadata and multi-frame visual timeline for {filepath}")
        
        # Return both the text report and the extracted struct!
        return report, timelines_struct
    except Exception as e:
        logger.error(f"Error processing video file {filepath}: {e}")
        return f"Error processing video: {e}", {}

def render_video_clip(filepath: str, timeline: dict, output_dir: str = None) -> str:
    """Renders the single viral clip extracted by the AI with synced subtitles and TTS ducked audio"""
    logger.info(f"Rendering subclip for timeline: {timeline.get('summary')}")
    try:
        from moviepy.editor import VideoFileClip, AudioFileClip, CompositeAudioClip
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        start_val = timeline.get("startTimestamp", 0)
        dur_val = timeline.get("duration", 10)
        start = float(str(start_val).replace('s', ''))
        dur = max(float(str(dur_val).replace('s', '')), 45)  # Enforce minimum 45 seconds
        
        # 1. Generate Voiceover Audio
        commentary = timeline.get("commentary", "No commentary provided.")
        tts_audio_path = generate_tts(commentary)
        
        # 2. Determine literal TTS duration to lock the video crop
        voice_clip = AudioFileClip(tts_audio_path)
        actual_dur = voice_clip.duration
        
        # 3. Extract Subclip — ensure at least 45 seconds
        base_clip = VideoFileClip(filepath)
        clip_end = min(start + max(actual_dur, 45), base_clip.duration)
        clip = base_clip.subclip(start, clip_end)
        
        # Smart audio ducking using native MoviePy segmentation (avoids numpy broadcasting bugs)
        if clip.audio is not None:
            voice_end = min(voice_clip.duration, clip.audio.duration)
            
            # Lower volume for the part where AI narrates
            ducked_part = clip.audio.subclip(0, voice_end).volumex(0.6)
            
            if voice_end < clip.audio.duration:
                from moviepy.editor import concatenate_audioclips
                # Increase volume for the rest of the clip
                normal_part = clip.audio.subclip(voice_end, clip.audio.duration).volumex(1.5)
                bg_audio = concatenate_audioclips([ducked_part, normal_part])
            else:
                bg_audio = ducked_part
        else:
            bg_audio = None
            
        # Loop background music at 9% volume
        import glob
        import random
        from moviepy.audio.fx.all import audio_loop
        
        music_files = glob.glob(os.path.join(MUSIC_DIR, "*.mp3")) + glob.glob(os.path.join(MUSIC_DIR, "*.wav"))
        bg_music_clip = None
        base_music = None
        
        if music_files:
            music_path = random.choice(music_files)
            try:
                base_music = AudioFileClip(music_path)
                
                # If the music track is longer than the video, grab a random snippet safely
                if base_music.duration > clip.duration:
                    # Provide an absolute 0.2s padding so it never rides the exact edge
                    max_start = max(0, base_music.duration - clip.duration - 0.2)
                    random_start = random.uniform(0, max_start)
                    
                    # Strictly bind the slice to stop at exact Track End to prevent float overflows
                    end_time = min(base_music.duration, random_start + clip.duration)
                    music_snippet = base_music.subclip(random_start, end_time)
                    
                    # Ensure it satisfies the full duration by patching micro-gaps with audio_loop
                    bg_music_clip = audio_loop(music_snippet, duration=clip.duration).volumex(0.09)
                    logger.info(f"Added safe random snippet ({random_start:.1f}s) of music from: {os.path.basename(music_path)} at 9% volume.")
                else:
                    # If the music track is shorter, loop it
                    bg_music_clip = audio_loop(base_music, duration=clip.duration).volumex(0.09)
                    logger.info(f"Looped background music from: {os.path.basename(music_path)} at 9% volume.")
                    
            except Exception as e:
                logger.warning(f"Could not load background music: {e}")

        # Combine all audio layers
        audio_layers = []
        if bg_audio:
            audio_layers.append(bg_audio)
        if bg_music_clip:
            audio_layers.append(bg_music_clip.set_start(0))
        # Add voiceover last so it's precisely placed
        audio_layers.append(voice_clip.set_start(0))
        
        final_audio = CompositeAudioClip(audio_layers)

        clip = clip.set_audio(final_audio)

        # 4. Auto-Crop to 9:16 Vertical (YouTube Shorts format)
        w, h = clip.size
        # To avoid division by zero
        if h > 0:
            target_ratio = 9.0 / 16.0
            current_ratio = w / h

            if current_ratio > target_ratio:
                # Video is too wide, crop the sides to focus on center
                new_w = int(h * target_ratio)
                clip = clip.crop(x_center=w/2, y_center=h/2, width=new_w, height=h)
            elif current_ratio < target_ratio:
                # Video is too tall, crop top/bottom
                new_h = int(w / target_ratio)
                clip = clip.crop(x_center=w/2, y_center=h/2, width=w, height=new_h)
            
        # 5. Burn In Subtitles using Pillow (ImageMagick Bypass)
        subtitles = timeline.get("subtitles", [])
        
        # Determine average subtitle duration
        total_voice_duration = voice_clip.duration
        sub_durations = []
        if subtitles:
            total_chars = sum(len(sub) for sub in subtitles)
            if total_chars == 0:
                sub_durations = [(sub, 0, 0) for sub in subtitles]
            else:
                current_time = 0.0
                for sub in subtitles:
                    chunk_dur = (len(sub) / total_chars) * total_voice_duration
                    sub_durations.append((sub, current_time, current_time + chunk_dur))
                    current_time += chunk_dur
        
        def add_subtitles(get_frame, t):
            """AI-styled subtitles: semi-transparent dark pill with white bold text."""
            frame = get_frame(t)
            # Find active subtitle
            active_sub = ""
            for sub, s_start, s_end in sub_durations:
                if s_start <= t <= s_end:
                    active_sub = sub
                    break
            
            if not active_sub:
                return frame
            
            img = Image.fromarray(frame).convert("RGBA")
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            
            # Dynamic Font Sizing: shrink the text until it fits within 90% of the screen width
            max_width = img.width * 0.90
            current_font_size = 46  # Starting large font size
            
            while True:
                try:
                    dynamic_font = ImageFont.truetype("arialbd.ttf", current_font_size)
                except IOError:
                    dynamic_font = ImageFont.load_default()
                    break
                    
                bbox = draw.textbbox((0, 0), active_sub, font=dynamic_font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                
                if tw <= max_width or current_font_size <= 16:
                    break
                current_font_size -= 2
            
            # Semi-transparent rounded pill background
            pad_x, pad_y = 30, 15
            pill_w = tw + pad_x * 2
            pill_h = th + pad_y * 2
            pill_x = (img.width - pill_w) // 2
            pill_y = int(img.height * 0.82)
            
            draw.rounded_rectangle(
                [pill_x, pill_y, pill_x + pill_w, pill_y + pill_h],
                radius=20,
                fill=(0, 0, 0, 180)
            )
            
            # White bold text centered inside the pill
            tx = pill_x + pad_x
            ty = pill_y + pad_y
            # Subtle shadow for depth
            draw.text((tx + 2, ty + 2), active_sub, font=dynamic_font, fill=(0, 0, 0, 120))
            draw.text((tx, ty), active_sub, font=dynamic_font, fill=(255, 255, 255, 255))
            
            result = Image.alpha_composite(img, overlay).convert("RGB")
            return np.array(result)

        # Apply the AI-styled subtitle filter
        clip = clip.fl(lambda gf, t: add_subtitles(gf, t))
        
        # 5. Export The File!
        import re
        # Use provided output_dir or create subfolder named after source video
        if output_dir:
            clip_dir = output_dir
        else:
            video_name = os.path.splitext(os.path.basename(filepath))[0]
            clip_dir = os.path.join(OUTPUT_DIR, video_name)
        os.makedirs(clip_dir, exist_ok=True)
        
        raw_title = timeline.get("caption_title", "Viral_Clip")
        clean_title = re.sub(r'[^a-zA-Z0-9_]', '', raw_title.replace(' ', '_'))
        
        # Ensure title is not empty after regex cleaning
        if not clean_title:
            import uuid
            clean_title = f"Clip_{uuid.uuid4().hex[:6]}"
            
        filename = f"{clean_title}.mkv"
        output_path = os.path.join(clip_dir, filename)
        
        # Prevent overwriting if multiple clips have the exact same title
        counter = 1
        while os.path.exists(output_path):
            filename = f"{clean_title}_{counter}.mkv"
            output_path = os.path.join(clip_dir, filename)
            counter += 1
        
        logger.info(f"Exporting compiled video to {output_path}...")
        
        # Determine the extension codec logic
        extension = os.path.splitext(output_path)[1].lower()
        if extension in ['.mkv']:
            clip.write_videofile(output_path, codec="libx264", audio_codec="aac", fps=24)
        else:
            clip.write_videofile(output_path, fps=24)
            
        clip.close()
        base_clip.close()
        voice_clip.close()
        if 'base_music' in locals() and base_music:
            base_music.close()
        if 'bg_music_clip' in locals() and bg_music_clip:
            bg_music_clip.close()

        
        # Cleanup: remove TTS temp audio file after rendering
        try:
            if tts_audio_path and os.path.exists(tts_audio_path):
                os.remove(tts_audio_path)
                logger.debug(f"Cleaned up TTS temp file: {tts_audio_path}")
        except Exception:
            pass
        
        return output_path
    except Exception as e:
        logger.error(f"Failed to render video subclip: {e}")
        return f"Error: {e}"
