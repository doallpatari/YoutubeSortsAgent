import os
import io
from loguru import logger
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

def get_youtube_service():
    """Handles OAuth 2.0 flow securely to authenticate with YouTube API."""
    creds = None
    token_file = "oauth_token.json"
    client_secrets_file = "client_secrets.json"

    # Load existing credentials if available
    if os.path.exists(token_file):
        try:
            creds = Credentials.from_authorized_user_file(token_file, SCOPES)
        except Exception as e:
            logger.warning(f"Could not read {token_file}: {e}")

    # Refresh token or prompt user to log in via browser
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            logger.info("Refreshing expired YouTube OAuth token...")
            try:
                creds.refresh(Request())
            except Exception as e:
                logger.error(f"Failed to refresh token: {e}. You may need to re-authenticate.")
                creds = None

        if not creds:
            if not os.path.exists(client_secrets_file):
                logger.error(f"Missing '{client_secrets_file}'. You must download this from Google Cloud Console.")
                return None
            
            logger.info("Starting new OAuth flow. A browser window will open for authentication.")
            flow = InstalledAppFlow.from_client_secrets_file(client_secrets_file, SCOPES)
            creds = flow.run_local_server(port=0)

        # Save the credentials for the next run
        with open(token_file, "w") as token:
            token.write(creds.to_json())
            logger.info("YouTube OAuth credentials saved successfully.")

    return build("youtube", "v3", credentials=creds)


def upload_short(file_path: str, title: str, description: str = "", tags: list = None, privacy_status: str = "private"):
    """
    Uploads a compiled video as a YouTube Short.
    Requires title and optionally description, tags, and privacy status.
    """
    logger.info(f"Preparing to upload {file_path} to YouTube as a Short...")
    youtube = get_youtube_service()
    
    if not youtube:
        logger.error("Failed to initialize YouTube service. Upload aborted.")
        return False

    if not os.path.exists(file_path):
        logger.error(f"Video file not found for upload: {file_path}")
        return False

    # Force #Shorts into title/description if not present to cue YouTube's algorithm
    if "#Shorts" not in title and "#shorts" not in title:
        title = f"{title} #Shorts".strip()
        
    viral_tags = "\n\n#shorts\n#MrInbetween #MrInbetweenShorts #MrInbetweenEdit #MrInbetweenScenes #RayShoesmith #ScottRyan #RayShoesmithEdit #MrInbetweenMoments #MrInbetweenClips #BadassScenes #CrimeDrama #DarkHumor #GangsterScenes #HitmanVibes #SigmaMale #LoneWolf #ColdMoments #AttitudeStatus #MindsetEdit #DeepDialogues #RealTalk #LifeQuotes #Shorts #YouTubeShorts #YTShorts #ViralShorts #TrendingShorts"
    if "#MrInbetween" not in description:
        description = f"{description}{viral_tags}"


    body = {
        "snippet": {
            "title": title[:100],  # YouTube max title length is 100
            "description": description[:5000], 
            "tags": tags or ["Viral", "Shorts", "Trending"],
            "categoryId": "24"  # 24 = Entertainment
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False
        }
    }

    try:
        # Load file directly as a generic MediaIoBaseUpload for stability
        with open(file_path, "rb") as fd:
            media = MediaIoBaseUpload(io.BytesIO(fd.read()), mimetype="video/*", resumable=True)

            logger.info(f"Executing YouTube upload for '{title}'...")
            request = youtube.videos().insert(
                part="snippet,status",
                body=body,
                media_body=media
            )
            
            response = request.execute()
            
        video_id = response.get("id")
        logger.success(f"Successfully uploaded YouTube Short! Video ID: {video_id} | URL: https://youtu.be/{video_id}")
        return f"https://youtu.be/{video_id}"
        
    except Exception as e:
        logger.error(f"An error occurred while uploading to YouTube: {e}")
        return False

def upload_folder_batch(folder_path: str):
    """
    Iterates through a folder and uploads all video files as YouTube Shorts.
    Uses the cleaned up filename as the video title.
    """
    if not os.path.isdir(folder_path):
        logger.error(f"Provided path is not a valid directory: {folder_path}")
        return {"error": "Invalid directory path"}

    import glob
    video_files = []
    for ext in ("*.mkv", "*.mp4", "*.mov"):
        video_files.extend(glob.glob(os.path.join(folder_path, "**", ext), recursive=True))

    if not video_files:
        logger.warning(f"No video files found in {folder_path}")
        return {"error": "No videos found", "uploaded": []}

    logger.info(f"Found {len(video_files)} videos in {folder_path}. Beginning iterative batch upload.")
    
    results = []
    for video in video_files:
        # Generate title from filename
        base_name = os.path.basename(video)
        title = os.path.splitext(base_name)[0].replace("_", " ")
        
        logger.info(f"Uploading batch item: {base_name} (Title: {title})")
        url = upload_short(
            file_path=video,
            title=title,
            description="Auto-uploaded via Agent Batch Processor",
            privacy_status="private"
        )
        
        results.append({
            "file": base_name,
            "url": url if url else "Failed"
        })

    logger.success(f"Batch upload complete for {folder_path}.")
    return {"message": "Batch upload process finished", "results": results}
