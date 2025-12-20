from utils.video_utils import read_video, save_video
from trackers.tracker import Tracker
import os

def main():

    os.makedirs("//Users//ahmedyahia//Downloads//nti_fa//output_videos//", exist_ok=True)
    video_path = "//Users//ahmedyahia//Downloads//nti_fa//input_videos//VIDEO-2025-12-14-09-56-23.mp4"
    output_video_path = "//Users//ahmedyahia//Downloads//nti_fa//output_videos//processed_VIDEO-2025-12-14-09-56-23.avi"
    
    # Read video frames
    video_frames = read_video(video_path)
    
    trackers = Tracker()

    # detections = trackers.detect_frames(video_frames)
    os.makedirs("//Users//ahmedyahia//Downloads//nti_fa//stubs//", exist_ok=True)
    tracks = trackers.get_object_tracks(video_frames, read_from_stub=True, stub_path="//Users//ahmedyahia//Downloads//nti_fa//stubs//tracks_stub.pkl")
    video_frames = trackers.draw_annotations(video_frames, tracks)
    # Here you would typically process the frames (e.g., run inference)
    # For demonstration, we will just save the original frames
    save_video(video_frames, output_video_path)

if __name__ == "__main__":
    main()