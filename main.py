from utils.video_utils import read_video, save_video
from trackers.tracker import Tracker
from team_assigner.team_assigner import TeamAssigner
from player_ball_assigner.player_ball_assigner import PlayerBallAssigner
import os
import numpy as np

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
    
    # Interpolate Ball Positions
    tracks["ball"] = trackers.interpolate_ball_positions(tracks["ball"])

    # Assign Player Teams
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0],      # first frame image
                                    tracks['players'][0]) # first frame tracking
    
    
    # loop over all the frames   
    for frame_num, player_track in enumerate(tracks['players']):
        # loop over the team member to assign a color of each one
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],   #current frame image
                                                 track['bbox'],             # the bbox of the player
                                                 player_id)
            tracks['players'][frame_num][player_id]['team'] = team 
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]
    
    # Assign Ball Aquisition
    player_assigner =PlayerBallAssigner()

    team_ball_control= []

    # Loop over all the frames to to get the assigned player in each frame
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player != -1:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True

            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])

        # No player have the ball so we will assign to the last team who has the ball    
        else:
            team_ball_control.append(team_ball_control[-1])
    team_ball_control= np.array(team_ball_control)
    
    video_frames = trackers.draw_annotations(video_frames, tracks, team_ball_control)
    # Here you would typically process the frames (e.g., run inference)
    # For demonstration, we will just save the original frames
    save_video(video_frames, output_video_path)

if __name__ == "__main__":
    main()